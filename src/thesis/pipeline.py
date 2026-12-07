"""Stage runners: simulate -> split -> train -> predict -> explain -> metrics -> outputs -> archive.

Protocol v2 §10 (staging, caching, timing) and §11 (data contract). Every stage writes its products
under cfg.out_dir and can be resumed from the cache.
"""
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import inspect
import json
import os
from pathlib import Path
import platform
import resource
import shutil
import time

import numpy as np
import pandas as pd
import torch

from .config import AXIS_OF, CONDITIONS, TOPOLOGY_CONDITIONS
from .data import build_graphs, fit_normalizer, select_explanation_sample, split_manifest
from .feeder import build_feeder, feeder_export, feeder_path, feeder_summary
from . import analysis, explain as explainers, feeder as feeder_module, models
from . import simulate as simulate_module
from .simulate import build_manifest, run_simulations


def log(cfg, message):
    line = f"{datetime.now(timezone.utc).strftime('%H:%M:%S')} {message}"
    print(line, flush=True)
    with open(cfg.dirs['logs'] / 'run.log', 'a') as f:
        f.write(line + '\n')


def peak_memory_mb():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / 2 ** 20 if platform.system() == 'Darwin' else rss / 2 ** 10


@contextmanager
def timed(cfg, stage):
    start = time.perf_counter()
    yield
    row = {'stage': stage, 'seconds': round(time.perf_counter() - start, 2), 'peak_rss_mb': round(peak_memory_mb(), 1)}
    path = cfg.dirs['logs'] / 'timings.csv'
    pd.DataFrame([row]).to_csv(path, mode='a', header=not path.exists(), index=False)
    log(cfg, f"{stage}: {row['seconds']} s, peak RSS {row['peak_rss_mb']} MB")


def environment():
    import torch_geometric
    from importlib.metadata import version
    pkgs = {}
    for name in ('numpy', 'scipy', 'pandas', 'matplotlib', 'statsmodels', 'OpenDSSDirect.py', 'dss-python'):
        try:
            pkgs[name] = version(name)
        except Exception:
            pkgs[name] = None
    return {'python': platform.python_version(), 'platform': platform.platform(), 'torch': torch.__version__,
            'torch_geometric': torch_geometric.__version__, 'cuda': torch.cuda.is_available(), **pkgs}


def _config_record(cfg):
    return json.loads(json.dumps({k: v for k, v in cfg.__dict__.items() if k != 'out_dir'}, default=str))


def setup(cfg):
    """Feeder, run metadata and the guard against reusing an output folder for another configuration."""
    cfg.make_dirs()
    path = cfg.dirs['manifest'] / 'config.json'
    record = _config_record(cfg)
    if path.exists() and json.loads(path.read_text()) != record:
        raise ValueError(f'{cfg.out_dir} holds a run with another configuration; use a new output folder')
    feeder = build_feeder(cfg)
    path.write_text(json.dumps(record, indent=2) + '\n')
    (cfg.dirs['manifest'] / 'feeder.json').write_text(json.dumps(feeder_summary(feeder), indent=2) + '\n')
    (cfg.dirs['manifest'] / 'feeder_maps.json').write_text(json.dumps(feeder_export(feeder)) + '\n')
    env = cfg.dirs['manifest'] / 'environment.json'
    history = json.loads(env.read_text()) if env.exists() else []
    env.write_text(json.dumps(history + [{'started_utc': datetime.now(timezone.utc).isoformat(), **environment()}],
                              indent=2) + '\n')
    log(cfg, f"feeder: {feeder.n} buses, {len(feeder.adjacencies['nominal'])} adjacencies, 25 zones")
    return feeder


def simulation_identity(cfg, manifest):
    """Fingerprint of everything the cached voltages depend on (P3-10 review R01)."""
    h = hashlib.sha256()
    h.update(pd.util.hash_pandas_object(manifest, index=True).to_numpy().tobytes())
    root = feeder_path(cfg)
    for f in sorted(root.iterdir()):
        if f.is_file():
            h.update(f.name.encode() + hashlib.sha256(f.read_bytes()).digest())
    for module in (feeder_module, simulate_module):
        h.update(inspect.getsource(module).encode())
    for key in ('root_seed', 'draws_per_cell', 'dev_extra_draws', 'split_ratio', 'load_range', 'sim_retries', 'zones'):
        h.update(f'{key}={getattr(cfg, key)!r}'.encode())
    return h.hexdigest()


def simulate(cfg, feeder):
    """Clean fault-on snapshots for all scenarios; both reconfigurations for held-out test scenarios."""
    manifest = split_manifest(cfg, build_manifest(cfg, feeder))
    path = cfg.dirs['cache'] / 'simulation.npz'
    identity = simulation_identity(cfg, manifest)
    if path.exists():
        z = np.load(path, allow_pickle=False)
        if str(z['identity']) != identity:
            raise ValueError('Cached simulation was made for another manifest, feeder, code or configuration; '
                             'use a new output folder')
        vols = {'ids': manifest['base_scenario_id'].tolist(), **{c: z[c] for c in ('nominal', *TOPOLOGY_CONDITIONS)}}
        status = pd.read_csv(cfg.dirs['manifest'] / 'simulation_status.csv')
        log(cfg, 'simulation: loaded from cache')
    else:
        with timed(cfg, 'simulation'):
            vols = {'ids': manifest['base_scenario_id'].tolist()}
            vols['nominal'], status = run_simulations(cfg, feeder, manifest, 'nominal', lambda m: log(cfg, m))
            test = manifest['split'] == 'test'
            for config in TOPOLOGY_CONDITIONS:
                v = np.full_like(vols['nominal'], np.nan)
                v[test.to_numpy()], s = run_simulations(cfg, feeder, manifest[test], config)
                vols[config] = v
                status = pd.concat([status, s], ignore_index=True)
        status.to_csv(cfg.dirs['manifest'] / 'simulation_status.csv', index=False)
        tmp = path.with_suffix('.tmp.npz')
        np.savez_compressed(tmp, ids=np.array(vols['ids']), identity=np.array(identity),
                            **{c: vols[c] for c in ('nominal', *TOPOLOGY_CONDITIONS)})
        os.replace(tmp, path)   # the cache only exists once complete
    ok = status[status['status'] == 'ok']
    for config in ('nominal', *TOPOLOGY_CONDITIONS):
        manifest[f'valid_{config}'] = manifest['base_scenario_id'].isin(
            ok.loc[ok['physical_topology_id'] == config, 'base_scenario_id'])
    manifest.to_csv(cfg.dirs['manifest'] / 'scenarios.csv', index=False)
    excl = status[status['status'] != 'ok'].groupby(['physical_topology_id', 'exclusion_reason']).size()
    log(cfg, f"simulation: {len(manifest)} scenarios; exclusions {excl.to_dict()}")
    return manifest, vols


def prepare(cfg, feeder, manifest, vols):
    """Normaliser from clean training data, clean development graphs, all test graphs, explanation sample."""
    valid = manifest['valid_nominal']
    train_rows = manifest[valid & (manifest['split'] == 'train')]
    norm = fit_normalizer(feeder, vols['nominal'][train_rows.index.to_numpy()])
    (cfg.dirs['manifest'] / 'normalizer.json').write_text(json.dumps(
        {'mean': norm.mean.tolist(), 'std': norm.std.tolist(), 'fitted_on': 'clean training PMU channels'}, indent=2) + '\n')
    train = build_graphs(cfg, feeder, train_rows, vols, norm)
    val = build_graphs(cfg, feeder, manifest[valid & (manifest['split'] == 'val')], vols, norm)
    test_rows = manifest[valid & (manifest['split'] == 'test')]
    test = build_graphs(cfg, feeder, test_rows, vols, norm, CONDITIONS)
    sample = select_explanation_sample(cfg, manifest, valid.to_numpy())
    pd.DataFrame({'base_scenario_id': sample}).to_csv(cfg.dirs['manifest'] / 'explanation_sample.csv', index=False)
    log(cfg, f'data: {len(train)} train, {len(val)} validation, {len(test_rows)} test scenarios '
             f'({len(test)} test graphs over {len(CONDITIONS)} conditions); explanation sample S = {len(sample)}')
    return norm, train, val, test, sample


def predictions(cfg, result, graphs):
    """One row per (model fit, test graph) with the clean-paired flip and clean-class probability."""
    graphs = list(graphs)
    meta = pd.DataFrame({'base_id': [g.base_id for g in graphs], 'condition': [g.condition for g in graphs],
                         'q': [g.rep for g in graphs], 'config': [g.config for g in graphs],
                         'true_zone': [int(g.y) for g in graphs], 'fault_bus': [g.fault_bus for g in graphs],
                         'measured_pmus': [int(g.x[:, 12].sum()) for g in graphs]})
    frames = []
    fits = [('gatv2', f) for f in result['gatv2']] + [('mlp', f) for f in result['mlp']] + \
           [('majority', {'model': result['majority'], 'seed_index': None})]
    explained = result['explanation_fit']['seed_index']
    for kind, fit in fits:
        _, logits = models.predict(fit['model'], graphs, result['settings']['batch_size'])
        prob = torch.softmax(torch.from_numpy(logits), 1).numpy()
        df = meta.copy()
        df['model'], df['seed_index'] = kind, fit['seed_index']
        df['explanation_model'] = kind == 'gatv2' and fit['seed_index'] == explained
        df['pred'] = logits.argmax(1)
        clean = df[df['condition'] == 'clean'].set_index('base_id')['pred']
        df['clean_pred'] = df['base_id'].map(clean)
        df['p_clean_class'] = prob[np.arange(len(df)), df['clean_pred'].to_numpy()]
        clean_p = df[df['condition'] == 'clean'].set_index('base_id')['p_clean_class']
        df['delta_p_clean_class'] = df['p_clean_class'] - df['base_id'].map(clean_p)
        df['flip'] = df['pred'] != df['clean_pred']
        df['correct'] = df['pred'] == df['true_zone']
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out['axis'] = out['condition'].map(AXIS_OF)
    out.to_csv(cfg.dirs['cache'] / 'predictions.csv', index=False)
    return out


def explain(cfg, manifest, result, train, val, test, sample, checkpoint=None):
    """Five PGExplainer fits on clean development graphs, then both methods on the explanation sample."""
    model = result['explanation_model']
    with timed(cfg, 'pgexplainer fitting'):
        fits = explainers.fit_pgexplainers(cfg, model, train, val)
    if checkpoint is not None:
        checkpoint('pgexplainer-fitted')
    sel = json.loads((cfg.dirs['manifest'] / 'pg_selection.json').read_text())
    shares = [round(v, 3) for v in sel['candidate_informative_share']]
    log(cfg, f"pgexplainer selection: grid {sel['selected_grid_index']}, admissible {sel['admissible']}, "
             f"informative share {shares}, degenerate {sel['pg_degenerate']}")
    probe = val[0]  # compatibility checks on a clean validation graph (protocol §5, §7; pilot gate 3)
    checks = {'mask_gradients': explainers.check_mask_gradients(model, probe),
              'no_added_edges': explainers.check_no_added_edges(model, probe),
              'pg_determinism': explainers.check_pg_determinism(fits[0], probe),
              'gnn_variation': explainers.check_gnn_variation(cfg, model, probe, base_index=10 ** 6),
              'leaf_isolated': explainers.check_leaf_isolated(cfg, model, probe, fits[0])}
    (cfg.dirs['manifest'] / 'explainer_compatibility.json').write_text(json.dumps(checks, indent=2, default=str) + '\n')
    log(cfg, 'explainer compatibility checks passed')
    chosen = set(sample)
    graphs = [g for g in test if g.base_id in chosen]
    base_indices = {b: int(i) for b, i in zip(manifest['base_scenario_id'], manifest['base_index'])}
    log(cfg, f'explanations: {len(graphs)} inputs x 5 repetitions x 2 explainers')
    with timed(cfg, 'explanations'):
        index = explainers.cache_masks(cfg, model, graphs, fits, base_indices, progress=checkpoint)
    return fits, index


def run_all(cfg):
    """Every stage in order; returns the objects the notebook sections use."""
    feeder = setup(cfg)
    manifest, vols = simulate(cfg, feeder)
    status = pd.read_csv(cfg.dirs['manifest'] / 'simulation_status.csv')
    norm, train, val, test, sample = prepare(cfg, feeder, manifest, vols)
    with timed(cfg, 'model training'):
        result = models.train_models(cfg, train, val, feeder.zone_of_bus)
    with timed(cfg, 'test predictions'):
        preds = predictions(cfg, result, test)
    fits, index = explain(cfg, manifest, result, train, val, test, sample)
    with timed(cfg, 'analysis'):
        tables = analysis.analyze(cfg, feeder, manifest, status, preds, sample, result['explanation_model'], test)
    return dict(feeder=feeder, manifest=manifest, status=status, result=result, preds=preds,
                sample=sample, tables=tables, test=test)


def archive(cfg, sources=()):
    """Zip the results folder next to it, with copies of the executed code and feeder files."""
    root = Path(cfg.out_dir)
    for src in sources:
        src = Path(src)
        if src.is_dir():
            shutil.copytree(src, root / 'source' / src.name, dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns('__pycache__'))
    path = shutil.make_archive(str(root.parent / f'{root.name}'), 'zip', root_dir=root)
    log(cfg, f'archive: {path}')
    return path
