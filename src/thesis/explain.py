"""Frozen-model edge explanations and resumable masks (protocol v2 §§7,10,11).

Public API: explain_settings, explain_gnn (one optimization), fit_pgexplainers
(clean train/validation only), explain_pg (one deterministic fitted network),
cache_masks (five repetitions per graph), MaskCache, and check_* diagnostics.
Models need only model(x, edge_index, batch) -> raw logits [B,25] and PyG
mask-compatible message passing. No predictor class or layer internals are used.

cfg.explain defaults: gnn_epochs=100, gnn_lr=.01, gnn_edge_size=.005,
gnn_edge_ent=1.; pg_epochs=30, pg_grid='small' (edge_size .005, .004, .003),
pg_validation_size=.005, pg_validation_ent=1.; shard_size=64. 'minimal' uses
one PG candidate (edge_size .005); an ordered nonempty list of dictionaries
overrides PG_DEFAULTS. PG_DEFAULTS: lr=.003, edge_size=.05 (the PyG default),
edge_ent=1., temp=[5.,2.], bias=.01. Unknown keys fail. No epoch selection on
test inputs. PG candidate selection minimizes mean clean-validation masked
prediction CE + fixed size/entropy penalties, averaged over five fits, among
admissible candidates; grid order breaks ties (see PG_ADMISSIBLE_SHARE).

PG revision after the first full run (18 Nov 2026, clean validation only, no
test explanation metric inspected): with the PyG default edge_size .05 every
PG network collapsed to an all-zero mask (masked CE equal to the no-edge CE,
1.337, against 0.580 with all edges), and edge_size <= .002 saturated to an
all-ones mask. Both are degenerate. Edge sizes .005-.003 gave sparse masks of
about 17-21 arcs. The validation size weight now equals GNNExplainer's (.005),
and a candidate must be admissible: its masked CE is below the no-edge CE and
at least PG_ADMISSIBLE_SHARE of validation graphs carry an informative bus
vector (top_k buses above SCORE_FLOOR and not constant). If no candidate is
admissible the lowest objective is kept and pg_selection.json flags it. Each graph is one
optimizer step, in supplied stable order, for every epoch. GNN settings are fixed
before test use. Five repetitions are binding even for the legacy smoke preset.

Runtime excludes the separate unmasked prediction and I/O; GNN includes its
whole optimization. PG fitting and validation have separate timing rows. Masks
are unthresholded float32 in the original arc order. GNN records the final
pre-update optimization loss, weighted size/entropy terms and exactly-zero arc
count. PG fitting logs per-fit and candidate-mean validation components; logging
does not change cache identity, so existing mask-cache hits are not backfilled. edge_to_bus is imported,
never duplicated. Cache identity excludes K; changed models/settings/fits or
changed inputs are rejected. Use a new cfg.out_dir for a changed experiment.
"""
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from torch_geometric import __version__ as pyg_version
from torch_geometric.explain import Explainer, GNNExplainer, PGExplainer
from torch_geometric.explain.algorithm.utils import clear_masks, set_masks
from torch_geometric.nn import MessagePassing

from thesis.config import CONDITIONS, torch_seed
from thesis.metrics import SCORE_FLOOR, edge_to_bus
from thesis.models import validate_graphs

REPETITIONS = 5
MODEL_CONFIG = dict(mode='multiclass_classification', task_level='graph', return_type='raw')
PG_DEFAULTS = dict(lr=.003, edge_size=.05, edge_ent=1., temp=[5., 2.], bias=.01)
PG_GRIDS = {'small': [{'edge_size': .005}, {'edge_size': .004}, {'edge_size': .003}],
            'minimal': [{'edge_size': .005}]}
PG_ADMISSIBLE_SHARE = .5   # share of clean validation graphs that need an informative mask
EXPLAIN_DEFAULTS = dict(gnn_epochs=100, gnn_lr=.01, gnn_edge_size=.005,
                        gnn_edge_ent=1., pg_epochs=30, pg_grid='small',
                        pg_validation_size=.005, pg_validation_ent=1., shard_size=64)
KEYS = ['explainer', 'base_id', 'condition', 'q', 'r']
VERSIONS = dict(torch=str(torch.__version__), torch_geometric=pyg_version, numpy=np.__version__)


def explain_settings(cfg):
    """Validate cfg.explain and expand the ordered PG candidate grid."""
    unknown = set(cfg.explain) - set(EXPLAIN_DEFAULTS)
    if unknown:
        raise ValueError(f'Unknown cfg.explain keys: {sorted(unknown)}')
    settings = deepcopy({**EXPLAIN_DEFAULTS, **cfg.explain})
    grid = settings['pg_grid']
    if isinstance(grid, str):
        if grid not in ('small', 'minimal'):
            raise ValueError('pg_grid must be small, minimal, or a nonempty list')
        grid = deepcopy(PG_GRIDS[grid])
    if not isinstance(grid, list) or not grid:
        raise ValueError('pg_grid must be a nonempty list')
    expanded = []
    for row in grid:
        if not isinstance(row, dict) or set(row) - set(PG_DEFAULTS):
            raise ValueError('Unknown PG grid keys')
        row = deepcopy({**PG_DEFAULTS, **row})
        for key in ('lr', 'edge_size', 'edge_ent', 'bias'):
            if not np.isfinite(row[key]) or row[key] < 0:
                raise ValueError(f'Invalid PG {key}')
        if row['lr'] == 0 or not 0 < row['bias'] < .5:
            raise ValueError('PG lr must be positive and bias in (0,.5)')
        if not isinstance(row['temp'], (list, tuple)) or len(row['temp']) != 2:
            raise ValueError('PG temp needs two positive finite values')
        if not np.isfinite(row['temp']).all() or min(row['temp']) <= 0:
            raise ValueError('PG temp must be positive and finite')
        row['temp'] = list(row['temp'])
        expanded.append(row)
    for key in ('gnn_epochs', 'pg_epochs', 'shard_size'):
        if type(settings[key]) is not int or settings[key] < 1:
            raise ValueError(f'{key} must be a positive integer')
    for key in ('gnn_lr', 'gnn_edge_size', 'gnn_edge_ent', 'pg_validation_size', 'pg_validation_ent'):
        if not np.isfinite(settings[key]) or settings[key] < 0:
            raise ValueError(f'{key} must be finite and nonnegative')
    if settings['gnn_lr'] == 0:
        raise ValueError('gnn_lr must be positive')
    settings['pg_grid'] = expanded
    return settings


def _device(model):
    return next(model.parameters(), next(model.buffers(), torch.empty(0))).device


def _sync(model):
    if _device(model).type == 'cuda':
        torch.cuda.synchronize(_device(model))


@contextmanager
def _frozen(model):
    """Preserve weights, gradients, per-module modes and requires_grad flags."""
    modes = [(module, module.training) for module in model.modules()]
    flags = [(param, param.requires_grad) for param in model.parameters()]
    model.eval()
    for param, _ in flags:
        param.requires_grad_(False)
    try:
        with torch.enable_grad():
            yield
    finally:
        clear_masks(model)
        # GNNExplainer registers its Parameter on MessagePassing layers.
        # clear_masks leaves a None parameter slot; a later PG set_masks would
        # wrap its differentiable tensor in a detached Parameter. Remove only
        # this cleared transient slot so future PG fitting retains its gradient.
        for module in model.modules():
            if isinstance(module, MessagePassing) and '_edge_mask' in module._parameters:
                delattr(module, '_edge_mask')
                module._edge_mask = None
        for param, flag in flags:
            param.requires_grad_(flag)
        for module, training in modes:
            module.training = training


@contextmanager
def _seeded(seed):
    devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        if devices:
            torch.cuda.manual_seed_all(seed)
        yield


@contextmanager
def _physical_edges(model, edges):
    """Observe actual propagation inputs, rejecting silently introduced arcs."""
    def verify(module, inputs):
        actual = inputs[0]
        if not isinstance(actual, torch.Tensor) or not torch.equal(actual, edges):
            raise ValueError('Message passing added/reordered edges or self-loops')
    handles = [m.register_propagate_forward_pre_hook(verify)
               for m in model.modules() if isinstance(m, MessagePassing)]
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


def _inputs(model, graph):
    validate_graphs([graph])
    x, edges = graph.x.to(_device(model)), graph.edge_index.to(_device(model))
    return x, edges, torch.zeros(x.size(0), dtype=torch.long, device=x.device)


def _prediction(model, x, edges, batch):
    with torch.no_grad(), _physical_edges(model, edges):
        logits = model(x, edges, batch)
    if logits.shape != (1, 25) or not bool(torch.isfinite(logits).all()):
        raise ValueError('Expected finite graph logits [1,25]')
    return logits.argmax(-1)


def _explainer(model, algorithm):
    return Explainer(model=model, algorithm=algorithm, model_config=MODEL_CONFIG,
                     explanation_type='phenomenon', node_mask_type=None, edge_mask_type='object')


class _LoggedGNNExplainer(GNNExplainer):
    """Observe the final evaluated optimisation objective without changing its graph.

    Components are weighted terms, at the last step before Adam's update (PyG
    clears the trainable mask afterwards). First-step regularizers are absent.
    """
    def _loss(self, y_hat, y):
        loss = super()._loss(y_hat, y)
        with torch.no_grad():
            ce = F.cross_entropy(y_hat, y)
            size = ent = ce.new_zeros(())
            if self.hard_edge_mask is not None:
                m = self.edge_mask[self.hard_edge_mask].sigmoid()
                size = self.coeffs['edge_size'] * getattr(torch, self.coeffs['edge_reduction'])(m)
                entropy = -m * torch.log(m + self.coeffs['EPS']) - (1 - m) * torch.log(1 - m + self.coeffs['EPS'])
                ent = self.coeffs['edge_ent'] * entropy.mean()
            self.final_components = dict(final_loss=float(loss.detach()), prediction_ce=float(ce),
                                         size_loss=float(size), entropy_loss=float(ent))
        return loss


def _gnn(model, settings):
    # PyG 2.6.1 mutates class-level coeffs in __init__. Shadow it first.
    algorithm = _LoggedGNNExplainer(settings['gnn_epochs'], settings['gnn_lr'])
    algorithm.coeffs = {**deepcopy(GNNExplainer.coeffs), 'edge_size': settings['gnn_edge_size'],
                        'edge_ent': settings['gnn_edge_ent'], 'edge_reduction': 'sum'}
    return _explainer(model, algorithm)


def _pg(model, settings, row):
    algorithm = PGExplainer(settings['pg_epochs'], row['lr'])
    algorithm.coeffs = {key: deepcopy(row[key]) for key in ('edge_size', 'edge_ent', 'temp', 'bias')}
    algorithm.to(_device(model))
    return _explainer(model, algorithm)


def check_arc_alignment(edge_index, arc_mask=None, explanation_edge_index=None):
    """Exact reverse pairs/order; masks may differ on the two directions."""
    edges = torch.as_tensor(edge_index).detach().cpu()
    if edges.ndim != 2 or edges.shape[0] != 2 or edges.shape[1] % 2:
        raise ValueError('Expected paired edge_index [2,2E]')
    a, b = edges[:, ::2], edges[:, 1::2]
    pairs = list(map(tuple, a.t().tolist()))
    if (not torch.equal(a.flip(0), b) or bool((a[0] >= a[1]).any())
            or pairs != sorted(set(pairs))):
        raise ValueError('Reverse arcs must be consecutive canonical sorted pairs')
    if explanation_edge_index is not None and not torch.equal(edges, torch.as_tensor(explanation_edge_index).cpu()):
        raise ValueError('Explainer changed the original arc order')
    if arc_mask is not None:
        mask = torch.as_tensor(arc_mask).detach().cpu()
        if mask.shape != (edges.shape[1],) or not bool(torch.isfinite(mask).all()):
            raise ValueError('Mask must be finite and aligned with supplied arcs')
        if bool(((mask < 0) | (mask > 1)).any()):
            raise ValueError('Expected continuous masks in [0,1]')
    return True


def _result(graph, explanation, predicted, seed, seconds):
    mask = explanation.edge_mask.detach().cpu().numpy().astype(np.float32)
    check_arc_alignment(graph.edge_index, mask, explanation.edge_index)
    edges = graph.edge_index.cpu().numpy().copy()
    bus = edge_to_bus(mask, edges, graph.num_nodes).astype(np.float32)
    if not np.isfinite(bus).all():
        raise ValueError('Nonfinite derived bus scores')
    return dict(raw_arc_mask=mask, bus_scores=bus, edge_index=edges,
                target_zone=int(predicted), predicted_zone=int(predicted), true_zone=int(graph.y),
                seed=int(seed), runtime=float(seconds), zero_arcs=int((mask == 0).sum()))


def explain_gnn(cfg, model, graph, base_index, condition_index, q=0, r=0):
    """One independent optimization targeting this input's current prediction."""
    if not 0 <= r < REPETITIONS:
        raise ValueError('r must be in [0,4]')
    seed = torch_seed(cfg, 'gnnexplainer', base_index, condition_index, q, r)
    settings = explain_settings(cfg)
    x, edges, batch = _inputs(model, graph)
    with _frozen(model), _seeded(seed):
        target = _prediction(model, x, edges, batch)
        explainer = _gnn(model, settings)
        _sync(model)
        start = time.perf_counter()
        with _physical_edges(model, edges):
            explanation = explainer(x, edges, target=target, batch=batch)
        _sync(model)
        seconds = time.perf_counter() - start
    return {**_result(graph, explanation, target, seed, seconds),
            **explainer.algorithm.final_components,
            'loss_scope': 'last optimisation step before optimizer update; weighted regularizers'}


def _pg_mask(explainer, x, edges, batch, target):
    # PGExplainer.train is its fitting API, not nn.Module.train. Do not call
    # explainer.eval(): that would dispatch to algorithm.train(False).
    explainer.algorithm.mlp.eval()
    with torch.no_grad(), _physical_edges(explainer.model, edges):
        return explainer(x, edges, batch=batch, target=target)


def explain_pg(fit, graph):
    """Deterministic mask; there is deliberately no supplied-class argument.

    target_zone records the current prediction, only API metadata for PG.
    r identifies an independently trained network, never an inference seed.
    """
    explainer = fit['explainer']
    model = explainer.model
    x, edges, batch = _inputs(model, graph)
    with _frozen(model):
        target = _prediction(model, x, edges, batch)
        _sync(model)
        start = time.perf_counter()
        explanation = _pg_mask(explainer, x, edges, batch, target)
        _sync(model)
        seconds = time.perf_counter() - start
    return _result(graph, explanation, target, fit['seed'], seconds)


def _hash_arrays(arrays):
    digest = hashlib.sha256()
    for name, value in arrays:
        array = np.ascontiguousarray(value)
        digest.update(str((name, array.shape, array.dtype.str)).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def _weights(module):
    return _hash_arrays((name, value.detach().cpu().numpy()) for name, value in module.state_dict().items())


def _graph_hash(graph):
    return _hash_arrays((name, getattr(graph, name).cpu().numpy()) for name in ('x', 'edge_index', 'y'))


def _atomic_json(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    os.replace(temp, path)


def informative(bus_scores, k):
    """A mask that can form a top-K set: at least k buses above SCORE_FLOOR and not constant."""
    bus_scores = np.asarray(bus_scores, dtype=np.float64)
    return bool((bus_scores > SCORE_FLOOR).sum() >= k and np.ptp(bus_scores) > SCORE_FLOOR)


def fit_pgexplainers(cfg, model, train_graphs, val_graphs):
    """Fit five networks per grid candidate; validation selects, never fits.

    Checkpoints in cfg.dirs['cache']/pg_fits resume completed fits, including
    their optimizer-independent inference state. Identity checks protect against
    changed weights, graph contents/order, labels, settings or root seed.
    Returns five dictionaries with explainer, seed, r, grid_index and timings.
    """
    train_graphs, val_graphs = list(train_graphs), list(val_graphs)
    for graphs in (train_graphs, val_graphs):
        validate_graphs(graphs, clean_only=True)
        ids = [getattr(g, 'base_id', None) for g in graphs]
        if any(not isinstance(i, str) or not i for i in ids) or len(ids) != len(set(ids)):
            raise ValueError('Clean development base_id values must be unique and nonempty')
    if {g.base_id for g in train_graphs} & {g.base_id for g in val_graphs}:
        raise ValueError('Training/validation base_id overlap')
    settings = explain_settings(cfg)
    cfg.make_dirs()
    folder = Path(cfg.dirs['cache']) / 'pg_fits'
    folder.mkdir(exist_ok=True)
    identity = dict(schema=1, versions=VERSIONS, model=_weights(model), settings=settings, root_seed=cfg.root_seed,
                    train=[(g.base_id, _graph_hash(g)) for g in train_graphs],
                    validation=[(g.base_id, _graph_hash(g)) for g in val_graphs])
    # JSON round-trip normalizes tuples before comparing a resumed manifest.
    identity = json.loads(json.dumps(identity))
    manifest = folder / 'identity.json'
    if manifest.exists() and json.loads(manifest.read_text()) != identity:
        raise ValueError('PG fitting cache identity changed; use a new output directory')
    _atomic_json(manifest, identity)
    candidates, timing = [], []
    with _frozen(model):
        prepared = []
        for graphs in (train_graphs, val_graphs):
            group = []
            for graph in graphs:
                x, edges, batch = _inputs(model, graph)
                group.append((x, edges, batch, _prediction(model, x, edges, batch)))
            prepared.append(group)
        with torch.no_grad():   # reference: every edge removed (the collapsed explanation)
            empty_ce = float(np.mean([float(F.cross_entropy(model(x, edges[:, :0], batch), target))
                                      for x, edges, batch, target in prepared[1]]))
        for grid_index, row in enumerate(settings['pg_grid']):
            fits = []
            for r in range(REPETITIONS):
                seed = torch_seed(cfg, 'pgexplainer', r, grid_index)
                checkpoint = folder / f'grid{grid_index}_fit{r}.pt'
                with _seeded(seed):
                    explainer = _pg(model, settings, row)
                    if checkpoint.exists():
                        saved = torch.load(checkpoint, map_location=_device(model), weights_only=True)
                        explainer.algorithm.load_state_dict(saved['state_dict'])
                        explainer.algorithm._curr_epoch = settings['pg_epochs'] - 1
                        seconds = saved['fit_seconds']
                    else:
                        _sync(model)
                        start = time.perf_counter()
                        for epoch in range(settings['pg_epochs']):
                            for x, edges, batch, target in prepared[0]:
                                with _physical_edges(model, edges):
                                    loss = explainer.algorithm.train(epoch, model, x, edges,
                                                                     batch=batch, target=target)
                                if not np.isfinite(loss):
                                    raise RuntimeError('Nonfinite PG training loss')
                        _sync(model)
                        seconds = time.perf_counter() - start
                        temp = checkpoint.with_suffix('.pt.tmp')
                        torch.save(dict(state_dict=explainer.algorithm.state_dict(), fit_seconds=seconds), temp)
                        os.replace(temp, checkpoint)
                    _sync(model)
                    start = time.perf_counter()
                    scores, components, useful = [], [], []
                    for x, edges, batch, target in prepared[1]:
                        explanation = _pg_mask(explainer, x, edges, batch, target)
                        mask = explanation.edge_mask
                        useful.append(informative(edge_to_bus(mask.detach().cpu().numpy(),
                                                              edges.cpu().numpy(), x.size(0)), cfg.top_k))
                        with torch.no_grad(), _physical_edges(model, edges):
                            logits = explainer.get_masked_prediction(x, edges, edge_mask=mask, batch=batch)
                            smooth = .99 * mask + .005
                            entropy = -smooth * smooth.log() - (1 - smooth) * (1 - smooth).log()
                            ce = F.cross_entropy(logits, target)
                            size = settings['pg_validation_size'] * mask.sum()
                            ent = settings['pg_validation_ent'] * entropy.mean()
                            objective = ce + size + ent
                        components.append((float(ce), float(size), float(ent)))
                        scores.append(float(objective))
                    _sync(model)
                    validation_seconds = time.perf_counter() - start
                score = float(np.mean(scores))
                if not np.isfinite(score):
                    raise RuntimeError('Nonfinite PG validation objective')
                fit = dict(explainer=explainer, r=r, seed=seed, grid_index=grid_index,
                           fit_seconds=seconds, validation_seconds=validation_seconds,
                           validation_objective=score,
                           **dict(zip(('validation_ce', 'validation_size', 'validation_entropy'),
                                      np.mean(components, axis=0).tolist())),
                           informative_share=float(np.mean(useful)), empty_ce=empty_ce,
                           checkpoint=str(checkpoint), model_hash=identity['model'])
                fits.append(fit)
                timing.append({k: v for k, v in fit.items() if k != 'explainer'})
            candidates.append(fits)
    means = [float(np.mean([f['validation_objective'] for f in fits])) for fits in candidates]
    candidate_components = [
        {key: float(np.mean([f[key] for f in fits]))
         for key in ('validation_ce', 'validation_size', 'validation_entropy')}
        for fits in candidates]
    shares = [float(np.mean([f['informative_share'] for f in fits])) for fits in candidates]
    admissible = [c['validation_ce'] < empty_ce and share >= PG_ADMISSIBLE_SHARE
                  for c, share in zip(candidate_components, shares)]
    pool = [i for i, ok in enumerate(admissible) if ok] or list(range(len(means)))
    selected = min(pool, key=means.__getitem__)
    degenerate = not admissible[selected]
    if degenerate:
        print('WARNING: no PG candidate is admissible on clean validation; PG masks are degenerate '
              '(pg_selection.json, pg_degenerate)', flush=True)
    for fit in timing:
        fit.update({f'candidate_{key}': value
                    for key, value in candidate_components[fit['grid_index']].items()})
    pd.DataFrame(timing).to_csv(Path(cfg.dirs['logs']) / 'pg_fitting.csv', index=False)
    _atomic_json(Path(cfg.dirs['manifest']) / 'pg_selection.json',
                 dict(identity=identity, candidate_objectives=means,
                      candidate_components=candidate_components,
                      component_scope='mean over clean validation graphs and five fits; weighted size/entropy',
                      empty_mask_ce=empty_ce, candidate_informative_share=shares,
                      admissible=admissible, pg_degenerate=degenerate,
                      admissibility=(f'masked CE below the no-edge CE and at least {PG_ADMISSIBLE_SHARE} of '
                                     f'validation graphs with >= top_k ({cfg.top_k}) buses above '
                                     f'{SCORE_FLOOR} and a nonconstant bus vector'),
                      selected_grid_index=selected,
                      selection=('mean clean-validation objective over five fits among admissible '
                                 'candidates; grid order breaks ties'),
                      repetitions=REPETITIONS))
    return candidates[selected]


class MaskCache:
    """Single-writer compressed NPZ shards committed by an atomic parquet index.

    Orphaned shards after interruption are ignored; interrupted work can rerun.
    Every shard retains actual edge_index. Dataset/feeder provenance remains in
    the upstream manifest; the index preserves base_id/config/true_zone/hash.
    No pickle/object arrays. A shard is flushed at the configured size or by
    flush(); cache_masks flushes at each completed input as well.
    """
    def __init__(self, cfg, identity):
        cfg.make_dirs()
        self.folder = Path(cfg.dirs['cache']) / 'masks'
        self.folder.mkdir(exist_ok=True)
        self.path = self.folder / 'index.parquet'
        self.shard_size = explain_settings(cfg)['shard_size']
        manifest = self.folder / 'identity.json'
        identity = json.loads(json.dumps(identity))
        if manifest.exists() and json.loads(manifest.read_text()) != identity:
            raise ValueError('Mask cache identity changed; use a new output directory')
        _atomic_json(manifest, identity)
        self.index = pd.read_parquet(self.path) if self.path.exists() else pd.DataFrame()
        self.rows = {} if self.index.empty else {tuple(row[k] for k in KEYS): row
                                                for row in self.index.to_dict('records')}
        self.pending = []

    def contains(self, key, input_hash=None):
        row = self.rows.get(tuple(key))
        if row is None:
            return False
        if input_hash is not None and row['input_hash'] != input_hash:
            raise ValueError('Cached input changed; use a new output directory')
        if row.get('shard') and not (self.folder / row['shard']).is_file():
            raise ValueError('Cached mask shard missing')
        return True

    def add(self, record):
        key = tuple(record[k] for k in KEYS)
        if self.contains(key, record['input_hash']):
            return False
        check_arc_alignment(record['edge_index'], record['raw_arc_mask'])
        expected = edge_to_bus(record['raw_arc_mask'], record['edge_index'], len(record['bus_scores']))
        # _result stores edge_to_bus(...) cast to float32; compare in that dtype. A float64 rtol
        # check failed on float32 subnormal scores (first full run, 18 Nov 2026).
        if not np.array_equal(record['bus_scores'], expected.astype(record['bus_scores'].dtype)):
            raise ValueError('Bus scores disagree with edge_to_bus')
        self.pending.append(record)
        self.rows[key] = record
        if len(self.pending) >= self.shard_size:
            self.flush()
        return True

    def flush(self):
        if not self.pending:
            return
        # Different graph sizes are valid for isolation diagnostics: individual
        # array keys avoid object arrays and ragged stacking.
        arrays, rows = {}, []
        for i, record in enumerate(self.pending):
            row = {k: v for k, v in record.items() if k not in ('raw_arc_mask', 'bus_scores', 'edge_index')}
            row['offset'] = i
            for key in ('raw_arc_mask', 'bus_scores', 'edge_index'):
                arrays[f'{key}_{i}'] = record[key]
            rows.append(row)
        # Monotonic committed shard IDs; safely replace a same-ID orphan.
        number = 0 if self.index.empty else int(self.index['shard_number'].max()) + 1
        name = f'masks_{number:06d}.npz'
        temp = self.folder / (name + '.tmp')
        with temp.open('wb') as handle:
            np.savez_compressed(handle, **arrays)
        os.replace(temp, self.folder / name)
        for row in rows:
            row.update(shard=name, shard_number=number)
        index = pd.concat([self.index, pd.DataFrame(rows)], ignore_index=True)
        temp_index = self.path.with_suffix('.parquet.tmp')
        index.to_parquet(temp_index, index=False)
        os.replace(temp_index, self.path)
        self.index = index
        self.rows.update({tuple(row[k] for k in KEYS): row for row in rows})
        self.pending = []

    def load(self, key):
        """Return one full record; arrays preserve the original contract order."""
        self.flush()
        row = dict(self.rows[tuple(key)])
        with np.load(self.folder / row['shard'], allow_pickle=False) as shard:
            for name in ('raw_arc_mask', 'bus_scores', 'edge_index'):
                row[name] = shard[f'{name}_{row["offset"]}'].copy()
        check_arc_alignment(row['edge_index'], row['raw_arc_mask'])
        return row


def cache_masks(cfg, model, graphs, pg_fits, base_indices, progress=None):
    """Cache both methods, five repeats for each supplied graph, skipping hits.

    base_indices maps base_id to its stable position in the frozen manifest;
    never enumerate an explanation subset to derive seeds. Conditions use
    config.CONDITIONS order. q is graph.rep (clean/topology must be zero).
    Returns the parquet index as a DataFrame. PG networks must belong to model.
    Optional progress(stage) runs synchronously every 100 completed inputs, after
    cache.flush(); its failure stops before the next input. Per-mask timings exclude it.
    """
    if len(pg_fits) != REPETITIONS or sorted(f['r'] for f in pg_fits) != list(range(REPETITIONS)):
        raise ValueError('Exactly five independently fitted PG networks are required')
    model_hash = _weights(model)
    if any(f['explainer'].model is not model or f['model_hash'] != model_hash for f in pg_fits):
        raise ValueError('PG fits do not match the frozen model')
    settings = explain_settings(cfg)
    identity = dict(schema=1, versions=VERSIONS, model=model_hash, settings=settings, root_seed=cfg.root_seed,
                    pg_fits=[dict(r=f['r'], seed=f['seed'], weights=_weights(f['explainer'].algorithm))
                             for f in sorted(pg_fits, key=lambda f: f['r'])])
    cache = MaskCache(cfg, identity)
    graphs = list(graphs)
    validate_graphs(graphs)
    for done, graph in enumerate(graphs):
        if done and done % 250 == 0:
            print(f'{time.strftime("%H:%M:%S")} explanations: {done}/{len(graphs)} inputs', flush=True)
        base_id, condition = graph.base_id, graph.condition
        q = int(getattr(graph, 'rep', 0))
        base_index = base_indices[base_id]
        if type(base_index) is not int or base_index < 0 or q < 0 or condition not in CONDITIONS:
            raise ValueError('Invalid base index, condition, or perturbation repeat')
        if condition in ('clean', 'case1', 'case2') and q != 0:
            raise ValueError('Clean/topology inputs have q=0')
        input_hash = hashlib.sha256(json.dumps([_graph_hash(graph), base_index,
                                                getattr(graph, 'config', 'nominal')]).encode()).hexdigest()
        metadata = dict(base_id=base_id, condition=condition, q=q, base_index=base_index,
                        config=getattr(graph, 'config', 'nominal'), input_hash=input_hash)
        for r in range(REPETITIONS):
            for method in ('gnnexplainer', 'pgexplainer'):
                key = (method, base_id, condition, q, r)
                if cache.contains(key, input_hash):
                    continue
                result = (explain_gnn(cfg, model, graph, base_index, CONDITIONS.index(condition), q, r)
                          if method == 'gnnexplainer' else explain_pg(next(f for f in pg_fits if f['r'] == r), graph))
                cache.add(dict(**result, **metadata, r=r, explainer=method))
        cache.flush()
        if progress is not None and (done + 1) % 100 == 0:
            progress(f'explanations-{done + 1}-of-{len(graphs)}')
    return cache.index.copy()


def check_mask_gradients(model, graph):
    """Require a finite nonzero CE gradient on actual physical edge masks."""
    x, edges, batch = _inputs(model, graph)
    with _frozen(model), _physical_edges(model, edges):
        target = _prediction(model, x, edges, batch)
        mask = torch.nn.Parameter(torch.zeros(edges.size(1), device=x.device))
        set_masks(model, mask, edges, apply_sigmoid=True)
        logits = model(x, edges, batch)
        loss = F.cross_entropy(logits, target)
        if not loss.requires_grad:
            raise ValueError('Predictor has no differentiable physical mask path')
        grad, = torch.autograd.grad(loss, mask, allow_unused=True)
        if grad is None or not bool(torch.isfinite(grad).all()) or not bool((grad != 0).any()):
            raise ValueError('No finite nonzero gradient reaches physical edge masks')
    return dict(max_abs_gradient=float(grad.abs().max()), nonzero_arcs=int((grad != 0).sum()))


def check_no_added_edges(model, graph):
    """Observe propagation, including any internal self-loop construction."""
    x, edges, batch = _inputs(model, graph)
    with _frozen(model):
        _prediction(model, x, edges, batch)
    return True


def check_pg_determinism(fit, graph):
    first, second = explain_pg(fit, graph), explain_pg(fit, graph)
    if not np.array_equal(first['raw_arc_mask'], second['raw_arc_mask']):
        raise ValueError('Repeated inference from the same PG fit changed masks')
    return True


def check_gnn_variation(cfg, model, graph, base_index=0, condition_index=0, q=0):
    records = [explain_gnn(cfg, model, graph, base_index, condition_index, q, r) for r in range(REPETITIONS)]
    masks = np.stack([row['raw_arc_mask'] for row in records])
    variation = float(np.max(np.ptp(masks, axis=0)))
    if not variation > 0:
        raise ValueError('No GNNExplainer variation across independent repetitions')
    return dict(max_arc_range=variation, seeds=[row['seed'] for row in records])


def check_leaf_isolated(cfg, model, graph, pg_fit, node=None):
    """Synthetic diagnostic: leaf finite; isolate that bus, zero incident score.

    Removing arcs does not create an electrically valid feeder case. Retained
    root sensitivity is reported as a logit change after changing isolated x.
    """
    validate_graphs([graph])
    degree = torch.bincount(graph.edge_index[0], minlength=graph.num_nodes)
    if node is None:
        leaves = (degree == 1).nonzero().flatten()
        if not leaves.numel():
            raise ValueError('Diagnostic requires a leaf node')
        node = int(leaves[0])
    if int(degree[node]) != 1:
        raise ValueError('Requested diagnostic bus must be a leaf')
    isolated = graph.clone()
    isolated.edge_index = graph.edge_index[:, (graph.edge_index != node).all(0)].clone()
    changed = isolated.clone()
    changed.x[node] += .1
    scores = {}
    for name, sample in (('leaf', graph), ('isolated', isolated)):
        check_no_added_edges(model, sample)
        for method, record in (('gnn', explain_gnn(cfg, model, sample, 0, 0)),
                               ('pg', explain_pg(pg_fit, sample))):
            if name == 'isolated' and record['bus_scores'][node] != 0:
                raise ValueError('Isolated bus has nonzero incident-edge attribution')
            scores[f'{name}_{method}_score'] = float(record['bus_scores'][node])
    with _frozen(model), torch.no_grad():
        outputs = []
        for sample in (isolated, changed):
            x, edges, batch = _inputs(model, sample)
            _prediction(model, x, edges, batch)
            outputs.append(model(x, edges, batch))
        scores['isolated_root_logit_change'] = float((outputs[1] - outputs[0]).abs().max())
    return dict(node=node, **scores)
