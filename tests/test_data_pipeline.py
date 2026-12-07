"""Checks for feeder.py, simulate.py and data.py (P3-03). Run from personal_workspace/src:
../.venv-ml/bin/python -m pytest ../tests/test_data_pipeline.py -q
"""
import csv
import json
from pathlib import Path

import numpy as np
import pytest

from thesis.config import CONDITIONS, LOSS_LEVELS, make_config
from thesis.data import build_graphs, fit_normalizer, loss_order, select_explanation_sample, split_manifest
from thesis.feeder import build_feeder
from thesis.simulate import build_manifest, run_simulations

WS = Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def setup(tmp_path_factory):
    cfg = make_config('smoke', out_dir=tmp_path_factory.mktemp('run'), feeder_dir=WS / 'feeders/ieee123')
    feeder = build_feeder(cfg)
    manifest = split_manifest(cfg, build_manifest(cfg, feeder))
    return cfg, feeder, manifest


def test_feeder_matches_t4_and_t14(setup):
    _, f, _ = setup
    assert f.n == 130 and all(len(a) == 129 for a in f.adjacencies.values())
    zones = json.loads((WS / 'tests/fixtures/topology/nominal_zone_map.json').read_text())['bus_to_anchor']
    assert all(f.anchors[f.zone_of_bus[f.index(b)]] == a for b, a in zones.items())
    for r in csv.DictReader(open(WS / 'tests/fixtures/topology/bus_exposure.csv')):
        case, i = {'P12_case1': 'case1', 'P12_case2': 'case2'}[r['case']], f.index(r['bus'])
        assert bool(int(r['rerouted'])) == bool(f.exposure[case]['rerouted'][i])
        assert bool(int(r['switch_2hop'])) == bool(f.exposure[case]['near_switch'][i])


def test_edge_index_contract(setup):
    _, f, _ = setup
    for ei in f.edge_index.values():
        assert (ei[:, 0::2] == ei[::-1, 1::2]).all() and (ei[0, 0::2] < ei[1, 0::2]).all()


def test_full_manifest_and_split():
    cfg = make_config('full', out_dir=Path('/tmp/unused'), feeder_dir=WS / 'feeders/ieee123')
    f = build_feeder(cfg)
    m = split_manifest(cfg, build_manifest(cfg, f))
    assert len(m) == 2220 and m['base_scenario_id'].is_unique
    share = m['split'].value_counts(normalize=True)
    assert abs(share['train'] - .70) < .01 and abs(share['test'] - .15) < .01
    assert (m[m.split == 'test'].groupby('zone').size() >= cfg.explain_per_zone).all()


def test_simulation_and_graphs(setup):
    cfg, f, m = setup
    vn, sn = run_simulations(cfg, f, m, 'nominal')
    ok = (sn['status'] == 'ok').to_numpy()
    assert ok.mean() > 0.95
    assert set(sn.loc[~ok, 'exclusion_reason']) <= {'fault_without_effect', 'fault_without_current'}
    norm = fit_normalizer(f, vn[(m['split'] == 'train').to_numpy() & ok])
    vols = {'ids': m['base_scenario_id'].tolist(), 'nominal': vn}
    for c in ('case1', 'case2'):
        vols[c] = run_simulations(cfg, f, m, c)[0]
    test = m[m['split'] == 'test']
    graphs = build_graphs(cfg, f, test, vols, norm, CONDITIONS)
    clean = {g.base_id: g for g in graphs if g.condition == 'clean'}
    for g in graphs:
        assert g.x.shape == (130, 13) and np.isfinite(g.x.numpy()).all()
        unmeasured = g.x[:, 12] == 0
        assert float(g.x[unmeasured, :9].abs().sum()) == 0
        if g.condition in LOSS_LEVELS:
            assert int(g.x[:, 12].sum()) == 25 - LOSS_LEVELS[g.condition]
        if g.condition in ('case1', 'case2'):
            assert (g.edge_index.numpy() == f.edge_index[g.condition]).all()
        else:
            assert (g.edge_index.numpy() == f.edge_index['nominal']).all()
        assert g.y.item() == clean[g.base_id].y.item()  # labels frozen across conditions
    sample = select_explanation_sample(cfg, m, ok)
    assert sample == select_explanation_sample(cfg, m, ok)


def test_nested_loss_sets(setup):
    cfg, f, _ = setup
    order = loss_order(cfg, f, 7, 0)
    sets = [set(order[:k]) for k in sorted(LOSS_LEVELS.values())]
    assert sets[0] <= sets[1] <= sets[2]


def test_expansion_guard_and_recovery_fields(setup):
    cfg, f, m = setup
    with pytest.raises(NotImplementedError):
        build_manifest(make_config('smoke', out_dir=cfg.out_dir, feeder_dir=cfg.feeder_dir, dev_extra_draws=1), f)
    _, status = run_simulations(cfg, f, m.head(8), 'nominal')
    ok = status[status['status'] == 'ok']
    assert (ok['recovery_error_pu'] <= 1e-5).all() and ok['fault_connections'].str.len().gt(0).all()
    assert np.allclose(ok['fault_resistance_readback_ohm'], m.head(8).set_index('base_scenario_id')
                       .loc[ok['base_scenario_id'], 'fault_resistance_ohm'])


def test_simulation_cache_identity(tmp_path):
    from thesis import pipeline
    cfg = make_config('smoke', out_dir=tmp_path / 'run', feeder_dir=WS / 'feeders/ieee123', zones=('1', '6'))
    feeder = pipeline.setup(cfg)
    pipeline.simulate(cfg, feeder)
    pipeline.simulate(cfg, feeder)                       # same configuration: cache reused
    other = make_config('smoke', out_dir=tmp_path / 'run', feeder_dir=WS / 'feeders/ieee123', zones=('1', '6'),
                        root_seed=1)
    with pytest.raises(ValueError):
        pipeline.setup(other)                            # another configuration in the same folder
    import shutil
    shutil.copy(tmp_path / 'run/manifest/config.json', tmp_path / 'saved.json')
    (tmp_path / 'run/manifest/config.json').unlink()      # even without the config guard
    with pytest.raises(ValueError):
        pipeline.simulate(other, feeder)                  # the simulation identity rejects it
