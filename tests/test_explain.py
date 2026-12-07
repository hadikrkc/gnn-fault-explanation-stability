"""P3-05 compatibility checks; synthetic/development, not experimental results.

Run from personal_workspace/src with the project's .venv-ml Python and pytest.
"""
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv, global_mean_pool

from thesis.config import CONDITIONS, make_config, torch_seed
from thesis.explain import (KEYS, informative, REPETITIONS, MaskCache, cache_masks, check_arc_alignment,
                            check_gnn_variation, check_leaf_isolated, check_mask_gradients,
                            check_no_added_edges, check_pg_determinism, explain_gnn, explain_pg,
                            explain_settings, fit_pgexplainers)
from thesis.metrics import edge_to_bus
from thesis.models import GATv2, MLP

WS = Path(__file__).resolve().parents[1]


class OtherModel(nn.Module):
    """Different PyG layer plus bus embedding: tests the model-call contract."""
    def __init__(self, loops=False):
        super().__init__()
        self.bus_embedding = nn.Embedding(130, 4)
        self.conv = GCNConv(17, 8, add_self_loops=loops, normalize=False)
        self.root = nn.Linear(17, 8)
        self.head = nn.Linear(8, 25)
        self.dropout = nn.Dropout(.4)

    def forward(self, x, edge_index, batch):
        bus = torch.arange(x.size(0), device=x.device) % 130
        h = torch.cat([x, self.bus_embedding(bus)], dim=1)
        h = torch.tanh(self.conv(h, edge_index) + self.root(h))
        return self.head(global_mean_pool(self.dropout(h), batch))


def graph(base_id='a', shift=0):
    generator = torch.Generator().manual_seed(37)
    pairs = [(i, i + 1) for i in range(129)]
    edges = torch.tensor([arc for i, j in pairs for arc in ((i, j), (j, i))]).t().contiguous()
    return Data(x=torch.randn(130, 13, generator=generator) + shift, edge_index=edges,
                y=torch.tensor([24]), base_id=base_id, condition='clean', rep=0, config='nominal')


@pytest.fixture(scope='module')
def fitted(tmp_path_factory):
    torch.set_num_threads(1)
    torch.manual_seed(22)
    model = OtherModel()
    model.train()
    cfg = make_config('smoke', out_dir=tmp_path_factory.mktemp('explain'),
                      explain={'gnn_epochs': 3, 'pg_epochs': 2,
                               'pg_grid': [{}, {'lr': .001}], 'shard_size': 4})
    train, val = [graph('train_a'), graph('train_b', .2)], [graph('val', -.1)]
    before = {key: value.clone() for key, value in model.state_dict().items()}
    fits = fit_pgexplainers(cfg, model, train, val)
    assert len(fits) == 5
    assert model.training and all(p.requires_grad for p in model.parameters())
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())
    return cfg, model, fits, train, val


def test_settings_and_api(fitted):
    cfg, _, fits, _, _ = fitted
    assert explain_settings(make_config('smoke'))['gnn_epochs'] == 20
    assert explain_settings(make_config())['gnn_epochs'] == 100
    assert REPETITIONS == 5 and cfg.explain_repeats == 5
    for invalid in ({'typo': 1}, {'gnn_epochs': 0}, {'gnn_lr': float('nan')},
                    {'pg_grid': [{'typo': 1}]}, {'pg_grid': []},
                    {'pg_grid': [{'temp': [5, 0]}]}, {'pg_grid': [{'bias': .5}]}):
        with pytest.raises(ValueError):
            explain_settings(replace(cfg, explain=invalid))
    for fit in fits:
        explainer = fit['explainer']
        assert explainer.model_config.mode.value == 'multiclass_classification'
        assert explainer.model_config.task_level.value == 'graph'
        assert explainer.model_config.return_type.value == 'raw'
        assert explainer.explanation_type.value == 'phenomenon'
        assert explainer.node_mask_type is None and explainer.edge_mask_type.value == 'object'
        assert fit['seed'] == torch_seed(cfg, 'pgexplainer', fit['r'], fit['grid_index'])
        assert fit['fit_seconds'] > 0 and fit['validation_seconds'] > 0
    timing = pd.read_csv(cfg.dirs['logs'] / 'pg_fitting.csv')
    assert len(timing) == 10 and timing['fit_seconds'].gt(0).all()
    columns = ['validation_ce', 'validation_size', 'validation_entropy']
    assert np.isfinite(timing[columns]).all().all()
    assert np.allclose(timing[columns].sum(axis=1), timing.validation_objective)
    selection = json.loads((cfg.dirs['manifest'] / 'pg_selection.json').read_text())
    objectives, ok = selection['candidate_objectives'], selection['admissible']
    pool = [i for i, a in enumerate(ok) if a] or list(range(len(objectives)))
    assert selection['selected_grid_index'] == min(pool, key=objectives.__getitem__)
    assert selection['pg_degenerate'] == (not ok[selection['selected_grid_index']])
    for comps, share, a in zip(selection['candidate_components'], selection['candidate_informative_share'], ok):
        assert a == (comps['validation_ce'] < selection['empty_mask_ce'] and share >= .5)
    for i, components in enumerate(selection['candidate_components']):
        assert sum(components.values()) == pytest.approx(selection['candidate_objectives'][i])
        for col in columns:
            assert components[col] == pytest.approx(timing[timing.grid_index == i][col].mean())
            assert np.allclose(timing[timing.grid_index == i]['candidate_' + col], components[col])
    assert len({id(f['explainer'].algorithm.mlp) for f in fits}) == 5
    states = [torch.cat([p.detach().flatten() for p in f['explainer'].algorithm.parameters()]) for f in fits]
    assert any(not torch.equal(states[0], s) for s in states[1:])


def test_masks_targets_frozen_weights_and_repetitions(fitted):
    cfg, model, fits, _, _ = fitted
    sample = graph('test')
    before = {key: value.clone() for key, value in model.state_dict().items()}
    # Existing gradients and mixed requires_grad settings must survive.
    first = next(model.parameters())
    first.grad = torch.ones_like(first)
    first.requires_grad_(False)
    try:
        model.eval()
        with torch.no_grad():
            predicted = int(model(sample.x, sample.edge_index, torch.zeros(130, dtype=torch.long)).argmax(-1))
        model.train()
        sample.y.fill_((predicted + 1) % 25)
        state = torch.random.get_rng_state().clone()
        record = explain_gnn(cfg, model, sample, 17, 0, r=3)
        assert torch.equal(state, torch.random.get_rng_state())
        assert record['seed'] == torch_seed(cfg, 'gnnexplainer', 17, 0, 0, 3)
        assert record['target_zone'] == record['predicted_zone'] == predicted
        assert record['true_zone'] == (predicted + 1) % 25
        assert record['raw_arc_mask'].shape == (258,)
        assert record['raw_arc_mask'].dtype == record['bus_scores'].dtype == np.float32
        assert record['runtime'] > 0
        assert record['final_loss'] == pytest.approx(record['prediction_ce'] + record['size_loss'] + record['entropy_loss'])
        assert record['zero_arcs'] == int((record['raw_arc_mask'] == 0).sum())
        assert all(np.isfinite(record[c]) for c in ('final_loss', 'prediction_ce', 'size_loss', 'entropy_loss'))
        assert check_arc_alignment(sample.edge_index, record['raw_arc_mask'], record['edge_index'])
        assert np.array_equal(record['raw_arc_mask'], explain_gnn(cfg, model, sample, 17, 0, r=3)['raw_arc_mask'])
        variation = check_gnn_variation(cfg, model, sample, base_index=17)
        assert variation['max_arc_range'] > 0 and len(set(variation['seeds'])) == 5
        assert check_mask_gradients(model, sample)['nonzero_arcs'] > 0
        assert check_no_added_edges(model, sample)
        assert check_pg_determinism(fits[0], sample)
        pg = explain_pg(fits[0], sample)
        assert pg['target_zone'] == predicted and pg['runtime'] > 0
        # The installed PG phenomenon API target is metadata, not conditioning.
        explainer = fits[0]['explainer']
        model.eval()
        batch = torch.zeros(130, dtype=torch.long)
        with torch.no_grad():
            a = explainer(sample.x, sample.edge_index, batch=batch, target=torch.tensor([0])).edge_mask
            b = explainer(sample.x, sample.edge_index, batch=batch, target=torch.tensor([24])).edge_mask
        model.train()
        assert torch.equal(a, b)
        with pytest.raises(TypeError):
            explain_pg(fits[0], sample, target=0)
        assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())
        assert model.training and not first.requires_grad
        assert torch.equal(first.grad, torch.ones_like(first))
    finally:
        first.requires_grad_(True)
        first.grad = None


def test_reverse_arcs_leaf_isolated_and_generic_models(fitted):
    cfg, model, fits, _, _ = fitted
    sample = graph()
    mask = np.arange(258, dtype=np.float32) / 258
    assert check_arc_alignment(sample.edge_index, mask)
    score = edge_to_bus(mask, sample.edge_index.numpy(), 130)
    assert score[0] == pytest.approx((mask[0] + mask[1]) / 2)
    assert score[1] == pytest.approx((mask[0] + mask[1] + mask[2] + mask[3]) / 4)
    bad = sample.edge_index.clone()
    bad[:, [1, 3]] = bad[:, [3, 1]]
    with pytest.raises(ValueError, match='Reverse arcs'):
        check_arc_alignment(bad, mask)
    with pytest.raises(ValueError, match='arc order'):
        check_arc_alignment(sample.edge_index, mask, bad)
    result = check_leaf_isolated(cfg, model, sample, fits[0], node=129)
    assert result['isolated_gnn_score'] == result['isolated_pg_score'] == 0
    assert result['isolated_root_logit_change'] > 0
    assert np.isfinite(list(result.values())).all()
    # Original thesis architecture too: no dependency on OtherModel internals.
    torch.manual_seed(9)
    gat = GATv2(zone_of_bus=np.arange(130) % 25, width=4, heads=1, dropout=0)
    assert check_mask_gradients(gat, sample)['nonzero_arcs'] > 0
    assert explain_gnn(cfg, gat, sample, 0, 0)['raw_arc_mask'].shape == (258,)
    with pytest.raises(ValueError, match='mask path'):
        check_mask_gradients(MLP(width=4), sample)

    class AddsLoops(OtherModel):
        def forward(self, x, edge_index, batch):
            loops = torch.arange(len(x)).repeat(2, 1)
            return super().forward(x, torch.cat([edge_index, loops], 1), batch)

    with pytest.raises(ValueError, match='self-loops'):
        check_no_added_edges(AddsLoops(), sample)
    with pytest.raises(ValueError, match='self-loops'):
        explain_gnn(cfg, AddsLoops(), sample, 0, 0)


def test_pg_resume_and_clean_development_boundary(fitted, monkeypatch, tmp_path):
    cfg, model, fits, train, val = fitted
    from torch_geometric.explain import PGExplainer
    def forbidden(*args, **kwargs):
        raise AssertionError('Completed PG fit was trained again')
    with monkeypatch.context() as patch:
        patch.setattr(PGExplainer, 'train', forbidden)
        resumed = fit_pgexplainers(cfg, model, train, val)
    for a, b in zip(fits, resumed):
        assert a['seed'] == b['seed'] and a['fit_seconds'] == b['fit_seconds']
        assert np.array_equal(explain_pg(a, val[0])['raw_arc_mask'], explain_pg(b, val[0])['raw_arc_mask'])
    # Re-fitting after GNNExplainer must still backpropagate into PG's MLP.
    # This catches PyG's cleared-but-registered edge-mask Parameter slot.
    explain_gnn(cfg, model, val[0], 0, 0)
    retrained = fit_pgexplainers(replace(cfg, out_dir=tmp_path), model, train, val)
    for a, b in zip(fits, retrained):
        assert np.array_equal(explain_pg(a, val[0])['raw_arc_mask'], explain_pg(b, val[0])['raw_arc_mask'])
    bad = graph('bad')
    bad.condition = 'noise_3'
    with pytest.raises(ValueError, match='clean'):
        fit_pgexplainers(cfg, model, [bad], val)
    with pytest.raises(ValueError, match='overlap'):
        fit_pgexplainers(cfg, model, train, train)
    changed = [g.clone() for g in train]
    changed[0].x[0, 0] += 1
    with pytest.raises(ValueError, match='identity changed'):
        fit_pgexplainers(cfg, model, changed, val)


def test_mask_shards_resume_and_identity(fitted, tmp_path, monkeypatch):
    cfg, model, fits, _, _ = fitted
    cfg = replace(cfg, out_dir=tmp_path)
    sample = graph('cached')
    perturbed = graph('cached', .3)
    perturbed.condition = 'noise_3'
    perturbed.rep = 1
    table = cache_masks(cfg, model, [sample, perturbed], fits, {'cached': 41})
    assert len(table) == 20 and not table.duplicated(KEYS).any()
    assert sorted(table['r'].unique()) == list(range(5))
    assert all((tmp_path / 'cache/masks' / shard).exists() for shard in table.shard)
    for row in table.to_dict('records'):
        assert row['runtime'] > 0
        if row['explainer'] == 'gnnexplainer':
            assert row['seed'] == torch_seed(cfg, 'gnnexplainer', 41, CONDITIONS.index(row['condition']), row['q'], row['r'])
            assert row['final_loss'] == pytest.approx(row['prediction_ce'] + row['size_loss'] + row['entropy_loss'])
        with np.load(tmp_path / 'cache/masks' / row['shard'], allow_pickle=False) as shard:
            mask = shard[f'raw_arc_mask_{row["offset"]}']
            bus = shard[f'bus_scores_{row["offset"]}']
            edges = shard[f'edge_index_{row["offset"]}']
            assert mask.dtype == bus.dtype == np.float32
            assert np.array_equal(edges, sample.edge_index.numpy())
            assert np.allclose(bus, edge_to_bus(mask, edges, 130))
    import thesis.explain as module
    def forbidden(*args, **kwargs):
        raise AssertionError('Cached explanation was recomputed')
    with monkeypatch.context() as patch:
        patch.setattr(module, 'explain_gnn', forbidden)
        patch.setattr(module, 'explain_pg', forbidden)
        resumed = cache_masks(replace(cfg, top_k=10), model, [sample, perturbed], fits, {'cached': 41})
    pd.testing.assert_frame_equal(table, resumed)
    changed = sample.clone()
    changed.x[0, 0] += 1
    with pytest.raises(ValueError, match='input changed'):
        cache_masks(cfg, model, [changed], fits, {'cached': 41})
    with pytest.raises(ValueError, match='input changed'):
        cache_masks(cfg, model, [sample], fits, {'cached': 42})
    with pytest.raises(ValueError, match='identity changed'):
        cache_masks(replace(cfg, explain={**cfg.explain, 'gnn_epochs': 4}), model, [sample], fits, {'cached': 41})
    with pytest.raises(ValueError, match='five'):
        cache_masks(cfg, model, [sample], fits[:2], {'cached': 41})

    # Read full records via public cache API and exercise orphan recovery.
    identity_path = tmp_path / 'cache/masks/identity.json'
    import json
    identity = json.loads(identity_path.read_text())
    cache = MaskCache(cfg, identity)
    key = ('gnnexplainer', 'cached', 'clean', 0, 0)
    record = cache.load(key)
    assert record['raw_arc_mask'].shape == (258,)
    record.update(base_id='another', input_hash='new')
    assert cache.add(record)
    # float32 subnormal masks (first full run) pass the stored-dtype consistency check.
    tiny = dict(record, base_id='subnormal', input_hash='tiny')
    tiny['raw_arc_mask'] = np.full(258, 3e-41, dtype=np.float32)
    tiny['raw_arc_mask'][::7] = 7.1e-43
    tiny['bus_scores'] = edge_to_bus(tiny['raw_arc_mask'], tiny['edge_index'], 130).astype(np.float32)
    assert cache.add(tiny)
    with pytest.raises(ValueError, match='disagree'):
        cache.add(dict(tiny, base_id='wrong', bus_scores=tiny['bus_scores'] * 2))
    cache.pending.pop(); cache.rows.pop(tuple(tiny[k] for k in KEYS))
    cache.flush()
    assert len(pd.read_parquet(cache.path)) == 21


def test_fast_development_feeder_integration(tmp_path):
    from thesis.data import build_graphs, fit_normalizer, split_manifest
    from thesis.feeder import build_feeder
    from thesis.simulate import build_manifest, run_simulations
    cfg = make_config('smoke', out_dir=tmp_path, feeder_dir=WS / 'feeders/ieee123',
                      explain={'gnn_epochs': 2, 'pg_epochs': 1, 'pg_grid': 'minimal'})
    feeder = build_feeder(cfg)
    manifest = split_manifest(cfg, build_manifest(cfg, feeder))
    # Simulate development rows only. No held-out test prediction/mask inspection.
    development = manifest[manifest['split'] != 'test'].copy()
    voltage, status = run_simulations(cfg, feeder, development, 'nominal')
    ok = status['status'].eq('ok').to_numpy()
    norm = fit_normalizer(feeder, voltage[(development['split'] == 'train').to_numpy() & ok])
    valid = development.loc[ok]
    graphs = build_graphs(cfg, feeder, valid, {'ids': development['base_scenario_id'].tolist(),
                                              'nominal': voltage}, norm, ['clean'])
    split = dict(zip(valid.base_scenario_id, valid.split))
    train = [g for g in graphs if split[g.base_id] == 'train'][:2]
    val = [g for g in graphs if split[g.base_id] == 'val'][:1]
    torch.manual_seed(53)
    model = GATv2(zone_of_bus=feeder.zone_of_bus, width=4, heads=1, dropout=0)
    fits = fit_pgexplainers(cfg, model, train, val)
    assert check_pg_determinism(fits[0], val[0])
    assert check_mask_gradients(model, val[0])['nonzero_arcs'] > 0
    assert explain_gnn(cfg, model, val[0], 0, 0)['bus_scores'].shape == (130,)


def test_gnn_logging_preserves_exact_pyg_masks(fitted):
    import thesis.explain as E
    from torch_geometric.explain import GNNExplainer
    cfg, model, _, _, _ = fitted
    sample = graph('logging_equivalence')
    settings = E.explain_settings(cfg)
    for epochs in (1, 3):
        local = replace(cfg, explain={**cfg.explain, 'gnn_epochs': epochs})
        logged = explain_gnn(local, model, sample, 17, 0, r=3)
        x, edges, batch = E._inputs(model, sample)
        with E._frozen(model), E._seeded(logged['seed']):
            target = E._prediction(model, x, edges, batch)
            algorithm = GNNExplainer(epochs, settings['gnn_lr'])
            algorithm.coeffs = {**GNNExplainer.coeffs, 'edge_size': settings['gnn_edge_size'],
                                'edge_ent': settings['gnn_edge_ent'], 'edge_reduction': 'sum'}
            plain = E._explainer(model, algorithm)(x, edges, target=target, batch=batch)
        assert np.array_equal(logged['raw_arc_mask'], plain.edge_mask.detach().cpu().numpy())
        if epochs == 1:
            assert logged['size_loss'] == logged['entropy_loss'] == 0


def test_informative_mask_rule():
    # Collapsed (all numerically zero), saturated (constant) and too-small masks are not informative.
    assert not informative(np.full(130, 1e-39), 5)
    assert not informative(np.ones(130), 5)
    small = np.zeros(130); small[:4] = .9
    assert not informative(small, 5)
    good = np.zeros(130); good[:6] = [.9, .8, .7, .6, .5, .4]
    assert informative(good, 5)
