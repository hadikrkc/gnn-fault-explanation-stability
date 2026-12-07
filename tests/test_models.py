"""Synthetic compatibility checks. Illustrative, not experimental results.

Run with pytest, or directly with the project ML Python when pytest is absent.
"""
import ast
import json
from pathlib import Path
import tempfile
import sys

# Direct-script fallback when pytest is absent.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

import numpy as np
import torch
from torch_geometric.data import Batch, Data
from torch_geometric.explain.algorithm.utils import clear_masks, set_masks

from thesis.config import make_config, torch_seed
from thesis.models import (GATv2, MLP, MajorityClass, classification_metrics,
                           evaluate, median_validation_fit, model_settings,
                           predict, prediction_table, train_models, validate_graphs)


ZONES = torch.arange(130) % 25  # synthetic zone map covering all 25 zones


def graph(index=0, label=0, condition='clean'):
    # A connected tree: 130 nodes and 129 undirected adjacencies. Every reverse
    # arc follows its forward arc, and adjacencies are canonical and sorted.
    generator = torch.Generator().manual_seed(1000 + index)
    pairs = [(i, i + 1) for i in range(129)]
    arcs = [arc for a, b in pairs for arc in ((a, b), (b, a))]
    x = torch.randn(130, 13, generator=generator)
    x[:, 9:12] = 1
    x[:, 12] = 0
    x[torch.arange(0, 125, 5), 12] = 1
    x[x[:, 12] == 0, :9] = 0
    return Data(x=x, edge_index=torch.tensor(arcs, dtype=torch.long).t().contiguous(),
                y=torch.tensor([label]), fault_bus=index % 130, base_id=f'synthetic-{index}',
                condition=condition, rep=0, config='nominal')


def fails(call, message):
    try:
        call()
    except ValueError:
        return
    raise AssertionError(message)


def test_contract_and_baselines():
    torch.set_num_threads(1)
    graphs = [graph(0, 2), graph(1, 3)]
    validate_graphs(graphs, clean_only=True)
    assert graphs[0].edge_index.shape == (2, 258)
    assert int(graphs[0].x[:, 12].sum()) == 25
    assert len(set(graphs[0].edge_index.flatten().tolist())) == 130
    # A chain connects all vertices without a cycle.
    assert torch.equal(graphs[0].edge_index[0, ::2], torch.arange(129))
    batch = Batch.from_data_list(graphs)
    for model in (GATv2(ZONES, width=8), MLP(width=8), MajorityClass([3, 2, 3, 2])):
        model.eval()
        output = model(batch.x, batch.edge_index, batch.batch)
        assert output.shape == (2, 25) and torch.isfinite(output).all()
        singles = torch.cat([model(g.x, g.edge_index, None) for g in graphs])
        assert torch.allclose(output, singles, atol=1e-6)
    mlp = MLP(width=8).eval()
    assert torch.equal(mlp(batch.x, batch.edge_index, batch.batch),
                       mlp(batch.x, torch.empty(2, 0, dtype=torch.long), batch.batch))
    majority = MajorityClass([3, 2, 3, 2])
    assert int(majority.zone) == 2
    y, logits = predict(majority, graphs)
    assert np.array_equal(y, [2, 3]) and np.array_equal(logits.argmax(1), [2, 2])
    metrics = classification_metrics([2, 3], logits)
    assert metrics['accuracy'] == 0.5
    assert abs(metrics['macro_f1'] - (2 / 3) / 25) < 1e-10
    broken = graph()
    broken.edge_index[:, [1, 3]] = broken.edge_index[:, [3, 1]]
    fails(lambda: validate_graphs([broken]), 'Misaligned reverse arcs accepted')
    broken = graph()
    broken.edge_index[:, :2] = 0
    fails(lambda: validate_graphs([broken]), 'Self-loop accepted')
    fails(lambda: validate_graphs([graph(condition='noise_3')], clean_only=True),
          'Perturbed validation accepted')


def test_leaf_isolated_and_mask_gradients():
    torch.manual_seed(10)
    g = graph()
    model = GATv2(ZONES, width=8, heads=2, dropout=0).eval()
    # Inspect actual convolution-returned arcs, including the degree-one leaf.
    for conv, features in ((model.conv1, g.x), (model.conv2, torch.ones(130, 8))):
        assert conv.add_self_loops is False
        _, (used_edges, weights) = conv(features, g.edge_index, return_attention_weights=True)
        assert torch.equal(used_edges, g.edge_index)
        assert weights.shape[0] == 258 and torch.isfinite(weights).all()
    assert int((g.edge_index[1] == 129).sum()) == 1
    assert torch.isfinite(model(g.x, g.edge_index)).all()
    # A differentiable edge mask must change actual message passing.
    mask = torch.full((258,), 0.5, requires_grad=True)
    set_masks(model, mask, g.edge_index, apply_sigmoid=False)
    masked = model(g.x, g.edge_index)
    masked.square().sum().backward()
    assert mask.grad is not None and torch.isfinite(mask.grad).all()
    assert float(mask.grad.abs().sum()) > 0
    clear_masks(model)
    assert not torch.allclose(masked, model(g.x, g.edge_index))
    # Remove the final adjacency in both directions, deliberately isolating 129.
    isolated = g.clone()
    isolated.edge_index = isolated.edge_index[:, :-2]
    validate_graphs([isolated])
    assert not bool((isolated.edge_index == 129).any())
    # Every physical incident mask is absent: derived incident attribution is 0.
    incident_score = torch.zeros(130)
    incident_score.index_add_(0, isolated.edge_index[0], torch.ones(256))
    assert incident_score[129] == 0
    conv_out, (used_edges, _) = model.conv1(isolated.x, isolated.edge_index,
                                         return_attention_weights=True)
    assert torch.equal(used_edges, isolated.edge_index)
    assert torch.equal(conv_out[129], torch.zeros(8))
    assert model.root1(isolated.x)[129].abs().sum() > 0
    features = isolated.x.detach().clone().requires_grad_(True)
    logits = model(features, isolated.edge_index)
    assert logits.shape == (1, 25) and torch.isfinite(logits).all()
    # Zone max pooling passes gradient only through each zone's top bus, so the
    # root path is checked on the isolated bus's own pre-pooling score.
    model.node_scores(features, isolated.edge_index)[129].backward()
    assert float(features.grad[129].abs().sum()) > 0  # root survives isolation
    # Also inspect the second layer: it cannot reintroduce edges either.
    _, (used_edges, _) = model.conv2(torch.ones(130, 8), isolated.edge_index,
                                    return_attention_weights=True)
    assert torch.equal(used_edges, isolated.edge_index)
    # All nodes isolated is an additional finite-output/root-path check.
    assert torch.isfinite(model(g.x, torch.empty(2, 0, dtype=torch.long))).all()


def test_median_and_settings():
    fits = [dict(seed_index=i, val_macro_f1=s) for i, s in enumerate([0.9, 0.1, 0.5])]
    assert median_validation_fit(fits)['seed_index'] == 2
    fits[0]['val_macro_f1'] = 0.5
    assert median_validation_fit(fits)['seed_index'] == 0
    cfg = make_config('smoke')
    settings = model_settings(cfg)
    assert settings['epochs'] == 5 and len(settings['grid']) == 1
    fails(lambda: model_settings(make_config(model={'grid': 'invalid'})), 'Bad grid accepted')
    fails(lambda: model_settings(make_config(model={'typo': 1})), 'Unknown setting accepted')


def test_training_artifacts_and_repeatability():
    torch.set_num_threads(1)
    training = [graph(i, i % 2) for i in range(4)]
    validation = [graph(10 + i, i % 2) for i in range(2)]
    with tempfile.TemporaryDirectory() as tmp:
        cfg = make_config('smoke', out_dir=Path(tmp) / 'a',
                          model={'epochs': 5, 'grid': 'minimal', 'patience': 1, 'min_delta': 1.0})
        result = train_models(cfg, training, validation, ZONES)
        manifest = json.loads((cfg.dirs['manifest'] / 'model_grid.json').read_text())
        assert manifest['train_ids'] == [g.base_id for g in training]
        assert manifest['val_ids'] == [g.base_id for g in validation]
        assert len(manifest['seeds']) == 6
        assert not any('test' in key for key in manifest)
        for kind, model_key in (('gatv2', 0), ('mlp', 1)):
            assert len(result[kind]) == 3
            for i, fit in enumerate(result[kind]):
                assert fit['seed'] == torch_seed(cfg, 'model', i, model_key, 0, 0)
                assert len(fit['history']) == 2
                scores = [entry['macro_f1'] for entry in fit['history']]
                assert fit['best_epoch'] == scores.index(max(scores)) + 1
                assert evaluate(fit['model'], validation)['macro_f1'] == fit['val_macro_f1']
                checkpoint = torch.load(fit['checkpoint'], weights_only=True)
                assert checkpoint['best_epoch'] == fit['best_epoch']
                assert all(torch.equal(value.cpu(), checkpoint['state_dict'][key])
                           for key, value in fit['model'].state_dict().items())
        assert result['explanation_model'] is median_validation_fit(result['gatv2'])['model']
        selection = json.loads((cfg.dirs['manifest'] / 'model_selection.json').read_text())
        assert selection['explanation_seed_index'] == result['explanation_fit']['seed_index']
        # Re-running from identical named seeds yields identical best weights.
        repeat_cfg = make_config('smoke', out_dir=Path(tmp) / 'b', model=cfg.model)
        repeated = train_models(repeat_cfg, training, validation, ZONES)
        for kind in ('gatv2', 'mlp'):
            for a, b in zip(result[kind], repeated[kind]):
                assert a['history'] == b['history']
                assert all(torch.equal(value, b['model'].state_dict()[key])
                           for key, value in a['model'].state_dict().items())
        # Held-out graphs enter only the post-selection evaluation helper.
        table = prediction_table(result, [graph(20, 0), graph(21, 1)])
        assert len(table) == 7 and set(table.kind) == {'gatv2', 'mlp', 'majority'}
        assert np.isfinite(table[['accuracy', 'macro_f1', 'inference_seconds']].values).all()
        fails(lambda: train_models(cfg, training, [training[0]], ZONES), 'Split leakage accepted')
        fails(lambda: train_models(cfg, training, [graph(10, condition='noise_3')], ZONES),
              'Perturbed selection accepted')


def test_module_import_contract():
    path = Path(__file__).resolve().parents[1] / 'src/thesis/models.py'
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            modules = [node.module]
        else:
            continue
        assert all(name.split('.')[0] in ('copy', 'json', 'pathlib', 'time', 'numpy', 'pandas',
                                          'torch', 'torch_geometric') or name == 'thesis.config'
                   for name in modules)


if __name__ == '__main__':
    tests = [value for name, value in list(globals().items()) if name.startswith('test_')]
    for test in tests:
        test()
        print(f'PASS {test.__name__}')
    print(f'{len(tests)} synthetic compatibility tests passed; not experimental results.')
