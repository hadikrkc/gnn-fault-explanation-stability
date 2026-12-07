"""Clean-only prediction models and validation selection (protocol v2 §5).

cfg.model defaults: epochs=200, patience=25, min_delta=0.0 (macro-F1),
batch_size=32, device='cpu', num_threads=1, deterministic=True, grid='small'.
The small grid below fixes width/heads/lr/dropout/weight_decay before fitting;
'minimal' uses its first row. A nonempty list of dictionaries may replace it,
with keys from GRID_DEFAULTS. Unknown keys fail rather than silently default.
Every grid row runs three seeds for each architecture. Select the row by mean
clean-validation macro-F1, ties by row order; retain its three best checkpoints.
Select the explanation fit by median validation macro-F1, ties by seed order.
Checkpoints retain the best macro-F1 (earliest epoch on ties); stop after
patience epochs without an improvement greater than min_delta. The patience
threshold never prevents saving a better checkpoint. Cross-entropy is unweighted.

Public entry points: train_models(cfg, train_graphs, val_graphs, zone_of_bus),
predict(model, graphs, batch_size=32), evaluate(model, graphs), and
prediction_table(result, graphs). train_models never accepts test data. It
records the grid before fitting, checkpoints and histories under cfg.dirs.
Only clean validation affects selection. Results on synthetic/smoke graphs are
compatibility checks, not full experimental results.
"""
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GATv2Conv
from torch_geometric.utils import scatter, to_dense_batch

from thesis.config import N_FEATURES, torch_seed

N_NODES = 130
N_CLASSES = 25
GRID_DEFAULTS = dict(width=32, heads=2, lr=0.001, dropout=0.1, weight_decay=0.0001)
SMALL_GRID = [GRID_DEFAULTS, {**GRID_DEFAULTS, 'lr': 0.003},
              {**GRID_DEFAULTS, 'width': 64},
              {**GRID_DEFAULTS, 'dropout': 0.3, 'weight_decay': 0.001}]
MODEL_DEFAULTS = dict(epochs=200, patience=25, min_delta=0.0, batch_size=32,
                      device='cpu', num_threads=1, deterministic=True, grid='small')


def model_settings(cfg):
    """Return validated effective settings and a fully expanded ordered grid."""
    unknown = set(cfg.model) - set(MODEL_DEFAULTS)
    if unknown:
        raise ValueError(f'Unknown cfg.model keys: {sorted(unknown)}')
    settings = {**MODEL_DEFAULTS, **cfg.model}
    grid = settings['grid']
    if isinstance(grid, str):
        if grid not in ('small', 'minimal'):
            raise ValueError('grid must be small, minimal, or a list of settings')
        grid = SMALL_GRID if grid == 'small' else SMALL_GRID[:1]
    if not isinstance(grid, list) or not grid:
        raise ValueError('grid must be a nonempty list')
    expanded = []
    for row in grid:
        if not isinstance(row, dict) or set(row) - set(GRID_DEFAULTS):
            raise ValueError('Unknown grid keys')
        row = {**GRID_DEFAULTS, **row}
        for key in ('width', 'heads'):
            if type(row[key]) is not int or row[key] < 1:
                raise ValueError(f'{key} must be a positive integer')
        if not 0 <= row['dropout'] < 1 or row['lr'] <= 0 or row['weight_decay'] < 0:
            raise ValueError('Invalid dropout, lr or weight_decay')
        if not all(np.isfinite(row[k]) for k in ('dropout', 'lr', 'weight_decay')):
            raise ValueError('Grid values must be finite')
        expanded.append(row)
    for key in ('epochs', 'patience', 'batch_size', 'num_threads'):
        if type(settings[key]) is not int or settings[key] < 1:
            raise ValueError(f'{key} must be a positive integer')
    if not np.isfinite(settings['min_delta']) or settings['min_delta'] < 0:
        raise ValueError('min_delta must be finite and nonnegative')
    settings['grid'] = expanded
    return settings


def _batch_vector(x, batch):
    if x.ndim != 2 or x.shape[1] != N_FEATURES:
        raise ValueError('x must have shape [N,13]')
    if batch is None:
        batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
    if batch.ndim != 1 or batch.numel() != x.size(0):
        raise ValueError('batch must assign each node to a graph')
    return batch


class GATv2(nn.Module):
    """Two physical-edge message layers plus independent learned root paths.

    Heads are averaged to keep each layer's embedding width equal to width.
    Readout is zone pooling: a scalar score per bus, and each zone's raw logit is
    the maximum score over that zone's buses in the frozen nominal zone map.
    The predictive pilot (15 Nov 2026, validation only; notes/pilot_log.md) found
    that global mean pooling of location-free node embeddings cannot localize
    (validation macro-F1 0.19 against 0.61 for zone pooling and 0.66 for the MLP).
    No layer constructs self-loops. Masking edges cannot mask the root path.
    """
    def __init__(self, zone_of_bus, width=32, heads=2, dropout=0.1):
        super().__init__()
        zone_of_bus = torch.as_tensor(zone_of_bus, dtype=torch.long)
        if zone_of_bus.shape != (N_NODES,) or set(zone_of_bus.tolist()) != set(range(N_CLASSES)):
            raise ValueError('zone_of_bus must map all 130 buses onto the 25 zones')
        self.register_buffer('zone_of_bus', zone_of_bus)
        self.dropout = dropout
        self.conv1 = GATv2Conv(N_FEATURES, width, heads=heads, concat=False,
                               dropout=dropout, add_self_loops=False, bias=False)
        self.root1 = nn.Linear(N_FEATURES, width)
        self.conv2 = GATv2Conv(width, width, heads=heads, concat=False,
                               dropout=dropout, add_self_loops=False, bias=False)
        self.root2 = nn.Linear(width, width)
        self.score = nn.Sequential(nn.Linear(width, width), nn.ELU(), nn.Linear(width, 1))

    def node_scores(self, x, edge_index):
        """Per-bus score before zone pooling."""
        x = F.elu(self.conv1(x, edge_index) + self.root1(x))
        x = F.dropout(x, self.dropout, training=self.training)
        x = F.elu(self.conv2(x, edge_index) + self.root2(x))
        x = F.dropout(x, self.dropout, training=self.training)
        return self.score(x).squeeze(-1)

    def forward(self, x, edge_index, batch=None):
        batch = _batch_vector(x, batch)
        score, present = to_dense_batch(self.node_scores(x, edge_index), batch)   # [B, 130]
        if score.size(1) != N_NODES or not bool(present.all()):
            raise ValueError('GATv2 zone readout requires exactly 130 bus-ordered nodes per graph')
        return scatter(score, self.zone_of_bus, dim=1, dim_size=N_CLASSES, reduce='max')


class MLP(nn.Module):
    """Flatten stable bus order, with two hidden layers; edges are ignored."""
    def __init__(self, width=32, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(N_NODES * N_FEATURES, width), nn.ELU(),
                                 nn.Dropout(dropout), nn.Linear(width, width), nn.ELU(),
                                 nn.Dropout(dropout), nn.Linear(width, N_CLASSES))

    def forward(self, x, edge_index, batch=None):
        batch = _batch_vector(x, batch)
        dense, present = to_dense_batch(x, batch)
        if dense.size(1) != N_NODES or not bool(present.all()):
            raise ValueError('MLP requires exactly 130 bus-ordered nodes per graph')
        return self.net(dense.reshape(dense.size(0), -1))


class MajorityClass(nn.Module):
    """Training-only majority reference, ties to smallest zone ID.

    Constant finite logits (one at the majority, zero elsewhere) define the
    predicted class only; their softmax is not a calibrated probability.
    """
    def __init__(self, labels):
        super().__init__()
        labels = torch.as_tensor(labels, dtype=torch.long).flatten()
        if not labels.numel() or bool(((labels < 0) | (labels >= N_CLASSES)).any()):
            raise ValueError('Majority needs training labels in [0,24]')
        self.register_buffer('zone', torch.bincount(labels, minlength=N_CLASSES).argmax())

    def forward(self, x, edge_index, batch=None):
        batch = _batch_vector(x, batch)
        logits = x.new_zeros((int(batch.max()) + 1, N_CLASSES))
        logits[:, self.zone] = 1
        return logits


def validate_graphs(graphs, clean_only=False):
    """Check fixed feature/arc contract; permit isolated nodes for diagnostics.

    Electrical validity and tree/129-adjacency checks belong to the feeder;
    diagnostics may deliberately remove edges without adding any new ones.
    """
    if not graphs:
        raise ValueError('An empty graph collection cannot be fitted/evaluated')
    for graph in graphs:
        x, edges = graph.x, graph.edge_index
        if x.shape != (N_NODES, N_FEATURES) or x.dtype != torch.float32:
            raise ValueError('Expected float32 features [130,13]')
        if not bool(torch.isfinite(x).all()):
            raise ValueError('Features must be finite')
        if edges.dtype != torch.long or edges.ndim != 2 or edges.size(0) != 2 or edges.size(1) % 2:
            raise ValueError('Expected long edge_index [2,2E]')
        if edges.numel() and (int(edges.min()) < 0 or int(edges.max()) >= N_NODES):
            raise ValueError('Edge endpoint outside bus universe')
        forward, reverse = edges[:, ::2], edges[:, 1::2]
        if not torch.equal(forward.flip(0), reverse) or bool((forward[0] >= forward[1]).any()):
            raise ValueError('Edges must be consecutive canonical reverse arcs without self-loops')
        pairs = list(map(tuple, forward.t().tolist()))
        if pairs != sorted(set(pairs)):
            raise ValueError('Adjacencies must be unique and sorted')
        if graph.y.numel() != 1 or graph.y.dtype != torch.long or not 0 <= int(graph.y) < N_CLASSES:
            raise ValueError('Expected one long zone label in [0,24]')
        if clean_only and getattr(graph, 'condition', None) != 'clean':
            raise ValueError('Fit and selection require explicitly clean graphs')


def classification_metrics(labels, logits):
    """Accuracy and macro-F1 over the fixed complete 25-zone class list."""
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    logits = np.asarray(logits)
    if logits.shape != (len(labels), N_CLASSES) or not len(labels):
        raise ValueError('Expected nonempty labels and logits [B,25]')
    if not np.isfinite(logits).all() or ((labels < 0) | (labels >= N_CLASSES)).any():
        raise ValueError('Nonfinite logits or invalid labels')
    predicted = logits.argmax(axis=1)
    confusion = np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)
    np.add.at(confusion, (labels, predicted), 1)
    denom = confusion.sum(0) + confusion.sum(1)
    f1 = np.divide(2 * confusion.diagonal(), denom,
                   out=np.zeros(N_CLASSES, dtype=float), where=denom != 0)
    return dict(accuracy=float(np.mean(labels == predicted)), macro_f1=float(f1.mean()), n=len(labels))


def predict(model, graphs, batch_size=32):
    """Ordered labels/logits on CPU; preserve the caller's train/eval state."""
    graphs = list(graphs)
    validate_graphs(graphs)
    device = next(model.parameters(), next(model.buffers(), torch.empty(0))).device
    was_training = model.training
    model.eval()
    labels, logits = [], []
    try:
        with torch.no_grad():
            for batch in DataLoader(graphs, batch_size=batch_size, shuffle=False):
                batch = batch.to(device)
                labels.append(batch.y.reshape(-1).cpu())
                logits.append(model(batch.x, batch.edge_index, batch.batch).cpu())
    finally:
        model.train(was_training)
    return torch.cat(labels).numpy(), torch.cat(logits).numpy()


def evaluate(model, graphs, batch_size=32):
    return classification_metrics(*predict(model, graphs, batch_size))


def median_validation_fit(fits):
    """Exactly three fits; use first seed in original order at median score."""
    if len(fits) != 3:
        raise ValueError('The protocol requires exactly three model seeds')
    scores = [fit['val_macro_f1'] for fit in fits]
    if not np.isfinite(scores).all():
        raise ValueError('Validation scores must be finite')
    median = sorted(scores)[1]
    return next(fit for fit in fits if fit['val_macro_f1'] == median)


def _fit(cfg, kind, row, grid_index, seed_index, train_graphs, val_graphs, settings, zone_of_bus):
    model_key = 0 if kind == 'gatv2' else 1
    seed = torch_seed(cfg, 'model', seed_index, model_key, grid_index, 0)
    loader_seed = torch_seed(cfg, 'model', seed_index, model_key, grid_index, 1)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model = (GATv2(zone_of_bus, row['width'], row['heads'], row['dropout']) if kind == 'gatv2'
             else MLP(row['width'], row['dropout'])).to(settings['device'])
    optimizer = torch.optim.Adam(model.parameters(), lr=row['lr'], weight_decay=row['weight_decay'])
    loader = DataLoader(train_graphs, batch_size=settings['batch_size'], shuffle=True,
                        generator=torch.Generator().manual_seed(loader_seed), num_workers=0)
    history, best_state, best_score = [], None, -float('inf')
    stopping_score, wait = -float('inf'), 0
    best_epoch = 0
    start = time.perf_counter()
    for epoch in range(1, settings['epochs'] + 1):
        model.train()
        loss_sum = 0.0
        for batch in loader:
            batch = batch.to(settings['device'])
            optimizer.zero_grad()
            loss = F.cross_entropy(model(batch.x, batch.edge_index, batch.batch), batch.y.reshape(-1))
            if not bool(torch.isfinite(loss)):
                raise RuntimeError('Nonfinite training loss')
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach()) * batch.num_graphs
        val = evaluate(model, val_graphs, settings['batch_size'])
        history.append(dict(epoch=epoch, train_loss=loss_sum / len(train_graphs), **val))
        if val['macro_f1'] > best_score:
            best_score, best_epoch = val['macro_f1'], epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        if val['macro_f1'] > stopping_score + settings['min_delta']:
            stopping_score, wait = val['macro_f1'], 0
        else:
            wait += 1
        if wait >= settings['patience']:
            break
    model.load_state_dict(best_state)
    model.eval()
    if next(model.parameters()).is_cuda:
        torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    stem = f'{kind}_grid{grid_index}_seed{seed_index}'
    checkpoint = Path(cfg.dirs['cache']) / f'{stem}.pt'
    torch.save(dict(state_dict=best_state, kind=kind, grid=row, seed=seed,
                    seed_index=seed_index, best_epoch=best_epoch,
                    val_macro_f1=best_score), checkpoint)
    pd.DataFrame(history).to_csv(Path(cfg.dirs['logs']) / f'{stem}.csv', index=False)
    return dict(model=model, seed=seed, loader_seed=loader_seed, seed_index=seed_index,
                grid_index=grid_index, best_epoch=best_epoch, val_macro_f1=best_score,
                validation=evaluate(model, val_graphs, settings['batch_size']),
                parameters=sum(p.numel() for p in model.parameters()),
                seconds=seconds, checkpoint=str(checkpoint), history=history)


def train_models(cfg, train_graphs, val_graphs, zone_of_bus):
    """Fit/select from clean development data; no test inputs are accepted.

    Return gatv2/mlp lists (three selected-row fits each), majority, selected
    explanation fit, effective settings and all grid-selection summaries.
    This changes torch's seed, thread count and deterministic-algorithm setting.
    """
    train_graphs, val_graphs = list(train_graphs), list(val_graphs)
    validate_graphs(train_graphs, clean_only=True)
    validate_graphs(val_graphs, clean_only=True)
    ids = []
    for graphs in (train_graphs, val_graphs):
        group = [getattr(graph, 'base_id', None) for graph in graphs]
        if any(not isinstance(value, str) or not value for value in group) or len(set(group)) != len(group):
            raise ValueError('Each clean graph needs a unique nonempty base_id')
        ids.append(group)
    if set(ids[0]) & set(ids[1]):
        raise ValueError('Training/validation base_id overlap')
    settings = model_settings(cfg)
    torch.set_num_threads(settings['num_threads'])
    torch.use_deterministic_algorithms(settings['deterministic'])
    cfg.make_dirs()
    manifest = dict(settings=settings, root_seed=cfg.root_seed, train_ids=ids[0], val_ids=ids[1],
                    classes=N_CLASSES, features=N_FEATURES, nodes=N_NODES,
                    selection='mean validation macro-F1; grid order breaks ties',
                    explanation_selection='median validation macro-F1; seed order breaks ties',
                    seeds=[dict(kind=kind, grid_index=g, seed_index=s,
                                seed=torch_seed(cfg, 'model', s, m, g, 0),
                                loader_seed=torch_seed(cfg, 'model', s, m, g, 1))
                           for m, kind in enumerate(('gatv2', 'mlp'))
                           for g in range(len(settings['grid'])) for s in range(3)])
    (Path(cfg.dirs['manifest']) / 'model_grid.json').write_text(json.dumps(manifest, indent=2) + '\n')
    result, summaries = {}, []
    for kind in ('gatv2', 'mlp'):
        best_mean = -float('inf')
        for grid_index, row in enumerate(settings['grid']):
            fits = [_fit(cfg, kind, row, grid_index, s, train_graphs, val_graphs, settings, zone_of_bus)
                    for s in range(3)]
            mean = float(np.mean([fit['val_macro_f1'] for fit in fits]))
            summaries.append(dict(kind=kind, grid_index=grid_index, mean_val_macro_f1=mean))
            if mean > best_mean:
                best_mean, result[kind] = mean, fits
    result['explanation_fit'] = median_validation_fit(result['gatv2'])
    result['explanation_model'] = result['explanation_fit']['model']
    result['majority'] = MajorityClass([int(graph.y) for graph in train_graphs])
    result['settings'], result['grid_summary'] = settings, summaries
    pd.DataFrame(summaries).to_csv(Path(cfg.dirs['logs']) / 'model_grid_scores.csv', index=False)
    selection = {kind: [dict((key, value) for key, value in fit.items()
                             if key not in ('model', 'history')) for fit in result[kind]]
                 for kind in ('gatv2', 'mlp')}
    selection['explanation_seed_index'] = result['explanation_fit']['seed_index']
    selection['majority_zone'] = int(result['majority'].zone)
    (Path(cfg.dirs['manifest']) / 'model_selection.json').write_text(json.dumps(selection, indent=2) + '\n')
    return result


def prediction_table(result, graphs):
    """Evaluate all retained fits and the majority reference after selection.

    Reports model size and training seconds. Timed ordered inference includes
    batching and device transfers and excludes validation/checkpoint selection.
    """
    graphs = list(graphs)
    rows = []
    for kind in ('gatv2', 'mlp', 'majority'):
        fits = result[kind] if kind != 'majority' else [dict(model=result[kind])]
        for fit in fits:
            start = time.perf_counter()
            metrics = evaluate(fit['model'], graphs, result['settings']['batch_size'])
            rows.append(dict(kind=kind, seed_index=fit.get('seed_index'), **metrics,
                             parameters=fit.get('parameters', 0), train_seconds=fit.get('seconds', 0.0),
                             inference_seconds=time.perf_counter() - start))
    return pd.DataFrame(rows)
