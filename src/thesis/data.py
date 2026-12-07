"""Split, feature encoding, clean-train normalisation, test-only perturbations and PyG graphs.

Protocol v2 §5 (split, features, normalisation), §6.1 (noise), §6.2 (PMU loss), §6.3 (topology input).
"""
from dataclasses import dataclass

import numpy as np
import torch
from torch_geometric.data import Data

from .config import AXIS_OF, LOSS_LEVELS, NOISE_LEVELS, rng


def split_manifest(cfg, manifest):
    """Split once by base scenario, stratified by zone and family, balanced over resistance.

    Within each cell the draws are shuffled; validation and test counts are 15 percent of the
    cell with fractional parts carried across the cells of a zone, so zones stay balanced.
    Development-only draws go to train/validation in the 70:15 ratio and never to test.
    """
    manifest = manifest.copy()
    split = np.empty(len(manifest), dtype=object)
    _, f_val, f_test = cfg.split_ratio
    for z, zone_rows in manifest.groupby('zone', sort=True):
        carry = {'val': 0.0, 'test': 0.5, 'dev_val': 0.0}
        cells = zone_rows.groupby(['fault_family', 'fault_resistance_ohm', 'development_only'], sort=True)
        for (family, resistance, dev), cell in cells:
            g = rng(cfg, 'split', z, cell.index[0])
            idx = g.permutation(cell.index.to_numpy())
            if dev:
                carry['dev_val'] += len(idx) * f_val / (1 - f_test)
                n_val, n_test = int(carry['dev_val']), 0
                carry['dev_val'] -= n_val
            else:
                carry['val'] += len(idx) * f_val
                carry['test'] += len(idx) * f_test
                n_val, n_test = int(carry['val']), int(carry['test'])
                carry['val'] -= n_val
                carry['test'] -= n_test
            split[idx[:n_test]] = 'test'
            split[idx[n_test:n_test + n_val]] = 'val'
            split[idx[n_test + n_val:]] = 'train'
    manifest['split'] = split
    return manifest


def select_explanation_sample(cfg, manifest, valid):
    """S = min(N_test, k*Z): k test scenarios per zone, fixed seed, before any prediction is seen."""
    test = manifest[(manifest['split'] == 'test') & valid]
    chosen = []
    for z, rows in test.groupby('zone', sort=True):
        g = rng(cfg, 'split', 10_000, z)
        k = min(cfg.explain_per_zone, len(rows))
        chosen.extend(sorted(g.choice(rows['base_scenario_id'].to_numpy(), size=k, replace=False)))
    return chosen


def raw_channels(volts):
    """[..., N, 3] complex p.u. -> [..., N, 9] (|V|, sin, cos per phase); NaN where absent."""
    mag, ang = np.abs(volts), np.angle(volts)
    ch = np.stack([mag, np.sin(ang), np.cos(ang)], axis=-1)   # [..., N, 3 phases, 3]
    return ch.reshape(*volts.shape[:-1], 9)


@dataclass
class Normalizer:
    mean: np.ndarray   # [9]
    std: np.ndarray    # [9]


def fit_normalizer(feeder, train_volts):
    """Statistics over observed, physically present PMU channels of clean training scenarios only."""
    ch = raw_channels(train_volts[:, feeder.pmu_idx])                       # [M, 25, 9]
    present = np.repeat(feeder.phase_present[feeder.pmu_idx], 3, axis=1)    # [25, 9]
    masked = np.where(present[None], ch, np.nan)                            # excluded rows are NaN too
    mean, std = np.nanmean(masked, axis=(0, 1)), np.nanstd(masked, axis=(0, 1))
    return Normalizer(mean, np.where(std > 1e-8, std, 1.0))


def encode(feeder, volts, measured, norm):
    """One scenario: volts [N, 3] complex, measured bool [N] -> x float32 [N, 13].

    Normalise first, then zero the unavailable channels; flags are never normalised.
    """
    ch = (raw_channels(volts) - norm.mean) / norm.std
    available = np.repeat(feeder.phase_present & measured[:, None], 3, axis=1)
    ch = np.where(available, np.nan_to_num(ch), 0.0)
    x = np.concatenate([ch, feeder.phase_present.astype(float), measured[:, None].astype(float)], axis=1)
    return x.astype(np.float32)


def noise_draw(cfg, feeder, base_index, q):
    """Standard complex normal draw [N, 3], shared across severities for one scenario/repetition."""
    g = rng(cfg, 'perturbation', base_index, q, 0)
    return g.standard_normal((feeder.n, 3)) + 1j * g.standard_normal((feeder.n, 3))


def loss_order(cfg, feeder, base_index, q):
    """Random permutation of the 25 anchor positions; the first k are lost (nested loss sets)."""
    return rng(cfg, 'perturbation', base_index, q, 1).permutation(len(feeder.pmu_idx))


def perturb(cfg, feeder, condition, base_index, q, volts):
    """Measurement view of one condition: (volts [N, 3], measured bool [N], lost PMU anchor ids)."""
    measured = np.zeros(feeder.n, dtype=bool)
    measured[feeder.pmu_idx] = True
    lost = []
    if condition in NOISE_LEVELS:
        s = NOISE_LEVELS[condition]
        eps = noise_draw(cfg, feeder, base_index, q)
        volts = np.where(feeder.phase_present, volts + (s / np.sqrt(2)) * eps, volts)
    elif condition in LOSS_LEVELS:
        lost = loss_order(cfg, feeder, base_index, q)[:LOSS_LEVELS[condition]]
        measured[feeder.pmu_idx[lost]] = False
    return volts, measured, sorted(int(z) for z in lost)


def graph_config(condition):
    return condition if AXIS_OF[condition] == 'topology' else 'nominal'


def make_graph(cfg, feeder, row, condition, q, volts, norm):
    """PyG graph for one scenario under one condition; volts must come from graph_config(condition)."""
    config = graph_config(condition)
    v, measured, lost = perturb(cfg, feeder, condition, row['base_index'], q, volts)
    return Data(x=torch.from_numpy(encode(feeder, v, measured, norm)),
                edge_index=torch.from_numpy(feeder.edge_index[config]),
                y=torch.tensor([int(row['zone'])]), fault_bus=int(row['fault_bus']),
                base_id=row['base_scenario_id'], base_index=int(row['base_index']),
                condition=condition, rep=int(q), config=config, lost_pmus=lost)


def repeats_for(cfg, condition):
    return cfg.perturb_repeats if AXIS_OF[condition] in ('noise', 'pmu_loss') else 1


def build_graphs(cfg, feeder, rows, volts_by_config, norm, conditions=('clean',)):
    """Graphs for the given manifest rows (DataFrame) and conditions; skips rows without a valid
    simulation in the configuration a condition needs, so topology pairs stay paired."""
    out = []
    position = {b: k for k, b in enumerate(volts_by_config['ids'])}
    for row in rows.to_dict('records'):
        k = position[row['base_scenario_id']]
        for condition in conditions:
            volts = volts_by_config[graph_config(condition)][k]
            if np.isnan(volts[feeder.phase_present]).any():
                continue
            for q in range(repeats_for(cfg, condition)):
                out.append(make_graph(cfg, feeder, row, condition, q, volts, norm))
    return out
