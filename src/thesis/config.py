"""Run configuration: scale presets, fixed design constants, seed namespaces and output layout.

Protocol v2 §2, §10 and §11. Design constants are not tuning knobs; changing one is a protocol deviation.
"""
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

SOURCE_BUS = '150'
PMU_BUSES = ('1', '6', '13', '18', '25', '26', '33', '35', '36', '45', '47', '54', '60',
             '69', '75', '76', '81', '84', '91', '97', '103', '105', '109', '113', '300')
FAMILIES = ('LG', 'LL', 'LLG', 'ABCG')
RESISTANCES = (0.1, 1.0, 10.0)
PHASES = (1, 2, 3)

# P12 Section IV.E cases, mapped to explicit switch elements by the T4 smoke test.
CONFIGS = ('nominal', 'case1', 'case2')
SWITCH_CASES = {
    'case1': {'open': 'sw3', 'close': 'sw7', 'opened_pair': ('18', '135'), 'closed_pair': ('151', '300')},
    'case2': {'open': 'sw5', 'close': 'sw7', 'opened_pair': ('97', '197'), 'closed_pair': ('151', '300')},
}

NOISE_LEVELS = {'noise_3': 0.03, 'noise_6': 0.06, 'noise_10': 0.10}
LOSS_LEVELS = {'loss_5': 5, 'loss_10': 10, 'loss_15': 15}
TOPOLOGY_CONDITIONS = ('case1', 'case2')
CONDITIONS = ('clean', *NOISE_LEVELS, *LOSS_LEVELS, *TOPOLOGY_CONDITIONS)
AXIS_OF = {'clean': 'clean', **{c: 'noise' for c in NOISE_LEVELS},
           **{c: 'pmu_loss' for c in LOSS_LEVELS}, **{c: 'topology' for c in TOPOLOGY_CONDITIONS}}

# Separate seed namespaces (protocol §7.2); never reuse a key for another purpose.
SEED_KEYS = {'simulation': 1, 'split': 2, 'model': 3, 'perturbation': 4,
             'gnnexplainer': 5, 'pgexplainer': 6, 'reference': 7, 'bootstrap': 8}

N_FEATURES = 13  # 3 phases x (|V|, sin, cos) + 3 phase-present + 1 measurement-present


@dataclass(frozen=True)
class Config:
    scale: str = 'full'
    root_seed: int = 20261027
    out_dir: Path = Path('thesis_results')
    feeder_dir: Path | None = None        # None: write the embedded feeder files into out_dir/feeder
    draws_per_cell: int = 10              # protocol §4; development expansion goes in dev_extra_draws
    dev_extra_draws: int = 0              # extra train/validation-only draws per cell (protocol §4, §5)
    split_ratio: tuple = (0.70, 0.15, 0.15)  # train/val/test; rounding carried within each zone
    explain_per_zone: int = 4             # S = min(N_test, 4Z)
    perturb_repeats: int = 3              # R
    explain_repeats: int = 5
    top_k: int = 5
    k_sensitivity: tuple = (3, 10)
    bootstrap: int = 2000
    load_range: tuple = (0.5, 1.3)
    sim_retries: int = 1                  # bounded retry with a larger iteration limit
    zones: tuple | None = None            # restrict to these anchor buses (smoke runs only)
    model: dict = field(default_factory=dict)    # read by models.py; keys documented there
    explain: dict = field(default_factory=dict)  # read by explain.py; keys documented there

    @property
    def dirs(self):
        root = Path(self.out_dir)
        return {k: root / k for k in ('figures', 'tables', 'cache', 'logs', 'manifest', 'feeder')}

    def make_dirs(self):
        for d in self.dirs.values():
            d.mkdir(parents=True, exist_ok=True)
        return self


PRESETS = {
    'smoke': dict(draws_per_cell=1, explain_per_zone=1, perturb_repeats=1, explain_repeats=5,
                  bootstrap=200, model={'epochs': 5, 'grid': 'minimal'},
                  explain={'gnn_epochs': 20, 'pg_epochs': 2, 'pg_grid': 'minimal'}),
    'pilot': dict(draws_per_cell=4, explain_per_zone=2, perturb_repeats=1, explain_repeats=5,
                  bootstrap=500),
    'full': dict(model={'epochs': 300, 'patience': 30}),   # pilot_log.md §1-§3 (patience as piloted)
}


def make_config(scale='full', **overrides):
    return replace(Config(scale=scale, **PRESETS[scale]), **overrides)


def seed_sequence(cfg, purpose, *keys):
    return np.random.SeedSequence(cfg.root_seed, spawn_key=(SEED_KEYS[purpose], *map(int, keys)))


def rng(cfg, purpose, *keys):
    return np.random.default_rng(seed_sequence(cfg, purpose, *keys))


def torch_seed(cfg, purpose, *keys):
    """A 63-bit integer seed for torch.manual_seed, from the same namespace scheme."""
    return int(seed_sequence(cfg, purpose, *keys).generate_state(1, dtype=np.uint64)[0] >> np.uint64(1))
