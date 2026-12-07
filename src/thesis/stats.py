"""Scenario-level inference: paired bootstrap, the 16-contrast Holm family, guardrails, H4 screen.

Protocol v2 §8 with the T18 additions (F03 interval scope, F06 H4 screen, F07 weighting).
Implementation decisions recorded in protocol §14: percentile intervals; the primary test is the
exact two-sided sign test on nonzero scenario D values (no symmetry assumption), fixed before any
test result is seen; contrasts with no nonzero value are reported without a p-value and do not
enter the Holm family, whose realized size is reported.
"""
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from statsmodels.stats.multitest import multipletests

from .config import CONDITIONS, rng

MIN_SUBGROUP = 15   # protocol §8 RQ3 guardrail
H4_FLIP_MAX = 0.05


def bootstrap_mean(values, zones=None, cfg=None, key=(0,), weighting='scenario', n_boot=None):
    """Point estimate and 95 percent percentile interval of a scenario-level mean.

    weighting='scenario': ordinary scenario resampling, equal scenario weight (primary).
    weighting='zone': zone-stratified resampling keeping each zone's count, mean of zone means.
    Undefined (NaN) scenario values are removed first and counted; empty input gives NaN.
    """
    values = np.asarray(values, dtype=float)
    keep = np.isfinite(values)
    values = values[keep]
    n_boot = n_boot or cfg.bootstrap
    out = {'n': int(keep.sum()), 'n_undefined': int((~keep).sum()), 'weighting': weighting}
    if values.size == 0:
        return {**out, 'estimate': np.nan, 'ci_low': np.nan, 'ci_high': np.nan, 'zones': 0}
    g = rng(cfg, 'bootstrap', *key)
    if weighting == 'scenario':
        est = values.mean()
        idx = g.integers(0, values.size, size=(n_boot, values.size))
        boots = values[idx].mean(1)
        zcount = len(set(np.asarray(zones)[keep])) if zones is not None else None
    else:
        z = np.asarray(zones)[keep]
        groups = [values[z == u] for u in np.unique(z)]
        est = np.mean([v.mean() for v in groups])
        boots = np.mean([v[g.integers(0, v.size, size=(n_boot, v.size))].mean(1) for v in groups], axis=0)
        zcount = len(groups)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {**out, 'estimate': float(est), 'ci_low': float(lo), 'ci_high': float(hi), 'zones': zcount}


def paired_difference(a, b, zones, cfg, key=(0,), weighting='scenario'):
    """Bootstrap of the mean of per-scenario differences a - b on scenarios defined in both."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    both = np.isfinite(a) & np.isfinite(b)
    res = bootstrap_mean((a - b)[both], np.asarray(zones)[both], cfg, key, weighting)
    res['n_unpaired'] = int((~both).sum())
    return res


def sign_test(values):
    """Exact two-sided sign test of median zero on nonzero values; None if none are nonzero."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    nz = v[np.abs(v) > 1e-12]   # same zero tolerance as metrics.snap
    if nz.size == 0:
        return {'p': np.nan, 'n_nonzero': 0, 'n_positive': 0, 'testable': False}
    k = int((nz > 0).sum())
    return {'p': binomtest(k, nz.size, 0.5).pvalue, 'n_nonzero': int(nz.size), 'n_positive': k,
            'testable': True}


def holm_family(table, p_col='p'):
    """Holm adjustment over the testable rows of the primary family (at most 16 contrasts)."""
    table = table.copy()
    testable = table['testable'].astype(bool) & table[p_col].notna()
    table['p_holm'] = np.nan
    table['reject_holm'] = False
    if testable.any():
        reject, p_adj, _, _ = multipletests(table.loc[testable, p_col], alpha=0.05, method='holm')
        table.loc[testable, 'p_holm'] = p_adj
        table.loc[testable, 'reject_holm'] = reject
    table['family_size'] = int(testable.sum())
    return table


def primary_family(d_table, cfg, k=5, conditions=None, explainers=('gnnexplainer', 'pgexplainer')):
    """The predeclared family: eight condition-level D contrasts x two explainers at K=5 (UC group).

    d_table: scenario-level rows from metrics.aggregate_d with a 'zone' column. Every
    condition/explainer pair gets a row, also with no eligible scenario (undefined estimate, n = 0).
    At K = 3 and 10 the same computation is a sensitivity analysis, Holm-adjusted separately.
    """
    conditions = conditions or [c for c in CONDITIONS if c != 'clean']
    rows = []
    sub = d_table[(d_table['K'] == k) & (d_table['group'] == 'UC')]
    for n, (e, c) in enumerate((e, c) for e in explainers for c in conditions):
        g = sub[(sub['explainer'] == e) & (sub['condition'] == c)]
        ci = bootstrap_mean(g['D'], g['zone'], cfg, key=(1, k, n))
        ci_zone = bootstrap_mean(g['D'], g['zone'], cfg, key=(2, k, n), weighting='zone')
        rows.append({'explainer': e, 'condition': c, 'K': k, **ci,
                     'zone_estimate': ci_zone['estimate'], 'zone_ci_low': ci_zone['ci_low'],
                     'zone_ci_high': ci_zone['ci_high'], **sign_test(g['D'])})
    out = holm_family(pd.DataFrame(rows))
    out['family'] = 'primary' if k == 5 else 'sensitivity'
    return out


def subgroup_status(n_exposed, n_comparison):
    """RQ3 guardrail: fewer than 15 distinct eligible scenarios in either group -> descriptive only."""
    return 'inferential' if min(n_exposed, n_comparison) >= MIN_SUBGROUP else 'descriptive'


def h4_screen(flip_rates, d_intervals):
    """Descriptive H4 screen per condition: GATv2 flip rate <= 5 percent and, for at least one
    explainer, the equal-scenario D interval entirely above zero. Undefined intervals cannot pass."""
    out = []
    for cond, flip in flip_rates.items():
        rows = d_intervals[d_intervals['condition'] == cond]
        above = rows['ci_low'].notna() & (rows['ci_low'] > 0)
        out.append({'condition': cond, 'flip_rate': flip, 'flip_ok': flip <= H4_FLIP_MAX,
                    'explainers_D_above_zero': ','.join(rows.loc[above, 'explainer']),
                    'passes_screen': bool(flip <= H4_FLIP_MAX and above.any())})
    return pd.DataFrame(out)
