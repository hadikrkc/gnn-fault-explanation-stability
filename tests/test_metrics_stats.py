"""Checks for metrics.py and stats.py (P3-06). Run from personal_workspace/src:
../.venv-ml/bin/python -m pytest ../tests/test_metrics_stats.py -q
"""
from pathlib import Path

import numpy as np
import pandas as pd

from thesis.config import make_config
from thesis.metrics import (aggregate_d, clean_reference, cross_similarity, edge_to_bus, jaccard_matrix,
                            random_sets, same_fit_similarity, spearman_matrix, support, topk_mask)
from thesis.stats import bootstrap_mean, holm_family, sign_test, subgroup_status

CFG = make_config('smoke', out_dir=Path('/tmp/unused'))


def test_topk_with_ties_and_positivity():
    s = np.array([0.9, 0.5, 0.5, 0.5, 0.1, 0.0, -1.0])
    assert topk_mask(s, 2).tolist() == [True, True, True, True, False, False, False]
    assert topk_mask(s, 10).sum() == 5            # only positive scores, never padded
    assert not topk_mask(np.zeros(7), 3).any()     # empty set


def test_numerically_zero_scores_are_zero():
    # Saturated PG masks underflow to float32 subnormals (first full run): they must not enter sets.
    s = np.array([0.8, 0.3, 1e-7, 1e-39, 1e-45, 0.0], dtype=np.float32)
    assert topk_mask(s, 5).tolist() == [True, True, False, False, False, False]
    assert not topk_mask(np.full(6, 1e-40, dtype=np.float32), 3).any()
    # Ranks: the four numerically zero buses tie, so ordering noise among them cannot change rho.
    a = np.array([[0.8, 0.3, 1e-7, 1e-39, 1e-45, 0.0]])
    b = np.array([[0.8, 0.3, 0.0, 1e-45, 1e-39, 1e-8]])
    assert np.isclose(spearman_matrix(a, b)[0, 0], 1.0)
    assert support(np.array([[0.5, 1e-39, 0.0]]))['positive_support_mean'] == 1.0


def test_jaccard_undefined_for_empty_sets():
    a = np.array([[1, 1, 0, 0], [0, 0, 0, 0]], dtype=bool)
    j = jaccard_matrix(a, a)
    assert j[0, 0] == 1 and np.isnan(j[1, 1]) and np.isnan(j[0, 1])


def test_spearman_constant_is_undefined():
    rho = spearman_matrix(np.array([[1., 2, 3], [1, 1, 1]]), np.array([[3., 2, 1]]))
    assert np.isclose(rho[0, 0], -1) and np.isnan(rho[1, 0])


def test_edge_to_bus_mean_rule():
    # path 0-1-2: adjacency scores (0,1)=0.4, (1,2)=0.8 from directed arcs averaged
    ei = np.array([[0, 1, 1, 2], [1, 0, 2, 1]])
    arc = np.array([0.2, 0.6, 1.0, 0.6])
    assert np.allclose(edge_to_bus(arc, ei, 4), [0.4, 0.6, 0.8, 0.0])


def test_b_t_d_conventions():
    clean = np.array([[1, 1, 0, 0], [1, 1, 0, 0], [1, 0, 1, 0]], dtype=bool)
    pert = np.array([[0, 0, 1, 1], [0, 0, 1, 1], [0, 0, 1, 1]], dtype=bool)
    b, b_def, b_all = clean_reference(clean)
    assert b_all == 6 and b_def == 6 and np.isclose(b, (1 + 1/3 + 1/3) * 2 / 6)
    t, _, t_all = cross_similarity(clean, pert)
    assert t_all == 6 and np.isclose(t, (0 + 0 + 0 + 0 + 1/3 + 1/3) / 6)
    assert np.isclose(same_fit_similarity(clean, pert)[0], 1/9)


def test_aggregate_d_by_group():
    draws = pd.DataFrame({'explainer': 'e', 'base_id': 's', 'condition': 'noise_3', 'K': 5,
                          'q': [0, 1, 2], 'group': ['UC', 'UC', 'CP'], 'B': 0.8,
                          'T': [0.5, 0.7, 0.1], 'rho_B': 0.9, 'rho_T': 0.8, 'same_fit': np.nan,
                          'hop_mean': 1.0, 'within_one_hop': 0.5, 'set_size_mean': 5})
    d = aggregate_d(draws, 'UC')
    assert np.isclose(d['D'].iloc[0], 0.2) and d['draws'].iloc[0] == 2


def test_random_sets_match_sizes():
    g = np.random.default_rng(0)
    r = random_sets(g, [3, 5, 0], 20)
    assert r.sum(1).tolist() == [3, 5, 0]
    f = random_sets(g, [3, 5], 20, frozen=True)
    assert (f[0] <= f[1]).all()


def test_bootstrap_and_tests():
    v = np.r_[np.full(30, 0.2), np.nan]
    res = bootstrap_mean(v, np.arange(31) % 5, CFG)
    assert res['n'] == 30 and res['n_undefined'] == 1 and np.allclose([res['ci_low'], res['ci_high']], 0.2)
    zres = bootstrap_mean(np.r_[np.zeros(10), np.ones(2)], np.r_[np.zeros(10), np.ones(2)], CFG, weighting='zone')
    assert np.isclose(zres['estimate'], 0.5)
    assert sign_test(np.zeros(10))['testable'] is False
    assert sign_test(np.ones(10))['p'] < 0.01
    fam = holm_family(pd.DataFrame({'p': [0.01, 0.04, np.nan], 'testable': [True, True, False]}))
    assert fam['family_size'].iloc[0] == 2 and np.isclose(fam['p_holm'].iloc[0], 0.02)
    assert subgroup_status(14, 40) == 'descriptive' and subgroup_status(15, 15) == 'inferential'


def test_exact_zero_d_stays_zero():
    # Audit N1: three identical draws with T == B must give D exactly 0, not a +-1e-17 residue.
    b = 0.1 + 0.2  # a value whose mean over three copies does not round-trip exactly
    draws = pd.DataFrame({'explainer': 'e', 'base_id': 's', 'condition': 'noise_3', 'K': 5, 'q': [0, 1, 2],
                          'group': 'UC', 'B': b, 'T': [b, b, b], 'rho_B': b, 'rho_T': [b, b, b],
                          'same_fit': np.nan, 'hop_mean': 1.0, 'within_one_hop': 0.5, 'set_size_mean': 5})
    d = aggregate_d(draws, 'UC')
    assert d['D'].iloc[0] == 0.0 and d['D_rho'].iloc[0] == 0.0
    assert sign_test(np.r_[np.zeros(5), 1e-17, -1e-17])['testable'] is False
