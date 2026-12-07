"""Explanation metrics: top-K-with-ties, B/T/D, agreement, proximity and reference rankings.

Protocol v2 §7.3–§7.4, §8 and §9 (F08 cardinality matching). Sets are boolean masks over the
aligned bus universe; an empty set is undefined (NaN), never perfect or zero agreement.
"""
import numpy as np
import pandas as pd
from scipy.stats import rankdata

TIE_RTOL = 1e-6   # scores within this relative distance of the K-th score count as tied
ZERO_TOL = 1e-12  # differences of means this small are exactly zero (averaging rounding, P3-10 N1)
# Bus scores at or below this are numerically zero: a sigmoid mask value under 1e-6 means a logit
# below -13.8, an edge the explainer removed. The first full run (18 Nov 2026) showed saturated
# PGExplainer masks underflowing to float32 subnormals (1e-39 to 1e-45); counted as "positive"
# they entered top-K sets as ties of rounding noise and gave Spearman ranks to noise.
SCORE_FLOOR = 1e-6


def floor_scores(scores):
    """Numerically zero scores (<= SCORE_FLOOR) become exactly 0; others are unchanged."""
    scores = np.asarray(scores, dtype=np.float64)
    return np.where(scores > SCORE_FLOOR, scores, 0.0)


def snap(x):
    """Set floating-point residues of exact ties to 0, so a sign test never counts them as nonzero."""
    x = np.asarray(x, dtype=float)
    return np.where(np.abs(x) <= ZERO_TOL, 0.0, x)


def edge_to_bus(arc_mask, edge_index, n):
    """Mean of the undirected adjacency scores incident to each bus (protocol §7.3).

    arc_mask [2E] follows the contract arc order (2k = i->j, 2k+1 = j->i). Isolated buses get 0.
    """
    arc_mask = np.asarray(arc_mask, dtype=np.float64)
    adj_score = 0.5 * (arc_mask[0::2] + arc_mask[1::2])
    i, j = edge_index[0, 0::2], edge_index[1, 0::2]
    total = np.bincount(i, adj_score, n) + np.bincount(j, adj_score, n)
    count = np.bincount(i, minlength=n) + np.bincount(j, minlength=n)
    return np.divide(total, count, out=np.zeros(n), where=count > 0)


def topk_mask(scores, k):
    """[..., N] scores -> bool [..., N]: positive scores at or above the K-th, ties included.

    Positive means above SCORE_FLOOR; numerically zero scores never enter a set.
    """
    scores = floor_scores(scores)
    flat = scores.reshape(-1, scores.shape[-1])
    out = np.zeros(flat.shape, dtype=bool)
    for r, s in enumerate(flat):
        pos = s > 0
        if not pos.any():
            continue
        vals = np.sort(s[pos])[::-1]
        kth = vals[min(k, len(vals)) - 1]
        out[r] = pos & (s >= kth - TIE_RTOL * max(abs(kth), 1e-12))
    return out.reshape(scores.shape)


def jaccard_matrix(a, b):
    """bool [Ra, N], [Rb, N] -> float [Ra, Rb]; NaN where either set is empty."""
    a, b = np.atleast_2d(a).astype(float), np.atleast_2d(b).astype(float)
    inter = a @ b.T
    union = a.sum(1)[:, None] + b.sum(1)[None, :] - inter
    with np.errstate(invalid='ignore', divide='ignore'):
        j = inter / union
    j[(a.sum(1)[:, None] == 0) | (b.sum(1)[None, :] == 0)] = np.nan
    return j


def spearman_matrix(a, b):
    """Spearman over the full bus universe with average ranks; NaN for constant vectors.

    Numerically zero scores are floored to 0 first, so they tie instead of ranking rounding noise.
    """
    ra = rankdata(np.atleast_2d(floor_scores(a)), axis=1)
    rb = rankdata(np.atleast_2d(floor_scores(b)), axis=1)
    ra = ra - ra.mean(1, keepdims=True)
    rb = rb - rb.mean(1, keepdims=True)
    na, nb = np.sqrt((ra ** 2).sum(1)), np.sqrt((rb ** 2).sum(1))
    with np.errstate(invalid='ignore', divide='ignore'):
        rho = (ra @ rb.T) / (na[:, None] * nb[None, :])
    rho[(na[:, None] == 0) | (nb[None, :] == 0)] = np.nan
    return rho


def _mean_defined(values):
    values = np.asarray(values, dtype=float)
    defined = np.isfinite(values)
    return (float(values[defined].mean()) if defined.any() else np.nan), int(defined.sum()), int(values.size)


def off_diagonal(m):
    return m[~np.eye(len(m), dtype=bool)] if m.shape[0] == m.shape[1] else m.ravel()


def clean_reference(sets):
    """B: mean J over distinct clean repetition pairs. Returns (B, defined pairs, attempted pairs)."""
    return _mean_defined(off_diagonal(jaccard_matrix(sets, sets)))


def cross_similarity(clean_sets, pert_sets):
    """T: mean J over ordered pairs of distinct repetitions (r != r'), the B convention."""
    return _mean_defined(off_diagonal(jaccard_matrix(clean_sets, pert_sets)))


def same_fit_similarity(clean_sets, pert_sets):
    """PGExplainer same-fit stability: matching repetition on both sides (separate summary)."""
    return _mean_defined(np.diag(jaccard_matrix(clean_sets, pert_sets)))


def proximity(sets, hops_to_fault):
    """Per repetition: mean and median hop distance of selected buses to the fault, within-one-hop share."""
    rows = []
    for s in np.atleast_2d(sets):
        d = hops_to_fault[s].astype(float)
        d = d[d >= 0]  # unreachable buses (none in a connected feeder) would be excluded and counted
        rows.append((d.mean(), np.median(d), (d <= 1).mean(), d.size) if d.size else (np.nan,) * 3 + (0,))
    return np.array(rows, dtype=float)


def random_sets(rng, sizes, n, frozen=False):
    """F08: uniform subsets of the realized sizes; frozen uses prefixes of one permutation."""
    sizes = np.atleast_1d(sizes)
    out = np.zeros((len(sizes), n), dtype=bool)
    perm = rng.permutation(n)
    for r, size in enumerate(sizes):
        if not frozen:
            perm = rng.permutation(n)
        out[r, perm[:int(size)]] = True
    return out


def degree_scores(feeder):
    return feeder.degree.astype(float)


def support(scores):
    """Degeneracy diagnostics of a [R, N] score stack (protocol §7.4), after flooring."""
    scores = np.atleast_2d(floor_scores(scores))
    return {'positive_support_mean': float((scores > 0).sum(1).mean()),
            'unique_scores_mean': float(np.mean([np.unique(s).size for s in scores])),
            'constant_vectors': int(sum(np.ptp(s) == 0 for s in scores))}


def decision_group(clean_pred, true_zone, pert_pred):
    if pert_pred != clean_pred:
        return 'CP'
    return 'UC' if clean_pred == true_zone else 'UW'


def scenario_metrics(feeder, scores, preds, k, explainers=('gnnexplainer', 'pgexplainer')):
    """Per-draw explanation metrics.

    scores: dict (explainer, base_id, condition, q) -> float [R, N] derived bus scores
    preds:  DataFrame with base_id, condition, q, true_zone, clean_pred, pred, fault_bus, config
    Returns one row per (explainer, base_id, condition, q) for perturbed conditions, carrying
    B and T with their realized pair counts, the decision group, same-fit similarity, Spearman
    analogues, proximity and set sizes. D is formed in aggregate_d after group filtering.
    """
    rows = []
    pred_of = preds.set_index(['base_id', 'condition', 'q'])
    for e in explainers:
        for (ex, base, cond, q), a in scores.items():
            if ex != e or cond == 'clean':
                continue
            clean = scores[(e, base, 'clean', 0)]
            p = pred_of.loc[(base, cond, q)]
            cs, ps = topk_mask(clean, k), topk_mask(a, k)
            b, b_def, b_all = clean_reference(cs)
            t, t_def, t_all = cross_similarity(cs, ps)
            sf = same_fit_similarity(cs, ps)[0] if e == 'pgexplainer' else np.nan
            rho_b = _mean_defined(off_diagonal(spearman_matrix(clean, clean)))[0]
            rho_t = _mean_defined(off_diagonal(spearman_matrix(clean, a)))[0]
            hops = feeder.hops[p['config']][int(p['fault_bus'])]
            prox = proximity(ps, hops)
            rows.append({'explainer': e, 'base_id': base, 'condition': cond, 'q': q, 'K': k,
                         'group': decision_group(p['clean_pred'], p['true_zone'], p['pred']),
                         'B': b, 'B_pairs': b_def, 'B_pairs_attempted': b_all,
                         'T': t, 'T_pairs': t_def, 'T_pairs_attempted': t_all, 'same_fit': sf,
                         'rho_B': rho_b, 'rho_T': rho_t,
                         'hop_mean': np.nanmean(prox[:, 0]) if np.isfinite(prox[:, 0]).any() else np.nan,
                         'hop_median': np.nanmean(prox[:, 1]) if np.isfinite(prox[:, 1]).any() else np.nan,
                         'within_one_hop': np.nanmean(prox[:, 2]) if np.isfinite(prox[:, 2]).any() else np.nan,
                         'set_size_mean': float(ps.sum(1).mean()), 'empty_sets': int((ps.sum(1) == 0).sum()),
                         'clean_empty_sets': int((cs.sum(1) == 0).sum()), **support(a)})
    return pd.DataFrame(rows)


def aggregate_d(draws, group='UC'):
    """Scenario-level D for one decision group: B minus the mean T over that group's draws.

    Draws with undefined T are dropped and counted; a scenario with no defined draw is undefined.
    """
    sub = draws[draws['group'] == group] if group != 'all' else draws
    keys = ['explainer', 'base_id', 'condition', 'K']
    agg = sub.groupby(keys).agg(B=('B', 'first'), T=('T', 'mean'), draws=('q', 'size'),
                                draws_defined=('T', lambda s: int(s.notna().sum())),
                                rho_B=('rho_B', 'first'), rho_T=('rho_T', 'mean'),
                                same_fit=('same_fit', 'mean'), hop_mean=('hop_mean', 'mean'),
                                within_one_hop=('within_one_hop', 'mean'),
                                set_size_mean=('set_size_mean', 'mean')).reset_index()
    agg['D'] = snap(agg['B'] - agg['T'])
    agg['D_rho'] = snap(agg['rho_B'] - agg['rho_T'])
    agg['group'] = group
    return agg


def agreement(scores_a, scores_b, k):
    """Cross-explainer agreement on the same input: mean J and Spearman over all repetition pairs."""
    j = _mean_defined(jaccard_matrix(topk_mask(scores_a, k), topk_mask(scores_b, k)).ravel())
    rho = _mean_defined(spearman_matrix(scores_a, scores_b).ravel())
    return {'jaccard': j[0], 'jaccard_pairs': j[1], 'spearman': rho[0], 'spearman_pairs': rho[1]}
