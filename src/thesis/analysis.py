"""Analysis tables behind the 28 planned outputs, from cached masks and predictions.

Protocol v2 §8–§9 and proposal §9, with the P3-10 review fixes (Codex R02–R09, R12; audit N1–N3,
N10). Every table is written to OUT/tables/supporting/<name>.csv and returned in a dict; outputs.py
only draws and formats these tables, it computes no new statistic.

Populations: 'UC' is the primary population (clean-correct, prediction unchanged; for the clean
condition: clean-correct); 'all' is every explained input. The statistical unit is the base
scenario: draws are averaged within scenario first, then scenarios are weighted equally (primary)
or zones are weighted equally (secondary). Counts always refer to the population and metric they
sit next to; undefined values stay empty and are counted, never set to zero.
"""
import numpy as np
import pandas as pd
import torch

from .config import AXIS_OF, CONDITIONS, LOSS_LEVELS, NOISE_LEVELS, SWITCH_CASES, TOPOLOGY_CONDITIONS, rng
from .data import loss_order
from . import metrics as M
from . import stats as S

KS = (3, 5, 10)
EXPLAINERS = ('gnnexplainer', 'pgexplainer')
REFERENCES = ('degree', *(f'random_{e}' for e in EXPLAINERS), *(f'field_{e}' for e in EXPLAINERS))
SOURCES = (*EXPLAINERS, *REFERENCES)
REPS = 5
RANDOM_DRAWS = 20
EDGE_FRACTIONS = (0.1, 0.2, 0.3)
EDGE_SUBSET = 25
PERTURBED = tuple(c for c in CONDITIONS if c != 'clean')
RQ_OF_AXIS = {'noise': 'RQ1', 'pmu_loss': 'RQ2', 'topology': 'RQ3'}


# ---------------------------------------------------------------- loading and basic tables

def load_masks(cfg):
    """Mask index plus bus scores and raw arc masks stacked over repetitions r = 0..4."""
    folder = cfg.dirs['cache'] / 'masks'
    index = pd.read_parquet(folder / 'index.parquet')
    bus, arc = {}, {}
    for shard, rows in index.groupby('shard'):
        with np.load(folder / shard, allow_pickle=False) as z:
            for row in rows.itertuples():
                key = (row.explainer, row.base_id, row.condition, int(row.q))
                bus.setdefault(key, {})[int(row.r)] = z[f'bus_scores_{row.offset}']
                arc.setdefault(key, {})[int(row.r)] = z[f'raw_arc_mask_{row.offset}']
    incomplete = [k for k, v in bus.items() if sorted(v) != list(range(REPS))]
    if incomplete:
        raise ValueError(f'{len(incomplete)} cached inputs lack some of the {REPS} repetitions, e.g. {incomplete[0]}')
    stack = lambda d: {k: np.stack([v[r] for r in range(REPS)]) for k, v in d.items()}
    return index, stack(bus), stack(arc)


def macro_f1(labels, preds, n_classes=25):
    conf = np.bincount(np.asarray(labels) * n_classes + np.asarray(preds), minlength=n_classes ** 2)
    conf = conf.reshape(n_classes, n_classes)
    denom = conf.sum(0) + conf.sum(1)
    return float(np.divide(2 * conf.diagonal(), denom, out=np.zeros(n_classes), where=denom != 0).mean())


def scenario_attributes(feeder, manifest):
    a = manifest[['base_scenario_id', 'base_index', 'zone', 'fault_family', 'fault_resistance_ohm',
                  'fault_bus', 'fault_bus_id']].rename(columns={'base_scenario_id': 'base_id'})
    for case in TOPOLOGY_CONDITIONS:
        for kind in ('rerouted', 'near_switch'):
            a[f'{kind}_{case}'] = feeder.exposure[case][kind][a['fault_bus'].to_numpy()]
    return a


def _zones(values):
    return ';'.join(str(int(z)) for z in sorted(set(values)))


def _absent(values, n_zones=25):
    return ';'.join(str(z) for z in range(n_zones) if z not in set(int(v) for v in values))


def prediction_summary(preds):
    """Accuracy, macro-F1 and flip rate on all held-out realizations, per model fit and condition."""
    rows = []
    for (model, seed, expl, cond), g in preds.groupby(['model', 'seed_index', 'explanation_model', 'condition'],
                                                      dropna=False, sort=False):
        rows.append({'model': model, 'seed_index': seed, 'explanation_model': expl, 'condition': cond,
                     'axis': AXIS_OF[cond], 'realizations': len(g), 'scenarios': g['base_id'].nunique(),
                     'accuracy': g['correct'].mean(), 'macro_f1': macro_f1(g['true_zone'], g['pred']),
                     'flip_rate': g['flip'].mean() if cond != 'clean' else 0.0,
                     'flips': int(g['flip'].sum()), 'measured_pmus': g['measured_pmus'].mean()})
    return pd.DataFrame(rows)


def _decision(df):
    return np.where(df['pred'] != df['clean_pred'], 'CP', np.where(df['clean_pred'] == df['true_zone'], 'UC', 'UW'))


# ---------------------------------------------------------------- per-draw explanation metrics

def _nearest_lost_hops(cfg, feeder, base_index, q, condition, fault_bus):
    lost = loss_order(cfg, feeder, base_index, q)[:LOSS_LEVELS[condition]]
    return int(feeder.hops['nominal'][fault_bus, feeder.pmu_idx[lost]].min())


def draw_metrics(cfg, feeder, scores, arcs, epreds, attrs):
    frames = [M.scenario_metrics(feeder, scores, epreds, k) for k in KS]
    draws = pd.concat(frames, ignore_index=True).merge(attrs, on='base_id', how='left')
    draws['axis'] = draws['condition'].map(AXIS_OF)
    loss = draws['condition'].isin(LOSS_LEVELS)
    draws.loc[loss, 'nearest_lost_pmu_hops'] = [
        _nearest_lost_hops(cfg, feeder, int(r.base_index), int(r.q), r.condition, int(r.fault_bus))
        for r in draws[loss].itertuples()]
    draws['D_draw'] = M.snap(draws['B'] - draws['T'])
    # Audit N2: arcs with an exactly zero mask (GNNExplainer's hard mask: no gradient at its first step).
    draws['zero_arcs_mean'] = [float((arcs[(r.explainer, r.base_id, r.condition, int(r.q))] == 0).sum(1).mean())
                               for r in draws.itertuples()]
    return draws


def scenario_d(draws, attrs):
    out = pd.concat([M.aggregate_d(draws, g) for g in ('UC', 'UW', 'CP', 'all')], ignore_index=True)
    out = out.merge(attrs, on='base_id', how='left')
    out['axis'] = out['condition'].map(AXIS_OF)
    return out


def primary_families(cfg, scen, draws):
    """Complete 8 x 2 x 3 grid; every count refers to the UC population with defined D (R04)."""
    fam = pd.concat([S.primary_family(scen, cfg, k) for k in KS], ignore_index=True)
    keys = ['explainer', 'condition', 'K']
    uc = scen[(scen['group'] == 'UC') & scen['D'].notna()]
    pop = uc.groupby(keys).agg(B=('B', 'mean'), T=('T', 'mean'), realizations=('draws_defined', 'sum'),
                               zones_represented=('zone', _zones)).reset_index()
    ucd = draws[draws['group'] == 'UC'].merge(uc[['explainer', 'base_id', 'condition', 'K']], on=['explainer', 'base_id', 'condition', 'K'])
    pairs = ucd.groupby(keys).agg(pairs_defined=('T_pairs', 'sum'), pairs_attempted=('T_pairs_attempted', 'sum'),
                                  uc_draws_undefined=('T', lambda s: int(s.isna().sum()))).reset_index()
    every = draws.groupby(keys).agg(realizations_all_inputs=('q', 'size'),
                                    scenarios_all_inputs=('base_id', 'nunique')).reset_index()
    ucall = draws[draws['group'] == 'UC'].groupby(keys).agg(uc_scenarios=('base_id', 'nunique'),
                                                           uc_realizations=('q', 'size')).reset_index()
    out = fam.drop(columns=['zones']).merge(pop, on=keys, how='left').merge(pairs, on=keys, how='left') \
        .merge(every, on=keys, how='left').merge(ucall, on=keys, how='left')
    for col in ('realizations', 'pairs_defined', 'pairs_attempted', 'uc_draws_undefined', 'realizations_all_inputs',
                'scenarios_all_inputs', 'uc_scenarios', 'uc_realizations'):
        out[col] = out[col].fillna(0).astype(int)
    out['zones_represented'] = out['zones_represented'].fillna('')
    out['zones'] = out['zones_represented'].map(lambda s: len(s.split(';')) if s else 0)
    out['zones_absent'] = out['zones_represented'].map(lambda s: _absent([int(z) for z in s.split(';')] if s else []))
    out['uc_scenarios_D_undefined'] = out['uc_scenarios'] - out['n']
    return out


# ---------------------------------------------------------------- agreement

def agreement_table(cfg, feeder, scores, epreds, attrs):
    """Cross-explainer agreement per input, with within-method, random, receptive-field and degree
    references; each method's own references match its realized set sizes (F08)."""
    deg_scores = M.degree_scores(feeder)
    base_index = attrs.set_index('base_id')['base_index']
    pred = epreds.set_index(['base_id', 'condition', 'q'])
    rows = []
    for (e, base, cond, q), a in scores.items():
        if e != 'gnnexplainer' or ('pgexplainer', base, cond, q) not in scores:
            continue
        b = scores[('pgexplainer', base, cond, q)]
        key = (int(base_index[base]), CONDITIONS.index(cond), q)
        for k in KS:
            sa, sb = M.topk_mask(a, k), M.topk_mask(b, k)
            agree = M.agreement(a, b, k)
            g = rng(cfg, 'reference', *key, k, 0)
            rand = np.nanmean([np.nanmean(M.jaccard_matrix(M.random_sets(g, sa.sum(1), feeder.n),
                                                          M.random_sets(g, sb.sum(1), feeder.n)))
                               for _ in range(RANDOM_DRAWS)])
            deg = M.topk_mask(deg_scores, k)[None]
            p = pred.loc[(base, cond, q)]
            field = receptive_field(feeder, p['config'], int(p['pred']))
            own = {}
            for x, sx in (('gnnexplainer', sa), ('pgexplainer', sb)):
                gx = rng(cfg, 'reference', *key, k, 3, EXPLAINERS.index(x))
                for ref, make in (('random', lambda: M.random_sets(gx, sx.sum(1), feeder.n)),
                                  ('field', lambda: _field_sets(gx, sx.sum(1), field, feeder.n))):
                    vals = [np.nanmean(np.diag(M.jaccard_matrix(sx, make()))) for _ in range(RANDOM_DRAWS)]
                    own[f'{ref}_vs_{x}'] = np.nanmean(vals) if np.isfinite(vals).any() else np.nan
            rows.append({'base_id': base, 'condition': cond, 'q': q, 'K': k, **agree, **own,
                         'within_gnnexplainer': M._mean_defined(M.off_diagonal(M.jaccard_matrix(sa, sa)))[0],
                         'within_pgexplainer': M._mean_defined(M.off_diagonal(M.jaccard_matrix(sb, sb)))[0],
                         'random_reference': rand, 'set_size_gnnexplainer': float(sa.sum(1).mean()),
                         'set_size_pgexplainer': float(sb.sum(1).mean()),
                         'degree_vs_gnnexplainer': np.nanmean(M.jaccard_matrix(sa, deg)),
                         'degree_vs_pgexplainer': np.nanmean(M.jaccard_matrix(sb, deg))})
    out = pd.DataFrame(rows).merge(attrs[['base_id', 'zone']], on='base_id')
    out['axis'] = out['condition'].map(AXIS_OF)
    out = out.merge(epreds[['base_id', 'condition', 'q', 'clean_pred', 'pred', 'true_zone']],
                    on=['base_id', 'condition', 'q'], how='left')
    out['group'] = _decision(out)
    return out


AGREE_COLS = ['jaccard', 'spearman', 'within_gnnexplainer', 'within_pgexplainer', 'random_reference',
              'degree_vs_gnnexplainer', 'degree_vs_pgexplainer', 'random_vs_gnnexplainer', 'field_vs_gnnexplainer',
              'random_vs_pgexplainer', 'field_vs_pgexplainer']


def agreement_scenarios(agree):
    """One row per scenario/condition/K and population ('UC' primary, 'all' explained inputs, R07)."""
    frames = []
    for population, rows in (('UC', agree[agree['group'] == 'UC']), ('all', agree)):
        rows = rows.assign(undefined_correlation_pairs=REPS * REPS - rows['spearman_pairs'])
        out = rows.groupby(['base_id', 'condition', 'K', 'zone', 'axis']).agg(
            **{c: (c, 'mean') for c in AGREE_COLS}, realizations=('q', 'size'),
            undefined_correlation_pairs=('undefined_correlation_pairs', 'sum')).reset_index()
        frames.append(out.assign(population=population))
    return pd.concat(frames, ignore_index=True)


def agreement_summaries(cfg, ascen):
    """T5.1/F5.1/F5.2 condition summaries and T5.2 paired changes from clean, per population."""
    summary, changes = [], []
    for p_i, population in enumerate(('UC', 'all')):
        sub = ascen[(ascen['K'] == 5) & (ascen['population'] == population)]
        clean = sub[sub['condition'] == 'clean'].set_index('base_id')
        for n, cond in enumerate(CONDITIONS):
            g = sub[sub['condition'] == cond]
            row = {'population': population, 'condition': cond, 'n': int(g['base_id'].nunique()),
                   'realizations': int(g['realizations'].sum()),
                   'undefined_correlations': int(g['spearman'].isna().sum()),
                   'undefined_correlation_pairs': int(g['undefined_correlation_pairs'].sum()),
                   'zones_represented': _zones(g['zone'])}
            for metric in ('jaccard', 'spearman'):
                a = S.bootstrap_mean(g[metric], g['zone'], cfg, key=(6, p_i, n, metric == 'spearman'))
                z = S.bootstrap_mean(g[metric], g['zone'], cfg, key=(7, p_i, n, metric == 'spearman'), weighting='zone')
                row.update({f'n_{metric}': a['n'], metric: a['estimate'], f'{metric}_ci_low': a['ci_low'],
                            f'{metric}_ci_high': a['ci_high'], f'zone_{metric}': z['estimate'],
                            f'zone_{metric}_ci_low': z['ci_low'], f'zone_{metric}_ci_high': z['ci_high']})
            for c in AGREE_COLS[2:]:
                row[c] = g[c].mean()
                row[f'n_{c}'] = int(g[c].notna().sum())
            summary.append(row)
            if cond == 'clean':
                continue
            paired = g.set_index('base_id').join(clean, rsuffix='_clean', how='inner')
            crow = {'population': population, 'condition': cond, 'n_joined': len(paired),
                    'realizations': int(paired['realizations'].sum())}
            for metric in ('jaccard', 'spearman'):
                a = S.paired_difference(paired[metric], paired[f'{metric}_clean'], paired['zone'], cfg,
                                        key=(8, p_i, n, metric == 'spearman'))
                z = S.paired_difference(paired[metric], paired[f'{metric}_clean'], paired['zone'], cfg,
                                        key=(9, p_i, n, metric == 'spearman'), weighting='zone')
                crow.update({f'n_{metric}': a['n'], f'{metric}_unpaired': a['n_unpaired'],
                             f'{metric}_change': a['estimate'], f'{metric}_ci_low': a['ci_low'],
                             f'{metric}_ci_high': a['ci_high'], f'zone_{metric}_change': z['estimate'],
                             f'zone_{metric}_ci_low': z['ci_low'], f'zone_{metric}_ci_high': z['ci_high']})
            crow['n'] = crow['n_jaccard']
            changes.append(crow)
    return pd.DataFrame(summary), pd.DataFrame(changes)


# ---------------------------------------------------------------- proximity

def receptive_field(feeder, config, zone):
    """Buses within two hops (active graph) of any bus of a zone: the GATv2 readout's support (N3)."""
    members = np.flatnonzero(feeder.zone_of_bus == zone)
    return np.flatnonzero((feeder.hops[config][members] <= 2).any(axis=0))


def _field_sets(g, sizes, field, n):
    """Uniform subsets of the receptive field with exactly the requested sizes; a size larger than the
    field cannot be matched, so that repetition's reference set stays empty (undefined) and is counted."""
    out = np.zeros((len(sizes), n), dtype=bool)
    for r, size in enumerate(sizes):
        if int(size) <= field.size:
            out[r, g.permutation(field)[:int(size)]] = True
    return out


def proximity_table(cfg, feeder, scores, epreds, attrs):
    """Hop proximity of top-K sets for both explainers and the references, every condition.

    F08 (R02): random references are drawn separately for each explainer with that explainer's
    realized per-repetition set sizes, uniformly over all buses ('random_<explainer>') and over the
    predicted zone's two-hop receptive field ('field_<explainer>', audit N3). The degree ranking is
    the fixed nominal-degree top-K-with-ties set.
    """
    pred = epreds.set_index(['base_id', 'condition', 'q'])
    base_index = attrs.set_index('base_id')['base_index']
    deg = M.degree_scores(feeder)
    rows = []
    for (e, base, cond, q), a in scores.items():
        p = pred.loc[(base, cond, q)]
        hops = feeder.hops[p['config']][int(p['fault_bus'])]
        field = receptive_field(feeder, p['config'], int(p['pred']))
        key = (int(base_index[base]), CONDITIONS.index(cond), q)
        group = M.decision_group(p['clean_pred'], p['true_zone'], p['pred'])
        for k in KS:
            sets = M.topk_mask(a, k)
            sizes = sets.sum(1)
            g = rng(cfg, 'reference', *key, k, 1, EXPLAINERS.index(e))
            sources = {e: M.proximity(sets, hops),
                       f'random_{e}': np.vstack([M.proximity(M.random_sets(g, sizes, feeder.n), hops)
                                                 for _ in range(RANDOM_DRAWS)]),
                       f'field_{e}': np.vstack([M.proximity(_field_sets(g, sizes, field, feeder.n), hops)
                                                for _ in range(RANDOM_DRAWS)])}
            if e == 'gnnexplainer':
                sources['degree'] = M.proximity(M.topk_mask(deg, k)[None], hops)
            for src, pr in sources.items():
                defined = np.isfinite(pr[:, 0])
                rows.append({'base_id': base, 'condition': cond, 'q': q, 'K': k, 'source': src,
                             'matched_to': e if src != 'degree' else '', 'group': group,
                             'hop_mean': np.nanmean(pr[:, 0]) if defined.any() else np.nan,
                             'hop_median': np.nanmean(pr[:, 1]) if defined.any() else np.nan,
                             'within_one_hop': np.nanmean(pr[:, 2]) if defined.any() else np.nan,
                             'set_size': float(np.mean(pr[:, 3])), 'empty_sets': int((~defined).sum()),
                             'requested_size': float(sizes.mean()), 'field_size': int(field.size),
                             'infeasible_sets': int((sizes > field.size).sum()) if src.startswith('field_') else 0})
    out = pd.DataFrame(rows).merge(attrs[['base_id', 'zone']], on='base_id')
    out['axis'] = out['condition'].map(AXIS_OF)
    return out


def proximity_scenarios(prox):
    """Scenario means over defined draws, per population ('UC' primary, 'all')."""
    frames = []
    for population, rows in (('UC', prox[prox['group'] == 'UC']), ('all', prox)):
        rows = rows[rows['hop_mean'].notna()]
        out = rows.groupby(['base_id', 'condition', 'source', 'K', 'zone', 'axis']).agg(
            hop_mean=('hop_mean', 'mean'), hop_median=('hop_median', 'mean'),
            within_one_hop=('within_one_hop', 'mean'), set_size=('set_size', 'mean'),
            realizations=('q', 'size')).reset_index()
        frames.append(out.assign(population=population))
    return pd.concat(frames, ignore_index=True)


def proximity_summary(prox, pscen):
    rows = []
    undefined = prox[prox['group'] == 'UC'].groupby(['source', 'condition', 'K'])['hop_mean'].apply(
        lambda s: int(s.isna().sum()))
    uc = pscen[pscen['population'] == 'UC']
    for src, cond, k in ((s_, c_, k_) for s_ in SOURCES for c_ in CONDITIONS for k_ in KS):
        g = uc[(uc['source'] == src) & (uc['condition'] == cond) & (uc['K'] == k)]
        z = g.groupby('zone')[['hop_mean', 'hop_median', 'within_one_hop']].mean()
        rows.append({'source': src, 'condition': cond, 'K': k, 'population': 'UC', 'n': g['base_id'].nunique(),
                     'realizations': int(g['realizations'].sum()), 'undefined_draws': int(undefined.get((src, cond, k), 0)),
                     'hop_mean': g['hop_mean'].mean() if len(g) else np.nan,
                     'hop_median': g['hop_median'].mean() if len(g) else np.nan,
                     'within_one_hop': g['within_one_hop'].mean() if len(g) else np.nan,
                     'zone_hop_mean': z['hop_mean'].mean() if len(z) else np.nan,
                     'zone_hop_median': z['hop_median'].mean() if len(z) else np.nan,
                     'zone_within_one_hop': z['within_one_hop'].mean() if len(z) else np.nan,
                     'zones': len(z), 'zones_represented': _zones(z.index)})
    return pd.DataFrame(rows)


def proximity_changes(cfg, pscen):
    """Paired scenario-level contrasts (R09), UC population, K = 5, exploratory:
    condition minus clean for each source, and explainer minus its matched references per condition."""
    rows = []
    sub = pscen[(pscen['population'] == 'UC') & (pscen['K'] == 5)]
    wide = sub.pivot_table(index=['base_id', 'condition', 'zone'], columns='source', values='hop_mean').reset_index()
    n = 0
    for src in SOURCES:
        if src not in wide:
            continue
        clean = wide[wide['condition'] == 'clean'].set_index('base_id')[src]
        for cond in PERTURBED:
            g = wide[wide['condition'] == cond].set_index('base_id')
            a, b = g[src], clean.reindex(g.index)
            for weighting in ('scenario', 'zone'):
                r = S.paired_difference(a, b, g['zone'], cfg, key=(11, n), weighting=weighting)
                n += 1
                rows.append({'contrast': 'condition minus clean', 'source': src, 'reference': 'clean',
                             'condition': cond, 'weighting': weighting, **r})
    for e in EXPLAINERS:
        for ref in (f'random_{e}', f'field_{e}', 'degree'):
            if e not in wide or ref not in wide:
                continue
            for cond in CONDITIONS:
                g = wide[wide['condition'] == cond]
                for weighting in ('scenario', 'zone'):
                    r = S.paired_difference(g[e], g[ref], g['zone'], cfg, key=(12, n), weighting=weighting)
                    n += 1
                    rows.append({'contrast': 'explainer minus reference', 'source': e, 'reference': ref,
                                 'condition': cond, 'weighting': weighting, **r})
    out = pd.DataFrame(rows)
    out['metric'], out['K'], out['status'] = 'hop_mean', 5, 'exploratory'
    return out


def reference_stability(cfg, feeder, scores, attrs):
    """Stability of the degree ranking and of independent and frozen random rankings (protocol §9),
    cardinality-matched to each explainer's clean and perturbed set sizes (F08), every K."""
    deg = M.degree_scores(feeder)
    base_index = attrs.set_index('base_id')['base_index']
    rows = []
    for (e, base, cond, q), a in scores.items():
        if cond == 'clean':
            continue
        for k in KS:
            clean, pert = M.topk_mask(scores[(e, base, 'clean', 0)], k), M.topk_mask(a, k)
            cs, ps = clean.sum(1), pert.sum(1)
            g = rng(cfg, 'reference', int(base_index[base]), CONDITIONS.index(cond), q, k, 2, EXPLAINERS.index(e))
            indep = [M.cross_similarity(M.random_sets(g, cs, feeder.n), M.random_sets(g, ps, feeder.n))[0]
                     for _ in range(RANDOM_DRAWS)]
            seed = int(g.integers(2 ** 31))
            frozen = M.cross_similarity(M.random_sets(np.random.default_rng(seed), cs, feeder.n, frozen=True),
                                        M.random_sets(np.random.default_rng(seed), ps, feeder.n, frozen=True))[0]
            d = M.topk_mask(deg, k)[None]
            rows.append({'explainer': e, 'base_id': base, 'condition': cond, 'q': q, 'K': k,
                         'degree_T': float(M.jaccard_matrix(d, d)[0, 0]),
                         'random_independent_T': np.nanmean(indep) if np.isfinite(indep).any() else np.nan,
                         'random_frozen_T': frozen, 'clean_set_size': float(cs.mean()),
                         'perturbed_set_size': float(ps.mean()), 'random_draws': RANDOM_DRAWS})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- RQ2-RQ4 specifics

def rq2_distance(draws):
    """Per-draw change by hop distance from the fault to the nearest lost PMU (UC draws, K = 5)."""
    d = draws[(draws['K'] == 5) & (draws['group'] == 'UC') & draws['condition'].isin(LOSS_LEVELS)
              & draws['D_draw'].notna()].copy()
    d['distance_bin'] = d['nearest_lost_pmu_hops'].clip(upper=5).astype(int).astype(str).replace({'5': '5+'})
    d['near'] = d['nearest_lost_pmu_hops'] <= 2
    return d.groupby(['explainer', 'condition', 'base_id', 'zone', 'distance_bin', 'near']).agg(
        D_draw=('D_draw', 'mean'), draws=('q', 'size')).reset_index()


def rq3_subgroups(cfg, scen):
    """Exposure comparisons for both cases and both definitions, with the <15 guardrail; every
    planned cell gets a row, empty groups included."""
    rows = []
    sub = scen[(scen['group'] == 'UC') & (scen['K'] == 5)]
    for n, (e, case, definition) in enumerate((e, c, d) for e in EXPLAINERS for c in TOPOLOGY_CONDITIONS
                                              for d in ('rerouted', 'near_switch')):
        g = sub[(sub['explainer'] == e) & (sub['condition'] == case)]
        undefined = int(g['D'].isna().sum())
        g = g[g['D'].notna()]
        exposed, comp = g[g[f'{definition}_{case}']], g[~g[f'{definition}_{case}']]
        status = S.subgroup_status(exposed['base_id'].nunique(), comp['base_id'].nunique())
        row = {'explainer': e, 'condition': case, 'definition': definition, 'status': status,
               'n_parent': len(g), 'uc_D_undefined': undefined,
               'n_exposed': exposed['base_id'].nunique(), 'n_comparison': comp['base_id'].nunique(),
               'zones_exposed': _zones(exposed['zone']), 'zones_comparison': _zones(comp['zone']),
               'D_exposed': exposed['D'].mean() if len(exposed) else np.nan,
               'D_comparison': comp['D'].mean() if len(comp) else np.nan}
        if status == 'inferential':
            g_rng = rng(cfg, 'bootstrap', 3, n)
            a, b = exposed['D'].to_numpy(), comp['D'].to_numpy()
            diff = a[g_rng.integers(0, a.size, (cfg.bootstrap, a.size))].mean(1) - \
                b[g_rng.integers(0, b.size, (cfg.bootstrap, b.size))].mean(1)
            row.update(diff=row['D_exposed'] - row['D_comparison'],
                       diff_ci_low=np.percentile(diff, 2.5), diff_ci_high=np.percentile(diff, 97.5))
        rows.append(row)
    return pd.DataFrame(rows)


def rq3_boxes(scen):
    """Box statistics (Tukey whiskers within 1.5 IQR) of distinct eligible scenario D for F3.2."""
    rows = []
    sub = scen[(scen['group'] == 'UC') & (scen['K'] == 5) & scen['condition'].isin(TOPOLOGY_CONDITIONS)]
    for (e, case), g in sub.groupby(['explainer', 'condition']):
        for definition in ('rerouted', 'near_switch'):
            for exposed in (True, False):
                v = g.loc[g[f'{definition}_{case}'] == exposed, 'D'].dropna().to_numpy()
                if not v.size:
                    continue
                q1, med, q3 = np.percentile(v, [25, 50, 75])
                lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
                rows.append({'explainer': e, 'condition': case, 'definition': definition, 'exposed': exposed,
                             'n': v.size, 'med': med, 'q1': q1, 'q3': q3,
                             'whislo': v[v >= lo].min(), 'whishi': v[v <= hi].max()})
    return pd.DataFrame(rows)


def coverage_table(feeder, epreds, attrs, sample):
    """Zone observability per loss level: PMUs left, clean-correct and eligible scenarios/realizations."""
    e = epreds[epreds['base_id'].isin(sample)].merge(attrs[['base_id', 'zone']], on='base_id')
    clean_ok = e[(e['condition'] == 'clean') & e['correct']].groupby('zone')['base_id'].nunique()
    rows = []
    for cond in ('clean', *LOSS_LEVELS):
        lost = LOSS_LEVELS.get(cond, 0)
        g = e[e['condition'] == cond]
        uc = g[(g['clean_pred'] == g['true_zone']) & ~g['flip']]
        for z in range(len(feeder.anchors)):
            rows.append({'condition': cond, 'zone': z, 'anchor': feeder.anchors[z], 'pmus_remaining': 25 - lost,
                         'buses_measured_fraction': (25 - lost) / feeder.n,
                         'sample_scenarios': g[g['zone'] == z]['base_id'].nunique(),
                         'clean_correct': int(clean_ok.get(z, 0)),
                         'eligible_scenarios': uc[uc['zone'] == z]['base_id'].nunique(),
                         'eligible_realizations': int((uc['zone'] == z).sum())})
    return pd.DataFrame(rows)


def coverage_totals(coverage):
    cols = ['sample_scenarios', 'clean_correct', 'eligible_scenarios', 'eligible_realizations']
    out = coverage.groupby('condition', sort=False).agg(
        pmus_remaining=('pmus_remaining', 'first'), buses_measured_fraction=('buses_measured_fraction', 'first'),
        **{c: (c, 'sum') for c in cols}).reset_index()
    out['zone'] = 'all'
    out['zones_with_eligible'] = coverage[coverage['eligible_scenarios'] > 0].groupby('condition').size() \
        .reindex(out['condition']).fillna(0).astype(int).to_numpy()
    return out


def decision_counts(epreds, sample):
    e = epreds[epreds['base_id'].isin(sample) & (epreds['condition'] != 'clean')].copy()
    e['group'] = _decision(e)
    real = e.pivot_table(index='condition', columns='group', values='base_id', aggfunc='size', fill_value=0)
    dist = e.pivot_table(index='condition', columns='group', values='base_id', aggfunc='nunique', fill_value=0)
    out = real.add_suffix('_realizations').join(dist.add_suffix('_scenarios'))
    return out.reindex(list(PERTURBED)).fillna(0).astype(int).rename_axis('condition').reset_index()


def h4_table(psum, fam, preds, manifest):
    """Descriptive H4 screen with its exact denominators (F06; R08)."""
    ex = psum[psum['explanation_model'] & (psum['condition'] != 'clean')]
    screen = S.h4_screen(dict(zip(ex['condition'], ex['flip_rate'])), fam[fam['K'] == 5])
    test_ids = manifest.loc[(manifest['split'] == 'test') & manifest['valid_nominal'], 'base_scenario_id']
    e = preds[preds['explanation_model']]
    rows = []
    for cond in screen['condition']:
        g = e[e['condition'] == cond]
        reps = g.groupby('base_id').size().max() if len(g) else 0
        d = fam[(fam['K'] == 5) & (fam['condition'] == cond)].set_index('explainer')
        rows.append({'condition': cond, 'prediction_flips': int(g['flip'].sum()), 'prediction_valid_pairs': len(g),
                     'prediction_scenarios': g['base_id'].nunique(),
                     'prediction_pairs_attempted': int(len(test_ids) * reps),
                     'prediction_pairs_missing': int(len(test_ids) * reps - len(g)),
                     **{f'{x}_D_n': int(d.loc[x, 'n']) if x in d.index else 0 for x in EXPLAINERS},
                     **{f'{x}_D_realizations': int(d.loc[x, 'realizations']) if x in d.index else 0 for x in EXPLAINERS},
                     **{f'{x}_D_ci_low': d.loc[x, 'ci_low'] if x in d.index else np.nan for x in EXPLAINERS},
                     **{f'{x}_D_ci_high': d.loc[x, 'ci_high'] if x in d.index else np.nan for x in EXPLAINERS},
                     'interval_scope': 'unadjusted equal-scenario percentile 95% interval, conditional on the selected '
                                       'GATv2 and realized explainer fits; descriptive screen'})
    return screen.merge(pd.DataFrame(rows), on='condition')


def noise_by_family(cfg, scen):
    """T1.2: D by fault family and noise level (UC, K = 5), exploratory."""
    rows = []
    sub = scen[(scen['group'] == 'UC') & (scen['K'] == 5)]
    for n, (e, c, f) in enumerate((e, c, f) for e in EXPLAINERS for c in NOISE_LEVELS
                                  for f in ('LG', 'LL', 'LLG', 'ABCG')):
        g = sub[(sub['explainer'] == e) & (sub['condition'] == c) & (sub['fault_family'] == f)]
        a = S.bootstrap_mean(g['D'], g['zone'], cfg, key=(4, n))
        z = S.bootstrap_mean(g['D'], g['zone'], cfg, key=(5, n), weighting='zone')
        rows.append({'explainer': e, 'condition': c, 'fault_family': f, 'n': a['n'], 'n_undefined': a['n_undefined'],
                     'realizations': int(g.loc[g['D'].notna(), 'draws_defined'].sum()),
                     'estimate': a['estimate'], 'ci_low': a['ci_low'], 'ci_high': a['ci_high'],
                     'zone_estimate': z['estimate'], 'zone_ci_low': z['ci_low'], 'zone_ci_high': z['ci_high']})
    return pd.DataFrame(rows)


def common_survivors(cfg, scen):
    """R05: per axis, the scenarios eligible with defined D at every level of that axis (per explainer
    and K); mean D on that fixed set, to separate selection from change among the same scenarios."""
    rows = []
    sub = scen[(scen['group'] == 'UC') & scen['D'].notna()]
    levels = {'noise': list(NOISE_LEVELS), 'pmu_loss': list(LOSS_LEVELS), 'topology': list(TOPOLOGY_CONDITIONS)}
    n = 0
    for e in EXPLAINERS:
        for k in KS:
            for axis, conds in levels.items():
                g = sub[(sub['explainer'] == e) & (sub['K'] == k) & sub['condition'].isin(conds)]
                sets = [set(g.loc[g['condition'] == c, 'base_id']) for c in conds]
                common = set.intersection(*sets) if sets else set()
                for c in conds:
                    v = g[(g['condition'] == c) & g['base_id'].isin(common)]
                    a = S.bootstrap_mean(v['D'], v['zone'], cfg, key=(10, n))
                    n += 1
                    rows.append({'explainer': e, 'K': k, 'axis': axis, 'condition': c, 'common_n': len(common),
                                 'severity_n': len(sets[conds.index(c)]), 'zones_represented': _zones(v['zone']),
                                 'estimate': a['estimate'], 'ci_low': a['ci_low'], 'ci_high': a['ci_high']})
    return pd.DataFrame(rows)


def scenario_similarity_probability(draws, epreds):
    """F4.2: within-scenario mean T and clean-class probability change, all decision groups (K = 5)."""
    d = draws[draws['K'] == 5].merge(epreds[['base_id', 'condition', 'q', 'delta_p_clean_class']],
                                      on=['base_id', 'condition', 'q'])
    return d.groupby(['base_id', 'condition', 'explainer', 'axis', 'zone']).agg(
        T=('T', 'mean'), delta_p_clean_class=('delta_p_clean_class', 'mean'), realizations=('q', 'size'),
        T_undefined=('T', lambda s: int(s.isna().sum())),
        changed_predictions=('group', lambda s: int((s == 'CP').sum()))).reset_index()


# ---------------------------------------------------------------- predictions

def prediction_baselines(psum):
    """T7.2: three-seed mean and sample standard deviation per model and condition (training-seed spread)."""
    rows = []
    for (model, cond), g in psum.groupby(['model', 'condition'], sort=False):
        rows.append({'model': model, 'condition': cond, 'seeds': len(g), 'scenarios': int(g['scenarios'].max()),
                     'realizations': int(g['realizations'].max()),
                     'accuracy_mean': g['accuracy'].mean(), 'accuracy_std': g['accuracy'].std(ddof=1),
                     'macro_f1_mean': g['macro_f1'].mean(), 'macro_f1_std': g['macro_f1'].std(ddof=1),
                     'flip_rate_mean': g['flip_rate'].mean()})
    return pd.DataFrame(rows)


def prediction_intervals(cfg, preds):
    """R09: scenario-bootstrap intervals for accuracy, macro-F1, flip rate and their clean-to-condition
    changes, for the explained GATv2 and the MLP of the same seed index. Base scenarios are resampled
    jointly with all their realizations; macro-F1 is recomputed in every resample."""
    rows = []
    seed = preds.loc[preds['explanation_model'], 'seed_index'].iloc[0]
    fits = {'gatv2': preds[preds['explanation_model']],
            'mlp': preds[(preds['model'] == 'mlp') & (preds['seed_index'] == seed)]}
    for m_i, (model, df) in enumerate(fits.items()):
        clean = df[df['condition'] == 'clean'].set_index('base_id')
        for c_i, cond in enumerate(CONDITIONS):
            g = df[df['condition'] == cond]
            bases = np.array(sorted(set(g['base_id']) & set(clean.index)))
            if not bases.size:
                continue
            g = g[g['base_id'].isin(bases)].sort_values(['base_id', 'q'])
            reps = g.groupby('base_id').size()
            if reps.nunique() != 1:
                raise ValueError(f'{model}/{cond}: unequal realizations per scenario')
            r = int(reps.iloc[0])
            true = g['true_zone'].to_numpy().reshape(-1, r)
            pred = g['pred'].to_numpy().reshape(-1, r)
            flip = g['flip'].to_numpy().reshape(-1, r)
            c_true, c_pred = clean.loc[bases, 'true_zone'].to_numpy(), clean.loc[bases, 'pred'].to_numpy()
            gen = rng(cfg, 'bootstrap', 13, m_i, c_i)
            idx = gen.integers(0, bases.size, (cfg.bootstrap, bases.size))

            def stats(i):
                acc = (true[i] == pred[i]).mean()
                f1 = macro_f1(true[i].ravel(), pred[i].ravel())
                c_acc = (c_true[i] == c_pred[i]).mean()
                c_f1 = macro_f1(c_true[i], c_pred[i])
                return acc, f1, flip[i].mean(), acc - c_acc, f1 - c_f1

            point = stats(np.arange(bases.size))
            boots = np.array([stats(i) for i in idx])
            lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
            for j, name in enumerate(('accuracy', 'macro_f1', 'flip_rate', 'accuracy_change', 'macro_f1_change')):
                rows.append({'model': model, 'seed_index': seed, 'condition': cond, 'metric': name,
                             'estimate': point[j], 'ci_low': lo[j], 'ci_high': hi[j],
                             'scenarios': int(bases.size), 'realizations': int(bases.size * r)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- sensitivity (RQ7)

def _light_draws(scores, epreds, k):
    """B, T, same-fit, agreement and own-set proximity per draw from (possibly reduced) repetitions."""
    pred = epreds.set_index(['base_id', 'condition', 'q'])
    rows = []
    for (e, base, cond, q), a in scores.items():
        p = pred.loc[(base, cond, q)]
        cs, ps = M.topk_mask(scores[(e, base, 'clean', 0)], k), M.topk_mask(a, k)
        rows.append({'explainer': e, 'base_id': base, 'condition': cond, 'q': q, 'K': k,
                     'group': M.decision_group(p['clean_pred'], p['true_zone'], p['pred']),
                     'B': M.clean_reference(cs)[0],
                     'T': M.cross_similarity(cs, ps)[0] if cond != 'clean' else np.nan,
                     'same_fit': M.same_fit_similarity(cs, ps)[0] if e == 'pgexplainer' and cond != 'clean' else np.nan,
                     'rho_B': np.nan, 'rho_T': np.nan, 'hop_mean': np.nan, 'within_one_hop': np.nan,
                     'set_size_mean': float(ps.sum(1).mean())})
    return pd.DataFrame(rows)


def _light_agreement(scores, epreds, feeder, k):
    pred = epreds.set_index(['base_id', 'condition', 'q'])
    rows = []
    for (e, base, cond, q), a in scores.items():
        if e != 'gnnexplainer':
            continue
        p = pred.loc[(base, cond, q)]
        agree = M.agreement(a, scores[('pgexplainer', base, cond, q)], k)
        own = {x: M.proximity(M.topk_mask(scores[(x, base, cond, q)], k),
                              feeder.hops[p['config']][int(p['fault_bus'])])[:, 0] for x in EXPLAINERS}
        rows.append({'base_id': base, 'condition': cond, 'q': q, 'K': k,
                     'group': M.decision_group(p['clean_pred'], p['true_zone'], p['pred']),
                     'jaccard': agree['jaccard'], 'spearman': agree['spearman'],
                     **{f'hop_{x}': np.nanmean(v) if np.isfinite(v).any() else np.nan for x, v in own.items()}})
    return pd.DataFrame(rows)


def effect_rows(draws, agree, attrs):
    """Every T7.1 effect at each K from per-draw tables (full or leave-one-repetition-out)."""
    rows = []
    scen = pd.concat([M.aggregate_d(draws[draws['condition'] != 'clean'], g) for g in ('UC', 'CP')],
                     ignore_index=True).merge(attrs, on='base_id')
    for e in EXPLAINERS:
        for k in KS:
            for c in PERTURBED:
                g = scen[(scen['explainer'] == e) & (scen['K'] == k) & (scen['condition'] == c)]
                uc, cp = g[g['group'] == 'UC'].dropna(subset=['D']), g[g['group'] == 'CP']['D'].dropna()
                rows.append({'rq': RQ_OF_AXIS[AXIS_OF[c]], 'effect': 'mean D', 'condition': c, 'definition': '',
                             'explainer': e, 'K': k, 'n': len(uc), 'status': 'primary' if k == 5 else 'sensitivity',
                             'estimate': uc['D'].mean() if len(uc) else np.nan})
                rows.append({'rq': 'RQ4', 'effect': 'CP minus UC D', 'condition': c, 'definition': '', 'explainer': e,
                             'K': k, 'n': len(uc), 'n_exposed': len(cp), 'n_comparison': len(uc),
                             'status': 'descriptive', 'estimate': cp.mean() - uc['D'].mean() if len(cp) and len(uc) else np.nan})
                if c in TOPOLOGY_CONDITIONS:
                    for definition in ('rerouted', 'near_switch'):
                        ex, co = uc[uc[f'{definition}_{c}']], uc[~uc[f'{definition}_{c}']]
                        rows.append({'rq': 'RQ3', 'effect': 'exposed minus comparison D', 'condition': c,
                                     'definition': definition, 'explainer': e, 'K': k, 'n': len(uc),
                                     'n_exposed': len(ex), 'n_comparison': len(co),
                                     'status': S.subgroup_status(len(ex), len(co)),
                                     'estimate': ex['D'].mean() - co['D'].mean() if len(ex) and len(co) else np.nan})
                if c in LOSS_LEVELS:
                    d = draws[(draws['explainer'] == e) & (draws['K'] == k) & (draws['condition'] == c)
                              & (draws['group'] == 'UC') & draws['T'].notna()]
                    d = d.assign(D_draw=M.snap(d['B'] - d['T']), near=d['nearest_lost_pmu_hops'] <= 2)
                    per = d.groupby(['base_id', 'near'])['D_draw'].mean().reset_index()
                    near, far = per[per['near']]['D_draw'], per[~per['near']]['D_draw']
                    rows.append({'rq': 'RQ2', 'effect': 'near minus far D', 'condition': c,
                                 'definition': 'nearest_lost_pmu_hops <= 2', 'explainer': e, 'K': k, 'n': len(uc),
                                 'n_exposed': near.size, 'n_comparison': far.size, 'status': 'exploratory',
                                 'estimate': near.mean() - far.mean() if near.size and far.size else np.nan})
    ua = agree[agree['group'] == 'UC'].groupby(['base_id', 'condition', 'K'])[['jaccard', 'spearman']].mean().reset_index()
    for k in KS:
        a = ua[ua['K'] == k]
        clean = a[a['condition'] == 'clean'].set_index('base_id')
        for c in PERTURBED:
            p = a[a['condition'] == c].set_index('base_id').join(clean, rsuffix='_clean', how='inner')
            for metric, name in (('jaccard', 'Jaccard'), ('spearman', 'Spearman')):
                v = (p[metric] - p[f'{metric}_clean']).dropna()
                rows.append({'rq': 'RQ5', 'effect': f'{name} change from clean', 'condition': c, 'definition': '',
                             'explainer': 'both', 'K': k, 'n': len(v), 'status': 'exploratory',
                             'estimate': v.mean() if len(v) else np.nan})
    return pd.DataFrame(rows)


def hop_rows(agree_light, pscen=None):
    """RQ6 mean hops per source (UC scenario means) from light rows or from the full scenario table."""
    rows = []
    if pscen is not None:
        for (src, c, k), g in pscen[pscen['population'] == 'UC'].groupby(['source', 'condition', 'K']):
            rows.append({'rq': 'RQ6', 'effect': 'mean hops', 'condition': c, 'definition': '', 'explainer': src,
                         'K': k, 'n': g['base_id'].nunique(), 'status': 'exploratory', 'estimate': g['hop_mean'].mean()})
        return pd.DataFrame(rows)
    u = agree_light[agree_light['group'] == 'UC']
    for x in EXPLAINERS:
        s = u.groupby(['base_id', 'condition', 'K'])[f'hop_{x}'].mean().dropna().reset_index()
        for (c, k), g in s.groupby(['condition', 'K']):
            rows.append({'rq': 'RQ6', 'effect': 'mean hops', 'condition': c, 'definition': '', 'explainer': x,
                         'K': k, 'n': len(g), 'status': 'exploratory', 'estimate': g[f'hop_{x}'].mean()})
    return pd.DataFrame(rows)


def sensitivity_effects(feeder, draws, attrs, scores, epreds, pscen):
    """T7.1 registry over the complete planned key grid: estimate, sign, n, five leave-one-repetition-out
    values and their range for every effect family, and the condition's PGExplainer same-fit versus
    cross-fit diagnostics (scenario-weighted, R03) on every applicable row. Also returns the per-drop
    mean D table for F7.2."""
    keys = ['rq', 'effect', 'condition', 'definition', 'explainer', 'K']
    hops = draws[['explainer', 'base_id', 'condition', 'q', 'K', 'nearest_lost_pmu_hops']]
    full_light = pd.concat([_light_agreement(scores, epreds, feeder, k) for k in KS], ignore_index=True)
    full = pd.concat([effect_rows(draws, full_light, attrs), hop_rows(None, pscen)], ignore_index=True)
    loo = []
    for drop in range(REPS):
        reduced = {key: v[[r for r in range(REPS) if r != drop]] for key, v in scores.items()}
        d = pd.concat([_light_draws(reduced, epreds, k) for k in KS], ignore_index=True)
        d = d.merge(hops, on=['explainer', 'base_id', 'condition', 'q', 'K'], how='left')
        light = pd.concat([_light_agreement(reduced, epreds, feeder, k) for k in KS], ignore_index=True)
        loo.append(pd.concat([effect_rows(d, light, attrs), hop_rows(light)], ignore_index=True).assign(dropped_r=drop))
    loo = pd.concat(loo, ignore_index=True)
    ranges = loo.groupby(keys)['estimate'].agg(loo_min='min', loo_max='max',
                                                 loo_values=lambda s: ';'.join(f'{v:.6g}' for v in s)).reset_index()
    pg = draws[(draws['explainer'] == 'pgexplainer') & (draws['group'] == 'UC')]
    pg = pg.groupby(['condition', 'K', 'base_id'])[['same_fit', 'T']].mean().groupby(['condition', 'K']).agg(
        pg_same_fit=('same_fit', 'mean'), pg_cross_fit=('T', 'mean'), pg_diagnostic_n=('T', 'count')).reset_index()
    grid = registry_keys()
    out = grid.merge(full, on=keys, how='left').merge(ranges, on=keys, how='left')
    out = out.merge(pg, on=['condition', 'K'], how='left')
    out['sign'] = np.sign(out['estimate'])
    out['n'] = out['n'].fillna(0).astype(int)
    loo_d = loo[loo['effect'] == 'mean D'][['explainer', 'condition', 'K', 'dropped_r', 'estimate']] \
        .rename(columns={'estimate': 'D'})
    return out, loo_d


def registry_keys():
    rows = []
    for c in PERTURBED:
        for e in EXPLAINERS:
            for k in KS:
                rows.append((RQ_OF_AXIS[AXIS_OF[c]], 'mean D', c, '', e, k))
                rows.append(('RQ4', 'CP minus UC D', c, '', e, k))
                if c in LOSS_LEVELS:
                    rows.append(('RQ2', 'near minus far D', c, 'nearest_lost_pmu_hops <= 2', e, k))
                if c in TOPOLOGY_CONDITIONS:
                    rows += [('RQ3', 'exposed minus comparison D', c, d, e, k) for d in ('rerouted', 'near_switch')]
        for k in KS:
            rows += [('RQ5', f'{m} change from clean', c, '', 'both', k) for m in ('Jaccard', 'Spearman')]
    rows += [('RQ6', 'mean hops', c, '', s, k) for c in CONDITIONS for s in SOURCES for k in KS]
    return pd.DataFrame(rows, columns=['rq', 'effect', 'condition', 'definition', 'explainer', 'K'])


# ---------------------------------------------------------------- remaining tables

def config_table(feeder, manifest, status):
    rows = []
    test = manifest[manifest['split'] == 'test']
    for config in ('nominal', *TOPOLOGY_CONDITIONS):
        st = status[(status['physical_topology_id'] == config) & status['base_scenario_id'].isin(test['base_scenario_id'])]
        case = SWITCH_CASES.get(config)
        paired = test['valid_nominal'] & test[f'valid_{config}']
        rows.append({'configuration': config,
                     'opened': '-'.join(case['opened_pair']) if case else '151-300; 54-94 (normally open)',
                     'closed': '-'.join(case['closed_pair']) if case else 'none',
                     'buses': feeder.n, 'adjacencies': len(feeder.adjacencies[config]),
                     'test_scenarios': len(test), 'valid': int((st['status'] == 'ok').sum()),
                     'paired_with_nominal': int(paired.sum()),
                     'exclusions': '; '.join(f'{k}: {v}' for k, v in st.loc[st['status'] != 'ok', 'exclusion_reason']
                                             .value_counts().items()) or 'none'})
    return pd.DataFrame(rows)


def simulation_visibility(manifest, status):
    """Audit N5/N6: valid scenarios whose voltage change at the PMU buses is at or below 1e-3 p.u.,
    and faultable buses that never received a valid sample, by zone and family."""
    s = status[status['physical_topology_id'] == 'nominal'].merge(
        manifest[['base_scenario_id', 'zone', 'anchor', 'fault_family', 'fault_bus_id', 'split']], on='base_scenario_id')
    ok = s[s['status'] == 'ok']
    rows = []
    for (z, anchor, fam), g in s.groupby(['zone', 'anchor', 'fault_family']):
        v = g[g['status'] == 'ok']
        rows.append({'zone': z, 'anchor': anchor, 'fault_family': fam, 'scenarios': len(g), 'valid': len(v),
                     'valid_test': int((v['split'] == 'test').sum()),
                     'invisible_at_pmus': int((v['max_pmu_voltage_change_pu'] <= 1e-3).sum()),
                     'excluded': len(g) - len(v),
                     'buses_without_valid_sample': ';'.join(sorted(set(g['fault_bus_id']) - set(v['fault_bus_id'])))})
    return pd.DataFrame(rows), ok['max_pmu_voltage_change_pu'].describe().to_frame('max_pmu_voltage_change_pu').T


def example_scenario(cfg, feeder, scores, epreds, sample, attrs):
    """F6.2: the first explanation-sample scenario (sample order) that is clean-correct; fixed rule."""
    e = epreds.set_index(['base_id', 'condition', 'q'])
    for base in sample:
        if (base, 'clean', 0) in e.index and e.loc[(base, 'clean', 0), 'correct']:
            break
    else:
        return pd.DataFrame()
    rows = []
    pmus = set(feeder.pmu_idx.tolist())
    base_index = int(attrs.set_index('base_id').loc[base, 'base_index'])
    for cond in ('clean', 'loss_15'):
        lost = set() if cond == 'clean' else \
            set(feeder.pmu_idx[loss_order(cfg, feeder, base_index, 0)[:LOSS_LEVELS[cond]]].tolist())
        for ex in EXPLAINERS:
            if (ex, base, cond, 0) not in scores:
                continue
            s = scores[(ex, base, cond, 0)].mean(0)
            p = e.loc[(base, cond, 0)]
            for i, bus in enumerate(feeder.bus_ids):
                rows.append({'base_id': base, 'condition': cond, 'explainer': ex, 'bus': bus, 'bus_index': i,
                             'score': s[i], 'fault_bus': int(p['fault_bus']) == i, 'pmu': i in pmus,
                             'pmu_available': i in pmus and i not in lost, 'pred': int(p['pred']),
                             'true_zone': int(p['true_zone'])})
    return pd.DataFrame(rows)


def edge_subset(cfg, epreds, attrs, sample):
    """R12: seeded zone-stratified subset of clean-correct sample scenarios, one per zone per round."""
    e = epreds.set_index(['base_id', 'condition', 'q'])
    zone = attrs.set_index('base_id')['zone']
    eligible = {}
    for b in sample:
        if (b, 'clean', 0) in e.index and e.loc[(b, 'clean', 0), 'correct']:
            eligible.setdefault(int(zone[b]), []).append(b)
    g = rng(cfg, 'reference', 98)
    order = [int(z) for z in g.permutation(sorted(eligible))]
    queues = {z: list(g.permutation(eligible[z])) for z in order}
    chosen = []
    while len(chosen) < EDGE_SUBSET and any(queues.values()):
        for z in order:
            if queues[z] and len(chosen) < EDGE_SUBSET:
                chosen.append(str(queues[z].pop(0)))
    ledger = pd.DataFrame([{'zone': z, 'eligible': len(eligible.get(z, [])),
                            'selected': sum(zone[b] == z for b in chosen)} for z in range(25)])
    return chosen, ledger


def edge_diagnostic(cfg, feeder, model, graphs, arcs, chosen):
    """Secondary §9 check on the fixed clean subset: keep or remove the top 10/20/30 percent of physical
    adjacencies (both arcs) and record the change in the probability of the currently predicted class."""
    by_id = {g.base_id: g for g in graphs if g.condition == 'clean'}
    deg = feeder.degree.astype(float)
    adj = feeder.adjacencies['nominal']
    deg_rank = (deg[adj[:, 0]] + deg[adj[:, 1]]) / 2
    rows = []
    model.eval()
    for n, base in enumerate(chosen):
        g = by_id[base]
        with torch.no_grad():
            p0 = torch.softmax(model(g.x, g.edge_index), 1)[0]
        cls = int(p0.argmax())
        rankings = {'random': rng(cfg, 'reference', 99, n).random(len(adj)), 'degree': deg_rank}
        for ex in EXPLAINERS:
            m = arcs[(ex, base, 'clean', 0)].mean(0)
            rankings[ex] = 0.5 * (m[0::2] + m[1::2])
        for src, score in rankings.items():
            order = np.argsort(-score, kind='stable')
            for frac in EDGE_FRACTIONS:
                top = order[:int(round(frac * len(adj)))]
                for mode in ('keep', 'remove'):
                    sel = np.zeros(len(adj), dtype=bool)
                    sel[top] = True
                    if mode == 'remove':
                        sel = ~sel
                    with torch.no_grad():
                        probs = torch.softmax(model(g.x, g.edge_index[:, torch.from_numpy(np.repeat(sel, 2))]), 1)[0]
                    rows.append({'base_id': base, 'condition': 'clean', 'q': 0, 'source': src, 'fraction': frac,
                                 'edges': len(top), 'mode': mode, 'p_base': float(p0[cls]),
                                 'p_masked': float(probs[cls]), 'delta_p': float(probs[cls] - p0[cls]),
                                 'class_retained': int(probs.argmax()) == cls})
    return pd.DataFrame(rows)


def zone_argmax(feeder, model, graphs, sample):
    """Audit N2: for each clean sample input, the bus that carries each zone's logit in the unmasked
    forward pass (zone max pooling), to read GNNExplainer's zero-gradient arcs against."""
    if not hasattr(model, 'node_scores'):
        return pd.DataFrame()
    rows = []
    chosen = set(sample)
    model.eval()
    for g in graphs:
        if g.condition != 'clean' or g.base_id not in chosen:
            continue
        with torch.no_grad():
            s = model.node_scores(g.x, g.edge_index).numpy()
        for z in range(len(feeder.anchors)):
            members = np.flatnonzero(feeder.zone_of_bus == z)
            top = members[np.argmax(s[members])]
            rows.append({'base_id': g.base_id, 'zone': z, 'argmax_bus': feeder.bus_ids[top],
                         'argmax_hops_to_fault': int(feeder.hops['nominal'][top, g.fault_bus])})
    return pd.DataFrame(rows)


def mask_support(draws):
    """Audit N2: distribution of exactly-zero arcs and positive support per explainer and condition (K = 5)."""
    d = draws[draws['K'] == 5]
    return d.groupby(['explainer', 'condition']).agg(
        zero_arcs_mean=('zero_arcs_mean', 'mean'), zero_arcs_median=('zero_arcs_mean', 'median'),
        zero_arcs_max=('zero_arcs_mean', 'max'), positive_support_mean=('positive_support_mean', 'mean'),
        unique_scores_mean=('unique_scores_mean', 'mean'), constant_vectors=('constant_vectors', 'sum'),
        empty_sets=('empty_sets', 'sum'), draws=('q', 'size')).reset_index()


# ---------------------------------------------------------------- driver

def analyze(cfg, feeder, manifest, status, preds, sample, model, test_graphs):
    """Compute every analysis table; write them to OUT/tables/supporting and return them."""
    index, scores, arcs = load_masks(cfg)
    attrs = scenario_attributes(feeder, manifest)
    epreds = preds[preds['explanation_model'] & preds['base_id'].isin(sample)].copy()
    psum = prediction_summary(preds)
    draws = draw_metrics(cfg, feeder, scores, arcs, epreds, attrs)
    scen = scenario_d(draws, attrs)
    fam = primary_families(cfg, scen, draws)
    agree = agreement_table(cfg, feeder, scores, epreds, attrs)
    prox = proximity_table(cfg, feeder, scores, epreds, attrs)
    ascen, pscen = agreement_scenarios(agree), proximity_scenarios(prox)
    agree_sum, agree_chg = agreement_summaries(cfg, ascen)
    cov = coverage_table(feeder, epreds, attrs, sample)
    registry, loo = sensitivity_effects(feeder, draws, attrs, scores, epreds, pscen)
    chosen, subset_ledger = edge_subset(cfg, epreds, attrs, sample)
    visibility, pmu_change = simulation_visibility(manifest, status)
    tables = {
        'prediction_summary': psum, 'prediction_baselines': prediction_baselines(psum),
        'prediction_intervals': prediction_intervals(cfg, preds), 'draws': draws, 'scenario_d': scen,
        'primary_family': fam, 'noise_by_family': noise_by_family(cfg, scen), 'common_survivors': common_survivors(cfg, scen),
        'agreement': agree, 'agreement_scenarios': ascen, 'agreement_summary': agree_sum, 'agreement_changes': agree_chg,
        'proximity': prox, 'proximity_scenarios': pscen, 'proximity_summary': proximity_summary(prox, pscen),
        'proximity_changes': proximity_changes(cfg, pscen), 'reference_stability': reference_stability(cfg, feeder, scores, attrs),
        'rq2_distance': rq2_distance(draws), 'rq3_subgroups': rq3_subgroups(cfg, scen), 'rq3_boxes': rq3_boxes(scen),
        'coverage': cov, 'coverage_totals': coverage_totals(cov), 'decision_counts': decision_counts(preds[preds['explanation_model']], sample),
        'h4_screen': h4_table(psum, fam, preds, manifest), 'leave_one_out': loo, 'sensitivity_effects': registry,
        'configurations': config_table(feeder, manifest, status), 'simulation_visibility': visibility,
        'pmu_voltage_change_summary': pmu_change, 'example_scenario': example_scenario(cfg, feeder, scores, epreds, sample, attrs),
        'edge_diagnostic': edge_diagnostic(cfg, feeder, model, test_graphs, arcs, chosen),
        'edge_diagnostic_subset': subset_ledger, 'zone_argmax': zone_argmax(feeder, model, test_graphs, sample),
        'mask_support': mask_support(draws),
        'explanation_runtime': index.groupby(['explainer', 'condition'])['runtime'].describe().reset_index(),
        'scenario_similarity_probability': scenario_similarity_probability(draws, epreds),
    }
    folder = cfg.dirs['tables'] / 'supporting'
    folder.mkdir(parents=True, exist_ok=True)
    for stale in folder.glob('*.csv'):
        if stale.stem not in tables:
            stale.unlink()
    for name, df in tables.items():
        df.to_csv(folder / f'{name}.csv', index=False)
    return tables
