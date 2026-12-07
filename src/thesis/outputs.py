"""Proposal outputs F1.1–T7.2, rendered exclusively from analysis tables.

No aggregation, bootstrap, hypothesis test, distance or prediction is computed here.
Missing analysis summaries stay empty and are named in ``missing_analysis`` metadata,
the saved output manifest, and the affected figure/table. Optional analysis tables are
specified by SUMMARY_SCHEMAS below; adding those CSVs completes the same renderers.

``load_tables`` reads cfg's output directory. To render an existing run elsewhere,
load with the source Config, then render with a destination Config. Returned figures
remain open for the notebook; the caller owns their lifetime. No plt.show() is used.
"""
import json
from itertools import product
from pathlib import Path
import textwrap

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import networkx as nx
import numpy as np
import pandas as pd

from .config import CONDITIONS, FAMILIES, SWITCH_CASES
from .analysis import EXPLAINERS, SOURCES, registry_keys

CAPTIONS = {
    'F1.1': 'Figure 1.1. Excess similarity loss D (top-5 Jaccard) with 95 percent bootstrap intervals for GNNExplainer and PGExplainer at 3, 6 and 10 percent noise, on clean-correct scenarios with unchanged predictions, with the common-survivor curve shown separately by a dashed line.',
    'F1.2': 'Figure 1.2. GATv2 and MLP accuracy, macro-F1 and flip rate on all scenario realizations, beside mean D on the primary population, across noise levels; separate panels with their own denominators show whether explanation change appears at lower noise levels than prediction change.',
    'T1.1': 'Table 1.1. Noise results per explainer: eligible scenarios, clean reference B, mean perturbed similarity T, D with 95 percent bootstrap interval, and Holm-adjusted p-value within the 16-contrast primary family.',
    'T1.2': 'Table 1.2. D by fault family (line-to-ground, line-to-line, double-line-to-ground, three-phase) and noise level, showing whether some fault types make explanations more fragile (exploratory).',
    'F2.1': 'Figure 2.1. Mean D for both explainers with 25 (clean reference, D = 0 by definition), 20, 15 and 10 PMUs available, with the fraction of the 130 feeder buses measured on a secondary axis, a fixed common-survivor curve and a prediction-accuracy panel with scenario-bootstrap 95 percent intervals.',
    'F2.2': 'Figure 2.2. Per-draw explanation change grouped by hop distance from the faulted bus to the nearest lost PMU, aggregated within scenario and distance bin, shown separately for 20, 40 and 60 percent loss (not applicable to the clean condition).',
    'T2.1': 'Table 2.1. PMU-loss results per explainer: eligible scenarios and realizations, flip rate, B, perturbed similarity T, D with 95 percent interval and Holm-adjusted p-value.',
    'T2.2': 'Table 2.2. Observability and coverage for all 25 zones: PMUs remaining (20, 15, 10 of 25; 15.4, 11.5 and 7.7 percent of the 130 buses), clean-correct scenarios, and eligible scenarios and realizations per loss level, as a check on survivor bias.',
    'F3.1': 'Figure 3.1. The nominal feeder and the two reconfiguration cases of [@P12] (open 18-135 or 97-197, close 151-300), with PMU positions and the frozen nominal zones; real topology, schematic coordinates.',
    'F3.2': 'Figure 3.2. D per explainer for each reconfiguration under both exposure definitions: top, the re-routed section (source path from bus 150 changes) versus all other buses; bottom, nominal distance of at most two hops to any opened or closed switch endpoint versus farther. Boxes show distinct eligible scenarios and are descriptive where a group has fewer than 15; an unchanged source path does not imply electrically unaffected buses.',
    'T3.1': 'Table 3.1. Configuration definitions and validity: switch states, active buses and adjacencies, and paired sample sizes. Exclusions are listed with their reasons; a separate nominal PMU-visibility ledger reports valid/invisible/excluded scenarios by zone anchor and fault family.',
    'T3.2': 'Table 3.2. Accuracy, macro-F1 and flip rate for GATv2 and MLP, and D per explainer, for the nominal feeder and both reconfiguration cases, including scenario-bootstrap prediction intervals and paired changes; training-seed SD is separate.',
    'F4.1': 'Figure 4.1. Explanation change for scenario realizations with unchanged correct, unchanged wrong and changed predictions, across all perturbation conditions; changed-prediction values are descriptive.',
    'F4.2': 'Figure 4.2. Per-scenario explanation similarity against the change in clean-class probability, coloured by perturbation axis.',
    'T4.1': 'Table 4.1. Decision-outcome counts per condition by scenario realization, with the number of distinct base scenarios in each group (UC: unchanged correct, UW: unchanged wrong, CP: changed prediction). Distinct counts need not sum to S, because one scenario can fall into different groups across draws.',
    'T4.2': 'Table 4.2. Flip rate and D with intervals for every condition, marking those with a flip rate of 5 percent or less (threshold fixed in advance; descriptive screening, not an equivalence test).',
    'F5.1': 'Figure 5.1. UC primary: cross-explainer agreement between GNNExplainer and PGExplainer, top-5 Jaccard and Spearman correlation, for the clean condition and every perturbation condition.',
    'F5.2': "Figure 5.2. UC primary: cross-explainer agreement beside each explainer's within-method repetition agreement and the random and degree-based references, for the clean condition, the highest noise and PMU-loss levels and both reconfiguration cases.",
    'T5.1': 'Table 5.1. UC (primary) and all-explained-input populations: mean cross-explainer Jaccard and Spearman correlation, each with a 95 percent interval, and the number of undefined correlations, for all nine conditions.',
    'T5.2': 'Table 5.2. Paired change in agreement between clean and each perturbed condition, with metric-specific paired/unpaired counts and intervals for UC and all explained inputs (exploratory).',
    'F6.1': 'Figure 6.1. Distribution of mean hop distance from the top-5 buses to the faulted bus for each explainer and its own uniform/receptive-field references (field references undefined above capacity), plus degree, clean and under every perturbation, computed on the active graph of each condition.',
    'F6.2': 'Figure 6.2. One preselected clean-correct scenario drawn on the feeder graph with derived bus scores, the faulted bus and the PMU set, clean and at high PMU loss.',
    'T6.1': 'Table 6.1. UC mean hop distance, median hop distance and within-one-hop fraction per explainer and reference ranking for all nine conditions, with exploratory paired condition-minus-clean and explainer-minus-reference contrasts.',
    'T6.2': 'Table 6.2. Secondary edge diagnostic: base predicted-class probability and its change when the top 10, 20 or 30 percent of edges (13, 26, 39 of 129) are kept or removed, for both explainers and for random and degree-derived rankings at the same sparsity. If the budget does not allow this diagnostic, it is replaced by an explanation-support table computed from cached masks.',
    'F7.1': 'Figure 7.1. Main D and proximity results recomputed for K = 3, 5 and 10 from cached masks.',
    'F7.2': 'Figure 7.2. Explainer randomness: spread of clean similarity across GNNExplainer optimisation seeds and PGExplainer fits, same-fit versus cross-fit PGExplainer stability, the five leave-one-repetition-out recomputations of D, exactly-zero arc support and clean zone-argmax diagnostics.',
    'T7.1': 'Table 7.1. Sign and size of every main effect of RQ1 to RQ6 at K = 3, 5 and 10, with five leave-one-repetition-out values and their range (reference rankings excluded), metric-specific counts, PGExplainer same-fit versus cross-fit diagnostics and zero-gradient support notes.',
    'T7.2': 'Table 7.2. Prediction baselines and run-time budget: three-seed mean and standard deviation of accuracy and macro-F1 for GATv2 and MLP and the majority-class reference in every condition, and example run times per pipeline stage. Scenario-bootstrap prediction intervals and paired changes are separate from training-seed SD. Run times are measured for this run.',
}

OUTPUT_IDS = tuple(CAPTIONS)  # proposal order: F*.1, F*.2, T*.1, T*.2 per RQ
NOISE = CONDITIONS[1:4]
LOSS = CONDITIONS[4:7]
CASES = CONDITIONS[7:]
LABELS = dict(zip(CONDITIONS, ('Clean', 'Noise 3%', 'Noise 6%', 'Noise 10%',
                              'Loss 20%', 'Loss 40%', 'Loss 60%', 'Case 1', 'Case 2')))
NAMES = {'gnnexplainer': 'GNNExplainer', 'pgexplainer': 'PGExplainer',
         'random': 'Random', 'degree': 'Degree', 'gatv2': 'GATv2', 'mlp': 'MLP',
         'majority': 'Majority'}
PALETTE = {'gnnexplainer': '#2673a6', 'pgexplainer': '#d05a32',
           'random': '#7b858b', 'degree': '#8464a3',
           'gatv2': '#2673a6', 'mlp': '#d05a32', 'majority': '#7b858b'}
for _ex, _random, _field in (('gnnexplainer', '#79abc9', '#96c1dc'),
                            ('pgexplainer', '#e59a7b', '#ecb398')):
    PALETTE[f'random_{_ex}'] = _random
    PALETTE[f'field_{_ex}'] = _field
    NAMES[f'random_{_ex}'] = ('GNN' if _ex == 'gnnexplainer' else 'PG') + ' uniform'
    NAMES[f'field_{_ex}'] = ('GNN' if _ex == 'gnnexplainer' else 'PG') + ' field'
DISPLAY_SOURCES = tuple(s for e in EXPLAINERS for s in (e, f'random_{e}', f'field_{e}')) + ('degree',)
MARKERS = {s: ('s' if s.startswith('random_') else '^' if s.startswith('field_') else 'o') for s in SOURCES}

AXIS_COLORS = {'noise': '#2673a6', 'pmu_loss': '#d05a32', 'topology': '#488765'}
RC = {'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.titlesize': 9,
      'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
      'legend.fontsize': 7, 'axes.spines.top': False, 'axes.spines.right': False,
      'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.facecolor': 'white'}

# Optional *analysis-owned* CSV schemas. These are deliberately not calculated from
# raw draws here. n/realizations always refer to the specified eligible population.
# Summary estimates are equal-scenario; zone_* are the equal-zone sensitivity.
SUMMARY_SCHEMAS = {
    'noise_by_family': ('explainer', 'condition', 'fault_family', 'n', 'realizations',
                        'estimate', 'ci_low', 'ci_high'),
    'agreement_summary': ('population', 'condition', 'n_jaccard', 'n_spearman', 'n', 'realizations', 'jaccard', 'jaccard_ci_low',
                          'jaccard_ci_high', 'spearman', 'spearman_ci_low',
                          'spearman_ci_high', 'undefined_correlations',
                          'within_gnnexplainer', 'within_pgexplainer', 'random_reference',
                          'degree_vs_gnnexplainer', 'degree_vs_pgexplainer'),
    'agreement_changes': ('population', 'condition', 'n_jaccard', 'n_spearman', 'jaccard_unpaired', 'spearman_unpaired', 'n', 'realizations', 'jaccard_change',
                          'jaccard_ci_low', 'jaccard_ci_high', 'spearman_change',
                          'spearman_ci_low', 'spearman_ci_high'),
    'proximity_summary': ('population', 'source', 'condition', 'K', 'undefined_draws', 'n', 'realizations',
                          'hop_mean', 'hop_median', 'within_one_hop'),
    'prediction_baselines': ('model', 'condition', 'seeds', 'scenarios', 'realizations',
                             'accuracy_mean', 'accuracy_std', 'macro_f1_mean', 'macro_f1_std'),
    'sensitivity_effects': ('rq', 'effect', 'condition', 'definition', 'explainer', 'K',
                            'n', 'n_exposed', 'n_comparison', 'status', 'estimate',
                            'sign', 'loo_values', 'loo_min', 'loo_max', 'pg_same_fit', 'pg_cross_fit', 'pg_diagnostic_n'),
}
# Protocol §8: retain the equal-zone sensitivity beside scenario-weighted
# summaries. Table renderers also preserve any extra denominator/coverage fields
# supplied by analysis, rather than selecting a fixed subset of its columns.
SUMMARY_SCHEMAS['noise_by_family'] += ('zone_estimate', 'zone_ci_low', 'zone_ci_high')
SUMMARY_SCHEMAS['agreement_summary'] += ('zone_jaccard', 'zone_jaccard_ci_low', 'zone_jaccard_ci_high',
                                         'zone_spearman', 'zone_spearman_ci_low', 'zone_spearman_ci_high')
SUMMARY_SCHEMAS['agreement_changes'] += ('zone_jaccard_change', 'zone_jaccard_ci_low', 'zone_jaccard_ci_high',
                                         'zone_spearman_change', 'zone_spearman_ci_low', 'zone_spearman_ci_high')
SUMMARY_SCHEMAS['proximity_summary'] += ('zone_hop_mean', 'zone_hop_median', 'zone_within_one_hop')


def load_tables(cfg):
    """Read supporting CSVs, the two timing logs and JSON manifests as DataFrames.

    Keys are CSV stems; JSON keys are ``manifest/<stem>``. Nested JSON objects
    remain objects in a one-row frame (no summary is inferred). Empty CSVs are
    represented by empty DataFrames. Missing optional files are not fabricated.
    """
    tables = {}
    for path in sorted((Path(cfg.dirs['tables']) / 'supporting').glob('*.csv')):
        try:
            tables[path.stem] = pd.read_csv(path)
        except pd.errors.EmptyDataError:
            tables[path.stem] = pd.DataFrame()
    for name in ('timings', 'pg_fitting'):
        path = Path(cfg.dirs['logs']) / f'{name}.csv'
        if path.exists():
            try:
                tables[name] = pd.read_csv(path)
            except pd.errors.EmptyDataError:
                tables[name] = pd.DataFrame()
    for path in sorted(Path(cfg.dirs['manifest']).glob('*.json')):
        value = json.loads(path.read_text())
        tables[f'manifest/{path.stem}'] = pd.DataFrame(
            value if isinstance(value, list) else [value])
    return tables


def _frame(tables, name):
    return tables.get(name, pd.DataFrame()).copy(deep=True)


def _select(df, **filters):
    """Filter supplied rows; never combine observations or change their weights."""
    for column, values in filters.items():
        if column not in df:
            return df.iloc[:0]
        values = values if isinstance(values, (list, tuple, set)) else (values,)
        df = df[df[column].isin(values)]
    return df.copy()


def _ordered(df, conditions=CONDITIONS):
    if 'condition' in df:
        df = df.assign(_order=df['condition'].map({c: i for i, c in enumerate(conditions)}))
        df = df.sort_values('_order', kind='stable').drop(columns='_order')
    return df.reset_index(drop=True)


def _grid(columns, values):
    return pd.DataFrame(product(*values), columns=columns)


def _summary(tables, name, keys, missing):
    """Align precomputed summaries with planned cells; empty cells stay NaN."""
    schema = SUMMARY_SCHEMAS[name]
    data = _frame(tables, name)
    absent = [c for c in schema if c not in data]
    if absent:
        missing.append(f'{name}: ' + ', '.join(absent))
    for c in absent:
        data[c] = pd.Series(index=data.index, dtype='object')
    join = list(keys.columns)
    if 'definition' in join:
        data['definition'] = data['definition'].fillna('')  # empty CSV fields label no subgroup
    if not data.empty and data.duplicated(join).any():
        raise ValueError(f'{name} must have one row per {join}')
    merged = keys.merge(data, on=join, how='left', validate='one_to_one', indicator=True)
    if not data.empty and merged['_merge'].eq('left_only').any():
        missing.append(f'{name}: rows absent for some planned cells')
    return merged.drop(columns='_merge')


def _primary(tables, conditions=CONDITIONS[1:], k=5):
    keys = _grid(('condition', 'explainer', 'K'), (conditions, EXPLAINERS, (k,)))
    data = _select(_frame(tables, 'primary_family'), condition=conditions, K=k)
    columns = ('condition', 'explainer', 'K', 'n', 'n_undefined', 'realizations', 'zones',
               'weighting', 'B', 'T', 'estimate', 'ci_low', 'ci_high',
               'zone_estimate', 'zone_ci_low', 'zone_ci_high', 'p_holm', 'family_size', 'testable')
    for col in columns:
        if col not in data:
            data[col] = pd.Series(index=data.index, dtype='object')
    return keys.merge(data, on=['condition', 'explainer', 'K'],
                      how='left', validate='one_to_one')


def _prediction_fit(tables):
    """Selected GATv2 and same-index MLP, explicitly labelled by seed.

    Matches the proposal's selected-fit panels; T7.2 has the separate three-seed
    summary. No averaging over seeds is performed by this module.
    """
    data = _frame(tables, 'prediction_summary')
    if data.empty:
        return data
    selected = data[(data['model'] == 'gatv2') & data['explanation_model'].eq(True)]
    if selected.empty:
        return data.iloc[:0]
    seed = selected['seed_index'].iloc[0]
    return data[(data['model'].isin(('gatv2', 'mlp'))) & data['seed_index'].eq(seed)].copy()


def _stamp(cfg):
    return f'Reduced-scale run ({cfg.scale}): not the thesis results' if cfg.scale != 'full' else ''


def _value(value):
    return '—' if pd.isna(value) else f'{value:g}' if isinstance(value, (float, np.floating)) else str(value)


def _axes(rows=1, cols=1, width=7.1, height=None, **kwargs):
    fig, axs = plt.subplots(rows, cols, figsize=(width, height or 2.65 * rows),
                            squeeze=False, **kwargs)
    for ax in axs.flat:
        ax.set_axisbelow(True)
        ax.grid(axis='y', color='#dde1e4', linewidth=.5)
    return fig, axs


def _legend(fig, names=EXPLAINERS, **kwargs):
    handles = [Line2D([], [], marker=MARKERS.get(n, 'o'), linestyle='none', color=PALETTE[n],
                      label=NAMES[n], markersize=4) for n in names]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .965),
               ncol=min(4, len(names)), frameon=False, **kwargs)


def _labels(ax, conditions=CONDITIONS):
    ax.set_xticks(range(len(conditions)), [LABELS.get(c, c) for c in conditions],
                  rotation=35, ha='right', rotation_mode='anchor')


def _empty(ax, message='No defined eligible values'):
    ax.text(.5, .5, message, ha='center', va='center', transform=ax.transAxes,
            fontsize=8, color='#69737c', wrap=True)


def _points(ax, data, value, conditions=CONDITIONS, source='explainer', names=EXPLAINERS,
            paired=False):
    """Show supplied scenario values; connect existing paired rows without differencing."""
    if value not in data:
        _labels(ax, conditions)
        _empty(ax)
        return
    if paired and {'base_id', 'condition', source}.issubset(data.columns):
        for (condition, _), group in data.groupby(['condition', 'base_id'], sort=False):
            if condition not in conditions or group[source].duplicated().any():
                continue
            group = group.set_index(source).reindex(names)
            x = conditions.index(condition) + np.linspace(-.18, .18, len(names))
            ax.plot(x, group[value], color='#bdc3c9', lw=.5, alpha=.45, zorder=1)
    any_value = False
    for j, name in enumerate(names):
        sub = _select(data, **{source: name})
        for i, condition in enumerate(conditions):
            vals = _select(sub, condition=condition)
            if value not in vals:
                continue
            vals = vals[vals[value].notna()]
            # Deterministic display offsets, never a random or statistical operation.
            offset = (j - (len(names) - 1) / 2) * .16
            jitter = np.linspace(-.035, .035, len(vals))
            ax.scatter(i + offset + jitter, vals[value], color=PALETTE[name],
                       s=9, marker=MARKERS.get(name, 'o'), alpha=.85, linewidths=0, zorder=2)
            if f'zone_{value}' in vals:
                ax.scatter(i + offset + .055 + jitter, vals[f'zone_{value}'], marker='D', s=12,
                           facecolors='none', edgecolors=PALETTE[name], linewidths=.7, zorder=3)
            any_value |= not vals.empty
    _labels(ax, conditions)
    if not any_value:
        _empty(ax)


def _intervals(ax, data, conditions, x=None, counts=False):
    """Draw supplied equal-scenario intervals plus open equal-zone estimates."""
    x = np.arange(len(conditions), dtype=float) if x is None else np.asarray(x, dtype=float)
    for j, name in enumerate(EXPLAINERS):
        sub = data[data['explainer'].eq(name)].set_index('condition').reindex(conditions)
        shift = (j - .5) * (.12 if x.size < 2 else .07 * max(1, abs(x[-1] - x[0]) / x.size))
        for i, (_, row) in enumerate(sub.iterrows()):
            xx = x[i] + shift
            if pd.notna(row.get('estimate')):
                ax.plot(xx, row['estimate'], 'o', color=PALETTE[name], ms=4)
                if pd.notna(row.get('ci_low')) and pd.notna(row.get('ci_high')):
                    ax.vlines(xx, row['ci_low'], row['ci_high'], color=PALETTE[name], lw=1.4)
                    ax.plot([xx, xx], [row['ci_low'], row['ci_high']], '_', color=PALETTE[name], ms=5)
            if pd.notna(row.get('zone_estimate')):
                zx = xx + shift * .4
                ax.plot(zx, row['zone_estimate'], marker='D', ms=3,
                        mfc='white', mec=PALETTE[name], linestyle='none')
                if pd.notna(row.get('zone_ci_low')) and pd.notna(row.get('zone_ci_high')):
                    ax.vlines(zx, row['zone_ci_low'], row['zone_ci_high'], color=PALETTE[name],
                              lw=.7, linestyles='dotted', alpha=.6)
        if counts:
            labels = [f'{LABELS[c]}\nG n/q={_value(data[(data.explainer == EXPLAINERS[0]) & (data.condition == c)].iloc[0].get("n"))}/'
                      f'{_value(data[(data.explainer == EXPLAINERS[0]) & (data.condition == c)].iloc[0].get("realizations"))}\n'
                      f'P n/q={_value(data[(data.explainer == EXPLAINERS[1]) & (data.condition == c)].iloc[0].get("n"))}/'
                      f'{_value(data[(data.explainer == EXPLAINERS[1]) & (data.condition == c)].iloc[0].get("realizations"))}'
                      for c in conditions]
            ax.set_xticks(x, labels)
    ax.axhline(0, color='#8a939b', lw=.6)
    ax.set_ylabel('Excess loss D (Jaccard units)')


def _unique_scenarios(data, keys, missing, requirement):
    """Only use already scenario-level rows; do not silently pool perturbation draws."""
    if data.empty:
        return data
    if data.duplicated(keys).any():
        missing.append(requirement)
        return data.iloc[:0]
    return data


def _write_manifest(cfg, output_id, missing):
    folder = Path(cfg.dirs['manifest'])
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / 'outputs.json'
    record = json.loads(path.read_text()) if path.exists() else {}
    record[output_id] = {'caption': CAPTIONS[output_id], 'scale': cfg.scale,
                         'stamp': _stamp(cfg), 'missing_analysis': missing,
                         'status': 'incomplete analysis inputs' if missing else 'rendered'}
    path.write_text(json.dumps(record, indent=2) + '\n')


def _finish_figure(fig, cfg, output_id, missing, note=''):
    fig.suptitle(output_id, x=.015, y=.995, ha='left', fontsize=9, fontweight='bold')
    stamp = _stamp(cfg)
    height = fig.get_figheight()
    cursor = .08  # footer positions in physical inches, independent of panel count
    if stamp:
        fig.text(.5, cursor / height, stamp, ha='center', va='bottom', color='#923d2b', fontsize=8,
                 bbox={'facecolor': '#fff2e7', 'edgecolor': 'none', 'pad': 2})
        cursor += .25
    if note:
        wrapped = textwrap.fill(note, 125)
        fig.text(.5, cursor / height, wrapped,
                 ha='center', va='bottom', fontsize=6.8, color='#4a5560')
        cursor += .125 * len(wrapped.splitlines()) + .10
    if missing:
        msg = 'Analysis input missing: ' + '; '.join(m.split(':')[0] for m in missing)
        wrapped = textwrap.fill(msg, 115)
        fig.text(.5, cursor / height, wrapped, ha='center',
                 va='bottom', fontsize=7, color='#923d2b')
        cursor += .13 * len(wrapped.splitlines()) + .10
    footer = (cursor + .08) / height
    if output_id == 'F3.1':
        fig.subplots_adjust(top=1 - .90 / height, bottom=footer + .20,
                            left=.025, right=.985, wspace=.15)
        fig.axes[-1].set_position([.18, footer + .075, .64, .025])
    elif output_id == 'F6.2':
        top = 1 - .85 / height
        bottom = footer + .025
        fig.subplots_adjust(top=top, bottom=bottom, left=.025, right=.85,
                            hspace=.25, wspace=.18)
        fig.axes[-1].set_position([.89, bottom + .08, .015, top - bottom - .16])
    else:
        # Tight layout reserves the footer and the outside legend, including
        # multi-line denominator ticks. No legend sits over a data region.
        fig.tight_layout(rect=(0, footer, 1, 1 - .65 / height), pad=.8, h_pad=2, w_pad=1.4)
    folder = Path(cfg.dirs['figures'])
    folder.mkdir(parents=True, exist_ok=True)
    fig.thesis_output_id = output_id
    fig.thesis_caption = CAPTIONS[output_id]
    fig.missing_analysis = tuple(missing)
    fig.savefig(folder / f'{output_id}.pdf', format='pdf', bbox_inches='tight')
    fig.savefig(folder / f'{output_id}.png', dpi=200, bbox_inches='tight')
    return fig


def _finish_table(data, cfg, output_id, missing):
    data = data.copy().reset_index(drop=True)
    stamp = _stamp(cfg)
    if stamp:
        # A dedicated annotation row keeps every numeric column numeric/undefined.
        data.insert(0, 'run_notice', '')
        data = pd.concat([pd.DataFrame([{'run_notice': stamp}]), data], ignore_index=True)
    data['analysis_status'] = 'incomplete analysis inputs' if missing else 'supplied analysis values'
    if missing:
        data['missing_analysis'] = '; '.join(missing)
    data.attrs.update(output_id=output_id, caption=CAPTIONS[output_id],
                      missing_analysis=tuple(missing), scale=cfg.scale)
    folder = Path(cfg.dirs['tables'])
    folder.mkdir(parents=True, exist_ok=True)
    data.to_csv(folder / f'{output_id}.csv', index=False, na_rep='')
    return data


def _sensitivity_keys():
    keys = registry_keys()
    prox = keys[keys['rq'] == 'RQ6'].assign(
        _condition_order=lambda d: d['condition'].map({c: i for i, c in enumerate(CONDITIONS)}),
        _source_order=lambda d: d['explainer'].map({c: i for i, c in enumerate(DISPLAY_SOURCES)}))
    prox = prox.sort_values(['_condition_order', 'K', '_source_order']).drop(columns=['_condition_order', '_source_order'])
    return pd.concat([keys[keys['rq'] != 'RQ6'], prox], ignore_index=True)


def _population(tables, name, population='UC'):
    return _select(_frame(tables, name), population=population)


def _prediction_intervals(tables, conditions=CONDITIONS):
    return _select(_frame(tables, 'prediction_intervals'), condition=conditions)


def _prediction_bars(ax, tables, metric, conditions):
    for model in ('gatv2', 'mlp'):
        sub = _select(_prediction_intervals(tables, conditions), model=model, metric=metric)
        if sub.empty:
            continue
        sub = sub.set_index('condition').reindex(conditions)
        x = np.arange(len(conditions)) + (-.04 if model == 'gatv2' else .04)
        ax.plot(x, sub['estimate'], 'o-' if model == 'gatv2' else 's--',
                color=PALETTE[model], ms=3, label=NAMES[model])
        ax.vlines(x, sub['ci_low'], sub['ci_high'], color=PALETTE[model], lw=.8)


def _common_curve(ax, tables, axis, conditions, x=None):
    x = np.arange(len(conditions)) if x is None else x
    data = _select(_frame(tables, 'common_survivors'), axis=axis, K=5)
    for ex in EXPLAINERS:
        sub = _select(data, explainer=ex)
        if sub.empty:
            continue
        sub = sub.set_index('condition').reindex(conditions)
        ax.plot(x, sub['estimate'], marker='x', linestyle='--', color=PALETTE[ex],
                ms=4, lw=.8, label=f'{NAMES[ex]} common survivors')
        ax.vlines(x, sub['ci_low'], sub['ci_high'], color=PALETTE[ex], lw=.7, linestyles='dashed')
    return data


def _annotated_records(tables, name, record_type):
    data = _frame(tables, name)
    data['record_type'] = record_type
    return data


def _table(output_id, tables, missing):
    if output_id in ('T1.1', 'T2.1'):
        conditions = NOISE if output_id == 'T1.1' else LOSS
        data = _primary(tables, conditions)
        if output_id == 'T2.1':
            pred = _select(_prediction_fit(tables), model='gatv2', condition=conditions)
            cols = ['condition', 'seed_index', 'flip_rate', 'scenarios', 'realizations']
            pred = pred.reindex(columns=cols).rename(
                columns={'scenarios': 'prediction_scenarios', 'realizations': 'prediction_realizations'})
            data = data.merge(pred, on='condition', how='left', validate='many_to_one')
        data['population'] = 'UC'
        data['denominator_note'] = 'n/realizations: D-defined UC scenarios/draws; uc_scenarios_D_undefined and zones_represented/zones_absent reported separately'
        return data
    if output_id == 'T1.2':
        keys = _grid(('condition', 'explainer', 'fault_family'), (NOISE, EXPLAINERS, FAMILIES))
        data = _summary(tables, 'noise_by_family', keys, missing)
        data['status'] = 'exploratory'
        return data
    if output_id == 'T2.2':
        # Tidy independent zone/condition blocks retain all 25 zones without
        # shrinking 150+ cells into one notebook row. Counts are analysis-owned.
        data = _select(_frame(tables, 'coverage'), condition=LOSS)
        totals = _select(_frame(tables, 'coverage_totals'), condition=LOSS)
        if totals.empty:
            missing.append('coverage_totals: all-zone denominator rows in the proposal table note')
        return _ordered(pd.concat([data, totals], ignore_index=True))
    if output_id == 'T3.1':
        return pd.concat([_annotated_records(tables, 'configurations', 'configuration validity'),
                          _annotated_records(tables, 'simulation_visibility', 'nominal PMU visibility by zone anchor/family')], ignore_index=True)
    if output_id == 'T3.2':
        conditions = ('clean', *CASES)
        pred = _ordered(_select(_prediction_fit(tables), condition=conditions), conditions)
        pred['record_type'] = 'prediction (selected GATv2 seed / same-index MLP)'
        data = _primary(tables, CASES)
        clean = _grid(('condition', 'explainer', 'K'), (('clean',), EXPLAINERS, (5,)))
        clean['estimate'] = 0.0  # clean-to-itself D is an identity, not missing data
        clean['definition'] = 'D = 0 by definition at clean reference'
        data = _ordered(pd.concat([clean, data], ignore_index=True), conditions)
        data['record_type'] = 'primary explanation'
        intervals = _annotated_records(tables, 'prediction_intervals', 'scenario-bootstrap prediction interval / paired change')
        intervals = _select(intervals, condition=conditions)
        spread = _select(_annotated_records(tables, 'prediction_baselines', 'training-seed spread (SD; separate from bootstrap)'), condition=conditions)
        return pd.concat([pred, intervals, spread, data], ignore_index=True)
    if output_id == 'T4.1':
        return _ordered(_frame(tables, 'decision_counts'))
    if output_id == 'T4.2':
        data = _primary(tables)
        data = data.merge(_frame(tables, 'h4_screen'), on='condition', how='left', validate='many_to_one')
        data['status'] = 'descriptive screen; unadjusted intervals; not an equivalence test'
        return data
    if output_id == 'T5.1':
        return _summary(tables, 'agreement_summary', _grid(('population', 'condition'), (('UC', 'all'), CONDITIONS)), missing)
    if output_id == 'T5.2':
        data = _summary(tables, 'agreement_changes', _grid(('population', 'condition'), (('UC', 'all'), CONDITIONS[1:])), missing)
        data['status'] = 'exploratory paired clean-to-condition change'
        return data
    if output_id == 'T6.1':
        keys = _grid(('population', 'condition', 'source', 'K'), (('UC',), CONDITIONS, DISPLAY_SOURCES, (5,)))
        data = _summary(tables, 'proximity_summary', keys, missing)
        data['record_type'] = 'UC proximity summary'
        data['reference_note'] = 'Uniform and field references match own realised sizes; a size larger than the predicted zone\'s two-hop field is left undefined and counted (infeasible_sets)'
        contrasts = _annotated_records(tables, 'proximity_changes', 'paired UC hop contrast; exploratory')
        return pd.concat([data, contrasts], ignore_index=True)
    if output_id == 'T6.2':
        data = _frame(tables, 'edge_diagnostic')
        if data.empty:
            missing.append('edge_diagnostic or cached explanation_support: secondary diagnostic not supplied')
            return _frame(tables, 'explanation_support')
        # Per-scenario paired probabilities are more informative than an unpaired
        # group mean; the caption does not require aggregation for this table.
        data['status'] = 'secondary; per-scenario probabilities; modified minus base'
        ledger = _annotated_records(tables, 'edge_diagnostic_subset', 'clean-only seeded zone-stratified subset ledger')
        data['record_type'] = 'clean q=0 secondary edge diagnostic'
        return pd.concat([data, ledger], ignore_index=True)
    if output_id == 'T7.1':
        keys = _sensitivity_keys()
        data = _summary(tables, 'sensitivity_effects', keys, missing)
        support = _frame(tables, 'mask_support').rename(columns={'explainer': 'support_explainer'})
        if not support.empty:
            data = data.merge(support, left_on=['condition', 'explainer'],
                              right_on=['condition', 'support_explainer'], how='left', validate='many_to_one')
        data['support_note'] = ('GNN exactly-zero arcs: no prediction gradient at initialisation under max zone pooling; '
                                'clean zone argmax ledger: supporting/zone_argmax.csv; field references cap sizes at two-hop field capacity')
        return data
    if output_id == 'T7.2':
        keys = _grid(('condition', 'model'), (CONDITIONS, ('gatv2', 'mlp', 'majority')))
        data = _summary(tables, 'prediction_baselines', keys, missing)
        data['record_type'] = 'prediction summary'
        # Preserve all supplied per-seed context while summary SDs remain empty.
        per_seed = _frame(tables, 'prediction_summary')
        per_seed['record_type'] = 'per-seed prediction (not a three-seed summary)'
        timing = _frame(tables, 'timings')
        timing['record_type'] = 'measured pipeline stage (seconds)'
        fitting = _frame(tables, 'pg_fitting')
        fitting['record_type'] = 'PG candidate fitting/validation (seconds)'
        runtime = _frame(tables, 'explanation_runtime')
        runtime['record_type'] = 'per-input explanation runtime distribution (seconds)'
        intervals = _annotated_records(tables, 'prediction_intervals', 'scenario-bootstrap prediction interval / paired change')
        return pd.concat([data, intervals, per_seed, timing, fitting, runtime], ignore_index=True)
    raise ValueError(f'Unknown table: {output_id}')


def _graph_layout(feeder):
    graph = nx.Graph()
    graph.add_nodes_from(range(len(feeder.bus_ids)))
    graph.add_edges_from(feeder.adjacencies['nominal'].tolist())
    # As in Phase 2: reproducible spring positions of the real nominal graph.
    # Shared across cases; never encode a physical/geographic distance here.
    positions = nx.spring_layout(graph, seed=20261022, iterations=250)
    return positions


def _draw_feeder(ax, feeder, config, positions, scores=None, vmin=None, vmax=None):
    graph = nx.Graph()
    graph.add_nodes_from(range(len(feeder.bus_ids)))
    graph.add_edges_from(feeder.adjacencies[config].tolist())
    nx.draw_networkx_edges(graph, positions, ax=ax, edge_color='#aeb7bf', width=.65)
    colors = feeder.zone_of_bus if scores is None else scores
    nodes = nx.draw_networkx_nodes(graph, positions, nodelist=range(len(feeder.bus_ids)),
                                   node_color=colors, node_size=14 if scores is None else 20,
                                   cmap=plt.get_cmap('turbo', 25) if scores is None else plt.get_cmap('magma'),
                                   vmin=-.5 if scores is None else vmin,
                                   vmax=24.5 if scores is None else vmax, ax=ax, linewidths=0)
    nx.draw_networkx_nodes(graph, positions, nodelist=list(feeder.pmu_idx), node_color='none',
                          edgecolors='#1c3046', node_size=36, linewidths=.65, ax=ax)
    ax.axis('off')
    ax.margins(.12)
    return graph, nodes


def _topology_figure(feeder):
    if feeder is None:
        raise ValueError('F3.1 and F6.2 require the feeder object')
    positions = _graph_layout(feeder)
    fig, axs = _axes(cols=3, height=3.8)
    for ax, config in zip(axs.flat, ('nominal', *CASES)):
        graph, _ = _draw_feeder(ax, feeder, config, positions)
        endpoints = ['150', '151', '300']
        if config in SWITCH_CASES:
            spec = SWITCH_CASES[config]
            opened = tuple(feeder.bus_ids.index(b) for b in spec['opened_pair'])
            closed = tuple(feeder.bus_ids.index(b) for b in spec['closed_pair'])
            nx.draw_networkx_edges(graph, positions, edgelist=[opened], ax=ax,
                                   edge_color='#c74536', style='dashed', width=1.5)
            nx.draw_networkx_edges(graph, positions, edgelist=[closed], ax=ax,
                                   edge_color='#278361', width=1.6)
            endpoints += list(spec['opened_pair'])
            ax.set_title(f'{LABELS[config]}\nOpen {"–".join(spec["opened_pair"])}; close 151–300', fontsize=8)
        else:
            ax.set_title('Nominal\n151–300 and 54–94 open', fontsize=8)
        # Offset endpoint labels with leaders to keep labels away from nodes.
        offsets = {'150': (-12, -10), '151': (0, 12), '300': (13, 13),
                   '97': (12, -4), '197': (-12, -18), '18': (0, 14), '135': (-13, -8)}
        for bus in endpoints:
            idx = feeder.bus_ids.index(bus)
            ax.annotate(bus, positions[idx], xytext=offsets[bus],
                        textcoords='offset points', fontsize=6, color='#293b4b',
                        bbox={'facecolor': 'white', 'edgecolor': 'none', 'pad': .4},
                        arrowprops={'arrowstyle': '-', 'lw': .4, 'color': '#687580'})
    handles = [Line2D([], [], color='#1c3046', marker='o', mfc='none', ls='none', label='PMU'),
               Line2D([], [], color='#c74536', ls='--', label='Opened adjacency'),
               Line2D([], [], color='#278361', label='Closed adjacency')]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .955), ncol=3, frameon=False)
    # Zone colour key preserves the categorical interpretation without 25 labels
    # covering the topology itself.
    cax = fig.add_axes([.18, .16, .64, .025])
    colorbar = fig.colorbar(mpl.cm.ScalarMappable(norm=mpl.colors.BoundaryNorm(np.arange(-.5, 25.5), 25),
                                                cmap=plt.get_cmap('turbo', 25)), cax=cax, orientation='horizontal')
    colorbar.solids.set_rasterized(False)
    colorbar.set_ticks(np.arange(25), labels=[str(z) for z in range(25)])
    colorbar.ax.tick_params(labelsize=5.5, length=2)
    colorbar.set_label('Frozen nominal zone index', fontsize=7, labelpad=1)
    return fig


def _example_figure(tables, feeder, missing):
    if feeder is None:
        raise ValueError('F3.1 and F6.2 require the feeder object')
    data = _frame(tables, 'example_scenario')
    fig, axs = _axes(rows=2, cols=2, height=6.3)
    if data.empty:
        missing.append('example_scenario: no preselected clean-correct scenario supplied')
        for ax in axs.flat:
            ax.axis('off')
            _empty(ax)
        return fig
    if data['base_id'].nunique() != 1:
        raise ValueError('example_scenario must contain one preselected base scenario')
    if 'pmu_available' not in data:
        missing.append('example_scenario.pmu_available: lost-device identities (rings show nominal PMUs)')
    positions = _graph_layout(feeder)
    # min/max are colour-normalization bounds only, never reported statistics.
    norm = mpl.colors.Normalize(vmin=float(data['score'].min()), vmax=float(data['score'].max()))
    for i, ex in enumerate(EXPLAINERS):
        for j, condition in enumerate(('clean', 'loss_15')):
            ax = axs[i, j]
            sub = _select(data, explainer=ex, condition=condition).sort_values('bus_index')
            if sub.empty:
                _empty(ax)
                ax.axis('off')
                continue
            if sub['bus_index'].tolist() != list(range(len(feeder.bus_ids))):
                raise ValueError('example_scenario must use the full feeder bus order')
            graph, _ = _draw_feeder(ax, feeder, 'nominal', positions, sub['score'].to_numpy(), norm.vmin, norm.vmax)
            fault = sub.loc[sub['fault_bus'].eq(True), 'bus_index'].tolist()
            nx.draw_networkx_nodes(graph, positions, nodelist=fault, node_color='#46d6c5', node_shape='*',
                                   edgecolors='#153d43', linewidths=.7, node_size=90, ax=ax)
            if 'pmu_available' in sub:
                lost = sub.loc[sub['pmu'].eq(True) & sub['pmu_available'].eq(False), 'bus_index'].tolist()
                nx.draw_networkx_nodes(graph, positions, nodelist=lost, node_color='#8f2d34',
                                       node_shape='x', node_size=30, linewidths=1, ax=ax)
            r = sub.iloc[0]
            ax.set_title(f'{NAMES[ex]} · {LABELS[condition]}\n{r.base_id}: true zone {r.true_zone}, predicted {r.pred}', fontsize=8)
    cax = fig.add_axes([.90, .33, .015, .40])
    colorbar = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap='magma'), cax=cax, label='Derived bus score (unitless)')
    colorbar.solids.set_rasterized(False)
    handles = [Line2D([], [], color='#1c3046', marker='o', mfc='none', ls='none', label='Nominal PMU'),
               Line2D([], [], color='#46d6c5', marker='*', ls='none', label='Faulted bus')]
    if 'pmu_available' in data:
        handles.append(Line2D([], [], color='#8f2d34', marker='x', ls='none', label='Lost PMU'))
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .965), ncol=len(handles), frameon=False)
    return fig


def _agreement_scenarios(tables, missing):
    data = _select(_population(tables, 'agreement_scenarios'), K=5)
    if data.empty:
        data = _select(_frame(tables, 'agreement'), K=5)
        if not data.empty:
            data = data[data['clean_pred'].eq(data['true_zone']) & data['pred'].eq(data['clean_pred'])]
    return _unique_scenarios(data, ['base_id', 'condition'], missing,
                             'agreement_scenarios: average eligible draws within base scenario')


def _proximity_scenarios(tables, missing, k=5):
    data = _select(_population(tables, 'proximity_scenarios'), K=k)
    if data.empty:
        data = _select(_frame(tables, 'proximity'), K=k, group='UC')
    return _unique_scenarios(data, ['base_id', 'condition', 'source'], missing,
                             'proximity_scenarios: average eligible draws within base scenario')


def _noise_figure(output_id, tables):
    if output_id == 'F1.1':
        fig, axs = _axes(height=3.65)
        _intervals(axs[0, 0], _primary(tables, NOISE), NOISE, counts=True)
        axs[0, 0].set_xlabel('Complex RMS measurement noise (% of 1 p.u.)')
        common = _common_curve(axs[0, 0], tables, 'noise', NOISE)
        counts = '; '.join(f'{NAMES[r.explainer]} n={_value(r.common_n)}'
                           for r in common[common['condition'].eq(NOISE[0])].itertuples()) if not common.empty else 'not supplied'
        axs[0, 0].set_title('Common-survivor intersection: ' + counts, fontsize=8)
        _legend(fig)
        return fig, 'Dashed ×: common survivors at all noise levels (empty intersections stay undefined). Equal-scenario 95% intervals; hollow diamonds: equal-zone estimates. n/q: eligible scenarios/realizations.'
    fig, axs = _axes(rows=2, cols=2, height=6.7)
    for ax, metric, title in zip(axs.flat, ('accuracy', 'macro_f1', 'flip_rate'),
                                 ('Accuracy', 'Macro-F1 (25 zones)', 'Prediction flip rate')):
        _prediction_bars(ax, tables, metric, NOISE)
        labs = []
        for c in NOISE:
            parts = []
            for m in ('gatv2', 'mlp'):
                row = _select(_prediction_intervals(tables, NOISE), model=m, condition=c, metric=metric)
                parts.append(f'{NAMES[m]} {_value(row.iloc[0].get("scenarios"))}/{_value(row.iloc[0].get("realizations"))}'
                             if len(row) else f'{NAMES[m]} —/—')
            labs.append(f'{LABELS[c]}\n' + '\n'.join(parts))
        ax.set_xticks(range(3), labs, fontsize=6)
        ax.set_ylim(-.03, 1.03)
        ax.set_title(title)
        ax.set_ylabel('Fraction (unitless)')
        ax.set_xlabel('Noise; all held-out scenarios/realizations')
    _intervals(axs[1, 1], _primary(tables, NOISE), NOISE, counts=True)
    axs[1, 1].set_title('Primary explanation change')
    axs[1, 1].set_xlabel('Noise; eligible scenarios/realizations')
    handles = [Line2D([], [], color=PALETTE['gatv2'], marker='o', label='GATv2 (solid)', ms=3),
               Line2D([], [], color=PALETTE['mlp'], marker='s', ls='--', label='MLP (dashed)', ms=3),
               Line2D([], [], color=PALETTE['gnnexplainer'], marker='o', ls='none', label='GNNExplainer', ms=3),
               Line2D([], [], color=PALETTE['pgexplainer'], marker='o', ls='none', label='PGExplainer', ms=3)]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .965), ncol=4, frameon=False)
    return fig, 'Prediction bars: scenario-bootstrap 95% intervals; selected GATv2 seed and same-index MLP (seed_index in T7.2); explanation: equal-scenario, hollow equal-zone.'


def _loss_figure(output_id, tables):
    if output_id == 'F2.1':
        fig, axs = _axes(rows=2, height=7.1)
        clean = _grid(('condition', 'explainer'), (('clean',), EXPLAINERS))
        clean['estimate'] = 0.0
        data = pd.concat([clean, _primary(tables, LOSS)], ignore_index=True)
        ax = axs[0, 0]
        _intervals(ax, data, ('clean', *LOSS), x=[25, 20, 15, 10])
        ax.set_xticks([25, 20, 15, 10])
        ax.set_xlabel('PMUs remaining (of 25)')
        ax.invert_xaxis()
        sec = ax.secondary_xaxis('top', functions=(lambda p: p / 130, lambda f: f * 130))
        sec.set_xticks(np.array([25, 20, 15, 10]) / 130, ['19.2%', '15.4%', '11.5%', '7.7%'])
        sec.set_xlabel('Fraction of all 130 feeder buses measured', labelpad=6)
        common = _common_curve(ax, tables, 'pmu_loss', LOSS, x=[20, 15, 10])
        counts = '; '.join(f'{NAMES[r.explainer]} n={_value(r.common_n)}'
                           for r in common[common['condition'].eq(LOSS[0])].itertuples()) if not common.empty else 'not supplied'
        ax.set_title('Common survivors: ' + counts, fontsize=8, pad=40)
        ax.set_xlim(26, 9)
        _prediction_bars(axs[1, 0], tables, 'accuracy', ('clean', *LOSS))
        labels = []
        for cond in ('clean', *LOSS):
            parts = []
            for model in ('gatv2', 'mlp'):
                r = _select(_prediction_intervals(tables), model=model, condition=cond, metric='accuracy')
                v = r.iloc[0] if len(r) else pd.Series(dtype='object')
                parts.append(f'{NAMES[model]} {_value(v.get("scenarios"))}/{_value(v.get("realizations"))}')
            labels.append(LABELS[cond] + '\n' + '\n'.join(parts))
        axs[1, 0].set_xticks(range(4), labels, fontsize=6.5)
        axs[1, 0].set_xlabel('All valid held-out prediction pairs: scenarios/realizations')
        axs[1, 0].set_ylabel('Prediction accuracy (fraction)')
        axs[1, 0].set_ylim(-.03, 1.03)
        axs[1, 0].legend(frameon=False)
        _legend(fig)
        return fig, 'Dashed ×: fixed common survivors across loss levels; lower panel: selected GATv2 / same-seed MLP, scenario-bootstrap 95% intervals. Clean D = 0 by definition. Equal-scenario 95% intervals; hollow diamonds: equal-zone. Empty estimates stay undefined.'
    data = _frame(tables, 'rq2_distance')
    fig, axs = _axes(cols=3, height=3.7, sharey=True)
    bins = ('0', '1', '2', '3', '4', '5+')
    for ax, cond in zip(axs.flat, LOSS):
        sub = _select(data, condition=cond)
        # Rows are already one observation per scenario/distance bin in analysis.
        sub = sub.rename(columns={'condition': 'parent_condition', 'distance_bin': 'condition'})
        if 'condition' in sub:
            sub['condition'] = sub['condition'].astype(str)
        _points(ax, sub, 'D_draw', bins, paired=True)
        ax.set_xticks(range(6), bins)
        ax.set_title(LABELS[cond])
        ax.set_xlabel('Nearest lost PMU\n(nominal hops)')
        ax.axhline(0, color='#8a939b', lw=.6)
    axs[0, 0].set_ylabel('Scenario/bin mean D (Jaccard units)')
    _legend(fig)
    return fig, 'Each dot is one eligible scenario/bin mean of per-draw D; matched explainers are connected. Distance bins can share scenarios.'


def _subgroup_figure(tables, missing):
    fig, axs = _axes(rows=2, cols=2, height=6.8, sharey=True)
    scen = _select(_frame(tables, 'scenario_d'), K=5, group='UC')
    status = _frame(tables, 'rq3_subgroups')
    boxes = _frame(tables, 'rq3_boxes')
    if boxes.empty:
        missing.append('rq3_boxes: precomputed quartiles/whiskers for captioned boxes; scenario dots shown')
    for row, definition in enumerate(('rerouted', 'near_switch')):
        for col, cond in enumerate(CASES):
            ax = axs[row, col]
            labels = []
            for j, ex in enumerate(EXPLAINERS):
                st = _select(status, condition=cond, definition=definition, explainer=ex)
                s = st.iloc[0] if not st.empty else pd.Series(dtype='object')
                for k, exposed in enumerate((True, False)):
                    pos = j * 2 + k
                    sub = _select(scen, condition=cond, explainer=ex, **{f'{definition}_{cond}': exposed})
                    vals = sub['D'].dropna() if 'D' in sub else pd.Series(dtype=float)
                    if len(vals):
                        ax.scatter(pos + np.linspace(-.08, .08, len(vals)), vals, s=12,
                                   color=PALETTE[ex], alpha=.65, linewidths=0)
                    b = _select(boxes, condition=cond, definition=definition, explainer=ex, exposed=exposed)
                    if not b.empty:
                        r = b.iloc[0]
                        ax.bxp([dict(med=r['med'], q1=r['q1'], q3=r['q3'], whislo=r['whislo'],
                                     whishi=r['whishi'], fliers=[])], positions=[pos], widths=.4,
                               showfliers=False, manage_ticks=False,
                               boxprops={'color': PALETTE[ex]}, medianprops={'color': PALETTE[ex]})
                    group = ('Re-routed' if row == 0 else '≤2 hops') if exposed else ('Other buses' if row == 0 else '>2 hops')
                    n = s.get('n_exposed' if exposed else 'n_comparison')
                    labels.append(f'{"GNN" if j == 0 else "PG"}\n{group}\nn={_value(n)}')
            ax.set_xticks(range(4), labels, fontsize=6.5)
            ax.set_title(f'{LABELS[cond]} · ' + ('source-path exposure' if row == 0 else 'nominal switch proximity'), fontsize=8)
            st = _select(status, condition=cond, definition=definition)
            supplied = ', '.join(f'{NAMES[r.explainer]}: {r.status}' for r in st.itertuples())
            ax.set_xlabel(supplied, fontsize=6.3)
            ax.axhline(0, color='#8a939b', lw=.6)
    for ax in axs[:, 0]:
        ax.set_ylabel('Scenario D (Jaccard units)')
    _legend(fig)
    return fig


def _decision_figure(tables):
    data = _select(_frame(tables, 'draws'), K=5)
    fig, axs = _axes(rows=3, cols=2, height=8.9, sharey=True)
    for i, group in enumerate(('UC', 'UW', 'CP')):
        for j, ex in enumerate(EXPLAINERS):
            ax = axs[i, j]
            sub = _select(data, group=group, explainer=ex)
            _points(ax, sub, 'D_draw', CONDITIONS[1:], names=(ex,))
            ax.set_title(f'{NAMES[ex]} · {group}' + (' (descriptive)' if group != 'UC' else ''))
            ax.axhline(0, color='#8a939b', lw=.6)
            ax.set_xlabel('Perturbation condition')
            if j == 0:
                ax.set_ylabel('Per-realization D (Jaccard units)')
    return fig


def _probability_figure(tables, missing):
    data = _frame(tables, 'scenario_similarity_probability')
    data = _unique_scenarios(data, ['base_id', 'condition', 'explainer'], missing,
                             'scenario_similarity_probability: within-scenario T and clean-class probability change')
    fig, axs = _axes(cols=2, height=3.8, sharey=True)
    for ax, ex in zip(axs.flat, EXPLAINERS):
        sub = _select(data, explainer=ex)
        for axis, color in AXIS_COLORS.items():
            g = _select(sub, axis=axis)
            if not g.empty:
                ax.scatter(g['delta_p_clean_class'], g['T'], s=11, alpha=.55,
                           color=color, linewidths=0)
        if sub.empty:
            _empty(ax)
        ax.axvline(0, color='#8a939b', lw=.5)
        ax.set_title(NAMES[ex])
        ax.set_xlabel('Clean-class probability change\n(perturbed − clean; probability units)')
    axs[0, 0].set_ylabel('Cross-repetition similarity T (Jaccard)')
    fig.legend(handles=[Line2D([], [], color=c, marker='o', ls='none', label=n.replace('_', ' '))
                        for n, c in AXIS_COLORS.items()], loc='upper center',
               bbox_to_anchor=(.5, .96), ncol=3, frameon=False)
    return fig


def _agreement_figure(output_id, tables, missing):
    summary = _population(tables, 'agreement_summary')
    data = summary if not summary.empty else _agreement_scenarios(tables, missing)
    if output_id == 'F5.1':
        fig, axs = _axes(rows=2, height=6.6)
        for ax, metric in zip(axs.flat, ('jaccard', 'spearman')):
            for i, cond in enumerate(CONDITIONS):
                sub = _select(data, condition=cond)
                if metric not in sub:
                    continue
                ax.scatter(i + np.linspace(-.06, .06, len(sub)), sub[metric], color='#40596e', s=11, alpha=.6)
                if f'zone_{metric}' in sub:
                    ax.scatter(i + .10, sub[f'zone_{metric}'], marker='D', s=15,
                               facecolors='none', edgecolors='#40596e', linewidths=.8)
                if not summary.empty:
                    for r in sub.to_dict('records'):
                        if pd.notna(r.get(f'{metric}_ci_low')) and pd.notna(r.get(f'{metric}_ci_high')):
                            ax.vlines(i, r[f'{metric}_ci_low'], r[f'{metric}_ci_high'], color='#40596e')
            labels = []
            for cond in CONDITIONS:
                g = _select(summary, condition=cond)
                r = g.iloc[0] if len(g) else pd.Series(dtype='object')
                labels.append(f'{LABELS[cond]}\nn={_value(r.get("n_" + metric))}')
            ax.set_xticks(range(len(CONDITIONS)), labels, rotation=35, ha='right')
            ax.set_ylabel('Top-5 Jaccard (unitless)' if metric == 'jaccard' else 'Spearman correlation (unitless)')
            ax.set_ylim(-.04 if metric == 'jaccard' else -1.04, 1.04)
            ax.set_xlabel('Condition')
            if data.empty:
                _empty(ax)
        return fig, 'Equal-scenario summaries where supplied; hollow diamonds: equal-zone. UC primary; n is metric-defined scenarios. Undefined correlations and repetition-pair counts are in T5.1.'
    fig, axs = _axes(rows=2, height=6.8)
    conditions = ('clean', 'noise_10', 'loss_15', *CASES)
    for ax, ex in zip(axs.flat, EXPLAINERS):
        # Cross-method random agreement matches both methods' sizes. It is not
        # an own-method uniform/field agreement; those require analysis rows.
        series = [('jaccard', 'Cross-explainer', '#40596e', 'o'),
                  (f'within_{ex}', 'Within method', PALETTE[ex], 'o'),
                  (f'degree_vs_{ex}', 'Degree vs method', PALETTE['degree'], 's'),
                  ('random_reference', 'Cross-method uniform (both sizes)', '#7b858b', 'x'),
                  (f'random_vs_{ex}', 'Own matched uniform', PALETTE[f'random_{ex}'], 's'),
                  (f'field_vs_{ex}', 'Own matched field', PALETTE[f'field_{ex}'], '^')]
        for j, (metric, label, color, marker) in enumerate(series):
            if metric not in data:
                missing.append(f'agreement_summary.{metric}: own matched reference agreement')
                continue
            for i, cond in enumerate(conditions):
                sub = _select(data, condition=cond)
                ax.scatter(i + (j - 2.5) * .10 + np.linspace(-.02, .02, len(sub)), sub[metric],
                           color=color, marker=marker, s=17, alpha=.8, linewidths=.7)
        _labels(ax, conditions)
        ax.set_title(NAMES[ex] + ' and matched references · UC')
        ax.set_ylabel('Top-5 Jaccard agreement')
        ax.set_ylim(-.03, 1.03)
    handles = [Line2D([], [], color=c, marker=m, ls='none', label=l) for l, c, m in (
        ('Cross-explainer', '#40596e', 'o'), ('Within GNN', PALETTE[EXPLAINERS[0]], 'o'),
        ('Within PG', PALETTE[EXPLAINERS[1]], 'o'), ('Degree vs method', PALETTE['degree'], 's'),
        ('Cross-method uniform (both sizes)', '#7b858b', 'x'))]
    for ex in EXPLAINERS:
        for kind in ('random', 'field'):
            if f'{kind}_vs_{ex}' in data:
                src = f'{kind}_{ex}'
                handles.append(Line2D([], [], color=PALETTE[src], marker=MARKERS[src], ls='none', label=NAMES[src]))
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .965), ncol=3, frameon=False)
    return fig, 'UC scenario summaries. Cross-method uniform matches both methods; each method\'s uniform and field references match its own realised set sizes.'


def _proximity_figure(tables, missing):
    data = _proximity_scenarios(tables, missing)
    fig, axs = _axes(rows=2, height=6.4)
    for ax, ex in zip(axs.flat, EXPLAINERS):
        names = (ex, f'random_{ex}', f'field_{ex}', 'degree')
        _points(ax, data, 'hop_mean', source='source', names=names)
        ax.set_ylabel('Scenario mean fault distance (hops)')
        ax.set_title(NAMES[ex] + ' with own references · UC')
        ax.set_xlabel('Condition; defined scenario means (counts in T6.1)')
    _legend(fig, DISPLAY_SOURCES)
    return fig


def _k_figure(tables, missing):
    fig, axs = _axes(rows=3, cols=3, width=10.5, height=8.6)
    prox = _population(tables, 'proximity_summary')
    if prox.empty:
        missing.append('proximity_summary: equal-scenario mean hops for K=3,5,10')
    for row, k in enumerate((3, 5, 10)):
        ax = axs[row, 0]
        _intervals(ax, _primary(tables, k=k), CONDITIONS[1:])
        _labels(ax, CONDITIONS[1:])
        ax.set_title(f'K = {k} · primary D')
        for ax, ex in zip(axs[row, 1:], EXPLAINERS):
            names = (ex, f'random_{ex}', f'field_{ex}', 'degree')
            sub = _select(prox, K=k)
            _points(ax, sub, 'hop_mean', source='source', names=names)
            ax.set_title(f'K = {k} · {NAMES[ex]} + references', fontsize=8)
            ax.set_ylabel('Mean fault distance (hops)')
        for ax in axs[row]:
            ax.set_xlabel('Condition · UC')
    _legend(fig, DISPLAY_SOURCES)
    return fig


def _randomness_figure(tables, missing):
    fig, axs = _axes(rows=2, cols=3, width=9.5, height=7.5)
    clean = _frame(tables, 'clean_similarity')
    if clean.empty:
        clean = _select(_frame(tables, 'agreement'), condition='clean', K=5)
        if not clean.empty:
            clean = clean[clean['clean_pred'].eq(clean['true_zone'])]
        if clean.empty:
            _empty(axs[0, 0])
        else:
            for j, ex in enumerate(EXPLAINERS):
                axs[0, 0].scatter(j + np.linspace(-.10, .10, len(clean)), clean[f'within_{ex}'],
                                  s=9, color=PALETTE[ex], alpha=.45, linewidths=0)
    else:
        for j, ex in enumerate(EXPLAINERS):
            sub = _select(clean, explainer=ex)
            axs[0, 0].scatter(j + np.linspace(-.10, .10, len(sub)), sub['similarity'],
                              s=9, color=PALETTE[ex], alpha=.45, linewidths=0)
    axs[0, 0].set_xticks([0, 1], ['GNN seeds', 'PG fits'])
    axs[0, 0].set_ylabel('Clean cross-repeat Jaccard B (unitless)')
    axs[0, 0].set_title('Clean randomness')
    scen = _select(_frame(tables, 'scenario_d'), explainer='pgexplainer', condition='noise_10', group='UC', K=5)
    ax = axs[0, 1]
    for r in scen.to_dict('records'):
        ax.plot([0, 1], [r.get('same_fit'), r.get('T')], color=PALETTE['pgexplainer'],
                marker='o', ms=3, lw=.6, alpha=.5)
    if scen.empty:
        _empty(ax)
    ax.set_xticks([0, 1], ['Same PG fit', 'Cross PG fits'])
    ax.set_title('Noise 10% · PG stability')
    ax.set_ylabel('Scenario similarity T (Jaccard units)')
    ax.set_ylim(-.03, 1.03)
    ax = axs[0, 2]
    loo = _select(_frame(tables, 'leave_one_out'), condition='noise_10', K=5)
    for ex in EXPLAINERS:
        sub = _select(loo, explainer=ex).sort_values('dropped_r')
        if not sub.empty:
            ax.plot(sub['dropped_r'] + 1, sub['D'], 'o-', color=PALETTE[ex], ms=3)
    ax.set_xticks(range(1, 6))
    ax.set_xlabel('Omitted repetition (1–5)')
    ax.set_ylabel('Equal-scenario mean D (Jaccard units)')
    ax.set_title('Noise 10% · leave one out')
    support = _frame(tables, 'mask_support')
    _points(axs[1, 0], support, 'zero_arcs_mean', CONDITIONS[1:])
    axs[1, 0].set_title('Exactly-zero arcs · all explained inputs')
    axs[1, 0].set_ylabel('Mean exactly-zero arcs per optimisation')
    argmax = _frame(tables, 'zone_argmax')
    if not argmax.empty:
        axs[1, 1].scatter(argmax['zone'], argmax['argmax_hops_to_fault'], s=9,
                          color='#40596e', alpha=.5, linewidths=0)
    else:
        _empty(axs[1, 1])
    axs[1, 1].set_title('Clean unmasked zone maxima')
    axs[1, 1].set_xlabel('Frozen zone index')
    axs[1, 1].set_ylabel('Argmax bus to fault (hops)')
    axs[1, 2].axis('off')
    axs[1, 2].text(0, .9, textwrap.fill(
        'GNNExplainer hard support is fixed from prediction gradients at the first step. '
        'Under max zone pooling, zero arcs mean no gradient at initialisation. '
        'PGExplainer graph-level masks have different supports. Proximity is partly architectural. '
        'Argmax dots retain all clean sample inputs and zones; these are diagnostics, not correctness evidence.', 42),
        transform=axs[1, 2].transAxes, va='top', fontsize=8)
    _legend(fig)
    return fig


def render(output_id, cfg, tables, feeder=None):
    """Save and return one proposal Figure or DataFrame; never show or close it.

    ``tables`` must be the analysis DataFrames, not cache masks or predictions.
    Metadata explicitly distinguishes missing analysis inputs from undefined
    eligible values. No input DataFrame or feeder object is modified.
    """
    if output_id not in CAPTIONS:
        raise ValueError(f'Unknown output ID {output_id!r}; expected one of {OUTPUT_IDS}')
    missing = []
    required = {
        'F1.1': ('common_survivors',), 'F1.2': ('prediction_intervals',),
        'F2.1': ('common_survivors', 'prediction_intervals'),
        'F7.2': ('mask_support', 'zone_argmax'),
        'T3.1': ('simulation_visibility',), 'T3.2': ('prediction_intervals',),
        'T6.1': ('proximity_changes',), 'T6.2': ('edge_diagnostic_subset',),
        'T7.1': ('mask_support', 'zone_argmax'), 'T7.2': ('prediction_intervals',),
    }
    for name in required.get(output_id, ()):
        if name not in tables:
            missing.append(f'{name}: required audited analysis table')
    primary_conditions = {
        'F1.1': NOISE, 'F1.2': NOISE, 'T1.1': NOISE, 'F2.1': LOSS, 'T2.1': LOSS,
        'T3.2': CASES, 'T4.2': CONDITIONS[1:], 'F7.1': CONDITIONS[1:], 'T7.1': CONDITIONS[1:],
    }
    if output_id in primary_conditions and not (output_id == 'T7.1' and 'sensitivity_effects' in tables):
        primary = _primary(tables, primary_conditions[output_id])
        if primary['n'].isna().any():
            missing.append('primary_family: explicit zero-eligible rows with realized denominators')
    if output_id.startswith('T'):
        obj = _finish_table(_table(output_id, tables, missing), cfg, output_id, missing)
    else:
        note = ''
        with mpl.rc_context(RC):
            if output_id.startswith('F1'):
                fig, note = _noise_figure(output_id, tables)
            elif output_id.startswith('F2'):
                fig, note = _loss_figure(output_id, tables)
            elif output_id == 'F3.1':
                fig = _topology_figure(feeder)
                note = 'Real active topology; shared schematic positions (neither geographic coordinates nor electrical distance).'
            elif output_id == 'F3.2':
                fig = _subgroup_figure(tables, missing)
                note = 'Subgroup status is supplied by analysis (<15 guardrail); unchanged source path does not imply electrically unaffected buses.'
            elif output_id == 'F4.1':
                fig = _decision_figure(tables)
                note = 'Each dot is a scenario realization. UC: unchanged correct; UW: unchanged wrong; CP: changed prediction (descriptive). Counts: T4.1.'
            elif output_id == 'F4.2':
                fig = _probability_figure(tables, missing)
                note = 'Within-scenario comparison; all decision groups, descriptive association. Probability change is perturbed minus clean.'
            elif output_id.startswith('F5'):
                fig, note = _agreement_figure(output_id, tables, missing)
            elif output_id == 'F6.1':
                fig = _proximity_figure(tables, missing)
                note = 'Equal-scenario distributions on the active graph; references and explainers use the same primary survivors. Uniform references match own sizes. Field references draw the same sizes from the predicted zone\'s two-hop field (undefined when larger than the field); proximity is partly architectural.'
            elif output_id == 'F6.2':
                fig = _example_figure(tables, feeder, missing)
                note = 'Preselected clean-correct scenario; shared bus-score scale, star: fault, ring: nominal PMU. Scores are means over explanation repetitions.'
            elif output_id == 'F7.1':
                fig = _k_figure(tables, missing)
                note = 'Cached masks only. Filled: equal-scenario; hollow diamonds: equal-zone. D intervals: 95%, conditional on selected model and PG fits. Field references are undefined when requested sizes exceed two-hop field capacity.'
            else:
                fig = _randomness_figure(tables, missing)
                note = 'Clean B: one cross-repeat mean per clean-correct scenario. PG T: same noise-10% survivors. LOO: four-repetition means, not intervals.'
            obj = _finish_figure(fig, cfg, output_id, missing, note)
    _write_manifest(cfg, output_id, missing)
    return obj


def render_rq(rq_number, cfg, tables, feeder=None):
    """Return (ID, real-result caption, object) tuples in proposal order for RQ1–7."""
    if rq_number not in range(1, 8):
        raise ValueError('rq_number must be an integer from 1 to 7')
    return [(id_, CAPTIONS[id_], render(id_, cfg, tables, feeder))
            for id_ in OUTPUT_IDS if id_[1] == str(rq_number)]
