"""P3-07: real smoke-table rendering, saved artifacts and analysis-boundary checks.

All writes go to pytest's temporary directory. The smoke source is read-only;
feeder construction uses the requested temporary Config and local DSS files.
"""
import ast
import hashlib
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
import pytest

from thesis.config import make_config
from thesis.feeder import build_feeder
from thesis import outputs as O

WORKSPACE = Path(__file__).resolve().parents[1]
SMOKE = WORKSPACE / 'tests/fixtures/render_smoke'
FEEDER = WORKSPACE / 'feeders/ieee123'
NOTICE = 'Reduced-scale run (smoke): not the thesis results'


def _source_hashes():
    return {str(p.relative_to(SMOKE)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in SMOKE.rglob('*') if p.is_file()}


@pytest.fixture(scope='module')
def rendered(tmp_path_factory):
    assert SMOKE.exists(), 'Regenerate the documented smoke_e2e run before testing outputs'
    hashes = _source_hashes()
    cfg = make_config('smoke', out_dir=tmp_path_factory.mktemp('proposal_outputs'), feeder_dir=FEEDER)
    tables = O.load_tables(make_config('smoke', out_dir=SMOKE))
    original = {k: v.copy(deep=True) for k, v in tables.items()}
    feeder = build_feeder(cfg)
    rc = matplotlib.rcParams.copy()
    result = {}
    for rq in range(1, 8):
        rows = O.render_rq(rq, cfg, tables, feeder)
        assert [r[0] for r in rows] == [f'F{rq}.1', f'F{rq}.2', f'T{rq}.1', f'T{rq}.2']
        for id_, caption, obj in rows:
            assert caption == O.CAPTIONS[id_]
            result[id_] = obj
    for key, df in original.items():
        pd.testing.assert_frame_equal(df, tables[key])
    assert rc == matplotlib.rcParams
    assert _source_hashes() == hashes, 'Rendering must never modify the source run'
    yield cfg, tables, feeder, result
    for obj in result.values():
        if isinstance(obj, Figure):
            plt.close(obj)


def test_render_all_28_smoke_outputs_and_saved_files(rendered):
    cfg, _, _, objects = rendered
    assert len(objects) == len(O.CAPTIONS) == 28
    for id_, obj in objects.items():
        if id_.startswith('F'):
            assert isinstance(obj, Figure)
            assert plt.fignum_exists(obj.number), 'Caller must still be able to display the figure'
            pdf = cfg.dirs['figures'] / f'{id_}.pdf'
            png = cfg.dirs['figures'] / f'{id_}.png'
            assert pdf.stat().st_size > 1000 and png.stat().st_size > 1000
            assert pdf.read_bytes().startswith(b'%PDF-')
            assert b'/Subtype /Image' not in pdf.read_bytes(), 'Figures must stay vector PDFs'
            assert any(t.get_text() == NOTICE for t in obj.texts)
            assert obj.thesis_output_id == id_
        else:
            assert isinstance(obj, pd.DataFrame)
            disk = pd.read_csv(cfg.dirs['tables'] / f'{id_}.csv')
            assert disk.iloc[0]['run_notice'] == NOTICE
            assert obj.iloc[0]['run_notice'] == NOTICE
            assert 'analysis_status' in disk
    manifest = json.loads((cfg.dirs['manifest'] / 'outputs.json').read_text())
    assert set(manifest) == set(objects)
    assert all(r['stamp'] == NOTICE for r in manifest.values())


def test_table_quantities_and_groupings(rendered):
    _, tables, _, obj = rendered
    expected = {
        'T1.1': ('condition', 'explainer', 'n', 'B', 'T', 'estimate', 'ci_low', 'ci_high',
                 'p_holm', 'family_size', 'zone_estimate'),
        'T1.2': ('fault_family', 'condition', 'explainer', 'estimate', 'status'),
        'T2.1': ('n', 'realizations', 'flip_rate', 'prediction_realizations', 'B', 'T', 'estimate', 'p_holm'),
        'T2.2': ('zone', 'anchor', 'pmus_remaining', 'buses_measured_fraction', 'clean_correct',
                 'eligible_scenarios', 'eligible_realizations'),
        'T3.1': ('configuration', 'opened', 'closed', 'buses', 'adjacencies', 'paired_with_nominal', 'exclusions'),
        'T3.2': ('record_type', 'model', 'seed_index', 'condition', 'accuracy', 'macro_f1', 'flip_rate', 'explainer', 'estimate'),
        'T4.1': ('condition', 'UC_scenarios', 'UW_scenarios', 'CP_scenarios',
                 'UC_realizations', 'UW_realizations', 'CP_realizations'),
        'T4.2': ('flip_rate', 'flip_ok', 'estimate', 'ci_low', 'ci_high', 'passes_screen', 'status'),
        'T5.1': ('condition', 'n', 'jaccard', 'jaccard_ci_low', 'jaccard_ci_high', 'spearman',
                 'spearman_ci_low', 'spearman_ci_high', 'undefined_correlations'),
        'T5.2': ('condition', 'n', 'jaccard_change', 'jaccard_ci_low', 'jaccard_ci_high',
                 'spearman_change', 'spearman_ci_low', 'spearman_ci_high'),
        'T6.1': ('source', 'condition', 'hop_mean', 'hop_median', 'within_one_hop'),
        'T6.2': ('base_id', 'source', 'fraction', 'edges', 'mode', 'p_base', 'p_masked', 'delta_p'),
        'T7.1': ('rq', 'effect', 'condition', 'definition', 'explainer', 'K', 'n', 'n_exposed',
                 'n_comparison', 'status', 'estimate', 'sign', 'loo_min', 'loo_max', 'pg_same_fit', 'pg_cross_fit'),
        'T7.2': ('model', 'condition', 'accuracy_mean', 'accuracy_std', 'macro_f1_mean', 'macro_f1_std',
                 'record_type', 'stage', 'seconds', 'fit_seconds', 'validation_seconds'),
    }
    for id_, cols in expected.items():
        assert set(cols) <= set(obj[id_]), (id_, set(cols) - set(obj[id_]))
    coverage = obj['T2.2'].iloc[1:]
    assert len(coverage) == 78
    coverage = coverage[coverage.zone != 'all']
    assert set(coverage.zone.astype(int)) == set(range(25))
    assert set(coverage.condition) == set(O.LOSS)
    counts = obj['T4.1'].iloc[1:].drop(columns=['run_notice', 'analysis_status']).reset_index(drop=True)
    pd.testing.assert_frame_equal(counts, O._ordered(tables['decision_counts']), check_dtype=False)
    effects = obj['T7.1'].iloc[1:]
    assert len(effects) == len(O.registry_keys()) == 375
    assert set(effects.rq) == {f'RQ{i}' for i in range(1, 7)}
    assert set(effects.K) == {3, 5, 10}
    assert {'rerouted', 'near_switch'} <= set(effects.definition.dropna())
    assert obj['T4.2'].status.dropna().str.contains('descriptive').all()


def test_values_are_copies_and_undefined_values_are_empty(rendered):
    cfg, tables, _, obj = rendered
    data = obj['T1.1'].iloc[1:]
    for row in data.itertuples():
        source = tables['primary_family']
        source = source[(source.K == 5) & (source.condition == row.condition) & (source.explainer == row.explainer)]
        for col in ('n', 'realizations', 'B', 'T', 'estimate', 'ci_low', 'ci_high', 'zone_estimate', 'p_holm'):
            pd.testing.assert_series_equal(pd.Series([getattr(row, col)]),
                                           pd.Series([source.iloc[0][col]]), check_names=False, check_dtype=False)
    # Empty populations retain explicit zero denominators and undefined estimates.
    loss15 = obj['T2.1'][obj['T2.1'].condition == 'loss_15']
    assert loss15.estimate.isna().all() and loss15.n.eq(0).all()
    assert loss15.uc_scenarios_D_undefined.notna().all()
    for id_ in ('T1.2', 'T5.1', 'T5.2', 'T7.1'):
        assert not obj[id_].attrs['missing_analysis']
    assert obj['T6.1'].attrs['missing_analysis'] == ('proximity_summary: rows absent for some planned cells',)
    # Pandas' CSV writer must not substitute literal zero/nan for missing estimates.
    csv = (cfg.dirs['tables'] / 'T5.1.csv').read_text()
    assert ',nan,' not in csv and ',NaN,' not in csv


def test_real_topology_and_example_score_panels(rendered):
    _, _, feeder, obj = rendered
    topo_axes = obj['F3.1'].axes[:3]
    assert len(topo_axes) == 3
    # Edge collections draw 129 real adjacencies; case panels also show 2 switch overlays.
    for ax in topo_axes:
        assert any(hasattr(c, 'get_segments') and len(c.get_segments()) == 129 for c in ax.collections)
    assert len(feeder.bus_ids) == 130 and len(feeder.pmu_idx) == 25
    example = obj['F6.2']
    assert len(example.axes) == 5  # both explainers x clean/high loss + shared colour scale
    assert all(len(ax.collections) >= 4 for ax in example.axes[:4])
    assert not example.missing_analysis
    assert not obj['F3.2'].missing_analysis
    assert 'descriptive' in ' '.join(ax.get_xlabel() for ax in obj['F3.2'].axes)


def test_loader_and_caption_registry(rendered):
    _, tables, _, _ = rendered
    assert len([k for k in tables if not k.startswith('manifest/')]) == 38
    assert all(isinstance(v, pd.DataFrame) for v in tables.values())
    assert {'timings', 'pg_fitting', 'manifest/config', 'manifest/feeder'} <= tables.keys()
    source = (WORKSPACE / 'tests/fixtures/output_plan_ids.txt').read_text()
    ids = re.findall(r'^::: (?:FIG|TAB) (\S+) \|', source, re.M)
    assert list(O.OUTPUT_IDS) == ids
    for caption in O.CAPTIONS.values():
        assert not any(w in caption.lower() for w in ('dummy', 'illustrat', 'invented'))


def test_multiple_draws_require_analysis_owned_scenario_summary(rendered, tmp_path):
    _, tables, _, _ = rendered
    cfg = make_config('smoke', out_dir=tmp_path)
    duplicate = {k: v.copy() for k, v in tables.items()}
    for name in ('agreement_scenarios', 'proximity_scenarios', 'scenario_similarity_probability'):
        duplicate[name] = pd.concat([duplicate[name], duplicate[name]], ignore_index=True)
    duplicate.pop('agreement_summary')
    for id_, requirement in (('F5.1', 'agreement_scenarios'), ('F6.1', 'proximity_scenarios'),
                             ('F4.2', 'scenario_similarity_probability')):
        fig = O.render(id_, cfg, duplicate)
        assert any(requirement in r for r in fig.missing_analysis)
        plt.close(fig)


def test_optional_summaries_and_full_scale_metadata(rendered, tmp_path):
    _, tables, _, _ = rendered
    supplied = dict(tables)
    # Sentinels verify pass-through rather than statistical recomputation.
    supplied['agreement_summary'] = O._grid(('population', 'condition'), (('UC', 'all'), O.CONDITIONS))
    for c in O.SUMMARY_SCHEMAS['agreement_summary']:
        if c not in supplied['agreement_summary']:
            supplied['agreement_summary'][c] = .123
    cfg = make_config('full', out_dir=tmp_path)
    table = O.render('T5.1', cfg, supplied)
    assert table.iloc[0].jaccard == .123
    assert table.iloc[0].spearman_ci_low == .123
    assert not table.attrs['missing_analysis']
    assert 'run_notice' not in table
    fig = O.render('F1.1', cfg, supplied)
    assert not any('Reduced-scale run' in t.get_text() for t in fig.texts)
    plt.close(fig)


def test_api_errors_and_import_boundary(rendered, tmp_path):
    _, tables, _, _ = rendered
    cfg = make_config('smoke', out_dir=tmp_path)
    with pytest.raises(ValueError, match='Unknown output'):
        O.render('F8.1', cfg, tables)
    with pytest.raises(ValueError, match='rq_number'):
        O.render_rq(0, cfg, tables)
    with pytest.raises(ValueError, match='feeder'):
        O.render('F3.1', cfg, tables)
    tree = ast.parse(Path(O.__file__).read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level:
            assert node.module in {'config', 'analysis'}
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split('.')[0] in {'json', 'textwrap', 'matplotlib', 'networkx', 'numpy', 'pandas'}
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            assert node.func.attr not in {'mean', 'median', 'std', 'quantile', 'percentile', 'agg', 'aggregate', 'show', 'close'}


def test_precomputed_summary_adapters_preserve_values_and_coverage(rendered, tmp_path):
    _, tables, _, _ = rendered
    cfg = make_config('smoke', out_dir=tmp_path)
    prepared = dict(tables)
    specs = (
        ('T1.2', 'noise_by_family', O._grid(('condition', 'explainer', 'fault_family'),
                                         (O.NOISE, O.EXPLAINERS, O.FAMILIES)), 'estimate'),
        ('T5.2', 'agreement_changes', O._grid(('population', 'condition'), (('UC', 'all'), O.CONDITIONS[1:])), 'jaccard_change'),
        ('T6.1', 'proximity_summary', O._grid(('population', 'condition', 'source', 'K'),
                                           (('UC',), O.CONDITIONS, O.SOURCES, (5,))), 'hop_mean'),
        ('T7.1', 'sensitivity_effects', O._sensitivity_keys(), 'estimate'),
        ('T7.2', 'prediction_baselines', O._grid(('condition', 'model'),
                                              (O.CONDITIONS, ('gatv2', 'mlp', 'majority'))), 'accuracy_mean'),
    )
    for id_, name, keys, field in specs:
        values = keys.copy()
        for col in O.SUMMARY_SCHEMAS[name]:
            if col not in values:
                values[col] = .123  # illustrative test sentinel, not experimental results
        values['eligible_realizations_total'] = 321
        prepared[name] = values
        obj = O.render(id_, cfg, prepared)
        assert not obj.attrs['missing_analysis'], (id_, obj.attrs['missing_analysis'])
        rows = obj[obj['record_type'] == ('prediction summary' if id_ == 'T7.2' else 'UC proximity summary')] if id_ in ('T7.2', 'T6.1') else obj.iloc[1:]
        assert (rows[field] == .123).all()
        assert (rows.eligible_realizations_total == 321).all()
    # A partially supplied summary must never be labelled complete.
    prepared['noise_by_family'] = prepared['noise_by_family'].iloc[:1]
    obj = O.render('T1.2', cfg, prepared)
    assert any('rows absent' in item for item in obj.attrs['missing_analysis'])


def test_audited_populations_references_intervals_and_ledgers(rendered):
    _, tables, _, obj = rendered
    agreement = obj['T5.1'].iloc[1:]
    assert len(agreement) == 18 and set(agreement.population) == {'UC', 'all'}
    pd.testing.assert_frame_equal(agreement[tables['agreement_summary'].columns].reset_index(drop=True),
                                  tables['agreement_summary'], check_dtype=False)
    changes = obj['T5.2'].iloc[1:]
    assert {'n_jaccard', 'n_spearman', 'jaccard_unpaired', 'spearman_unpaired'} <= set(changes)
    prox = obj['T6.1'].query("record_type == 'UC proximity summary'")
    assert set(prox.source) == set(O.SOURCES) and set(prox.population) == {'UC'}
    paired = obj['T6.1'].query("record_type == 'paired UC hop contrast; exploratory'")
    pd.testing.assert_frame_equal(paired[tables['proximity_changes'].columns].reset_index(drop=True),
                                  tables['proximity_changes'], check_dtype=False)
    for id_ in ('T3.2', 'T7.2'):
        rows = obj[id_].query("record_type == 'scenario-bootstrap prediction interval / paired change'")
        expected = tables['prediction_intervals']
        if id_ == 'T3.2':
            expected = expected[expected.condition.isin(('clean', *O.CASES))]
        pd.testing.assert_frame_equal(rows[expected.columns].reset_index(drop=True),
                                      expected.reset_index(drop=True), check_dtype=False)
        assert {'accuracy_std', 'macro_f1_std'} <= set(obj[id_])
    assert {'prediction_flips', 'prediction_valid_pairs', 'prediction_pairs_missing', 'interval_scope'} <= set(obj['T4.2'])
    assert obj['T3.1'].record_type.str.contains('visibility').any()
    assert obj['T6.2'].record_type.str.contains('subset ledger').any()
    assert {'loo_values', 'pg_diagnostic_n', 'zero_arcs_mean', 'support_note'} <= set(obj['T7.1'])
    assert any('common survivors' in l.get_label().lower() for l in obj['F1.1'].axes[0].lines)
    assert any('common survivors' in l.get_label().lower() for l in obj['F2.1'].axes[0].lines)
    rq6 = obj['T7.1'].query("rq == 'RQ6' and condition == 'clean' and K == 5")
    assert rq6.explainer.tolist() == list(O.DISPLAY_SOURCES)
    assert len(obj['F7.2'].axes) == 6
    assert obj['F2.1'].axes[0].get_xlim()[1] <= 10
    assert len(obj['F5.1'].axes) == 2
    # Available cross-method random matches both sizes. Missing own-method
    # uniform/field agreement is disclosed, never substituted with that value.
    assert any('random_vs_gnnexplainer' in m for m in obj['F5.2'].missing_analysis)
    for ex in O.EXPLAINERS:
        assert O.PALETTE[ex] != O.PALETTE['random_' + ex] != O.PALETTE['field_' + ex]


def test_primary_plots_do_not_mix_all_population(rendered, tmp_path):
    _, tables, _, _ = rendered
    supplied = {k: v.copy(deep=True) for k, v in tables.items()}
    for name, metric in (('agreement_summary', 'jaccard'), ('proximity_scenarios', 'hop_mean')):
        supplied[name].loc[supplied[name].population == 'all', metric] = 999
    cfg = make_config('smoke', out_dir=tmp_path)
    for id_ in ('F5.1', 'F6.1'):
        fig = O.render(id_, cfg, supplied)
        for ax in fig.axes:
            for collection in ax.collections:
                offsets = np.asarray(collection.get_offsets())
                assert not (offsets[:, 1] == 999).any()
        plt.close(fig)


def test_own_agreement_reference_adapter(rendered, tmp_path):
    _, tables, _, _ = rendered
    supplied = dict(tables)
    supplied['agreement_summary'] = tables['agreement_summary'].copy()
    for ex in O.EXPLAINERS:
        for kind in ('random', 'field'):
            supplied['agreement_summary'][f'{kind}_vs_{ex}'] = .4321
    fig = O.render('F5.2', make_config('smoke', out_dir=tmp_path), supplied)
    assert not fig.missing_analysis
    for ax in fig.axes:
        assert any(np.isclose(np.asarray(c.get_offsets())[:, 1], .4321).any() for c in ax.collections)
    plt.close(fig)
