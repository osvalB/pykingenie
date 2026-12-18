"""Combined uncertainty verdicts for the active surface fit."""

import numpy as np
import pandas as pd
import pytest

from pykingenie import KineticsAnalyzer
from .test_association_identifiability import series
from .test_loo_robustness import analyzer_with_details
from .test_rss_precision import KD, KOFF, controlled_fit, profile
from .test_steady_state_asymmetric_ci95 import fit_titration, steady_state_one_site


LOO = ['loo_robustness', 'loo_coverage', 'loo_influence']
COLUMNS = ['LOO CV', 'LOO coverage', 'LOO influence', 'RSS precision']


def test_only_methods_calculated_for_each_active_fit_contribute():
    analyzer = KineticsAnalyzer()
    analyzer.add_fitting(series([1.0]), 'unfitted')
    analyzer.add_fitting(object(), 'other')
    assert analyzer.classify_posterror_qc() == {}

    pending = series([0.5, 1., 2.])
    pending.fit_one_site_association()
    analyzer.add_fitting(pending, 'pending')
    loo = analyzer_with_details('one_site_dissociation', [2], {KOFF: [2, 2]})
    analyzer.add_fitting(loo.fittings['sample'], 'loo')
    rss = controlled_fit([profile(KOFF)])
    analyzer.add_fitting(rss.fittings['sample'], 'rss')

    results = analyzer.classify_posterror_qc()
    assert set(results) == {'pending', 'loo', 'rss'}
    assert results['pending']['flag'] == 'not_evaluated'
    assert results['pending']['checks'] == {} and results['pending']['parameters'].empty
    assert list(results['loo']['checks']) == LOO
    assert list(results['rss']['checks']) == ['rss_precision']
    for method in ('loo', 'rss'):
        assert results[method]['flag'] == 'pass' and not results[method]['reasons']
    assert results['loo']['parameters'].at[0, 'RSS precision'] == 'not_evaluated'
    assert results['rss']['parameters'][COLUMNS[:3]].eq('not_evaluated').all().all()


def test_secondary_failures_remain_visible_but_only_warn_in_summary():
    analyzer = analyzer_with_details('two_site_association_and_dissociation', [1, 2, 10],
                                     {KD: [1, 1], KOFF: [2, 2], 'sigma': [1, 19]})
    fit = analyzer.fittings['sample']
    fit.df_fit_ci95_details = pd.DataFrame([profile('sigma', upper=30), profile(KOFF), profile(KD)])
    result = analyzer.classify_posterror_qc()['sample']
    assert result['flag'] == 'warn'
    rows = result['parameters'].set_index('Parameter')
    assert rows['Flag'].tolist() == ['pass', 'pass', 'warn']
    assert rows.loc['sigma', COLUMNS].tolist() == ['fail', 'pass', 'warn', 'fail']
    assert any('LOO CV' in reason and 'sigma' in reason for reason in result['reasons'])
    assert any('RSS precision' in reason and 'sigma' in reason for reason in result['reasons'])
    for key in LOO + ['rss_precision']:
        standalone = getattr(analyzer, 'check_' + key)()['sample']
        combined = result['checks'][key]
        assert standalone.keys() == combined.keys()
        for field, value in standalone.items():
            if isinstance(value, pd.DataFrame):
                pd.testing.assert_frame_equal(value, combined[field])
            else:
                assert value == combined[field]

    fit.df_fit_ci95_details.at[1, 'Lower status'] = 'target_not_reached'
    failed = analyzer.classify_posterror_qc()['sample']
    assert failed['flag'] == 'fail'
    assert failed['parameters']['Flag'].tolist() == ['pass', 'fail', 'warn']


@pytest.mark.parametrize('values, statuses, failed_check', [
    ([4, 16], ['success'] * 2, 'LOO CV'),
    ([10, np.nan], ['success', 'failed'], 'LOO coverage'),
    ([70, 70], ['success'] * 2, 'LOO influence'),
])
def test_primary_failure_overrides_passing_rss(values, statuses, failed_check):
    analyzer = analyzer_with_details('one_site_dissociation', [10], {KOFF: values}, statuses=statuses)
    analyzer.fittings['sample'].df_fit_ci95_details = pd.DataFrame([profile(KOFF, 8, 12)])
    result = analyzer.classify_posterror_qc()['sample']
    row = result['parameters'].iloc[0]
    assert row['RSS precision'] == 'pass'
    assert row[failed_check] == row['Flag'] == result['flag'] == 'fail'
    assert any(failed_check in reason for reason in result['reasons'])


def test_mass_transport_groups_are_matched_by_identity():
    first, second = [f'Ktr [signal/(µM·s)] - Replicate {i}' for i in range(2)]
    analyzer = analyzer_with_details(
        'one_site_association_and_dissociation', [5, 3, 0.01, 0.02, 10, 20],
        {KD: [5] * 4, KOFF: [3] * 4, first: [10] * 4, second: [20] * 4}, groups=(0, 1, 0, 1))
    fit = analyzer.fittings['sample']
    fit.df_fit_ci95_details = pd.DataFrame([
        profile('Ktr 2 [signal/(µM·s)]', upper=30), profile(KOFF, 2, 4), profile(KD, 4, 6),
        profile('Ktr 1 [signal/(µM·s)]', 8, 12)])
    result = analyzer.classify_posterror_qc()['sample']
    table = result['parameters'].set_index('Parameter')
    assert table.index.tolist() == [KD, KOFF, first, second]
    assert table['RSS precision'].tolist() == ['pass', 'pass', 'pass', 'fail']
    assert table.loc[second, 'Flag'] == result['flag'] == 'warn'
    assert second in result['reasons'][0]
    assert result['checks']['rss_precision']['parameters'].at[3, 'Parameter'] == 'Ktr 2 [signal/(µM·s)]'


def test_bivalent_ratio_only_uses_rss():
    names = ['Kd1 [µM]', 'k_off1 [1/s]', 'k_a2 [1/(signal·s)]', 'k_d2 [1/s]']
    ratio = '(Derived) Kd2 [signal]'
    analyzer = analyzer_with_details('bivalent_analyte_association_and_dissociation', [1.5] * 4,
                                     {label: [1.5] * 2 for label in names})
    analyzer.fittings['sample'].df_fit_ci95_details = pd.DataFrame(
        [profile(label) for label in names] + [profile(ratio, 0.5, 20)])
    result = analyzer.classify_posterror_qc()['sample']
    row = result['parameters'].set_index('Parameter').loc[ratio]
    assert row[COLUMNS].tolist() == ['not_evaluated'] * 3 + ['fail']
    assert row['Role'] == 'secondary' and row['Flag'] == result['flag'] == 'warn'


def test_legacy_sites_match_full_fit_order_and_fraction_is_excluded():
    names = ['Kd1 [µM]', 'k_off1 [1/s]', 'Kd2 [µM]', 'k_off2 [1/s]', 'fraction_site1']
    params = [2., 0.4, 1., 0.3, 0.5]
    analyzer = analyzer_with_details('two_site_heterogeneous_ligand_association_and_dissociation',
                                     params, {name: [value] * 2 for name, value in zip(names, params)})
    analyzer.fittings['sample'].df_fit_ci95_details = pd.DataFrame([
        profile(names[0], upper=5), profile(names[1], .1, 2.5), profile(names[2]),
        profile(names[3], .2, .6), profile(names[4], upper=30)])
    rows = analyzer.classify_posterror_qc()['sample']['parameters']
    assert rows['Parameter'].tolist() == names[:-1]
    assert rows['Full fit'].tolist() == params[:-1]
    assert rows['RSS precision'].tolist() == ['pass', 'warn', 'warn', 'fail']


def test_attempted_but_empty_or_legacy_results_preserve_warnings():
    analyzer = controlled_fit([])
    fit = analyzer.fittings['sample']
    fit.df_fit_loo_details = pd.DataFrame()
    result = analyzer.classify_posterror_qc()['sample']
    assert result['flag'] == 'warn' and result['parameters'].empty
    assert result['checks']['loo_robustness']['flag'] == 'not_evaluated'
    assert result['checks']['rss_precision']['flag'] == 'warn'
    del fit.df_fit_loo_details, fit.df_fit_ci95_details
    fit.df_fit_loo = pd.DataFrame([{KOFF: '1 ± 0.01'}])
    fit.fit_params_kinetics_ci95 = pd.DataFrame([profile(KOFF)])
    legacy = analyzer.classify_posterror_qc()['sample']
    assert legacy['flag'] == 'warn' and legacy['reasons'] == result['reasons']


def test_steady_state_fit_uses_only_rss_and_respects_settings():
    doses = np.geomspace(0.02, 15., 12)
    signal = steady_state_one_site(doses, 5., 0.5) + np.random.default_rng(12).normal(0., 0.08, 12)
    analyzer = KineticsAnalyzer()
    fit = fit_titration(doses, signal)
    analyzer.add_fitting(fit, 'titration')
    result = analyzer.classify_posterror_qc()['titration']
    assert list(result['checks']) == ['rss_precision']
    assert result['flag'] == 'pass'
    analyzer.set_posterror_qc(rss_width_warn=1)
    assert analyzer.classify_posterror_qc()['titration']['flag'] == 'warn'
    del fit.df_fit_ci95_details
    assert analyzer.classify_posterror_qc()['titration']['flag'] == 'warn'
    analyzer.set_posterror_qc(False)
    assert analyzer.classify_posterror_qc() == {}


def test_saved_results_are_read_without_refits_or_changes_to_fit_verdicts(monkeypatch):
    analyzer = KineticsAnalyzer()
    fit = series([0.5, 0.5, 2.])
    analyzer.add_fitting(fit, 'sample')
    fit.fit_one_site_association(calc_loo=True)
    fit.calculate_ci95()
    old_loo, old_rss = fit.df_fit_loo_details.copy(), fit.df_fit_ci95_details.copy()
    for method in ('calc_leave_one_out_errors', 'calculate_ci95'):
        monkeypatch.setattr(fit, method, lambda: pytest.fail('unexpected refit'))
    verdict = {'flag': 'pass'}
    analyzer.postfit_qc_results['sample'] = verdict
    result = analyzer.classify_posterror_qc()['sample']
    assert result['flag'] == 'warn'
    assert list(result['checks']) == LOO + ['rss_precision']
    assert analyzer.postfit_qc_results['sample'] is verdict
    pd.testing.assert_frame_equal(fit.df_fit_loo_details, old_loo)
    pd.testing.assert_frame_equal(fit.df_fit_ci95_details, old_rss)
    fit.fit_one_site_dissociation()
    assert analyzer.classify_posterror_qc()['sample']['flag'] == 'not_evaluated'
    fit.restore_fit_result('one_site_association')
    restored = analyzer.classify_posterror_qc()['sample']
    pd.testing.assert_frame_equal(restored['parameters'], result['parameters'])
    fit.lig_conc_lst[0] = 0.3
    with pytest.raises(ValueError, match='sample.*changed'):
        analyzer.classify_posterror_qc()


@pytest.mark.parametrize('legacy_loo', [False, True])
def test_rss_summary_keeps_saved_sites_without_loo_rows(legacy_loo):
    names = ['Kd1 [µM]', 'k_off1 [1/s]', 'Kd2 [µM]', 'k_off2 [1/s]']
    params = [5., .2, .1, .03, .65]
    analyzer = controlled_fit(
        [profile(names[0], .05, .15, right='target_not_reached'),
         profile(names[1], .02, .04), profile(names[2], 4., 6.),
         profile(names[3], .1, .3)],
        model='two_site_heterogeneous_ligand_association_and_dissociation',
        params=params)
    if legacy_loo:
        # Older saves can contain an LOO summary without individual omissions.
        analyzer.fittings['sample'].df_fit_loo = pd.DataFrame([params[:4]], columns=names)

    result = analyzer.classify_posterror_qc()['sample']
    rows = result['parameters']
    assert rows['Parameter'].tolist() == names
    assert rows['Full fit'].tolist() == params[:4]
    assert rows['RSS precision'].tolist() == ['pass', 'warn', 'fail', 'pass']
    assert any(f'RSS precision: {names[2]}:' in reason for reason in result['reasons'])
    raw = result['checks']['rss_precision']['parameters']
    assert raw['Full fit'].tolist() == [.1, .03, 5., .2]
    pd.testing.assert_frame_equal(raw, analyzer.check_rss_precision()['sample']['parameters'])
