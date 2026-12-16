"""Sensitivity of fitted kinetic parameters to individual omitted curves."""

import numpy as np
import pandas as pd
import pytest

from pykingenie import KineticsAnalyzer, PostErrorQCConfig
from .test_association_identifiability import series
from .test_loo_robustness import analyzer_with_details


KD = 'Kd [µM]'
KOFF = 'k_off [1/s]'
DOSE = 'Injection_concentration_micromolar'


def dissociation(full, estimates):
    return analyzer_with_details('one_site_dissociation', [full], {KOFF: estimates},
                                 groups=(0,) * len(estimates))


@pytest.mark.parametrize('fold, expected', [
    (1, 'pass'), (2.99999, 'pass'), (3, 'warn'), (4, 'warn'), (6, 'warn'), (6.00001, 'fail'),
])
@pytest.mark.parametrize('increase', [True, False])
def test_symmetric_change_and_boundaries(fold, expected, increase):
    small, large = 0.7, 0.7 * fold
    full, refit = (small, large) if increase else (large, small)
    result = dissociation(full, [full, refit]).check_loo_influence()['sample']
    row = result['parameters'].iloc[0]
    assert result['flag'] == row['Flag'] == expected
    assert row['Max fold change'] == pytest.approx(fold)
    assert row['LOO estimate'] == refit
    assert result['omissions']['Flag'].tolist() == ['pass', expected]
    assert bool(result['reasons']) == (expected != 'pass')


def test_ties_keep_all_omissions_and_report_first_original_trace():
    analyzer = dissociation(10, [11, 1.25, 80])
    details = analyzer.fittings['sample'].df_fit_loo_details
    details['Trace'] = [1, 3, 5]
    details[DOSE] = [0.1, 0.3, 0.5]
    details['Cycle_ID'] = ['A', 'B', 'C']
    details['Smax_ID'] = [0, 1, 0]
    result = analyzer.check_loo_influence()['sample']
    peak = result['parameters'].iloc[0]
    assert peak['Max fold change'] == 8
    assert peak['LOO estimate'] == 1.25 and peak['Full fit'] == 10
    assert (peak['Trace'], peak[DOSE], peak['Cycle_ID'], peak['Smax_ID']) == (3, 0.3, 'B', 1)
    assert result['omissions']['Trace'].tolist() == [1, 3, 5]
    assert result['omissions']['Fold change'].tolist() == [1.1, 8, 8]


def test_secondary_parameter_above_six_warns_even_in_detail_table():
    analyzer = analyzer_with_details('two_site_association_and_dissociation', [1, 2, 3],
                                     {KD: [1, 1], KOFF: [2, 2], 'sigma': [3, 21]})
    result = analyzer.check_loo_influence()['sample']
    assert result['flag'] == 'warn'
    assert result['parameters']['Flag'].tolist() == ['pass', 'pass', 'warn']
    assert result['omissions'].iloc[-1]['Flag'] == 'warn'
    analyzer.fittings['sample'].df_fit_loo_details.at[0, KD] = 7
    assert analyzer.check_loo_influence()['sample']['flag'] == 'fail'


def test_each_parameter_uses_only_its_own_usable_estimates():
    analyzer = analyzer_with_details(
        'one_site_association', [1, 2], {KD: [100, 100, 100, np.inf, 0, -1, 1],
                                        KOFF: [100, 100, 100, 14, 2, 2, 2]},
        groups=(0,) * 7, statuses=['failed', 'uninformative', 'insufficient_information',
                                   'non_finite', 'success', 'success', 'success'])
    result = analyzer.check_loo_influence()['sample']
    assert result['parameters']['Usable refits'].tolist() == [1, 4]
    assert result['parameters']['Max fold change'].tolist() == [1, 7]
    assert result['parameters']['Flag'].tolist() == ['pass', 'fail']
    assert result['flag'] == 'fail'


@pytest.mark.parametrize('full, estimates', [
    (0, [1, 2]), (-1, [1, 2]), (np.inf, [1, 2]), (np.nan, [1, 2]),
    (1, [0, -1, np.nan, np.inf]),
])
def test_no_usable_comparison_warns_without_naming_a_trace(full, estimates):
    result = dissociation(full, estimates).check_loo_influence()['sample']
    row = result['parameters'].iloc[0]
    assert result['flag'] == row['Flag'] == 'warn'
    assert row['Usable refits'] == 0 and row['Reason']
    assert pd.isna(row['Trace']) and pd.isna(row['Max fold change'])
    assert result['omissions'].empty


def test_transport_groups_have_independent_peaks():
    first, second = [f'Ktr [signal/(µM·s)] - Replicate {i}' for i in range(2)]
    analyzer = analyzer_with_details(
        'one_site_association_and_dissociation', [5, 3, 0.01, 0.02, 10, 20],
        {KD: [5] * 3, KOFF: [3] * 3, first: [10, 20, 10], second: [2, np.nan, 20]},
        groups=(0, 1, 0))
    analyzer.fittings['sample'].df_fit_loo_details['Trace'] = [1, 2, 3]
    result = analyzer.check_loo_influence()['sample']
    table = result['parameters'].set_index('Parameter').loc[[first, second]]
    assert table['Usable refits'].tolist() == [3, 2]
    assert table['Max fold change'].tolist() == [2, 10]
    assert table['Trace'].tolist() == [2, 1]
    assert table['Flag'].tolist() == ['pass', 'warn']
    assert result['flag'] == 'warn'


def test_active_fit_history_and_stale_input_validation_without_refits(monkeypatch):
    analyzer = KineticsAnalyzer()
    fit = series([0.5, 0.5, 2.0])
    analyzer.add_fitting(fit, 'sample')
    analyzer.add_fitting(series([1.]), 'unfitted')
    assert analyzer.check_loo_influence() == {}
    fit.fit_one_site_association()
    missing = analyzer.check_loo_influence()['sample']
    assert missing['flag'] == 'warn' and missing['parameters'].empty and missing['omissions'].empty
    fit.calc_leave_one_out_errors()
    original = fit.df_fit_loo_details.copy()
    monkeypatch.setattr(fit, 'calc_leave_one_out_errors', lambda: pytest.fail('unexpected refit'))
    verdict = {'flag': 'warn'}
    analyzer.postfit_qc_results['sample'] = verdict
    result = analyzer.check_loo_influence()['sample']
    assert result['flag'] == 'pass'
    assert result['omissions']['Trace'].tolist() == [1, 2, 1, 2]
    assert analyzer.postfit_qc_results['sample'] is verdict
    pd.testing.assert_frame_equal(fit.df_fit_loo_details, original)
    fit.fit_one_site_dissociation()
    assert analyzer.check_loo_influence()['sample']['flag'] == 'warn'
    fit.restore_fit_result('one_site_association')
    restored = analyzer.check_loo_influence()['sample']
    for key in ('parameters', 'omissions'):
        pd.testing.assert_frame_equal(result[key], restored[key])
    fit.lig_conc_lst[0] = 0.3
    with pytest.raises(ValueError, match='sample.*changed'):
        analyzer.check_loo_influence()


def test_independent_configuration_and_one_call_overrides():
    analyzer = dissociation(1, [1, 4])
    assert analyzer.posterror_qc == PostErrorQCConfig(loo_influence_warn=3, loo_influence_fail=6)
    assert analyzer.check_loo_influence(loo_influence_warn=5)['sample']['flag'] == 'pass'
    assert analyzer.check_loo_influence(loo_influence_fail=3.5)['sample']['flag'] == 'fail'
    assert analyzer.check_loo_influence()['sample']['flag'] == 'warn'
    analyzer.set_posterror_qc(loo_influence_fail=3.5, loo_cv_warn=35)
    assert analyzer.check_loo_influence()['sample']['flag'] == 'fail'
    assert analyzer.posterror_qc.loo_cv_warn == 35
    analyzer.set_posterror_qc(False)
    assert analyzer.check_loo_influence() == {}


@pytest.mark.parametrize('options', [
    {'loo_influence_warn': 0.9}, {'loo_influence_fail': np.inf}, {'loo_influence_warn': np.nan},
    {'loo_influence_warn': True}, {'loo_influence_fail': 3}, {'loo_influence_warn': 7},
])
def test_invalid_thresholds(options):
    with pytest.raises(ValueError, match='loo_influence_'):
        KineticsAnalyzer().check_loo_influence(**options)
