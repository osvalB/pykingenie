"""LOO coverage, eligibility, and diagnostics for surface kinetics."""

import numpy as np
import pandas as pd
import pytest

from pykingenie import KineticsAnalyzer, PostErrorQCConfig
from .test_association_identifiability import series
from .test_loo_robustness import analyzer_with_details


KD = 'Kd [µM]'
KOFF = 'k_off [1/s]'


def dissociation(valid, total):
    return analyzer_with_details(
        'one_site_dissociation', [2], {KOFF: [2.] * valid + [np.nan] * (total - valid)},
        groups=(0,) * total, statuses=['success'] * valid + ['failed'] * (total - valid))


@pytest.mark.parametrize('valid, total, expected', [
    (0, 3, 'fail'), (1, 2, 'fail'), (3, 8, 'fail'), (2, 5, 'warn'),
    (2, 3, 'warn'), (3, 4, 'warn'), (4, 5, 'pass'), (2, 2, 'pass'),
])
def test_coverage_boundaries_and_minimum(valid, total, expected):
    analyzer = dissociation(valid, total)
    result = analyzer.check_loo_coverage()['sample']
    row = result['parameters'].iloc[0]
    assert result['flag'] == row['Flag'] == expected
    assert (row['Valid refits'], row['Eligible refits']) == (valid, total)
    assert row['Coverage (%)'] == pytest.approx(100 * valid / total)
    assert len(result['omissions']) == total - valid
    assert bool(result['reasons']) == (expected != 'pass')


def test_non_finite_estimates_and_failures_are_parameter_specific():
    analyzer = analyzer_with_details(
        'two_site_association_and_dissociation', [1, 2, 3],
        {KD: [1, 1, 1, 1, np.nan], KOFF: [2, 2, 2, 2, np.nan],
         'sigma': [np.nan, np.inf, np.nan, 3, np.nan]},
        groups=(0,) * 5, statuses=['non_finite'] * 3 + ['success', 'failed'])
    details = analyzer.fittings['sample'].df_fit_loo_details
    details['Trace'] = range(1, 6)
    details['Reason'] = ['Non-finite estimate'] * 3 + [None, 'Refit failed']
    result = analyzer.check_loo_coverage()['sample']
    assert result['flag'] == 'warn'
    assert result['parameters']['Flag'].tolist() == ['pass', 'pass', 'fail']
    assert result['parameters']['Valid refits'].tolist() == [4, 4, 1]
    missing = result['omissions']
    assert missing.loc[missing['Parameter'] == KD, 'Trace'].tolist() == [5]
    assert missing.loc[missing['Parameter'] == 'sigma', 'Trace'].tolist() == [1, 2, 3, 5]
    assert missing.loc[missing['Trace'] == 5, 'Reason'].tolist() == ['Refit failed'] * 3
    details.loc[:2, KD] = np.nan
    assert analyzer.check_loo_coverage()['sample']['flag'] == 'fail'


def test_only_the_absent_transport_group_is_ineligible_even_on_a_failed_refit():
    first, second = [f'Ktr [signal/(µM·s)] - Replicate {i}' for i in range(2)]
    analyzer = analyzer_with_details(
        'one_site_association_and_dissociation', [5, 3, 0.01, 0.02, 10, 20],
        {KD: [5, np.nan, 5], KOFF: [3, np.nan, 3],
         first: [10, np.nan, 10], second: [20, np.nan, 20]},
        groups=(0, 1, 0), statuses=['success', 'failed', 'success'])
    details = analyzer.fittings['sample'].df_fit_loo_details
    details['Smax_ID'] = [0, 1, 0]
    result = analyzer.check_loo_coverage()['sample']
    table = result['parameters'].set_index('Parameter')
    assert table['Eligible refits'].tolist() == [3, 3, 3, 2]
    assert table.loc[second, 'Coverage (%)'] == 100
    assert table.loc[first, 'Flag'] == 'warn'
    assert result['omissions']['Parameter'].tolist() == [KD, KOFF, first]

    # A partial record containing only the ineligible omission cannot score Ktr.
    analyzer.fittings['sample'].df_fit_loo_details = details.iloc[[1]]
    partial = analyzer.check_loo_coverage()['sample']['parameters'].set_index('Parameter')
    assert partial.loc[second, 'Flag'] == 'warn'
    assert np.isnan(partial.loc[second, 'Coverage (%)'])


def test_coverage_uses_active_fit_without_refits_or_changes_to_existing_qc(monkeypatch):
    analyzer = KineticsAnalyzer()
    fit = series([0.5, 0.5, 2.0])
    analyzer.add_fitting(fit, 'sample')
    analyzer.add_fitting(series([1.]), 'unfitted')
    analyzer.add_fitting(object(), 'other')
    assert analyzer.check_loo_coverage() == {}
    fit.fit_one_site_association()
    missing = analyzer.check_loo_coverage()['sample']
    assert missing['flag'] == 'warn' and missing['parameters'].empty and missing['omissions'].empty
    fit.calc_leave_one_out_errors()
    original = fit.df_fit_loo_details.copy()
    monkeypatch.setattr(fit, 'calc_leave_one_out_errors', lambda: pytest.fail('unexpected refit'))
    verdict = {'flag': 'pass'}
    analyzer.postfit_qc_results['sample'] = verdict
    result = analyzer.check_loo_coverage()['sample']
    assert result['flag'] == 'warn'
    assert result['parameters']['Valid refits'].tolist() == [2, 2]
    missing = result['omissions']
    assert missing['Parameter'].tolist() == [KD, KOFF]
    assert missing['Trace'].tolist() == [3, 3]
    assert missing['Injection_concentration_micromolar'].tolist() == [2., 2.]
    assert missing['Status'].eq('insufficient_information').all()
    assert missing['Reason'].tolist() == [original.at[2, 'Reason']] * 2
    assert analyzer.postfit_qc_results['sample'] is verdict
    pd.testing.assert_frame_equal(fit.df_fit_loo_details, original)
    fit.fit_one_site_dissociation()
    assert analyzer.check_loo_coverage()['sample']['flag'] == 'warn'
    fit.restore_fit_result('one_site_association')
    restored = analyzer.check_loo_coverage()['sample']
    pd.testing.assert_frame_equal(result['parameters'], restored['parameters'])
    pd.testing.assert_frame_equal(missing, restored['omissions'])
    fit.lig_conc_lst[0] = 0.3
    with pytest.raises(ValueError, match='sample.*changed'):
        analyzer.check_loo_coverage()


def test_coverage_configuration_and_per_call_overrides():
    analyzer = dissociation(3, 5)
    assert analyzer.posterror_qc == PostErrorQCConfig(loo_coverage_pass=75, loo_coverage_fail=40)
    assert analyzer.check_loo_coverage(loo_coverage_pass=59)['sample']['flag'] == 'pass'
    assert analyzer.check_loo_coverage(loo_coverage_fail=61)['sample']['flag'] == 'fail'
    assert analyzer.check_loo_coverage()['sample']['flag'] == 'warn'
    analyzer.set_posterror_qc(loo_coverage_pass=50, loo_cv_warn=35)
    assert analyzer.check_loo_coverage()['sample']['flag'] == 'pass'
    assert analyzer.posterror_qc.loo_cv_warn == 35
    analyzer.set_posterror_qc(False)
    assert analyzer.check_loo_coverage() == {}


@pytest.mark.parametrize('options', [
    {'loo_coverage_fail': -1}, {'loo_coverage_pass': 100}, {'loo_coverage_fail': 75},
    {'loo_coverage_pass': 39}, {'loo_coverage_fail': True}, {'loo_coverage_pass': np.nan},
])
def test_invalid_coverage_thresholds(options):
    with pytest.raises(ValueError, match='loo_coverage_'):
        KineticsAnalyzer().check_loo_coverage(**options)
