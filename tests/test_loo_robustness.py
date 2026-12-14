"""Parameter-level LOO variability and overall surface kinetic verdicts."""

import numpy as np
import pandas as pd
import pytest

from pykingenie import KineticsAnalyzer, KineticsFitter, PostErrorQCConfig
from .test_association_identifiability import series


def analyzer_with_details(model, params, values, *, groups=(0, 0), statuses=None):
    """Use controlled refits so the CV and severity boundaries are exact."""
    t = np.arange(10.)
    fit = KineticsFitter([t] * len(groups), [t] * len(groups), [1.] * len(groups), smax_id=groups)
    fit.model = model
    fit.params = np.array(params, dtype=float)
    fit.fit_params_kinetics = pd.DataFrame([params])
    fit.fit_ktr = len(set(groups)) > 1
    fit.fixed_t0 = False
    fit.fit_sigma = 'sigma' in values
    fit.df_fit_loo_details = pd.DataFrame({'Status': statuses or ['success'] * len(groups), **values})
    analyzer = KineticsAnalyzer()
    analyzer.add_fitting(fit, 'sample')
    return analyzer


@pytest.mark.parametrize('values, cv, flag', [
    ([7.01, 12.99], 29.9, 'pass'),
    ([7, 13], 30, 'warn'),
    ([0.007, 0.013], 30, 'warn'),
    ([4.01, 15.99], 59.9, 'warn'),
    ([4, 16], 60, 'fail'),
    ([1, 19], 90, 'fail'),
])
def test_primary_cv_boundaries(values, cv, flag):
    analyzer = analyzer_with_details('one_site_association', [10, 2],
                                     {'Kd [µM]': values, 'k_off [1/s]': [2, 2]})
    result = analyzer.check_loo_robustness()['sample']
    assert result['flag'] == flag
    row = result['parameters'].iloc[0]
    assert row['Flag'] == flag and row['Role'] == 'primary'
    assert row['CV (%)'] == pytest.approx(cv)
    assert row['LOO mean'] == pytest.approx(np.mean(values))
    assert row['LOO SD'] == pytest.approx(np.std(values))
    if flag == 'pass':
        assert not result['reasons']
    else:
        assert 'Kd [µM]' in result['reasons'][0]


@pytest.mark.parametrize('model, names', [
    ('one_site_if_assoc_and_disso', ['k_on [1/(s*µM)]', 'k_off [1/s]', 'k_c [1/s]', 'k_rev [1/s]']),
    ('bivalent_analyte_association_and_dissociation',
     ['Kd1 [µM]', 'k_off1 [1/s]', 'k_a2 [1/(signal·s)]', 'k_d2 [1/s]']),
    ('two_site_association_and_dissociation', ['Kd [µM]', 'k_off [1/s]', 'sigma']),
])
def test_secondary_failure_only_warns_and_primary_failure_takes_precedence(model, names):
    values = {label: [10, 10] for label in names}
    values[names[-1]] = [3, 17]
    if model == 'one_site_if_assoc_and_disso':
        values['Signal ratio (AL/ALint)'] = [-1, 1]
    analyzer = analyzer_with_details(model, [10] * len(names), values)
    result = analyzer.check_loo_robustness()['sample']
    assert result['flag'] == 'warn'
    table = result['parameters']
    assert table['Parameter'].tolist() == names
    assert table['Role'].tolist() == ['primary'] * 2 + ['secondary'] * (len(names) - 2)
    assert table.iloc[-1]['Flag'] == 'fail'
    details = analyzer.fittings['sample'].df_fit_loo_details
    details[names[-1]] = [6, 14]
    assert analyzer.check_loo_robustness()['sample']['flag'] == 'warn'
    details[names[1]] = [3, 17]
    assert analyzer.check_loo_robustness()['sample']['flag'] == 'fail'


def test_both_heterogeneous_sites_are_primary_and_fraction_has_no_qc():
    names = ['Kd1 [µM]', 'k_off1 [1/s]', 'Kd2 [µM]', 'k_off2 [1/s]']
    values = {name: [10, 10] for name in names}
    values['fraction_site1'] = [0.001, 0.999]
    analyzer = analyzer_with_details('two_site_heterogeneous_ligand_association_and_dissociation',
                                     [10, 10, 10, 10, 0.5], values)
    result = analyzer.check_loo_robustness()['sample']
    assert result['flag'] == 'pass' and not result['reasons']
    assert result['parameters']['Parameter'].tolist() == names
    assert result['parameters']['Role'].eq('primary').all()
    analyzer.fittings['sample'].df_fit_loo_details[names[2]] = [1, 19]
    assert analyzer.check_loo_robustness()['sample']['flag'] == 'fail'


def test_ktr_groups_and_finite_estimates_are_scored_independently():
    ktr = [f'Ktr [signal/(µM·s)] - Replicate {i}' for i in range(2)]
    analyzer = analyzer_with_details(
        'one_site_association_and_dissociation', [5, 3, 0.01, 0.02, 10, 20],
        {'Kd [µM]': [5, 5, 5], 'k_off [1/s]': [3, 3, np.inf],
         ktr[0]: [10, 10, np.nan], ktr[1]: [np.nan, 2, 38]},
        groups=(0, 1, 1), statuses=['success', 'success', 'non_finite'])
    result = analyzer.check_loo_robustness()['sample']
    assert result['flag'] == 'warn'
    table = result['parameters'].set_index('Parameter')
    assert table['Valid refits'].tolist() == [3, 2, 2, 2]
    assert table.loc[ktr, 'Full fit'].tolist() == [10, 20]
    assert table.loc[ktr, 'Flag'].tolist() == ['pass', 'fail']
    assert table.loc[ktr, 'Role'].tolist() == ['secondary', 'secondary']
    analyzer.fittings['sample'].df_fit_loo_details[ktr[1]] = [np.nan, np.nan, 38]
    result = analyzer.check_loo_robustness()['sample']
    assert result['flag'] == 'pass'
    assert result['parameters'].iloc[-1]['Flag'] == 'not_evaluated'


def test_no_evaluable_primary_and_zero_mean():
    analyzer = analyzer_with_details('two_site_association_and_dissociation', [1, 1, 1], {
        'Kd [µM]': [np.nan, 1], 'k_off [1/s]': [0, 0], 'sigma': [1, 19],
    }, statuses=['non_finite', 'success'])
    result = analyzer.check_loo_robustness()['sample']
    assert result['flag'] == 'not_evaluated'
    table = result['parameters']
    assert table['Flag'].tolist() == ['not_evaluated', 'not_evaluated', 'fail']
    assert table['CV (%)'].iloc[:2].isna().all()


def test_uninformative_dissociation_does_not_contribute():
    analyzer = analyzer_with_details('one_site_dissociation', [2], {'k_off [1/s]': [2, 2, 100, np.nan]},
                                     groups=(0,) * 4, statuses=['success', 'success', 'uninformative', 'failed'])
    result = analyzer.check_loo_robustness()['sample']
    assert result['flag'] == 'pass'
    assert result['parameters'].at[0, 'Valid refits'] == 2
    assert result['parameters'].at[0, 'CV (%)'] == 0


def test_active_fit_and_history_are_respected_without_refitting(monkeypatch):
    analyzer = KineticsAnalyzer()
    fitter = series([0.5, 0.5, 2.0])
    analyzer.add_fitting(fitter, 'sample')
    analyzer.add_fitting(series([1.0]), 'unfitted')
    assert analyzer.check_loo_robustness() == {}
    fitter.fit_one_site_association()
    assert analyzer.check_loo_robustness()['sample']['flag'] == 'not_evaluated'
    fitter.calc_leave_one_out_errors()
    details = fitter.df_fit_loo_details.copy()
    monkeypatch.setattr(fitter, 'calc_leave_one_out_errors', lambda: pytest.fail('unexpected refit'))
    verdict = {'flag': 'warn', 'reasons': ['existing post-fit warning']}
    analyzer.postfit_qc_results['sample'] = verdict
    result = analyzer.check_loo_robustness()['sample']
    assert result['flag'] == 'pass'
    assert result['parameters']['Valid refits'].tolist() == [2, 2]
    assert analyzer.postfit_qc_results['sample'] is verdict
    pd.testing.assert_frame_equal(details, fitter.df_fit_loo_details)
    fitter.fit_one_site_dissociation()
    assert analyzer.check_loo_robustness()['sample']['flag'] == 'not_evaluated'
    fitter.restore_fit_result('one_site_association')
    pd.testing.assert_frame_equal(analyzer.check_loo_robustness()['sample']['parameters'], result['parameters'])
    fitter.lig_conc_lst[0] = 0.3
    with pytest.raises(ValueError, match='sample.*changed'):
        analyzer.check_loo_robustness()


def test_config_and_one_call_overrides():
    analyzer = analyzer_with_details('one_site_dissociation', [10], {'k_off [1/s]': [6, 14]})
    assert analyzer.posterror_qc == PostErrorQCConfig(loo_cv_warn=30, loo_cv_fail=60)
    assert analyzer.check_loo_robustness(loo_cv_warn=41)['sample']['flag'] == 'pass'
    assert analyzer.check_loo_robustness(loo_cv_fail=40)['sample']['flag'] == 'fail'
    assert analyzer.check_loo_robustness()['sample']['flag'] == 'warn'
    config = PostErrorQCConfig(loo_cv_warn=45)
    assert KineticsAnalyzer(posterror_qc=config).posterror_qc is config
    analyzer.set_posterror_qc(config)
    assert analyzer.check_loo_robustness()['sample']['flag'] == 'pass'
    analyzer.set_posterror_qc(False)
    assert analyzer.check_loo_robustness() == {}
    analyzer.set_posterror_qc(loo_cv_warn=35)
    assert analyzer.check_loo_robustness()['sample']['flag'] == 'warn'


@pytest.mark.parametrize('options', [
    {'loo_cv_warn': 0}, {'loo_cv_warn': np.nan}, {'loo_cv_fail': np.inf},
    {'loo_cv_fail': True}, {'loo_cv_fail': 30}, {'loo_cv_warn': 65},
])
def test_reject_invalid_thresholds(options):
    with pytest.raises(ValueError, match='loo_cv_'):
        KineticsAnalyzer().check_loo_robustness(**options)
