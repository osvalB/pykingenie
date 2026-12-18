"""Precision of existing kinetic and steady-state RSS profiles."""

import numpy as np
import pandas as pd
import pytest

from pykingenie import KineticsAnalyzer, PostErrorQCConfig
from .test_association_identifiability import series
from .test_steady_state_asymmetric_ci95 import (
    fit_titration, steady_state_one_site, steady_state_two_site_cooperative,
    steady_state_two_site_heterogeneous_ligand, two_group_titration,
)


KD = 'Kd [µM]'
KOFF = 'k_off [1/s]'


def profile(label, lower=1., upper=2., left='resolved', right='resolved'):
    return {'Parameter': label, '95% CI lower': lower, '95% CI upper': upper,
            'Lower status': left, 'Upper status': right}


def controlled_fit(rows, *, model='one_site_dissociation', params=(1.5,)):
    fit = series([0.1, 0.5, 2.0])
    fit.model = model
    fit.params = np.array(params)
    fit.fit_params_kinetics = pd.DataFrame([params])
    fit.df_fit_ci95_details = pd.DataFrame(rows)
    analyzer = KineticsAnalyzer()
    analyzer.add_fitting(fit, 'sample')
    return analyzer


@pytest.mark.parametrize('width, plain, other', [
    (2.499, 'pass', 'pass'), (2.5, 'pass', 'warn'),
    (4.999, 'pass', 'warn'), (5., 'warn', 'warn'),
    (12.499, 'warn', 'warn'), (12.5, 'warn', 'fail'),
    (19.999, 'warn', 'fail'), (20., 'fail', 'fail'),
])
def test_inclusive_thresholds_per_fit_in_a_mixed_batch(width, plain, other):
    interval = profile(KOFF, 0.6, 0.6 * width)
    analyzer = controlled_fit([interval], params=[1.])
    two_site = controlled_fit([profile(KD), interval], model='two_site_association_and_dissociation',
                              params=[1.5, 1.]).fittings['sample']
    two_site.fit_sigma = False
    analyzer.add_fitting(two_site, 'two_site')

    rss = analyzer.check_rss_precision()
    combined = analyzer.classify_posterror_qc()
    for name, expected in [('sample', plain), ('two_site', other)]:
        row = rss[name]['parameters'].set_index('Parameter').loc[KOFF]
        assert rss[name]['flag'] == row['Flag'] == combined[name]['flag'] == expected
        assert row['Width (fold)'] == pytest.approx(width)
        assert bool(rss[name]['reasons']) == (expected != 'pass')


@pytest.mark.parametrize('model, transport, expected', [
    ('one_site_association', False, 'pass'),
    ('one_site_association_and_dissociation', False, 'pass'),
    ('one_site_association_and_dissociation', True, 'warn'),
    ('one_site_if_assoc_and_disso', False, 'warn'),
])
def test_only_plain_one_site_kinetics_get_wider_limits(model, transport, expected):
    labels = [KD, KOFF]
    if transport:
        labels.append('Ktr 1 [signal/(µM·s)]')
    if model == 'one_site_if_assoc_and_disso':
        labels = ['k_on [1/(s*µM)]', KOFF, 'k_c [1/s]', 'k_rev [1/s]']
    analyzer = controlled_fit([profile(label, upper=4.) for label in labels],
                              model=model, params=[1.5] * len(labels))
    fit = analyzer.fittings['sample']
    fit.fit_ktr, fit.fixed_t0 = transport, True
    result = analyzer.check_rss_precision()['sample']
    assert result['parameters']['Flag'].eq(expected).all()
    assert result['flag'] == expected


def test_plain_one_site_steady_state_uses_wider_limits():
    doses = np.geomspace(.02, 15., 12)
    fit = fit_titration(doses, steady_state_one_site(doses, 5., .5))
    fit.df_fit_ci95_details = pd.DataFrame([profile(KD, .25, 1.)])
    analyzer = KineticsAnalyzer()
    analyzer.add_fitting(fit, 'titration')
    assert analyzer.classify_posterror_qc()['titration']['flag'] == 'pass'
    assert analyzer.check_rss_precision(rss_width_warn=2.5)['titration']['flag'] == 'warn'


@pytest.mark.parametrize('estimate', [0.59, 1.5, 0., -1., np.nan, np.inf])
def test_resolved_profile_must_contain_a_positive_finite_estimate(estimate):
    # The upper limit is 1.4994, below 1.5 even though the width passes.
    analyzer = controlled_fit([profile(KOFF, 0.6, 0.6 * 2.499)], params=[estimate])
    result = analyzer.check_rss_precision()['sample']
    row = result['parameters'].iloc[0]
    assert result['flag'] == row['Flag'] == 'fail'
    assert row['Width (fold)'] == pytest.approx(2.499)
    assert 'estimate' in row['Reason']


@pytest.mark.parametrize('estimate', [1., 2., 1. - 5e-7, 2. + 1e-6])
def test_rss_containment_allows_roundoff_at_either_endpoint(estimate):
    analyzer = controlled_fit([profile(KOFF)], params=[estimate])
    assert analyzer.check_rss_precision()['sample']['flag'] == 'pass'


def test_secondary_estimate_outside_profile_only_warns_overall():
    analyzer = controlled_fit([profile(KD), profile(KOFF), profile('sigma')],
                              model='two_site_association_and_dissociation', params=[1.5, 1.5, 3.])
    analyzer.fittings['sample'].fit_sigma = True
    result = analyzer.check_rss_precision()['sample']
    assert result['parameters']['Flag'].tolist() == ['pass', 'pass', 'fail']
    assert result['flag'] == 'warn'


@pytest.mark.parametrize('left, right, expected', [
    ('target_not_reached', 'resolved', 'fail'),
    ('resolved', 'target_not_reached', 'fail'),
    ('target_not_reached', 'target_not_reached', 'fail'),
    ('target_not_reached', 'not_evaluated', 'fail'),
    ('discarded', 'target_not_reached', 'fail'),
    ('optimization_failed', 'target_not_reached', 'fail'),
    ('target_not_reached', 'nuisance_bound', 'fail'),
    ('nuisance_bound', 'not_evaluated', 'warn'),
    ('discarded', 'nuisance_bound', 'warn'),
    ('resolved', 'optimization_failed', 'warn'),
    ('optimization_failed', 'resolved', 'warn'),
    ('not_evaluated', 'not_evaluated', 'warn'),
    ('invalid_reference', 'invalid_reference', 'warn'),
    ('fit_at_bound', 'fit_at_bound', 'warn'),
])
def test_missing_limits_use_the_endpoint_status(left, right, expected):
    lower = 1. if left == 'resolved' else np.nan
    upper = 2. if right == 'resolved' else np.nan
    analyzer = controlled_fit([profile(KOFF, lower, upper, left, right)])
    result = analyzer.check_rss_precision()['sample']
    row = result['parameters'].iloc[0]
    assert result['flag'] == row['Flag'] == expected
    assert np.isnan(row['Width (fold)'])
    assert (row['Lower status'], row['Upper status']) == (left, right)
    assert KOFF in result['reasons'][0]
    if expected == 'fail':
        assert 'target not reached' in row['Reason']


@pytest.mark.parametrize('lower, upper', [(0, 2), (-1, 2), (2, 1), (np.nan, 2), (1, np.inf)])
def test_invalid_resolved_limits_do_not_produce_a_width(lower, upper):
    result = controlled_fit([profile(KOFF, lower, upper)]).check_rss_precision()['sample']
    assert result['flag'] == 'warn'
    assert np.isnan(result['parameters'].at[0, 'Width (fold)'])


def test_induced_fit_secondary_failure_only_warns_and_signal_ratio_is_excluded():
    rows = [profile('k_on [1/(s*µM)]'), profile(KOFF), profile('k_c [1/s]', upper=25),
            profile('k_rev [1/s]', upper=np.nan, right='target_not_reached'),
            profile('Signal ratio (AL/ALint)', upper=100)]
    analyzer = controlled_fit(rows, model='one_site_if_assoc_and_disso', params=[1.5] * 5)
    result = analyzer.check_rss_precision()['sample']
    assert result['flag'] == 'warn'
    table = result['parameters']
    assert table['Role'].tolist() == ['primary', 'primary', 'secondary', 'secondary']
    assert table['Flag'].tolist() == ['pass', 'pass', 'fail', 'fail']
    analyzer.fittings['sample'].df_fit_ci95_details.at[1, '95% CI upper'] = 25
    assert analyzer.check_rss_precision()['sample']['flag'] == 'fail'


def test_transport_groups_are_matched_by_label_with_fitted_t0():
    groups = [f'Ktr {n} [signal/(µM·s)]' for n in (1, 2)]
    analyzer = controlled_fit(
        [profile(KD), profile(KOFF), profile(groups[1], upper=26), profile(groups[0], upper=4)],
        model='one_site_association_and_dissociation', params=[1.5, 1.5, 0., 0., 3., 9.])
    fit = analyzer.fittings['sample']
    fit.fit_ktr, fit.fixed_t0, fit.smax_id = True, False, [0, 1, 0]
    result = analyzer.check_rss_precision()['sample']
    assert result['flag'] == 'warn'
    table = result['parameters'].set_index('Parameter')
    assert table.loc[groups, 'Flag'].tolist() == ['warn', 'fail']
    assert table.loc[groups, 'Full fit'].tolist() == [3., 9.]


def test_directly_profiled_second_arm_ratio_is_secondary():
    names = ['Kd1 [µM]', 'k_off1 [1/s]', 'k_a2 [1/(signal·s)]', 'k_d2 [1/s]']
    rows = [profile(label) for label in names]
    rows.append(profile('(Derived) Kd2 [signal]', upper=27))
    analyzer = controlled_fit(rows, model='bivalent_analyte_association_and_dissociation',
                              params=[1.1, 1.2, 1.25, 1.5])
    result = analyzer.check_rss_precision()['sample']
    assert result['flag'] == 'warn'
    ratio = result['parameters'].iloc[-1]
    assert ratio['Role'] == 'secondary' and ratio['Flag'] == 'fail'
    assert ratio['Full fit'] == pytest.approx(1.2)


def test_legacy_heterogeneous_sites_match_profile_order_and_exclude_fraction():
    labels = ['Kd1 [µM]', 'k_off1 [1/s]', 'Kd2 [µM]', 'k_off2 [1/s]']
    rows = [profile(label) for label in labels]
    rows.append(profile('fraction_site1', right='target_not_reached'))
    analyzer = controlled_fit(rows, model='two_site_heterogeneous_ligand_association_and_dissociation',
                              params=[1.6, 1.7, 1.1, 1.2, 0.4])
    result = analyzer.check_rss_precision()['sample']
    assert result['flag'] == 'pass'
    assert result['parameters']['Parameter'].tolist() == labels
    assert result['parameters']['Full fit'].tolist() == [1.1, 1.2, 1.6, 1.7]
    assert result['parameters']['Role'].eq('primary').all()


def test_steady_state_one_sided_interval_fails_and_shared_parameters_appear_once():
    doses = np.geomspace(1., 30., 10)
    signal = steady_state_one_site(doses, 5., 0.012) + np.random.default_rng(6).normal(0., 0.07, 10)
    analyzer = KineticsAnalyzer()
    analyzer.add_fitting(fit_titration(doses, signal), 'saturated')
    analyzer.add_fitting(two_group_titration(
        steady_state_two_site_cooperative, [(3.7, 7.2), (7.5, 10.2)], [0.48, 0.24],
        model='two_site', fit_sigma=True), 'cooperative')
    analyzer.add_fitting(two_group_titration(
        steady_state_two_site_heterogeneous_ligand, [(5.8,), (7.2,)], [0.08, 7., 0.4],
        model='two_site_heterogeneous_ligand'), 'heterogeneous')

    qc = analyzer.check_rss_precision()
    assert qc['saturated']['flag'] == 'fail'
    row = qc['saturated']['parameters'].iloc[0]
    assert (row['Lower status'], row['Upper status']) == ('target_not_reached', 'resolved')
    assert qc['cooperative']['parameters']['Parameter'].tolist() == [KD, 'sigma']
    assert qc['cooperative']['parameters']['Role'].tolist() == ['primary', 'secondary']
    assert qc['heterogeneous']['parameters']['Parameter'].tolist() == ['Kd1 [µM]', 'Kd2 [µM]']
    assert qc['heterogeneous']['flag'] == 'pass'


def test_active_kinetic_fit_without_profiles_and_restored_fit(monkeypatch):
    analyzer = KineticsAnalyzer()
    fit = series([0.1, 0.5, 2.])
    analyzer.add_fitting(fit, 'sample')
    analyzer.add_fitting(series([0.1]), 'unfitted')
    analyzer.add_fitting(object(), 'other')
    assert analyzer.check_rss_precision() == {}
    fit.fit_one_site_association()
    missing = analyzer.check_rss_precision()['sample']
    assert missing['flag'] == 'warn'
    assert missing['parameters'].empty
    assert missing['reasons'] == ['No RSS profile details available.']
    fit.calculate_ci95()
    original = fit.df_fit_ci95_details.copy()
    saved = fit.active_fit_result
    monkeypatch.setattr(fit, 'calculate_ci95', lambda: pytest.fail('unexpected refit'))
    verdict = {'flag': 'pass'}
    analyzer.postfit_qc_results['sample'] = verdict
    table = analyzer.check_rss_precision()['sample']['parameters']
    assert table['Parameter'].tolist() == [KD, KOFF]
    pd.testing.assert_frame_equal(fit.df_fit_ci95_details, original)
    assert analyzer.postfit_qc_results['sample'] is verdict
    fit.fit_one_site_dissociation()
    assert analyzer.check_rss_precision()['sample']['flag'] == 'warn'
    fit.restore_fit_result(saved)
    pd.testing.assert_frame_equal(table, analyzer.check_rss_precision()['sample']['parameters'])
    fit.lig_conc_lst[0] = 0.3
    with pytest.raises(ValueError, match='sample.*changed'):
        analyzer.check_rss_precision()


def test_missing_secondary_profile_warns_with_passing_primary_parameters():
    analyzer = controlled_fit([profile(KD), profile(KOFF)], model='two_site_association_and_dissociation',
                              params=[1.5, 1.5, 1.2])
    analyzer.fittings['sample'].fit_sigma = True
    result = analyzer.check_rss_precision()['sample']
    assert result['flag'] == 'warn'
    assert result['parameters']['Flag'].tolist() == ['pass', 'pass', 'warn']


def test_missing_primary_profiles_warn():
    analyzer = controlled_fit([profile('sigma')], model='two_site_association_and_dissociation',
                              params=[0.5, 0.03, 1.2])
    analyzer.fittings['sample'].fit_sigma = True
    result = analyzer.check_rss_precision()['sample']
    assert result['flag'] == 'warn'
    assert result['parameters']['Flag'].tolist() == ['warn', 'warn', 'pass']


def test_independent_configuration_and_one_call_overrides():
    analyzer = controlled_fit([profile(KOFF, upper=10.)])
    assert analyzer.posterror_qc == PostErrorQCConfig()
    assert analyzer.posterror_qc.rss_width_limits(one_to_one=True) == (5., 20.)
    assert analyzer.posterror_qc.rss_width_limits(one_to_one=False) == (2.5, 12.5)
    assert analyzer.check_rss_precision(rss_width_warn=11)['sample']['flag'] == 'pass'
    assert analyzer.check_rss_precision(rss_width_fail=10)['sample']['flag'] == 'fail'
    assert analyzer.check_rss_precision()['sample']['flag'] == 'warn'
    analyzer.set_posterror_qc(loo_cv_warn=33, rss_width_warn=12)
    assert analyzer.check_rss_precision()['sample']['flag'] == 'pass'
    assert analyzer.posterror_qc.loo_cv_warn == 33
    analyzer.set_posterror_qc(False)
    assert analyzer.check_rss_precision() == {}


def test_explicit_thresholds_override_model_defaults_independently():
    analyzer = controlled_fit([profile(KOFF, upper=15.)])
    analyzer.set_posterror_qc(loo_cv_warn=33, rss_width_warn=2.5)
    assert analyzer.classify_posterror_qc()['sample']['flag'] == 'warn'
    assert analyzer.check_rss_precision(rss_width_fail=12.5)['sample']['flag'] == 'fail'
    assert analyzer.check_rss_precision()['sample']['flag'] == 'warn'
    analyzer.set_posterror_qc(PostErrorQCConfig(rss_width_warn=2.5, rss_width_fail=12.5))
    assert analyzer.classify_posterror_qc()['sample']['flag'] == 'fail'
    analyzer.set_posterror_qc(rss_width_fail=None)
    assert analyzer.classify_posterror_qc()['sample']['flag'] == 'warn'


@pytest.mark.parametrize('overrides', [
    {'rss_width_warn': 0.9}, {'rss_width_warn': np.nan}, {'rss_width_fail': np.inf},
    {'rss_width_fail': True}, {'rss_width_fail': 5}, {'rss_width_warn': 12.5},
])
def test_reject_invalid_widths(overrides):
    with pytest.raises(ValueError, match='rss_width_'):
        KineticsAnalyzer().check_rss_precision(**overrides)
