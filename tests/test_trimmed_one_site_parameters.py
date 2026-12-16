"""A fully trimmed independent injection has no response parameters."""

import numpy as np
import pytest

from .test_association_identifiability import KD, KOFF, series


def _trimmed(multiplier=1., groups=None):
    """Leave the second independent injection with no fitted points."""
    fit = series([.1, .6, .3, 1., 3.], trim_time=2., smax_id=groups)
    for values in (fit.time_assoc_lst, fit.assoc_lst, fit.time_disso_lst, fit.disso_lst):
        values[1] = values[1][:2].copy()
    fit.assoc_lst[1] *= multiplier
    fit.get_steady_state()
    return fit


@pytest.mark.parametrize('method', ['fit_one_site_association', 'fit_one_site_assoc_and_disso'])
def test_trimmed_response_does_not_change_shared_bounds(method):
    normal, spike = _trimmed(), _trimmed(3000.)
    for fit in normal, spike:
        getattr(fit, method)(shared_smax=True)
        np.testing.assert_allclose(fit.params[:2], [KD, KOFF], rtol=1.e-5)
    for name in ('p0', 'params', 'low_bounds', 'high_bounds'):
        np.testing.assert_allclose(getattr(normal, name), getattr(spike, name))


@pytest.mark.parametrize('method', ['fit_one_site_association', 'fit_one_site_assoc_and_disso'])
def test_local_parameters_and_refits_keep_original_trace_ids(method):
    fit = _trimmed()
    getattr(fit, method)(shared_smax=False, calc_loo=True)
    assert fit.fit_parameter_count == len(fit.params) == 6
    assert fit.compare_saved_fits().iloc[0]['Parameter count'] == 6
    assert len(fit.fit_params_kinetics_bounds) == 6
    assert np.isnan(fit.signal_assoc_fit[1]).all()
    for table in fit.fit_params_kinetics, fit.fit_params_kinetics_error:
        assert table['Concentration [µM]'].tolist() == fit.lig_conc_lst
        assert table.Smax.isna().tolist() == [False, True, False, False, False]
    assert fit.df_fit_loo_details.Trace.tolist() == [1, 3, 4, 5]
    fit.save_fit_result('compact')
    fit.clear_fittings()
    fit.restore_fit_result('compact')
    fit.calc_leave_one_out_errors()
    assert fit.df_fit_loo_details.Trace.tolist() == [1, 3, 4, 5]
    assert fit.df_fit_loo_details.Status.tolist() == ['success'] * 4
    fit.calculate_ci95()
    assert len(fit.df_fit_ci95_details) == 2
    assert 'optimization_failed' not in fit.df_fit_ci95_details['Lower status'].values


def test_fully_trimmed_group_has_no_scale_or_start_time():
    fit = _trimmed(groups=[0, 1, 0, 2, 2])
    fit.fit_one_site_assoc_and_disso(shared_smax=True, fixed_t0=False)
    assert fit.fit_parameter_count == 6
    assert fit.fit_params_kinetics.Smax.isna().tolist() == [False, True, False]
    assert fit.fit_params_kinetics.t0.isna().tolist() == [False, True, False]
    assert fit.fit_params_kinetics_bounds.Parameter.tolist()[-4:] == ['t0 1', 't0 3', 'Smax 1', 'Smax 3']
    fit.calc_leave_one_out_errors()
    assert fit.df_fit_loo_details.Smax_ID.tolist() == [0, 0, 2, 2]


@pytest.mark.parametrize('method', ['fit_one_site_association', 'fit_one_site_assoc_and_disso'])
@pytest.mark.parametrize('cycle', ['singleton', 'tail', 'legacy_tail'])
def test_unobserved_final_injection_matches_removal(method, cycle):
    doses = [.1, .3, 1., 3., .6]
    linked = cycle != 'singleton'
    fit = series(doses, trim_time=2., linked=linked)
    reference = series(doses[:-1], trim_time=2., linked=linked)
    if not linked:
        fit.cycle_id = (None, None, None, None, 8)
        fit.is_single_cycle = True
    if cycle == 'legacy_tail':
        fit.cycle_id = reference.cycle_id = None
    for values in (fit.time_assoc_lst, fit.assoc_lst, fit.time_disso_lst, fit.disso_lst):
        values[-1] = values[-1][:2].copy()
    for current in (fit, reference):
        rng = np.random.default_rng(14)
        for y in current.assoc_lst[:4] + current.disso_lst[:4]:
            y += rng.normal(0., .0001, y.size)
        getattr(current, method)(shared_smax=False, calc_loo=True)
    assert fit.fit_parameter_count == reference.fit_parameter_count == 6
    assert np.isnan(fit.fit_params_kinetics.Smax.iloc[-1])
    assert np.isnan(fit.signal_assoc_fit[-1]).all()
    np.testing.assert_allclose(fit.params, reference.params)
    np.testing.assert_allclose(fit.compare_saved_fits()['BIC'], reference.compare_saved_fits()['BIC'])
    assert fit.df_fit_loo_details.Trace.tolist() == [1, 2, 3, 4]
    fit.calculate_ci95()
    reference.calculate_ci95()
    np.testing.assert_allclose(fit.fit_params_kinetics_ci95.iloc[:, 1:],
                               reference.fit_params_kinetics_ci95.iloc[:, 1:], equal_nan=True)


def test_masked_injection_before_explicit_restart_is_unneeded():
    fit = series([.1, .3, .6, 1., 3.], trim_time=2., linked=True,
                 initial_state_traces=[1], cycle_transitions=[None, (0., 0.), None, None, None])
    for values in (fit.time_assoc_lst, fit.assoc_lst, fit.time_disso_lst, fit.disso_lst):
        values[0] = values[0][:2].copy()
    fit.fit_one_site_assoc_and_disso(shared_smax=False, calc_loo=True)
    np.testing.assert_allclose(fit.params[:2], [KD, KOFF], rtol=1e-5)
    # Kd, off-rate, four local amplitudes and one fitted restart.
    assert fit.fit_parameter_count == len(fit.params) == 7
    assert fit.fit_params_kinetics_bounds.Parameter.iloc[-1] == 'Initial state 1 (curve 2)'
    assert fit.df_fit_loo_details.Trace.tolist() == [2, 3, 4, 5]
    assert np.isnan(fit.signal_assoc_fit[0]).all()
