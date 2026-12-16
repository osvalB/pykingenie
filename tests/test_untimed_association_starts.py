"""Association-only fits with explicit nonzero starts and no wash clock."""

import numpy as np
import pytest

from pykingenie.utils.signal_surface import one_site_association_analytical

from .test_association_identifiability import KD, KOFF, SMAX, series


@pytest.mark.parametrize("timeline", [None, [], [np.array([])] * 4])
@pytest.mark.parametrize("trim", [0., 1.])
def test_missing_timeline_preserves_explicit_and_subsequent_cycle_starts(timeline, trim):
    """Dropping the first injection for LOO must not zero the new first response."""
    fit = series([.1, .3, .6, 1.2], linked=True, initial_state_traces=[0], trim_time=trim)
    start = 3.
    for i, (t, dose) in enumerate(zip(fit.time_assoc_lst, fit.lig_conc_lst)):
        y = one_site_association_analytical(t - t[0], start, SMAX, KOFF, KD, dose)
        fit.assoc_lst[i] = y
        start = y[-1] * np.exp(-KOFF * 12.)
    fit.time_disso_lst = timeline
    fit.disso_lst = None
    fit.fit_one_site_association(calc_loo=True)
    np.testing.assert_allclose(fit.params, [KD, KOFF, SMAX], rtol=1e-5)
    np.testing.assert_allclose(fit.signal_assoc_fit, fit.assoc_lst, rtol=1e-5)
    np.testing.assert_allclose(fit.Kd_loo, [KD] * 4, rtol=1e-5)
    np.testing.assert_allclose(fit.k_off_loo, [KOFF] * 4, rtol=1e-5)


def test_untimed_independent_starts_only_estimate_marked_injection():
    """An explicit start on one injection does not introduce carryover."""
    fit = series([.1, .3, .6, 1.2], initial_state_traces=[1])
    fit.assoc_lst[1] = one_site_association_analytical(
        fit.time_assoc_lst[1], 2., SMAX, KOFF, KD, .3)
    fit.time_disso_lst = fit.disso_lst = None
    fit.fit_one_site_association(calc_loo=True)
    np.testing.assert_allclose(fit.params, [KD, KOFF, SMAX])
    np.testing.assert_allclose([y[0] for y in fit.signal_assoc_fit], [0., 2., 0., 0.])
    np.testing.assert_allclose(fit.Kd_loo, [KD] * 4)


def test_untimed_explicit_cycle_uses_observed_starts_for_later_injections():
    """An unknown wash duration must not silently reset a known cycle."""
    fit = series([.1, .3, .6, 1.2], linked=True)
    fit.time_disso_lst = fit.disso_lst = None
    fit.fit_one_site_association(calc_loo=True)
    np.testing.assert_allclose(fit.params, [KD, KOFF, SMAX])
    np.testing.assert_allclose(fit.Kd_loo, [KD] * 4)


def test_profiles_treat_missing_wash_timeline_like_individual_starts():
    """A wash with no timestamps cannot contribute propagation to an RSS profile."""
    fit = series([.1, .3, .6, 1.2], linked=True, initial_state_traces=[0])
    rng = np.random.default_rng(24)
    fit.assoc_lst = [y + rng.normal(0., .003, y.shape) for y in fit.assoc_lst]
    fit.time_disso_lst = fit.disso_lst = None
    fit.fit_one_site_association()
    fit.calculate_ci95()
    limits = fit.fit_params_kinetics_ci95.iloc[:, 1:].to_numpy()
    assert np.isfinite(limits).all()
    fit.initial_state_traces = tuple(range(4))
    fit.cycle_id = (None,) * 4
    fit.fit_one_site_association()
    fit.calculate_ci95()
    np.testing.assert_allclose(fit.fit_params_kinetics_ci95.iloc[:, 1:], limits)


@pytest.mark.parametrize("trim", [29., 30., 45.])
def test_long_trim_keeps_the_original_switch_and_a_full_window(trim):
    fit = series([.1, .3, .6, 1.2], linked=True, initial_state_traces=[0], trim_time=trim)
    start = 3.
    starts = []
    for i, (time, dose) in enumerate(zip(fit.time_assoc_lst, fit.lig_conc_lst)):
        elapsed = time - time[0]
        starts.append(start)
        y = one_site_association_analytical(elapsed, start, SMAX, KOFF, KD, dose)
        start = y[-1] * np.exp(-KOFF * 12.)
        y[elapsed < trim] = 1e6
        fit.assoc_lst[i] = y
    fit.time_disso_lst = fit.disso_lst = None
    fit.fit_one_site_association(calc_loo=True)
    np.testing.assert_allclose(fit.params, [KD, KOFF, SMAX], rtol=1e-5)
    np.testing.assert_allclose([y[0] for y in fit.signal_assoc_fit], starts, rtol=1e-5)
    np.testing.assert_allclose(fit.k_off_loo, [KOFF] * 4, rtol=1e-5)
    np.testing.assert_allclose(fit.Kd_loo, [KD] * 4, rtol=1e-5)


def test_extrapolation_needs_distinct_samples_and_preserves_masked_steps():
    from pykingenie.utils.fitting_surface import guess_initial_signal

    t = np.array([0., 30., 30., 31.])
    y = np.array([2., 4., 4., 5.])
    with pytest.raises(ValueError, match="three distinct retained times"):
        guess_initial_signal([t], [y], mask_lst=[t >= 30.])
    assert np.isnan(guess_initial_signal([t], [y], mask_lst=[t > 31.])[0])
    assert guess_initial_signal([t], [y], mask_lst=[t == 0.]) == [2.]
