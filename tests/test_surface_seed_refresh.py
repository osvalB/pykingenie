"""Kinetic starting values must follow edited surface observations and Smax groups."""

import numpy as np
import pytest

from pykingenie import KineticsAnalyzer, KineticsFitter
from pykingenie.utils.signal_surface import one_site_association_analytical

from .test_association_identifiability import KD, KOFF, SMAX, series


def _fitter(scale=1.0, groups=None):
    time = np.arange(0.0, 501.0, 2.0)
    doses = [0.05, 0.1, 0.3, 1.0, 3.0, 6.0]
    assoc = [one_site_association_analytical(time, 0, 10 * scale, 0.04, 0.5, c) for c in doses]
    disso = [a[-1] * np.exp(-0.04 * time) for a in assoc]
    return KineticsFitter([time] * 6, assoc, doses, [time + 500] * 6, disso,
                          smax_id=groups, name_lst=["sample"] if groups is None else ["a", "b"])


@pytest.mark.parametrize("shared, scale", [(True, 0.1), (False, 1000.0)])
def test_rescaled_refit_matches_a_fresh_fitter(shared, scale):
    fitter = _fitter()
    analyzer = KineticsAnalyzer()
    analyzer.add_fitting(fitter, "sample")
    assert analyzer.submit_kinetics_fitting(shared_smax=shared) == ([fitter], [])
    fitter.save_fit_result("original")
    for trace in fitter.assoc_lst + fitter.disso_lst:
        trace *= scale

    assert analyzer.submit_kinetics_fitting(shared_smax=shared) == ([fitter], [])
    fresh = _fitter(scale)
    fresh.fit_one_site_assoc_and_disso(shared_smax=shared)
    np.testing.assert_allclose(fitter.params, fresh.params, rtol=1e-6)
    np.testing.assert_allclose(fitter.low_bounds, fresh.low_bounds)
    np.testing.assert_allclose(fitter.high_bounds, fresh.high_bounds)
    assert analyzer.postfit_qc_results["sample"]["flag"] == "pass"
    with pytest.raises(ValueError, match="Fitting data have changed"):
        fitter.restore_fit_result("original")


def test_regroup_after_clearing_rebuilds_shared_and_local_guesses():
    fitter = _fitter()
    fitter.fit_one_site_assoc_and_disso()
    fitter.clear_fittings()
    fitter.smax_id[:] = [0, 1, 0, 1, 0, 1]
    fitter.names = ["a", "b"]
    fitter.fit_one_site_association(shared_smax=True)

    fresh = _fitter(groups=fitter.smax_id)
    fresh.fit_one_site_association(shared_smax=True)
    np.testing.assert_allclose(fitter.params, fresh.params)
    np.testing.assert_allclose(fitter.smax_guesses_shared, fresh.smax_guesses_shared)
    np.testing.assert_allclose(fitter.lig_conc_lst_per_id, fresh.lig_conc_lst_per_id)


def test_revised_doses_drop_the_previous_steady_state_seed():
    fitter = _fitter()
    fitter.fit_steady_state_one_site()
    assert fitter.Kd_ss == pytest.approx(0.5)
    fitter.lig_conc_lst = [c * 10000 for c in fitter.lig_conc_lst]
    fitter.get_steady_state()
    start, _, _ = fitter.get_k_off_initial_guess()
    assert start[0] == np.median(fitter.lig_conc_lst)
    assert fitter.Smax_upper_bound_factor == _fitter().Smax_upper_bound_factor


def test_unchanged_data_keeps_manual_initialization():
    fitter = _fitter()
    fitter.get_steady_state()
    fitter.Kd_ss = 0.25
    fitter.smax_guesses_unq = [7.0]
    fitter.Smax_upper_bound_factor = 30
    fitter.fit_one_site_assoc_and_disso()
    np.testing.assert_allclose(fitter.p0[::2], [0.25, 7.0])
    assert fitter.high_bounds[-1] == 210.0


def test_edited_inputs_preserve_explicit_overrides_of_steady_state_defaults():
    fitter = _fitter()
    fitter.estimate_steady_state_kd()
    fitter.Kd_ss = 0.7
    fitter.Smax_upper_bound_factor = 20
    fitter.assoc_lst[-1] *= 2
    start, _, _ = fitter.get_k_off_initial_guess()
    assert start[0] == 0.7
    assert fitter.Smax_upper_bound_factor == 20
    assert fitter.smax_guesses_unq[0] == pytest.approx(1.5 * np.median(fitter.assoc_lst[-1][-10:]))


def test_switching_from_single_cycle_drops_the_old_dose_median():
    fitter = _fitter()
    fitter.is_single_cycle = True
    fitter.get_k_off_initial_guess()
    fitter.is_single_cycle = False
    fitter.lig_conc_lst = [2 * c for c in fitter.lig_conc_lst]
    start, _, _ = fitter.get_k_off_initial_guess()
    assert start[0] == np.median(fitter.lig_conc_lst)


@pytest.mark.parametrize("kd", [0.01, 0.30])
def test_restored_bound_limited_seed_uses_median_and_still_refreshes_after_edits(kd):
    from .test_fit_classification import _short_middle_dose

    fit = _short_middle_dose(kd)
    fit.fit_steady_state_one_site()
    fit.save_fit_result("bounded")
    estimate = fit.Kd_ss
    fit.Kd_ss = 0.8
    fit.fit_one_site_assoc_and_disso()
    assert fit.p0[0] == 0.8

    fit.restore_fit_result("bounded")
    fit.fit_one_site_assoc_and_disso()
    assert fit.Kd_ss == estimate
    assert fit.p0[0] == pytest.approx(0.35)
    np.testing.assert_allclose(fit.params, [kd, 0.02, 5.0], rtol=1e-5)

    # Restoring the bound flag must also restore the original seed provenance.
    fit.lig_conc_lst = [2 * c for c in fit.lig_conc_lst]
    start, _, _ = fit.get_k_off_initial_guess()
    assert fit.Kd_ss is None
    assert start[0] == pytest.approx(0.70)


def _short_association(spike=False, **kwargs):
    """Leave just two retained points in the last association."""
    fit = series([0.1, 0.3, 1., 3., 0.6], trim_time=2., **kwargs)
    fit.time_assoc_lst[-1] = fit.time_assoc_lst[-1][:6]
    fit.assoc_lst[-1] = fit.assoc_lst[-1][:6]
    elapsed = fit.time_disso_lst[-1] - fit.time_disso_lst[-1][0]
    fit.time_disso_lst[-1] = fit.time_assoc_lst[-1][-1] + elapsed
    fit.disso_lst[-1] = fit.assoc_lst[-1][-1] * np.exp(-KOFF * elapsed)
    if spike:
        fit.assoc_lst[-1][:4] = 40.
    return fit


@pytest.mark.parametrize("method", ["fit_one_site_association", "fit_one_site_assoc_and_disso"])
@pytest.mark.parametrize("shared", [True, False])
def test_partial_trim_keeps_spikes_out_of_kinetic_bounds(method, shared):
    clean, spike = _short_association(), _short_association(spike=True)
    for fit in (clean, spike):
        fit.get_steady_state()
        getattr(fit, method)(shared_smax=shared)
        np.testing.assert_allclose(fit.params[:2], [KD, KOFF], rtol=1e-5)
        np.testing.assert_allclose(fit.params[2:], SMAX, rtol=1e-5)
        assert len(fit.signal_assoc_fit[-1]) == 6
        assert fit.signal_assoc_fit[-1][0] == pytest.approx(0.)
    for name in ("p0", "low_bounds", "high_bounds", "params"):
        np.testing.assert_allclose(getattr(clean, name), getattr(spike, name))
    assert spike.signal_ss[0][-1] == 40.


def test_steady_state_fit_cannot_reintroduce_trimmed_samples():
    clean, spike = _short_association(), _short_association(spike=True)
    for fit in (clean, spike):
        fit.fit_steady_state_one_site()
        kd_ss = fit.Kd_ss
        fit.fit_one_site_assoc_and_disso()
        assert fit.Kd_ss == kd_ss
        np.testing.assert_allclose(fit.params, [KD, KOFF, SMAX], rtol=1e-5)
    assert clean.Kd_ss != spike.Kd_ss
    for name in ("p0", "low_bounds", "high_bounds"):
        np.testing.assert_allclose(getattr(clean, name), getattr(spike, name))


def test_partial_trim_preserves_manual_settings():
    fit = _short_association(spike=True)
    fit.get_steady_state()
    fit.Kd_ss = 0.25
    fit.smax_guesses_unq = [7.]
    fit.Smax_upper_bound_factor = 30
    fit.fit_one_site_assoc_and_disso()
    np.testing.assert_allclose(fit.p0[::2], [0.25, 7.])
    assert fit.high_bounds[-1] == 210.


def test_partial_trim_uses_retained_tail_for_each_group_and_new_trim_time():
    fit = _short_association(spike=True, smax_id=[0, 0, 0, 0, 1])
    fit.get_steady_state()
    for trim, count in [(2., 2), (2.5, 1), (0., 6)]:
        fit.trim_time = trim
        expected = 1.5 * np.median(fit.assoc_lst[-1][-count:])
        assert fit._kinetic_smax_guesses(True)[1] == pytest.approx(expected)
        assert fit._kinetic_smax_guesses(False)[-1] == pytest.approx(expected)
    assert fit.signal_ss[1] == [40.]


def test_partial_trim_keeps_loo_and_rss_profiles_independent_of_spikes():
    clean, spike = _short_association(), _short_association(spike=True)
    for fit in (clean, spike):
        fit.assoc_lst[0][-1] += 0.01  # Give the RSS profile a nonzero residual.
        fit.fit_one_site_assoc_and_disso(calc_loo=True)
        fit.calculate_ci95()
    np.testing.assert_allclose(clean.Kd_loo, spike.Kd_loo)
    np.testing.assert_allclose(clean.k_off_loo, spike.k_off_loo)
    limits = ["95% CI lower", "95% CI upper"]
    expected = clean.fit_params_kinetics_ci95[limits]
    assert np.isfinite(expected.to_numpy()).all()
    np.testing.assert_allclose(expected, spike.fit_params_kinetics_ci95[limits])


@pytest.mark.parametrize("spike", [False, True])
def test_repeated_sck_doses_recover_rates_from_retained_washes(spike):
    fit = series([0.3] * 3, gap=90, trim_time=61, linked=True)
    expected = 1.5 * max(y[0] for y in fit.disso_lst)
    if spike:
        for assoc, time, wash in zip(fit.assoc_lst, fit.time_disso_lst, fit.disso_lst):
            assoc[:] = 1e4
            wash[time - time[0] < fit.trim_time] = 1e4

    fit.fit_one_site_assoc_and_disso(shared_smax=True)

    assert fit.p0[2] == pytest.approx(expected)
    np.testing.assert_allclose(fit.params, [KD, KOFF, SMAX], rtol=1e-4)


def test_trimmed_group_uses_its_own_wash_and_recorded_switch():
    fit = _short_association(spike=True, smax_id=[0, 0, 0, 0, 1])
    fit.trim_time = 3.
    fit.phase_switches = (None,) * 4 + ((2.5, 0.8),)
    expected = 1.5 * fit.disso_lst[-1][0]
    # The first observed wash point is 0.8 s after the switch. The first
    # retained point is another 3.2 s later, not exactly the requested trim.
    fit.time_disso_lst[-1] = fit.time_disso_lst[-1][2:]
    fit.disso_lst[-1] = fit.disso_lst[-1][2:]
    fit.disso_lst[-1][0] = 1e4
    fit.disso_lst[0][:] = 0.  # An unusable earlier wash must not shift indices.
    fit.get_steady_state()
    _, starts = fit._dissociation_seed()
    for shared in (True, False):
        guesses = fit._kinetic_smax_guesses(shared, starts)
        assert guesses[-1] == pytest.approx(expected)
        assert guesses[0] == pytest.approx(fit.smax_guesses_unq[0])


def test_no_amplitude_is_invented_when_both_phases_are_trimmed():
    fit = series([0.3] * 3, gap=90, trim_time=91, linked=True)
    with pytest.raises(ValueError, match="No data points remain after trimming"):
        fit.fit_one_site_assoc_and_disso(shared_smax=True)


def test_flat_wash_keeps_observed_scale_without_extrapolating_a_default_rate():
    fit = series([0.3], gap=90, trim_time=61)
    fit.disso_lst[0][:] = 2.
    fit.get_steady_state()
    rate, starts = fit._dissociation_seed()
    assert rate is None
    assert fit._kinetic_smax_guesses(True, starts) == [3.]


@pytest.mark.parametrize("rate, scale", [(0.04, 5.), (0.04, np.nan), (0.1, 1.)])
def test_unreliable_wash_projection_keeps_retained_scale(monkeypatch, rate, scale):
    fit = series([0.3], gap=90, trim_time=61)
    fit.get_steady_state()
    retained_max = fit.disso_lst[0][-10:].max()

    def estimate(*args):
        return [rate, scale * retained_max], None, []

    monkeypatch.setattr("pykingenie.fitter_surface.fit_one_site_dissociation", estimate)
    _, starts = fit._dissociation_seed()
    assert starts == {}
    assert fit._kinetic_smax_guesses(True, starts) == pytest.approx([1.5 * retained_max])


def test_partial_trim_keeps_mass_transport_grid_independent_of_spikes():
    clean, spike = _short_association(), _short_association(spike=True)
    for fit in (clean, spike):
        fit.fit_one_site_assoc_and_disso(fit_ktr=True)
    np.testing.assert_allclose(clean.p0, spike.p0)
    np.testing.assert_allclose(clean._mtl_start_candidates(clean.p0, True),
                               spike._mtl_start_candidates(spike.p0, True))


def _late_washes(rate, mixed=False):
    """At 61 s trim, the first surviving wash point is 63 s after the switch."""
    doses = [.1, .3, .6, 1.2, 2.4]
    groups = [0] * 5
    if mixed:
        doses *= 2
        groups += [1] * 5
    fit = series(doses, gap=90., trim_time=61., smax_id=groups)
    for i, dose in enumerate(doses):
        if groups[i]:
            fit.time_assoc_lst[i] = np.arange(81.)
        t = fit.time_assoc_lst[i]
        dt = fit.time_disso_lst[i] - fit.time_disso_lst[i][0]
        y = one_site_association_analytical(t, 0., SMAX, rate, KD, dose)
        fit.assoc_lst[i] = y
        fit.time_disso_lst[i] = dt + t[-1]
        fit.disso_lst[i] = y[-1] * np.exp(-rate * dt)
    return fit


@pytest.mark.parametrize("rate", [.08, .10])
@pytest.mark.parametrize("mixed", [False, True])
def test_late_wash_bound_preserves_start_and_observed_groups(rate, mixed):
    fit = _late_washes(rate, mixed)
    observed = max(y[-10] for y in fit.disso_lst[:5])
    fit.fit_one_site_assoc_and_disso()
    assert fit.p0[2] == pytest.approx(1.5 * observed)
    assert fit.low_bounds[2] == pytest.approx(fit.p0[2] / 4)
    assert fit.high_bounds[2] > SMAX
    if mixed:
        assert fit.high_bounds[3] == pytest.approx(100 * fit.p0[3])
    np.testing.assert_allclose(fit.params[:2], [KD, rate], rtol=1e-5)
    np.testing.assert_allclose(fit.params[2:], SMAX, rtol=1e-5)


@pytest.mark.parametrize("manual", [30., 100., 300.])
def test_explicit_late_wash_factor_is_preserved_after_restore(manual):
    fit = _late_washes(.1)
    fit.Smax_upper_bound_factor = manual
    fit.fit_one_site_assoc_and_disso()
    assert fit.high_bounds[2] == pytest.approx(manual * fit.p0[2])
    fit.save_fit_result("manual")
    fit.clear_fittings()
    fit.restore_fit_result("manual")
    fit.fit_one_site_assoc_and_disso()
    assert fit.high_bounds[2] == pytest.approx(manual * fit.p0[2])


def test_early_wash_projection_keeps_ordinary_bounds():
    fit = _late_washes(.04)
    expected = 1.5 * max(y[0] for y in fit.disso_lst)
    fit.fit_one_site_assoc_and_disso()
    assert fit.p0[2] == pytest.approx(expected)
    assert fit.high_bounds[2] == pytest.approx(100 * fit.p0[2])


@pytest.mark.parametrize("factor", [None, 30., 100.])
def test_late_wash_factor_survives_trimming_an_entire_injection(factor):
    fit = _late_washes(.08)
    fit.time_disso_lst[-1] = fit.time_disso_lst[-1][:10]
    fit.disso_lst[-1] = fit.disso_lst[-1][:10]
    if factor is not None:
        fit.Smax_upper_bound_factor = factor
    fit.fit_steady_state_one_site()
    fit.fit_one_site_assoc_and_disso()
    if factor is None:
        assert fit.high_bounds[2] > SMAX
        np.testing.assert_allclose(fit.params[:3], [KD, .08, SMAX], rtol=1e-5)
    else:
        assert fit.high_bounds[2] == pytest.approx(fit.p0[2] * factor)


def test_single_cycle_analyzer_preserves_explicit_smax_factor():
    fit = series([.1, .3, .6], linked=True)
    fit.Smax_upper_bound_factor = 30.
    analyzer = KineticsAnalyzer()
    analyzer.add_fitting(fit, "sample")
    analyzer.submit_steady_state_fitting(force=True)
    assert fit.Smax_upper_bound_factor == 30.


@pytest.mark.parametrize("doses,trim,weak", [
    ([.3, .3, .3], 61., True),
    ([.3, .3, .3], 0., False),
    ([.1, .3, .6], 61., False),
])
def test_wash_only_single_dose_qc_explains_weak_affinity(doses, trim, weak):
    fit = series(doses, linked=True, gap=90., trim_time=trim)
    analyzer = KineticsAnalyzer()
    analyzer.add_fitting(fit, "sample")
    fit.fit_one_site_assoc_and_disso()
    qc = analyzer.classify_kinetics_fits(diagnostics=True)["sample"]
    assert any("Kd and Smax" in message for message in qc["reasons"]) is weak
    if weak:
        # AI-assisted regression check. SCK washes now have their own
        # reference even if all association points have been trimmed.
        assert qc["flag"] == "warn"
        assert qc["checks"]["single_dose_wash"] == "warn"
        assert qc["checks"]["nrmse"] == "pass"
        analyzer.set_postfit_qc(rmse_min_response=1e6)
        unscored = analyzer.classify_kinetics_fits()["sample"]
        assert unscored["flag"] == "warn"
        assert any("Kd and Smax" in message for message in unscored["reasons"])
        assert "the fit error could not be evaluated" in unscored["reasons"]
