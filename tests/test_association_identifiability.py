"""Dose and carryover requirements for free 1:1 association-only fits."""

import numpy as np
import pytest

from pykingenie import KineticsAnalyzer, KineticsFitter
from pykingenie.utils.fitting_surface import fit_one_site_association
from pykingenie.utils.signal_surface import one_site_association_analytical


KD, KOFF, SMAX = 0.6, 0.04, 10.0


def series(doses, *, linked=False, gap=12.0, **kwargs):
    t = np.arange(0.0, 60.01, 0.5)
    dt = np.linspace(0.0, gap, 31)
    times, assoc, td, disso = [], [], [], []
    for i, dose in enumerate(doses):
        time = t + (i * (t[-1] + gap) if linked else 0.0)
        initial = disso[-1][-1] if linked and i else 0.0
        y = one_site_association_analytical(t, initial, SMAX, KOFF, KD, dose)
        times.append(time)
        assoc.append(y)
        td.append(time[-1] + dt)
        disso.append(y[-1] * np.exp(-KOFF * dt))
    return KineticsFitter(times, assoc, doses, td, disso,
                          cycle_id=(1 if linked else None,) * len(doses), **kwargs)


@pytest.mark.parametrize("shared", [True, False])
def test_single_dose_keeps_observed_rate_and_previous_joint_history(shared):
    fitter = series([1.0])
    analyzer = KineticsAnalyzer()
    analyzer.add_fitting(fitter, "sample")
    assert "kinetics_possible" in analyzer.classify_fittings()["sample"]["flags"]
    assert analyzer.submit_kinetics_fitting(shared_smax=shared, compute_k_obs=False) == ([fitter], [])
    np.testing.assert_allclose(fitter.params, [KD, KOFF, SMAX])
    assert analyzer.postfit_qc_results["sample"]["flag"] == "pass"
    joint = fitter.active_fit_result
    analyzer.get_fitting_results()

    with pytest.warns(UserWarning, match="sample: .*two distinct positive concentrations"):
        assert analyzer.submit_kinetics_fitting(
            fitting_region="association", shared_smax=shared) == ([], [fitter])
    assert fitter.k_obs == pytest.approx([KOFF * (1 + 1 / KD)])
    assert fitter.active_fit_result is None and fitter.params is None
    assert fitter.signal_assoc_fit is None and analyzer.fit_params_kinetics_all.empty
    assert set(fitter.fit_results) == {joint}
    assert analyzer.postfit_qc_results == {}

    with pytest.warns(UserWarning, match="two distinct positive concentrations"):
        assert analyzer.submit_kinetics_fitting(
            fitting_region="association", force=True, compute_k_obs=False) == ([], [fitter])
    assert not hasattr(fitter, "k_obs")
    fitter.restore_fit_result(joint)
    assert not hasattr(fitter, "k_obs")
    np.testing.assert_allclose(fitter.params, [KD, KOFF, SMAX])
    assert analyzer.submit_kinetics_fitting(fitting_region="dissociation") == ([fitter], [])
    assert fitter.k_off == pytest.approx(KOFF)


@pytest.mark.parametrize("doses", [[1.0], [1.0, 1.0], [0.0, 1.0], [1.0, 1.0, 1.0]])
@pytest.mark.parametrize("shared", [True, False])
def test_independent_replicates_and_blanks_cannot_resolve_rates(doses, shared):
    fitter = series(doses)
    fitter = KineticsFitter(fitter.time_assoc_lst, fitter.assoc_lst, doses)
    with pytest.raises(ValueError, match="two distinct positive concentrations"):
        fitter.fit_one_site_association(shared_smax=shared)
    assert not fitter.fit_results


def test_direct_observed_rate_without_dissociation():
    source = series([1.0])
    fitter = KineticsFitter(source.time_assoc_lst, source.assoc_lst, [1.0])
    fitter.fit_single_exponentials()
    assert fitter.k_obs == pytest.approx([KOFF * (1 + 1 / KD)])


def test_fully_trimmed_second_dose_does_not_count():
    fitter = series([0.5, 2.0], trim_time=1.0)
    fitter.time_assoc_lst[1] = fitter.time_assoc_lst[1][:2]
    fitter.assoc_lst[1] = fitter.assoc_lst[1][:2]
    with pytest.raises(ValueError, match="two distinct positive concentrations"):
        fitter.fit_one_site_association()


@pytest.mark.parametrize("missing", [None, np.nan, np.inf, -np.inf])
def test_one_retained_point_at_lower_dose_cannot_constrain_local_smax_and_rates(missing):
    # Previously both QC stages passed with Kd = 1.10 µM instead of 9 µM.
    t = np.arange(0.0, 120.01, 0.2)
    times, doses = [t, t[:6] if missing is None else t[:7]], [1.0, 0.5]
    signals = [one_site_association_analytical(time, 0.0, 50.0, 0.09, 9.0, dose)
               for time, dose in zip(times, doses)]
    if missing is not None:
        signals[1][-1] = missing
    fitter = KineticsFitter(times, signals, doses, name_lst=["sample"], trim_time=1.0)
    analyzer = KineticsAnalyzer()
    analyzer.add_fitting(fitter, "sample")
    assert "kinetics_blocked" in analyzer.classify_fittings()["sample"]["flags"]
    with pytest.warns(UserWarning, match="curve 2 has fewer than 10"):
        assert analyzer.submit_kinetics_fitting(fitting_region="association") == ([], [fitter])

    # Bypassing QC still requires enough observations to identify both rates.
    with pytest.warns(UserWarning, match="two distinct positive elapsed times"):
        assert analyzer.submit_kinetics_fitting(
            fitting_region="association", force=True, shared_smax=False) == ([], [fitter])
    assert not fitter.fit_results and fitter.params is None
    assert not analyzer.postfit_qc_results
    assert fitter.k_obs[0] == pytest.approx(0.1)
    assert np.isnan(fitter.k_obs[1])


def test_local_smax_requires_two_distinct_times_after_start_on_one_curve_per_dose():
    fitter = series([0.3, 1.0, 1.0])
    # The two replicates of the higher dose each have one positive elapsed
    # time. A different clock origin and a duplicate timestamp add no information.
    for i, indices in enumerate(([0, 10], [0, 50, 50]), start=1):
        fitter.time_assoc_lst[i] = fitter.time_assoc_lst[i][indices] + 300
        fitter.assoc_lst[i] = fitter.assoc_lst[i][indices]
    with pytest.raises(ValueError, match="two distinct positive elapsed times"):
        fitter.fit_one_site_association(shared_smax=False)

    # A common Smax lets these same two replicates contribute distinct times.
    fitter.fit_one_site_association(shared_smax=True)
    np.testing.assert_allclose(fitter.params, [KD, KOFF, SMAX])


def test_two_distinct_positive_times_suffice_for_second_local_dose():
    fitter = series([0.3, 1.0])
    fitter.time_assoc_lst[1] = fitter.time_assoc_lst[1][[0, 10, 50]] + 300
    fitter.assoc_lst[1] = fitter.assoc_lst[1][[0, 10, 50]]
    fitter.fit_one_site_association(shared_smax=False)
    np.testing.assert_allclose(fitter.params, [KD, KOFF, SMAX, SMAX])


@pytest.mark.parametrize("replicate", [0.3, 0.1 + 0.2])
@pytest.mark.parametrize("reverse", [False, True])
def test_shared_smax_does_not_count_roundoff_as_a_third_endpoint(replicate, reverse):
    doses = [0.3, replicate, 1.0]
    if reverse:
        doses.reverse()
    fitter = series(doses, trim_time=60.0)
    with pytest.raises(ValueError, match="two distinct positive concentrations"):
        fitter.fit_one_site_association(shared_smax=True)

    # A genuinely different time can still identify both rates.
    fitter.trim_time = 59.5
    fitter.fit_one_site_association(shared_smax=True)
    np.testing.assert_allclose(fitter.params, [KD, KOFF, SMAX])
    np.testing.assert_array_equal(fitter.lig_conc_lst, doses)


def test_loo_cannot_count_a_repeated_endpoint_as_a_third_observation():
    fitter = series([0.3, 0.1 + 0.2, 1.0, 2.0], trim_time=10.5)
    for i in range(3):
        keep = fitter.time_assoc_lst[i] <= fitter.trim_time
        fitter.time_assoc_lst[i] = fitter.time_assoc_lst[i][keep]
        fitter.assoc_lst[i] = fitter.assoc_lst[i][keep]

    # Dropping the fourth curve leaves only two distinct dose-time pairs.
    fitter.fit_one_site_association(shared_smax=True, calc_loo=True)
    np.testing.assert_allclose(fitter.params[:2], [KD, KOFF], rtol=1e-5)
    np.testing.assert_allclose(fitter.Kd_loo, [KD] * 3, rtol=1e-5)
    np.testing.assert_allclose(fitter.k_off_loo, [KOFF] * 3, rtol=1e-5)


def test_two_single_points_cannot_resolve_two_rates_and_a_shared_scale():
    fitter = series([0.3, 1.0], trim_time=60.0)
    with pytest.raises(ValueError, match="two distinct positive concentrations"):
        fitter.fit_one_site_association(shared_smax=True)


@pytest.mark.parametrize(("shared", "groups", "valid_folds"), [
    (False, [0, 0, 0], 1),
    (True, [0, 0, 1], 1),
    (True, [0, 0, 0], 3),
])
@pytest.mark.parametrize("blank", [False, True])
def test_sparse_dose_counts_in_refits_only_when_it_shares_a_scale(shared, groups, valid_folds, blank):
    fitter = series([0.3, 1.0, 2.0], smax_id=groups, trim_time=1.0)
    stop = 4 if blank else 3
    fitter.time_assoc_lst[-1] = fitter.time_assoc_lst[-1][:stop]
    fitter.assoc_lst[-1] = fitter.assoc_lst[-1][:stop]
    if blank:
        fitter.assoc_lst[-1][-1] = np.nan
    fitter.fit_one_site_association(shared_smax=shared, calc_loo=True)
    np.testing.assert_allclose(fitter.params[:2], [KD, KOFF])
    np.testing.assert_allclose(fitter.Kd_loo, [KD] * valid_folds)
    np.testing.assert_allclose(fitter.k_off_loo, [KOFF] * valid_folds)
    assert np.isnan(fitter.Kd_loo_std) == (valid_folds < 2)


@pytest.mark.parametrize("shared,groups,has_summary", [
    (False, [0, 0, 0, 0], False),
    (True, [0, 0, 1, 2], False),
    (True, [0, 0, 0, 0], True),
])
def test_independent_omissions_must_inform_the_rate(shared, groups, has_summary):
    fit = series([0.2, 0.8, 1.2, 2.0], smax_id=groups, trim_time=1.)
    for i in (2, 3):
        # Only t = 1 survives. Repeating that reading cannot determine a rate.
        idx = [0, 1, 2, 2]
        fit.time_assoc_lst[i] = fit.time_assoc_lst[i][idx]
        fit.assoc_lst[i] = fit.assoc_lst[i][idx]
    fit.fit_one_site_association(shared_smax=shared)
    a = KineticsAnalyzer()
    a.add_fitting(fit, "sample")
    params = fit.params.copy()
    good, bad = a.calculate_leave_one_out_errors()
    assert bool(good) == has_summary
    assert bool(bad) != has_summary
    np.testing.assert_array_equal(fit.params, params)
    assert len(fit.Kd_loo) == (4 if has_summary else 2)
    assert np.isnan(fit.Kd_loo_std) != has_summary
    assert np.isnan(fit.k_off_loo_std) != has_summary
    assert fit.df_fit_loo.isna().all(axis=None) != has_summary


@pytest.mark.parametrize("extra", ["trimmed", "blank", "roundoff"])
def test_uninformative_association_omissions_keep_estimates_without_reporting_sd(extra):
    doses = {"trimmed": [0.1, 0.2], "blank": [0.0, 0.0], "roundoff": [0.3, 0.1 + 0.2]}
    groups = [0, 0, 1, 1] if extra == "roundoff" else [0, 0, 0, 0]
    fit = series([0.5, 2.0] + doses[extra], smax_id=groups, trim_time=1.0)
    if extra != "blank":
        count = 2 if extra == "trimmed" else 3
        for i in (2, 3):
            fit.time_assoc_lst[i] = fit.time_assoc_lst[i][:count]
            fit.assoc_lst[i] = fit.assoc_lst[i][:count]
    fit.fit_one_site_association(shared_smax=True, calc_loo=True)
    # Neither fully trimmed curves nor known-empty blanks supply a refit.
    expected = 0 if extra in ("trimmed", "blank") else 2
    assert len(fit.Kd_loo) == len(fit.k_off_loo) == expected
    assert np.isfinite(fit.Kd_loo).all() and np.isfinite(fit.k_off_loo).all()
    assert np.isnan([fit.Kd_loo_mean, fit.Kd_loo_std, fit.k_off_loo_mean, fit.k_off_loo_std]).all()
    assert fit.fit_results[fit.active_fit_result]["df_fit_loo"].isna().all(axis=None)


@pytest.mark.parametrize("trim,missing", [(0., np.nan), (1., np.nan), (1., np.inf)])
def test_association_loo_ignores_timestamps_without_finite_responses(trim, missing):
    fit = series([0.5, 2., 0.1, 0.2], trim_time=trim)
    for i in (2, 3):
        # Only the sample at 1 s has a finite response at positive elapsed time.
        keep = [0, 1, 2, 3] if trim else [0, 2, 3]
        fit.time_assoc_lst[i] = fit.time_assoc_lst[i][keep]
        fit.assoc_lst[i] = fit.assoc_lst[i][keep]
        fit.assoc_lst[i][-1] = missing
    fit.fit_one_site_association(shared_smax=False, calc_loo=True)
    np.testing.assert_allclose(fit.params[:2], [KD, KOFF], rtol=1e-6)
    assert fit.df_fit_loo_details.Status.tolist() == [
        "insufficient_information", "insufficient_information", "uninformative", "uninformative"]
    np.testing.assert_allclose(fit.Kd_loo, [KD, KD], rtol=1e-6)
    assert np.isnan([fit.Kd_loo_std, fit.k_off_loo_std]).all()
    analyzer = KineticsAnalyzer()
    analyzer.add_fitting(fit, "sample")
    assert analyzer.check_loo_coverage()["sample"]["flag"] == "fail"
    assert analyzer.check_loo_robustness()["sample"]["flag"] == "not_evaluated"


@pytest.mark.parametrize("delay", [0., 2.])
def test_association_loo_uses_the_modeled_origin_for_independent_samples(delay):
    fit = series([0.1, 0.3, 0.6, 1.2], association_delays=[delay] * 4)
    for i in range(4):
        # Both representations measure binding at 2 and 60 s. A missing
        # response at the recorded start still leaves the phase clock intact.
        keep = [4, 120] if delay else [0, 4, 120]
        fit.time_assoc_lst[i] = fit.time_assoc_lst[i][keep]
        fit.assoc_lst[i] = fit.assoc_lst[i][keep]
        if not delay:
            fit.assoc_lst[i][0] = np.nan
    fit.fit_one_site_association(shared_smax=False, calc_loo=True)
    assert fit.df_fit_loo_details.Status.tolist() == ["success"] * 4
    np.testing.assert_allclose(fit.Kd_loo, [KD] * 4, rtol=1e-6)
    np.testing.assert_allclose(fit.k_off_loo, [KOFF] * 4, rtol=1e-6)
    assert np.isfinite([fit.Kd_loo_std, fit.k_off_loo_std]).all()


def test_mixed_association_omissions_use_only_informative_estimates_for_sd():
    fit = series([0.5, 0.1, 1.0, 2.0], trim_time=1.0)
    fit.time_assoc_lst[1] = fit.time_assoc_lst[1][:3]
    fit.assoc_lst[1] = fit.assoc_lst[1][:3]
    rng = np.random.default_rng(12)
    for y in fit.assoc_lst:
        y += rng.normal(0.0, 0.001, len(y))
    fit.fit_one_site_association(shared_smax=False, calc_loo=True)
    for name in ("Kd", "k_off"):
        estimates = getattr(fit, name + "_loo")
        assert len(estimates) == 4
        used = np.delete(estimates, 1)
        assert getattr(fit, name + "_loo_mean") == pytest.approx(np.mean(used))
        assert getattr(fit, name + "_loo_std") == pytest.approx(np.std(used))


def test_skipped_resubmission_clears_standalone_rates():
    fitter = series([1.0])
    analyzer = KineticsAnalyzer()
    analyzer.add_fitting(fitter, "sample")
    with pytest.warns(UserWarning, match="two distinct positive concentrations"):
        analyzer.submit_kinetics_fitting(fitting_region="association")
    assert np.isfinite(fitter.k_obs[0])
    analyzer.set_prefit_qc(fast_association_min_points=70)
    with pytest.warns(UserWarning, match="kinetics fit skipped"):
        assert analyzer.submit_kinetics_fitting(fitting_region="association") == ([], [fitter])
    assert not hasattr(fitter, "k_obs")


@pytest.mark.parametrize("fixed", ["Kd", "koff"])
def test_single_concentration_with_one_fixed_parameter(fixed):
    fitter = series([1.0])
    options = {"fixed_Kd": True, "Kd_value": KD} if fixed == "Kd" else {
        "fixed_koff": True, "koff_value": KOFF}
    params, _, _ = fit_one_site_association(
        fitter.assoc_lst, fitter.time_assoc_lst, fitter.lig_conc_lst,
        [0.1, 8.0], [1e-6, 0.0], [10.0, 100.0], **options)
    np.testing.assert_allclose(params, [KOFF if fixed == "Kd" else KD, SMAX])


@pytest.mark.parametrize("shared", [False, True])
def test_loo_omits_single_dose_folds_and_preserves_full_fit(shared):
    two = series([0.5, 2.0])
    repeated = series([0.5, 0.5, 2.0])
    analyzer = KineticsAnalyzer()
    analyzer.add_fitting(two, "two")
    analyzer.add_fitting(repeated, "repeated")
    assert analyzer.submit_kinetics_fitting(
        fitting_region="association", shared_smax=shared, force=True) == ([two, repeated], [])
    assert analyzer.calculate_leave_one_out_errors() == ([repeated], [two])
    np.testing.assert_allclose(two.params[:2], [KD, KOFF])
    assert two.Kd_loo == two.k_off_loo == []
    assert np.isnan([two.Kd_loo_mean, two.Kd_loo_std, two.k_off_loo_mean, two.k_off_loo_std]).all()
    assert two.df_fit_loo.isna().all().all()
    details = two.df_fit_loo_details
    assert details["Status"].tolist() == ["insufficient_information"] * 2
    assert details["Reason"].str.contains("two distinct positive").all()
    assert np.isnan(details[two.df_fit_loo.columns].to_numpy()).all()
    assert two.fit_results["one_site_association"]["df_fit_loo"].isna().all().all()
    np.testing.assert_allclose(repeated.Kd_loo, [KD, KD])
    np.testing.assert_allclose(repeated.k_off_loo, [KOFF, KOFF])
    assert np.isfinite(repeated.Kd_loo_std)


@pytest.mark.parametrize("shared", [False, True])
def test_same_dose_sck_loo_can_bridge_a_masked_step_with_shared_capacity(shared):
    fitter = series([1.0] * 3, linked=True)
    fitter.fit_one_site_association(shared_smax=shared, calc_loo=True)
    np.testing.assert_allclose(fitter.params[:2], [KD, KOFF])
    # A shared Smax carries the information through the unscored middle
    # injection. Its own local Smax could absorb the wash decay instead.
    details = fitter.df_fit_loo_details
    assert details["Trace"].tolist() == [1, 2, 3]
    assert details["Cycle_ID"].tolist() == [1, 1, 1]
    middle = "success" if shared else "insufficient_information"
    assert details["Status"].tolist() == ["success", middle, "success"]
    np.testing.assert_allclose(details["Kd [µM]"], [KD, KD if shared else np.nan, KD])
    assert fitter.fit_results["one_site_association"]["df_fit_loo_details"].equals(details)
    np.testing.assert_allclose(fitter.Kd_loo, [KD] * (3 if shared else 2))
    np.testing.assert_allclose(fitter.k_off_loo, [KOFF] * (3 if shared else 2))


@pytest.mark.parametrize("options", [{"gap": 0.0}, {"initial_state_traces": (1,)}])
def test_cycle_id_alone_does_not_supply_a_decay_constraint(options):
    fitter = series([1.0, 1.0], linked=True, **options)
    with pytest.raises(ValueError, match="two distinct positive concentrations"):
        fitter.fit_one_site_association()


@pytest.mark.parametrize("method", ["fit_one_site_association", "fit_one_site_assoc_and_disso"])
def test_predicted_start_can_resolve_a_single_retained_association(method):
    # No wash readings survive trimming. With a common Smax the second
    # association still measures decay during the first injection's wash.
    fitter = series([0.3, 0.3], linked=True, trim_time=13.)
    getattr(fitter, method)(shared_smax=True, calc_loo=True)
    assert fitter.df_fit_loo_details.Status.tolist() == ["success", "insufficient_information"]
    np.testing.assert_allclose(fitter.Kd_loo, [KD])
    np.testing.assert_allclose(fitter.k_off_loo, [KOFF])
    assert np.isnan(fitter.Kd_loo_std) and np.isnan(fitter.k_off_loo_std)
    assert fitter.df_fit_loo.isna().all().all()


def test_predicted_start_cannot_cross_an_explicit_restart():
    fitter = series([1.0] * 3, linked=True, initial_state_traces=(2,))
    fitter.fit_one_site_association(calc_loo=True)
    assert fitter.df_fit_loo_details.Status.tolist() == ["success", "insufficient_information", "success"]
    np.testing.assert_allclose(fitter.Kd_loo, [KD, KD])
    np.testing.assert_allclose(fitter.k_off_loo, [KOFF, KOFF])


def test_masked_injection_keeps_the_wash_before_it_even_without_a_wash_after_it():
    fit = series([0.3] * 3, linked=True)
    fit.time_disso_lst[1] = fit.time_disso_lst[1][:1]
    fit.disso_lst[1] = fit.disso_lst[1][:1]
    fit.time_assoc_lst[2] -= 12.
    fit.time_disso_lst[2] -= 12.
    elapsed = fit.time_assoc_lst[2] - fit.time_assoc_lst[2][0]
    fit.assoc_lst[2] = one_site_association_analytical(elapsed, fit.assoc_lst[1][-1], SMAX, KOFF, KD, 0.3)
    wash = fit.time_disso_lst[2] - fit.time_disso_lst[2][0]
    fit.disso_lst[2] = fit.assoc_lst[2][-1] * np.exp(-KOFF * wash)
    fit.fit_one_site_association(shared_smax=True, calc_loo=True)
    assert fit.df_fit_loo_details.Status.tolist() == ["success"] * 3
    np.testing.assert_allclose(fit.Kd_loo, [KD] * 3)
    np.testing.assert_allclose(fit.k_off_loo, [KOFF] * 3)


@pytest.mark.parametrize("copies", [1, 12])
def test_fitted_start_requires_enough_information_after_terminal_omission(copies):
    def partial_cycle(n):
        fit = series([0.3] * n, linked=True, trim_time=1., initial_state_traces=(0,))
        incoming = 0.15 * SMAX
        for i, time in enumerate(fit.time_assoc_lst):
            signal = one_site_association_analytical(time - time[0], incoming, SMAX, KOFF, KD, 0.3)
            wash = fit.time_disso_lst[i]
            fit.disso_lst[i] = signal[-1] * np.exp(-KOFF * (wash - wash[0]))
            incoming = fit.disso_lst[i][-1]
            fit.assoc_lst[i] = signal
            if i < 2:
                indices = [0, 30, 120] if i == 0 else [0, 120]
                fit.time_assoc_lst[i] = np.repeat(time[indices], copies)
                fit.assoc_lst[i] = np.repeat(signal[indices], copies)
        return fit

    # Three distinct readings cannot separate Kd, koff, Smax and the
    # incoming fraction. Repeated readings do not change that constraint.
    with pytest.raises(ValueError, match="both Kd and k_off"):
        partial_cycle(2).fit_one_site_association(shared_smax=True)

    fit = partial_cycle(3)
    fit.fit_one_site_association(shared_smax=True, calc_loo=True)
    np.testing.assert_allclose(fit.params, [KD, KOFF, SMAX, 0.15], rtol=1e-6)
    assert fit.df_fit_loo_details.Status.tolist() == ["success", "success", "insufficient_information"]
    np.testing.assert_allclose(fit.Kd_loo, [KD, KD], rtol=1e-6)
    np.testing.assert_allclose(fit.k_off_loo, [KOFF, KOFF], rtol=1e-6)
    assert fit.Kd_loo_std < 1e-6


@pytest.mark.parametrize("duplicate", [False, True])
def test_unscored_local_smax_still_costs_a_constraint(duplicate):
    fitter = series([0.3] * 3, linked=True, trim_time=1.)
    for i in (1, 2):
        keep = [0, 60, 60, 120] if duplicate else [0, 60, 120]
        fitter.time_assoc_lst[i] = fitter.time_assoc_lst[i][keep]
        fitter.assoc_lst[i] = fitter.assoc_lst[i][keep]
    fitter.fit_one_site_association(shared_smax=False, calc_loo=True)
    # Omitting the first trace leaves four distinct observations for two
    # rates and three local capacities. Duplicating rows adds no information.
    assert fitter.df_fit_loo_details.Status.tolist() == ["insufficient_information"] * 2 + ["success"]
    np.testing.assert_allclose(fitter.params[:2], [KD, KOFF])
    np.testing.assert_allclose(fitter.Kd_loo, [KD])
    np.testing.assert_allclose(fitter.k_off_loo, [KOFF])
    assert fitter.df_fit_loo.isna().all().all()


@pytest.mark.parametrize("shared", [True, False])
def test_roundoff_replicates_do_not_supply_a_second_dose(shared):
    doses = [0.3, 0.1 + 0.2]
    fitter = series(doses)
    analyzer = KineticsAnalyzer()
    analyzer.add_fitting(fitter, "replicates")
    with pytest.warns(UserWarning, match="replicates: .*two distinct positive concentrations"):
        assert analyzer.submit_kinetics_fitting(
            fitting_region="association", shared_smax=shared, force=True) == ([], [fitter])
    assert fitter.params is None and analyzer.postfit_qc_results == {}
    np.testing.assert_allclose(fitter.k_obs, [0.06, 0.06])
    assert fitter.lig_conc_lst == [0.3, 0.1 + 0.2]


@pytest.mark.parametrize("shared", [True, False])
def test_roundoff_replicates_cannot_support_a_leave_one_out_refit(shared):
    fitter = series([0.1 + 0.2, 0.3, 2.0])
    fitter.fit_one_site_association(shared_smax=shared, calc_loo=True)
    np.testing.assert_allclose(fitter.params[:2], [KD, KOFF])
    np.testing.assert_allclose(fitter.Kd_loo, [KD, KD])
    np.testing.assert_allclose(fitter.k_off_loo, [KOFF, KOFF])


@pytest.mark.parametrize("scale", [1e-8, 1.0, 1e8])
def test_roundoff_tolerance_scales_with_concentration(scale):
    def fit(ratio):
        # Scale concentrations and Kd together so the two responses stay the same.
        source = series([1.0, ratio])
        return fit_one_site_association(
            source.assoc_lst, source.time_assoc_lst, [scale, ratio * scale],
            [KD * scale, KOFF, SMAX, SMAX], [0.01 * scale, 1e-6, 0.0, 0.0],
            [10 * scale, 1.0, 100.0, 100.0], shared_smax=False)

    with pytest.raises(ValueError, match="two distinct positive concentrations"):
        fit(np.nextafter(1.0, np.inf))
    params, _, _ = fit(1.1)
    np.testing.assert_allclose(params[:2], [KD * scale, KOFF])


def steady_state_with_one_retained_dose():
    fitter = series([0.1, 0.3, 1.0, 3.0, 6.0], trim_time=65.0)
    # All doses have a plateau, but only the longest injection survives the kinetic trim.
    time = np.arange(0.0, 300.5, 0.5)
    fitter.time_assoc_lst[0] = time
    signal = one_site_association_analytical(time, 0, SMAX, KOFF, KD, 0.1)
    fitter.assoc_lst[0] = signal
    wash = np.arange(0.0, 12.1, 0.5)
    fitter.time_disso_lst[0] = time[-1] + wash
    fitter.disso_lst[0] = signal[-1] * np.exp(-KOFF * wash)
    analyzer = KineticsAnalyzer()
    analyzer.add_fitting(fitter, "sample")
    fitter.fit_steady_state_one_site()
    return analyzer, fitter


@pytest.mark.parametrize("compute", [True, False])
def test_rejected_association_preserves_valid_steady_state(compute):
    analyzer, fitter = steady_state_with_one_retained_dose()
    key = fitter.active_fit_result
    table = fitter.fit_params_ss.copy()
    params = fitter.params.copy()
    for requested in (compute, not compute):
        with pytest.warns(UserWarning, match="sample: .*two distinct positive concentrations"):
            assert analyzer.submit_kinetics_fitting(
                fitting_region="association", force=True, compute_k_obs=requested) == ([], [fitter])
        assert fitter.active_fit_result == key and fitter.validate_fit_result()
        assert fitter.fit_params_ss.equals(table)
        np.testing.assert_array_equal(fitter.params, params)
        assert analyzer.get_fitting_results().empty and analyzer.postfit_qc_results == {}
        assert hasattr(fitter, "k_obs") == requested
        if requested:
            assert np.isfinite(fitter.k_obs[0])
            assert np.isnan(fitter.k_obs[1:]).all()
        assert "k_obs" not in fitter.fit_results[key]
        assert "k_obs" not in fitter.fit_result_history[key][0]
    fitter.save_fit_result("equilibrium")
    fitter.restore_fit_result("equilibrium")
    assert fitter.fit_params_ss.equals(table)
    assert not hasattr(fitter, "k_obs")


def test_rejected_association_clears_stale_steady_state_only():
    analyzer, fitter = steady_state_with_one_retained_dose()
    key = fitter.active_fit_result
    table = fitter.fit_params_ss.copy()
    fitter.lig_conc_lst[0] = 0.15
    with pytest.warns(UserWarning, match="sample: .*two distinct positive concentrations"):
        assert analyzer.submit_kinetics_fitting(
            fitting_region="association", force=True) == ([], [fitter])
    assert fitter.active_fit_result is None and fitter.fit_params_ss is None
    assert np.isfinite(fitter.k_obs[0])
    fitter.lig_conc_lst[0] = 0.1
    fitter.restore_fit_result(key)
    assert fitter.fit_params_ss.equals(table)
    assert not hasattr(fitter, "k_obs")


def _short_second_injection(samples=6, *, trim_time=1.0, groups=None):
    """Two 1 µM injections with a 12 second wash, KD = 9 µM and k_off = 0.09/s."""
    t = np.arange(601) * 0.2
    wash = np.arange(61) * 0.2
    first = one_site_association_analytical(t, 0.0, 50.0, 0.09, 9.0, 1.0)
    decay = first[-1] * np.exp(-0.09 * wash)
    second = one_site_association_analytical(t[:samples], decay[-1], 50.0, 0.09, 9.0, 1.0)
    return KineticsFitter(
        [t, 132.0 + t[:samples]], [first, second], [1.0, 1.0],
        [120.0 + wash, 132.0 + t[samples - 1] + wash], [decay, second[-1] * np.exp(-0.09 * wash)],
        cycle_id=(1, 1), cycle_transitions=(None, (0.0, 0.0)), trim_time=trim_time, smax_id=groups,
    )


def test_one_retained_sck_sample_cannot_separate_carryover_from_local_smax():
    # Previously the fit passed both QC stages with KD = 2.33 µM.
    fit = _short_second_injection()
    analyzer = KineticsAnalyzer()
    analyzer.add_fitting(fit, "sck")
    assert "kinetics_blocked" in analyzer.classify_fittings()["sck"]["flags"]
    with pytest.warns(UserWarning, match="curve 2 has fewer than 10"):
        assert analyzer.submit_kinetics_fitting(fitting_region="association") == ([], [fit])

    # Bypassing QC still requires enough observations to identify both rates.
    with pytest.warns(UserWarning, match="sck: .*SCK carryover"):
        assert analyzer.submit_kinetics_fitting(
            fitting_region="association", force=True, shared_smax=False) == ([], [fit])
    assert fit.params is None and not fit.fit_results
    assert not analyzer.postfit_qc_results
    np.testing.assert_allclose(fit.k_obs, [0.1, np.nan])

    # One point is sufficient when it uses the preceding Smax, or the
    # dissociation observations constrain the off-rate in a joint fit.
    fit.fit_one_site_association(shared_smax=True)
    np.testing.assert_allclose(fit.params, [9.0, 0.09, 50.0])
    fit.fit_one_site_assoc_and_disso(shared_smax=False)
    np.testing.assert_allclose(fit.params, [9.0, 0.09, 50.0, 50.0])


@pytest.mark.parametrize("samples,trim", [(7, 1.0), (2, 0.0), (35, 1.0)])
def test_local_sck_can_separate_carryover_with_two_retained_times(samples, trim):
    # The response at the exact injection boundary measures carryover directly.
    fit = _short_second_injection(samples, trim_time=trim)
    fit.fit_one_site_association(shared_smax=False)
    np.testing.assert_allclose(fit.params, [9.0, 0.09, 50.0, 50.0], rtol=1e-5)


@pytest.mark.parametrize("samples,trim,missing_index", [(2, 0.0, 0), (7, 1.0, -1)])
def test_missing_sck_response_cannot_supply_a_carryover_constraint(samples, trim, missing_index):
    fit = _short_second_injection(samples, trim_time=trim)
    fit.assoc_lst[1][missing_index] = np.nan
    with pytest.raises(ValueError, match="SCK carryover"):
        fit.fit_one_site_association(shared_smax=False)


def test_duplicate_times_and_separate_smax_groups_do_not_resolve_carryover():
    fit = _short_second_injection(groups=[0, 1])
    fit.time_assoc_lst[1] = np.append(fit.time_assoc_lst[1], fit.time_assoc_lst[1][-1])
    fit.assoc_lst[1] = np.append(fit.assoc_lst[1], fit.assoc_lst[1][-1])
    with pytest.raises(ValueError, match="SCK carryover"):
        fit.fit_one_site_association(shared_smax=True)


@pytest.mark.parametrize("shared,second", [(True, [0, 120]), (False, [0, 2, 120])])
def test_sck_with_one_positive_time_in_first_injection_needs_enough_later_samples(shared, second):
    fit = series([1.0, 1.0], linked=True, trim_time=1.0)
    for i, indices in enumerate(([0, 120], second)):
        fit.time_assoc_lst[i] = fit.time_assoc_lst[i][indices]
        fit.assoc_lst[i] = fit.assoc_lst[i][indices]
    with pytest.raises(ValueError, match="SCK carryover"):
        fit.fit_one_site_association(shared_smax=shared)

    # The next injection can still resolve the incoming response, its own
    # amplitude and the observed rate when its full time course is available.
    full = series([1.0, 1.0], linked=True, trim_time=1.0)
    fit.time_assoc_lst[1] = full.time_assoc_lst[1]
    fit.assoc_lst[1] = full.assoc_lst[1]
    fit.fit_one_site_association(shared_smax=shared)
    np.testing.assert_allclose(fit.params[:2], [KD, KOFF])


def test_sck_loo_skips_pair_with_only_one_retained_point_after_wash():
    fit = series([1.0] * 3, linked=True, trim_time=1.0)
    fit.time_assoc_lst[-1] = fit.time_assoc_lst[-1][:3]
    fit.assoc_lst[-1] = fit.assoc_lst[-1][:3]
    fit.fit_one_site_association(shared_smax=False, calc_loo=True)
    # Only dropping the last injection leaves a well-sampled linked pair.
    np.testing.assert_allclose(fit.params[:2], [KD, KOFF])
    np.testing.assert_allclose(fit.Kd_loo, [KD])
    np.testing.assert_allclose(fit.k_off_loo, [KOFF])
    assert fit.df_fit_loo.isna().all().all()
