"""Regression tests for asymmetric confidence intervals in steady-state surface fits."""

import numpy as np
import pytest

import pykingenie.fitter_surface as surface
import pykingenie.utils.fitting_surface as fitting
from pykingenie.fitter_surface import KineticsFitter
from pykingenie.main import KineticsAnalyzer
from pykingenie.utils.fitting_surface import (
    _ProfileDiagnostic,
    _best_steady_state_refit,
    _steady_state_asymmetric_ci95,
    _steady_state_profile_limits,
    fit_steady_state_one_site,
    fit_steady_state_two_site,
    fit_steady_state_two_site_heterogeneous_ligand,
    steady_state_one_site_asymmetric_ci95,
)
from pykingenie.utils.math import get_desired_rss, get_rss
from pykingenie.utils.signal_surface import (
    steady_state_one_site,
    steady_state_two_site,
    steady_state_two_site_cooperative,
    steady_state_two_site_heterogeneous_ligand,
)


@pytest.fixture
def titration():
    concentrations = np.geomspace(0.02, 15.0, 12)
    noise = np.random.default_rng(12).normal(0.0, 0.08, concentrations.size)
    signal = steady_state_one_site(concentrations, 5.0, 0.5) + noise
    return concentrations, signal


def fit_titration(concentrations, signal, *, smax_id=None, excluded=(), **options):
    time = np.arange(16, dtype=float)
    if smax_id is None:
        smax_id = [0] * len(signal)
    fitter = KineticsFitter(
        [time] * len(signal), [np.full_like(time, value) for value in signal],
        concentrations.tolist(), smax_id=smax_id,
    )
    fitter.steady_state_excluded = list(excluded)
    fitter.fit_steady_state(**options)
    return fitter


@pytest.mark.parametrize("scale", [1e-4, 1e-5, 1e-6])
def test_small_one_site_response_recovers_the_same_kd_and_profile(scale):
    doses = np.geomspace(.05, 10., 12)
    signal = steady_state_one_site(doses, 5., .15) + np.random.default_rng(0).normal(0, .01, len(doses))
    reference = fit_titration(doses, signal)
    small = fit_titration(doses, signal * scale)
    row = small.fit_params_ss.iloc[0]
    assert row["Kd_min95"] <= small.Kd_ss <= row["Kd_max95"]
    np.testing.assert_allclose(small.params, reference.params * [1., scale], rtol=1e-6, atol=0)
    np.testing.assert_allclose(small.signal_ss_fit[0], reference.signal_ss_fit[0] * scale, rtol=1e-6, atol=0)


@pytest.mark.parametrize("peak, scaled", [
    (0., False), (np.nextafter(.0005, 0.), True), (.0005, False),
    (np.nextafter(.0005, 1.), False), (.1, False),
])
def test_one_site_scaling_uses_strict_absolute_peak_across_groups(monkeypatch, peak, scaled):
    doses = np.array([.1, .3, 1.])
    signals = [np.array([0., .1, .2]) * peak, np.array([-1., .3, .9]) * peak]

    def check_inputs(model, x, y, p0, bounds):
        expected = np.concatenate(signals) / (peak if scaled else 1.)
        np.testing.assert_array_equal(y, expected)
        return np.asarray(p0), np.eye(len(p0))

    monkeypatch.setattr(fitting, "curve_fit", check_inputs)
    fit_steady_state_one_site(signals, [doses, doses], [.2, .1, .4], [0.] * 3, [1.] * 3)


@pytest.mark.parametrize("fixed", [False, True])
def test_small_one_site_groups_restore_amplitudes_and_covariance(titration, fixed):
    doses, signal = titration
    start = int(fixed)
    signals = [signal, 2. * signal]

    def solve(scale):
        return fit_steady_state_one_site(
            [s * scale for s in signals], [doses, doses], [.4, 4. * scale, 8. * scale][start:],
            [.01, scale, scale][start:], [10., 20. * scale, 20. * scale][start:],
            fixed_Kd=fixed, Kd_value=.5,
        )

    scale = 1e-6
    units = np.array([1., scale, scale])[start:]
    reference, cov, predictions = solve(1.)
    small, small_cov, small_predictions = solve(scale)
    np.testing.assert_allclose(small / units, reference, rtol=1e-6)
    np.testing.assert_allclose(small_cov / np.outer(units, units), cov, rtol=1e-5, atol=1e-12)
    np.testing.assert_allclose(np.array(small_predictions) / scale, predictions, rtol=1e-6)


@pytest.mark.parametrize("scale", [1.0, 1e-4], ids=["well-resolved", "low-kd"])
def test_steady_state_kd_limits_scale_with_concentration(titration, scale):
    concentrations, signal = titration
    fitter = fit_titration(concentrations * scale, signal)

    # Reference crossings of the profile RSS with Smax fitted within its bounds.
    row = fitter.fit_params_ss.iloc[0]
    expected = np.array([0.4569949173, 0.5535645939]) * scale
    np.testing.assert_allclose([row["Kd_min95"], row["Kd_max95"]], expected, rtol=1e-5)


@pytest.mark.parametrize("use_fit_bounds", [True, False], ids=["fit-bounds", "legacy-call"])
def test_steady_state_kd_profile_references_fit_with_relaxed_smax(titration, use_fit_bounds):
    concentrations, signal = titration
    lower, upper = [1e-4, 0.5], [100.0, 5.0]
    fit, _, _ = fit_steady_state_one_site(
        [signal], [concentrations], [0.5, 4.8], lower, upper,
    )

    bounds = {"kd_bounds": (lower[0], upper[0])} if use_fit_bounds else {}
    limits = steady_state_one_site_asymmetric_ci95(
        fit[0], [signal], [concentrations], fit[1:],
        lower[1:], upper[1:], **bounds,
    )

    # Widening the Smax bound gives the same optimum and profile as the
    # well-resolved titration and changes the full-fit RSS used by the F-test.
    np.testing.assert_allclose(limits, [0.4569949173, 0.5535645939], rtol=1e-5)


def test_steady_state_kd_profile_stops_at_upper_fit_bound(titration):
    concentrations, signal = titration
    lower, upper = [1e-4, 0.5], [0.52, 10.0]
    fit, _, [prediction] = fit_steady_state_one_site(
        [signal], [concentrations], [0.5, 4.8], lower, upper,
    )
    target = get_desired_rss(signal, prediction, signal.size, len(fit))

    low_kd, high_kd = steady_state_one_site_asymmetric_ci95(
        fit[0], [signal], [concentrations], fit[1:],
        lower[1:], upper[1:], target, kd_bounds=(lower[0], upper[0]),
    )

    assert low_kd == pytest.approx(0.4569949173, rel=1e-5)
    assert np.isnan(high_kd)


def test_steady_state_saturation_has_no_lower_crossing():
    concentrations = np.geomspace(1.0, 30.0, 10)
    noise = np.random.default_rng(6).normal(0.0, 0.07, concentrations.size)
    signal = steady_state_one_site(concentrations, 5.0, 0.012) + noise

    fitter = fit_titration(concentrations, signal)
    row = fitter.fit_params_ss.iloc[0]

    assert np.isnan(row["Kd_min95"])
    assert row["Kd_max95"] == pytest.approx(0.0589685904, rel=1e-5)
    details = fitter.df_fit_ci95_details.iloc[0]
    assert details["Parameter"] == "Kd [µM]"
    assert details["Lower status"] == "target_not_reached"
    assert details["Upper status"] == "resolved"
    assert np.isnan(details["95% CI lower"])
    assert details["95% CI upper"] == row["Kd_max95"]
    assert details["Bound factors"] == (5,)


def test_steady_state_blank_preserves_positive_kd_bound_and_profile(titration):
    concentrations, signal = titration
    fitter = fit_titration(np.r_[0.0, concentrations], np.r_[0.0, signal])

    row = fitter.fit_params_ss.iloc[0]
    assert fitter.low_bounds[0] == pytest.approx(concentrations.min() / 1e3)
    assert fitter.signal_ss_fit[0][0] == 0
    assert 0 < row["Kd_min95"] < row["Kd [µM]"] < row["Kd_max95"]


def test_explicit_zero_kd_bound_still_allows_a_positive_profile(titration):
    concentrations, signal = titration
    fit = fit_titration(np.r_[0.0, concentrations], np.r_[0.0, signal])
    lower, upper = steady_state_one_site_asymmetric_ci95(
        fit.Kd_ss, fit.signal_ss, fit.lig_conc_lst_per_id, fit.params[1:],
        fit.low_bounds[1:], fit.high_bounds[1:], kd_bounds=(0., fit.high_bounds[0]))
    assert 0 < lower < fit.Kd_ss < upper


def two_group_titration(signal_model, amplitudes, shape, *, scale=1.0, excluded=(), **options):
    concentrations = np.geomspace(0.008, 90.0, 30) * scale
    rng = np.random.default_rng(92)
    signals = [
        signal_model(concentrations, *group, *shape) + rng.normal(0, 0.026, concentrations.size)
        for group in amplitudes
    ]
    return fit_titration(
        np.tile(concentrations, 2), np.concatenate(signals),
        smax_id=np.repeat([0, 1], concentrations.size).tolist(), excluded=excluded, **options,
    )


def assert_shared_interval(fitter, name, expected):
    interval = fitter.fit_params_ss[[f"{name}_min95", f"{name}_max95"]].to_numpy()
    np.testing.assert_allclose(interval, [expected] * len(interval), rtol=1e-4)
    details = fitter.df_fit_ci95_details.set_index("Parameter")
    assert details.index.is_unique
    label = f"{name} [µM]" if name.startswith("Kd") else name
    assert details.loc[label, ["Lower status", "Upper status"]].tolist() == ["resolved"] * 2
    np.testing.assert_array_equal(details.loc[label, ["95% CI lower", "95% CI upper"]], interval[0])


def test_two_site_noncooperative_profiles_kd():
    fitter = two_group_titration(
        steady_state_two_site, [(3.7, 7.2), (7.5, 10.2)], [0.48], model="two_site",
    )

    assert_shared_interval(fitter, "Kd", [0.46360028, 0.50252707])
    assert "sigma_min95" not in fitter.fit_params_ss


@pytest.mark.parametrize("scale", [1., 1e-4], ids=["regular-kd", "low-kd"])
def test_two_site_cooperative_profiles_kd_and_sigma(scale):
    fitter = two_group_titration(
        steady_state_two_site_cooperative, [(3.7, 7.2), (7.5, 10.2)], [0.48 * scale, 0.24],
        scale=scale, model="two_site", fit_sigma=True,
    )

    assert_shared_interval(fitter, "Kd", np.array([0.47164368, 0.49834051]) * scale)
    assert_shared_interval(fitter, "sigma", [0.22604417, 0.24893520])


def test_cooperative_profiles_relax_nuisance_sigma_but_keep_its_own_profile_bounds():
    fitter = two_group_titration(
        steady_state_two_site_cooperative, [(3.7, 7.2), (7.5, 10.2)], [0.48, 0.24],
        model="two_site", fit_sigma=True,
    )
    lower, upper = fitter.low_bounds.copy(), fitter.high_bounds.copy()
    lower[1], upper[1] = 0.236, 0.239

    intervals = _steady_state_asymmetric_ci95(
        fit_steady_state_two_site, fitter.signal_ss, fitter.lig_conc_lst_per_id,
        fitter.params, lower, upper, ("Kd", "sigma"), amplitude_start=2, fit_sigma=True,
    )

    np.testing.assert_allclose([intervals["Kd_min95"], intervals["Kd_max95"]],
                               [0.47164368, 0.49834051], rtol=1e-4)
    assert np.isnan(intervals["sigma_min95"]) and np.isnan(intervals["sigma_max95"])
    assert (lower[1], upper[1]) == (0.236, 0.239)


@pytest.mark.parametrize(
    "excluded,expected_kd1,expected_kd2",
    [
        ((), [0.07765035, 0.08387217], [6.75261321, 7.30491964]),
        ((4,), [0.07730169, 0.08357885], [6.74159204, 7.29210740]),
    ],
)
def test_heterogeneous_ligand_profiles_kds_and_fraction(excluded, expected_kd1, expected_kd2):
    fitter = two_group_titration(
        steady_state_two_site_heterogeneous_ligand, [(5.8,), (7.2,)], [0.08, 7.0, 0.4],
        excluded=excluded, model="two_site_heterogeneous_ligand",
    )

    assert fitter.df_fit_ci95_details["Parameter"].tolist() == ["Kd1 [µM]", "Kd2 [µM]", "fraction_site1"]
    assert_shared_interval(fitter, "Kd1", expected_kd1)
    assert_shared_interval(fitter, "Kd2", expected_kd2)
    if excluded:
        assert np.isnan(fitter.signal_ss_fit[0][excluded[0] - 1])

    limits = fitter.fit_params_ss[["fraction_site1_min95", "fraction_site1_max95"]].to_numpy()
    np.testing.assert_array_equal(limits[0], limits[1])
    assert fitter.low_bounds[2] <= limits[0, 0] < fitter.fraction_site1_ss < limits[0, 1] <= fitter.high_bounds[2]

    kept = [np.isfinite(prediction) for prediction in fitter.signal_ss_fit]
    signal = [np.asarray(response)[mask] for response, mask in zip(fitter.signal_ss, kept)]
    concentrations = [np.asarray(values)[mask] for values, mask in zip(fitter.lig_conc_lst_per_id, kept)]
    observed = np.concatenate(signal)
    lower, upper = fitter.low_bounds / 5, fitter.high_bounds * 5
    lower[2], upper[2] = fitter.low_bounds[2], fitter.high_bounds[2]
    best, _, fitted = fit_steady_state_two_site_heterogeneous_ligand(
        signal, concentrations, fitter.params, lower, upper,
    )
    target = get_desired_rss(observed, np.concatenate(fitted), observed.size, len(best))
    free = np.arange(len(best)) != 2
    for fraction in limits[0]:
        _, _, fitted = fit_steady_state_two_site_heterogeneous_ligand(
            signal, concentrations, best[free], lower[free], upper[free],
            fixed_fraction_site1=True, fraction_site1_value=fraction,
        )
        assert get_rss(observed, np.concatenate(fitted)) == pytest.approx(target, rel=1e-6)


def test_heterogeneous_steady_state_profiles_keep_the_higher_affinity_site_first(monkeypatch):
    concentrations = np.geomspace(0.02, 15.0, 14)
    signal = steady_state_two_site_heterogeneous_ligand(concentrations, 5.8, 0.25, 1.0, 0.25)
    signal += np.random.default_rng(2).normal(0, 0.05, concentrations.size)

    profile_names = ("Kd1", "Kd2", "fraction_site1")
    seen_profiles = set()
    original = surface.fit_steady_state_two_site_heterogeneous_ligand

    def record_refit(*args, **kwargs):
        assert kwargs["order_kd"] is True
        params, covariance, predictions = original(*args, **kwargs)
        completed = params
        for index, name in enumerate(profile_names):
            if kwargs.get(f"fixed_{name}"):
                seen_profiles.add(name)
                completed = np.insert(completed, index, kwargs[f"{name}_value"])
        assert completed[0] <= completed[1]
        return params, covariance, predictions

    monkeypatch.setattr(surface, "fit_steady_state_two_site_heterogeneous_ligand", record_refit)
    fitter = fit_titration(concentrations, signal, model="two_site_heterogeneous_ligand")
    row = fitter.fit_params_ss.iloc[0]

    assert seen_profiles == set(profile_names)
    assert row["Kd1 [µM]"] < row["Kd2 [µM]"]
    # The unordered profile once accepted a lower-RSS fit on the swapped branch
    # and consequently found no lower Kd2 crossing.
    assert row["Kd2_min95"] == pytest.approx(0.682312, rel=0.003)
    assert row["Kd2_min95"] < row["Kd2 [µM]"]
    assert np.isnan(row["Kd2_max95"])
    # A second ordered solution with very weak site 2 binding allows smaller
    # fractions than the local crossing at 0.01352.
    assert row["fraction_site1_min95"] == pytest.approx(0.00468556, rel=0.003)


@pytest.mark.parametrize("factored", [True, False], ids=["factored", "per-site"])
def test_heterogeneous_fraction_profile_follows_lower_rss_minimum(factored):
    c = np.geomspace(0.02, 15.0, 14)
    if factored:
        signal = 5.8 * (0.25 * c / (c + 0.25) + 0.75 * c / (c + 1.0))
    else:
        signal = steady_state_two_site_heterogeneous_ligand(c, 5.8, 0.25, 1.0, 0.25)
    signal += np.random.default_rng(40).normal(0, 0.05, c.size)

    fitter = fit_titration(c, signal, model="two_site_heterogeneous_ligand")
    row = fitter.fit_params_ss.iloc[0]

    # Equivalent arithmetic used to switch between two ordered minima near
    # fraction 0.747. Profiling both Kds with Rmax solved analytically gives
    # the crossing below, with Kd1 ~ 0.642 and Kd2 ~ 6.30.
    assert row["fraction_site1"] == pytest.approx(0.55254, abs=1e-4)
    assert row["fraction_site1_max95"] == pytest.approx(0.93802229, abs=1e-5)


@pytest.mark.parametrize("scale", [1.0, 1e-14])
def test_steady_state_profile_rejects_a_jump_over_the_rss_target(scale):
    def profile_at(value):
        # Only the lower side crosses the threshold continuously.
        return scale * ((value - 1.0) ** 2 + (value >= 1.25)), False

    (lower, upper), blocked = _steady_state_profile_limits(profile_at, 1.0, (0.25, 4.0), 0.25 * scale)

    assert lower == pytest.approx(0.5)
    assert np.isnan(upper)
    assert not blocked


@pytest.mark.parametrize("scale", [1.0, 1e-4])
def test_weak_second_site_reaches_same_bound_for_equivalent_signals(scale):
    c = np.geomspace(0.02, 15.0, 14)
    noise = np.random.default_rng(14).normal(0, 0.05, c.size)
    signals = (
        5.8 * (0.25 * c / (c + 0.25) + 0.75 * c / (c + 1.0)),
        steady_state_two_site_heterogeneous_ligand(c, 5.8, 0.25, 1.0, 0.25),
    )

    for signal in signals:
        fitter = fit_titration(c, scale * (signal + noise), model="two_site_heterogeneous_ligand")
        row = fitter.fit_params_ss.iloc[0]
        # The three retries widen Kd1, Kd2 and finally Rmax. The RSS still
        # decreases up to the last Kd2 ceiling, so this is a bound hit.
        assert fitter.high_bounds[1] == pytest.approx(150_000.0)
        assert row["Kd2 [µM]"] == pytest.approx(fitter.high_bounds[1], rel=1e-5)
        assert np.isnan(row["Kd2_max95"])
        assert row["fraction_site1_min95"] == pytest.approx(0.000159811, rel=0.001)

        analyzer = KineticsAnalyzer()
        analyzer.add_fitting(fitter, "weak")
        qc = analyzer.check_parameter_bounds(kind="steady_state")["weak"]
        assert qc["flag"] == "fail"
        assert analyzer.classify_steady_state_fits()["weak"]["flag"] == "fail"
        assert qc["parameters"].set_index("Parameter").loc["Kd2 [µM]", "Near bound"] == "upper"


def test_weak_second_site_can_have_an_interior_optimum_beyond_the_highest_dose():
    c = np.geomspace(0.02, 15.0, 14)
    signal = steady_state_two_site_heterogeneous_ligand(c, 5.8, 0.25, 1.0, 0.25)
    signal += np.random.default_rng(8).normal(0, 0.05, c.size)
    fitter = fit_titration(c, signal, model="two_site_heterogeneous_ligand")

    # Independently minimizing over the two Kds with both site amplitudes
    # solved linearly gives an interior minimum even though Kd2 >> max(c).
    assert fitter.Kd2_ss == pytest.approx(287.835, rel=0.001)
    assert fitter.high_bounds[1] == pytest.approx(15_000.0)


def test_steady_state_refit_keeps_the_lowest_finite_rss_across_starts():
    def fit_model(*, initial_parameters, **kwargs):
        if initial_parameters[0] == 0:
            raise RuntimeError("This start failed")
        return initial_parameters, None, [initial_parameters]

    observed = np.array([1.0])
    failed = [[0.0], [np.nan]]
    rss, fitted = _best_steady_state_refit(fit_model, observed, [[3.0], *failed, [1.5], [2.0]], [0], [5])
    assert rss == pytest.approx(0.25)
    np.testing.assert_array_equal(fitted, [1.5])
    with pytest.raises(ValueError, match="finite RSS"):
        _best_steady_state_refit(fit_model, observed, failed, [0], [5])


@pytest.mark.parametrize(
    "rss_target",
    [None, 0.0, np.nan, 0.01],
    ids=["no-residual-degrees-of-freedom", "zero-target", "nonfinite-target", "best-rss-above-target"],
)
def test_one_site_profile_without_a_valid_rss_reference_has_no_limits(rss_target):
    limits = steady_state_one_site_asymmetric_ci95(
        0.5, [[1.5, 2.0]], [[0.25, 1.0]], [3.3], [0.5], [10.0], rss_target,
        kd_bounds=(0.1, 10.0),
    )

    assert np.isnan(limits).all()


def test_one_site_profile_rejects_kd_bounds_excluding_the_estimate(titration):
    concentrations, signal = titration

    with pytest.raises(ValueError, match="contain the positive estimate"):
        steady_state_one_site_asymmetric_ci95(
            0.5, [signal], [concentrations], [5.0], [0.5], [10.0],
            kd_bounds=(0.6, 10.0),
        )


def test_one_site_profile_zero_concentration_group_has_constant_rss(titration):
    concentrations, signal = titration
    fit, _, [prediction] = fit_steady_state_one_site(
        [signal], [concentrations], [0.5, 5.0], [0.01, 0.5], [10.0, 10.0],
    )
    target = get_desired_rss(signal, prediction, signal.size, len(fit))
    expected = steady_state_one_site_asymmetric_ci95(
        fit[0], [signal], [concentrations], fit[1:], [0.5], [10.0], target, kd_bounds=(0.01, 10.0),
    )

    # The model predicts zero throughout this group, regardless of Kd or Smax.
    blank_signal = np.array([0.02, -0.03, 0.04])
    limits = steady_state_one_site_asymmetric_ci95(
        fit[0], [signal, blank_signal], [concentrations, np.zeros_like(blank_signal)],
        [fit[1], 1.0], [0.5, 0.1], [10.0, 10.0], target + np.dot(blank_signal, blank_signal),
        kd_bounds=(0.01, 10.0),
    )

    assert np.isfinite(expected).all()
    np.testing.assert_allclose(limits, expected, rtol=1e-9)


@pytest.mark.parametrize("failure", ["exception", "nonfinite"])
def test_failed_constrained_refit_preserves_the_other_profile_limit(failure):
    def profile_at(kd):
        if kd > 1.0:
            if failure == "nonfinite":
                return np.nan, False
            raise RuntimeError("Constrained refit did not converge")
        return (kd - 1.0) ** 2, False

    diagnostic = _ProfileDiagnostic()
    (lower, upper), amplitude_blocked = _steady_state_profile_limits(
        profile_at, 1.0, (0.25, 4.0), 0.25, diagnostic=diagnostic,
    )

    assert diagnostic.status == ["resolved", "optimization_failed"]
    assert diagnostic.reason[0] is None and diagnostic.reason[1]
    assert lower == pytest.approx(0.5)
    assert np.isnan(upper)
    assert not amplitude_blocked


def test_failed_widened_bounds_refit_has_no_interval(titration):
    concentrations, signal = titration

    def fit_model(**kwargs):
        raise RuntimeError("Reference refit did not converge")

    diagnostics = {}
    intervals = _steady_state_asymmetric_ci95(
        fit_model, [signal], [concentrations], [0.5, 5.0], [0.01, 0.5], [10.0, 10.0], ("Kd",),
        amplitude_start=1, diagnostics=diagnostics,
    )
    assert diagnostics["Kd"].status == ["optimization_failed"] * 2
    assert diagnostics["Kd"].reason == ["Reference refit did not converge"] * 2

    assert np.isnan(intervals["Kd_min95"])
    assert np.isnan(intervals["Kd_max95"])


@pytest.mark.parametrize(
    "target, expected, blocked",
    [
        (0.25, [0.75, 1.5], False),
        (1.0, [0.5, np.nan], True),
        (2.25, [0.25, np.nan], True),
    ],
    ids=["crossing-before-bound", "bound-at-crossing", "bound-before-threshold"],
)
def test_profile_compares_threshold_crossing_with_amplitude_bound(target, expected, blocked):
    def profile_at(kd):
        step = (kd - 1.0) * (2 if kd < 1.0 else 1)
        return step ** 2, kd >= 1.75

    limits, amplitude_blocked = _steady_state_profile_limits(profile_at, 1.0, (0.1, 4.0), target)

    np.testing.assert_allclose(limits, expected, equal_nan=True)
    assert amplitude_blocked == blocked


@pytest.mark.parametrize("smax_upper", [0.99, 1.01], ids=["bound-at-reference", "bound-during-profile"])
def test_one_site_profile_widens_binding_smax_bounds(titration, smax_upper):
    concentrations, signal = titration

    diagnostics = {}
    limits = steady_state_one_site_asymmetric_ci95(
        0.5, [signal], [concentrations], [0.9], [0.1], [smax_upper], kd_bounds=(0.01, 10.0),
        diagnostics=diagnostics,
    )
    assert diagnostics["Kd"].factors == [5, 50]
    assert diagnostics["Kd"].status == ["resolved"] * 2

    # After widening again, the reference and both crossings are interior.
    np.testing.assert_allclose(limits, [0.4569949173, 0.5535645939], rtol=1e-5)


def test_one_site_profile_has_no_limits_if_reference_stays_at_smax_bound(titration):
    concentrations, signal = titration

    limits = steady_state_one_site_asymmetric_ci95(
        0.5, [signal], [concentrations], [0.001], [0.0001], [0.002], kd_bounds=(0.01, 10.0),
    )

    assert np.isnan(limits).all()


def test_two_site_profile_widens_binding_rmax_bounds():
    fitter = two_group_titration(
        steady_state_two_site, [(3.7, 7.2), (7.5, 10.2)], [0.48], model="two_site",
    )
    lower, upper = fitter.low_bounds.copy(), fitter.high_bounds.copy()
    upper[1] = 0.75
    fit, _, _ = fit_steady_state_two_site(
        fitter.signal_ss, fitter.lig_conc_lst_per_id, np.clip(fitter.params, lower, upper), lower, upper,
    )

    intervals = _steady_state_asymmetric_ci95(
        fit_steady_state_two_site, fitter.signal_ss, fitter.lig_conc_lst_per_id,
        fit, lower, upper, ("Kd",), amplitude_start=1,
    )

    np.testing.assert_allclose([intervals["Kd_min95"], intervals["Kd_max95"]],
                               [0.46360028, 0.50252707], rtol=1e-4)


def test_response_bound_expansion_stops_after_three_attempts(titration):
    concentrations, signal = titration
    tried_bounds = []

    def fit_model(*, initial_parameters, low_bounds, high_bounds, **kwargs):
        assert (low_bounds[0], high_bounds[0]) == (0.01, 10.0)
        tried_bounds.append((low_bounds[1], high_bounds[1]))
        # This reference fit remains at the amplitude ceiling every time.
        return np.array([initial_parameters[0], high_bounds[1]]), None, [np.zeros_like(signal)]

    intervals = _steady_state_asymmetric_ci95(
        fit_model, [signal], [concentrations], [0.5, 5.0], [0.01, 1.0], [10.0, 10.0], ("Kd",),
        amplitude_start=1,
    )

    np.testing.assert_allclose(tried_bounds, [(0.2, 50), (0.02, 500), (0.001, 10000)])
    assert np.isnan(intervals["Kd_min95"]) and np.isnan(intervals["Kd_max95"])
