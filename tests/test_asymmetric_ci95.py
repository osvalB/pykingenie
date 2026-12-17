# This code is AI generated.
"""
Asymmetric 95% kinetic confidence limits use a root search over refitted RSS.
Each limit is where the RSS with the parameter fixed reaches the desired RSS.
"""
import numpy as np
import pytest

import pykingenie.utils.fitting_surface as fitting_surface
from pykingenie import KineticsAnalyzer, KineticsFitter
from pykingenie.utils.fitting_surface import (
    _KD_CI_FACTORS,
    _asymmetric_ci95_limits,
    _kinetic_bound_touched,
    _kinetic_ci95,
    _profile_kinetic_ci95,
    fit_one_site_assoc_and_disso,
    fit_one_site_association,
    fit_one_site_dissociation,
    fit_two_site_assoc_and_disso,
    one_site_assoc_and_disso_asymmetric_ci95,
    one_site_assoc_and_disso_asymmetric_ci95_koff,
)
from pykingenie.utils.math import get_desired_rss, get_rss
from pykingenie.utils.signal_surface import (
    one_site_association_analytical,
    one_site_dissociation_analytical,
    solve_two_site_association,
    solve_two_site_cooperative_association,
    solve_two_site_cooperative_dissociation,
    solve_two_site_dissociation,
)

ESTIMATE = 2.0
FACTORS = [1.1, 1.5, 2, 5, 10, 25, 50, 100]


def _profile(rss_at_estimate=0.0):
    """Build a synthetic RSS profile and record its refits.

    Parameters
    ----------
    rss_at_estimate : float, optional
        Baseline RSS at ``ESTIMATE``. Defaults to zero.

    Returns
    -------
    fit_fixed : callable
        Refit callback with an RSS that increases quadratically with log
        distance from the estimate.
    calls : list of tuple
        Live log of each trial value and its starting parameters.
    """
    calls = []

    def fit_fixed(value, start):
        """Evaluate the synthetic profile and record the optimizer start.

        Parameters
        ----------
        value : float
            Positive trial value of the profiled parameter.
        start : array_like
            Initial nuisance parameters to copy into the call log.

        Returns
        -------
        rss : float
            Baseline RSS plus the squared log ratio of the trial to the estimate.
        parameters : array_like
            One-element list with the current trial value as a synthetic refit.
        """
        calls.append((value, list(start)))
        return rss_at_estimate + np.log(value / ESTIMATE) ** 2, [value]

    return fit_fixed, calls


def test_limits_where_the_profile_crosses_the_target():
    fit_fixed, _ = _profile()
    lower, upper = _asymmetric_ci95_limits(fit_fixed, ESTIMATE, np.log(3.0) ** 2, [0.0], FACTORS)
    assert upper == pytest.approx(3 * ESTIMATE, rel=1e-8)
    assert lower == pytest.approx(ESTIMATE / 3, rel=1e-8)


def test_each_refit_starts_from_the_nearest_value_tried():
    fit_fixed, calls = _profile()
    _asymmetric_ci95_limits(fit_fixed, ESTIMATE, np.log(3.0) ** 2, [0.0], FACTORS)

    assert calls[0][1] == [0.0]  # the first refit starts from the initial parameters
    for i, (value, start) in enumerate(calls[1:], start=1):
        tried = [v for v, _ in calls[:i]]
        nearest = min(tried, key=lambda v: abs(np.log(v / value)))
        assert start == [nearest]


def test_limits_beyond_the_test_factors_use_the_wide_search():
    """The RSS stays below the target up to 100 times the estimate: the limits, at 1000
    times and 1/1000 of it, are searched between 100 and 10,000 times (and inverse)."""
    fit_fixed, _ = _profile()
    lower, upper = _asymmetric_ci95_limits(fit_fixed, ESTIMATE, np.log(1000.0) ** 2, [0.0], FACTORS)
    assert upper == pytest.approx(1000 * ESTIMATE, rel=1e-4)
    assert lower == pytest.approx(ESTIMATE / 1000, rel=1e-4)


def test_flat_profile_returns_nan_for_both_limits():
    """Check that an RSS below the threshold everywhere leaves both limits unresolved.
    """
    def fit_fixed(value, start):
        """Return a constant RSS for any trial.

        Parameters
        ----------
        value : float
            Trial value. Ignored by the flat profile.
        start : array_like
            Initial nuisance parameters.

        Returns
        -------
        rss : float
            Constant RSS of one.
        parameters : array_like
            Original nuisance parameters.
        """
        return 1.0, start

    assert np.isnan(_asymmetric_ci95_limits(fit_fixed, ESTIMATE, 2.0, [], FACTORS)).all()


def test_missing_crossing_at_zero_bound_preserves_the_other_limit():
    """Check that a flat lower profile never evaluates zero and leaves the upper crossing usable.
    """
    def fit_fixed(value, start):
        """Evaluate a profile that rises only above the estimate.

        Parameters
        ----------
        value : float
            Strictly positive trial value.
        start : array_like
            Initial nuisance parameters.

        Returns
        -------
        rss : float
            One below or at the estimate, rising with squared log distance above it.
        parameters : array_like
            Original nuisance parameters.
        """
        assert value > 0
        return 1.0 + max(0, np.log(value / ESTIMATE)) ** 2, start

    lower, upper = _asymmetric_ci95_limits(
        fit_fixed, ESTIMATE, 1.0 + np.log(3.0) ** 2, [], FACTORS, bounds=(0.0, 10 * ESTIMATE),
    )
    assert np.isnan(lower)
    assert upper == pytest.approx(3 * ESTIMATE)


@pytest.mark.parametrize(("estimate", "target", "bounds"), [
    (0.0, 1.0, None),
    (ESTIMATE, np.nan, None),
    (ESTIMATE, 1.0, (1.5 * ESTIMATE, 10 * ESTIMATE)),
], ids=["zero-estimate", "nonfinite-target", "estimate-outside-bounds"])
def test_invalid_profile_arguments_return_nan_without_refitting(estimate, target, bounds):
    """Check that invalid search inputs yield two NaN limits without refitting.

    Parameters
    ----------
    estimate : float
        Candidate fitted value for the profiled parameter.
    target : float
        Candidate RSS threshold.
    bounds : tuple of float or None
        Candidate lower and upper search bounds, or None for the defaults.
    """
    fit_fixed, calls = _profile()

    limits = _asymmetric_ci95_limits(fit_fixed, estimate, target, [], FACTORS, bounds=bounds)

    assert np.isnan(limits).all()
    assert calls == []


def test_crossing_beyond_a_fit_bound_is_unresolved():
    """Check that the search stops at the upper fit bound when the crossing lies beyond it.
    """
    fit_fixed, calls = _profile()
    lower, upper = _asymmetric_ci95_limits(
        fit_fixed, ESTIMATE, np.log(3.0) ** 2, [0.0], FACTORS, bounds=(0.1, 4.0),
    )
    assert lower == pytest.approx(ESTIMATE / 3)
    assert np.isnan(upper)
    assert max(value for value, _ in calls) == 4.0


def test_estimate_at_lower_fit_bound_has_only_an_upper_limit():
    """Check that a fit at the lower bound has no lower interval endpoint.
    """
    fit_fixed, calls = _profile()

    lower, upper = _asymmetric_ci95_limits(
        fit_fixed, ESTIMATE, np.log(3.0) ** 2, [0.0], FACTORS, bounds=(ESTIMATE, 10 * ESTIMATE),
    )

    assert np.isnan(lower)
    assert upper == pytest.approx(3 * ESTIMATE)
    assert all(value > ESTIMATE for value, _ in calls[1:])


def test_reference_above_target_does_not_bracket_a_crossing():
    """Check that a reference RSS above the threshold leaves both endpoints unresolved.
    """
    fit_fixed, _ = _profile(rss_at_estimate=1.0)
    assert np.isnan(_asymmetric_ci95_limits(fit_fixed, ESTIMATE, 0.5, [0.0], FACTORS)).all()


def test_nonfinite_reference_rss_returns_nan_for_both_limits():
    """Check that a nonfinite reference RSS stops the search after the first refit.
    """
    fit_fixed, calls = _profile(rss_at_estimate=np.nan)

    limits = _asymmetric_ci95_limits(fit_fixed, ESTIMATE, 1.0, [0.0], FACTORS)

    assert np.isnan(limits).all()
    assert calls == [(ESTIMATE, [0.0])]


def test_failed_refit_on_one_side_preserves_the_other_limit():
    """Check that a failed lower refit still allows the upper crossing to be found.
    """
    def fit_fixed(value, start):
        """Simulate a refit failure on the lower side of the estimate.

        Parameters
        ----------
        value : float
            Trial value at or above the estimate for a successful refit.
        start : array_like
            Initial nuisance parameters.

        Returns
        -------
        rss : float
            Squared log distance from the estimate.
        parameters : array_like
            Original nuisance parameters.

        Raises
        ------
        RuntimeError
            If the trial is below the estimate.
        """
        if value < ESTIMATE:
            raise RuntimeError("Lower-side refit failed to converge")
        return np.log(value / ESTIMATE) ** 2, start

    lower, upper = _asymmetric_ci95_limits(
        fit_fixed, ESTIMATE, np.log(3.0) ** 2, [0.0], FACTORS,
    )

    assert np.isnan(lower)
    assert upper == pytest.approx(3 * ESTIMATE)


@pytest.mark.parametrize(("bounds", "estimate", "half_width", "linear"), [
    ((0.4, 1.6), 1.0, 0.598, False),
    ((0.4, 1.6), 1.0, 0.599998, False),
    ((-1.6, -0.4), -1.0, 0.599998, True),
    ((0.0, 4e-8), 2e-8, 2e-8 - 2e-12, False),
], ids=["log-scale", "just-outside-tolerance", "linear-negative-bounds", "zero-lower-bound"])
def test_kinetic_profile_brackets_crossings_just_inside_bounds(bounds, estimate, half_width, linear):
    trials = []

    def fit_fixed(value, start):
        assert not _kinetic_bound_touched(value, *bounds)
        trials.append(value)
        return ((value - estimate) / half_width) ** 2, start

    limits, retry = _profile_kinetic_ci95(
        fit_fixed, estimate, 1.0, [1.0], _KD_CI_FACTORS,
        bounds=bounds, best_rss=0.0, at_bound=lambda value, fitted: False, linear=linear,
    )

    expected = (estimate - half_width, estimate + half_width)
    assert limits == pytest.approx(expected, rel=1e-8, abs=1e-20)
    assert min(trials) < expected[0] and max(trials) > expected[1]
    assert not retry


@pytest.mark.parametrize("crossing", [1.6 - 5e-7, 1.61], ids=["within-tolerance", "beyond-bound"])
def test_kinetic_profile_remains_unresolved_without_an_interior_crossing(crossing):
    bounds = (0.2, 1.6)

    def fit_fixed(value, start):
        assert not _kinetic_bound_touched(value, *bounds)
        return (value - 1.0) ** 2, start

    limits, retry = _profile_kinetic_ci95(
        fit_fixed, 1.0, (crossing - 1.0) ** 2, [1.0], _KD_CI_FACTORS,
        bounds=bounds, best_rss=0.0, at_bound=lambda value, fitted: False,
    )

    assert np.isnan(limits).all()
    assert not retry


@pytest.mark.parametrize(("target_factor", "expected_hit"), [
    (1.8, False),
    (3.0, False),
    (4.5, True),
    (7.0, True),
], ids=["clean-bracket", "bound-past-crossing", "bound-at-bracket", "bound-before-crossing"])
def test_profile_requires_an_interior_crossing_before_the_nuisance_bound(target_factor, expected_hit):
    def fit_fixed(value, start):
        assert not start[0]  # A blocked trial must never seed a new fit.
        return np.log(value / ESTIMATE) ** 2, [value >= 4 * ESTIMATE]

    limits, hit = _profile_kinetic_ci95(
        fit_fixed, ESTIMATE, np.log(target_factor) ** 2, [False], FACTORS,
        at_bound=lambda value, fitted: fitted[0],
    )
    assert hit is expected_hit
    if expected_hit:
        assert np.isnan(limits).all()
    else:
        assert limits == pytest.approx((ESTIMATE / target_factor, ESTIMATE * target_factor))


@pytest.mark.parametrize(("required_rate", "failed_factors", "expected_factors"), [
    (500.0, (), [5, 50, 1000]),
    (2000.0, (), [5, 50, 1000]),
    (25.0, (5,), [5, 50]),
], ids=["recovers-at-1000x", "still-bound-at-1000x", "failed-5x-reference"])
def test_kinetic_profile_retries_binding_rate_bounds(required_rate, failed_factors, expected_factors):
    observed = np.zeros(20)
    original_fit = np.full_like(observed, np.sqrt(4.0 / observed.size))
    params = np.array([ESTIMATE, 0.5, 2.0])
    lower = np.array([0.2, 0.1, 1.0])
    upper = np.array([20.0, 1.0, 10.0])
    attempted = []

    def fit_model(initial_parameters, low_bounds, high_bounds, *, fixed_koff=False, koff_value=None):
        factor = high_bounds[-2]
        nuisance = slice(None) if fixed_koff else slice(1, None)
        np.testing.assert_allclose(low_bounds[nuisance], lower[1:] / factor)
        np.testing.assert_allclose(high_bounds[nuisance], upper[1:] * factor)
        if fixed_koff:
            assert lower[0] <= koff_value <= upper[0]
            profile_value = koff_value
        else:
            assert (low_bounds[0], high_bounds[0]) == (lower[0], upper[0])
            attempted.append(factor)
            if factor in failed_factors:
                raise RuntimeError("Reference refit failed to converge")
            profile_value = ESTIMATE

        constrained_rate = min(required_rate, high_bounds[-2])
        reference_rss = 4.0 if constrained_rate == high_bounds[-2] else 1.0
        rss = reference_rss + np.log(profile_value / ESTIMATE) ** 2
        prediction = np.full_like(observed, np.sqrt(rss / observed.size))
        fitted = [constrained_rate, 2.0] if fixed_koff else [profile_value, constrained_rate, 2.0]
        return np.asarray(fitted), None, [prediction]

    diagnostics = {}
    limits = _kinetic_ci95(
        fit_model, ([observed],), ([original_fit],), (None,),
        params, lower, upper, {'koff': 0}, diagnostics=diagnostics,
    )['koff']

    assert attempted == expected_factors
    diagnostic = diagnostics["koff"]
    assert diagnostic.factors == [1, *expected_factors]
    status = "nuisance_bound" if required_rate >= expected_factors[-1] else "resolved"
    assert diagnostic.status == [status, status]
    if required_rate >= expected_factors[-1]:
        assert np.isnan(limits).all()
    else:
        relaxed_fit = np.full_like(observed, np.sqrt(1.0 / observed.size))
        target = get_desired_rss(observed, relaxed_fit, observed.size, len(params))
        crossing = np.exp(np.sqrt(target - 1.0))
        assert limits == pytest.approx((ESTIMATE / crossing, ESTIMATE * crossing))


def test_kinetic_retries_keep_signal_ratio_bounds_in_reference_and_trial_refits():
    observed = np.zeros(20)
    fitted = np.ones_like(observed)
    ratio_bounds = (-0.3, 3.0)
    reference_bounds, trial_bounds = [], []

    def fit_model(initial_parameters, low_bounds, high_bounds, *, fixed_koff=False,
                  fixed_signal_ratio=False, **kwargs):
        params = initial_parameters.copy()
        if fixed_koff or fixed_signal_ratio:
            # Force every retry by pinning Smax during each profile search.
            params[-1] = high_bounds[-1]
            if fixed_koff:
                trial_bounds.append((low_bounds[0], high_bounds[0]))
            else:
                assert ratio_bounds[0] < kwargs['signal_ratio_value'] < ratio_bounds[1]
        else:
            reference_bounds.append((low_bounds[1], high_bounds[1]))
        return params, None, [fitted]

    diagnostics = {}
    _kinetic_ci95(
        fit_model, ([observed],), ([fitted],), (None,),
        [2.0, 1.2, 5.0], [0.25, ratio_bounds[0], 1.0], [6.0, ratio_bounds[1], 10.0],
        {'koff': 0, 'signal_ratio': 1}, linear_profiles=('signal_ratio',), diagnostics=diagnostics,
    )
    assert diagnostics['koff'].factors == diagnostics['signal_ratio'].factors == [1, 5, 50, 1000]
    assert reference_bounds == [ratio_bounds] * 6
    assert trial_bounds == [ratio_bounds] * 4


def test_kinetic_retry_keeps_the_physical_limit_on_a_nuisance_fraction():
    observed = np.zeros(10)
    fitted = np.ones_like(observed)
    reference_bounds = []

    def fit_model(initial_parameters, low_bounds, high_bounds, *, fixed_Kd=False, Kd_value=None):
        if fixed_Kd:
            return np.array([high_bounds[0]]), None, [fitted]
        reference_bounds.append((low_bounds[1], high_bounds[1]))
        return np.array([2.0, high_bounds[1]]), None, [fitted]

    intervals = _kinetic_ci95(
        fit_model, ([observed],), ([fitted],), (None,),
        [2.0, 0.7], [0.25, 0.01], [6.0, 1.0], {'Kd': 0}, high_limits=[np.inf, 1.0],
    )

    assert np.isnan(intervals['Kd']).all()
    np.testing.assert_allclose(reference_bounds, [(0.002, 1.0), (0.0002, 1.0), (0.00001, 1.0)])


@pytest.mark.parametrize("params", [
    [0.25, 1.0, 2.0],
    [2.0, 1.0, 10.0 * (1 - 5e-7)],
], ids=["profiled-parameter-at-lower-bound", "nuisance-parameter-near-upper-bound"])
def test_kinetic_profile_skips_all_intervals_when_the_original_fit_hits_a_bound(params):
    observed = np.zeros(10)
    fitted = np.ones_like(observed)

    def fit_model(*args, **kwargs):
        pytest.fail("An original fit at a bound must skip all profile refits")

    intervals = _kinetic_ci95(
        fit_model, ([observed],), ([fitted],), (None,),
        params, [0.25, 0.1, 0.5], [6.0, 10.0, 10.0], {'Kd': 0, 'koff': 1},
    )

    assert intervals.keys() == {'Kd', 'koff'}
    assert np.isnan(list(intervals.values())).all()


def test_fixed_threshold_profile_rejects_a_reference_thats_always_at_a_bound():
    attempted = []

    def fit_fixed(value, start, lower, upper):
        attempted.append(upper[0])
        return (value - ESTIMATE) ** 2, upper

    limits = fitting_surface._kinetic_ci95_fixed_threshold(
        fit_fixed, ESTIMATE, 1.0, [1.0], [0.1], [1.0], FACTORS,
    )

    assert attempted == [1.0, 5.0, 50.0, 1000.0]
    assert np.isnan(limits).all()


def test_kinetic_profile_needs_residual_degrees_of_freedom():
    """Check that the profiler skips refitting when observation and parameter counts match.
    """
    observed = np.array([1.0, 2.0])

    def fit_model(*args, **kwargs):
        """Fail the test if the profiler attempts a refit.

        Parameters
        ----------
        *args, **kwargs : object
            Any arguments from an unexpected call to the fitter.
        """
        pytest.fail("A profile needs more observations than fitted parameters")

    diagnostics = {}
    limits = _kinetic_ci95(
        fit_model, ([observed],), ([observed],), (None,),
        [0.1, 1.5], [0.001, 0.1], [1, 5], {'koff': 0}, diagnostics=diagnostics,
    )
    assert diagnostics["koff"].status == ["invalid_reference"] * 2
    assert diagnostics["koff"].factors == []

    assert np.isnan(limits['koff']).all()


def test_linear_rss_profile_crosses_zero_and_respects_a_negative_bound():
    def fit_fixed(value, start):
        return 1.0 + (value + 0.2) ** 2, start

    limits, blocked = _profile_kinetic_ci95(
        fit_fixed, -0.2, 1.09, [], FACTORS, bounds=(-0.35, 1.0), linear=True,
    )

    assert np.isnan(limits[0])
    assert limits[1] == pytest.approx(0.1)
    assert not blocked


# One-to-one data with noise

KD, KOFF, SMAX = 0.5, 0.01, 5.0
CONCS = [0.1, 0.3, 1.0, 3.0]
LOW, HIGH = [1e-3, 1e-4, 1.0], [1e3, 1.0, 50.0]


@pytest.fixture(scope="module")
def noisy_fit():
    rng = np.random.default_rng(3)
    t_a = [np.arange(0, 300, 2.0) for _ in CONCS]
    t_d = [np.arange(0, 400, 2.0) for _ in CONCS]
    y_a = [one_site_association_analytical(t, 0.0, SMAX, KOFF, KD, c) for t, c in zip(t_a, CONCS)]
    y_d = [one_site_dissociation_analytical(t, y[-1], KOFF) for t, y in zip(t_d, y_a)]
    y_a = [y + rng.normal(0, 0.05, len(y)) for y in y_a]
    y_d = [y + rng.normal(0, 0.05, len(y)) for y in y_d]

    data = (y_a, t_a, CONCS, y_d, t_d)
    params, _, fit_a, fit_d = fit_one_site_assoc_and_disso(*data, [1.0, 0.02, 4.0], LOW, HIGH,
                                                          smax_idx=[0] * len(CONCS), shared_smax=True)
    y, y_fit = np.concatenate(y_a + y_d), np.concatenate(fit_a + fit_d)
    return data, params, get_desired_rss(y, y_fit, len(y), len(params))


def _rss_with_fixed(data, rss_args, **fixed):
    _, _, fit_a, fit_d = fit_one_site_assoc_and_disso(*data, *rss_args, smax_idx=[0] * len(CONCS),
                                                      shared_smax=True, **fixed)
    y_a, _, _, y_d, _ = data
    return get_rss(np.concatenate(y_a + y_d), np.concatenate(fit_a + fit_d))


@pytest.mark.parametrize("parameter", ["Kd", "koff"])
def test_refit_at_each_limit_reaches_the_desired_rss(noisy_fit, parameter, monkeypatch):
    data, params, rss_desired = noisy_fit

    refits = []
    original = fitting_surface.fit_one_site_assoc_and_disso
    monkeypatch.setattr(fitting_surface, "fit_one_site_assoc_and_disso",
                        lambda *args, **kwargs: refits.append(1) or original(*args, **kwargs))

    if parameter == "Kd":
        rest = ([params[1], params[2]], LOW[1:], HIGH[1:])
        limits = one_site_assoc_and_disso_asymmetric_ci95(params[0], rss_desired, *data, *rest,
                                                          smax_idx=[0] * len(CONCS), shared_smax=True)
        fixed = lambda value: dict(fixed_Kd=True, Kd_value=value)
        estimate = params[0]
    else:
        rest = ([params[0], params[2]], [LOW[0], LOW[2]], [HIGH[0], HIGH[2]])
        limits = one_site_assoc_and_disso_asymmetric_ci95_koff(params[1], rss_desired, *data, *rest,
                                                               smax_idx=[0] * len(CONCS), shared_smax=True)
        fixed = lambda value: dict(fixed_koff=True, koff_value=value)
        estimate = params[1]

    lower, upper = limits
    assert lower < estimate < upper
    # Fewer refits than the bounded minimisation of |RSS - target| needed (about 80)
    assert len(refits) < 60

    monkeypatch.undo()
    for limit in limits:
        # Refit from the global optimum, independent of the warm starts
        rss = _rss_with_fixed(data, rest, **fixed(limit))
        assert rss == pytest.approx(rss_desired, rel=1e-6)


@pytest.mark.parametrize("shift,seed", [(0.249, 0), (-0.249, 0), (0.24996, 24), (0.24996, 33), (0.4, 0)])
def test_profile_recovers_interior_crossings_without_widening_onset(shift, seed):
    rng = np.random.default_rng(seed)
    ta, td = np.arange(0., 90.01, 0.5), np.arange(0., 100.01, 0.5)
    doses = [0.1, 0.3, 0.6, 1.2]
    assoc, disso = [], []
    for dose in doses:
        y = one_site_association_analytical(np.maximum(ta - shift, 0.), 0., 10., 0.04, 0.6, dose)
        assoc.append(y + rng.normal(0., 0.0003, len(ta)))
        disso.append(y[-1] * np.exp(-0.04 * td) + rng.normal(0., 0.0003, len(td)))
    data = (assoc, [ta] * 4, doses, disso, [td + 90.] * 4)
    fit = KineticsFitter(data[1], assoc, doses, data[4], disso)
    fit.get_steady_state()
    fit.Kd_ss = 0.6
    fit.fit_one_site_assoc_and_disso(fixed_t0=False)
    params = fit.params.copy()
    fit.calculate_ci95()
    np.testing.assert_array_equal(fit.params, params)
    y = np.concatenate(assoc + disso)
    prediction = np.concatenate(fit.signal_assoc_fit + fit.signal_disso_fit)
    target = get_desired_rss(y, prediction, len(y), len(params))
    options = dict(smax_idx=[0] * 4, shared_smax=True, fixed_t0=False)
    details = fit.df_fit_ci95_details
    for k, helper in enumerate((one_site_assoc_and_disso_asymmetric_ci95,
                                one_site_assoc_and_disso_asymmetric_ci95_koff)):
        rest = [np.delete(v, k) for v in (params, fit.low_bounds, fit.high_bounds)]
        limits = helper(params[k], target, *data, *rest, **options)
        reported = details.loc[:, ["95% CI lower", "95% CI upper"]].to_numpy()[k]
        if shift > 0.25:
            assert params[2] == pytest.approx(0.25)
            assert np.isnan(limits).all() and np.isnan(reported).all()
            assert details["Lower status"].eq("fit_at_bound").all()
            continue
        if shift == 0.24996:
            # The saved onset is interior, but at the lower Kd and upper
            # koff crossing the optimal onset would exceed the limit.
            assert params[2] < 0.25 - 1.e-5
            assert np.isnan(limits).all() and np.isnan(reported).all()
            side = "Lower status" if k == 0 else "Upper status"
            assert details[side].iloc[k] == "nuisance_bound"
            continue
        assert limits[0] < params[k] < limits[1]
        np.testing.assert_allclose(reported, limits, rtol=1e-8)
        for value in limits:
            fixed = dict(fixed_Kd=True, Kd_value=value) if k == 0 else dict(fixed_koff=True, koff_value=value)
            p, _, a, d = fit_one_site_assoc_and_disso(*data, *rest, **options, **fixed)
            assert -0.25 < p[1] < 0.25
            assert get_rss(y, np.concatenate(a + d)) == pytest.approx(target, rel=1e-6)


@pytest.mark.parametrize("parameter", ["Kd", "Kd_fixed_koff", "koff"])
def test_exported_profiles_preserve_each_groups_timing_bounds_on_retry(noisy_fit, monkeypatch, parameter):
    data, _, target = noisy_fit
    helper = (one_site_assoc_and_disso_asymmetric_ci95_koff if parameter == "koff"
              else one_site_assoc_and_disso_asymmetric_ci95)
    fixed = parameter == "Kd_fixed_koff"
    opts = dict(fixed_koff=True, koff_value=KOFF) if fixed else {}
    first = 0 if fixed else 1
    timing = slice(first, first + 2)
    start = [1.] * first + [0., 0.] + [5.] * len(CONCS)
    lower = [0.1] * first + [-0.1, -0.2] + [1.] * len(CONCS)
    upper = [2.] * first + [0.15, 0.25] + [10.] * len(CONCS)
    attempts = []

    def at_limit(*args, **kwargs):
        params, lo, hi = args[5:8]
        attempts.append(hi[-1])
        np.testing.assert_array_equal(lo[timing], lower[timing])
        np.testing.assert_array_equal(hi[timing], upper[timing])
        params[first] = hi[first]
        return params, None, data[0], data[3]

    monkeypatch.setattr(fitting_surface, "fit_one_site_assoc_and_disso", at_limit)
    limits = helper(1., target, *data, start, lower, upper, smax_idx=[0, 0, 1, 1],
                    shared_smax=False, fixed_t0=False, **opts)
    assert np.isnan(limits).all()
    assert attempts == [10., 50., 500., 10000.]


@pytest.mark.parametrize("shared_smax", [False, True], ids=["per-trace", "shared"])
def test_association_only_limits_use_fitted_points_and_smax_groups(shared_smax):
    """Check the association-only endpoints against independently refitted RSS values.

    Parameters
    ----------
    shared_smax : bool
        Use one amplitude per Smax group when True and one per trace when False.
    """
    rng = np.random.default_rng(81)
    elapsed = np.arange(0, 302, 2.0)
    time = [elapsed + 12 * i for i in range(len(CONCS))]
    groups = [0, 1, 0, 1]
    signals = [
        one_site_association_analytical(elapsed, 0.0, [4.2, 6.0][group], KOFF, KD, conc)
        + rng.normal(0, 0.035, elapsed.size)
        + 10 * (elapsed < 8)
        for conc, group in zip(CONCS, groups)
    ]
    fitter = KineticsFitter(time, signals, CONCS, smax_id=groups, trim_time=8)
    fitter.get_steady_state()
    fitter.Kd_ss = KD
    fitter.fit_one_site_association(shared_smax=shared_smax)

    fitter.calculate_ci95()

    ci = fitter.fit_params_kinetics_ci95
    assert ci["Parameter"].tolist() == ["Kd [µM]", "k_off [1/s]"]
    mask = elapsed >= 8
    observed = np.concatenate([y[mask] for y in signals])
    fitted = np.concatenate([y[mask] for y in fitter.signal_assoc_fit])
    target = get_desired_rss(observed, fitted, observed.size, len(fitter.params))
    for index, name in enumerate(("Kd", "koff")):
        lower, upper = ci.loc[index, ["95% CI lower", "95% CI upper"]]
        assert lower < fitter.params[index] < upper
        free = np.arange(len(fitter.params)) != index
        for value in (lower, upper):
            _, _, prediction = fit_one_site_association(
                signals, time, CONCS, fitter.params[free], np.asarray(fitter.low_bounds)[free],
                np.asarray(fitter.high_bounds)[free], smax_idx=groups, shared_smax=shared_smax,
                mask_lst=[mask] * len(signals), **{f"fixed_{name}": True, f"{name}_value": value},
            )
            rss = get_rss(observed, np.concatenate([y[mask] for y in prediction]))
            assert rss == pytest.approx(target, rel=1e-6)


@pytest.mark.parametrize("last_trace", ["full", "empty-fit-window", "empty"])
def test_dissociation_only_limit_uses_time_limit_and_trimming(last_trace):
    """Check that dissociation endpoints use the trimmed fit window and are saved with the fit.
    """
    rng = np.random.default_rng(21)
    t_assoc = np.arange(0, 81, 2.0)
    elapsed = np.arange(0, 302, 2.0)
    times = [elapsed + 120 + 10 * i for i in range(len(CONCS))]
    traces = [
        one_site_dissociation_analytical(elapsed, response, KOFF)
        + rng.normal(0, 0.035, elapsed.size) + 10 * ((elapsed < 14) | (elapsed >= 130))
        for response in [2.0, 3.0, 5.0, 6.0]
    ]
    # The high dose has raw points after both the trim and the upper time limit.
    if last_trace == "empty-fit-window":
        sparse = (elapsed < 14) | (elapsed >= 130)
        times[-1], traces[-1] = times[-1][sparse], traces[-1][sparse]
    elif last_trace == "empty":
        times[-1], traces[-1] = times[-1][:0], traces[-1][:0]
    fitter = KineticsFitter([t_assoc] * len(CONCS), [np.zeros_like(t_assoc)] * len(CONCS), CONCS,
                            times, traces, trim_time=14)
    fitter.fit_one_site_dissociation(time_limit=130)

    analyzer = KineticsAnalyzer()
    analyzer.add_fitting(fitter, "dissociation")
    analyzer.calculate_asymmetric_error()

    ci = fitter.fit_params_kinetics_ci95
    assert ci["Parameter"].tolist() == ["k_off [1/s]"]
    assert fitter.fit_results["one_site_dissociation"]["fit_params_kinetics_ci95"].equals(ci)
    assert fitter.df_fit_ci95_details[ci.columns].equals(ci)
    assert fitter.df_fit_ci95_details.at[0, "Lower status"] == "resolved"
    lower, upper = ci.loc[0, ["95% CI lower", "95% CI upper"]]
    assert lower < fitter.k_off < upper

    if last_trace != "full":
        fractions = analyzer.check_dissociation_fraction()["dissociation"]
        assert fractions["flag"] == "not_evaluated"
        qc = analyzer.check_kinetics_fit_rmse()["dissociation"]["traces"]
        assert qc["Fitted points"].iloc[-1] == 0

    truncated = elapsed < 130
    mask = (elapsed >= 14)[truncated]
    n_traces = len(CONCS) - (last_trace != "full")
    assert fitter.compare_saved_fits()["Parameter count"].tolist() == [1 + n_traces]
    signal = [y[truncated] for y in traces[:n_traces]]
    time = [t[truncated] for t in times[:n_traces]]
    observed = np.concatenate([y[mask] for y in signal])
    fitted = np.concatenate([y[mask] for y in fitter.signal_disso_fit[:n_traces]])
    target = get_desired_rss(observed, fitted, observed.size, len(fitter.params))
    for value in (lower, upper):
        _, _, prediction = fit_one_site_dissociation(
            signal, time, fitter.params[1:], fitter.low_bounds[1:], fitter.high_bounds[1:],
            fixed_koff=True, koff_value=value, mask_lst=[mask] * len(signal),
        )
        rss = get_rss(observed, np.concatenate([y[mask] for y in prediction]))
        assert rss == pytest.approx(target, rel=1e-6)



def test_association_profile_is_unavailable_when_the_saved_fit_is_at_smax_bound():
    """Only the fit with an interior Smax can produce RSS intervals."""
    rng = np.random.default_rng(81)
    time = np.arange(0, 302, 2.0)
    signals = [
        one_site_association_analytical(time, 0.0, SMAX, KOFF, KD, conc)
        + rng.normal(0, 0.035, time.size)
        for conc in CONCS
    ]

    def fit_with_amplitude_cap(cap):
        """Fit the synthetic association traces with a shared amplitude and a specified cap.

        Parameters
        ----------
        cap : float
            Factor applied to the initial Smax guess to set its upper bound.

        Returns
        -------
        KineticsFitter
            Fitter with the completed association-only fit and its original bounds.
        """
        fitter = KineticsFitter([time] * len(CONCS), signals, CONCS)
        fitter.get_steady_state()
        fitter.Kd_ss = KD
        fitter.smax_guesses_unq = [1.0]
        fitter.Smax_upper_bound_factor = cap
        fitter.fit_one_site_association(shared_smax=True)
        return fitter

    constrained = fit_with_amplitude_cap(1.0)
    amplitudes_open = fit_with_amplitude_cap(25.0)
    assert constrained.params[-1] == pytest.approx(constrained.high_bounds[-1])
    original_params = constrained.params.copy()
    original_bounds = (constrained.low_bounds.copy(), constrained.high_bounds.copy())

    constrained.calculate_ci95()
    amplitudes_open.calculate_ci95()

    columns = ["95% CI lower", "95% CI upper"]
    assert constrained.fit_params_kinetics_ci95["Parameter"].tolist() == ["Kd [µM]", "k_off [1/s]"]
    assert constrained.fit_params_kinetics_ci95[columns].isna().all().all()
    details = constrained.df_fit_ci95_details
    assert details[["Lower status", "Upper status"]].eq("fit_at_bound").all(axis=None)
    assert details["Bound factors"].tolist() == [(), ()]
    assert np.isfinite(amplitudes_open.fit_params_kinetics_ci95[columns]).all().all()
    assert constrained.fit_results[constrained.active_fit_result]["fit_params_kinetics_ci95"].equals(
        constrained.fit_params_kinetics_ci95,
    )
    np.testing.assert_equal(constrained.params, original_params)
    np.testing.assert_equal(constrained.low_bounds, original_bounds[0])
    np.testing.assert_equal(constrained.high_bounds, original_bounds[1])



def capture_resolved_profiles(monkeypatch):
    """Record the effective bounds and RSS threshold for each accepted profile."""
    retry_bounds = fitting_surface._kinetic_retry_bounds
    profile = fitting_surface._profile_kinetic_ci95
    bounds = None
    resolved = []

    def record_bounds(*args, **kwargs):
        nonlocal bounds
        bounds = retry_bounds(*args, **kwargs)
        return bounds

    def record_profile(fit_fixed, estimate, rss_desired, initial_parameters, *args, **kwargs):
        limits, retry = profile(fit_fixed, estimate, rss_desired, initial_parameters, *args, **kwargs)
        if not retry and np.isfinite(limits).all():
            resolved.append((bounds, initial_parameters, rss_desired))
        return limits, retry

    monkeypatch.setattr(fitting_surface, '_kinetic_retry_bounds', record_bounds)
    monkeypatch.setattr(fitting_surface, '_profile_kinetic_ci95', record_profile)
    return resolved


def _two_site_fitter(fit_sigma, shared_smax, fixed_t0, *, t0=0., trim_time=6, noise_sd=0.035):
    """Fit synthetic 2:1 traces with known onset and optional initial trimming."""
    rng = np.random.default_rng(31)
    kd, koff = 0.6, 0.025
    concentrations = [0.06, 0.2, 0.6, 2.0, 7.0]
    elapsed_assoc = np.arange(0.0, 240.0, 3.0)
    elapsed_disso = np.arange(0.0, 245.0, 3.0)
    # Generate physical times independently of the fitted offset, including
    # the origin so a negative t0 advances the first observed state.
    binding_times = np.r_[0., np.maximum(elapsed_assoc - t0, 0.)]
    if fit_sigma:
        associate = solve_two_site_cooperative_association
        dissociate = solve_two_site_cooperative_dissociation
        kinetics = {'sigma': 0.4}
    else:
        associate = solve_two_site_association
        dissociate = solve_two_site_dissociation
        kinetics = {}

    assoc, disso = [], []
    for i, concentration in enumerate(concentrations):
        rmax_pl, rmax_lpl = (6.0, 12.0) if shared_smax else (6.0 + 0.3 * i, 12.0 + 0.4 * i)
        amplitudes = {'Rmax_PL': rmax_pl, 'Rmax_LPL': rmax_lpl}
        binding = associate(binding_times, concentration, koff / kd, koff, **kinetics, **amplitudes)[1:]
        decay = dissociate(
            elapsed_disso, koff, fPL_0=binding[-1, 1] / rmax_pl,
            fLPL_0=binding[-1, 2] / rmax_lpl, **kinetics, **amplitudes,
        )
        assoc.append(binding[:, 0] + rng.normal(0, noise_sd, elapsed_assoc.size) + (elapsed_assoc < trim_time))
        disso.append(decay[:, 0] + rng.normal(0, noise_sd, elapsed_disso.size) + (elapsed_disso < trim_time))

    fitter = KineticsFitter(
        [elapsed_assoc] * len(concentrations), assoc, concentrations,
        [elapsed_disso + 240] * len(concentrations), disso, trim_time=trim_time,
    )
    fitter.get_steady_state()
    fitter.Kd_ss = kd
    fitter.fit_two_site_assoc_and_disso(shared_smax=shared_smax, fixed_t0=fixed_t0, fit_sigma=fit_sigma)
    return fitter


@pytest.mark.parametrize("fit_sigma", [False, True])
@pytest.mark.parametrize("t0", [-0.2, 0., 0.2])
def test_two_site_fit_recovers_shift_with_first_sample_retained(fit_sigma, t0):
    fitter = _two_site_fitter(fit_sigma, True, False, t0=t0, trim_time=0, noise_sd=0.)
    index = 3 if fit_sigma else 2
    assert (fitter.low_bounds[index], fitter.high_bounds[index]) == (-0.25, 0.25)
    assert fitter.params[index] == pytest.approx(t0, abs=1e-5)
    relative_error = fitter.fit_params_kinetics_error["t0"].iloc[0]
    if fitter.params[index] == 0.:
        assert np.isnan(relative_error)
    else:
        assert np.isfinite(relative_error) and relative_error >= 0.
    np.testing.assert_allclose(fitter.params[:2], [0.6, 0.025], rtol=1e-5)


@pytest.mark.parametrize("t0", [-0.5, 0.5])
def test_two_site_shift_outside_bounds_skips_all_intervals(t0):
    fitter = _two_site_fitter(True, True, False, t0=t0)
    assert fitter.params[3] == pytest.approx(np.sign(t0) * 0.25)
    fitter.calculate_ci95()
    assert fitter.fit_params_kinetics_ci95.iloc[:, 1:].isna().all().all()


@pytest.mark.parametrize("fit_sigma", [False, True])
def test_two_site_profile_retry_preserves_t0_limits(fit_sigma, monkeypatch):
    fitter = _two_site_fitter(fit_sigma, True, False)
    # Exercise the retry with wider amplitude bounds even for an interior fit.
    monkeypatch.setattr(fitting_surface, '_KINETIC_BOUND_FACTORS', (5,))
    resolved = capture_resolved_profiles(monkeypatch)
    fitter.calculate_ci95()
    index = 3 if fit_sigma else 2
    assert len(resolved) == index
    for (lower, upper), _, _ in resolved:
        assert (lower[index], upper[index]) == (-0.25, 0.25)
        assert upper[-1] == pytest.approx(5 * fitter.high_bounds[-1])


@pytest.mark.parametrize(("fit_sigma", "shared_smax", "fixed_t0"), [
    (False, False, True),
    (True, True, False),
], ids=["noncooperative-local-response", "cooperative-shared-response-fitted-t0"])
def test_two_site_ci95_endpoints_refit_to_the_masked_rss_threshold(fit_sigma, shared_smax, fixed_t0, monkeypatch):
    fitter = _two_site_fitter(fit_sigma, shared_smax, fixed_t0)
    analyzer = KineticsAnalyzer()
    analyzer.fittings['two_to_one'] = fitter

    resolved = capture_resolved_profiles(monkeypatch)
    analyzer.calculate_asymmetric_error()

    ci = fitter.fit_params_kinetics_ci95
    labels = ["Kd [µM]", "k_off [1/s]"] + (["sigma"] if fit_sigma else [])
    assert ci["Parameter"].tolist() == labels
    fit_key = "two_site_cooperative" if fit_sigma else "two_site_association_and_dissociation"
    assert fitter.fit_results[fit_key]["fit_params_kinetics_ci95"].equals(ci)
    masks = fitter._fit_masks(fitter.time_assoc_lst, fitter.time_disso_lst)

    def retained_points(assoc, disso):
        return np.concatenate(
            [trace[mask] for trace, mask in zip(assoc, masks['assoc_mask_lst'])]
            + [trace[mask] for trace, mask in zip(disso, masks['disso_mask_lst'])]
        )

    observed = retained_points(fitter.assoc_lst, fitter.disso_lst)
    data = (fitter.assoc_lst, fitter.time_assoc_lst, fitter.lig_conc_lst,
            fitter.disso_lst, fitter.time_disso_lst)
    bounds = (np.asarray(fitter.low_bounds), np.asarray(fitter.high_bounds))

    assert len(resolved) == len(labels)
    for index, name in enumerate(("Kd", "koff", "sigma")[:len(labels)]):
        lower, upper = ci.loc[index, ["95% CI lower", "95% CI upper"]]
        assert bounds[0][index] <= lower < fitter.params[index] < upper <= bounds[1][index]
        free = np.arange(len(fitter.params)) != index
        refit_bounds, start, target = resolved[index]
        for value in (lower, upper):
            _, _, assoc, disso = fit_two_site_assoc_and_disso(
                *data, start, refit_bounds[0][free], refit_bounds[1][free],
                smax_idx=fitter.smax_id, shared_smax=shared_smax,
                fixed_t0=fixed_t0, fit_sigma=fit_sigma, **masks,
                **{f"fixed_{name}": True, f"{name}_value": value},
            )
            assert get_rss(observed, retained_points(assoc, disso)) == pytest.approx(target, rel=1e-6)

    if fit_sigma:
        upper = ci.loc[2, "95% CI upper"]
        fitter.high_bounds[2] = (fitter.params[2] + upper) / 2

        fitter.calculate_ci95()

        restricted = fitter.fit_params_kinetics_ci95
        assert restricted.loc[2, ["95% CI lower", "95% CI upper"]].isna().all()


def test_two_site_ci95_is_unavailable_when_response_amplitudes_are_at_bounds():
    fitter = _two_site_fitter(fit_sigma=True, shared_smax=True, fixed_t0=False)

    # Refit with both response capacities too low, leaving the other bounds intact.
    upper_bounds = np.asarray(fitter.high_bounds).copy()
    upper_bounds[-2:] = [4.0, 6.0]
    params, _, assoc, disso = fit_two_site_assoc_and_disso(
        fitter.assoc_lst, fitter.time_assoc_lst, fitter.lig_conc_lst,
        fitter.disso_lst, fitter.time_disso_lst,
        np.minimum(fitter.params, upper_bounds), fitter.low_bounds, upper_bounds,
        smax_idx=fitter.smax_id, shared_smax=True, fixed_t0=False, fit_sigma=True,
        **fitter._fit_masks(fitter.time_assoc_lst, fitter.time_disso_lst),
    )
    np.testing.assert_allclose(params[-2:], upper_bounds[-2:])
    fitter.params = params
    fitter.Smax = params[-2:]
    fitter.signal_assoc_fit = assoc
    fitter.signal_disso_fit = disso
    fitter.high_bounds = upper_bounds.copy()

    fitter.calculate_ci95()

    ci = fitter.fit_params_kinetics_ci95
    assert ci["Parameter"].tolist() == ["Kd [µM]", "k_off [1/s]", "sigma"]
    assert ci[["95% CI lower", "95% CI upper"]].isna().all().all()
    np.testing.assert_equal(fitter.params, params)
    np.testing.assert_equal(fitter.high_bounds, upper_bounds)


@pytest.mark.parametrize("sigma_value", [None, 0.0, np.inf])
def test_two_site_requires_positive_finite_fixed_sigma(sigma_value):
    with pytest.raises(ValueError, match="fixed sigma must be finite and positive"):
        fit_two_site_assoc_and_disso(
            [], [], [], [], [], [], [], [], fixed_sigma=True, sigma_value=sigma_value,
        )


@pytest.mark.parametrize("bounds, expected", [
    ((0.6, 2.0), ["target_not_reached", "not_evaluated"]),
    ((0.1, 1.4), ["discarded", "target_not_reached"]),
])
def test_bound_limited_profile_identifies_which_side_stopped_the_search(bounds, expected):
    diagnostic = fitting_surface._ProfileDiagnostic()
    limits, retry = _profile_kinetic_ci95(
        lambda value, start: ((value - 1.0) ** 2, start), 1.0, 0.25, [], FACTORS,
        bounds=bounds, best_rss=0.0, at_bound=lambda value, fitted: False, diagnostic=diagnostic,
    )
    assert np.isnan(limits).all() and not retry
    assert diagnostic.status == expected
    assert all(diagnostic.reason)


def test_refit_failure_records_one_side_without_changing_profile_calls():
    calls = []

    def fit_fixed(value, start):
        calls.append(value)
        if value > 1:
            raise RuntimeError("upper refit failed")
        return (value - 1) ** 2, start

    args = (fit_fixed, 1.0, 0.25, [], FACTORS)
    expected, _ = _profile_kinetic_ci95(*args)
    expected_calls = calls.copy()
    calls.clear()
    diagnostic = fitting_surface._ProfileDiagnostic()
    actual, _ = _profile_kinetic_ci95(*args, diagnostic=diagnostic)
    np.testing.assert_array_equal(actual, expected)
    assert calls == expected_calls
    assert diagnostic.status == ["resolved", "optimization_failed"]
    assert diagnostic.reason == [None, "upper refit failed"]


@pytest.mark.parametrize("failure", ["optimization_failed", "invalid_reference", "fit_at_bound"])
def test_kinetic_retry_reports_final_reference_failure(failure):
    observed = np.zeros(10)
    predictions = np.ones_like(observed)

    def refit(initial_parameters, low_bounds, high_bounds, *, fixed_Kd=False, Kd_value=None):
        if fixed_Kd:
            return high_bounds, None, [predictions]  # nuisance bound forces a retry
        if failure == "optimization_failed":
            raise RuntimeError("widened fit failed")
        if failure == "invalid_reference":
            return initial_parameters, None, [predictions * np.nan]
        return np.array([low_bounds[0], 1.0]), None, [predictions]

    diagnostics = {}
    intervals = _kinetic_ci95(
        refit, ([observed],), ([predictions],), (None,), [1.0, 1.0],
        [0.1, 0.1], [10., 10.], {"Kd": 0}, diagnostics=diagnostics,
    )
    assert np.isnan(intervals["Kd"]).all()
    assert diagnostics["Kd"].status == [failure] * 2
    assert diagnostics["Kd"].factors == ([1, 5] if failure == "fit_at_bound" else [1, 5, 50, 1000])
