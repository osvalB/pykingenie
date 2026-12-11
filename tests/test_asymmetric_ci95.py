# This code is AI generated.
"""
Asymmetric 95% confidence limits of Kd and koff (one-to-one model): each limit is
where the RSS of the refit with the parameter fixed reaches the desired RSS. The
limits are found with a root search and warm-started refits.
"""
import numpy as np
import pytest

import pykingenie.utils.fitting_surface as fitting_surface
from pykingenie import KineticsAnalyzer, KineticsFitter
from pykingenie.utils.fitting_surface import (
    _asymmetric_ci95_limits,
    fit_one_site_assoc_and_disso,
    fit_one_site_association,
    fit_one_site_dissociation,
    one_site_assoc_and_disso_asymmetric_ci95,
    one_site_assoc_and_disso_asymmetric_ci95_koff,
)
from pykingenie.utils.math import get_desired_rss, get_rss
from pykingenie.utils.signal_surface import (
    one_site_association_analytical,
    one_site_dissociation_analytical,
)

ESTIMATE = 2.0
FACTORS = [1.1, 1.5, 2, 5, 10, 25, 50, 100]


def _profile(rss_at_estimate=0.0):
    """Synthetic profile RSS(v) = rss_at_estimate + ln(v / ESTIMATE)^2, recording each refit."""
    calls = []

    def fit_fixed(value, start):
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
    def fit_fixed(value, start):
        return 1.0, start

    assert np.isnan(_asymmetric_ci95_limits(fit_fixed, ESTIMATE, 2.0, [], FACTORS)).all()


def test_missing_crossing_at_zero_bound_preserves_the_other_limit():
    def fit_fixed(value, start):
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
    fit_fixed, calls = _profile()

    limits = _asymmetric_ci95_limits(fit_fixed, estimate, target, [], FACTORS, bounds=bounds)

    assert np.isnan(limits).all()
    assert calls == []


def test_crossing_beyond_a_fit_bound_is_unresolved():
    fit_fixed, calls = _profile()
    lower, upper = _asymmetric_ci95_limits(
        fit_fixed, ESTIMATE, np.log(3.0) ** 2, [0.0], FACTORS, bounds=(0.1, 4.0),
    )
    assert lower == pytest.approx(ESTIMATE / 3)
    assert np.isnan(upper)
    assert max(value for value, _ in calls) == 4.0


def test_estimate_at_lower_fit_bound_has_only_an_upper_limit():
    fit_fixed, calls = _profile()

    lower, upper = _asymmetric_ci95_limits(
        fit_fixed, ESTIMATE, np.log(3.0) ** 2, [0.0], FACTORS, bounds=(ESTIMATE, 10 * ESTIMATE),
    )

    assert np.isnan(lower)
    assert upper == pytest.approx(3 * ESTIMATE)
    assert all(value > ESTIMATE for value, _ in calls[1:])


def test_reference_above_target_does_not_bracket_a_crossing():
    fit_fixed, _ = _profile(rss_at_estimate=1.0)
    assert np.isnan(_asymmetric_ci95_limits(fit_fixed, ESTIMATE, 0.5, [0.0], FACTORS)).all()


def test_nonfinite_reference_rss_returns_nan_for_both_limits():
    fit_fixed, calls = _profile(rss_at_estimate=np.nan)

    limits = _asymmetric_ci95_limits(fit_fixed, ESTIMATE, 1.0, [0.0], FACTORS)

    assert np.isnan(limits).all()
    assert calls == [(ESTIMATE, [0.0])]


def test_failed_refit_on_one_side_preserves_the_other_limit():
    def fit_fixed(value, start):
        if value < ESTIMATE:
            raise RuntimeError("Lower-side refit failed to converge")
        return np.log(value / ESTIMATE) ** 2, start

    lower, upper = _asymmetric_ci95_limits(
        fit_fixed, ESTIMATE, np.log(3.0) ** 2, [0.0], FACTORS,
    )

    assert np.isnan(lower)
    assert upper == pytest.approx(3 * ESTIMATE)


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


@pytest.mark.parametrize("shared_smax", [False, True], ids=["per-trace", "shared"])
def test_association_only_limits_use_fitted_points_and_smax_groups(shared_smax):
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


def test_dissociation_only_limit_uses_time_limit_and_trimming():
    rng = np.random.default_rng(21)
    t_assoc = np.arange(0, 81, 2.0)
    elapsed = np.arange(0, 302, 2.0)
    times = [elapsed + 120 + 10 * i for i in range(len(CONCS))]
    traces = [
        one_site_dissociation_analytical(elapsed, response, KOFF)
        + rng.normal(0, 0.035, elapsed.size) + 10 * ((elapsed < 14) | (elapsed >= 130))
        for response in [2.0, 3.0, 5.0, 6.0]
    ]
    fitter = KineticsFitter([t_assoc] * len(CONCS), [np.zeros_like(t_assoc)] * len(CONCS), CONCS,
                            times, traces, trim_time=14)
    fitter.fit_one_site_dissociation(time_limit=130)

    analyzer = KineticsAnalyzer()
    analyzer.fittings["dissociation"] = fitter
    analyzer.calculate_asymmetric_error()

    ci = fitter.fit_params_kinetics_ci95
    assert ci["Parameter"].tolist() == ["k_off [1/s]"]
    assert fitter.fit_results["one_site_dissociation"]["fit_params_kinetics_ci95"].equals(ci)
    lower, upper = ci.loc[0, ["95% CI lower", "95% CI upper"]]
    assert lower < fitter.k_off < upper

    truncated = elapsed < 130
    mask = (elapsed >= 14)[truncated]
    signal = [y[truncated] for y in traces]
    time = [t[truncated] for t in times]
    observed = np.concatenate([y[mask] for y in signal])
    fitted = np.concatenate([y[mask] for y in fitter.signal_disso_fit])
    target = get_desired_rss(observed, fitted, observed.size, len(fitter.params))
    for value in (lower, upper):
        _, _, prediction = fit_one_site_dissociation(
            signal, time, fitter.params[1:], fitter.low_bounds[1:], fitter.high_bounds[1:],
            fixed_koff=True, koff_value=value, mask_lst=[mask] * len(signal),
        )
        rss = get_rss(observed, np.concatenate([y[mask] for y in prediction]))
        assert rss == pytest.approx(target, rel=1e-6)
