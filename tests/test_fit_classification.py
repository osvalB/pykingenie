"""Classification of the surface data before fitting, and the fits it allows."""
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from pykingenie import KineticsAnalyzer, KineticsFitter
from pykingenie.utils import fitting_surface, plotting_xy
from pykingenie.utils.quality_checks import has_rising_dissociation, successive_noise
from pykingenie.utils.plotting import plot_steady_state
from pykingenie.utils.signal_surface import (
    one_site_association_analytical,
    one_site_mass_transport_association_analytical,
    one_site_mass_transport_dissociation_analytical,
    steady_state_one_site,
    steady_state_two_site,
    steady_state_two_site_cooperative,
    steady_state_two_site_heterogeneous_ligand,
)


def simulate(k_off, concentrations, k_on=0.1, smax=100.0, jump=0.0, single_cycle=False, aligned=False,
             association_interval=1.0):
    """One-to-one binding with noise, and an optional jump or alignment between steps."""
    rng = np.random.default_rng(0)
    time_assoc, time_disso = np.arange(0, 120.5, association_interval), np.arange(121, 361.0)
    assoc, disso = [], []
    for conc in concentrations:
        rate = k_on * conc + k_off
        plateau = smax * k_on * conc / rate
        end = plateau * (1 - np.exp(-rate * 120.5))
        assoc.append(plateau * (1 - np.exp(-rate * time_assoc)) + jump + rng.normal(0, 0.3, len(time_assoc)))
        disso.append(end * np.exp(-k_off * (time_disso - 120.5)) + rng.normal(0, 0.3, 240))
        if aligned:
            disso[-1] += assoc[-1][-10:].mean() - disso[-1][:10].mean()
    n = len(concentrations)
    fit = KineticsFitter([time_assoc] * n, assoc, list(concentrations), [time_disso] * n, disso,
                         name_lst=["x"], is_single_cycle=single_cycle)
    fit.get_steady_state()
    return fit


def analyzer(**fittings):
    """Analyzer with the given fittings."""
    result = KineticsAnalyzer()
    for name, fitting in fittings.items():
        result.add_fitting(fitting, name)
    return result


SLOW = {"k_off": 1e-4, "concentrations": [0.01, 0.03, 0.1, 0.3, 1]}
MEDIUM = {"k_off": 0.05, "concentrations": [0.05, 0.15, 0.5, 1.5, 5]}
FAST = {"k_off": 1.0, "concentrations": [1, 3, 10, 30, 100]}
WEAK_ASSOCIATION_REASON = "the highest concentration has an association rise below 25 times the noise"


@pytest.mark.parametrize("settings, flags", [
    (SLOW, ["steady_state_blocked", "kinetics_possible"]),
    (MEDIUM, ["steady_state_possible", "kinetics_possible"]),
    (FAST, ["steady_state_possible", "kinetics_blocked"]),
    ({**FAST, "k_off": 100.0, "concentrations": [100, 300, 1000, 3000, 10000]},
     ["steady_state_possible", "kinetics_blocked"]),
    ({**MEDIUM, "smax": 0.0}, ["steady_state_blocked", "kinetics_blocked"]),
    ({**MEDIUM, "single_cycle": True}, ["steady_state_blocked", "kinetics_possible"]),
    ({**FAST, "single_cycle": True}, ["steady_state_blocked", "kinetics_blocked"]),
    # Aligning the dissociation hides a fast decay, but the associations are still fast
    ({**FAST, "aligned": True}, ["steady_state_possible", "kinetics_blocked"]),
    ({**FAST, "aligned": True, "single_cycle": True}, ["steady_state_blocked", "kinetics_blocked"]),
    # All the curves are saturated within a few points, so k_on cannot be determined, and the
    # Kd (0.01 µM) is far below the concentrations, so the steady-state Kd is only an upper limit
    ({"k_off": 1e-3, "concentrations": [5, 15, 50, 150, 500]}, ["steady_state_blocked", "kinetics_blocked"]),
    # The highest dose saturates within the first five samples in both cases.
    ({"k_off": 1e-3, "concentrations": [0.5, 15, 50, 150, 500]}, ["steady_state_blocked", "kinetics_blocked"]),
    ({"k_off": 0.1, "concentrations": [5, 15, 50, 150, 500]}, ["steady_state_possible", "kinetics_blocked"]),
    # A jump is most of the signal lost by a slow dissociation
    ({**SLOW, "jump": 5.0}, ["steady_state_blocked", "kinetics_possible"]),
])
def test_flags(settings, flags):
    result = analyzer(x=simulate(**settings)).classify_fittings()["x"]
    assert result["flags"] == flags
    assert [kind + "_blocked" for kind in result["reasons"]] == [flag for flag in flags if "blocked" in flag]


@pytest.mark.parametrize("lowest_dose, k_off, points, flag", [
    (2.0, 0.001, 4, "kinetics_blocked"),
    (1.5, 0.001, 5, "kinetics_possible"),
    (2.0, 0.004, 4, "kinetics_possible"),  # The highest dose loses at least half its signal.
])
def test_fast_association_cutoff(lowest_dose, k_off, points, flag):
    fit = simulate(k_off, [lowest_dose, 6.0, 8.0])
    result = analyzer(x=fit).classify_fittings()["x"]
    assert result["curves"]["Points to half"].max() == points
    assert result["flags"][1] == flag
    if flag == "kinetics_blocked":
        assert result["reasons"]["kinetics"] == "the association is too fast"


# A fast site that loses most of the signal, plus a slow one or a constant offset
@pytest.mark.parametrize("k_off, flag", [(0.005, "kinetics_possible"), (0.0, "kinetics_blocked")])
def test_slow_phase_left_after_a_fast_one(k_off, flag):
    # Keep fast association resolved while testing the effect of the slow dissociation phase.
    fit, slow = (simulate(k, FAST["concentrations"], smax=smax, association_interval=0.05)
                 for k, smax in ((1.0, 70.0), (k_off, 30.0)))
    fit.assoc_lst = [a + b for a, b in zip(fit.assoc_lst, slow.assoc_lst)]
    fit.disso_lst = [a + b for a, b in zip(fit.disso_lst, slow.disso_lst)]
    assert analyzer(x=fit).classify_fittings()["x"]["flags"][1] == flag


# Added with AI assistance.
@pytest.mark.parametrize("smax, flags, reason", [
    (8.0, ["steady_state_blocked", "kinetics_blocked"], "the highest concentration has too little association signal"),
    (9.0, ["steady_state_blocked", "kinetics_blocked"], WEAK_ASSOCIATION_REASON),
    (12.0, ["steady_state_blocked", "kinetics_possible"], None),
    (18.0, ["steady_state_possible", "kinetics_possible"], None),
])
def test_association_signal_threshold(smax, flags, reason):
    # Only one and two doses pass equilibrium at Smax 9 and 12, respectively.
    # The end signal at smax 9 clears the 30x gate, while its rise misses the 25x gate.
    fit = simulate(k_off=0.01, k_on=0.02, concentrations=MEDIUM["concentrations"], smax=smax)
    result = analyzer(x=fit).classify_fittings()["x"]
    assert result["flags"] == flags
    assert result["reasons"].get("kinetics") == reason


@pytest.mark.parametrize("lower_dose_rise, highest_dose_rise, expected", [
    (0.15, 0.20, "kinetics_blocked"),
    (0.35, 0.20, "kinetics_blocked"),
    (0.15, 0.35, "kinetics_possible"),
])
def test_weak_association_uses_one_second_noise_at_highest_dose(lower_dose_rise, highest_dose_rise, expected):
    # Slowly varying noise gives small differences between adjacent samples even when
    # the points about one second apart differ enough to make the rise hard to resolve.
    n = np.arange(600)
    time = 0.2 * n + 0.025 * np.sin(n)
    noise = 0.012 * np.sin(2 * np.pi * time / 4)
    assoc = [baseline + height * (-np.expm1(-time / 15)) + noise
             for baseline, height in [(0.3, lower_dose_rise), (0.6, highest_dose_rise)]]
    elapsed = np.arange(0, 180, 0.2)
    disso = [np.median(trace[-5:]) * np.exp(-elapsed / 40) for trace in assoc]
    fit = KineticsFitter([time, time], assoc, [0.1, 1.0],
                         [time[-1] + elapsed + 0.2] * 2, disso, name_lst=["x"])

    late = (time >= 0.75 * time[-1]) & (time <= 0.95 * time[-1])
    top_rise = np.median(assoc[-1][late]) - np.median(assoc[-1][:5])
    assert top_rise > 25 * successive_noise(assoc[-1])
    result = analyzer(x=fit).classify_fittings()["x"]
    assert result["flags"] == ["steady_state_possible", expected]
    assert result["reasons"].get("kinetics") == (
        WEAK_ASSOCIATION_REASON if expected == "kinetics_blocked" else None
    )


# Added with AI assistance.
@pytest.mark.parametrize('response, flag, kinetics_flag', [
    (50, 'warn', 'kinetics_possible'),
    (42, 'fail', 'kinetics_blocked'),
])
def test_only_failed_mck_dissociation_dose_inversion_blocks_kinetics(response, flag, kinetics_flag):
    """A dose-order warning is visible without stopping kinetic or steady-state fitting."""
    fit = simulate(k_off=0.05, concentrations=[0.05, 0.5, 1.0])
    fit.disso_lst = [np.full_like(trace, level) for trace, level in zip(fit.disso_lst, (0, 60, response))]
    kinetics = analyzer(x=fit)

    result = kinetics.classify_fittings()['x']

    assert result['flags'] == ['steady_state_possible', kinetics_flag]
    reason = {'kinetics': 'the highest concentration has a lower early dissociation response'}
    assert result['reasons'] == (reason if flag == 'fail' else {})
    assert result['dose_order_inversion']['flag'] == flag
    assert result['dose_order_inversion'] == kinetics.check_dose_order_inversion()['x']


def test_dose_inversion_in_group_without_global_highest_dose_blocks_kinetics():
    """A failure in the second group takes precedence over an earlier warning."""
    fit = simulate(k_off=0.05, concentrations=[10, 2, 5, 1])
    fit.smax_id = [0, 1, 0, 1]
    fit.disso_lst = [np.full_like(trace, level) for trace, level in zip(fit.disso_lst, (64, 40, 80, 60))]
    kinetics = analyzer(x=fit)

    result = kinetics.classify_fittings()['x']

    assert result['flags'][1] == 'kinetics_blocked'
    assert 'Smax group 1' in result['reasons']['kinetics']
    check = result['dose_order_inversion']
    assert check == kinetics.check_dose_order_inversion()['x']
    assert [group['flag'] for group in check['groups']] == ['warn', 'fail']
    assert check['flag'] == 'fail' and check['smax_id'] == 1
    assert check['highest_concentration_micromolar'] == 2
    assert check['comparison_concentration_micromolar'] == 1


def test_data_without_dissociation_or_with_few_points():
    association_only = simulate(**MEDIUM)
    association_only.disso_lst = association_only.time_disso_lst = None
    short = simulate(**MEDIUM)
    short.assoc_lst = [y[:9] for y in short.assoc_lst]
    results = analyzer(association_only=association_only, short=short, solution=object()).classify_fittings()
    assert {name: r["flags"] for name, r in results.items()} == {
        "association_only": ["steady_state_possible", "kinetics_possible"],
        "short": ["steady_state_blocked", "kinetics_blocked"]}


# The slope is relative to the final signal and the duration. The wiggle is the noise.
@pytest.mark.parametrize("slope, wiggle, flag", [
    (0.0, 0.15, "pass"),  # already on the plateau at the first point
    (0.4, 0.0, "pass"),
    (0.6, 0.0, "warn"),
    (-0.6, 0.0, "warn"),
    (0.57, 0.15, "pass"),  # above the limit by less than the noise error
    (0.8, 0.15, "warn"),
])
def test_equilibrium_flag(slope, wiggle, flag):
    time = np.arange(0, 121.0)
    signal = 10 + slope * 10 / 120 * (time - 120) + wiggle * (-1) ** np.arange(121)
    curves = analyzer(x=KineticsFitter([time], [signal], [1.0], name_lst=["x"])).classify_fittings()["x"]["curves"]
    assert curves["Equilibrium flag"][0] == flag
    assert curves["Normalised slope"][0] == pytest.approx(abs(slope), abs=0.05)


# Added with AI assistance.
def _short_middle_dose(kd):
    """The middle dose stops after 2 s while the other doses run for 48 s."""
    doses = [0.10, 0.35, 1.40]
    t = np.arange(241) / 5
    times = [t, t[:11], t]
    wash = np.arange(0., 80., 2.)
    signals = [
        one_site_association_analytical(time, 0, 5., 0.02, kd, dose)
        for time, dose in zip(times, doses)
    ]
    return KineticsFitter(
        times, signals, doses, [wash + time[-1] for time in times],
        [signal[-1] * np.exp(-0.02 * wash) for signal in signals], cycle_id=(None,) * 3,
    )


@pytest.mark.parametrize("region", ["association", "association_dissociation"])
@pytest.mark.parametrize("kd, bound", [(0.01, "lower"), (0.30, "upper")])
def test_mck_ignores_bound_limited_steady_state_kd_for_kinetic_start(region, kd, bound):
    fit = _short_middle_dose(kd)
    analysis = analyzer(sample=fit)
    if bound == "upper":
        # The temporary estimate survives even though QC skipped the reported fit.
        with pytest.warns(UserWarning, match="steady-state fit skipped"):
            analysis.submit_steady_state_fitting()
        assert not fit.fit_results and fit.Kd_ss / 700 > kd
    else:
        fit.fit_steady_state_one_site()
        checks = analysis.check_parameter_bounds(kind="steady_state")["sample"]
        assert checks["parameters"].iloc[0]["Near bound"] == bound
        assert fit.Kd_ss * 700 < kd
        saved = fit.fit_params_ss.copy()
    estimate = fit.Kd_ss
    factor = fit.Smax_upper_bound_factor

    good, bad = analysis.submit_kinetics_fitting(
        fitting_region=region, shared_smax=True, compute_k_obs=False,
    )

    assert good == [fit] and not bad
    assert fit.p0[0] == pytest.approx(0.35)
    assert fit.low_bounds[0] == pytest.approx(0.35 / (700 if region == "association" else 1000))
    assert fit.high_bounds[0] == pytest.approx(0.35 * 700)
    np.testing.assert_allclose(fit.params, [kd, 0.02, 5.], rtol=1e-5)
    assert analysis.postfit_qc_results["sample"]["flag"] == "pass"
    assert fit.Kd_ss == estimate and fit.Smax_upper_bound_factor == factor
    if bound == "lower":
        fit.restore_fit_result("steady_state_one_site")
        pd.testing.assert_frame_equal(fit.fit_params_ss, saved)
        assert fit.Kd_ss == estimate
    else:
        assert "steady_state_one_site" not in fit.fit_results


def test_mck_manual_kd_overrides_bound_flag_and_restoring_fit_restores_flag():
    fit = _short_middle_dose(0.30)
    analysis = analyzer(sample=fit)
    fit.fit_steady_state_one_site()
    fit.save_fit_result("original")
    estimate = fit.Kd_ss
    # Explicitly requesting the same value must still count as a manual choice.
    fit.Kd_ss = estimate
    analysis.submit_kinetics_fitting(fitting_region="association", compute_k_obs=False)
    assert fit.p0[0] == estimate
    assert analysis.postfit_qc_results["sample"]["flag"] == "fail"

    fit.Kd_ss = 0.8
    fit.fit_one_site_association()
    assert fit.p0[0] == 0.8
    fit.restore_fit_result("original")
    fit.fit_one_site_association()
    assert fit.p0[0] == pytest.approx(0.35)
    assert fit.Kd_ss == estimate


def test_mck_reuses_interior_steady_state_estimate():
    fit = simulate(**MEDIUM)
    fit.fit_steady_state_one_site()
    estimate = fit.Kd_ss
    assert not np.isclose(estimate, np.median(fit.lig_conc_lst))
    fit.fit_one_site_association()
    assert fit.p0[0] == estimate


@pytest.mark.parametrize("fraction, fallback", [(0.995, True), (0.98, False)])
def test_mck_two_site_kd_uses_final_bound_with_default_tolerance(monkeypatch, fraction, fallback):
    from pykingenie import fitter_surface

    original = fitter_surface.re_fit

    def controlled_upper_bound(*args, **kwargs):
        result, cov, predictions, low, high = original(*args, **kwargs)
        high = np.array(high, copy=True)
        high[0] = result[0] / fraction
        return result, cov, predictions, low, high

    monkeypatch.setattr(fitter_surface, "re_fit", controlled_upper_bound)
    fit = simulate(**MEDIUM)
    fit.fit_steady_state_two_site()
    median = np.median(fit.lig_conc_lst)
    assert not np.isclose(fit.Kd_ss, median)
    start, _, _ = fit.get_k_off_initial_guess()
    assert start[0] == pytest.approx(median if fallback else fit.Kd_ss)


@pytest.mark.parametrize(("region", "fit_key"), [
    ("association", "one_site_association"),
    ("association_dissociation", "one_site_association_and_dissociation"),
])
def test_mck_kinetics_starts_with_no_steady_state_guess_when_qc_allows_it(region, fit_key):
    kd, koff, smax = 0.30, 0.02, 5.0
    doses = [0.10, 0.35, 1.40]
    assoc_time = np.arange(0.0, 8.0, 0.2)
    disso_time = np.arange(0.0, 90.0, 0.5)
    associations = [
        one_site_association_analytical(assoc_time, 0, smax, koff, kd, dose)
        for dose in doses
    ]
    dissociations = [signal[-1] * np.exp(-koff * disso_time) for signal in associations]
    fitter = KineticsFitter(
        [assoc_time] * 3, associations, doses, [disso_time + 8.0] * 3, dissociations,
        cycle_id=(None,) * 3,
    )
    kinetics = analyzer(sample=fitter)
    assert kinetics.classify_fittings()["sample"]["flags"] == ["steady_state_blocked", "kinetics_possible"]

    successful, failed = kinetics.submit_kinetics_fitting(
        fitting_region=region, shared_smax=True, compute_k_obs=False,
    )

    assert successful == [fitter] and not failed
    assert fitter.p0[0] == pytest.approx(np.median(doses))
    assert fitter.Kd == pytest.approx(kd)
    assert fitter.k_off == pytest.approx(koff)
    assert fitter.Kd_ss is None and fitter.fit_params_ss is None
    assert set(fitter.fit_results) == {fit_key}
    assert kinetics.postfit_qc_results["sample"]["flag"] == "pass"


@pytest.mark.parametrize(("model", "region", "small_smax"), [
    ("one_to_one", "association", 0.30),
    ("one_to_one", "association_dissociation", 0.30),
    ("one_to_one_mtl", "association_dissociation", 0.01),
])
def test_one_to_one_recovers_a_small_local_smax_in_a_group(model, region, small_smax):
    kd, koff, ktr = 0.30, 0.02, 0.2
    doses, local_smax = [0.10, 0.35, 1.40], [small_smax, 5.0, 5.0]
    assoc_time = np.arange(51.0)
    disso_time = np.arange(0.0, 90.0, 0.5)
    rng = np.random.default_rng(92)
    associations, dissociations = [], []
    for dose, smax in zip(doses, local_smax, strict=True):
        if model == "one_to_one_mtl":
            binding = one_site_mass_transport_association_analytical(
                assoc_time, 0, dose, kd, koff, ktr, smax,
            )
            decay = one_site_mass_transport_dissociation_analytical(
                disso_time, binding[-1], kd, koff, ktr, smax,
            )
        else:
            binding = one_site_association_analytical(assoc_time, 0, smax, koff, kd, dose)
            decay = binding[-1] * np.exp(-koff * disso_time)
        noise = 0.001 * min(smax, 1.0)
        associations.append(binding + rng.normal(0, noise, len(binding)))
        dissociations.append(decay + rng.normal(0, noise, len(decay)))

    fitter = KineticsFitter(
        [assoc_time] * 3, associations, doses, [disso_time + 51.0] * 3, dissociations,
        smax_id=[0, 0, 0], cycle_id=(None,) * 3,
    )
    kinetics = analyzer(sample=fitter)
    assert "kinetics_possible" in kinetics.classify_fittings()["sample"]["flags"]

    successful, failed = kinetics.submit_kinetics_fitting(
        fitting_model=model, fitting_region=region, shared_smax=False, compute_k_obs=False,
    )

    assert successful == [fitter] and not failed
    assert fitter.Kd == pytest.approx(kd, rel=0.01)
    assert fitter.k_off == pytest.approx(koff, rel=0.01)
    np.testing.assert_allclose(fitter.Smax, local_smax, rtol=0.01)
    assert np.isfinite(fitter.fit_params_kinetics_error.Smax).all()
    assert kinetics.postfit_qc_results["sample"]["flag"] == "pass"

    fitter.calculate_ci95()
    ci = fitter.fit_params_kinetics_ci95
    parameters = [fitter.Kd, fitter.k_off]
    if model == "one_to_one_mtl":
        estimated_ktr = fitter.fit_params_kinetics["Ktr"].iloc[0]
        assert estimated_ktr == pytest.approx(ktr, rel=0.01)
        parameters.append(estimated_ktr)
    assert (ci["95% CI lower"] < parameters).all()
    assert (ci["95% CI upper"] > parameters).all()


# Added with AI assistance.
@pytest.mark.parametrize("mode", ["association", "joint", "transport"])
def test_unresolved_local_smax_keeps_the_fit_and_loses_only_its_covariance(mode):
    kd, koff, ktr = 0.3, 0.02, 0.2
    ta, td = np.arange(51.), np.arange(0., 90., 0.5)
    doses = [0.1, 0.35, 1.4]
    capacities = [5., 1. if mode == "association" else 1e-14, 5.]
    assoc, disso = [], []
    for dose, cap in zip(doses, capacities, strict=True):
        if mode == "transport":
            rise = one_site_mass_transport_association_analytical(ta, 0, dose, kd, koff, ktr, cap)
            wash = one_site_mass_transport_dissociation_analytical(td, rise[-1], kd, koff, ktr, cap)
        else:
            rise = one_site_association_analytical(ta, 0, cap, koff, kd, dose)
            wash = rise[-1] * np.exp(-koff * td)
        assoc.append(rise)
        disso.append(wash)

    # Nonzero RSS without moving the optimum. At t=0 every trace starts empty.
    assoc[0][0] += 0.001
    args = [assoc, [ta] * 3, doses]
    opts = dict(smax_idx=[0] * 3, shared_smax=False)
    if mode == "association":
        # Linear Smax stays observable at tiny values. Keep only t=0 for trace 2.
        solver = fitting_surface.fit_one_site_association
        opts["mask_lst"] = [ta >= 0, ta == 0, ta >= 0]
    else:
        args.extend([disso, [td + 51.] * 3])
        solver = (fitting_surface.fit_one_site_assoc_and_disso_ktr if mode == "transport"
                  else fitting_surface.fit_one_site_assoc_and_disso)
    p0 = [kd, koff] + ([ktr] if mode == "transport" else []) + capacities
    params, cov, *_ = solver(*args, p0, [1e-16] * len(p0), [10.] * len(p0), **opts)
    np.testing.assert_allclose(params, p0, rtol=1e-8, atol=0.)
    assert np.isnan(cov[-2]).all() and np.isnan(cov[:, -2]).all()
    retained = np.delete(np.delete(cov, -2, axis=0), -2, axis=1)
    assert np.isfinite(retained).all()
    assert (np.diag(retained) > 0).all()


# Added with AI assistance.
@pytest.mark.parametrize("region", ["association", "association_dissociation"])
@pytest.mark.filterwarnings("ignore:Covariance of the parameters could not be estimated")
def test_kinetics_recovers_when_only_two_rising_wash_readings_remain(region):
    kd, koff, smax = 0.30, 0.02, 5.0
    doses = [0.10, 0.35, 1.40]
    assoc_time = np.arange(51.)
    wash_times = [np.arange(52) / 10, np.arange(4.), np.arange(4.)]
    clean = [
        one_site_association_analytical(assoc_time, 0, smax, koff, kd, dose)
        for dose in doses
    ]
    rng = np.random.default_rng(2)
    signals = [y + rng.normal(0., 0.003, len(y)) for y in clean]
    washes = [
        y[-1] * np.exp(-koff * t) + rng.normal(0., 0.003, len(t))
        for y, t in zip(clean, wash_times, strict=True)
    ]
    # Only the lowest dose retains readings at 5.0 and 5.1 s. Noise reverses their order.
    assert washes[0][-1] > washes[0][-2]
    fit = KineticsFitter(
        [assoc_time] * 3, signals, doses, [t + 51 for t in wash_times], washes,
        cycle_id=(None,) * 3, trim_time=5,
    )
    analysis = analyzer(sample=fit)
    good, bad = analysis.submit_kinetics_fitting(
        fitting_region=region, shared_smax=True, compute_k_obs=False,
    )
    assert good == [fit] and not bad
    assert (fit.p0[1], fit.low_bounds[1], fit.high_bounds[1]) == (0.01, 1e-7, 10.)
    np.testing.assert_allclose(fit.params, [kd, koff, smax], rtol=0.005)
    assert analysis.postfit_qc_results["sample"]["flag"] == "pass"
    if region == "association_dissociation":
        assert [len(y) for y in fit.signal_disso_fit] == [52, 4, 4]


@pytest.mark.parametrize("region", ["association", "association_dissociation"])
@pytest.mark.parametrize("has_usable_dissociation", [True, False], ids=["partial-dissociation", "no-dissociation"])
def test_kinetics_fits_when_trimming_removes_dissociation_samples(region, has_usable_dissociation):
    kd, koff, smax = 0.30, 0.02, 5.0
    doses = [0.10, 0.35, 1.40]
    assoc_time = np.arange(51.0)
    short_disso, long_disso = np.arange(4.0), np.arange(0.0, 90.0, 0.5)
    disso_times = [short_disso] + [long_disso if has_usable_dissociation else short_disso] * 2
    associations = [
        one_site_association_analytical(assoc_time, 0, smax, koff, kd, dose)
        for dose in doses
    ]
    dissociations = [signal[-1] * np.exp(-koff * time)
                     for signal, time in zip(associations, disso_times, strict=True)]
    # These samples are fully trimmed and could bias the fit if they were included.
    dissociations[0] += 0.5
    fitter = KineticsFitter(
        [assoc_time] * 3, associations, doses, [time + 51.0 for time in disso_times], dissociations,
        cycle_id=(None,) * 3, trim_time=5,
    )
    kinetics = analyzer(sample=fitter)
    assert kinetics.classify_fittings()["sample"]["flags"][1] == "kinetics_possible"

    successful, failed = kinetics.submit_kinetics_fitting(
        fitting_region=region, shared_smax=True, compute_k_obs=False,
    )

    assert successful == [fitter] and not failed
    assert fitter.p0[1] == pytest.approx(koff if has_usable_dissociation else 0.01)
    assert fitter.Kd == pytest.approx(kd)
    assert fitter.k_off == pytest.approx(koff)
    assert set(fitter.fit_results) == {fitter.active_fit_result}
    assert kinetics.postfit_qc_results["sample"]["flag"] == "pass"
    if region == "association_dissociation":
        assert [len(signal) for signal in fitter.signal_disso_fit] == list(map(len, disso_times))


@pytest.mark.parametrize("short_points", [4, 0], ids=["fully-trimmed", "empty"])
def test_dissociation_only_fit_keeps_trace_order_when_a_trace_has_no_fit_points(short_points):
    kd, koff, smax = 0.30, 0.02, 5.0
    doses = [0.10, 0.35, 1.40]
    assoc_time = np.arange(51.0)
    long_disso = np.arange(0.0, 90.0, 0.5)
    disso_times = [long_disso, np.arange(float(short_points)), long_disso]
    associations = [
        one_site_association_analytical(assoc_time, 0, smax, koff, kd, dose)
        for dose in doses
    ]
    rng = np.random.default_rng(32)
    dissociations = [
        signal[-1] * np.exp(-koff * time) + rng.normal(0, 0.002, len(time))
        for signal, time in zip(associations, disso_times, strict=True)
    ]
    dissociations[1] += 0.5
    fitter = KineticsFitter(
        [assoc_time] * 3, associations, doses, [time + 51.0 for time in disso_times], dissociations,
        cycle_id=(None,) * 3, trim_time=5,
    )
    kinetics = analyzer(sample=fitter)
    assert "kinetics_possible" in kinetics.classify_fittings()["sample"]["flags"]

    successful, failed = kinetics.submit_kinetics_fitting(fitting_region="dissociation")

    assert successful == [fitter] and not failed
    assert fitter.k_off == pytest.approx(koff, abs=1e-4)
    np.testing.assert_array_equal(fitter.fit_params_kinetics["Concentration [µM]"], doses)
    assert len(fitter.params) == 3  # Shared k_off and the two fitted S0 values.
    assert fitter.fit_params_kinetics["S0"].isna().tolist() == [False, True, False]
    assert fitter.fit_params_kinetics_error["S0"].isna().tolist() == [False, True, False]
    assert fitter.fit_params_kinetics_bounds["Parameter"].tolist() == [
        "k_off [1/s]", "S0 (0.1 µM)", "S0 (1.4 µM)",
    ]
    assert len(fitter.signal_disso_fit[1]) == short_points
    assert np.isnan(fitter.signal_disso_fit[1]).all()
    assert kinetics.postfit_qc_results["sample"]["flag"] == "pass"
    qc = kinetics.check_kinetics_fit_rmse()["sample"]["traces"]
    assert qc["Trace"].tolist() == [1, 2, 3]
    assert qc["Fitted points"].tolist() == [170, 0, 170]
    assert qc["Flag"].tolist() == ["pass", "not_evaluated", "pass"]

    fitter.calculate_ci95()
    lower, upper = fitter.fit_params_kinetics_ci95.loc[0, ["95% CI lower", "95% CI upper"]]
    assert lower < fitter.k_off < upper
    fitter.calc_leave_one_out_errors()
    assert fitter.k_off_loo == pytest.approx([koff, koff], abs=1e-4)
    assert fitter.compare_saved_fits()["Parameter count"].tolist() == [3]

    with pytest.raises(ValueError, match="two distinct retained times"):
        fitter.fit_one_site_dissociation(time_limit=5)
    assert fitter.active_fit_result == "one_site_dissociation"
    assert fitter.k_off_loo == pytest.approx([koff, koff], abs=1e-4)
    assert fitter.fit_params_kinetics_ci95.loc[0, "95% CI lower"] == lower


def test_dissociation_only_submission_reports_when_all_points_are_trimmed():
    fitter = simulate(**MEDIUM)
    fitter.trim_time = 250
    kinetics = analyzer(sample=fitter)
    assert "kinetics_blocked" in kinetics.classify_fittings()["sample"]["flags"]

    with pytest.warns(UserWarning, match="sample: dissociation-only fit failed.*two distinct retained times"):
        successful, failed = kinetics.submit_kinetics_fitting(fitting_region="dissociation", force=True)

    assert not successful and failed == [fitter]
    assert fitter.active_fit_result is None
    assert kinetics.postfit_qc_results == {}


# Kinetics needs a starting Kd, but data out of equilibrium must not report a steady-state fit.
def test_prefit_rejection_on_resubmission_removes_only_the_skipped_kinetics():
    strong = simulate(**MEDIUM)
    weak = simulate(**MEDIUM, smax=25.0)
    strong.names, weak.names = ["strong"], ["weak"]
    kinetics = analyzer(strong=strong, weak=weak)
    assert kinetics.submit_kinetics_fitting() == ([strong, weak], [])
    kinetics.get_fitting_results()
    previous = weak.create_export_df(type="fit")
    raw = kinetics.create_export_df()
    saved_key = weak.active_fit_result

    kinetics.set_prefit_qc(weak_association_min_signal_to_noise=40)
    with pytest.warns(UserWarning, match="weak: kinetics fit skipped"):
        assert kinetics.submit_kinetics_fitting() == ([strong], [weak])

    assert weak.active_fit_result is None
    assert weak.fit_params_kinetics is None
    assert not hasattr(weak, "k_obs")
    assert set(kinetics.postfit_qc_results) == {"strong"}
    assert set(kinetics.classify_kinetics_fits()) == {"strong"}
    assert set(kinetics.fit_params_kinetics_all["Name"]) == {"strong"}
    pd.testing.assert_frame_equal(kinetics.get_fitting_results(), kinetics.fit_params_kinetics_all)
    expected = strong.create_export_df(type="fit").assign(Fitting="strong")
    pd.testing.assert_frame_equal(kinetics.create_export_df(type="fit"), expected)
    pd.testing.assert_frame_equal(kinetics.create_export_df(), raw)

    weak.restore_fit_result(saved_key)
    pd.testing.assert_frame_equal(weak.create_export_df(type="fit"), previous)
    assert set(kinetics.get_fitting_results()["Name"]) == {"strong", "weak"}
    assert set(kinetics.postfit_qc_results) == {"strong"}


def test_fully_blocked_kinetics_returns_empty_table_and_preserves_steady_state():
    fast = simulate(**FAST)
    kinetics = analyzer(fast=fast)
    kinetics.submit_steady_state_fitting()
    steady = fast.fit_params_ss.copy()
    with pytest.warns(UserWarning, match="fast: kinetics fit skipped"):
        assert kinetics.submit_kinetics_fitting() == ([], [fast])
    pd.testing.assert_frame_equal(fast.fit_params_ss, steady)
    assert fast.active_fit_result == "steady_state_one_site"
    assert kinetics.get_fitting_results().empty
    assert kinetics.fit_params_kinetics_all.empty
    assert kinetics.create_export_df(type="fit").empty


def test_only_allowed_fits_run():
    fits = {"slow": simulate(**SLOW), "medium": simulate(**MEDIUM), "fast": simulate(**FAST),
            "none": simulate(**{**MEDIUM, "smax": 0.0})}
    kinetics = analyzer(**fits)

    with pytest.warns(UserWarning, match="steady-state fit skipped") as record:
        kinetics.submit_steady_state_fitting()
    assert sorted(str(w.message).split(":")[0] for w in record) == ["none", "slow"]
    assert [name for name, f in fits.items() if f.fit_params_ss is not None] == ["medium", "fast"]
    assert fits["slow"].fit_results == {} and fits["slow"].Kd_ss is not None
    assert fits["none"].Kd_ss is None

    with pytest.warns(UserWarning, match="kinetics fit skipped") as record:
        fitted, failed = kinetics.submit_kinetics_fitting()
    assert sorted(str(w.message).split(":")[0] for w in record) == ["fast", "none"]
    assert fitted == [fits["slow"], fits["medium"]]
    assert failed == [fits["fast"], fits["none"]]
    assert fits["medium"].fit_params_kinetics["k_off [1/s]"].iloc[0] == pytest.approx(0.05, rel=0.05)
    assert fits["fast"].fit_params_kinetics is None


@pytest.mark.parametrize("large_loss_noise, large_loss_flag, kinetics_flag", [
    (0.2, "pass", "kinetics_possible"),
    (8.0, "not_evaluated", "kinetics_blocked"),
])
def test_fast_association_exception_requires_the_large_drop_to_pass_decay_qc(
    large_loss_noise, large_loss_flag, kinetics_flag
):
    fit = simulate(0.001, [4.0, 6.0, 10.0, 10.0])
    rng = np.random.default_rng(21)
    # Only the first replicate of the top dose loses more than half its signal.
    for index, remaining, noise in ((1, 1 / 3, 0.2), (2, 1 / 3, large_loss_noise), (3, 0.75, 0.2)):
        time = np.linspace(0, 1, len(fit.disso_lst[index]))
        end = np.median(fit.assoc_lst[index][-5:])
        fit.disso_lst[index] = end * remaining ** time + rng.normal(0, noise, len(time))

    kinetics = analyzer(x=fit)
    top = kinetics.check_fast_decay()["x"]["curves"].iloc[-2:]
    assert top["Flag"].tolist() == [large_loss_flag, "pass"]
    assert (top["Dissociation end"] <= top["Association end"] / 2).tolist() == [True, False]

    result = kinetics.classify_fittings()["x"]
    assert result["flags"][1] == kinetics_flag
    if kinetics_flag == "kinetics_blocked":
        assert result["reasons"]["kinetics"] == "the association is too fast"


def test_force_fits_everything():
    fit = simulate(**FAST)
    kinetics = analyzer(x=fit)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        kinetics.submit_steady_state_fitting(force=True)
        assert kinetics.submit_kinetics_fitting(force=True) == ([fit], [])
    assert not [w for w in record if "skipped" in str(w.message)]


@pytest.mark.parametrize("dose_index, ramp, noise, blocked", [
    (2, 0.30, 0.0, True),
    (0, 0.30, 0.0, False),  # Rise at a lower dose.
    (2, 0.00, 0.0, False),
    (2, 0.12, 0.0, False),  # Median rise below 10% of the association end.
    (2, 0.30, 0.10, False),  # Median rise below five times the noise.
])
def test_rising_dissociation_multi_cycle(dose_index, ramp, noise, blocked):
    fit = simulate(0.01, [0.5, 1.5, 5.0])
    end = np.median(fit.assoc_lst[dose_index][-5:])
    n = len(fit.disso_lst[dose_index])
    trend = ramp * np.linspace(0, 1, n)
    wiggle = np.random.default_rng(45).normal(0, noise, n)
    fit.disso_lst[dose_index] = end * (1 + trend + wiggle)

    result = analyzer(x=fit).classify_fittings()["x"]
    assert result["flags"][1] == ("kinetics_blocked" if blocked else "kinetics_possible")
    if blocked:
        assert result["reasons"]["kinetics"] == "the signal rises during dissociation"


RAMP_TIME = np.arange(100.0)


@pytest.mark.parametrize("time_assoc, time_disso, disso, rises", [
    ([[0.0]], [RAMP_TIME], [np.linspace(0, 10, 100)], True),
    ([[]], [RAMP_TIME], [np.linspace(0, 10, 100)], False),  # No association start time.
    ([[0.0]], [RAMP_TIME], [np.linspace(0, 10, 99)], False),  # Time and signal differ in length.
    ([[0.0]], [RAMP_TIME], [np.r_[np.linspace(0, 10, 99), np.nan]], True),  # Enough finite observations remain.
    ([[0.0]], [np.arange(6.0)], [np.linspace(0, 10, 6)], False),  # Too few samples per window.
])
def test_rising_dissociation_skips_unusable_curves(time_assoc, time_disso, disso, rises):
    """A rising single-cycle curve is flagged, unless its data cannot be evaluated."""

    fit = SimpleNamespace(is_single_cycle=True, time_assoc_lst=time_assoc,
                          time_disso_lst=time_disso, disso_lst=disso)
    checks = pd.DataFrame({"Equilibrium flag": ["reached"], "Association end": [10.0]})
    assert has_rising_dissociation(fit, checks) is rises


# The lowest concentrations of a slower binder are still rising.
MIXED = {"k_off": 0.005, "concentrations": [0.02, 0.04, 0.4, 1.2, 4]}


def test_curves_that_do_not_level_off_are_left_out():
    fit = simulate(**MIXED)
    kinetics = analyzer(x=fit)
    result = kinetics.classify_fittings()["x"]
    assert result["flags"] == ["steady_state_possible", "kinetics_possible"]
    excluded = result["excluded_curves"]
    assert excluded == [1, 2]

    with pytest.warns(UserWarning, match="left out of the steady-state fit.*: 1, 2"):
        kinetics.submit_steady_state_fitting()
    assert np.isnan(fit.signal_ss_fit[0][:2]).all() and np.isfinite(fit.signal_ss_fit[0][2:]).all()
    assert len(fit.assoc_lst) == len(fit.signal_ss[0]) == len(fit.lig_conc_lst_per_id[0]) == 5

    others = KineticsFitter(fit.time_assoc_lst[2:], fit.assoc_lst[2:], fit.lig_conc_lst[2:],
                            fit.time_disso_lst[2:], fit.disso_lst[2:], name_lst=["x"])
    others.fit_steady_state_one_site()
    assert fit.Kd_ss == pytest.approx(others.Kd_ss)
    # The saved fit is scored only with the curves that were fitted
    assert fit.compare_saved_fits()["Reduced χ²"].iloc[0] == pytest.approx(
        others.compare_saved_fits()["Reduced χ²"].iloc[0])

    assert kinetics.submit_kinetics_fitting() == ([fit], [])
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        kinetics.submit_steady_state_fitting(force=True)
    assert not [w for w in record if "left out" in str(w.message)]
    assert np.isfinite(fit.signal_ss_fit[0]).all()


def test_unevaluated_and_rising_curves_have_distinct_steady_state_exclusions():
    fit = simulate(0.005, [0.001, 0.04, 0.4, 1.2, 4.0])
    panel = analyzer(x=fit)
    qc = panel.classify_fittings()["x"]
    assert qc["curves"]["Equilibrium flag"].tolist() == ["not_evaluated", "warn", "pass", "pass", "pass"]
    assert qc["excluded_curves"] == [1, 2]
    assert qc["saturation"]["Lowest concentration [µM]"].item() == 0.4

    with pytest.warns(UserWarning, match="equilibrium was not confirmed: 1, 2"):
        row = panel.submit_steady_state_fitting(return_report=True)["datasets"]["x"]
    assert row["fit_status"] == "converged" and row["fitted_curves"] == 3
    assert row["exclusion_details"] == [
        {"trace": 1, "reason": "Equilibrium could not be evaluated"},
        {"trace": 2, "reason": "Association did not reach equilibrium"},
    ]
    assert np.isnan(fit.signal_ss_fit[0]).tolist() == [True, True, False, False, False]
    assert panel.check_steady_state_fit_rmse()["x"]["groups"]["Fitted points"].item() == 3
    assert panel.submit_kinetics_fitting(return_report=True)["datasets"]["x"]["fitted_curves"] == 5
    assert panel.get_surface_submissions("steady_state")["x"]["exclusion_details"] == row["exclusion_details"]


def test_unevaluated_low_dose_cannot_hide_saturation():
    panel = analyzer(x=simulate(0.05, [0.001, 0.01, 10, 20, 40, 80, 160]))
    qc = panel.classify_fittings()["x"]
    assert qc["excluded_curves"] == [1, 2]
    assert qc["saturation"]["Flag"].item() == "saturated"
    assert "upper limit" in qc["reasons"]["steady_state"]


def test_each_smax_group_needs_a_curve_that_levels_off():
    def grouped(smax_id):
        fit = simulate(**MIXED)
        return KineticsFitter(fit.time_assoc_lst, fit.assoc_lst, fit.lig_conc_lst, fit.time_disso_lst,
                              fit.disso_lst, smax_id=smax_id, name_lst=["x", "y"])

    # In good, the group with the two highest concentrations is not all saturated
    good, bad = grouped([0, 1, 0, 1, 0]), grouped([0, 0, 1, 1, 1])
    kinetics = analyzer(good=good, bad=bad)
    flags = {name: r["flags"][0] for name, r in kinetics.classify_fittings().items()}
    assert flags == {"good": "steady_state_possible", "bad": "steady_state_blocked"}

    with pytest.warns(UserWarning):
        kinetics.submit_steady_state_fitting()
    assert [np.isnan(signal).tolist() for signal in good.signal_ss_fit] == [[True, False, False], [True, False]]
    assert bad.fit_params_ss is None


def test_steady_state_plots_with_curves_left_out():
    fit = simulate(**MIXED)
    kinetics = analyzer(x=fit)
    with pytest.warns(UserWarning):
        kinetics.submit_steady_state_fitting()

    concentrations = fit.lig_conc_lst_per_id[0]
    signals = fit.signal_ss[0]
    figure = plot_steady_state(kinetics, plot_fit=True)
    included, excluded = [trace for trace in figure.data if trace.mode == "markers"]
    assert excluded.name == "Excluded (equilibrium unconfirmed)"
    assert excluded.marker.symbol == "x"
    np.testing.assert_equal(np.asarray(excluded.x), concentrations[:2])
    np.testing.assert_equal(np.asarray(excluded.y), signals[:2])
    np.testing.assert_equal(np.asarray(included.x), concentrations[2:])

    grid = plotting_xy.plot_steady_state(kinetics)
    included, excluded = grid.figures[0].traces
    assert excluded.name == "Excluded (equilibrium unconfirmed)"
    assert excluded.style["symbol"] == "x"
    np.testing.assert_equal(excluded.x.values, concentrations[:2])
    np.testing.assert_equal(excluded.y.values, signals[:2])
    np.testing.assert_equal(included.x.values, concentrations[2:])
    assert "Excluded (equilibrium unconfirmed)" in grid.to_svg()
    plotting_xy.plot_steady_state_residuals(kinetics).to_html()


@pytest.mark.parametrize(("model", "fit_sigma", "evaluate", "parameters", "columns"), [
    ("one_site", False, steady_state_one_site, (5.0, 0.5), ("Smax", "Kd [µM]")),
    ("two_site", False, steady_state_two_site, (2.5, 5.0, 0.5), ("Rmax_PL", "Rmax_LPL", "Kd [µM]")),
    ("two_site", True, steady_state_two_site_cooperative, (2.5, 5.0, 0.5, 3.0),
     ("Rmax_PL", "Rmax_LPL", "Kd [µM]", "sigma")),
    ("two_site_heterogeneous_ligand", False, steady_state_two_site_heterogeneous_ligand,
     (5.0, 0.1, 3.0, 0.4), ("Rmax", "Kd1 [µM]", "Kd2 [µM]", "fraction_site1")),
])
def test_plotly_steady_state_draws_the_model_across_alternating_exclusions(model, fit_sigma, evaluate, parameters, columns):
    doses = np.geomspace(0.02, 15.0, 9)
    groups = [doses, doses[::-1] * 1.5]
    responses = [evaluate(groups[0], *parameters), 1.3 * evaluate(groups[1], *parameters)]
    time = np.arange(16.0)
    fit = KineticsFitter(
        [time] * (2 * len(doses)), [np.full_like(time, y) for y in np.concatenate(responses)],
        np.concatenate(groups).tolist(), smax_id=[0] * len(doses) + [1] * len(doses),
        name_lst=["sample_id_0", "sample_id_1"],
    )
    fit.steady_state_excluded = [2, 4, 6, 8, 10, 12, 14, 16, 18]
    fit.fit_steady_state(model=model, fit_sigma=fit_sigma)
    omitted = [np.isnan(predictions) for predictions in fit.signal_ss_fit]
    assert [mask.sum() for mask in omitted] == [4, 5]

    figure = plot_steady_state(analyzer(sample=fit), plot_fit=True)
    lines = [trace for trace in figure.data if trace.mode == "lines"]

    assert len(lines) == 2
    for group, line in enumerate(lines):
        x = np.asarray(line.x)
        assert x.size > len(doses)
        assert np.all(np.diff(x) > 0)
        np.testing.assert_allclose(x[[0, -1]], [groups[group].min(), groups[group].max()])
        fitted_parameters = fit.fit_params_ss.iloc[group][list(columns)]
        np.testing.assert_allclose(line.y, evaluate(x, *fitted_parameters))

    excluded = next(trace for trace in figure.data if trace.marker.symbol == "x")
    assert excluded.name == "Excluded (equilibrium unconfirmed)"
    assert excluded.marker.color == "#666666"
    np.testing.assert_allclose(excluded.x, np.concatenate([group[mask] for group, mask in zip(groups, omitted)]))
    np.testing.assert_allclose(excluded.y, np.concatenate([group[mask] for group, mask in zip(responses, omitted)]))
    assert [np.isnan(predictions).sum() for predictions in fit.signal_ss_fit] == [4, 5]


@pytest.mark.parametrize("fit_params", [
    None,
    pd.DataFrame({"Kd [µM]": [np.nan], "Smax": [4.0]}),
    pd.DataFrame({"Kd [µM]": ["unknown"], "Smax": [4.0]}),
    pd.DataFrame({"Kd1 [µM]": [0.1], "Kd2 [µM]": [3.0], "Rmax": [4.0], "fraction_site1": [1.2]}),
], ids=["missing-model-parameters", "incomplete-model-parameters", "non-numeric-kd", "invalid-fraction"])
def test_plotly_steady_state_connects_finite_saved_predictions_without_model_parameters(fit_params):
    fit = SimpleNamespace(
        names=["sample_id_0", "sample_id_1"],
        lig_conc_lst_per_id=[[4.0, 2.0, 0.0, 1.0], [1.0, 2.0]],
        signal_ss=[[4.0, 3.0, 0.0, 1.0], [1.0, 2.0]],
        signal_ss_fit=[[3.9, np.nan, 0.0, 1.1], [np.nan, 2.1]],
        fit_params_ss=fit_params,
    )
    kinetics = analyzer(sample=fit)
    figure = plot_steady_state(kinetics, plot_fit=True)

    line, = [trace for trace in figure.data if trace.mode == "lines"]
    np.testing.assert_array_equal(line.x, [1.0, 4.0])
    np.testing.assert_array_equal(line.y, [1.1, 3.9])
    hidden = plot_steady_state(kinetics)
    assert all(trace.mode == "markers" for trace in hidden.data)
    assert any(trace.name == "Excluded (equilibrium unconfirmed)" for trace in hidden.data)


@pytest.mark.parametrize(("fit_model", "sigma", "saved_sigma"), [
    ("steady_state_two_site_cooperative", None, 3.0),
    ("steady_state_two_site_cooperative", pd.NA, 3.0),
    ("steady_state_two_site_cooperative", 2.0, 3.0),
    # Even identical predictions at sigma=1 cannot supply a missing model parameter.
    ("steady_state_two_site_cooperative", None, 1.0),
    (None, None, 3.0),
], ids=["absent-sigma", "nullable-sigma", "changed-sigma", "explicit-model", "legacy-no-model"])
def test_plotly_uses_saved_predictions_for_incomplete_or_inconsistent_cooperative_fits(
        fit_model, sigma, saved_sigma):
    doses = np.array([2.0, 1.0, 0.5, 0.25])
    signals = steady_state_two_site_cooperative(doses, 2.5, 5.0, 0.5, saved_sigma)
    predictions = signals.copy()
    predictions[1] = np.nan
    table = pd.DataFrame({"Rmax_PL": [2.5], "Rmax_LPL": [5.0], "Kd [µM]": [0.5]})
    if sigma is not None:
        table["sigma"] = sigma
    fit = SimpleNamespace(
        names=["sample_id_0"], lig_conc_lst_per_id=[doses], signal_ss=[signals],
        signal_ss_fit=[predictions], fit_params_ss=table, fit_model=fit_model,
    )

    figure = plot_steady_state(analyzer(sample=fit), plot_fit=True)

    line, = [trace for trace in figure.data if trace.mode == "lines"]
    np.testing.assert_array_equal(line.x, doses[[3, 2, 0]])
    np.testing.assert_array_equal(line.y, signals[[3, 2, 0]])
    assert np.isnan(predictions[1])


def test_plotly_omits_the_line_when_only_the_blank_has_a_prediction():
    fit = SimpleNamespace(
        names=["sample_id_0"], lig_conc_lst_per_id=[[0.0, 0.5, 1.0]],
        signal_ss=[[0.0, 1.0, 1.5]], signal_ss_fit=[[0.0, np.nan, np.nan]],
        fit_params_ss=pd.DataFrame({"Smax": [3.0], "Kd [µM]": [0.5]}),
    )
    figure = plot_steady_state(analyzer(sample=fit), plot_fit=True)

    assert all(trace.mode == "markers" for trace in figure.data)
    excluded, = [trace for trace in figure.data if trace.marker.symbol == "x"]
    np.testing.assert_array_equal(excluded.x, [0.5, 1.0])
    np.testing.assert_array_equal(excluded.y, [1.0, 1.5])


def test_plotly_validates_legacy_parameters_at_small_signal_scales():
    doses = np.array([0.1, 0.5, 1.0])
    predictions = steady_state_one_site(doses, 5e-12, 0.5)
    fit = SimpleNamespace(
        names=["sample_id_0"], lig_conc_lst_per_id=[doses], signal_ss=[predictions],
        signal_ss_fit=[predictions], fit_params_ss=pd.DataFrame({"Smax": [5e-12], "Kd [µM]": [0.5]}),
    )
    kinetics = analyzer(sample=fit)
    line, = [t for t in plot_steady_state(kinetics, plot_fit=True).data if t.mode == "lines"]
    assert len(line.x) == 128

    fit.fit_params_ss.loc[0, "Smax"] *= 2
    line, = [t for t in plot_steady_state(kinetics, plot_fit=True).data if t.mode == "lines"]
    np.testing.assert_array_equal(line.x, doses)
    np.testing.assert_array_equal(line.y, predictions)


# A saved fit is scored with its own curves, whatever a later fit leaves out
def single_cycle(k_on, k_off, concentrations, smax=1.0, noise=0.02, seed=0):
    """One-to-one single-cycle kinetics at 1 point/s: 120 s injections, 120 s gaps, a 600 s
    final dissociation, and each injection starting on the signal left by the earlier ones."""
    rng = np.random.default_rng(seed)
    curves = {"time_assoc": [], "assoc": [], "time_disso": [], "disso": []}
    level, start = 0.0, 0.0
    for i, conc in enumerate(concentrations):
        rate, plateau = k_on * conc + k_off, smax * k_on * conc / (k_on * conc + k_off)
        time_assoc = np.arange(start, start + 120.0)
        assoc = plateau + (level - plateau) * np.exp(-rate * (time_assoc - start))
        level = plateau + (level - plateau) * np.exp(-rate * 120)
        gap = 600.0 if i == len(concentrations) - 1 else 120.0
        time_disso = np.arange(start + 120, start + 120 + gap)
        disso = level * np.exp(-k_off * (time_disso - start - 120))
        level *= np.exp(-k_off * gap)
        for key, time, signal in (("assoc", time_assoc, assoc), ("disso", time_disso, disso)):
            curves["time_" + key].append(time)
            curves[key].append(signal + rng.normal(0, noise, len(time)))
        start += 120 + gap
    fit = KineticsFitter(curves["time_assoc"], curves["assoc"], list(concentrations), curves["time_disso"],
                         curves["disso"], name_lst=["x"], is_single_cycle=True)
    fit.get_steady_state()
    return fit


# K_D 10 nM: only the last injection has enough signal, and it starts close to half of its end
# because of the signal left by the earlier ones. Counted from zero, it reached half within a few
# points; its rise takes tens of points, or is too small to be evaluated.
@pytest.mark.parametrize("seed", range(5))
def test_single_cycle_points_to_half_from_the_injection_start(seed):
    fit = single_cycle(0.1, 1e-3, [0.0011, 0.0033, 0.01, 0.03, 0.09], seed=seed)
    result = analyzer(x=fit).classify_fittings()["x"]
    curves = result["curves"]
    assert (curves["Equilibrium flag"] == "not_evaluated").iloc[:3].all()
    assert np.median(fit.assoc_lst[-1][:5]) > 0.4 * curves["Association end"].iloc[-1]
    points = curves["Points to half"].iloc[-1]
    assert np.isnan(points) or points > 20
    assert result["reasons"]["kinetics"] == WEAK_ASSOCIATION_REASON
    assert result["flags"][1] == "kinetics_blocked"


def test_single_cycle_fast_association_is_still_blocked():
    # Saturated within a point: the first injection rises from the baseline, the others barely
    # add to it, so only the first one is timed, and the dissociation loses less than half
    result = analyzer(x=single_cycle(1.0, 1e-3, [5, 15, 50, 150, 500])).classify_fittings()["x"]
    points = result["curves"]["Points to half"]
    assert points.iloc[0] < 3 and points.iloc[1:].isna().all()
    assert result["reasons"]["kinetics"] == "the association is too fast"


def test_single_cycle_rise_below_the_noise_is_not_evaluated():
    # The last injection barely adds to the signal left by a saturating one
    result = analyzer(x=single_cycle(0.1, 1e-4, [0.5, 1.0, 2.0, 4.0, 8.0])).classify_fittings()["x"]
    curves = result["curves"]
    assert curves["Equilibrium flag"].iloc[-1] != "not_evaluated"
    assert np.isnan(curves["Points to half"].iloc[-1])


def test_saved_fit_keeps_its_score_after_refitting_other_curves():
    fit = simulate(**MIXED)
    kinetics = analyzer(x=fit)
    with pytest.warns(UserWarning, match="left out"):
        kinetics.submit_steady_state_fitting()
    score = fit.compare_saved_fits()["Reduced χ²"].iloc[0]

    kinetics.submit_steady_state_fitting(fitting_model="two_to_one", force=True)
    saved = fit.compare_saved_fits(names=["steady_state_one_site"])
    assert saved["Reduced χ²"].iloc[0] == pytest.approx(score)
    with pytest.raises(ValueError, match="different observations"):
        fit.compare_saved_fits()


# Kd = 0.5 µM
@pytest.mark.parametrize("concentrations, flag", [
    (MEDIUM["concentrations"], "pass"),
    ([10, 20, 40, 80, 160], "saturated"),
    ([0.001, 0.002, 0.004, 0.008, 0.016], "pass"),   # far below saturation
])
def test_saturation(concentrations, flag):
    result = analyzer(x=simulate(**{**MEDIUM, "concentrations": concentrations, "smax": 1e4})).classify_fittings()["x"]
    assert list(result["saturation"]["Flag"]) == [flag]
    assert result["flags"][0] == ("steady_state_blocked" if flag == "saturated" else "steady_state_possible")
    low, high = concentrations[0], concentrations[-1]
    expected = low / (low + 0.5) * (high + 0.5) / high
    assert result["saturation"]["Saturation ratio"][0] == pytest.approx(expected, rel=0.05)


# A saturated site (Kd 0.01 µM) with 90% of the signal, and one whose Kd (10 µM) is within the concentrations
def test_saturation_lets_two_sites_pass():
    concentrations = [1, 3, 10, 30, 100]
    fit, weak = simulate(1e-3, concentrations, smax=90.0), simulate(1.0, concentrations, smax=10.0)
    fit.assoc_lst = [a + b for a, b in zip(fit.assoc_lst, weak.assoc_lst)]
    fit.disso_lst = [a + b for a, b in zip(fit.disso_lst, weak.disso_lst)]
    fit.get_steady_state()
    result = analyzer(x=fit).classify_fittings()["x"]
    assert list(result["saturation"]["Flag"]) == ["pass"]
    assert result["flags"][0] == "steady_state_possible"


def test_saturated_data_are_not_fitted():
    kinetics = analyzer(x=simulate(**{**MEDIUM, "concentrations": [10, 20, 40, 80, 160]}))
    with pytest.warns(UserWarning, match="x: steady-state fit skipped, all the curves are close to saturation"):
        kinetics.submit_steady_state_fitting()
    assert kinetics.fittings["x"].fit_params_ss is None


# Every Smax group must be saturated, and groups without two levelled concentrations are skipped
def test_saturation_per_smax_group():
    fits = [simulate(**{**MEDIUM, "concentrations": c}) for c in ([10, 20, 40, 80, 160], MEDIUM["concentrations"])]
    def combined(second):
        fit = KineticsFitter(fits[0].time_assoc_lst + second.time_assoc_lst, fits[0].assoc_lst + second.assoc_lst,
                             fits[0].lig_conc_lst + second.lig_conc_lst, fits[0].time_disso_lst + second.time_disso_lst,
                             fits[0].disso_lst + second.disso_lst, smax_id=[0] * 5 + [1] * 5, name_lst=["x"])
        fit.get_steady_state()
        return analyzer(x=fit).classify_fittings()["x"]

    result = combined(fits[1])
    assert list(result["saturation"]["Flag"]) == ["saturated", "pass"]
    assert result["flags"][0] == "steady_state_possible"

    fits[1].assoc_lst = [0 * curve for curve in fits[1].assoc_lst]
    result = combined(fits[1])
    assert list(result["saturation"]["Flag"]) == ["saturated", "not_evaluated"]
    assert "Smax group" in result["reasons"]["steady_state"]


def fitted(**changes):
    """Analyzer with the kinetic fit of one simulated dataset, named x."""
    kinetics = analyzer(x=simulate(**{**MEDIUM, **changes}))
    kinetics.submit_steady_state_fitting(force=True)   # gives the starting Kd
    kinetics.submit_kinetics_fitting(force=True)
    return kinetics


# The fitted association of some of the five curves is moved by a percentage of the signal.
@pytest.mark.parametrize("curves, percent, flag, reason", [
    (0, 0, "pass", None),
    (2, 20, "pass", None),   # weak curves can have a high error in a good fit
    (3, 7, "warn", "at least 5%"),
    (3, 20, "fail", "above 10%"),
])
def test_fit_flag_from_the_fit_error(curves, percent, flag, reason):
    kinetics = fitted()
    fit = kinetics.fittings["x"]
    for i in range(curves):
        fit.signal_assoc_fit[i] = fit.signal_assoc_fit[i] + percent / 100 * np.ptp(fit.signal_assoc_fit[i])
    result = kinetics.classify_kinetics_fits()["x"]
    assert result["flag"] == flag
    assert [reason in text for text in result["reasons"]] == ([True] if reason else [])


# k_off at its lower bound is an upper limit if nothing dissociates, and a failed fit otherwise.
@pytest.mark.parametrize("k_off, parameter, bound, flag", [
    (0.05, "Smax", "Upper bound", "warn"),
    (0.05, "k_off", "Lower bound", "fail"),
    (1e-4, "k_off", "Lower bound", "warn"),
    (1e-4, "k_off", "Upper bound", "fail"),
])
def test_fit_flag_from_the_bounds(k_off, parameter, bound, flag):
    kinetics = fitted(k_off=k_off)
    bounds = kinetics.fittings["x"].fit_params_kinetics_bounds
    rows = bounds["Parameter"].str.startswith(parameter)
    bounds.loc[rows, bound] = bounds.loc[rows, "Value"]
    result = kinetics.classify_kinetics_fits()["x"]
    assert result["flag"] == flag
    assert result["reasons"][0] == f"at a fitting bound: {parameter}"


def test_fit_flag_without_enough_signal():
    result = fitted(smax=3.0).classify_kinetics_fits()["x"]
    assert result["flag"] == "warn"
    assert "the fit error could not be evaluated" in result["reasons"]


def test_fit_flag_without_dissociation_or_fit():
    slow = fitted(k_off=1e-4).classify_kinetics_fits()["x"]
    assert slow["flag"] == "warn" and "upper limits" in slow["reasons"][0]

    kinetics = analyzer(x=simulate(**MEDIUM), not_fitted=simulate(**MEDIUM))
    assert kinetics.classify_kinetics_fits() == {}
    kinetics.submit_steady_state_fitting()
    kinetics.fittings["x"].fit_one_site_association()
    assert list(kinetics.classify_kinetics_fits()) == ["x"]
