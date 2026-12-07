"""Classification of the surface data before fitting, and the fits it allows."""
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from pykingenie import KineticsAnalyzer, KineticsFitter
from pykingenie.utils import plotting_xy
from pykingenie.utils.quality_checks import has_rising_dissociation
from pykingenie.utils.plotting import plot_steady_state


def simulate(k_off, concentrations, k_on=0.1, smax=100.0, jump=0.0, single_cycle=False, aligned=False):
    """One-to-one binding at 1 point/s, with noise, and an optional jump or alignment between steps."""
    rng = np.random.default_rng(0)
    time_assoc, time_disso = np.arange(0, 120.5), np.arange(121, 361.0)
    assoc, disso = [], []
    for conc in concentrations:
        rate = k_on * conc + k_off
        plateau = smax * k_on * conc / rate
        end = plateau * (1 - np.exp(-rate * 120.5))
        assoc.append(plateau * (1 - np.exp(-rate * time_assoc)) + jump + rng.normal(0, 0.3, 121))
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
    # All the curves are saturated within a few points, so k_on cannot be determined
    ({"k_off": 1e-3, "concentrations": [5, 15, 50, 150, 500]}, ["steady_state_possible", "kinetics_blocked"]),
    # One slow association is enough, and so is a dissociation that can be fitted
    ({"k_off": 1e-3, "concentrations": [0.5, 15, 50, 150, 500]}, ["steady_state_possible", "kinetics_possible"]),
    ({"k_off": 0.1, "concentrations": [5, 15, 50, 150, 500]}, ["steady_state_possible", "kinetics_possible"]),
    # A jump is most of the signal lost by a slow dissociation
    ({**SLOW, "jump": 5.0}, ["steady_state_blocked", "kinetics_possible"]),
])
def test_flags(settings, flags):
    result = analyzer(x=simulate(**settings)).classify_fittings()["x"]
    assert result["flags"] == flags
    assert [kind + "_blocked" for kind in result["reasons"]] == [flag for flag in flags if "blocked" in flag]


# A fast site that loses most of the signal, plus a slow one or a constant offset
@pytest.mark.parametrize("k_off, flag", [(0.005, "kinetics_possible"), (0.0, "kinetics_blocked")])
def test_slow_phase_left_after_a_fast_one(k_off, flag):
    fit, slow = (simulate(k, FAST["concentrations"], smax=smax) for k, smax in ((1.0, 70.0), (k_off, 30.0)))
    fit.assoc_lst = [a + b for a, b in zip(fit.assoc_lst, slow.assoc_lst)]
    fit.disso_lst = [a + b for a, b in zip(fit.disso_lst, slow.disso_lst)]
    assert analyzer(x=fit).classify_fittings()["x"]["flags"][1] == flag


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
    (0.0, 0.2, "pass"),   # already on the plateau at the first point
    (0.4, 0.0, "pass"),
    (0.6, 0.0, "warn"),
    (-0.6, 0.0, "warn"),
    (0.6, 0.2, "pass"),   # above the limit by less than the noise error
    (0.8, 0.2, "warn"),
])
def test_equilibrium_flag(slope, wiggle, flag):
    time = np.arange(0, 121.0)
    signal = 10 + slope * 10 / 120 * (time - 120) + wiggle * (-1) ** np.arange(121)
    curves = analyzer(x=KineticsFitter([time], [signal], [1.0], name_lst=["x"])).classify_fittings()["x"]["curves"]
    assert curves["Equilibrium flag"][0] == flag
    assert curves["Normalised slope"][0] == pytest.approx(abs(slope), abs=0.05)


# Kinetics needs a starting Kd, but data out of equilibrium must not report a steady-state fit.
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
    ([[0.0]], [RAMP_TIME], [np.r_[np.linspace(0, 10, 99), np.nan]], False),  # Missing value.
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


def test_each_smax_group_needs_a_curve_that_levels_off():
    def grouped(smax_id):
        fit = simulate(**MIXED)
        return KineticsFitter(fit.time_assoc_lst, fit.assoc_lst, fit.lig_conc_lst, fit.time_disso_lst,
                              fit.disso_lst, smax_id=smax_id, name_lst=["x", "y"])

    good, bad = grouped([0, 1, 0, 1, 1]), grouped([0, 0, 1, 1, 1])
    kinetics = analyzer(good=good, bad=bad)
    flags = {name: r["flags"][0] for name, r in kinetics.classify_fittings().items()}
    assert flags == {"good": "steady_state_possible", "bad": "steady_state_blocked"}

    with pytest.warns(UserWarning):
        kinetics.submit_steady_state_fitting()
    assert [np.isnan(signal).tolist() for signal in good.signal_ss_fit] == [[True, False], [True, False, False]]
    assert bad.fit_params_ss is None


def test_steady_state_plots_with_curves_left_out():
    kinetics = analyzer(x=simulate(**MIXED))
    with pytest.warns(UserWarning):
        kinetics.submit_steady_state_fitting()
    plot_steady_state(kinetics, plot_fit=True).to_json()
    plotting_xy.plot_steady_state(kinetics, trace_config=plotting_xy.TraceConfig(show_fit=True)).to_html()
    plotting_xy.plot_steady_state_residuals(kinetics).to_html()


# A saved fit is scored with its own curves, whatever a later fit leaves out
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
