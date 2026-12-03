"""Classification of the surface data before fitting, and the fits it allows."""
import warnings

import numpy as np
import pytest

from pykingenie import KineticsAnalyzer, KineticsFitter


def simulate(k_off, concentrations, k_on=0.1, smax=100.0, jump=0.0, single_cycle=False):
    """One-to-one binding at 1 point/s, with noise and an optional jump between steps."""
    rng = np.random.default_rng(0)
    time_assoc, time_disso = np.arange(0, 120.5), np.arange(121, 361.0)
    assoc, disso = [], []
    for conc in concentrations:
        rate = k_on * conc + k_off
        plateau = smax * k_on * conc / rate
        end = plateau * (1 - np.exp(-rate * 120.5))
        assoc.append(plateau * (1 - np.exp(-rate * time_assoc)) + jump + rng.normal(0, 0.3, 121))
        disso.append(end * np.exp(-k_off * (time_disso - 120.5)) + rng.normal(0, 0.3, 240))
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
    (SLOW, ["kinetics"]),
    (MEDIUM, ["steady_state", "kinetics"]),
    (FAST, ["steady_state"]),
    ({**FAST, "k_off": 100.0, "concentrations": [100, 300, 1000, 3000, 10000]}, ["steady_state"]),
    ({**MEDIUM, "smax": 0.0}, ["blocked"]),
    ({**MEDIUM, "single_cycle": True}, ["kinetics"]),
    ({**FAST, "single_cycle": True}, ["blocked"]),
    # A jump is most of the signal lost by a slow dissociation
    ({**SLOW, "jump": 5.0}, ["kinetics"]),
])
def test_flags(settings, flags):
    result = analyzer(x=simulate(**settings)).classify_fittings()["x"]
    assert result["flags"] == flags
    assert set(result["reasons"]) == {"steady_state", "kinetics"} - set(flags)


def test_data_without_dissociation_or_with_few_points():
    association_only = simulate(**MEDIUM)
    association_only.disso_lst = association_only.time_disso_lst = None
    short = simulate(**MEDIUM)
    short.assoc_lst = [y[:9] for y in short.assoc_lst]
    results = analyzer(association_only=association_only, short=short, solution=object()).classify_fittings()
    assert {name: r["flags"] for name, r in results.items()} == {
        "association_only": ["steady_state", "kinetics"], "short": ["blocked"]}


@pytest.mark.parametrize("slow_rate, slow_amplitude, drift, flag", [
    (0.2, 50, 0.0, "pass"),
    (0.2, 50, 0.02, "pass"),    # a small drift is not a slow phase
    (0.002, 50, 0.0, "warn"),   # the fast phase levels off, the slow one does not
    (0.02, 50, 0.0, "pass"),    # 95% of the equilibrium signal
    (0.0, 0, 0.5, "warn"),      # the rise does not slow down
])
def test_equilibrium_with_a_fast_and_a_slow_phase(slow_rate, slow_amplitude, drift, flag):
    time = np.arange(0, 121.0)
    signal = (50 * (1 - np.exp(-0.2 * time)) + slow_amplitude * (1 - np.exp(-slow_rate * time))
              + drift * time + np.random.default_rng(0).normal(0, 0.05, 121))
    fit = KineticsFitter([time], [signal], [1.0], name_lst=["x"])
    assert analyzer(x=fit).classify_fittings()["x"]["curves"]["Equilibrium flag"][0] == flag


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
