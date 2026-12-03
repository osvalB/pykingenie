"""Calibrate KineticsAnalyzer.check_kinetics_fit_rmse on simulated sensorgrams."""

import math

import numpy as np
from pykingenie import KineticsAnalyzer, KineticsFitter
from scipy.signal import lfilter

CONCENTRATIONS = np.geomspace(0.05, 1.6, 6)
ASSOCIATION_TIME = np.arange(0.0, 122, 2)
DISSOCIATION_TIME = np.arange(0.0, 242, 2)
DATASETS_PER_CASE = 300
RESPONSE_FLOOR = 0.02


def one_site(concentration, kd, koff, capacity):
    """Generate the two measured phases for a single binding population."""
    equilibrium = capacity * concentration / (concentration + kd)
    observed_rate = koff * (1 + concentration / kd)
    association = -equilibrium * np.expm1(-observed_rate * ASSOCIATION_TIME)
    dissociation = association[-1] * np.exp(-koff * DISSOCIATION_TIME)
    return association, dissociation


def correlated_noise(rng, size, sd, correlation):
    """Draw stationary noise with the given standard deviation and lag-one correlation."""
    draws = rng.normal(0, sd, size)
    return lfilter([math.sqrt(1 - correlation**2)], [1, -correlation], draws,
                   zi=[correlation * rng.normal(0, sd)])[0]


def simulate(rng, case):
    """Draw a six-concentration dataset, optionally with a known discrepancy."""
    kd = rng.uniform(0.10, 0.35)
    koff = rng.uniform(0.012, 0.035)
    capacity = rng.uniform(0.6, 1.6)
    sd = rng.uniform(0.004, 0.008) if case == "higher_noise" else rng.uniform(0.001, 0.004)
    correlation = rng.uniform(0, 0.6)
    drift = rng.uniform(0.03, 0.08) if case == "mild_drift" else rng.uniform(0.15, 0.30)
    fraction = rng.uniform(0.3, 0.6)
    association, dissociation = [], []
    for index, concentration in enumerate(CONCENTRATIONS):
        if case == "two_populations":
            fast_a, fast_d = one_site(concentration, kd, koff, capacity * (1 - fraction))
            slow_a, slow_d = one_site(concentration, kd / 3, koff / 8, capacity * fraction)
            assoc, disso = fast_a + slow_a, fast_d + slow_d
        else:
            assoc, disso = one_site(concentration, kd, koff, capacity)
        if case in {"one_trace_drift", "mild_drift"} and index == 3:
            disso += (drift * assoc[-1]) * DISSOCIATION_TIME / DISSOCIATION_TIME[-1]
        association.append(assoc + correlated_noise(rng, assoc.size, sd, correlation))
        dissociation.append(disso + correlated_noise(rng, disso.size, sd, correlation))

    return KineticsFitter(
        [ASSOCIATION_TIME] * len(association),
        association,
        CONCENTRATIONS.tolist(),
        time_diss_lst=[DISSOCIATION_TIME] * len(dissociation),
        dissociation_signal_lst=dissociation,
        name_lst=["Simulated sensorgrams"],
        trim_time=4,
    )


def fit_and_check(rng, case, threshold_percent):
    """Fit all six concentrations to a shared 1:1 model and run the check."""
    analyzer = KineticsAnalyzer()
    analyzer.add_fitting(simulate(rng, case), case)
    analyzer.submit_steady_state_fitting()
    _, failed = analyzer.submit_kinetics_fitting(shared_smax=True, compute_k_obs=False)
    if failed:
        raise RuntimeError(f"PyKinGenie failed to fit a {case} simulation.")
    return analyzer.check_kinetics_fit_rmse(
        threshold_percent, RESPONSE_FLOOR, fail_threshold_percent=None, min_signal_to_noise=0
    )[case]


def worst_phase(report, phase=None):
    """Find the highest score, optionally for one phase."""
    rows = report["traces"]
    if phase is not None:
        rows = rows[rows["Phase"] == phase]
    return rows.loc[rows["Normalised RMSE (%)"].idxmax()]


def main():
    """Select a cutoff on matched fits and evaluate it on independent simulations."""
    calibration_rng = np.random.default_rng(24012)
    maxima = []
    for _ in range(DATASETS_PER_CASE):
        report = fit_and_check(calibration_rng, "matched", 100)
        if report["traces"]["Normalised RMSE (%)"].isna().any():
            raise RuntimeError("A matched calibration trace could not be scored.")
        maxima.append(worst_phase(report)["Normalised RMSE (%)"])
    quantile = float(np.percentile(maxima, 95))
    cutoff = math.ceil(quantile * 2) / 2
    print(f"Matched calibration datasets: {DATASETS_PER_CASE}")
    print(f"95th percentile of dataset maxima: {quantile:.3f}%")
    print(f"Cutoff rounded up to the next 0.5 percentage point: {cutoff:.1f}%")

    validation_rng = np.random.default_rng(24013)
    for case in ("matched", "one_trace_drift", "two_populations", "mild_drift", "higher_noise"):
        flags = {"pass": 0, "warn": 0, "not_evaluated": 0}
        for _ in range(DATASETS_PER_CASE):
            flags[fit_and_check(validation_rng, case, cutoff)["flag"]] += 1
        print(f"Validation {case}: {flags}")

    for case in ("matched", "one_trace_drift", "two_populations"):
        report = fit_and_check(np.random.default_rng(24014), case, cutoff)
        print(f"Example {case}: {report['flag']}")
        for phase in ("Association", "Dissociation"):
            row = worst_phase(report, phase)
            print(
                f"  {phase}: {row['Normalised RMSE (%)']:.2f}% at {row['Analyte_concentration_micromolar']:.2f} µM "
                f"(RMSE {row['RMSE']:.4f} nm, trace {row['Trace']})"
            )


if __name__ == "__main__":
    main()
