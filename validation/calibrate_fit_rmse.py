"""
Calibrate the normalised RMSE threshold of KineticsAnalyzer.check_kinetics_fit_rmse.

Simulates sensorgrams that follow the fitted 1:1 model to choose a threshold, and then
counts how many new datasets it flags, with and without a known discrepancy.
Run it with: python validation/calibrate_fit_rmse.py
"""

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
    """
    Simulate the noise-free association and dissociation of a 1:1 interaction.

    Parameters
    ----------
    concentration : float
        Analyte concentration, in µM.
    kd : float
        Equilibrium dissociation constant, in µM.
    koff : float
        Dissociation rate constant, in 1/s.
    capacity : float
        Signal at saturation, in nm.

    Returns
    -------
    tuple of numpy.ndarray
        Association signal at ASSOCIATION_TIME and dissociation signal at
        DISSOCIATION_TIME, in nm.
    """
    equilibrium = capacity * concentration / (concentration + kd)
    observed_rate = koff * (1 + concentration / kd)
    association = -equilibrium * np.expm1(-observed_rate * ASSOCIATION_TIME)
    dissociation = association[-1] * np.exp(-koff * DISSOCIATION_TIME)
    return association, dissociation


def correlated_noise(rng, size, sd, correlation):
    """
    Draw noise in which each point is correlated with the previous one.

    Parameters
    ----------
    rng : numpy.random.Generator
        Random number generator.
    size : int
        Number of points.
    sd : float
        Standard deviation of the noise, in nm.
    correlation : float
        Correlation between successive points, from 0 (independent points) to below 1.

    Returns
    -------
    numpy.ndarray
        Noise of each point, in nm.
    """
    draws = rng.normal(0, sd, size)
    return lfilter([math.sqrt(1 - correlation**2)], [1, -correlation], draws,
                   zi=[correlation * rng.normal(0, sd)])[0]


def simulate(rng, case):
    """
    Simulate a noisy dataset with six concentrations and random binding parameters.

    Parameters
    ----------
    rng : numpy.random.Generator
        Random number generator.
    case : str
        What the dataset contains:

        - 'matched': a 1:1 interaction, as fitted.
        - 'higher_noise': a 1:1 interaction with more noise (0.004-0.008 nm instead of 0.001-0.004 nm).
        - 'mild_drift': one trace drifts by 3-8% of its signal during dissociation.
        - 'one_trace_drift': one trace drifts by 15-30% of its signal during dissociation.
        - 'two_populations': two binding populations with different affinities.

    Returns
    -------
    pykingenie.KineticsFitter
        Fitter with the simulated traces, which leaves the first 4 s of each step out
        of the fits.
    """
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
    """
    Simulate a dataset, fit it with a 1:1 model with a shared Smax, and check the fit.

    Parameters
    ----------
    rng : numpy.random.Generator
        Random number generator.
    case : str
        Dataset to simulate: 'matched', 'higher_noise', 'mild_drift', 'one_trace_drift'
        or 'two_populations'.
    threshold_percent : float
        Normalised RMSE, in percent, from which the check warns.

    Returns
    -------
    dict
        Result of the check for the dataset, with the keys 'flag', 'traces' and
        'flagged_curves'.

    Raises
    ------
    RuntimeError
        If the fit fails.
    """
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
    """
    Find the trace and step with the highest normalised RMSE.

    Parameters
    ----------
    report : dict
        Result of the check for one dataset, as returned by fit_and_check.
    phase : str or None, optional
        Only consider 'Association' or 'Dissociation'. Default is None (both).

    Returns
    -------
    pandas.Series
        Row of the 'traces' table with the highest normalised RMSE.
    """
    rows = report["traces"]
    if phase is not None:
        rows = rows[rows["Phase"] == phase]
    return rows.loc[rows["Normalised RMSE (%)"].idxmax()]


def main():
    """
    Choose the threshold and print how many simulated datasets it flags.

    The threshold is the 95th percentile of the highest normalised RMSE of each matched
    dataset, rounded up to the next 0.5%. It is then evaluated on new datasets of every
    case.

    Returns
    -------
    None
        Prints the results.

    Raises
    ------
    RuntimeError
        If a trace of a matched dataset could not be scored.
    """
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
