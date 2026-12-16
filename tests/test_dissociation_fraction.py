"""
Datasets whose signal barely decays during dissociation: the fraction each curve
loses, and the flags KineticsAnalyzer derives from it.
"""
import numpy as np
import pytest

from pykingenie import KineticsAnalyzer, KineticsFitter
from pykingenie.kingenie_surface import KinGenieCsv

TIME = np.arange(50.0)


def decay(fraction_lost, start=1.0):
    """A dissociation trace that loses fraction_lost of its start signal."""
    return np.linspace(start, start * (1 - fraction_lost), len(TIME))


def fitter(*disso, trim_time=0):
    n = len(disso)
    times = [TIME[:len(y)] for y in disso]
    return KineticsFitter([TIME] * n, [np.ones_like(TIME)] * n, [float(i + 1) for i in range(n)],
                          times, list(disso), trim_time=trim_time)


def analyzer(**fittings):
    result = KineticsAnalyzer()
    for name, fitting in fittings.items():
        result.add_fitting(fitting, name)
    return result


# Only the highest concentration (the last curve) sets the flag.
def test_flags():
    noisy_end = decay(0.02)
    noisy_end[-1] = 0.5  # a single outlier must not count as dissociation
    association_only = KineticsFitter([TIME], [np.ones_like(TIME)], [1.0])
    kinetics = analyzer(
        measurable=fitter(decay(0.01), decay(0.10)),
        slow=fitter(decay(0.01), decay(0.03), noisy_end),
        weak_curve_decays=fitter(decay(0.5, start=0.01), decay(0.01)),
        top_without_signal=fitter(decay(0.5), decay(0.5, start=-1.0)),
        no_signal=fitter(decay(0.5, start=-1.0), np.array([1.0]), np.full(10, np.nan)),
        association_only=association_only,
        solution=object(),  # not a surface fitting
    )
    results = kinetics.check_dissociation_fraction()
    assert {name: r["flag"] for name, r in results.items()} == {
        "measurable": "pass", "slow": "warn", "weak_curve_decays": "warn",
        "top_without_signal": "not_evaluated",
        "no_signal": "not_evaluated", "association_only": "not_evaluated"}

    curves = results["measurable"]["curves"]
    assert list(curves["Curve"]) == [1, 2]
    assert list(curves["Concentration [µM]"]) == [1.0, 2.0]
    assert list(curves["Above threshold"]) == [False, True]
    # Medians of the first and last 5 of 50 points: 2 points in from each end
    np.testing.assert_allclose(curves["Start signal"][1], 1 - 0.1 * 2 / 49)
    np.testing.assert_allclose(curves["End signal"][1], 0.9 + 0.1 * 2 / 49)
    assert results["slow"]["curves"]["Dissociated fraction"][2] < 0.03
    assert results["no_signal"]["curves"]["Dissociated fraction"].isna().all()
    assert results["association_only"]["curves"].empty

    assert list(results["weak_curve_decays"]["curves"]["Above threshold"]) == [True, False]

    assert kinetics.check_dissociation_fraction(threshold=0.015)["slow"]["flag"] == "pass"


# With replicates of the highest concentration, one above the threshold is enough.
def test_replicates_of_the_highest_concentration():
    replicates = fitter(decay(0.01), decay(0.10), decay(0.01))
    replicates.lig_conc_lst = [1.0, 2.0, 2.0]
    assert analyzer(fit=replicates).check_dissociation_fraction()["fit"]["flag"] == "pass"


# A bulk spike left out of the fit does not count as dissociation.
def test_trimmed_points_are_ignored():
    spike = decay(0.01)
    spike[:5] += 1
    results = analyzer(all_points=fitter(spike), trimmed=fitter(spike, trim_time=5)).check_dissociation_fraction()
    assert results["all_points"]["flag"] == "pass"
    assert results["trimmed"]["flag"] == "warn"


# Simulated data with k_off = 0.01 1/s dissociate by the expected fraction, without a fit.
def test_simulated_data():
    experiment = KinGenieCsv()
    experiment.read_csv("./test_files/simulation_Kd-10_koff-0.01.csv")
    kinetics = KineticsAnalyzer()
    kinetics.add_experiment(experiment, "simulation")
    kinetics.merge_ligand_conc_df()
    kinetics.generate_fittings(kinetics.combined_ligand_conc_df)
    result, = kinetics.check_dissociation_fraction().values()
    assert result["flag"] == "pass"

    time = np.asarray(list(kinetics.fittings.values())[0].time_disso_lst[0])
    expected = 1 - np.exp(-0.01 * (time[-3] - time[2]))
    np.testing.assert_allclose(result["curves"]["Dissociated fraction"], expected, rtol=1e-3)


def test_invalid_threshold():
    for threshold in (0, 1, -0.1, np.nan):
        with pytest.raises(ValueError, match="threshold must be"):
            KineticsAnalyzer().check_dissociation_fraction(threshold=threshold)


# Added with AI assistance.
def _dissociation_fit(wash_times, doses, time_limit=0):
    """Fit a common decay with a 5 s trim and a measurable association span."""
    assoc = 1 - np.exp(-0.1 * TIME)
    signals = [np.exp(-0.02 * t) for t in wash_times]
    fit = KineticsFitter([TIME] * len(doses), [assoc] * len(doses), doses,
                         wash_times, signals, trim_time=5)
    kinetics = analyzer(sample=fit)
    if time_limit:
        fit.fit_one_site_dissociation(time_limit=time_limit)
    else:
        good, bad = kinetics.submit_kinetics_fitting(fitting_region="dissociation", force=True)
        assert good == [fit] and not bad
    return kinetics


@pytest.mark.parametrize("time_limit", [0, 6])
def test_skipped_highest_dose_cannot_hide_weak_decay(time_limit):
    short = np.arange(60) / 10
    skipped = np.array([0., 1., 6., 9.]) if time_limit else np.arange(4.)
    # The highest dose is in the middle. Only the 0.35 µM wash decides the warning.
    kinetics = _dissociation_fit([TIME, skipped, short], [0.10, 1.40, 0.35], time_limit)
    fit = kinetics.fittings["sample"]
    fractions = kinetics.check_dissociation_fraction()["sample"]
    assert fractions["flag"] == "not_evaluated"
    assert np.isnan(fractions["curves"]["Dissociated fraction"].iloc[1])
    assert 0.005 < fractions["curves"]["Dissociated fraction"].iloc[2] < 0.05
    verdict = kinetics.classify_kinetics_fits()["sample"]
    assert verdict["flag"] == "warn"
    assert len(verdict["reasons"]) == 1 and "highest fitted concentration" in verdict["reasons"][0]
    if not time_limit:
        assert kinetics.postfit_qc_results["sample"] == verdict

    kinetics.set_postfit_qc(dissociation_fraction_threshold=0.005)
    assert kinetics.classify_kinetics_fits()["sample"]["flag"] == "pass"
    assert fit.k_off == pytest.approx(0.02)


def test_weak_decay_at_highest_fitted_dose_preserves_bound_failure():
    kinetics = _dissociation_fit([np.arange(60) / 10, np.arange(4.)], [0.35, 1.40])
    bounds = kinetics.fittings["sample"].fit_params_kinetics_bounds
    bounds.loc[0, "Lower bound"] = bounds.loc[0, "Value"]
    verdict = kinetics.classify_kinetics_fits()["sample"]
    assert verdict["flag"] == "fail"
    assert verdict["reasons"][0] == "at a fitting bound: k_off"
    assert "highest fitted concentration" in verdict["reasons"][1]


def test_skipped_highest_dose_respects_replicates_and_missing_fractions():
    short = np.arange(60) / 10
    skipped = np.arange(4.)
    # One measurable replicate at the highest fitted dose is enough.
    kinetics = _dissociation_fit([short, TIME, skipped], [0.35, 0.35, 1.40])
    assert kinetics.postfit_qc_results["sample"]["flag"] == "pass"
    # One fitted point at 0.35 µM cannot establish a fraction. Do not use 0.10 µM instead.
    kinetics = _dissociation_fit([short, np.arange(6.), skipped], [0.10, 0.35, 1.40])
    assert kinetics.postfit_qc_results["sample"]["flag"] == "pass"
