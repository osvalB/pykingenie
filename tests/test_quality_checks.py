"""
Quality checks of surface sensorgrams: jumps between association and dissociation,
and the residual error of the kinetics fits.
"""
import numpy as np
import pytest
from scipy.stats import median_abs_deviation

from pykingenie import KineticsAnalyzer, KineticsFitter
from pykingenie.kingenie_surface import KinGenieCsv
from pykingenie.utils.quality_checks import dissociation_baseline_flags, has_weak_association, successive_noise

TIME = np.arange(8.0)
STEP = np.array([0, 0, 0, 10, 10, 10, 10, 10.0])


def analyzer(**fittings):
    result = KineticsAnalyzer()
    for name, fitting in fittings.items():
        result.add_fitting(fitting, name)
    return result


def fitter(assoc, disso=None, time_assoc=None, time_disso=None, trim_time=0):
    """Fitter with the given traces, sampled every second unless times are given."""
    assoc = [np.asarray(y, dtype=float) for y in assoc]
    if disso is not None:
        disso = [np.asarray(y, dtype=float) for y in disso]
        time_disso = time_disso or [100.0 + np.arange(len(y)) for y in disso]
    return KineticsFitter(time_assoc or [np.arange(len(y), dtype=float) for y in assoc], assoc,
                          [0.1 * (i + 1) for i in range(len(assoc))], time_disso, disso, trim_time=trim_time)


@pytest.mark.parametrize('drop, flag', [(9.9, 'pass'), (10.1, 'fail')])
def test_below_baseline_threshold_at_highest_dose(drop, flag):
    time = np.arange(101, dtype=float)
    noise = np.random.default_rng(1).normal(0, 1, len(time))
    noise -= np.median(noise[75:96])
    sigma = successive_noise(noise)
    fit = fitter([[0, 1], [0, 2]], [noise - 25 * sigma, noise - drop * sigma])
    fit.dissociation_baselines = [(0, True), (0, True)]
    assert dissociation_baseline_flags(fit) == ['not_evaluated', flag]


@pytest.mark.parametrize('percent, flag', [(5, 'pass'), (15, 'fail')])
def test_below_baseline_needs_a_tenth_of_the_association_end(percent, flag):
    """
    Check that a drop far above the noise counts only from 10% of the association end.

    The data are very clean (noise 0.01 for an association end of 100), so a drop of
    5 is 500 times the noise. It stays 'pass' because it is only 5% of the association
    end, while a drop of 15 fails. The lower curve is not the highest dose and is not
    evaluated.

    Parameters
    ----------
    percent : int
        Drop of the late dissociation below the recorded baseline, in % of the
        association end.
    flag : str
        Expected flag of the highest dose.
    """
    noise = np.random.default_rng(2).normal(0, 0.01, 101)
    noise -= np.median(noise[75:96])
    fit = fitter([[0, 1], [0, 100, 100]], [noise - 50, noise - percent])
    fit.dissociation_baselines = [(0, True), (0, True)]
    assert dissociation_baseline_flags(fit) == ['not_evaluated', flag]


@pytest.mark.parametrize('interval', [0.5, 2.0], ids=['lag-misses-noise', 'no-lag-pairs'])
@pytest.mark.parametrize('rise, weak', [(1.0, True), (10.0, False)])
def test_weak_association_uses_successive_noise(interval, rise, weak):
    samples = np.arange(101)
    time = interval * samples
    # At 0.5 s intervals, pairs a second apart have the same noise value.
    # At 2 s intervals, there are no observed pairs close enough to the lag.
    response = np.where(samples >= 50, rise, 0.0) + 0.1 * (-1.0) ** samples
    fit = fitter([response], time_assoc=[time])

    assert has_weak_association(fit, min_signal_to_noise=25) is weak


def test_weak_association_ignores_zero_dose():
    strong = np.r_[np.zeros(30), np.ones(70)]
    flat = np.zeros(100)
    fit = fitter([strong, flat])
    fit.lig_conc_lst = [0.0, 1.0]

    assert has_weak_association(fit, min_signal_to_noise=25)
    fit.lig_conc_lst = [0.0, 0.0]
    assert not has_weak_association(fit, min_signal_to_noise=25)


def test_weak_association_uses_all_replicates_at_highest_dose():
    strong = np.r_[np.zeros(30), np.ones(70)]
    flat = np.zeros(100)
    fit = fitter([flat, strong, flat])
    fit.lig_conc_lst = [1.0, 1.0, 0.1]

    assert not has_weak_association(fit, min_signal_to_noise=25)
    fit.lig_conc_lst = [1.0, 0.1, 0.1]
    assert has_weak_association(fit, min_signal_to_noise=25)


@pytest.mark.parametrize('time', [
    np.arange(9.0),
    np.r_[np.arange(11.0), 10.0],
    np.r_[np.arange(11.0), np.nan],
    np.r_[np.arange(11.0), 100.0],
], ids=['short-trace', 'repeated-time', 'missing-time', 'late-window-gap'])
def test_weak_association_skips_datasets_with_unusable_highest_dose(time):
    fit = fitter([np.zeros(100), np.zeros(len(time))],
                 time_assoc=[np.arange(100.0), time])

    assert not has_weak_association(fit, min_signal_to_noise=25)
    fit.lig_conc_lst = [1.0, 0.1]
    assert has_weak_association(fit, min_signal_to_noise=25)


# ---------------------------------------------------------------- inter-step jump

# Too few points to estimate the noise: only jumps within the relative cutoff pass.
def test_relative_cutoff_and_unavailable_noise():
    kinetics = analyzer(
        mixed=fitter([[10.0, 1.0], [-200.0, -100.0], [np.nan]], [[1.05, 5.0], [-90.0, -200.0], []],
                     time_disso=[np.array([2.0, 3.0]), np.array([2.0, 3.0]), np.array([])]),
        zero=fitter([[0.0], [0.0]], [[0.0], [0.01]]),
        association_only=fitter([[1.0]]),
        solution=object(),  # not a surface fitting
    )
    results = kinetics.check_inter_step_correction()
    assert {name: r["flag"] for name, r in results.items()} == {
        "mixed": "not_evaluated", "zero": "not_evaluated", "association_only": "not_evaluated"}
    assert list(results["mixed"]["traces"]["Flag"]) == ["pass", "not_evaluated", "not_evaluated"]

    results = kinetics.check_inter_step_correction(noise_multiplier=None)
    assert results["mixed"]["flag"] == results["zero"]["flag"] == "warn"
    assert results["mixed"]["traces"]["Jump"][1] == 10.0
    assert results["mixed"]["traces"]["Relative jump"][1] == 0.1
    assert list(results["zero"]["traces"]["Flag"]) == ["pass", "warn"]
    assert results["zero"]["traces"]["Relative jump"].isna().all()

    relaxed = kinetics.check_inter_step_correction(threshold=0.11, noise_multiplier=None)
    assert relaxed["mixed"]["traces"]["Flag"][1] == "pass"


# A jump exactly at the noise cutoff passes.
def test_warns_only_above_both_cutoffs(monkeypatch):
    monkeypatch.setattr("pykingenie.utils.quality_checks.inter_step_noise", lambda *args: 0.125)
    kinetics = analyzer(fit=fitter([[4.0]] * 3, [[4.125], [4.375], [4.5]]))
    result = kinetics.check_inter_step_correction()["fit"]
    assert list(result["traces"]["Flag"]) == ["pass", "pass", "warn"]
    assert list(result["traces"]["Jump / noise"]) == [1.0, 3.0, 4.0]
    assert kinetics.check_inter_step_correction(noise_multiplier=4)["fit"]["flag"] == "pass"


# Without enough points in the noise window, a jump above the relative cutoff is not evaluated.
def test_noise_window():
    kinetics = analyzer(fit=fitter(
        [[1.9, 2.0, 1.8, 1.9, 2.1, 1.8, 2.0, 1.6, 2.4]], [[2.8, 1.2, 2.4, 1.9, 2.3, 2.0, 1.8, 1.7, 2.1]],
        time_assoc=[np.arange(-9, 0) / 5], time_disso=[np.arange(9) / 5]))
    assert kinetics.check_inter_step_correction()["fit"]["traces"]["Local noise"][0] > 0
    result = kinetics.check_inter_step_correction(noise_window_seconds=0.1)["fit"]
    assert result["flag"] == "not_evaluated"
    assert np.isnan(result["traces"]["Local noise"][0])


# The noise of densely sampled steps agrees with the full distribution of differences.
def test_densely_sampled_noise():
    samples = np.arange(400)
    time_assoc, time_disso = (samples - 400) / 40, samples / 40
    assoc, disso = 2.0 + 0.03 * np.sin(samples * 0.65), 2.3 + 0.05 * np.cos(samples * 0.91)
    left = assoc[:-2] - np.polyval(np.polyfit(time_assoc[:-2], assoc[:-2], 1), time_assoc[:-2])
    right = disso[2:] - np.polyval(np.polyfit(time_disso[2:], disso[2:], 1), time_disso[2:])
    expected = median_abs_deviation(np.subtract.outer(right, left), axis=None, scale="normal")

    kinetics = analyzer(fit=fitter([assoc], [disso], time_assoc=[time_assoc], time_disso=[time_disso]))
    result = kinetics.check_inter_step_correction()["fit"]
    assert result["flag"] == "warn"
    assert result["traces"]["Local noise"][0] == pytest.approx(expected, rel=0.03)


@pytest.mark.parametrize("parameter, value", [
    ("threshold", -0.05), ("threshold", np.nan), ("noise_multiplier", 0), ("noise_multiplier", np.inf),
    ("noise_window_seconds", 0),
])
def test_inter_step_invalid_arguments(parameter, value):
    with pytest.raises(ValueError, match=parameter):
        KineticsAnalyzer().check_inter_step_correction(**{parameter: value})


# --------------------------------------------------------------- error of the fits

# Only fitted points count, and both steps use the association response span.
def test_trimmed_points_and_shared_span():
    fit = fitter([[100, 0, 0, 4, 4, 4, 4, 4]], [[0, 0, 0, 4, 4, 4, 4, 4]], trim_time=3)
    fit.signal_assoc_fit = [np.array([np.nan, -100, -100, 4, 4, 4, 4, 4])]
    fit.signal_disso_fit = [np.array([np.nan, -100, -100, 3.5, 3.5, 3.5, 3.5, 3.5])]
    kinetics = analyzer(fit=fit)

    result = kinetics.check_kinetics_fit_rmse(threshold_percent=12.6, fail_threshold_percent=None)["fit"]
    traces = result["traces"]
    assert result["flag"] == "pass"
    assert list(traces["Fitted points"]) == [5, 5]
    assert list(traces["Association response span"]) == [4, 4]
    assert list(traces["RMSE"]) == [0, 0.5]
    assert list(traces["Normalised RMSE (%)"]) == [0, 12.5]

    result = kinetics.check_kinetics_fit_rmse(threshold_percent=12.5, fail_threshold_percent=None)["fit"]
    assert list(result["traces"]["Flag"]) == ["pass", "warn"]


# The warning threshold is inclusive and the failure threshold exclusive.
def test_flags_and_flagged_curves():
    fit = fitter([STEP, STEP], [STEP, STEP])
    fit.signal_assoc_fit = [STEP + 0.5, STEP + 1]
    fit.signal_disso_fit = [STEP + 1.25, STEP + 0.25]
    result = analyzer(fit=fit).check_kinetics_fit_rmse()["fit"]
    assert result["flag"] == "fail"
    assert list(result["traces"]["Normalised RMSE (%)"]) == [5, 10, 12.5, 2.5]
    assert list(result["traces"]["Flag"]) == ["warn", "warn", "fail", "pass"]
    assert result["flagged_curves"] == [
        {"Trace": 1, "Analyte_concentration_micromolar": 0.1, "Flag": "fail", "Phases": [
            {"Phase": "Association", "Flag": "warn", "Normalised RMSE (%)": 5},
            {"Phase": "Dissociation", "Flag": "fail", "Normalised RMSE (%)": 12.5}]},
        {"Trace": 2, "Analyte_concentration_micromolar": 0.2, "Flag": "warn", "Phases": [
            {"Phase": "Association", "Flag": "warn", "Normalised RMSE (%)": 10}]},
    ]


# Steps with a low signal are not scored, and do not hide the steps that pass.
def test_low_signal():
    time = np.arange(9)
    weak = np.array([0, 0, 0] + [0.05] * 6)
    weak_fit = weak + 0.02 * (-1.0) ** time
    mixed = fitter([weak, 200 * weak])
    mixed.signal_assoc_fit = [weak_fit, 200 * weak + 0.25]
    weak_only = fitter([weak])
    weak_only.signal_assoc_fit = [weak_fit]
    kinetics = analyzer(mixed=mixed, weak_only=weak_only, unfitted=fitter([weak]), solution=object())

    results = kinetics.check_kinetics_fit_rmse()
    assert {name: r["flag"] for name, r in results.items()} == {
        "mixed": "pass", "weak_only": "not_evaluated", "unfitted": "not_evaluated"}
    assert results["unfitted"]["traces"].empty
    assert results["mixed"]["flagged_curves"] == results["unfitted"]["flagged_curves"] == []
    traces = results["mixed"]["traces"]
    noise = 0.04 / (0.6744897501960817 * np.sqrt(2))
    assert list(traces["Flag"]) == ["low_signal", "pass"]
    assert traces["Estimated noise"][0] == pytest.approx(noise)
    assert traces["Signal / noise"][0] == pytest.approx(0.05 / noise)
    assert traces["RMSE"][0] == pytest.approx(0.02)
    assert np.isnan(traces["Normalised RMSE (%)"][0])

    by_response = kinetics.check_kinetics_fit_rmse(min_response=0.05, min_signal_to_noise=0)
    assert list(by_response["mixed"]["traces"]["Flag"]) == ["low_signal", "pass"]


# Steps that cannot be scored say why.
@pytest.mark.parametrize("signal, fitted, trim_time, reason", [
    (STEP, np.full(8, np.nan), 0, "non-finite"),
    (STEP, STEP, 20, "empty"),
    (STEP, STEP, 6, "span is unavailable"),
    (STEP, STEP, 5, "at least four points"),
])
def test_not_evaluated(signal, fitted, trim_time, reason):
    fit = fitter([signal], trim_time=trim_time)
    fit.signal_assoc_fit = [fitted]
    result = analyzer(fit=fit).check_kinetics_fit_rmse()["fit"]
    assert result["flag"] == "not_evaluated"
    assert reason in result["traces"]["Reason"][0]


# Real fits: every point of a perfect fit counts, and only those within a time limit.
def test_simulated_data():
    experiment = KinGenieCsv()
    experiment.read_csv("./test_files/simulation_Kd-10_koff-0.01.csv")
    kinetics = KineticsAnalyzer()
    kinetics.add_experiment(experiment, "simulation")
    kinetics.merge_ligand_conc_df()
    kinetics.generate_fittings(kinetics.combined_ligand_conc_df)
    fit, = kinetics.fittings.values()

    kinetics.submit_steady_state_fitting()
    kinetics.submit_kinetics_fitting(shared_smax=True, compute_k_obs=False)
    result, = kinetics.check_kinetics_fit_rmse().values()
    assert result["flag"] == "pass"
    assert list(result["traces"]["Fitted points"]) == [len(y) for y in fit.assoc_lst + fit.disso_lst]

    fit.fit_one_site_dissociation(time_limit=20)
    result, = kinetics.check_kinetics_fit_rmse().values()
    assert set(result["traces"]["Phase"]) == {"Dissociation"}
    assert list(result["traces"]["Fitted points"]) == [len(y) for y in fit.disso_lst_subset]
    assert len(fit.disso_lst_subset[0]) < len(fit.disso_lst[0])
    assert result["traces"]["RMSE"].max() < 1e-3


@pytest.mark.parametrize("parameter, value", [
    ("threshold_percent", 0), ("threshold_percent", np.nan), ("min_response", -1), ("min_response", np.inf),
    ("fail_threshold_percent", 0), ("fail_threshold_percent", np.nan),
    ("min_signal_to_noise", -1), ("min_signal_to_noise", np.inf),
])
def test_rmse_invalid_arguments(parameter, value):
    with pytest.raises(ValueError, match=parameter):
        KineticsAnalyzer().check_kinetics_fit_rmse(**{parameter: value})


# ---------------------------------------------------------------- fast decay

def decay(k_off, amplitude=100.0, noise=0.1):
    """Association plateau and dissociation, which starts 1 s after the association ends."""
    rng = np.random.default_rng(0)
    return (amplitude + rng.normal(0, noise, 50),
            amplitude * np.exp(-k_off * np.arange(1, 201.0)) + rng.normal(0, noise, 200))


# At 100 1/s the signal is gone before the first dissociation point.
@pytest.mark.parametrize("k_off, flag", [
    (1e-5, "not_evaluated"), (0.01, "pass"), (0.05, "pass"), (0.3, "warn"), (1, "warn"), (100, "warn")])
def test_fast_decay_flag(k_off, flag):
    assoc, disso = decay(k_off)
    assert analyzer(x=fitter([assoc], [disso])).check_fast_decay()["x"]["flag"] == flag


def test_fast_decay_uses_the_highest_concentration():
    (slow_a, slow_d), (fast_a, fast_d) = decay(0.01), decay(1)
    replicates = fitter([slow_a, fast_a], [slow_d, fast_d])
    replicates.lig_conc_lst = [1.0, 1.0]
    results = analyzer(
        slow_top=fitter([fast_a, slow_a], [fast_d, slow_d]),
        fast_top=fitter([slow_a, fast_a], [slow_d, fast_d]),
        replicates=replicates,
        trimmed=fitter([fast_a], [fast_d], trim_time=20),
        short=fitter([fast_a], [fast_d[:9]]),
        association_only=fitter([fast_a]),
        solution=object(),  # not a surface fitting
    ).check_fast_decay()
    assert {name: r["flag"] for name, r in results.items()} == {
        "slow_top": "pass", "fast_top": "warn", "replicates": "warn", "trimmed": "warn",
        "short": "not_evaluated", "association_only": "not_evaluated"}
    assert list(results["slow_top"]["curves"]["Flag"]) == ["warn", "pass"]


# Added with AI assistance.
def test_fast_decay_default_signal_threshold():
    assoc, disso = decay(0.7, amplitude=2.5)  # The loss is about 27 times the noise.
    kinetics = analyzer(x=fitter([assoc], [disso]))
    assert kinetics.check_fast_decay()["x"]["flag"] == "not_evaluated"
    assert kinetics.check_fast_decay(min_signal_to_noise=20)["x"]["flag"] == "warn"


def test_fast_decay_thresholds():
    kinetics = analyzer(x=fitter(*[[y] for y in decay(0.05)]))  # 13 points above half
    assert kinetics.check_fast_decay(min_points=20)["x"]["flag"] == "warn"
    assert kinetics.check_fast_decay(min_signal_to_noise=1e5)["x"]["flag"] == "not_evaluated"
    for arguments in ({"min_points": 0}, {"min_signal_to_noise": 0}, {"min_points": np.nan}):
        with pytest.raises(ValueError):
            kinetics.check_fast_decay(**arguments)


# Added with AI assistance.
@pytest.mark.parametrize('doses, single_cycle, highest_early, expected', [
    ([0.1, 0.5, 1.0], False, 1.0, 'fail'),
    ([0.1, 0.5, 1.0], False, 1.4, 'fail'),  # Exactly 30% below 2.0
    ([0.1, 0.5, 1.0], False, 1.41, 'warn'),
    ([0.1, 0.5, 1.0], False, 1.75, 'warn'),  # 12.5% below 2.0
    ([0.1, 0.5, 1.0], False, 1.76, 'pass'),  # Exactly 12% below 2.0
    ([0.1, 0.5, 1.0], False, 1.77, 'pass'),  # 11.5% below 2.0
    ([0.1, 0.5, 1.0], False, 2.0, 'pass'),
    ([None, 0.5, 1.0], False, 1.0, 'fail'),  # A missing dose leaves the other pair usable
    ([0.6, 0.5, 1.0], False, 1.0, 'fail'),   # 0.6 is too close, so 0.5 is compared
    ([0.6, 0.7, 1.0], False, 1.0, 'not_evaluated'),
    ([0.1, 0.5, 1.0], True, 1.0, 'not_evaluated'),
])
def test_dissociation_dose_order(doses, single_cycle, highest_early, expected):
    time = np.arange(10.0)
    fit = fitter([np.full(10, end) for end in (1.0, 2.0, 3.0)],
                 [np.zeros(10), np.full(10, 2.0), np.r_[np.full(5, highest_early), np.full(5, 4.0)]],
                 time_disso=[time + 100, time + 200, time + 300])
    fit.lig_conc_lst = doses
    fit.is_single_cycle = single_cycle

    result = analyzer(x=fit).check_dose_order_inversion()['x']

    assert result['flag'] == expected
    if expected != 'not_evaluated':
        assert result['comparison_concentration_micromolar'] == 0.5
        assert result['window_end_seconds'] == 4.5
        assert result['median_response_difference'] == highest_early - 2.0


@pytest.mark.parametrize('second_end', [6.0, 5.0, np.nan])
def test_dissociation_dose_order_skips_doses_without_a_lower_association_end(second_end):
    # The 5 µM trace starts below 2 µM but finishes above it. The last reading is an outlier.
    fit = fitter([np.full(10, 4.0), np.r_[np.zeros(5), 5, 5, 5, 5, 0],
                  np.full(10, 3.0), np.full(10, second_end)],
                 [np.full(10, value) for value in (3.0, 4.0, 2.0, 6.0)])
    fit.lig_conc_lst = [2.0, 5.0, 1.0, 2.5]

    result = analyzer(x=fit).check_dose_order_inversion()['x']

    assert result['highest_concentration_micromolar'] == 5.0
    assert result['comparison_concentration_micromolar'] == 2.0
    assert result['median_response_difference'] == 1.0
    assert result['flag'] == 'pass'


def test_dissociation_dose_order_uses_replicate_medians_and_finite_association_pairs():
    # The 5 µM median is 5 despite an outlier. The 2.5 µM median is 6.
    ends = [100, 1, 5, 6, 4, 6, 3]
    fit = fitter([np.r_[np.full(5, end), np.nan, np.nan, 100, 100, 100] for end in ends],
                 [np.full(10, value) for value in (1, 1, 1, 1, 1, 1, 2)])
    for time in fit.time_assoc_lst:
        time[-3:] = np.nan
    fit.lig_conc_lst = [5, 2.5, 5, 2.5, 5, 2.5, 2]

    result = analyzer(x=fit).check_dose_order_inversion()['x']

    assert result['comparison_concentration_micromolar'] == 2.0
    assert result['flag'] == 'fail'


@pytest.mark.parametrize('highest_end', [5.0, np.nan])
def test_dissociation_dose_order_needs_a_strictly_higher_association_end(highest_end):
    fit = fitter([np.full(10, end) for end in (highest_end, 6, 5)],
                 [np.full(10, value) for value in (1, 2, 3)])
    fit.lig_conc_lst = [5, 2.5, 2]

    result = analyzer(x=fit).check_dose_order_inversion()['x']

    assert result['flag'] == 'not_evaluated'
    assert result['highest_concentration_micromolar'] == 5.0
    assert result['comparison_concentration_micromolar'] is None
    assert result['window_end_seconds'] is None
    assert result['median_response_difference'] is None


def test_dose_order_skips_closer_concentrations_from_other_smax_groups():
    """Only the 2 µM curve shares an Smax group with the 5 µM curve."""
    fit = fitter([np.full(10, end) for end in (100, 90, 50)],
                 [np.full(10, level) for level in (70, 85, 45)])
    fit.lig_conc_lst = [5, 2.5, 2]
    fit.smax_id = [0, 1, 0]
    kinetics = analyzer(x=fit)

    result = kinetics.check_dose_order_inversion()['x']

    assert result['flag'] == 'pass'
    assert result['smax_id'] == 0
    assert result['comparison_concentration_micromolar'] == 2
    assert result['median_response_difference'] == 25
    assert [group['flag'] for group in result['groups']] == ['pass', 'not_evaluated']

    # Neither group has a pair that meets a stricter concentration ratio.
    kinetics.set_prefit_qc(dose_order_min_concentration_ratio=3)
    assert kinetics.check_dose_order_inversion()['x']['flag'] == 'not_evaluated'


def test_dose_order_separates_association_ends_replicates_and_windows_by_smax():
    """At the same doses, the two groups need different comparisons and time grids."""
    fit = fitter([np.full(10, end) for end in (10, 100, 12, 80, 5, 60, 9)],
                 [np.full(n, level) for n, level in
                  [(11, 8), (21, 50), (11, 11), (21, 70), (11, 4), (21, 40), (11, 6)]])
    fit.lig_conc_lst = [5, 5, 2.5, 2.5, 2, 2, 5]
    fit.smax_id = [0, 1, 0, 1, 0, 1, 0]

    result = analyzer(x=fit).check_dose_order_inversion()['x']

    first, second = result['groups']
    assert first['flag'] == 'pass'
    assert first['comparison_concentration_micromolar'] == 2
    assert first['window_end_seconds'] == 5
    assert first['median_response_difference'] == 3
    assert second['flag'] == 'warn'
    assert second['comparison_concentration_micromolar'] == 2.5
    assert second['window_end_seconds'] == 10
    assert second['median_response_difference'] == -20
    assert result['smax_id'] == 1
    assert result == {**second, 'groups': [first, second]}


def test_dose_order_cannot_borrow_a_dissociation_from_another_smax_group():
    fit = fitter([np.full(10, end) for end in (10, 8, 8)],
                 [np.full(10, 4), [np.nan], np.full(10, 7)])
    fit.lig_conc_lst = [5, 2, 2]
    fit.smax_id = [0, 0, 1]

    result = analyzer(x=fit).check_dose_order_inversion()['x']

    assert result['flag'] == 'not_evaluated'
    assert [group['flag'] for group in result['groups']] == ['not_evaluated'] * 2
    assert result['window_end_seconds'] is None


# Added with AI assistance.
def test_dissociation_dose_order_uses_median_margin():
    lower = np.full(11, 100.0)
    higher = np.array([87.0] * 4 + [100.0] * 7)
    fit = fitter([lower, lower + 1], [lower, higher])
    fit.lig_conc_lst = [1.0, 2.0]

    result = analyzer(x=fit).check_dose_order_inversion()['x']

    assert result['flag'] == 'warn'
    assert result['window_end_seconds'] == 5.0


def test_dose_order_excludes_the_first_loss_crossing_and_every_later_point():
    """The five-point medians are 100 and 20 despite endpoint outliers."""
    high = [200, 101, 100, 100, 99, 60, 58, 47, 45, 44, 85, 84, 21, 20, 20, 19, -200]
    low = np.full(len(high), 100)
    fit = fitter([low, low + 1], [low, high])
    result = analyzer(x=fit).check_dose_order_inversion()['x']

    # The point at exactly 44 and the rebound would turn this pass into a warning.
    assert result['window_end_seconds'] == 8
    assert result['median_response_difference'] == -1
    assert result['flag'] == 'pass'


@pytest.mark.parametrize('index', [0, 1])
def test_dose_order_skips_too_few_points_before_loss(index):
    """Do not extend the window beyond an early crossing to obtain more points."""
    high = np.r_[np.full(5, 100), np.zeros(5)]
    high[index] = 0
    fit = fitter([np.ones(10), np.full(10, 2)], [np.ones(10), high])
    result = analyzer(x=fit).check_dose_order_inversion()['x']
    assert result['flag'] == 'not_evaluated'
    assert result['window_end_seconds'] is None
    assert result['median_response_difference'] is None


def test_dose_order_uses_the_full_high_dose_when_the_lower_wash_is_shorter():
    """A shorter comparison trace limits the scored time without redefining the drop."""
    high = np.r_[np.full(5, 100), [90, 80, 70, 60, 50], np.zeros(5)]
    fit = fitter([np.ones(10), np.full(10, 2)], [np.full(8, 90), high])
    result = analyzer(x=fit).check_dose_order_inversion()['x']
    assert result['window_end_seconds'] == 7
    assert result['flag'] == 'pass'


def test_dose_order_loss_uses_replicate_medians_within_each_smax_group():
    """The outlier replicate must not shorten the first group's comparison."""
    slow = np.r_[np.full(9, 88), np.zeros(6)]
    fast = np.r_[np.full(5, 87), np.zeros(10)]
    low = np.full(15, 100)
    fit = fitter([np.full(10, x) for x in [110, 110, 110, 100, 110, 100]],
                 [fast, slow, slow, low, fast, low])
    fit.lig_conc_lst = [5, 5, 5, 2, 5, 2]
    fit.smax_id = [0, 0, 0, 0, 1, 1]
    result = analyzer(x=fit).check_dose_order_inversion()['x']
    first, second = result['groups']
    assert (first['window_end_seconds'], first['flag']) == (8, 'pass')  # Exactly 12% below.
    assert (second['window_end_seconds'], second['flag']) == (4, 'warn')
    assert result['flag'] == 'warn'


@pytest.mark.parametrize('low, high, expected', [
    (0.1, 0.088, 'pass'),
    (0.1, 0.07, 'fail'),
    (0.0, 0.0, 'pass'),
    (-0.1, -0.12, 'warn'),
    (-0.1, -0.13, 'fail'),
])
def test_dose_order_scales_both_thresholds_by_absolute_lower_response(low, high, expected):
    """Preserve inclusive boundaries with decimal, zero and negative responses."""
    fit = fitter([np.ones(10), np.full(10, 2)], [np.full(10, low), np.full(10, high)])
    assert analyzer(x=fit).check_dose_order_inversion()['x']['flag'] == expected


def test_dose_order_uses_median_adjusted_difference_for_both_thresholds():
    """Pointwise deficits of 40% and 20% average to 30%, but the median margin is positive at 30%."""
    fit = fitter([np.ones(10), np.full(10, 2)], [[1, 10, 10], [0.6, 8, 8]])
    check = analyzer(x=fit).check_dose_order_inversion()['x']
    assert check['flag'] == 'warn'
    assert check['median_response_difference'] == pytest.approx(-1.2)


def test_dissociation_dose_order_uses_two_remaining_finite_pairs():
    fit = fitter([np.ones(10), np.full(10, 2.0)], [np.full(3, 2.0), [1.0, np.nan, 1.0]])
    fit.lig_conc_lst = [0.5, 1.0]
    assert analyzer(x=fit).check_dose_order_inversion()['x']['flag'] == 'fail'


def test_dose_order_without_traces_has_no_smax_group():
    result = analyzer(x=fitter([], [])).check_dose_order_inversion()['x']

    assert result['flag'] == 'not_evaluated'
    assert result['smax_id'] is None
    assert result['groups'] == []


# One positive concentration, or a highest one whose dissociation has one point or only one finite value
@pytest.mark.parametrize('doses, highest', [
    ([0.0, 1.0], [1.0, 1.0, 1.0]),
    ([0.5, 1.0], [1.0]),
    ([0.5, 1.0], [1.0, np.nan, np.nan]),
])
def test_dissociation_dose_order_without_usable_data(doses, highest):
    fit = fitter([np.ones(10), np.full(10, 2.0)], [np.full(3, 2.0), highest])
    fit.lig_conc_lst = doses
    assert analyzer(x=fit).check_dose_order_inversion()['x']['flag'] == 'not_evaluated'
