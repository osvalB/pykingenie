"""Joint surface kinetic fits with independent SCK clocks and shared rates."""

from types import SimpleNamespace

import numpy as np
import pytest

from pykingenie import KineticsAnalyzer, SprTextExperiment
import pykingenie.fitter_surface as surface
from pykingenie.fitter_surface import KineticsFitter
from pykingenie.utils.fitting_surface import fit_one_site_association
from pykingenie.utils.processing import association_state_flags
from pykingenie.utils.quality_checks import association_equilibria, has_rising_dissociation
from pykingenie.utils.signal_surface import (
    one_site_association_analytical,
    one_site_dissociation_analytical,
    solve_bivalent_analyte_association,
    solve_bivalent_analyte_dissociation,
)
from .test_bivalent_analyte import TRUTH as BIVALENT_TRUTH
from .test_surface_csv_single_cycle_models import CASES, CONCS, T_ASSOC, T_DISSO, T_DISSO_END

SCALES = (0.8, 1.0, 1.25)
SENSORS = ("Cycle=1_Fc=2-1", "Cycle=1_Fc=3-1", "Cycle=1_Fc=4-1")
KD, KOFF, SMAX = 0.05, 0.01, 0.6


def _one_site():
    def assoc(time, concentration, state):
        signal = one_site_association_analytical(time, state, SMAX, KOFF, KD, concentration)
        return signal, signal[-1]

    def disso(time, state):
        signal = one_site_dissociation_analytical(time, state, KOFF)
        return signal, signal[-1]

    return assoc, disso, 0.0


def _bivalent(scale):
    params = {**BIVALENT_TRUTH, 'Rmax': BIVALENT_TRUTH['Rmax'] * scale}

    def assoc(time, concentration, state):
        result = solve_bivalent_analyte_association(
            time, concentration, **params, x1_0=state[0], x2_0=state[1])
        return result[:, 0], result[-1, 1:]

    def disso(time, state):
        result = solve_bivalent_analyte_dissociation(
            time, params['koff1'], params['ka2'], params['kd2'], params['Rmax'],
            x1_0=state[0], x2_0=state[1])
        return result[:, 0], result[-1, 1:]

    return assoc, disso, (0.0, 0.0)


def _experiment(tmp_path, case, scales=SCALES):
    concentrations = [0.25, 0.5, 2.0, 8.0, 16.0] if case == 'bivalent_analyte' else CONCS
    starts = 40 + np.arange(len(concentrations)) * (T_ASSOC + T_DISSO)
    ends = starts + T_ASSOC
    step = 2.0
    time_assoc = np.arange(0, T_ASSOC, step)
    columns = []
    rng = np.random.default_rng(20)
    for scale in scales:
        if case == 'bivalent_analyte':
            assoc, disso, state = _bivalent(scale)
            scale = 1.0
        else:
            assoc, disso, state = CASES[case]['sim']() if case in CASES else _one_site()

        phases = [np.zeros(int(starts[0] / step))]
        for index, concentration in enumerate(concentrations):
            signal, state = assoc(time_assoc, concentration, state)
            phases.append(signal)
            time_disso = np.arange(0, T_DISSO_END if index == len(concentrations) - 1 else T_DISSO, step)
            signal, state = disso(time_disso, state)
            phases.append(signal)
        signal = np.concatenate(phases) * scale
        signal += rng.normal(0, 0.0003 * max(1, signal.max()), signal.size)
        columns.extend([np.arange(signal.size) * step, signal])

    path = tmp_path / "replicates.txt"
    np.savetxt(path, np.column_stack(columns), delimiter="\t",
               header="\t".join(f"{name}_{axis}" for name in SENSORS for axis in "XY"), comments="")
    experiment = SprTextExperiment("replicates")
    experiment.read_file(path, single_cycle=True, sample_id="sample",
                         association_start=starts.tolist(), association_end=ends.tolist(),
                         concentrations=concentrations)
    experiment.align_association()
    analyzer = KineticsAnalyzer()
    analyzer.add_experiment(experiment, experiment.name)
    analyzer.merge_ligand_conc_df()
    return analyzer


@pytest.mark.parametrize("case", [*CASES, "one_to_one", "bivalent_analyte", "association", "dissociation"])
def test_joint_recovery_for_three_overlapping_sck_replicates(tmp_path, case):
    """Recover the global rates while each replicate starts with an empty surface."""
    analyzer = _experiment(tmp_path, case)
    data = analyzer.combined_ligand_conc_df
    assert "Cycle_ID" not in data
    # Deliberately shuffle the incoming table to exercise within-cycle ordering.
    analyzer.generate_fittings(data.sample(frac=1, random_state=2))
    fitter = analyzer.fittings["sample"]
    cycle_ids = np.asarray(fitter.cycle_id)
    first_steps = np.r_[True, cycle_ids[1:] != cycle_ids[:-1]]
    assert len(set(cycle_ids)) == len(set(fitter.smax_id)) == 3
    assert [t[0] for t, first in zip(fitter.time_assoc_lst, first_steps) if first] == [0, 0, 0]
    assert len(fitter.time_assoc_lst) == 3 * len(CONCS)
    for cycle in np.unique(cycle_ids):
        steps = [t[0] for t, identity in zip(fitter.time_assoc_lst, cycle_ids) if identity == cycle]
        assert np.all(np.diff(steps) > 0)

    if case in CASES:
        fit_options = CASES[case]['fit']
    elif case == 'bivalent_analyte':
        fit_options = {'fitting_model': 'bivalent_analyte'}
    elif case in ('association', 'dissociation'):
        fit_options = {'fitting_region': case}
    else:
        fit_options = {}
    successful, failed = analyzer.submit_kinetics_fitting(
        shared_smax=True, compute_k_obs=False, **fit_options)
    assert successful == [fitter] and not failed

    if case in CASES:
        spec = CASES[case]
        for name, expected in spec['expected'].items():
            actual = fitter.fit_params_kinetics[name].to_numpy()
            rtol = spec['rtol'].get(name, 0.10)
            if name == 'Ktr':
                np.testing.assert_allclose(sorted(actual), sorted(expected * np.asarray(SCALES)), rtol=rtol)
            else:
                np.testing.assert_allclose(actual, expected, rtol=rtol)
    elif case == 'bivalent_analyte':
        truth = [BIVALENT_TRUTH[name] for name in ('Kd1', 'koff1', 'ka2', 'kd2')]
        np.testing.assert_allclose(fitter.params[:4], truth, rtol=0.10)
    else:
        assert fitter.k_off == pytest.approx(KOFF, rel=0.03)
        if case != 'dissociation':
            assert fitter.Kd == pytest.approx(KD, rel=0.03)
            np.testing.assert_allclose(sorted(fitter.Smax), sorted(SMAX * np.asarray(SCALES)), rtol=0.03)

    for measured, predicted in ((fitter.assoc_lst, fitter.signal_assoc_fit),
                                (fitter.disso_lst, fitter.signal_disso_fit)):
        if predicted is not None:
            np.testing.assert_allclose(
                [signal[0] for signal, first in zip(predicted, first_steps) if first],
                [signal[0] for signal, first in zip(measured, first_steps) if first], atol=0.03)
            difference = np.concatenate(measured) - np.concatenate(predicted)
            assert np.sqrt(np.mean(difference**2)) < 0.002 * max(1, np.concatenate(measured).max())


@pytest.mark.parametrize("shared_capacity", [False, True])
def test_explicit_cycle_rejects_overlapping_sensors_before_storing_fits(tmp_path, shared_capacity):
    analyzer = _experiment(tmp_path, "one_to_one")
    data = analyzer.combined_ligand_conc_df.copy()
    data["Cycle_ID"] = 0
    if shared_capacity:
        data["Smax_ID"] = 7
    # A valid sample comes first. A later error must not leave a partial update.
    data.loc[data.Sensor == SENSORS[0], "SampleID"] = "other"
    data = data.sample(frac=1, random_state=2).sort_values("SampleID")

    with pytest.raises(ValueError, match="Cycle_ID 0 .*overlap") as error:
        analyzer.generate_fittings(data)

    message = str(error.value)
    assert all(token in message for token in ("sample", "replicates", *SENSORS[1:]))
    assert not analyzer.fittings


@pytest.mark.parametrize("offset", [T_ASSOC - 2, T_ASSOC + 2, T_ASSOC + T_DISSO - 2])
def test_explicit_cycle_checks_full_injection_window(tmp_path, offset):
    analyzer = _experiment(tmp_path, "one_to_one")
    data = analyzer.combined_ligand_conc_df.copy()
    data["Cycle_ID"] = "shared"
    # Keep just the first injection on two sensors and offset the second clock.
    data["Select"] = (data.Sensor != SENSORS[2]) & (data.Analyte_location == data.Analyte_location.min())
    get_step = analyzer.experiments["replicates"].get_step_xy

    def shifted(sensor, *args):
        values = get_step(sensor, *args)
        if sensor == SENSORS[1] and args[-1] == "x":
            return values + offset
        return values

    analyzer.add_experiment(SimpleNamespace(get_step_xy=shifted), "replicates")
    if offset < T_ASSOC + T_DISSO - 2:
        with pytest.raises(ValueError, match="Cycle_ID.*overlap"):
            analyzer.generate_fittings(data)
    else:
        analyzer.generate_fittings(data)
        assert analyzer.fittings["sample"].cycle_id == (0, 0)


def test_shorter_trace_does_not_hide_cross_sensor_overlap(tmp_path):
    analyzer = _experiment(tmp_path, "one_to_one")
    data = analyzer.combined_ligand_conc_df.copy()
    data["Cycle_ID"] = "shared"
    # Sensor 1 has two nested windows, [0, 208] and [10, 114]. Sensor 2
    # begins at 150, overlapping only the longer one.
    data["Select"] = False
    first, second = data.index[data.Sensor == SENSORS[0]][:2]
    third = data.index[data.Sensor == SENSORS[1]][0]
    data.loc[[first, second, third], "Select"] = True
    get_step = analyzer.experiments["replicates"].get_step_xy

    def shifted(sensor, *args):
        values = get_step(sensor, *args)
        if args[-1] != "x":
            return values
        if sensor == SENSORS[1]:
            return values + 150
        if args[1] == data.at[second, "Analyte_location"]:
            return 10 + (values - T_ASSOC - T_DISSO) / 2
        return values

    analyzer.add_experiment(SimpleNamespace(get_step_xy=shifted), "replicates")
    with pytest.raises(ValueError, match="Cycle_ID.*overlap"):
        analyzer.generate_fittings(data)


def test_explicit_cycle_ignores_unselected_and_zero_dose_injections(tmp_path):
    analyzer = _experiment(tmp_path, "one_to_one")
    data = analyzer.combined_ligand_conc_df.copy()
    data["Cycle_ID"] = "first"
    data.loc[data.Sensor == SENSORS[1], "Select"] = False
    concentration = next(column for column in data if "[Analyte]" in column)
    data.loc[data.Sensor == SENSORS[2], concentration] = 0
    analyzer.generate_fittings(data)
    assert analyzer.fittings["sample"].cycle_id == (0,) * len(CONCS)


def test_explicit_cycle_scoped_to_sample_and_experiment(tmp_path):
    analyzer = _experiment(tmp_path, "one_to_one")
    data = analyzer.combined_ligand_conc_df.copy()
    data["Cycle_ID"] = 1
    analyzer.add_experiment(analyzer.experiments["replicates"], "second")
    data["Experiment"] = "replicates"
    data.loc[data.Sensor == SENSORS[1], "Experiment"] = "second"
    data.loc[data.Sensor == SENSORS[2], "SampleID"] = "other"
    analyzer.generate_fittings(data)
    assert len(set(analyzer.fittings["sample"].cycle_id)) == 2
    assert len(set(analyzer.fittings["other"].cycle_id)) == 1


def test_explicit_cycle_ids_are_independent_of_smax_group(tmp_path):
    """Keep the cycles independent when they intentionally share one capacity."""
    analyzer = _experiment(tmp_path, 'one_to_one', scales=(1.0, 1.0, 1.0))
    selected = analyzer.combined_ligand_conc_df.copy()
    selected['Cycle_ID'] = selected['Sensor'].map(dict(zip(SENSORS, ('first', 'second', 'third'))))
    selected['Smax_ID'] = 14
    analyzer.generate_fittings(selected)
    fitter = analyzer.fittings['sample']

    assert len(set(fitter.cycle_id)) == 3
    assert set(fitter.smax_id) == {0}
    fitter.fit_one_site_assoc_and_disso(shared_smax=True)
    np.testing.assert_allclose(fitter.params, [KD, KOFF, SMAX], rtol=0.03)
    fitter.calculate_ci95()
    ci = fitter.fit_params_kinetics_ci95
    estimates = np.array([fitter.Kd, fitter.k_off])
    assert np.all(ci['95% CI lower'] < estimates)
    assert np.all(ci['95% CI upper'] > estimates)
    assert fitter.validate_fit_result()
    fitter.cycle_id = (0,) * len(fitter.cycle_id)
    with pytest.raises(ValueError, match="Fitting data have changed"):
        fitter.validate_fit_result()


def test_qc_checks_the_final_injection_of_each_replicate(tmp_path):
    """A shorter replicate's final dissociation must still participate in QC."""
    analyzer = _experiment(tmp_path, 'one_to_one')
    analyzer.generate_fittings(analyzer.combined_ligand_conc_df)
    fitter = analyzer.fittings['sample']
    last_first_cycle = len(CONCS) - 1
    fitter.time_assoc_lst[last_first_cycle] -= 10.0
    checks = association_equilibria(fitter, min_signal_to_noise=10.0, max_slope=0.5)
    assert not has_rising_dissociation(fitter, checks)
    old = fitter.disso_lst[last_first_cycle]
    fitter.disso_lst[last_first_cycle] = np.linspace(0, 1, old.size)
    assert has_rising_dissociation(fitter, checks)



@pytest.mark.parametrize("region", ["association", "joint"])
@pytest.mark.parametrize("trim_time", [0, 4])
def test_leave_one_out_recovers_rates_after_missing_sck_injections(tmp_path, region, trim_time):
    analyzer = _experiment(tmp_path, "one_to_one")
    analyzer.generate_fittings(analyzer.combined_ligand_conc_df, trim_time=trim_time)
    fitter = analyzer.fittings["sample"]

    if region == "association":
        fitter.fit_one_site_association(shared_smax=True)
    else:
        fitter.fit_one_site_assoc_and_disso(shared_smax=True)
    fitter.calc_leave_one_out_errors()

    # Omitting the first injection of any cycle leaves a nonzero initial
    # signal at the next injection. Its state must come from the observations.
    assert len(fitter.Kd_loo) == len(fitter.k_off_loo) == len(fitter.cycle_id)
    np.testing.assert_allclose(fitter.Kd_loo, KD, rtol=0.03)
    np.testing.assert_allclose(fitter.k_off_loo, KOFF, rtol=0.03)


def test_generate_fittings_preserves_legacy_timing_without_cycle_metadata(tmp_path):
    analyzer = _experiment(tmp_path, "one_to_one")
    experiment = analyzer.experiments["replicates"]
    analyzer.add_experiment(SimpleNamespace(get_step_xy=experiment.get_step_xy), "replicates")
    data = analyzer.combined_ligand_conc_df
    analyzer.generate_fittings(data[data["Sensor"] == SENSORS[0]])
    fitter = analyzer.fittings["sample"]

    assert fitter.cycle_id is None
    assert fitter.is_single_cycle
    fitter.fit_one_site_assoc_and_disso(shared_smax=True)
    np.testing.assert_allclose(fitter.params[:2], [KD, KOFF], rtol=0.03)


@pytest.mark.parametrize(("cycles", "message"), [
    ((0, 0), "one entry per association trace"),
    ((0, 1, 0), "must be consecutive"),
])
def test_association_state_flags_validate_cycle_ids(cycles, message):
    assoc = [np.array([0, 1]), np.array([4, 5]), np.array([8, 9])]
    disso = [np.array([2, 3]), np.array([6, 7]), np.array([10, 11])]
    with pytest.raises(ValueError, match=message):
        association_state_flags(assoc, disso, cycles)


def test_fitter_requires_one_cycle_id_per_trace():
    time = np.arange(6, dtype=float)
    with pytest.raises(ValueError, match="one entry per association trace"):
        KineticsFitter([time, time], [time, time], [1.0, 2.0], cycle_id=[0])


def test_cycle_aware_association_requires_dissociation_times():
    time = np.arange(6, dtype=float)
    with pytest.raises(ValueError, match="disso_time_lst is required"):
        fit_one_site_association(
            [time], [time], [1.0], [KD, KOFF, SMAX], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0],
            cycle_id=[0],
        )



@pytest.mark.parametrize(("case", "solver_name"), [
    ("one_to_one", "fit_one_site_assoc_and_disso"),
    ("association", "fit_one_site_association"),
    ("one_to_one_mtl", "fit_one_site_assoc_and_disso_ktr"),
    ("one_to_one_if_variable_signal", "fit_induced_fit_sites_assoc_and_disso"),
    ("two_to_one_cooperative", "fit_two_site_assoc_and_disso"),
    ("heterogeneous_ligand", "fit_two_site_heterogeneous_ligand_assoc_and_disso"),
    ("bivalent_analyte", "fit_bivalent_analyte_assoc_and_disso"),
])
def test_rss_profile_refits_preserve_independent_sck_cycles(tmp_path, monkeypatch, case, solver_name):
    analyzer = _experiment(tmp_path, case)
    analyzer.generate_fittings(analyzer.combined_ligand_conc_df, trim_time=4)
    fitter = analyzer.fittings["sample"]

    # A reset to a nonzero time cannot identify the cycle start from timing alone.
    fitter.time_assoc_lst = [time + 20 for time in fitter.time_assoc_lst]
    fitter.time_disso_lst = [time + 20 for time in fitter.time_disso_lst]
    if case == "association":
        fit_options = {"fitting_region": "association"}
    elif case == "bivalent_analyte":
        fit_options = {"fitting_model": "bivalent_analyte"}
    else:
        fit_options = CASES.get(case, {}).get("fit", {})
    successful, failed = analyzer.submit_kinetics_fitting(
        shared_smax=True, compute_k_obs=False, force=True, **fit_options,
    )
    assert successful == [fitter] and not failed

    cycle_ids = np.asarray(fitter.cycle_id)
    first_steps = np.r_[True, cycle_ids[1:] != cycle_ids[:-1]]
    original = getattr(surface, solver_name)
    trials = []

    def record_refit(*args, **kwargs):
        assert kwargs["cycle_id"] == fitter.cycle_id
        result = original(*args, **kwargs)
        starts = np.array([trace[0] for trace in result[2]])
        np.testing.assert_allclose(starts[first_steps], 0, atol=1e-8)
        assert np.any(starts[~first_steps] > 0)
        trials.append(result[0])
        return result

    monkeypatch.setattr(surface, solver_name, record_refit)
    analyzer.calculate_asymmetric_error()

    assert trials
    ci = fitter.fit_params_kinetics_ci95
    assert np.isfinite(ci[["95% CI lower", "95% CI upper"]]).any().any()
    assert fitter.fit_results[fitter.active_fit_result]["fit_params_kinetics_ci95"].equals(ci)


def test_sck_amplitude_bound_retry_preserves_the_cycle_ids(tmp_path, monkeypatch):
    analyzer = _experiment(tmp_path, "one_to_one", scales=(1.0, 1.0, 1.0))
    selected = analyzer.combined_ligand_conc_df.copy()
    selected["Cycle_ID"] = selected["Sensor"].map(dict(zip(SENSORS, ("first", "second", "third"))))
    selected["Smax_ID"] = 14
    analyzer.generate_fittings(selected, trim_time=4)
    fitter = analyzer.fittings["sample"]
    fitter.time_assoc_lst = [time + 20 for time in fitter.time_assoc_lst]
    fitter.time_disso_lst = [time + 20 for time in fitter.time_disso_lst]
    fitter.fit_one_site_assoc_and_disso(shared_smax=True)
    cap = fitter.params[-1]
    fitter.high_bounds[-1] = cap

    original = surface.fit_one_site_assoc_and_disso
    reference_caps, trial_caps = [], []

    def record_refit(*args, **kwargs):
        assert kwargs["cycle_id"] == fitter.cycle_id
        caps = trial_caps if kwargs.get("fixed_Kd") or kwargs.get("fixed_koff") else reference_caps
        caps.append(kwargs["high_bounds"][-1])
        return original(*args, **kwargs)

    monkeypatch.setattr(surface, "fit_one_site_assoc_and_disso", record_refit)
    fitter.calculate_ci95()

    assert reference_caps == [5 * cap]
    assert trial_caps and all(bound == 5 * cap for bound in trial_caps)
    assert fitter.high_bounds[-1] == cap
    ci = fitter.fit_params_kinetics_ci95
    assert np.all(ci["95% CI lower"] < [fitter.Kd, fitter.k_off])
    assert np.all(ci["95% CI upper"] > [fitter.Kd, fitter.k_off])
