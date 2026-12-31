"""Joint surface kinetic fits with independent SCK clocks and shared rates."""

from functools import lru_cache, partial
from types import SimpleNamespace

import numpy as np
import pytest

from pykingenie import KineticsAnalyzer, SprTextExperiment, SurfaceCsvExperiment
import pykingenie.fitter_surface as surface
from pykingenie.utils import signal_surface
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
from .test_bivalent_analyte import COARSE_GRID, TRUTH as BIVALENT_TRUTH
from .test_surface_csv_single_cycle_models import (
    CASES, CONCS, T_ASSOC, T_DISSO, T_DISSO_END, write_single_cycle_files,
)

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


def _experiment(tmp_path, case, scales=SCALES, *, sparse=False, clock_offsets=None, legacy_timing=False,
                late_start=False, association_time=T_ASSOC, wash_time=T_DISSO):
    concentrations = [0.25, 0.5, 2.0, 8.0, 16.0] if case == 'bivalent_analyte' else CONCS
    starts = 40 + np.arange(len(concentrations)) * (association_time + wash_time)
    ends = starts + association_time
    step = 2.0
    time_assoc = np.arange(0, association_time, step)
    columns = []
    rng = np.random.default_rng(20)
    for scale, offset in zip(scales, clock_offsets or (0,) * len(scales)):
        if case == 'bivalent_analyte':
            assoc, disso, state = _bivalent(scale)
            scale = 1.0
        else:
            assoc, disso, state = CASES[case]['sim']() if case in CASES else _one_site()

        phases = [np.zeros(int(starts[0] / step))]
        for index, concentration in enumerate(concentrations):
            assoc_grid = time_assoc if legacy_timing else np.r_[time_assoc, association_time]
            signal, state = assoc(assoc_grid, concentration, state)
            phases.append(signal[:len(time_assoc)])
            last = index == len(concentrations) - 1
            time_disso = np.arange(0, (T_DISSO_END if last else wash_time) + step, step)
            signal, state = disso(time_disso, state)
            # The state at the recorded switch is carried into the next injection.
            phases.append(signal[:-1])
        signal = np.concatenate(phases) * scale
        signal += rng.normal(0, 0.0003 * max(1, signal.max()), signal.size)
        time = np.arange(signal.size) * step
        if sparse:
            keep = np.ones(time.size, dtype=bool)
            for switch in np.r_[starts[1:], ends]:
                keep &= (time < switch - 2 * step) | (time >= switch + 2 * step)
            time, signal = time[keep], signal[keep]
        if late_start:
            keep = time != starts[0]
            time, signal = time[keep], signal[keep]
        columns.extend([time + offset, signal])

    path = tmp_path / "replicates.txt"
    np.savetxt(path, np.column_stack(columns), delimiter="\t",
               header="\t".join(f"{name}_{axis}" for name in SENSORS for axis in "XY"), comments="")
    experiment = SprTextExperiment("replicates")
    if clock_offsets is not None:
        start_times = {sensor: (starts + offset).tolist() for sensor, offset in zip(SENSORS, clock_offsets)}
        end_times = {sensor: (ends + offset).tolist() for sensor, offset in zip(SENSORS, clock_offsets)}
    else:
        start_times, end_times = starts.tolist(), ends.tolist()
    experiment.read_file(path, single_cycle=True, sample_id="sample",
                         association_start=start_times, association_end=end_times,
                         concentrations=concentrations)
    experiment.align_association()
    analyzer = KineticsAnalyzer()
    analyzer.add_experiment(experiment, experiment.name)
    analyzer.merge_ligand_conc_df()
    return analyzer


def _configure_bivalent_fit(fitter, monkeypatch):
    """Use the small search grid and reuse identical integrations within one test."""
    # AI-assisted. The routing test in test_bivalent_analyte exercises the default grid.
    fit = fitter.fit_bivalent_analyte_assoc_and_disso
    monkeypatch.setattr(fitter, "fit_bivalent_analyte_assoc_and_disso", partial(fit, **COARSE_GRID))

    # Perturbing a replicate's capacity or initial state leaves the other cycles
    # unchanged. Key on the full clock, starting populations, rates and tolerance.
    solve = signal_surface._solve_bivalent_analyte

    @lru_cache(maxsize=512)
    def integrate(clock, initial, *args, **kwargs):
        return solve(np.frombuffer(clock, dtype=float), initial, *args, **kwargs)

    def reuse(tau, x0, *args, **kwargs):
        clock = np.asarray(tau, dtype=float).tobytes()
        return integrate(clock, tuple(x0), *args, **kwargs).copy()

    monkeypatch.setattr(signal_surface, "_solve_bivalent_analyte", reuse)


@pytest.mark.parametrize("case", [*CASES, "one_to_one", "bivalent_analyte", "association", "dissociation"])
@pytest.mark.parametrize("late_start", [False, True])
def test_joint_recovery_for_three_overlapping_sck_replicates(tmp_path, case, late_start, monkeypatch):
    """Recover global rates with gaps at both types of switch and empty cycle starts."""
    analyzer = _experiment(tmp_path, case, sparse=True, late_start=late_start)
    data = analyzer.combined_ligand_conc_df
    assert "Cycle_ID" not in data
    # Deliberately shuffle the incoming table to exercise within-cycle ordering.
    analyzer.generate_fittings(data.sample(frac=1, random_state=2))
    fitter = analyzer.fittings["sample"]
    cycle_ids = np.asarray(fitter.cycle_id)
    first_steps = np.r_[True, cycle_ids[1:] != cycle_ids[:-1]]
    assert len(set(cycle_ids)) == len(set(fitter.smax_id)) == 3
    if late_start:
        np.testing.assert_array_equal(fitter.association_delays, 2.0 * first_steps)
    else:
        assert fitter.association_delays is None
    assert [t[0] for t, first in zip(fitter.time_assoc_lst, first_steps) if first] == [0, 0, 0]
    assert len(fitter.time_assoc_lst) == 3 * len(CONCS)
    for cycle in np.unique(cycle_ids):
        steps = [t[0] for t, identity in zip(fitter.time_assoc_lst, cycle_ids) if identity == cycle]
        assert np.all(np.diff(steps) > 0)

    if case in CASES:
        fit_options = CASES[case]['fit']
    elif case == 'bivalent_analyte':
        _configure_bivalent_fit(fitter, monkeypatch)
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


def test_loo_combines_a_cycle_and_independent_curves_with_shared_smax(tmp_path):
    """Every omission must preserve the independent starts outside the cycle."""
    analyzer = _experiment(tmp_path, "one_to_one", scales=(1.0, 1.0, 1.0), legacy_timing=True)
    raw = analyzer.experiments["replicates"]
    # Use only the table's cycle IDs, without instrument-specific cycle metadata.
    analyzer.add_experiment(SimpleNamespace(get_step_xy=raw.get_step_xy), "replicates")
    table = analyzer.combined_ligand_conc_df
    concentration = next(name for name in table if "[Analyte]" in name)
    # One complete SCK series and two independent first injections.
    selected = table[(table["Sensor"] == SENSORS[0]) | (table[concentration] == CONCS[0])].copy()
    selected["Experiment"] = "replicates"
    selected["Cycle_ID"] = selected["Sensor"].map({SENSORS[0]: "series"})
    selected["Smax_ID"] = 1
    analyzer.generate_fittings(selected)
    fitter = analyzer.fittings["sample"]
    assert fitter.cycle_id == (0,) * len(CONCS) + (None, None)
    assert fitter.initial_state_traces == ()

    fitter.fit_one_site_assoc_and_disso(shared_smax=True)
    assert analyzer.calculate_leave_one_out_errors() == ([fitter], [])
    assert len(fitter.Kd_loo) == len(fitter.k_off_loo) == len(selected)
    for values, truth, sd in [(fitter.Kd_loo, KD, fitter.Kd_loo_std),
                              (fitter.k_off_loo, KOFF, fitter.k_off_loo_std)]:
        np.testing.assert_allclose(values, truth, rtol=0.03)
        assert sd == pytest.approx(np.std(values))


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
def test_leave_one_out_propagates_through_recorded_sck_injections(tmp_path, monkeypatch, region, trim_time):
    analyzer = _experiment(tmp_path, "one_to_one", sparse=True, late_start=True)
    analyzer.generate_fittings(analyzer.combined_ligand_conc_df, trim_time=trim_time)
    fitter = analyzer.fittings["sample"]

    if region == "association":
        fitter.fit_one_site_association(shared_smax=True)
        solver_name = "fit_one_site_association"
    else:
        fitter.fit_one_site_assoc_and_disso(shared_smax=True)
        solver_name = "fit_one_site_assoc_and_disso"
    solver = getattr(surface, solver_name)
    tested = []

    def record_refit(*args, **kwargs):
        omitted = len(tested)
        cycles = fitter.cycle_id
        linked = omitted + 1 < len(cycles) and cycles[omitted] == cycles[omitted + 1]
        assert "fit_initial_state_at" not in kwargs
        for name in ("cycle_transitions", "cycle_id", "phase_switches", "association_delays"):
            values = getattr(fitter, name)
            expected = values if linked else values[:omitted] + values[omitted + 1:]
            assert kwargs[name] == expected
        if linked:
            for phase in (["assoc"] if region == "association" else ["assoc", "disso"]):
                masks = kwargs["mask_lst" if region == "association" else phase + "_mask_lst"]
                for j, times in enumerate(getattr(fitter, "time_" + phase + "_lst")):
                    expected = (times - times[0] >= trim_time) & (j != omitted)
                    np.testing.assert_array_equal(masks[j], expected)
        tested.append(omitted)
        return solver(*args, **kwargs)

    monkeypatch.setattr(surface, solver_name, record_refit)
    fitter.calc_leave_one_out_errors()
    assert len(tested) == len(fitter.cycle_id)

    # Omitting the first injection of any cycle leaves a nonzero initial
    # signal at the next injection. Its state follows the recorded timing.
    assert len(fitter.Kd_loo) == len(fitter.k_off_loo) == len(fitter.cycle_id)
    np.testing.assert_allclose(fitter.Kd_loo, KD, rtol=0.03)
    np.testing.assert_allclose(fitter.k_off_loo, KOFF, rtol=0.03)


def test_generate_fittings_preserves_legacy_timing_without_cycle_metadata(tmp_path):
    analyzer = _experiment(tmp_path, "one_to_one", legacy_timing=True)
    experiment = analyzer.experiments["replicates"]
    analyzer.add_experiment(SimpleNamespace(get_step_xy=experiment.get_step_xy), "replicates")
    data = analyzer.combined_ligand_conc_df
    analyzer.generate_fittings(data[data["Sensor"] == SENSORS[0]])
    fitter = analyzer.fittings["sample"]

    assert fitter.cycle_id is None
    assert fitter.phase_switches is None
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
    # AI-assisted. Shorten repeated integrations, keeping the long final wash and
    # at least ten association points for seeding after the switch gaps and trim.
    timing = dict(association_time=40, wash_time=20) if case == "bivalent_analyte" else {}
    analyzer = _experiment(tmp_path, case, sparse=True, clock_offsets=(0, 4, 8), **timing)
    analyzer.generate_fittings(analyzer.combined_ligand_conc_df, trim_time=4)
    fitter = analyzer.fittings["sample"]
    assert fitter.cycle_transitions == (None, *((6.0, 4.0),) * 4) * 3
    assert fitter.initial_state_traces == ()

    # A reset to a nonzero time cannot identify the cycle start from timing alone.
    fitter.time_assoc_lst = [time + 20 for time in fitter.time_assoc_lst]
    fitter.time_disso_lst = [time + 20 for time in fitter.time_disso_lst]
    if case == "association":
        fit_options = {"fitting_region": "association"}
    elif case == "bivalent_analyte":
        _configure_bivalent_fit(fitter, monkeypatch)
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
        assert kwargs["cycle_transitions"] == fitter.cycle_transitions
        assert kwargs["phase_switches"] == fitter.phase_switches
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
    details = fitter.df_fit_ci95_details
    assert details[ci.columns].equals(ci)
    n_trials = len(trials)
    precision = analyzer.check_rss_precision()["sample"]["parameters"]
    assert len(trials) == n_trials
    eligible = ci[~ci["Parameter"].isin(["fraction_site1", "Signal ratio (AL/ALint)"])]
    assert precision[ci.columns].equals(eligible.reset_index(drop=True))
    for side in ("Lower", "Upper"):
        resolved = details[f"{side} status"].eq("resolved")
        assert resolved.equals(ci[f"95% CI {side.lower()}"].notna())
        assert details[f"{side} reason"].isna().equals(resolved)
    assert fitter.fit_results[fitter.active_fit_result]["df_fit_ci95_details"].equals(details)
    assert np.isfinite(ci[["95% CI lower", "95% CI upper"]]).any().any()
    if case == "bivalent_analyte":
        # All four fitted parameters and the derived second-arm Kd need both endpoints.
        assert len(ci) == 5
        assert np.isfinite(ci[["95% CI lower", "95% CI upper"]]).all().all()
    assert fitter.fit_results[fitter.active_fit_result]["fit_params_kinetics_ci95"].equals(ci)


def test_sck_trial_amplitude_bound_retry_preserves_the_cycle_ids(tmp_path, monkeypatch):
    analyzer = _experiment(tmp_path, "one_to_one", scales=(1.0, 1.0, 1.0))
    selected = analyzer.combined_ligand_conc_df.copy()
    selected["Cycle_ID"] = selected["Sensor"].map(dict(zip(SENSORS, ("first", "second", "third"))))
    selected["Smax_ID"] = 14
    analyzer.generate_fittings(selected, trim_time=4)
    fitter = analyzer.fittings["sample"]
    fitter.time_assoc_lst = [time + 20 for time in fitter.time_assoc_lst]
    fitter.time_disso_lst = [time + 20 for time in fitter.time_disso_lst]
    fitter.fit_one_site_assoc_and_disso(shared_smax=True)
    cap = 1.2 * fitter.params[-1]
    fitter.high_bounds[-1] = cap

    original = surface.fit_one_site_assoc_and_disso
    reference_caps, trial_caps = [], {"Kd": [], "koff": []}

    def record_refit(*args, **kwargs):
        assert kwargs["cycle_id"] == fitter.cycle_id
        is_trial = kwargs.get("fixed_Kd") or kwargs.get("fixed_koff")
        bounds = kwargs["high_bounds"][-1]
        if is_trial:
            trial_caps["Kd" if kwargs.get("fixed_Kd") else "koff"].append(bounds)
        else:
            reference_caps.append(bounds)
        result = original(*args, **kwargs)
        if is_trial and bounds == cap:
            result[0][-1] = cap
        return result

    monkeypatch.setattr(surface, "fit_one_site_assoc_and_disso", record_refit)
    fitter.calculate_ci95()

    assert reference_caps == [5 * cap, 5 * cap]
    # Each profile subdivides the blocked step before retrying at 5x.
    for attempts in trial_caps.values():
        first_retry = attempts.index(5 * cap)
        assert first_retry > 1
        assert attempts[:first_retry] == [cap] * first_retry
        assert all(bound == 5 * cap for bound in attempts[first_retry:])
    assert fitter.high_bounds[-1] == cap
    ci = fitter.fit_params_kinetics_ci95
    assert np.all(ci["95% CI lower"] < [fitter.Kd, fitter.k_off])
    assert np.all(ci["95% CI upper"] > [fitter.Kd, fitter.k_off])


def _exclude_leading_injections(data, counts):
    concentration = next(name for name in data if "[Analyte]" in name)
    for sensor, count in zip(SENSORS, counts, strict=True):
        sensor_rows = data["Sensor"] == sensor
        doses = data.loc[sensor_rows, concentration].sort_values().unique()
        data.loc[sensor_rows & data[concentration].isin(doses[:count]), "Select"] = False
    return data


@pytest.mark.parametrize(("excluded", "traces"), [((3, 0, 0), (0,)), ((3, 2, 0), (0, 2))])
def test_initial_state_array_invalidates_stale_fit_and_recovers_rates(tmp_path, excluded, traces):
    analyzer = _experiment(tmp_path, "one_to_one")
    data = _exclude_leading_injections(analyzer.combined_ligand_conc_df.copy(), excluded)
    analyzer.generate_fittings(data)
    fitter = analyzer.fittings["sample"]
    assert fitter.initial_state_traces == traces
    fitter.initial_state_traces = ()
    fitter.fit_one_site_assoc_and_disso()
    assert fitter.signal_assoc_fit[0][0] == 0

    fitter.initial_state_traces = np.asarray(traces)
    with pytest.raises(ValueError, match="sample.*Fitting data have changed"):
        analyzer.create_export_df(type="fit")
    with pytest.raises(ValueError, match="sample.*Fitting data have changed"):
        analyzer.classify_kinetics_fits()

    fitter.fit_one_site_assoc_and_disso()
    np.testing.assert_allclose([fitter.Kd, fitter.k_off], [KD, KOFF], rtol=0.01)
    for trace in traces:
        assert fitter.signal_assoc_fit[trace][0] == pytest.approx(fitter.assoc_lst[trace][0], abs=0.003)
    fitter.initial_state_traces = traces
    assert fitter.validate_fit_result()


@pytest.mark.parametrize(("selection", "shared_smax"), [
    ("inferred", True),
    ("explicit", True),
    ("prefiltered", True),
    ("inferred", False),
])
def test_sck_recovers_kd_when_leading_injections_are_excluded(tmp_path, selection, shared_smax):
    analyzer = _experiment(tmp_path, "one_to_one")
    data = _exclude_leading_injections(analyzer.combined_ligand_conc_df.copy(), (3, 2, 0))
    if selection == "explicit":
        data["Cycle_ID"] = data["Sensor"]
    elif selection == "prefiltered":
        data = data[data["Select"]]
    analyzer.generate_fittings(data)
    fitter = analyzer.fittings["sample"]

    assert fitter.initial_state_traces == (0, 2)
    assert fitter.lig_conc_lst == CONCS[3:] + CONCS[2:] + CONCS
    fitter.fit_one_site_assoc_and_disso(shared_smax=shared_smax)

    np.testing.assert_allclose([fitter.Kd, fitter.k_off], [KD, KOFF], rtol=0.01)
    for trace in fitter.initial_state_traces:
        assert fitter.assoc_lst[trace][0] > 0.08
        assert fitter.signal_assoc_fit[trace][0] == pytest.approx(fitter.assoc_lst[trace][0], abs=0.003)
    assert fitter.signal_assoc_fit[5][0] == 0.0

    if selection == "inferred" and shared_smax:
        _, _, refitted, _ = surface.fit_one_site_assoc_and_disso(
            fitter.assoc_lst, fitter.time_assoc_lst, fitter.lig_conc_lst,
            fitter.disso_lst, fitter.time_disso_lst, fitter.params, fitter.low_bounds, fitter.high_bounds,
            smax_idx=fitter.smax_id, shared_smax=shared_smax, cycle_id=fitter.cycle_id,
            cycle_transitions=fitter.cycle_transitions, fit_initial_state_at=fitter.initial_state_traces,
            phase_switches=fitter.phase_switches, s0_guesses=[None] * len(fitter.assoc_lst),
        )
        np.testing.assert_allclose(refitted, fitter.signal_assoc_fit, atol=1e-8)
        fitter.calculate_ci95()
        ci = fitter.fit_params_kinetics_ci95
        assert np.all(ci["95% CI lower"] < [fitter.Kd, fitter.k_off])
        assert np.all(ci["95% CI upper"] > [fitter.Kd, fitter.k_off])
        fitter.calc_leave_one_out_errors()
        assert len(fitter.Kd_loo) == len(fitter.lig_conc_lst)
        np.testing.assert_allclose(fitter.Kd_loo, KD, rtol=0.03)
        fitter.initial_state_traces = ()
        with pytest.raises(ValueError, match="Fitting data have changed"):
            fitter.validate_fit_result()


@pytest.mark.parametrize(("case", "state_width"), [
    ("association", 1),
    ("one_to_one_mtl", 1),
    ("two_to_one_cooperative", 2),
    ("heterogeneous_ligand", 2),
    ("one_to_one_if", 2),
    ("bivalent_analyte", 2),
])
def test_sck_models_fit_separate_initial_states_after_leading_exclusions(tmp_path, case, state_width, monkeypatch):
    if case == "bivalent_analyte":
        # AI-assisted. Shorter injections reduce integration time on every profile refit.
        # Keep the long final wash and both partially occupied starts.
        analyzer = _experiment(tmp_path, case, association_time=30, wash_time=20)
    else:
        analyzer = _experiment(tmp_path, "one_to_one" if case == "association" else case)
    data = _exclude_leading_injections(analyzer.combined_ligand_conc_df.copy(), (2, 1, 0))
    analyzer.generate_fittings(data, trim_time=4)
    fitter = analyzer.fittings["sample"]
    assert fitter.initial_state_traces == (0, 3)
    if case == "one_to_one_mtl":
        fitter.initial_state_traces = np.asarray(fitter.initial_state_traces)

    if case == "bivalent_analyte":
        _configure_bivalent_fit(fitter, monkeypatch)
        fitter.fit_bivalent_analyte_assoc_and_disso()
        truth = [BIVALENT_TRUTH[key] for key in ("Kd1", "koff1", "ka2", "kd2")]
        np.testing.assert_allclose(fitter.params[:4], truth, rtol=0.05)
    else:
        options = {"fitting_region": "association"} if case == "association" else CASES[case]["fit"]
        fitted, failed = analyzer.submit_kinetics_fitting(
            shared_smax=True, compute_k_obs=False, force=True, **options,
        )
        assert fitted == [fitter] and not failed
        expected = {"Kd [µM]": KD, "k_off [1/s]": KOFF} if case == "association" else CASES[case]["expected"]
        for name, value in expected.items():
            actual = fitter.fit_params_kinetics[name].to_numpy()
            if name == "Ktr":
                np.testing.assert_allclose(sorted(actual), sorted(value * np.asarray(SCALES)), rtol=0.05)
            else:
                np.testing.assert_allclose(actual, value, rtol=0.05)

    for trace in fitter.initial_state_traces:
        tolerance = 0.03 if case == "bivalent_analyte" else 0.003
        assert fitter.signal_assoc_fit[trace][0] == pytest.approx(fitter.assoc_lst[trace][0], abs=tolerance)
    assert fitter.signal_assoc_fit[7][0] == 0.0

    fitter.create_fitting_bounds_table()
    states = fitter.fit_params_kinetics_bounds[
        fitter.fit_params_kinetics_bounds["Parameter"].str.startswith("Initial state")
    ]
    assert len(states) == 2 * state_width
    for trace in fitter.initial_state_traces:
        for state in range(state_width):
            label = f"Initial state {state + 1} (curve {trace + 1})"
            assert label in fitter.fit_params_kinetics_correlation
    assert (states["Lower bound"] == 0.0).all()
    assert (states["Upper bound"] == 1.0).all()
    assert len(fitter.Smax) == 3 * (2 if case == "two_to_one_cooperative" else 1)
    assert len(fitter.params) == len(fitter.p0) == len(fitter.low_bounds) == len(fitter.high_bounds)

    if case in ("one_to_one_mtl", "bivalent_analyte"):
        fitter.calculate_ci95()
        ci = fitter.fit_params_kinetics_ci95[["95% CI lower", "95% CI upper"]]
        assert np.isfinite(ci.to_numpy()).all()
        if case == "bivalent_analyte":
            estimates = [*fitter.params[:4], fitter.k_d2 / fitter.k_a2]
            assert (ci["95% CI lower"] < estimates).all()
            assert (ci["95% CI upper"] > estimates).all()
    if case == "one_to_one_mtl":
        fitter.calc_leave_one_out_errors()
        assert len(fitter.Kd_loo) == len(fitter.lig_conc_lst)
        np.testing.assert_allclose(fitter.Kd_loo, KD, rtol=0.03)


@pytest.mark.parametrize("joint", [True, False])
@pytest.mark.parametrize("sparse", [False, True])
def test_one_site_profiles_refit_and_count_only_unknown_starts(tmp_path, monkeypatch, joint, sparse):
    from pykingenie.utils import fitting_surface as models

    analyzer = _experiment(tmp_path, "one_to_one", sparse=sparse)
    data = _exclude_leading_injections(analyzer.combined_ligand_conc_df.copy(), (1, 0, 0))
    analyzer.generate_fittings(data, trim_time=4)
    fitter = analyzer.fittings["sample"]
    method = "fit_one_site_assoc_and_disso" if joint else "fit_one_site_association"
    getattr(fitter, method)(shared_smax=True)

    assert fitter.initial_state_traces == (0,)
    # Even when the first retained sample is late, the fitted occupancy is
    # already the occupancy at that reading, so it must not be advanced again.
    assert fitter.association_delays is None
    assert fitter.cycle_transitions[0] is None
    assert fitter.cycle_transitions[1] == ((6.0, 4.0) if sparse else (2.0, 0.0))
    assert len(fitter.Smax) == len(SENSORS)
    expected_count = 2 + len(SENSORS) + 1
    assert fitter.fit_parameter_count == len(fitter.params) == expected_count
    assert 0 < fitter.params[-1] < 1
    assert fitter.signal_assoc_fit[0][0] == pytest.approx(fitter.Smax[0] * fitter.params[-1])
    assert fitter.signal_assoc_fit[len(CONCS) - 1][0] == 0.0

    # Track the actual constrained fits and the degrees of freedom used for the RSS cutoff.
    fit = getattr(surface, method)
    cutoff = models.rss_p
    occupancies = {"Kd": [], "koff": []}
    counts = []

    def record_fit(*args, **kwargs):
        result = fit(*args, **kwargs)
        assert kwargs["fit_initial_state_at"] == (0,)
        assert kwargs["phase_switches"] == fitter.phase_switches
        assert kwargs["cycle_transitions"] == fitter.cycle_transitions
        assert kwargs["low_bounds"][-1] == 0
        assert kwargs["high_bounds"][-1] == 1
        for name, values in occupancies.items():
            if kwargs.get("fixed_" + name):
                values.append(result[0][-1])
        return result

    def record_cutoff(rss, n, p, alpha):
        counts.append(p)
        return cutoff(rss, n, p, alpha)

    monkeypatch.setattr(surface, method, record_fit)
    monkeypatch.setattr(models, "rss_p", record_cutoff)
    fitter.calculate_ci95()
    assert set(counts) == {expected_count}
    for values in occupancies.values():
        assert np.ptp(values) > 1e-8
    assert np.isfinite(fitter.fit_params_kinetics_ci95.iloc[:, 1:].to_numpy(dtype=float)).all()

    # A saved fixed-start fit needs a fresh optimum before it can be profiled.
    fitter.params = fitter.params[:-1]
    with pytest.raises(ValueError, match="Refit before calculating intervals"):
        fitter.calculate_ci95()


def test_omitting_only_a_leading_blank_preserves_empty_sck_start(tmp_path):
    analyzer = _experiment(tmp_path, "one_to_one")
    data = _exclude_leading_injections(analyzer.combined_ligand_conc_df.copy(), (1, 0, 0))
    concentration = next(name for name in data if "[Analyte]" in name)
    data.loc[~data["Select"], concentration] = 0.0
    analyzer.generate_fittings(data)

    fitter = analyzer.fittings["sample"]
    assert fitter.initial_state_traces == ()
    fitter.fit_one_site_assoc_and_disso()
    assert fitter.fit_parameter_count == 2 + len(SENSORS)
    assert fitter.signal_assoc_fit[0][0] == 0.0


@pytest.mark.parametrize("selection", ["inferred", "prefiltered", "table_only"])
def test_sparse_sck_does_not_chain_across_an_omitted_middle_injection(tmp_path, selection):
    analyzer = _experiment(tmp_path, "one_to_one", sparse=True)
    data = analyzer.combined_ligand_conc_df.copy()
    concentration = next(name for name in data if "[Analyte]" in name)
    data.loc[(data["Sensor"] == SENSORS[0]) & (data[concentration] == CONCS[1]), "Select"] = False
    if selection == "prefiltered":
        data = data[data["Select"]]
    elif selection == "table_only":
        raw = analyzer.experiments["replicates"]
        analyzer.add_experiment(SimpleNamespace(get_step_xy=raw.get_step_xy), "replicates")
        data["Cycle_ID"] = data["Sensor"]
    analyzer.generate_fittings(data)
    fitter = analyzer.fittings["sample"]

    assert fitter.initial_state_traces == (1,)
    if selection == "table_only":
        assert fitter.cycle_transitions is None
    else:
        assert fitter.cycle_transitions[:3] == (None, None, (6.0, 4.0))
    fitter.fit_one_site_assoc_and_disso()
    assert fitter.signal_assoc_fit[1][0] == pytest.approx(fitter.assoc_lst[1][0], abs=0.003)
    assert fitter.Kd == pytest.approx(KD, rel=0.02)


@pytest.mark.parametrize("prefiltered", [False, True], ids=["deselected-row", "removed-row"])
def test_excluded_sck_injection_with_empty_dissociation(tmp_path, monkeypatch, prefiltered):
    steps, traces = write_single_cycle_files(
        tmp_path, *_one_site(), noise_sd=0.0, missing_step="Dissociation2",
    )
    experiment = SurfaceCsvExperiment("sample")
    with pytest.warns(UserWarning, match="No data points found for steps: .*Dissociation2"):
        experiment.read_files(steps, traces, sample_id="sample")
    experiment.align_association()
    sensor = experiment.sensor_names[0]
    transition = experiment._sck_transition
    assert transition(sensor, 7) is None  # The association following Dissociation2.
    timed_steps = []

    def record_transition(sensor_name, step):
        timed_steps.append(step)
        return transition(sensor_name, step)

    monkeypatch.setattr(experiment, "_sck_transition", record_transition)
    analyzer = KineticsAnalyzer()
    analyzer.add_experiment(experiment, experiment.name)
    analyzer.merge_ligand_conc_df()
    data = analyzer.combined_ligand_conc_df.copy()
    data.loc[data.index[1], "Select"] = False
    analyzer.generate_fittings(data[data["Select"]] if prefiltered else data)

    fitter = analyzer.fittings["sample"]
    assert timed_steps == [9, 11]  # The fourth and fifth injections follow retained injections.
    assert fitter.lig_conc_lst == [CONCS[0], *CONCS[2:]]
    assert fitter.initial_state_traces == (1,)
    assert fitter.cycle_transitions == (None, None, (1.0, 0.0), (1.0, 0.0))

    fitter.fit_one_site_assoc_and_disso(shared_smax=True)
    assert fitter.Kd == pytest.approx(KD, rel=0.02)
    assert fitter.k_off == pytest.approx(KOFF, rel=0.02)
    assert fitter.signal_assoc_fit[1][0] == pytest.approx(fitter.assoc_lst[1][0], abs=0.003)


@pytest.mark.parametrize("omitted", [0, 1], ids=["leading", "middle"])
@pytest.mark.parametrize("selection", ["deselected", "removed", "explicit"])
@pytest.mark.parametrize("recorded", [True, False], ids=["with-start", "without-start"])
def test_excluded_sck_injection_with_empty_association(tmp_path, omitted, selection, recorded):
    missing = f"Association{omitted + 1}"
    steps, traces = write_single_cycle_files(tmp_path, *_one_site(), noise_sd=0.0, missing_step=missing)
    experiment = SurfaceCsvExperiment("sample")
    with pytest.warns(UserWarning, match=f"No data points found for steps: .*{missing}"):
        experiment.read_files(steps, traces, sample_id="sample")
    experiment.align_association()
    if not recorded:
        experiment.df_steps = experiment.df_steps.drop(columns="Start")
    analyzer = KineticsAnalyzer()
    analyzer.add_experiment(experiment, experiment.name)
    analyzer.merge_ligand_conc_df()
    data = analyzer.combined_ligand_conc_df.copy()
    data.loc[data.index[omitted], "Select"] = False
    if selection == "removed":
        data = data[data["Select"]]
    elif selection == "explicit":
        data["Cycle_ID"] = "one cycle"
    analyzer.generate_fittings(data.iloc[::-1])

    fitter = analyzer.fittings["sample"]
    retained = [i for i in range(len(CONCS)) if i != omitted]
    assert fitter.lig_conc_lst == [CONCS[i] for i in retained]
    assert fitter.initial_state_traces == (omitted,)
    assert fitter.cycle_transitions == tuple(
        None if i == 0 or i == omitted + 1 else (1.0, 0.0) for i in retained
    )
    # Both phases of every retained injection must use the same acquisition clock.
    starts = np.array([t[0] for t in fitter.time_assoc_lst])
    expected = np.array(retained) * (T_ASSOC + T_DISSO)
    np.testing.assert_allclose(starts - starts[0], expected - expected[0])
    if recorded:
        np.testing.assert_allclose(starts, expected)
    np.testing.assert_allclose([t[0] for t in fitter.time_disso_lst], starts + T_ASSOC)

    fitter.fit_one_site_assoc_and_disso(shared_smax=True)
    np.testing.assert_allclose([fitter.Kd, fitter.k_off], [KD, KOFF], rtol=0.02)
    assert fitter.signal_assoc_fit[omitted][0] == pytest.approx(fitter.assoc_lst[omitted][0], abs=0.003)
    if omitted:
        assert fitter.signal_assoc_fit[0][0] == 0.0


def test_selected_injection_requires_association_readings(tmp_path):
    steps, traces = write_single_cycle_files(tmp_path, *_one_site(), missing_step="Association2")
    experiment = SurfaceCsvExperiment("sample")
    with pytest.warns(UserWarning, match="No data points found for steps: .*Association2"):
        experiment.read_files(steps, traces, sample_id="sample")
    analyzer = KineticsAnalyzer()
    analyzer.add_experiment(experiment, experiment.name)
    analyzer.merge_ligand_conc_df()
    with pytest.raises(ValueError, match="has no association readings"):
        analyzer.generate_fittings(analyzer.combined_ligand_conc_df.copy())


@pytest.mark.parametrize("missing_wash", [True, False])
def test_excluded_injection_without_acquisition_metadata(tmp_path, missing_wash):
    analyzer = _experiment(tmp_path, "one_to_one")
    raw = analyzer.experiments["replicates"]
    data = analyzer.combined_ligand_conc_df.copy()
    data = data[data["Sensor"] == SENSORS[0]].copy()
    data["Cycle_ID"] = "sample"
    data.loc[data.index[1], "Select"] = False
    raw.xs[0][3] = np.array([])
    if missing_wash:
        raw.xs[0][4] = np.array([])
    analyzer.add_experiment(SimpleNamespace(get_step_xy=raw.get_step_xy), "replicates")
    if missing_wash:
        with pytest.raises(ValueError, match="without timestamps or acquisition order"):
            analyzer.generate_fittings(data)
    else:
        analyzer.generate_fittings(data.iloc[::-1])
        assert analyzer.fittings["sample"].initial_state_traces == (1,)


def test_bivalent_fit_recovers_hidden_state_when_transition_samples_are_missing(tmp_path, monkeypatch):
    analyzer = _experiment(tmp_path, "bivalent_analyte", sparse=True)
    analyzer.generate_fittings(analyzer.combined_ligand_conc_df)
    fitter = analyzer.fittings["sample"]

    assert fitter.cycle_transitions[1] == (6.0, 4.0)
    assert fitter.initial_state_traces == ()
    _configure_bivalent_fit(fitter, monkeypatch)
    fitter.fit_bivalent_analyte_assoc_and_disso()
    assert fitter.Kd1 == pytest.approx(BIVALENT_TRUTH["Kd1"], rel=0.02)
    assert fitter.assoc_lst[1][0] > 4.0
    assert fitter.signal_assoc_fit[1][0] == pytest.approx(fitter.assoc_lst[1][0], abs=0.04)
    assert [len(s) for s in fitter.signal_assoc_fit] == [len(s) for s in fitter.assoc_lst]
    assert [len(s) for s in fitter.signal_disso_fit] == [len(s) for s in fitter.disso_lst]
    fitter.calc_leave_one_out_errors()
    assert len(fitter.Kd1_loo) == len(fitter.cycle_id)
    np.testing.assert_allclose(fitter.Kd1_loo, BIVALENT_TRUTH["Kd1"], rtol=0.02)
    assert fitter.phase_switches[1] == (T_ASSOC - 4.0, 4.0)
    fitter.phase_switches = None
    with pytest.raises(ValueError, match="Fitting data have changed"):
        fitter.validate_fit_result()


@pytest.mark.parametrize(("cycles", "transitions", "error"), [
    (None, (None, (6.0, 4.0)), "cycle_id is required"),
    ((0, 0), (None,), "one entry per association trace"),
    ((0, 1), (None, (6.0, 4.0)), "preceding trace in the same cycle"),
])
def test_recorded_transitions_cannot_cross_cycle_boundaries(cycles, transitions, error):
    assoc = [np.array([0, 1]), np.array([14, 15])]
    disso = [np.array([2, 4]), np.array([16, 17])]
    with pytest.raises(ValueError, match=error):
        association_state_flags(assoc, disso, cycles, cycle_transitions=transitions)


def test_sck_transition_timing_for_derived_sensor_and_unavailable_boundary(tmp_path):
    analyzer = _experiment(tmp_path, "one_to_one", sparse=True, clock_offsets=(0, 4, 8))
    experiment = analyzer.experiments["replicates"]
    experiment.align_association(sensor_names=[SENSORS[1]], new_names=True)
    renamed = experiment.sensor_names[1]
    assert experiment._association_dissociation_switch(renamed, 0, 1, 1) == (T_ASSOC, 4.0)
    experiment.align_association(sensor_names=[renamed], inplace=False)
    derived = experiment.sensor_names[-1]
    assert experiment._sck_transition(derived, 3) == (6.0, 4.0)

    # The source still records the injection order when a switch time is unavailable.
    experiment.exp_info.pop("association_start_seconds_by_curve")
    experiment.df_steps = experiment.df_steps.drop(columns="Start")
    assert experiment._sck_transition(derived, 3) == (10.0, 0.0)

    # A reset between trace clocks gives no defensible elapsed time.
    experiment.xs[-1][3] = experiment.xs[-1][3] - 20
    assert experiment._sck_transition(derived, 3) == (0.0, 0.0)


def test_sensor_copies_keep_curve_specific_switches_without_sharing_clocks(tmp_path):
    analyzer = _experiment(tmp_path, "one_to_one", sparse=True, clock_offsets=(0, 4, 8))
    exp = analyzer.experiments["replicates"]
    exp.align_association([SENSORS[1]], inplace=False)
    first = exp.sensor_names[-1]
    exp.align_association([first], new_names=True)
    exp.align_association([exp.sensor_names[-1]], inplace=False)
    second = exp.sensor_names[-1]
    assert exp._sck_transition(second, 3) == (6.0, 4.0)
    assert exp._association_dissociation_switch(second, 0, 1, 1) == (T_ASSOC, 4.0)
    assert exp.exp_info["curve_labels"] == list(SENSORS)
    exp.xs[-1][3][0] += 1.
    assert exp._sck_transition(second, 3) == (6.0, 5.0)
    assert exp._sck_transition(exp.sensor_names[-2], 3) == (6.0, 4.0)
    assert exp._sck_transition(SENSORS[1], 3) == (6.0, 4.0)
