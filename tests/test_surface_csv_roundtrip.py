"""Public exports work with both the existing importer and the default timing reader."""

from io import StringIO
import json

import numpy as np
import pytest

from pykingenie import (
    KineticsAnalyzer, detect_file_format, read_surface_fitter, surface_csv_tables, write_surface_csv,
)
from .test_active_kinetic_table import sample
from .test_carterra_single_cycle import read_cycles, write_cycles


def reload(table, **options):
    stream = StringIO()
    write_surface_csv(table, stream)
    stream.seek(0)
    return read_surface_fitter(stream, **options)


def test_raw_and_fitted_exports_use_the_correct_family(tmp_path):
    panel = KineticsAnalyzer()
    fit = sample()
    panel.add_fitting(fit, "sample")
    panel.submit_kinetics_fitting(force=True)
    saved = fit.signal_assoc_fit[0].copy()
    panel.submit_steady_state_fitting(force=True)
    active = fit.active_fit_result
    archived = panel.surface_results().fittings["sample"]
    for kind, expected in (("raw", fit.assoc_lst[0]), ("fitted", saved)):
        record, = surface_csv_tables(archived, kind)
        assert record["traces"] == [1, 2, 3, 4] and not record["warnings"]
        table = record["table"]
        first_trace = table[table.Trace == 1]
        assert set(first_trace.Analyte_concentration_micromolar_constant) == {0., .1}
        assert set(first_trace.Injection_concentration_micromolar) == {.1}
        path = tmp_path / f"{kind}.csv"
        write_surface_csv(table, path)
        assert detect_file_format(path) == "kingenie_surface"
        reader = KineticsAnalyzer()
        reader.load([str(path)])
        reader.merge_ligand_conc_df()
        reader.generate_fittings(reader.combined_ligand_conc_df)
        read = reader.fittings["sample"]
        assert table.SampleID.eq("sample").all()
        np.testing.assert_allclose(read.assoc_lst[0], expected, atol=1e-12)
        np.testing.assert_array_equal(read_surface_fitter(path).assoc_lst[0], expected)
        assert fit.active_fit_result == active


def test_independent_repeated_doses_with_interleaved_capacity_groups():
    fit = sample()
    fit.smax_id = [0, 1, 0, 1]
    fit.lig_conc_lst = [.13] * 4
    fit.association_delays = (.5, .3, 0., 0.)
    fit.time_assoc_lst[0] = np.arange(201, dtype=np.float32) / 7
    record, = surface_csv_tables(fit)
    restored = reload(record["table"])
    assert restored.cycle_id is None
    assert restored.smax_id == fit.smax_id
    assert restored.lig_conc_lst == fit.lig_conc_lst
    assert restored.association_delays == fit.association_delays
    np.testing.assert_array_equal(restored.time_assoc_lst, fit.time_assoc_lst)
    np.testing.assert_array_equal(restored.assoc_lst, fit.assoc_lst)


@pytest.mark.parametrize("omit", [None, 0, 1])
def test_linked_carterra_timing_and_restarts(tmp_path, omit):
    path = tmp_path / "input.csv"
    _, doses, _ = write_cycles(path)
    exp = read_cycles(path, doses)
    exp.align_association(inplace=True)
    panel = KineticsAnalyzer()
    panel.add_experiment(exp, exp.name)
    panel.merge_ligand_conc_df()
    rows = panel.combined_ligand_conc_df.copy()
    if omit is not None:
        rows.loc[rows.index[omit], "Select"] = False
    panel.generate_fittings(rows, trim_time=.25)
    fit, = panel.fittings.values()
    files = surface_csv_tables(fit, split_series=True)
    assert [r["traces"] for r in files] == {None: [[1, 2, 3]], 0: [[1, 2]], 1: [[1], [2]]}[omit]
    for record in files:
        first = record["traces"][0] - 1
        plain = reload(record["table"], restore_options=False)
        assert not plain.initial_state_traces and not plain.trim_time
        restored = reload(record["table"])
        assert restored.trim_time == .25
        assert restored.cycle_id == (0,) * len(record["traces"])
        assert restored.lig_conc_lst == [fit.lig_conc_lst[i-1] for i in record["traces"]]
        restart = first in fit.initial_state_traces
        assert restored.initial_state_traces == ((0,) if restart else ())
        assert any("starting occupancy" in w for w in record["warnings"]) == restart
        if len(files) == 1:
            assert restored.phase_switches == fit.phase_switches
            assert restored.cycle_transitions == fit.cycle_transitions
            restored.get_steady_state()
            for obj in (fit, restored):
                obj.fit_one_site_assoc_and_disso(shared_smax=True, calc_loo=False)
            np.testing.assert_allclose(restored.params, fit.params, rtol=1e-5, atol=1e-10)


@pytest.mark.parametrize("options", [
    {"smax_id": [1] * 4}, {"dissociation_baselines": [None]},
    {"dissociation_baselines": [[0, 1]] * 4}, {"initial_state_traces": [4]}, {"trim_time": -1},
    {"initial_state_traces": [False]}, {"initial_state_traces": [0, 0]},
    {"is_single_cycle": "false"}, {"cycle_id": [1, 1, 1, 1]},
    {"association_delays": [1.]}, {"association_delays": [True] * 4},
    {"phase_switches": [[1, 0]] * 4}, {"cycle_transitions": [None, [0, 1], None, None]},
    {"phase_switches": [[np.nan, 0]] * 4}, "bad JSON",
])
def test_options_are_validated_by_default(options):
    table = surface_csv_tables(sample())[0]["table"]
    table["KineticsFitter_options"] = ""
    table.at[0, "KineticsFitter_options"] = options if isinstance(options, str) else json.dumps(options)
    assert reload(table, restore_options=False).trim_time == 0
    with pytest.raises(ValueError):
        reload(table)


def test_partial_predictions_and_invalid_doses_cannot_be_exported():
    fit = sample()
    fit.fit_one_site_association()
    with pytest.raises(ValueError, match="both association and dissociation"):
        surface_csv_tables(fit, "fit")
    with pytest.raises(ValueError, match="export_type"):
        surface_csv_tables(fit, "misspelled")
    fit.lig_conc_lst[1] = 0.
    with pytest.raises(ValueError, match="positive finite"):
        surface_csv_tables(fit)


def test_mixed_series_keep_membership_and_recorded_gaps():
    fit = sample()
    fit.cycle_id = (None, "series", "series", None)
    fit.smax_id = [0, 1, 0, 1]
    fit.time_assoc_lst[2] = fit.time_assoc_lst[2] + 401
    fit.time_disso_lst[2] = fit.time_disso_lst[2] + 401
    fit.cycle_transitions = (None, None, (.4, .6), None)
    independent, linked = surface_csv_tables(fit, split_series=True)
    assert independent["traces"] == [1, 4]
    assert linked["traces"] == [2, 3]
    assert "Smax_ID" in linked["warnings"][0]
    recovered = reload(linked["table"])
    assert recovered.smax_id == [0, 1]
    assert recovered.cycle_transitions == (None, (.4, .6))
    assert recovered.cycle_id == (0, 0)
    for pair in ((0, 0), (-1, 1), (True, 1)):
        table = linked["table"].copy()
        table.at[0, "KineticsFitter_options"] = json.dumps({"cycle_transitions": [pair, None]})
        with pytest.raises(ValueError, match="cycle_transitions"):
            reload(table)


def test_legacy_timed_cycle_preserves_prefit_qc_and_association_parameters(tmp_path):
    from pykingenie import KineticsFitter
    from .test_association_identifiability import series

    doses = [.01, .03, .1, .3, 1.]
    data = series(doses, linked=True, gap=24.)
    original = KineticsFitter(data.time_assoc_lst, data.assoc_lst, doses, data.time_disso_lst,
                              data.disso_lst, is_single_cycle=True)
    path = tmp_path / "timed.csv"
    write_surface_csv(original, path)
    readers = [read_surface_fitter(path), analyzer_reload(path).fittings["timed"]]
    for fit in [original, *readers]:
        assert fit.is_single_cycle and fit.cycle_id is None
        fit.get_steady_state()
        panel = KineticsAnalyzer()
        panel.add_fitting(fit, "cycle")
        assert "steady_state_blocked" in panel.classify_fittings()["cycle"]["flags"]
        fit.fit_one_site_association(shared_smax=True)
    for restored in readers:
        np.testing.assert_array_equal(restored.params, original.params)
        np.testing.assert_array_equal(restored.signal_assoc_fit, original.signal_assoc_fit)
    assert not read_surface_fitter(path, restore_options=False).is_single_cycle


@pytest.mark.parametrize("starts", [[0], [1], [0, 2]])
def test_independent_restarts_survive_round_trip(starts):
    from .test_association_identifiability import series

    original = series([.1, .3, .6, 1.2], initial_state_traces=starts)
    record, = surface_csv_tables(original)
    restored = reload(record["table"])
    assert restored.initial_state_traces == tuple(starts)
    assert restored.cycle_id == original.cycle_id
    assert any("starting occupancy" in warning for warning in record["warnings"])


def test_explicit_independent_ids_keep_the_recorded_acquisition_mode():
    fit = sample()
    fit.is_single_cycle = True
    fit.cycle_id = (None,) * len(fit.assoc_lst)
    record, = surface_csv_tables(fit)
    restored = reload(record["table"])
    assert restored.is_single_cycle
    assert restored.cycle_id == fit.cycle_id


def test_mixed_series_remap_independent_restart_indices():
    fit = sample()
    fit.cycle_id = (None, "same", "same", None)
    fit.initial_state_traces = (3,)
    independent, linked = surface_csv_tables(fit, split_series=True)
    assert reload(independent["table"]).initial_state_traces == (1,)
    assert not reload(linked["table"]).initial_state_traces


def test_metadata_must_appear_only_on_first_row():
    table = surface_csv_tables(sample())[0]["table"]
    table["KineticsFitter_options"] = ""
    assert reload(table).trim_time == 0
    table.at[1, "KineticsFitter_options"] = "{}"
    with pytest.raises(ValueError, match="first row"):
        reload(table)


def test_reject_incomplete_or_reordered_traces():
    table = surface_csv_tables(sample())[0]["table"]
    with pytest.raises(ValueError, match="Trace"):
        reload(table.drop(columns=["Trace"]))
    with pytest.raises(ValueError, match="wash"):
        reload(table.iloc[::-1])
    table["Cycle"] = 2
    with pytest.raises(ValueError, match="cycle order"):
        reload(table)


def analyzer_reload(path):
    panel = KineticsAnalyzer()
    panel.load(path)
    panel.merge_ligand_conc_df()
    panel.generate_fittings(panel.combined_ligand_conc_df)
    return panel


@pytest.mark.parametrize("with_ids", [True, False])
def test_two_exports_keep_separate_default_fits(tmp_path, with_ids):
    source = KineticsAnalyzer()
    loaded = KineticsAnalyzer()
    expected = {}
    for i, name in enumerate(("0007", "NA"), 1):
        fit = sample()
        # Doubling the dose at the same response doubles Kd.
        fit.lig_conc_lst = [dose * i for dose in fit.lig_conc_lst]
        fit.trim_time = .25 * i
        fit.get_steady_state()
        path = tmp_path / f"run.{i}.csv"
        key = name if with_ids else path.stem
        if with_ids:
            fit.sample_id = name
        write_surface_csv(fit, path)
        source.add_fitting(fit, key)
        expected[key] = fit
        assert read_surface_fitter(path).sample_id == key
        loaded.load(path, name=f"experiment {i}")

    loaded.merge_ligand_conc_df()
    loaded.prepare_surface_fittings(loaded.combined_ligand_conc_df)
    assert loaded.fittings.keys() == expected.keys()
    for panel in (source, loaded):
        assert len(panel.submit_kinetics_fitting()[0]) == 2
    for key, original in expected.items():
        restored = loaded.fittings[key]
        assert restored.sample_id == key
        assert_same_inputs(original, restored)
        np.testing.assert_array_equal(restored.params, original.params)
    np.testing.assert_allclose([fit.params[0] for fit in loaded.fittings.values()], [.6, 1.2])


@pytest.mark.parametrize("identity", ['α, "batch" 1_id_2', " leading space"])
def test_edited_sample_id_survives_renaming_and_reexport(tmp_path, identity):
    path = tmp_path / "original.csv"
    write_surface_csv(sample(), path)
    panel = analyzer_reload(path)
    rows = panel.combined_ligand_conc_df.copy()
    rows["SampleID"] = identity
    panel.generate_fittings(rows)
    renamed = tmp_path / "renamed.csv"
    write_surface_csv(panel.fittings[identity], renamed)
    direct = read_surface_fitter(renamed, restore_options=False)
    panel.add_fitting(direct, "local alias")
    assert direct.sample_id == identity
    assert reload(surface_csv_tables(direct)[0]["table"]).sample_id == identity
    assert list(analyzer_reload(renamed).fittings) == [identity]


def test_padded_export_keeps_text_sample_id():
    stream = StringIO()
    fit = sample()
    fit.sample_id = "0007"
    write_surface_csv(fit, stream)
    padded = StringIO(stream.getvalue().replace(",", ", "))
    assert read_surface_fitter(padded).sample_id == "0007"


def test_missing_and_conflicting_sample_identifiers(tmp_path):
    path = tmp_path / "unnamed.csv"
    table = surface_csv_tables(sample())[0]["table"]
    table["SampleID"] = ""
    write_surface_csv(table, path)
    assert reload(table).sample_id is None
    with path.open() as stream:
        assert read_surface_fitter(stream).sample_id == path.stem
    assert list(analyzer_reload(path).fittings) == [path.stem]
    table.loc[:1, "SampleID"] = ["first", "second"]
    write_surface_csv(table, path)
    for reader in (read_surface_fitter, KineticsAnalyzer().load):
        with pytest.raises(ValueError, match="one SampleID"):
            reader(path)


def assert_same_inputs(before, after):
    for field in ("lig_conc_lst", "smax_id", "initial_state_traces", "trim_time",
                  "is_single_cycle", "phase_switches", "association_delays",
                  "cycle_transitions", "dissociation_baselines"):
        assert getattr(after, field) == getattr(before, field), field
    for field in ("time_assoc_lst", "time_disso_lst", "assoc_lst", "disso_lst"):
        for expected, actual in zip(getattr(before, field), getattr(after, field), strict=True):
            np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("omit", [None, 0, 1])
def test_one_default_file_recovers_joint_fit_and_qc(tmp_path, omit):
    from .test_joint_sck_replicates import _experiment

    source = _experiment(tmp_path, "one_to_one", sparse=True, late_start=True)
    rows = source.combined_ligand_conc_df.copy()
    if omit is not None:
        rows.at[omit, "Select"] = False
    source.generate_fittings(rows, trim_time=.25)
    original = source.fittings["sample"]
    expected = source.classify_fittings()["sample"]
    assert source.submit_kinetics_fitting()[0] == [original]
    path = tmp_path / "joint.csv"
    write_surface_csv(original, path)
    record, = surface_csv_tables(original)
    assert record["traces"] == list(range(1, len(original.assoc_lst) + 1))

    loaded = analyzer_reload(path)
    direct = KineticsAnalyzer()
    direct.add_fitting(read_surface_fitter(path), "sample")
    for panel in (direct, loaded):
        fit = panel.fittings["sample"]
        assert fit.sample_id == "sample"
        assert_same_inputs(original, fit)
        assert fit.cycle_id == original.cycle_id
        verdict = panel.classify_fittings()["sample"]
        for field in ("flags", "excluded_curves", "reasons"):
            assert verdict[field] == expected[field]
        assert panel.submit_kinetics_fitting()[0] == [fit]
        np.testing.assert_array_equal(fit.params, original.params)
        assert panel.postfit_qc_results["sample"]["flag"] == source.postfit_qc_results["sample"]["flag"]
        for field in ("signal_assoc_fit", "signal_disso_fit"):
            for actual, reference in zip(getattr(fit, field), getattr(original, field), strict=True):
                np.testing.assert_array_equal(actual, reference)

    loaded.prepare_surface_fittings(loaded.combined_ligand_conc_df, trim_time=0)
    assert loaded.fittings["sample"].trim_time == 0


def test_reselection_after_reload_restarts_at_new_gap(tmp_path):
    from .test_joint_sck_replicates import _experiment

    source = _experiment(tmp_path, "one_to_one", sparse=True)
    source.generate_fittings(source.combined_ligand_conc_df)
    path = tmp_path / "joint.csv"
    write_surface_csv(source.fittings["sample"], path)
    loaded = analyzer_reload(path)
    for panel in (source, loaded):
        rows = panel.combined_ligand_conc_df.copy()
        rows.at[1, "Select"] = False
        panel.prepare_surface_fittings(rows)
    assert_same_inputs(source.fittings["sample"], loaded.fittings["sample"])


def test_default_mixed_series_preserve_order_and_qc_references(tmp_path):
    fit = sample()
    fit.smax_id = [0, 1, 0, 1]
    fit.cycle_id = (None, "series", "series", None)
    fit.is_single_cycle = True
    fit.time_assoc_lst[2] = fit.time_assoc_lst[2] + 401
    fit.time_disso_lst[2] = fit.time_disso_lst[2] + 401
    fit.cycle_transitions = (None, None, (.4, .6), None)
    fit.initial_state_traces = (3,)
    fit.dissociation_baselines = [(0., False), None, (3.2, True), None]
    path = tmp_path / "mixed.csv"
    write_surface_csv(fit, path)
    for result in (read_surface_fitter(path), analyzer_reload(path).fittings["mixed"]):
        assert_same_inputs(fit, result)
        assert result.cycle_id == (None, 0, 0, None)


def test_combined_cycle_ids_must_be_unambiguous():
    fit = sample()
    fit.cycle_id = (1, 1, 2, 2)
    table = surface_csv_tables(fit)[0]["table"]
    table["Cycle"] = 1
    with pytest.raises(ValueError, match="either Cycle or Cycle_ID"):
        reload(table)
    del table["Cycle"]
    table.at[1, "Cycle_ID"] = 2
    with pytest.raises(ValueError, match="one Cycle_ID"):
        reload(table)


def test_invalid_options_fail_in_both_readers(tmp_path):
    path = tmp_path / "bad.csv"
    table = surface_csv_tables(sample())[0]["table"]
    table["KineticsFitter_options"] = ""
    table.at[0, "KineticsFitter_options"] = '{"trim_time": -3}'
    write_surface_csv(table, path)
    previous = sample()
    previous.trim_time = .5
    good = tmp_path / "good.csv"
    write_surface_csv(previous, good)
    analyzer = analyzer_reload(good)
    experiment, = analyzer.experiments.values()
    for reader in (read_surface_fitter, KineticsAnalyzer().load, experiment.read_csv):
        with pytest.raises(ValueError, match="trim_time"):
            reader(path)
    analyzer.generate_fittings(analyzer.combined_ligand_conc_df)
    assert analyzer.fittings["good"].trim_time == .5
    assert read_surface_fitter(path, restore_options=False).trim_time == 0


def test_default_reanalysis_reproduces_uncertainty_and_steady_state(tmp_path):
    import pandas as pd

    fit = sample()
    rng = np.random.default_rng(10)
    fit.assoc_lst = [a + rng.normal(0., .1, len(a)) for a in fit.assoc_lst]
    panel = KineticsAnalyzer()
    panel.add_fitting(fit, "simulation")
    path = tmp_path / "sample.csv"
    write_surface_csv(fit, path)
    restored = analyzer_reload(path)
    for analysis in (panel, restored):
        analysis.submit_kinetics_fitting()
        for method in ("loo", "rss"):
            result = analysis.calculate_surface_uncertainty(method)["datasets"]["simulation"]
            assert result["status"] == "completed"
    other = restored.fittings["simulation"]
    np.testing.assert_array_equal(other.params, fit.params)
    for field in ("df_fit_loo", "df_fit_ci95_details"):
        pd.testing.assert_frame_equal(getattr(other, field), getattr(fit, field), check_exact=True)
    for analysis in (panel, restored):
        analysis.submit_steady_state_fitting()
    assert fit.fit_params_ss is not None
    np.testing.assert_array_equal(other.params, fit.params)
    np.testing.assert_array_equal(other.signal_ss_fit, fit.signal_ss_fit)


def test_explicit_cycle_edits_override_exported_linkage(tmp_path):
    from .test_association_identifiability import series

    path = tmp_path / "linked.csv"
    fit = series([.1, .3, .6], linked=True)
    write_surface_csv(fit, path)
    loaded = analyzer_reload(path)
    rows = loaded.combined_ligand_conc_df.copy()
    rows["Cycle_ID"] = [1, 2, 2]
    loaded.generate_fittings(rows)
    assert loaded.fittings["linked"].cycle_id == (0, 1, 1)
