"""Public exports work with both the existing importer and the opt-in timing reader."""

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
        read = reader.fittings["simulation"]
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
    restored = reload(record["table"], restore_options=True)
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
    files = surface_csv_tables(fit)
    assert [r["traces"] for r in files] == {None: [[1, 2, 3]], 0: [[1, 2]], 1: [[1], [2]]}[omit]
    for record in files:
        first = record["traces"][0] - 1
        plain = reload(record["table"])
        assert not plain.initial_state_traces and not plain.trim_time
        restored = reload(record["table"], restore_options=True)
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
    {"smax_id": [1] * 4}, {"initial_state_traces": [4]}, {"trim_time": -1},
    {"initial_state_traces": [False]}, {"initial_state_traces": [0, 0]},
    {"is_single_cycle": "false"}, {"cycle_id": [1, 1, 1, 1]},
    {"association_delays": [1.]}, {"association_delays": [True] * 4},
    {"phase_switches": [[1, 0]] * 4}, {"cycle_transitions": [None, [0, 1], None, None]},
    {"phase_switches": [[np.nan, 0]] * 4}, "bad JSON",
])
def test_options_are_opt_in_and_validated(options):
    table = surface_csv_tables(sample())[0]["table"]
    table["KineticsFitter_options"] = ""
    table.at[0, "KineticsFitter_options"] = options if isinstance(options, str) else json.dumps(options)
    assert reload(table).trim_time == 0
    with pytest.raises(ValueError):
        reload(table, restore_options=True)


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
    independent, linked = surface_csv_tables(fit)
    assert independent["traces"] == [1, 4]
    assert linked["traces"] == [2, 3]
    assert "Smax_ID" in linked["warnings"][0]
    recovered = reload(linked["table"], restore_options=True)
    assert recovered.smax_id == [0, 1]
    assert recovered.cycle_transitions == (None, (.4, .6))
    assert recovered.cycle_id == (0, 0)
    for pair in ((0, 0), (-1, 1), (True, 1)):
        table = linked["table"].copy()
        table.at[0, "KineticsFitter_options"] = json.dumps({"cycle_transitions": [pair, None]})
        with pytest.raises(ValueError, match="cycle_transitions"):
            reload(table, restore_options=True)


def test_legacy_timed_cycle_preserves_prefit_qc_and_association_parameters():
    from pykingenie import KineticsFitter
    from .test_association_identifiability import series

    doses = [.01, .03, .1, .3, 1.]
    data = series(doses, linked=True, gap=24.)
    original = KineticsFitter(data.time_assoc_lst, data.assoc_lst, doses, data.time_disso_lst,
                              data.disso_lst, is_single_cycle=True)
    record, = surface_csv_tables(original)
    restored = reload(record["table"], restore_options=True)
    assert restored.is_single_cycle and restored.cycle_id is None
    for fit in (original, restored):
        fit.get_steady_state()
        panel = KineticsAnalyzer()
        panel.add_fitting(fit, "cycle")
        assert "steady_state_blocked" in panel.classify_fittings()["cycle"]["flags"]
        fit.fit_one_site_association(shared_smax=True)
    np.testing.assert_allclose(restored.params, original.params, rtol=1e-6)
    np.testing.assert_allclose(restored.signal_assoc_fit, original.signal_assoc_fit)


@pytest.mark.parametrize("starts", [[0], [1], [0, 2]])
def test_independent_restarts_survive_round_trip(starts):
    from .test_association_identifiability import series

    original = series([.1, .3, .6, 1.2], initial_state_traces=starts)
    record, = surface_csv_tables(original)
    restored = reload(record["table"], restore_options=True)
    assert restored.initial_state_traces == tuple(starts)
    assert restored.cycle_id == original.cycle_id
    assert any("starting occupancy" in warning for warning in record["warnings"])


def test_explicit_independent_ids_keep_the_recorded_acquisition_mode():
    fit = sample()
    fit.is_single_cycle = True
    fit.cycle_id = (None,) * len(fit.assoc_lst)
    record, = surface_csv_tables(fit)
    restored = reload(record["table"], restore_options=True)
    assert restored.is_single_cycle
    assert restored.cycle_id == fit.cycle_id


def test_mixed_series_remap_independent_restart_indices():
    fit = sample()
    fit.cycle_id = (None, "same", "same", None)
    fit.initial_state_traces = (3,)
    independent, linked = surface_csv_tables(fit)
    assert reload(independent["table"], restore_options=True).initial_state_traces == (1,)
    assert not reload(linked["table"], restore_options=True).initial_state_traces


def test_metadata_must_appear_only_on_first_row():
    table = surface_csv_tables(sample())[0]["table"]
    table["KineticsFitter_options"] = ""
    assert reload(table, restore_options=True).trim_time == 0
    table.at[1, "KineticsFitter_options"] = "{}"
    with pytest.raises(ValueError, match="first row"):
        reload(table, restore_options=True)


def test_reject_incomplete_or_reordered_traces():
    table = surface_csv_tables(sample())[0]["table"]
    with pytest.raises(ValueError, match="Trace"):
        reload(table.drop(columns=["Trace"]))
    with pytest.raises(ValueError, match="wash"):
        reload(table.iloc[::-1])
    table["Cycle"] = 2
    with pytest.raises(ValueError, match="cycle order"):
        reload(table)
