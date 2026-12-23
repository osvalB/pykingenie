"""The analyzer validates the whole sample table before publishing any change."""

from copy import deepcopy

import pandas as pd
import pytest

from pykingenie import KineticsAnalyzer
from .test_surface_csv import load, concs
from .test_surface_selection import fitted_panel, A, B


@pytest.fixture
def injections():
    analyzer = KineticsAnalyzer()
    analyzer.add_experiment(load(concentrations=concs), "run")
    analyzer.merge_ligand_conc_df()
    rows = analyzer.combined_ligand_conc_df.query("Sensor == 'A1'").to_dict("records")
    return analyzer, rows


@pytest.mark.parametrize("unit,dose", [("M", 1.3e-7), ("mM", .00013), ("µM", .13), ("uM", .13),
                                       ("nM", 130), ("pM", 130000)])
def test_doses_and_conversion_report(injections, unit, dose):
    analyzer, rows = injections
    del rows[0]["[Analyte] (μM)"]
    rows[0][f"[Analyte] ({unit})"] = dose
    original = deepcopy(rows)
    report = analyzer.prepare_surface_fittings(rows)
    assert analyzer.fittings["sample"].lig_conc_lst[0] == .13
    assert rows == original
    if unit in ("µM", "uM"):
        assert not report["conversions"]
    else:
        [conversion] = report["conversions"]
        assert conversion["unit"] == unit and conversion["rows"] == 1
        assert conversion["factor"] * dose == pytest.approx(.13)
    analyzer.generate_fittings(pd.DataFrame(rows))
    assert analyzer.fittings["sample"].lig_conc_lst[0] == .13


@pytest.mark.parametrize("explicit", [True, False])
@pytest.mark.parametrize("select", [True, False])
def test_missing_identifier_and_conflicts_do_not_replace_fit(injections, explicit, select):
    analyzer, rows = injections
    if explicit:
        for row in rows:
            row["Cycle_ID"] = 0
    analyzer.generate_fittings(pd.DataFrame(rows))
    fit = analyzer.fittings["sample"]
    with pytest.raises(ValueError, match="rows 1 and 2"):
        analyzer.prepare_surface_fittings([dict(rows[0], Select=select), *rows])
    rows[0]["Select"] = select
    del rows[0]["SampleID"]
    with pytest.raises(ValueError, match="row 2.*SampleID"):
        analyzer.prepare_surface_fittings([dict(rows[1], SampleID="other"), *rows], datasets=["sample"])
    assert analyzer.fittings["sample"] is fit


@pytest.mark.parametrize("field,value", [("Experiment", ""), ("Replicate", 0), ("Loading_location", 1.5),
                                          ("[Analyte] (μM)", -1), ("[Analyte] (μM)", float("nan"))])
def test_validate_excluded_acquisition(injections, field, value):
    analyzer, rows = injections
    rows[0]["Select"] = False
    analyzer.prepare_surface_fittings(rows)
    assert analyzer.fittings["sample"].initial_state_traces == (0,)
    rows[0][field] = value
    with pytest.raises(ValueError, match="row 1"):
        analyzer.prepare_surface_fittings(rows)
    assert analyzer.fittings["sample"].initial_state_traces == (0,)


@pytest.mark.parametrize("value", [True, False, float("inf"), float("nan"), -1])
def test_trim_is_validated_at_generation(injections, value):
    analyzer, rows = injections
    with pytest.raises(ValueError, match="trim_time"):
        analyzer.generate_fittings(pd.DataFrame(rows), trim_time=value)
    assert not analyzer.fittings


def test_selective_preview_is_atomic(fitted_panel, monkeypatch):
    analyzer, frame = fitted_panel
    previous = analyzer.fittings.copy()
    table = analyzer.fit_params_kinetics_all.copy()
    with monkeypatch.context() as patch:
        def broken(*args, **kwargs):
            raise ValueError("preview failed")
        patch.setattr(KineticsAnalyzer, "classify_fittings", broken)
        with pytest.raises(ValueError, match="preview failed"):
            analyzer.prepare_surface_fittings(frame, datasets=[A])
    assert analyzer.fittings == previous and analyzer.fit_params_kinetics_all.equals(table)
    report = analyzer.prepare_surface_fittings(frame, datasets=[A])
    assert list(report["prefit"]) == [A] and report["retained"] == [B]
    assert analyzer.fittings[A] is not previous[A] and analyzer.fittings[B] is previous[B]


@pytest.mark.parametrize("selection", [False, 0, None, "false"])
def test_unidentified_first_injection_cannot_disappear(injections, selection):
    analyzer, rows = injections
    for row in rows:
        row["Cycle_ID"] = 11
    rows[0]["Select"] = False
    analyzer.prepare_surface_fittings(rows, datasets=["sample"])
    old = analyzer.fittings["sample"]
    assert old.initial_state_traces == (0,)
    del rows[0]["SampleID"]
    rows[0]["Select"] = selection
    with pytest.raises(ValueError, match="row 1.*SampleID"):
        analyzer.prepare_surface_fittings(rows, datasets=["sample"])
    assert analyzer.fittings["sample"] is old
    rows[0]["Sensor"] = "B1"
    rows[0].pop("Cycle_ID")
    analyzer.prepare_surface_fittings(rows, datasets=["sample"])


def test_conflicting_independent_rows_and_unrelated_exclusions():
    panel = KineticsAnalyzer()
    panel.load(["./test_files/simulation_Kd-10_koff-0.01.csv"])
    panel.merge_ligand_conc_df()
    rows = panel.combined_ligand_conc_df.to_dict("records")
    panel.prepare_surface_fittings(rows)
    old = panel.fittings["simulation"]
    excluded = dict(rows[0], Select=False)
    for changes in ({}, {"Cycle_ID": "other"}, {"Replicate": 1, "Analyte_location": 0}):
        with pytest.raises(ValueError, match="rows 1 and 2.*conflicting selections"):
            panel.prepare_surface_fittings([{**excluded, **changes}, *rows])
        assert panel.fittings["simulation"] is old
    ignored = [dict(excluded, Replicate=100), dict(excluded, Experiment="different")]
    panel.prepare_surface_fittings([*ignored, *rows])
    assert panel.fittings["simulation"].lig_conc_lst == old.lig_conc_lst


@pytest.mark.parametrize("changes,reason", [
    ({"[Analyte] (nM)": 1.}, "concentration"), ({"[Analyte] (μM)": -1.}, "concentration"),
    ({"SampleID": ""}, "SampleID"), ({"Smax_ID": True}, "Smax_ID"), ({"Select": 1}, "Select"),
    ({"Experiment": "missing"}, "not loaded"), ({"Sensor": "absent"}, "no loaded experiment"),
    ({"Replicate": 1}, "missing from this row"),
])
def test_invalid_selected_input_keeps_previous_fitter(injections, changes, reason):
    analyzer, rows = injections
    analyzer.prepare_surface_fittings(rows)
    fit = analyzer.fittings["sample"]
    rows[0].update(changes)
    with pytest.raises(ValueError, match=reason):
        analyzer.prepare_surface_fittings(rows)
    assert analyzer.fittings["sample"] is fit


def test_unrepresentable_decimal_reports_its_row(injections):
    from fractions import Fraction

    analyzer, rows = injections
    rows[0]["[Analyte] (μM)"] = Fraction(1, 3)
    with pytest.raises(ValueError, match="row 1.*concentration"):
        analyzer.prepare_surface_fittings(rows)


def test_table_and_subset_validation(injections):
    analyzer, rows = injections
    frame = pd.DataFrame(rows)
    with pytest.raises(ValueError, match="Duplicate columns"):
        analyzer.prepare_surface_fittings(pd.concat([frame, frame[["Sensor"]]], axis=1))
    with pytest.raises(ValueError, match="sample metadata"):
        analyzer.prepare_surface_fittings([])
    with pytest.raises(ValueError, match="dataset name"):
        analyzer.prepare_surface_fittings(rows, datasets=[])
    with pytest.raises(ValueError, match="missing"):
        analyzer.prepare_surface_fittings(rows, datasets=["missing"])
    with pytest.raises(ValueError, match="positive"):
        analyzer.prepare_surface_fittings([dict(row, Select=False) for row in rows])
    analyzer.add_experiment(load(concentrations=concs), "other")
    with pytest.raises(ValueError, match="several experiments"):
        analyzer.prepare_surface_fittings(rows)


@pytest.mark.parametrize("changes,reason", [
    ({"Sensor": ""}, "Sensor must"), ({"Sensor": "no such sensor"}, "not found"),
    ({"Replicate": 999}, "no association step"), ({"Cycle_ID": ""}, "Cycle_ID is required"),
    ({"Replicate": 1}, "missing from the selected"),
])
def test_explicit_cycle_exclusion_errors(injections, changes, reason):
    analyzer, rows = injections
    for row in rows:
        row["Cycle_ID"] = 1
    rows[0].update(Select=False, **changes)
    with pytest.raises(ValueError, match="row 1.*" + reason):
        analyzer.prepare_surface_fittings(rows)


def test_different_acquisition_is_ignored(injections, monkeypatch):
    analyzer, rows = injections
    run = analyzer.experiments["run"]
    analyzer.add_experiment(load(concentrations=concs), "other")
    for row in rows:
        row["Experiment"] = "run"
    excluded = dict(rows[0], Select=False)
    rows = rows[1:]
    original = run._association_cycle_start

    def split(loading, sample, replicate):
        if sample == excluded["Analyte_location"]:
            return 0
        return original(loading, sample, replicate)

    monkeypatch.setattr(run, "_association_cycle_start", split)
    analyzer.prepare_surface_fittings([excluded, dict(excluded, Experiment="other"),
                                       dict(excluded, Sensor="B1"), *rows])
    assert analyzer.fittings["sample"].lig_conc_lst == concs[1:]
