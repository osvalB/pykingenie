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
