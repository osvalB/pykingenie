"""Averaged traces must agree on the sample and any known dose at each injection."""

from copy import deepcopy

import numpy as np
import pytest

from pykingenie import CarterraExperiment, KineticsAnalyzer, SprTextExperiment

from .test_sensor_subtraction import assert_unchanged
from .test_spr_text_and_carterra import FIXTURES
from .test_surface_csv import concs, load, load_mck


def test_mixed_doses_rejected_in_both_orders_after_processing():
    exp = load_mck()
    exp.subtraction(["A1", "B1"], "H1")
    exp.align_association()
    before = deepcopy(exp)
    names = exp.sensor_names[:2]
    for selection in [names, names[::-1]]:
        with pytest.raises(ValueError, match="concentration"):
            exp.average(selection)
        assert_unchanged(exp, before)


@pytest.mark.parametrize("problem", [
    "swapped doses", "missing dose", "sample", "missing sample", "duplicate", "missing", "wrong step",
])
def test_every_injection_must_match(problem):
    exp = load(concentrations=concs)
    df = exp.ligand_conc_df
    rows = df.Sensor == "B1"
    last = rows & (df.Analyte_location == "8")
    if problem == "swapped doses":
        df.loc[rows, "Concentration_micromolar"] = concs[:-2] + concs[-2:][::-1]
    elif problem == "missing dose":
        df.loc[last, "Concentration_micromolar"] = np.nan
    elif problem == "sample":
        df.loc[last, "SampleID"] = "another sample"
    elif problem == "missing sample":
        df.loc[last, "SampleID"] = None
    elif problem == "duplicate":
        df.loc[last, "Analyte_location"] = "7"
    elif problem == "missing":
        exp.ligand_conc_df = df.loc[~last].copy()
    else:
        df.loc[df.Analyte_location == "8", "Replicate"] = 2
    before = deepcopy(exp)
    with pytest.raises(ValueError):
        exp.average(["A1", "B1"])
    assert_unchanged(exp, before)


def test_average_preserves_injection_metadata_for_fitting():
    exp = load(concentrations=concs)
    exp.ligand_conc_df = exp.ligand_conc_df.sample(frac=1, random_state=12)
    exp.average(["B1", "A1"], "Mean")
    analyzer = KineticsAnalyzer()
    analyzer.add_experiment(exp, exp.name)
    analyzer.merge_ligand_conc_df()
    df = analyzer.combined_ligand_conc_df
    mean = df.loc[df.Sensor == "Mean"].copy()
    assert mean.SampleID.tolist() == ["sample averaged"] * len(concs)
    analyzer.generate_fittings(mean)
    fit, = analyzer.fittings.values()
    np.testing.assert_allclose(fit.lig_conc_lst, concs)


def test_shared_missing_concentration_is_preserved_per_injection():
    exp = load(concentrations=concs)
    df = exp.ligand_conc_df
    df.loc[df.Analyte_location == "6", "Concentration_micromolar"] = np.nan
    exp.ligand_conc_df = df.sample(frac=1, random_state=12)
    exp.average(["B1", "A1"], "Mean")
    mean = exp.ligand_conc_df.query("Sensor == 'Mean'")
    np.testing.assert_allclose(mean.Concentration_micromolar, [*concs[:2], np.nan, *concs[3:]])

    # Missing doses can be used for preprocessing, but still need a value for fitting.
    analyzer = KineticsAnalyzer()
    analyzer.add_experiment(exp, exp.name)
    analyzer.merge_ligand_conc_df()
    with pytest.raises(ValueError, match="analyte concentration"):
        analyzer.generate_fittings(analyzer.combined_ligand_conc_df.query("Sensor == 'Mean'"))


@pytest.mark.parametrize("known", [0.0, 0.1])
@pytest.mark.parametrize("sensor", ["A1", "B1"])
def test_missing_dose_cannot_match_known_dose(known, sensor):
    exp = load(concentrations=concs)
    df = exp.ligand_conc_df
    df["Concentration_micromolar"] = np.nan
    df.loc[(df.Sensor == sensor) & (df.Analyte_location == "8"), "Concentration_micromolar"] = known
    before = deepcopy(exp)
    with pytest.raises(ValueError, match="Different concentrations at injection 5"):
        exp.average(["A1", "B1"])
    assert_unchanged(exp, before)


@pytest.mark.parametrize("invalid", [-0.001, np.inf, -np.inf, "invalid"])
def test_identical_invalid_doses_are_not_missing(invalid):
    exp = load(concentrations=concs)
    exp.ligand_conc_df["Concentration_micromolar"] = invalid
    before = deepcopy(exp)
    with pytest.raises(ValueError, match="Invalid concentration"):
        exp.average(["A1", "B1"])
    assert_unchanged(exp, before)


@pytest.mark.parametrize("field, value, reason", [
    ("SampleID", "different buffer", "Different sample IDs"),
    ("Smax", 2.0, "Different ligand densities"),
])
def test_shared_missing_doses_still_require_matching_metadata(field, value, reason):
    exp = load(concentrations=concs)
    df = exp.ligand_conc_df
    df["Concentration_micromolar"] = np.nan
    df["Smax"] = 1.0
    df.loc[(df.Sensor == "B1") & (df.Analyte_location == "8"), field] = value
    before = deepcopy(exp)
    with pytest.raises(ValueError, match=reason):
        exp.average(["A1", "B1"])
    assert_unchanged(exp, before)


@pytest.mark.parametrize("format_name", ["spr", "carterra"])
def test_average_aligns_each_phase_in_experiment_order(format_name):
    if format_name == "spr":
        exp = SprTextExperiment()
        exp.read_file(FIXTURES / "paired_run.csv", association_end=300,
                      concentrations=[0.3, 0.3], concentration_unit="uM")
    else:
        exp = CarterraExperiment()
        exp.read_csv(FIXTURES / "carterra_rows.csv", association_end=300, concentrations=[0.3] * 3)
    names = exp.sensor_names.copy()
    for sensor, steps in enumerate(exp.xs):
        # The jumps between phases would expose interpolation across boundaries.
        exp.ys[sensor] = [2 * x + 1000 * step + 2 * sensor for step, x in enumerate(steps)]
    for selection in [names, names[::-1]]:
        exp.average(selection)
        for step, x in enumerate(exp.xs[0]):
            np.testing.assert_array_equal(exp.xs[-1][step], x)
            assert not np.shares_memory(exp.xs[-1][step], x)
            np.testing.assert_allclose(exp.ys[-1][step], 2 * x + 1000 * step + len(names) - 1,
                                       rtol=0, atol=1e-10)


@pytest.mark.parametrize("names", [[], ["A1", "A1"], ["A1", "absent"]])
def test_invalid_selection_is_atomic(names):
    exp = load(concentrations=concs)
    before = deepcopy(exp)
    with pytest.raises(ValueError):
        exp.average(names)
    assert_unchanged(exp, before)


def test_invalid_output_name_is_atomic():
    exp = load(concentrations=concs)
    before = deepcopy(exp)
    with pytest.raises(ValueError):
        exp.average(["A1", "B1"], new_sensor_name=None)
    assert_unchanged(exp, before)


def test_numeric_locations_and_zero_concentrations_are_preserved():
    exp = load(concentrations=concs)
    df = exp.ligand_conc_df
    for key in ["Loading_location", "Analyte_location"]:
        df[key] = df[key].astype(int)
    df["Concentration_micromolar"] = 0.0
    exp.average(["A1", "B1"])
    mean = exp.ligand_conc_df.loc[exp.ligand_conc_df.Sensor == "Average"]
    assert mean.Analyte_location.tolist() == [4, 5, 6, 7, 8]
    assert (mean.Concentration_micromolar == 0).all()


def test_incompatible_last_phase_is_atomic():
    exp = load(concentrations=concs)
    exp.xs[1][-1] = exp.xs[1][-1] + 100
    before = deepcopy(exp)
    with pytest.raises(RuntimeError, match="Incompatible sampling times"):
        exp.average(["A1", "B1"])
    assert_unchanged(exp, before)

@pytest.mark.parametrize("reverse", [False, True])
def test_averaging_rejects_mixed_ligand_densities_before_changes(reverse):
    exp = load(concentrations=concs)
    table = exp.ligand_conc_df
    table["Smax"] = np.where(table.Sensor == "A1", 5., 1.25)
    names = ["B1", "A1"] if reverse else ["A1", "B1"]
    before = deepcopy(exp)
    with pytest.raises(ValueError, match="densities"):
        exp.average(names)
    assert_unchanged(exp, before)

    exp.ligand_conc_df["Smax"] = 5.
    exp.average(names)
    averaged = exp.ligand_conc_df.query("Sensor == 'Average'")
    assert len(averaged) == len(concs)
    assert (averaged.Smax == 5.).all()
    assert not np.shares_memory(exp.xs[0][3], exp.xs[-1][3])
