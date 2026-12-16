"""Regression tests for sensor identity after repeated surface processing."""

from copy import deepcopy

import numpy as np
import pytest

from pykingenie.main import KineticsAnalyzer
from .test_surface_csv import concs, load


ALIGNMENTS = [
    ("align_association", "A1 aligned"),
    ("align_dissociation", "A1 diss. aligned"),
    ("assoc_inter_step_correction", "A1 inter-step corr."),
]


def assert_sensor_metadata(exp):
    assert len(set(exp.sensor_names)) == len(exp.ys) == len(exp.xs)
    assert exp.sensor_names_unique == [f"{exp.name} {name}" for name in exp.sensor_names]
    concentrations = exp.ligand_conc_df.groupby("Sensor")["Concentration_micromolar"]
    assert concentrations.apply(list).to_dict() == {name: concs for name in exp.sensor_names}


@pytest.mark.parametrize("method, base", ALIGNMENTS + [
    ("subtraction_one_to_one", "A1 - B1"),
    ("average", "Mean"),
])
def test_repeated_copies_keep_distinct_traces(method, base):
    exp = load(concentrations=concs)
    for suffix in ("", " rep", " rep 2", " rep 3"):
        # Give each copy a distinct first association measurement.
        exp.ys[0][3][0] += 1
        if method == "average":
            exp.average(["A1", "B1"], new_sensor_name=base)
        elif method == "subtraction_one_to_one":
            exp.subtraction_one_to_one("A1", "B1", inplace=False)
        else:
            getattr(exp, method)("A1", inplace=False)
        assert exp.sensor_names[-1] == base + suffix

    assert_sensor_metadata(exp)
    for index, name in enumerate(exp.sensor_names[2:], start=2):
        np.testing.assert_array_equal(exp.get_step_xy(name, 2, 4), exp.ys[index][3])


@pytest.mark.parametrize("method, base", ALIGNMENTS)
def test_inplace_alignment_respects_existing_copies(method, base):
    exp = load(concentrations=concs)
    align = getattr(exp, method)
    align("A1", inplace=False)
    align("A1", inplace=True, new_names=False)
    assert exp.sensor_names == ["A1", "B1", base]
    align("A1", inplace=True, new_names=True)
    assert exp.sensor_names == [base + " rep", "B1", base]
    assert_sensor_metadata(exp)


def test_experiment_subtraction_uses_first_free_suffix():
    exp = load(concentrations=concs)
    for suffix in ("", " rep", " rep 3"):
        exp.average(["A1", "B1"], new_sensor_name="A1 - A1" + suffix)

    exp.subtract_experiment(deepcopy(exp), inplace=False)
    assert "A1 - A1 rep 2" in exp.sensor_names
    np.testing.assert_array_equal(exp.get_step_xy("A1 - A1 rep 2", 2, 4), 0)
    assert_sensor_metadata(exp)


def test_fitting_uses_only_selected_subtraction_copy():
    exp = load(concentrations=concs)
    for _ in range(3):
        exp.ys[0][3][0] += 1
        exp.subtraction_one_to_one("A1", "B1", inplace=False)

    analyzer = KineticsAnalyzer()
    analyzer.add_experiment(exp, exp.name)
    analyzer.merge_ligand_conc_df()
    df = analyzer.combined_ligand_conc_df
    analyzer.generate_fittings(df.loc[df["Sensor"] == exp.sensor_names[-1]].copy())
    fit, = analyzer.fittings.values()
    assert len(fit.assoc_lst) == len(concs)
    np.testing.assert_array_equal(fit.assoc_lst[0], exp.ys[-1][3])


@pytest.mark.parametrize("method", ["average", "align_association", "align_dissociation",
                                    "assoc_inter_step_correction", "subtraction", "cross"])
def test_derived_clock_edits_leave_source_and_other_copies_unchanged(method):
    exp = load(concentrations=concs)
    original = deepcopy(exp.xs[0])
    copies = []
    for _ in range(2):
        copies.append(len(exp.xs))
        if method == "average":
            exp.average(["A1", "B1"])
        elif method == "subtraction":
            exp.subtraction_one_to_one("A1", "B1", inplace=False)
        elif method == "cross":
            exp.subtract_experiment(deepcopy(exp), inplace=False)
        else:
            getattr(exp, method)("A1", inplace=False)
    first, second = copies
    for i, times in enumerate(original):
        assert not np.shares_memory(exp.xs[second][i], exp.xs[0][i])
        exp.xs[second][i][:] *= 1.01
        np.testing.assert_array_equal(exp.xs[0][i], times)
        np.testing.assert_array_equal(exp.xs[first][i], times)
