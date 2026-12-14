"""Reference subtraction must preserve the experiment on any incompatible pair."""

from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from .test_surface_csv import concs, load, load_mck


def assert_unchanged(exp, before):
    """Check both trace data and sensor metadata after a rejected request."""
    assert exp.sensor_names == before.sensor_names
    assert exp.sensor_names_unique == before.sensor_names_unique
    pd.testing.assert_frame_equal(exp.ligand_conc_df, before.ligand_conc_df)
    for traces, original in [(exp.xs, before.xs), (exp.ys, before.ys)]:
        for steps, expected in zip(traces, original, strict=True):
            for actual, old in zip(steps, expected, strict=True):
                np.testing.assert_array_equal(actual, old)


@pytest.mark.parametrize("inplace", [True, False])
def test_shifted_interior_samples_are_not_subtracted_by_position(inplace):
    exp = load(concentrations=concs)
    exp.xs[1][3] = exp.xs[1][3].copy()
    exp.xs[1][3][1:-1] += 0.2
    # Identical linear signals would produce a false -0.2 residual by position.
    for i in (0, 1):
        exp.ys[i][3] = exp.xs[i][3].copy()
    before = deepcopy(exp)
    with pytest.raises(RuntimeError, match="A1.*B1.*step 4"):
        exp.subtraction_one_to_one("A1", "B1", inplace=inplace)
    assert_unchanged(exp, before)


def test_timestamp_tolerance_only_absorbs_roundoff():
    exp = load(concentrations=concs)
    exp.xs[1][-1] = exp.xs[1][-1] + 1e-10
    exp.subtraction_one_to_one("A1", "B1", inplace=False)
    np.testing.assert_array_equal(exp.ys[-1][-1], exp.ys[0][-1] - exp.ys[1][-1])

    # A relative tolerance would accept a millisecond shift after 1,000 seconds.
    exp.xs[1][-1] += 0.001
    before = deepcopy(exp)
    with pytest.raises(RuntimeError, match="sampling times"):
        exp.subtraction_one_to_one("A1", "B1")
    assert_unchanged(exp, before)


@pytest.mark.parametrize("targets, reference, missing", [
    (["A1", "X1"], "H1", "X1"),
    (["A1", "B1"], "X2", "X2"),
])
def test_unknown_sensor_cancels_whole_request(targets, reference, missing):
    exp = load_mck()
    before = deepcopy(exp)
    with pytest.raises(ValueError, match=f"Unknown sensor '{missing}'"):
        exp.subtraction(targets, reference)
    assert_unchanged(exp, before)


@pytest.mark.parametrize("problem", ["short_wash", "missing_signal", "broadcast", "nonfinite"])
def test_invalid_later_wash_leaves_earlier_steps_intact(problem):
    exp = load(concentrations=concs)
    if problem == "short_wash":
        exp.xs[1][4] = exp.xs[1][4][:-1]
        exp.ys[1][4] = exp.ys[1][4][:-1]
    elif problem == "missing_signal":
        exp.ys[1].pop()
    elif problem == "broadcast":
        exp.ys[1][4] = exp.ys[1][4][:1]
    else:
        for sensor in (0, 1):
            exp.xs[sensor][4][2] = np.inf
    before = deepcopy(exp)
    with pytest.raises(RuntimeError, match="A1.*B1"):
        exp.subtraction_one_to_one("A1", "B1")
    assert_unchanged(exp, before)


@pytest.mark.parametrize("inplace", [True, False])
@pytest.mark.parametrize("by_column", [True, False])
def test_invalid_second_pair_cancels_whole_request(by_column, inplace):
    exp = load_mck()
    if by_column:
        renamed = {"E1": "A2", "F1": "B2", "G1": "C2", "H1": "D2"}
        exp.sensor_names = [renamed.get(name, name) for name in exp.sensor_names]
        exp.ligand_conc_df["Sensor"] = exp.ligand_conc_df["Sensor"].replace(renamed)
        exp.create_unique_sensor_names()
    exp.xs[1][-1] = exp.xs[1][-1] + 0.2
    before = deepcopy(exp)
    with pytest.raises(RuntimeError, match="B1.*step 11"):
        if by_column:
            exp.subtraction_by_column(1, 2, inplace=inplace)
        else:
            exp.subtraction(["A1", "B1"], "H1", inplace=inplace)
    assert_unchanged(exp, before)


@pytest.mark.parametrize("inplace", [True, False])
def test_matched_sensors_keep_step_order_and_metadata(inplace):
    exp = load_mck()
    before = deepcopy(exp)
    exp.subtraction(["B1", "A1"], "H1", inplace=inplace)
    for i, name in enumerate(["A1", "B1"]):
        corrected = name + " - H1"
        result = exp.sensor_names.index(corrected)
        assert exp.sensor_names_unique[result] == exp.name + " " + corrected
        assert (exp.ligand_conc_df["Sensor"] == corrected).sum() == 2
        assert (name in exp.sensor_names) == (not inplace)
        for step, signal in enumerate(before.ys[i]):
            np.testing.assert_array_equal(exp.ys[result][step], signal - before.ys[-1][step])
            np.testing.assert_array_equal(exp.xs[result][step], before.xs[i][step])
            if not inplace:
                np.testing.assert_array_equal(exp.ys[i][step], signal)
                assert not np.shares_memory(exp.xs[i][step], exp.xs[result][step])
