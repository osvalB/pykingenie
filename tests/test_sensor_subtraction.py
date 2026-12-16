"""Reference subtraction must preserve the experiment on any incompatible pair."""

from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from pykingenie import SurfaceCsvExperiment
from .test_surface_csv import concs, load, load_mck, steps_file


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
def test_shifted_interior_samples_are_interpolated(inplace):
    exp = load(concentrations=concs)
    exp.xs[1][3] = exp.xs[1][3].copy()
    exp.xs[1][3][1:-1] += 0.2
    # Identical linear signals would produce a false -0.2 residual by position.
    for i in (0, 1):
        exp.ys[i][3] = exp.xs[i][3].copy()
    exp.subtraction_one_to_one("A1", "B1", inplace=inplace)
    np.testing.assert_allclose(exp.ys[0 if inplace else -1][3], 0., atol=1e-12)


@pytest.mark.parametrize("inplace", [True, False])
@pytest.mark.parametrize("shift", [-0.05, 0.05])
def test_reference_uses_target_times_and_never_crosses_phase_boundaries(inplace, shift):
    exp = load(concentrations=concs)
    for i, x in enumerate(exp.xs[0]):
        exp.xs[1][i] = x + shift
        # Large jumps between steps expose any use of adjacent phases.
        exp.ys[0][i] = 3 * x + i * 100 + 2
        exp.ys[1][i] = 3 * (x + shift) + i * 100
    before = deepcopy(exp)
    exp.subtraction("A1", "B1", inplace=inplace)
    result = 0 if inplace else -1
    for i, y in enumerate(exp.ys[result]):
        np.testing.assert_allclose(y, 2., atol=1e-10)
        np.testing.assert_array_equal(exp.xs[result][i], before.xs[0][i])
        np.testing.assert_array_equal(exp.ys[1][i], before.ys[1][i])
        if not inplace:
            np.testing.assert_array_equal(exp.ys[0][i], before.ys[0][i])


def test_timestamp_tolerance_only_absorbs_roundoff():
    exp = load(concentrations=concs)
    exp.xs[1][-1] = exp.xs[1][-1] + 1e-10
    exp.subtraction_one_to_one("A1", "B1", inplace=False)
    np.testing.assert_array_equal(exp.ys[-1][-1], exp.ys[0][-1] - exp.ys[1][-1])

    # A relative tolerance would accept a millisecond shift after 1,000 seconds.
    exp.xs[1][-1] += 0.001
    exp.ys[1][-1] = exp.xs[1][-1].copy()
    exp.ys[0][-1] = exp.xs[0][-1].copy()
    exp.subtraction_one_to_one("A1", "B1")
    np.testing.assert_allclose(exp.ys[0][-1], 0., atol=1e-12)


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


@pytest.mark.parametrize("problem", ["duplicate", "reversed", "singleton", "nonfinite", "gap", "offset"])
def test_unsafe_interpolation_leaves_all_steps_unchanged(problem):
    exp = load(concentrations=concs)
    x, y = exp.xs[1][-1], exp.ys[1][-1]
    if problem == "duplicate":
        x[2] = x[1]
    elif problem == "reversed":
        exp.xs[1][-1] = x[::-1]
    elif problem == "singleton":
        exp.xs[1][-1], exp.ys[1][-1] = x[:1], y[:1]
    elif problem == "offset":
        # More than half a sampling interval, even though the counts agree.
        exp.xs[1][-1] = x + 0.3
    elif problem == "gap":
        exp.xs[1][-1], exp.ys[1][-1] = np.delete(x, [4, 5, 6]), np.delete(y, [4, 5, 6])
    else:
        x[2] += 0.1
        y[2] = np.nan
    before = deepcopy(exp)
    with pytest.raises(RuntimeError, match="A1.*B1.*step 13"):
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
    exp.xs[1][-1] = exp.xs[1][-1] + 5.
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


@pytest.mark.parametrize("start, shift, drop", [
    (0., .05, False), (3600., -.05, False), (0., .02, True),
])
def test_decimal_clocks_accept_inclusive_limits(start, shift, drop):
    exp = load(concentrations=concs)
    x = start + np.arange(21) * .1
    ref = x + shift
    if drop:
        ref = np.delete(ref, 9)
    exp.xs[0][-1], exp.xs[1][-1] = x, ref
    exp.ys[0][-1], exp.ys[1][-1] = 2 * x + 3, 2 * ref
    exp.subtraction_one_to_one("A1", "B1")
    np.testing.assert_allclose(exp.ys[0][-1], 3., atol=1e-10, rtol=0)


@pytest.mark.parametrize("shift", [.05001, .1])
def test_decimal_clocks_preserve_overlap_limits(shift):
    exp = load(concentrations=concs)
    x = 3600. + np.arange(21) * .1
    ref = x + shift if shift < .1 else x[1:]
    exp.xs[0][-1], exp.xs[1][-1] = x, ref
    exp.ys[0][-1], exp.ys[1][-1] = x.copy(), ref.copy()
    before = deepcopy(exp)
    with pytest.raises(RuntimeError, match="insufficient overlap"):
        exp.subtraction_one_to_one("A1", "B1")
    assert_unchanged(exp, before)


@pytest.mark.parametrize("targets", [["A1", "A1"], ["B1"], ["A1", "B1"]])
def test_inplace_batch_cannot_overwrite_a_target_twice_or_subtract_itself(targets):
    exp = load(concentrations=concs)
    before = deepcopy(exp)
    with pytest.raises(ValueError, match="in.place"):
        exp.subtraction(targets, "B1")
    assert_unchanged(exp, before)


def test_self_comparison_can_be_written_to_a_copy():
    exp = load(concentrations=concs)
    original = exp.ys[0][3].copy()
    exp.subtraction_one_to_one("A1", "A1", inplace=False)
    np.testing.assert_array_equal(exp.ys[0][3], original)
    np.testing.assert_array_equal(exp.ys[-1][3], 0.)


def plate(tmp_path, **sensors):
    """Load a small plate with a distinct constant response per sensor."""
    path = tmp_path / "plate.csv"
    pd.DataFrame({"Time": np.arange(0, 1380, 30), **sensors}).to_csv(path, index=False)
    exp = SurfaceCsvExperiment("plate")
    exp.read_files(steps_file, path, concentrations=concs)
    return exp


@pytest.mark.parametrize("inplace", [True, False])
@pytest.mark.parametrize("extra", [{}, {"A20": 3, "A22": 4}])
def test_column_one_excludes_double_digit_columns(tmp_path, inplace, extra):
    exp = plate(tmp_path, B1=9, A2=1, A1=5, B2=2, A10=10, A11=11, A12=12, **extra)
    before = deepcopy(exp)

    messages = exp.subtraction_by_column(1, 2, inplace=inplace)

    assert messages == ["Subtracted A2 from A1", "Subtracted B2 from B1"]
    for name, expected in [("A1 - A2", 4), ("B1 - B2", 7)]:
        np.testing.assert_array_equal(exp.get_step_xy(name, 2, 4), expected)
        assert (exp.ligand_conc_df["Sensor"] == name).sum() == len(concs)
    unchanged = set(before.sensor_names) - ({"A1", "B1"} if inplace else set())
    assert set(exp.sensor_names) == unchanged | {"A1 - A2", "B1 - B2"}
    assert exp.sensor_names_unique == [f"plate {name}" for name in exp.sensor_names]
    for name in unchanged:
        np.testing.assert_array_equal(exp.get_step_xy(name, 2, 4), before.get_step_xy(name, 2, 4))
    pd.testing.assert_frame_equal(
        exp.ligand_conc_df[exp.ligand_conc_df.Sensor.isin(unchanged)],
        before.ligand_conc_df[before.ligand_conc_df.Sensor.isin(unchanged)],
    )


def test_column_matching_preserves_row_and_actual_reference_spelling(tmp_path):
    exp = plate(tmp_path, AA10=10, AA02=2, B10=20, B02=3, B1=30)
    assert exp.subtraction_by_column(10, 2) == [
        "Subtracted AA02 from AA10", "Subtracted B02 from B10"]
    np.testing.assert_array_equal(exp.get_step_xy("AA10 - AA02", 2, 4), 8)
    np.testing.assert_array_equal(exp.get_step_xy("B10 - B02", 2, 4), 17)


def test_column_matching_accepts_padded_wells_and_numeric_strings(tmp_path):
    exp = plate(tmp_path, A01=5, A2=2, A10=7)
    assert exp.subtraction_by_column("1", "02") == ["Subtracted A2 from A01"]


def test_column_matching_ignores_derived_names_and_other_labels(tmp_path):
    exp = plate(tmp_path, A1=5, A2=2, A10=9, **{"sample 1": 8})
    exp.align_association("A1", inplace=False)
    exp.subtraction_one_to_one("A1", "A2")
    before = deepcopy(exp)
    assert exp.subtraction_by_column(1, 2) == []
    assert_unchanged(exp, before)


@pytest.mark.parametrize("other, error", [({}, "B2"), ({"B2": 1, "B02": 2}, "Ambiguous")])
def test_column_reference_must_be_unique_before_any_change(tmp_path, other, error):
    exp = plate(tmp_path, A1=5, A2=1, B1=9, **other)
    before = deepcopy(exp)
    with pytest.raises(ValueError, match=error):
        exp.subtraction_by_column(1, 2)
    assert_unchanged(exp, before)


def test_inplace_column_cannot_be_its_own_reference(tmp_path):
    exp = plate(tmp_path, A1=5, B01=9, A10=7)
    before = deepcopy(exp)
    with pytest.raises(ValueError, match="in.place"):
        exp.subtraction_by_column("01", 1)
    assert_unchanged(exp, before)


def test_column_self_comparison_in_copy_mode_preserves_source(tmp_path):
    exp = plate(tmp_path, A1=5, B01=9, A10=7)
    exp.subtraction_by_column(1, 1, inplace=False)
    np.testing.assert_array_equal(exp.get_step_xy("A1", 2, 4), 5.)
    np.testing.assert_array_equal(exp.get_step_xy("A1 - A1", 2, 4), 0.)
    np.testing.assert_array_equal(exp.get_step_xy("B01 - B01", 2, 4), 0.)
