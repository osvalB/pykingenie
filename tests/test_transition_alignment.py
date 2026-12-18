"""Missing boundary readings must not propagate across a surface trace."""

from copy import deepcopy
import warnings

import numpy as np
import pandas as pd
import pytest

from pykingenie import SurfaceCsvExperiment

from .test_surface_csv import concs, load, read_traces_file, steps_file, traces_file


@pytest.mark.parametrize("inplace", [True, False])
@pytest.mark.parametrize("method,blank_time,adjusted,npoints", [
    ("align_dissociation", 1079.5, -1, 10),
    ("assoc_inter_step_correction", 1080.0, -2, 4),
])
def test_one_blank_csv_reading_preserves_the_opposite_phase(
        tmp_path, inplace, method, blank_time, adjusted, npoints):
    traces = read_traces_file(traces_file)
    traces.loc[traces.iloc[:, 0] == blank_time, "A1"] = np.nan
    path = tmp_path / "blank.csv"
    traces.to_csv(path, index=False)
    exp = SurfaceCsvExperiment("one blank")
    exp.read_files(steps_file, path, concentrations=concs)
    exp.align_association()
    before = deepcopy(exp.ys[0])
    assert sum(np.isnan(y).sum() for y in before) == 1

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        getattr(exp, method)("A1", inplace=inplace)

    result = exp.ys[0 if inplace else -1]
    offset = np.nanmean(before[-1][:npoints]) - np.nanmean(before[-2][-npoints:])
    shift = -offset if adjusted == -1 else offset
    assert np.isfinite(result[adjusted]).all()
    np.testing.assert_allclose(result[adjusted], before[adjusted] + shift)
    unchanged = -2 if adjusted == -1 else -1
    np.testing.assert_array_equal(result[unchanged], before[unchanged])
    if not inplace:
        for actual, original in zip(exp.ys[0], before, strict=True):
            np.testing.assert_array_equal(actual, original)


@pytest.mark.parametrize("method", ["align_dissociation", "assoc_inter_step_correction"])
def test_only_finite_samples_inside_requested_windows_are_used(method):
    exp = load(concentrations=concs)
    exp.ys[0][-2][-4:] = [1000, 3, np.inf, 5]
    exp.ys[0][-1][:4] = [-np.inf, 7, np.nan, 1000]
    assoc, disso = deepcopy(exp.ys[0][-2:])
    getattr(exp, method)("A1", npoints=3)
    if method == "align_dissociation":
        disso -= 3
    else:
        assoc += 3
    np.testing.assert_array_equal(exp.ys[0][-2], assoc)
    np.testing.assert_array_equal(exp.ys[0][-1], disso)


@pytest.mark.parametrize("method", ["align_dissociation", "assoc_inter_step_correction"])
@pytest.mark.parametrize("inplace", [True, False])
@pytest.mark.parametrize("phase", [-2, -1])
@pytest.mark.parametrize("empty", [True, False])
def test_unusable_last_transition_skips_entire_sensor(method, inplace, phase, empty):
    exp = load(concentrations=concs)
    if empty:
        exp.ys[0][phase] = exp.ys[0][phase][:0]
        exp.xs[0][phase] = exp.xs[0][phase][:0]
    else:
        window = slice(-3, None) if phase == -2 else slice(0, 3)
        exp.ys[0][phase][window] = [np.nan, np.inf, -np.inf]
    before = deepcopy(exp)
    with pytest.warns(UserWarning, match="A1.*step 13.*finite") as caught:
        getattr(exp, method)("A1", npoints=3, inplace=inplace, new_names=True)
    assert len(caught) == 1
    assert exp.sensor_names == before.sensor_names
    assert exp.sensor_names_unique == before.sensor_names_unique
    pd.testing.assert_frame_equal(exp.ligand_conc_df, before.ligand_conc_df)
    for traces, originals in [(exp.xs, before.xs), (exp.ys, before.ys)]:
        for sensor, original in zip(traces, originals, strict=True):
            for actual, expected in zip(sensor, original, strict=True):
                np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("method,step", [("align_dissociation", 4), ("assoc_inter_step_correction", 3)])
@pytest.mark.parametrize("inplace", [True, False])
def test_other_selected_sensors_still_align(method, step, inplace):
    exp = load(concentrations=concs)
    exp.ys[0][-1][:3] = np.nan
    before = deepcopy(exp)
    with pytest.warns(UserWarning, match="A1"):
        getattr(exp, method)(["A1", "B1"], npoints=3, inplace=inplace, new_names=True)
    assert exp.sensor_names[0] == "A1"
    assert len(exp.sensor_names) == len(before.sensor_names) + int(not inplace)
    assert exp.sensor_names[-1].startswith("B1 ")
    assert exp.sensor_names[-1] in exp.ligand_conc_df.Sensor.values
    assert not np.array_equal(exp.ys[-1][step], before.ys[1][step])
    np.testing.assert_allclose(np.mean(exp.ys[-1][3][-3:]), np.mean(exp.ys[-1][4][:3]))

@pytest.mark.parametrize("method", ["align_dissociation", "assoc_inter_step_correction"])
def test_invalid_clocks_cannot_contribute_to_transition_offset(method):
    exp = load(concentrations=concs)
    exp.xs[0][-2][-1] = np.nan
    exp.xs[0][-1][0] = np.inf
    exp.ys[0][-2][-3:] = [3., 5., -100.]
    exp.ys[0][-1][:3] = [100., 6., 8.]
    assoc, wash = deepcopy(exp.ys[0][-2:])
    getattr(exp, method)("A1", npoints=3)
    if method == "align_dissociation":
        wash -= 3.
    else:
        assoc += 3.
    np.testing.assert_array_equal(exp.ys[0][-2], assoc)
    np.testing.assert_array_equal(exp.ys[0][-1], wash)


@pytest.mark.parametrize("method", ["align_dissociation", "assoc_inter_step_correction"])
@pytest.mark.parametrize("inplace", [True, False])
@pytest.mark.parametrize("invalid", ["first", "baseline", "no timestamps", "unpaired"])
def test_invalid_transition_leaves_sensor_untouched(method, inplace, invalid):
    exp = load(concentrations=concs)
    if invalid == "first":
        exp.df_steps.loc[0, "Type"] = "DISASSOC"
    elif invalid == "baseline":
        exp.df_steps.loc[len(exp.df_steps) - 2, "Type"] = "BASELINE"
    elif invalid == "unpaired":
        exp.xs[0][-1] = exp.xs[0][-1][1:]
    else:
        exp.xs[0][-1][:3] = np.nan
    before = deepcopy(exp)
    with pytest.warns(UserWarning, match="A1.*step"):
        getattr(exp, method)("A1", inplace=inplace, new_names=True, npoints=3)
    assert exp.sensor_names == before.sensor_names
    pd.testing.assert_frame_equal(exp.ligand_conc_df, before.ligand_conc_df)
    for y, original in zip(exp.ys[0], before.ys[0], strict=True):
        np.testing.assert_array_equal(y, original)
