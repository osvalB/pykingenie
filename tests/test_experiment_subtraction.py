"""Cross-experiment subtraction must compare responses at the same phase times."""

from copy import deepcopy

import numpy as np
import pytest

from pykingenie import CarterraExperiment

from .test_sensor_subtraction import assert_unchanged
from .test_spr_text_and_carterra import FIXTURES
from .test_surface_csv import concs, load


@pytest.mark.parametrize("inplace", [True, False])
@pytest.mark.parametrize("only_interaction", [True, False])
def test_missing_and_extra_reading_in_wash(inplace, only_interaction):
    exp = load(concentrations=concs)
    ref = deepcopy(exp)
    # Miss the reading at 100 s and acquire one extra at 250.25 s.
    # Counts and endpoints still match, but 300 points are half a second apart.
    x = exp.xs[0][-1]
    rx = np.sort(np.append(np.delete(x, 200), x[0] + 250.25))
    exp.ys[0][-1] = 100 - 0.2 * (x - x[0])
    ref.xs[0][-1] = rx
    ref.ys[0][-1] = 100 - 0.2 * (rx - rx[0])
    original = deepcopy(exp)
    before = deepcopy(ref)

    assert exp.find_experiments_compatibility(ref) == (True, "all")
    exp.subtract_experiment(ref, inplace=inplace, only_interaction=only_interaction)
    result = 0 if inplace else len(original.sensor_names)
    np.testing.assert_allclose(exp.ys[result][-1], 0, atol=1e-12)
    np.testing.assert_array_equal(exp.xs[result][-1], x)
    if not inplace:
        np.testing.assert_array_equal(exp.ys[0][-1], original.ys[0][-1])
    assert_unchanged(ref, before)


@pytest.mark.parametrize("only_interaction", [True, False])
@pytest.mark.parametrize("inplace", [True, False])
def test_baseline_jitter_uses_linear_interpolation(only_interaction, inplace):
    exp = load(concentrations=concs)
    ref = deepcopy(exp)
    # Two Octet baselines sampled at 5 Hz, with millisecond timing differences.
    elapsed = np.arange(300) * 0.2
    x = (3900 + elapsed).astype(np.float32)
    rx = ((2160 if only_interaction else 3900) + elapsed).astype(np.float32)
    x[50] += 0.003
    rx[-1] -= 0.001
    exp.xs[0][2], ref.xs[0][2] = x, rx
    exp.ys[0][2] = 2 * (x.astype(float) - x[0]) + 1
    ref.ys[0][2] = 2 * (rx.astype(float) - rx[0])
    original, before = deepcopy(exp), deepcopy(ref)

    mode = "interaction" if only_interaction else "all"
    assert exp.find_experiments_compatibility(ref) == (True, mode)
    exp.subtract_experiment(ref, inplace=inplace, only_interaction=only_interaction)
    result = 0 if inplace else len(original.sensor_names)
    np.testing.assert_allclose(exp.ys[result][2], 1, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(exp.xs[result][2], original.xs[0][2])
    if not inplace:
        np.testing.assert_array_equal(exp.ys[0][2], original.ys[0][2])
    assert_unchanged(ref, before)


def test_baseline_jitter_limit_allows_roundoff_at_ten_percent():
    exp = load(concentrations=concs)
    ref = deepcopy(exp)
    # The 0.5 s interval permits 50 ms, even with roundoff at 182.5 s.
    ref.xs[0][2][5] += 0.05
    assert exp.find_experiments_compatibility(ref) == (True, "all")

    ref.xs[0][2][5] += 0.001
    assert exp.find_experiments_compatibility(ref) == (False, "none")
    with pytest.raises(ValueError, match="incompatible sampling times"):
        exp.subtract_experiment(ref, only_interaction=True)


@pytest.mark.parametrize("only_interaction", [True, False])
def test_baseline_interpolation_can_be_disabled(only_interaction):
    exp = load(concentrations=concs)
    ref = deepcopy(exp)
    ref.xs[-1][2][5] += 0.002
    original = deepcopy(exp)

    assert exp.find_experiments_compatibility(ref, interpolate_baselines=False) == (False, "none")
    with pytest.raises(ValueError, match="incompatible sampling times"):
        exp.subtract_experiment(ref, only_interaction=only_interaction, interpolate_baselines=False)
    assert_unchanged(exp, original)


@pytest.mark.parametrize("interpolate_baselines", [True, False])
def test_relative_interaction_clocks_after_different_preparation(interpolate_baselines):
    exp = load(concentrations=concs)
    ref = deepcopy(exp)
    ref.df_steps = ref.df_steps.iloc[2:].reset_index(drop=True)
    for sensor in range(len(exp.sensor_names)):
        ref.xs[sensor] = ref.xs[sensor][2:]
        ref.ys[sensor] = ref.ys[sensor][2:]
        for j, x in enumerate(exp.xs[sensor][2:]):
            rx = x + 20
            if j:
                rx[3:-3] += 0.1
            exp.ys[sensor][j + 2] = 3 * (x - x[0]) + 1000 * j
            ref.ys[sensor][j] = 3 * (rx - rx[0]) + 1000 * j
            ref.xs[sensor][j] = rx

    original = deepcopy(exp)
    status = exp.find_experiments_compatibility(ref, interpolate_baselines=interpolate_baselines)
    assert status == (True, "interaction")
    with pytest.raises(ValueError, match="incompatible"):
        exp.subtract_experiment(ref)
    assert_unchanged(exp, original)
    exp.subtract_experiment(ref, only_interaction=True, interpolate_baselines=interpolate_baselines)
    for i, steps in enumerate(exp.ys):
        for j, y in enumerate(steps):
            np.testing.assert_allclose(y, original.ys[i][j] if j < 2 else 0, atol=1e-10)


def test_full_subtraction_uses_absolute_clocks_and_one_reference_for_all_targets():
    exp = load(concentrations=concs)
    ref = deepcopy(exp)
    ref.sensor_names = ref.sensor_names[:1]
    ref.xs, ref.ys = ref.xs[:1], ref.ys[:1]
    for step, x in enumerate(ref.xs[0]):
        rx = x + 0.1
        ref.xs[0][step] = rx
        ref.ys[0][step] = 2 * rx + step * 1000
        for sensor, times in enumerate(exp.xs):
            exp.ys[sensor][step] = 2 * times[step] + step * 1000 + sensor

    assert exp.find_experiments_compatibility(ref) == (True, "all")
    exp.subtract_experiment(ref)
    for sensor, steps in enumerate(exp.ys):
        for y in steps:
            np.testing.assert_allclose(y, sensor, atol=1e-10)


@pytest.mark.parametrize("only_interaction", [True, False])
def test_unequal_counts_with_one_missing_interior_reading(only_interaction):
    exp = load(concentrations=concs)
    ref = deepcopy(exp)
    ref.xs[1][3] = np.delete(ref.xs[1][3], 20)
    exp.ys[1][3] = exp.xs[1][3] * 2
    ref.ys[1][3] = ref.xs[1][3] * 2
    assert exp.find_experiments_compatibility(ref) == (True, "all")
    exp.subtract_experiment(ref, only_interaction=only_interaction)
    np.testing.assert_allclose(exp.ys[1][3], 0, atol=1e-12)


@pytest.mark.parametrize("reverse", [True, False])
def test_independent_carterra_exports_match_sensor_subtraction(tmp_path, reverse):
    path = FIXTURES / "carterra_rows.csv"
    both = CarterraExperiment()
    both.read_csv(path, association_end=300, concentrations=[1., 2., 3.])
    lines = path.read_bytes().splitlines(keepends=True)
    target, reference = (1, 0) if reverse else (0, 1)
    both.subtraction_one_to_one(both.sensor_names[target], both.sensor_names[reference], inplace=False)

    experiments = []
    for row in (target, reference):
        single = tmp_path / f"curve{row}.csv"
        single.write_bytes(lines[0] + lines[row + 1])
        exp = CarterraExperiment()
        exp.read_csv(single, association_end=300, concentrations=[row + 1.])
        experiments.append(exp)

    sample, ref = experiments
    assert sample.find_experiments_compatibility(ref) == (True, "all")
    sample.subtract_experiment(ref)
    for step, signal in enumerate(sample.ys[0]):
        np.testing.assert_array_equal(sample.xs[0][step], both.xs[target][step])
        np.testing.assert_allclose(signal, both.ys[-1][step], atol=1e-12)


@pytest.mark.parametrize("only_interaction", [True, False])
@pytest.mark.parametrize("inplace", [True, False])
@pytest.mark.parametrize("problem", ["empty", "duplicate", "gap", "nonfinite", "overhang", "signal"])
def test_unsafe_late_interpolation_is_atomic(only_interaction, inplace, problem):
    exp = load(concentrations=concs)
    ref = deepcopy(exp)
    x, y = ref.xs[-1][-1], ref.ys[-1][-1]
    if problem == "empty":
        ref.xs[-1][-1], ref.ys[-1][-1] = x[:0], y[:0]
    elif problem == "duplicate":
        x[400] = x[399]
    elif problem == "gap":
        x[400:403] += [0.75, 0.5, 0.25]
    elif problem == "nonfinite":
        x[400] = np.nan
    elif problem == "overhang":
        x[-1] -= 0.3
    else:
        x[400] += 0.1
        y[400] = np.nan
    if problem != "signal":
        assert exp.find_experiments_compatibility(ref) == (False, "none")
    before = deepcopy(exp)
    with pytest.raises(ValueError, match="incompatible"):
        exp.subtract_experiment(ref, inplace=inplace, only_interaction=only_interaction)
    assert_unchanged(exp, before)

@pytest.mark.parametrize("only_interaction", [True, False])
def test_self_subtraction_requires_copy_mode(only_interaction):
    exp = load(concentrations=concs)
    before = deepcopy(exp)
    with pytest.raises(ValueError, match="itself in place"):
        exp.subtract_experiment(exp, only_interaction=only_interaction)
    assert_unchanged(exp, before)

    exp.subtract_experiment(exp, inplace=False, only_interaction=only_interaction)
    np.testing.assert_array_equal(exp.ys[0][3], before.ys[0][3])
    np.testing.assert_array_equal(exp.ys[len(before.ys)][3], np.zeros_like(exp.ys[0][3]))
