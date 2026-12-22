"""Inter-step checks account for the average used by the correction."""

import numpy as np
import pytest
from scipy.stats import median_abs_deviation

from .test_quality_checks import analyzer, fitter


@pytest.mark.parametrize("count", [0, -2, 2.5, False, True, "2"])
def test_invalid_correction_window(count):
    with pytest.raises(ValueError, match="correction_npoints"):
        analyzer().check_inter_step_correction(correction_npoints=count)


@pytest.mark.parametrize("size", [50, 500])
@pytest.mark.parametrize("count", [2, 4])
def test_corrected_noise_matches_held_out_endpoint_residuals(size, count):
    rng = np.random.default_rng(36)
    a, d = rng.normal(2, .1, size), rng.normal(2.8, .1, size)
    t = np.linspace(0., 10., size)
    fit = fitter([a], [d], time_assoc=[t-10], time_disso=[t])
    result = analyzer(sample=fit).check_inter_step_correction(correction_npoints=count)["sample"]
    left, right = [(x[:len(x)-count+1] - np.convolve(x, np.ones(count)/count, mode="valid"))
                   for x in (a[::-1][count:], d[count:])]
    expected = median_abs_deviation(np.subtract.outer(right, left), axis=None, scale="normal")
    assert result["traces"]["Local noise"][0] == pytest.approx(expected, rel=.03)


def test_one_point_sparse_and_missing_windows():
    fit = fitter([[1.] * 10], [[1.5, 1., 1., np.nan, 1., np.nan, 1., np.nan, 1., 1.]],
                 time_disso=[np.arange(10., 20.)])
    panel = analyzer(sample=fit)
    assert panel.check_inter_step_correction(correction_npoints=2)["sample"]["flag"] == "not_evaluated"
    assert panel.check_inter_step_correction(correction_npoints=1)["sample"]["traces"]["Local noise"][0] == 0
    assert panel.check_inter_step_correction(correction_npoints=2, noise_multiplier=None)["sample"]["flag"] == "warn"


def test_cutoff_equality_and_dataset_aggregation():
    pair = fitter([[1.] * 15, [1.] * 15], [[1.05] * 15, [1.06] * 15],
                  time_disso=[np.arange(15., 30.)] * 2)
    result = analyzer(sample=pair).check_inter_step_correction(correction_npoints=3)["sample"]
    assert list(result["traces"]["Flag"]) == ["pass", "warn"]
    assert result["flag"] == "warn"


@pytest.mark.parametrize("gap", ["time", "signal", "boundary", "short"])
def test_missing_samples_cannot_create_adjacent_windows(gap):
    times = np.arange(14.)
    signal = np.ones(14)
    signal[0] = 1.25
    if gap == "time":
        times[3::2] = np.nan
    elif gap == "signal":
        signal[3::2] = np.nan
    elif gap == "boundary":
        times[0] = np.nan
    else:
        times, signal = times[:3], signal[:3]
    fit = fitter([np.ones(14)], [signal], time_assoc=[np.arange(-14., 0.)], time_disso=[times])
    result = analyzer(sample=fit).check_inter_step_correction(correction_npoints=2)["sample"]
    assert result["flag"] == "not_evaluated"
    assert np.isnan(result["traces"]["Local noise"][0])
