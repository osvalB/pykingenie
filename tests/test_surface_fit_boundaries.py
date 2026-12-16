"""Guard phase indexing, initialization and uncertainty in the shared surface fitter."""

import numpy as np
import pytest

from pykingenie import fitter_surface
from pykingenie.utils import fitting_surface


def test_washes_stay_aligned_with_the_number_of_injections():
    align = fitter_surface.KineticsFitter._aligned_wash_values
    washes = align(None, 3)
    assert len(washes) == 3 and all(wash.size == 0 for wash in washes)
    with pytest.raises(ValueError, match="More dissociation traces"):
        align([[0.], [1.]], 1)


def test_initial_signal_requires_a_positive_time_window():
    with pytest.raises(ValueError, match="positive time window"):
        fitting_surface.guess_initial_signal([np.arange(5.)], [np.arange(5.)], time_limit=0)


def test_failed_extrapolation_can_use_only_an_observed_start(monkeypatch):
    def unavailable(*args):
        raise RuntimeError("No exponential estimate")

    monkeypatch.setattr(fitting_surface, "fit_single_exponential_fast", unavailable)
    time = np.arange(6.)
    signal = 3. + time
    assert fitting_surface.guess_initial_signal([time], [signal]) == [3.]
    with pytest.raises(ValueError, match="Cannot extrapolate the starting response"):
        fitting_surface.guess_initial_signal([time], [signal], mask_lst=[time > 0])


def test_equal_rss_at_minimum_rate_keeps_the_solver_covariance(monkeypatch):
    # A constant trace has an exact solution at a zero rate.
    time = np.arange(6.)
    signal = np.ones_like(time)
    covariance = np.eye(2)
    solution = np.array([0., 1.]), covariance, [signal]
    monkeypatch.setattr(fitter_surface, "fit_one_site_dissociation", lambda *args: solution)
    _, actual, _ = fitter_surface._fit_dissociation_window(
        [signal], [time], [0.1, 1.], [0., 0.1], [1., 10.],
    )
    assert actual is covariance


def test_profile_center_at_a_fixed_limit_has_no_interval_or_retry():
    def unexpected_refit(*args):
        pytest.fail("The profile center is already on its lower bound")

    limits, retry = fitting_surface._profile_kinetic_ci95(
        unexpected_refit, 0.1, 2., [1.], [2., 4.], bounds=(0.1, 10.),
        at_bound=lambda value, nuisance: False,
    )
    assert np.isnan(limits).all()
    assert not retry


def test_profile_retry_stops_when_new_reference_hits_the_kd_limit():
    measured = np.zeros(10)
    fitted = np.ones_like(measured)
    attempts = []

    def refit(initial_parameters, low_bounds, high_bounds, *, fixed_Kd=False, Kd_value=None):
        if fixed_Kd:
            # Trigger a retry by reaching the upper bound of a nuisance parameter.
            return np.array([high_bounds[0]]), None, [fitted]
        attempts.append(low_bounds[0])
        return np.array([low_bounds[0], 1.]), None, [fitted]

    intervals = fitting_surface._kinetic_ci95(
        refit, ([measured],), ([fitted],), (None,),
        [2., 1.], [0.25, 0.1], [6., 10.], {"Kd": 0},
    )
    assert attempts == [0.25]
    assert np.isnan(intervals["Kd"]).all()
