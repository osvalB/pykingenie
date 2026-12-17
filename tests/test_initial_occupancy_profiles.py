"""An empty starting population is a valid constraint during kinetic profiling."""

import numpy as np
import pytest

from pykingenie.utils.fitting_surface import (
    _bivalent_kd2_ci95, _kinetic_bound_touched, _kinetic_ci95,
    fit_one_site_assoc_and_disso,
)
from pykingenie.utils.math import get_desired_rss, get_rss

from .test_association_identifiability import series


@pytest.mark.parametrize("occupancy", [0., 5e-17, 0.3])
@pytest.mark.parametrize("partition", [0., 1.])
def test_initial_state_limits_do_not_mask_other_parameters(occupancy, partition):
    roles = ("occupancy", "partition") * 2
    values = [.45, .2, 0., occupancy, partition]
    lo, hi = [0.] * 5, [1.] * 5

    def blocked():
        return _kinetic_bound_touched(values, lo, hi, initial_state_roles=roles)

    assert not blocked()
    assert _kinetic_bound_touched(values, lo, hi)
    for i, v in [(0, 0.), (0, 1.), (1, 1.), (3, 1.), (3, -1e-9), (4, 1.01)]:
        old, values[i] = values[i], v
        assert blocked()
        values[i] = old


def test_heterogeneous_sites_are_two_occupancies_and_keep_full_site_guard():
    roles = ("occupancy", "occupancy")
    for values, blocked in [([0., .5], False), ([.5, 0.], False), ([0., 1.], True)]:
        assert _kinetic_bound_touched(values, [0., 0.], [1., 1.], initial_state_roles=roles) == blocked


@pytest.mark.parametrize("start", [0., .1])
def test_empty_start_allowed_in_saved_fit_and_trial_without_relaxing_bounds(start):
    obs = np.zeros(80)
    prediction = np.ones(80)
    attempts = []

    def fit(initial_parameters, low_bounds, high_bounds, *, fixed_Kd, Kd_value):
        assert fixed_Kd and low_bounds[-1] == 0 and high_bounds[-1] == 1
        attempts.append(Kd_value)
        return np.array([1., 0.]), None, [prediction * np.sqrt(1 + (Kd_value - 1.) ** 2)]

    limits = _kinetic_ci95(
        fit, ([obs],), ([prediction],), (None,),
        [1., 1., start], [.1, .1, 0.], [10., 10., 1.], {"Kd": 0},
        initial_state_roles=("occupancy",),
    )["Kd"]
    assert attempts and limits[0] < 1 < limits[1]


def test_bivalent_derived_profile_accepts_an_empty_initial_form():
    obs = np.zeros(80)
    prediction = np.ones(80)

    def fit(start, lo, hi, *, Kd2_value):
        assert np.array_equal(lo[-2:], [0., 0.]) and np.array_equal(hi[-2:], [1., 1.])
        return start, None, [prediction * np.sqrt(1. + np.log(Kd2_value / 5.) ** 2)]

    limits = _bivalent_kd2_ci95(
        fit, ([obs],), ([prediction],), (None,),
        [2., .05, .002, .01, 40., 0., 1.],
        [.2, .005, .0001, .001, 4., 0., 0.],
        [20., .5, .02, .1, 400., 1., 1.],
        initial_state_roles=("occupancy", "partition"),
    )
    assert limits[0] < 5 < limits[1]


def test_restart_profile_refits_occupancy_at_each_crossing():
    f = series([.1, .3, .6, 1.2], linked=True, initial_state_traces=(0,))
    rng = np.random.default_rng(5)
    for signal in f.assoc_lst + f.disso_lst:
        signal += rng.normal(0, .0003, len(signal))
    f.fit_one_site_assoc_and_disso()
    params = f.params.copy()
    bounds = np.array([f.low_bounds, f.high_bounds])
    f.calculate_ci95()
    np.testing.assert_array_equal(f.params, params)
    np.testing.assert_array_equal([f.low_bounds, f.high_bounds], bounds)

    observed = np.concatenate(f.assoc_lst + f.disso_lst)
    fitted = np.concatenate(f.signal_assoc_fit + f.signal_disso_fit)
    target = get_desired_rss(observed, fitted, len(observed), len(params))
    for i, name in enumerate(("Kd", "koff")):
        lower, upper = f.fit_params_kinetics_ci95.iloc[i, 1:]
        assert lower < params[i] < upper
        free = np.arange(len(params)) != i
        for trial in (lower, upper):
            result, _, assoc, disso = fit_one_site_assoc_and_disso(
                f.assoc_lst, f.time_assoc_lst, f.lig_conc_lst, f.disso_lst, f.time_disso_lst,
                params[free], bounds[0, free], bounds[1, free], smax_idx=f.smax_id,
                shared_smax=True, cycle_id=f.cycle_id, fit_initial_state_at=(0,),
                **{f"fixed_{name}": True, f"{name}_value": trial},
            )
            assert 0 <= result[-1] <= 1
            rss = get_rss(observed, np.concatenate(assoc + disso))
            assert rss == pytest.approx(target, rel=1e-5)
