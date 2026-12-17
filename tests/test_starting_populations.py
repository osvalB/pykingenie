"""Regressions for interval refits near an empty surface with two bound forms."""

import numpy as np
import pytest
from scipy.optimize import curve_fit

from pykingenie import KineticsFitter
from pykingenie.utils.fitting_surface import (
    _population_profile_solver, fit_induced_fit_sites_assoc_and_disso,
)
from pykingenie.utils.math import get_desired_rss, get_rss

from .test_surface_csv_single_cycle_models import CASES, CONCS, T_ASSOC, T_DISSO, T_DISSO_END


@pytest.mark.parametrize("split", [0., .5, 1.])
def test_empty_surface_can_move_into_either_population(split):
    def model(_, scale, occupied_a, split_a, occupied_b, split_b):
        assert all(0 <= value <= 1 for value in (occupied_a, split_a, occupied_b, split_b))
        return np.array([scale, occupied_a * (1 - split_a), occupied_a * split_a,
                         occupied_b * (1 - split_b), occupied_b * split_b, scale])

    initial = np.array([1., 0., split, 0., 1 - split])
    original = initial.copy()
    fit = _population_profile_solver(curve_fit, 2)
    expected = np.array([1.1, .02, .08, .12, .03, 1.1])
    result, _ = fit(model, 1, expected, p0=initial, bounds=([.1, 0, 0, 0, 0], [2, 1, 1, 1, 1]))
    np.testing.assert_allclose(model(1, *result), expected, atol=1e-7)
    np.testing.assert_allclose(result, [1.1, .1, .8, .15, .2], atol=1e-6)
    np.testing.assert_array_equal(initial, original)


def _empty_induced_cycle(seed):
    """Generate a recorded cycle with an empty but estimated first state."""
    assoc, disso, state = CASES["one_to_one_if_variable_signal"]["sim"]()
    times_a, times_d, signals_a, signals_d = [], [], [], []
    rng = np.random.default_rng(seed)
    now = 0
    for i, dose in enumerate(CONCS):
        ta = np.arange(0., T_ASSOC + 2, 2.)
        td = np.arange(0., (T_DISSO if i < len(CONCS) - 1 else T_DISSO_END) + 2, 2.)
        ya, state = assoc(ta, dose, state)
        yd, state = disso(td, state)
        times_a.append(ta[:-1] + now)
        times_d.append(td[:-1] + now + T_ASSOC)
        now += ta[-1] + td[-1]
        signals_a.append(ya[:-1] + rng.normal(0., .0003, len(ta) - 1))
        signals_d.append(yd[:-1] + rng.normal(0., .0003, len(td) - 1))
    n = len(CONCS)
    return KineticsFitter(
        times_a, signals_a, CONCS, times_d, signals_d, cycle_id=(1,) * n,
        initial_state_traces=(0,), cycle_transitions=(None,) + ((2., 0.),) * (n - 1),
        phase_switches=((T_ASSOC, 0.),) * n,
    )


def test_induced_profile_crossings_agree_with_independent_refits():
    fitter = _empty_induced_cycle(4)
    fitter.fit_one_site_if_assoc_and_disso(fit_signal_ratio=True)
    params = fitter.params.copy()
    fitter.calculate_ci95()
    np.testing.assert_array_equal(fitter.params, params)
    observed = np.concatenate(fitter.assoc_lst + fitter.disso_lst)
    fitted = np.concatenate(fitter.signal_assoc_fit + fitter.signal_disso_fit)
    target = get_desired_rss(observed, fitted, len(observed), len(params))
    best = get_rss(observed, fitted)
    for i, name in enumerate(("kon1", "koff1")):
        lower, upper = fitter.fit_params_kinetics_ci95.iloc[i, 1:]
        assert lower < params[i] < upper
        free = np.arange(len(params)) != i
        for endpoint in (lower, upper):
            # Independently fit the original total/split coordinates from
            # opposite mixtures. Neither should improve on the reported limit.
            rss = []
            for split in (0., 1.):
                start = params[free]
                start[-2:] = [.0002, split]
                _, _, ya, yd = fit_induced_fit_sites_assoc_and_disso(
                    fitter.assoc_lst, fitter.time_assoc_lst, fitter.lig_conc_lst,
                    fitter.disso_lst, fitter.time_disso_lst, start,
                    np.asarray(fitter.low_bounds)[free], np.asarray(fitter.high_bounds)[free],
                    smax_idx=fitter.smax_id, shared_smax=True, fit_signal_ratio=True,
                    **fitter._joint_fit_options(fitter.time_assoc_lst, fitter.time_disso_lst),
                    **{f"fixed_{name}": True, f"{name}_value": endpoint},
                )
                rss.append(get_rss(observed, np.concatenate(ya + yd)))
            assert (min(rss) - best) / (target - best) == pytest.approx(1., abs=.005)
