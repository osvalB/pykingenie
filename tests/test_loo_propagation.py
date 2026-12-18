"""Compare LOO against an independent 1:1 simulation of the entire protocol."""

import numpy as np
import pytest
from scipy.optimize import least_squares

from pykingenie import KineticsFitter

from .test_missing_wash_fits import incomplete_series


@pytest.mark.parametrize("joint", [True, False])
def test_loo_matches_refitting_the_complete_schedule_without_held_out_readings(joint):
    doses = [.12, 1.8, .3, .8]
    # The first reading is delayed in each phase and the final samples
    # precede the switches. The times below are relative to each switch.
    ta = np.arange(2., 49., 2.)
    td = np.arange(1., 14., 2.)
    starts = np.arange(len(doses)) * 65.

    def simulate(parameters):
        kd, koff, capacity = parameters
        assoc, disso = [], []
        bound = 0.
        for dose in doses:
            plateau = capacity * dose / (dose + kd)
            rate = koff * (1. + dose / kd)
            assoc.append(plateau + (bound - plateau) * np.exp(-rate * ta))
            end = plateau + (bound - plateau) * np.exp(-rate * 50.)
            disso.append(end * np.exp(-koff * td))
            bound = end * np.exp(-koff * 15.)
        return assoc, disso

    truth = [.6, .04, 2.]
    ya, yd = simulate(truth)
    rng = np.random.default_rng(27)
    for y in ya + yd:
        y += rng.normal(0., .003, y.size)
    fit = KineticsFitter(
        [t + ta for t in starts], ya, doses, [t + 50. + td for t in starts], yd,
        cycle_id=(1,) * 4, cycle_transitions=(None,) + ((2., 2.),) * 3,
        phase_switches=((48., 1.),) * 4, association_delays=(2., 0., 0., 0.), trim_time=2.,
    )
    method = fit.fit_one_site_assoc_and_disso if joint else fit.fit_one_site_association
    method()
    original = fit.params.copy()
    fit.calc_leave_one_out_errors()
    np.testing.assert_array_equal(fit.params, original)
    assert fit.df_fit_loo_details.Status.tolist() == ["success"] * 4

    for omitted in range(4):
        def residuals(params):
            pred_a, pred_d = simulate(params)
            errors = []
            for i in range(4):
                if i != omitted:
                    errors.append(pred_a[i][1:] - ya[i][1:])
                    if joint:
                        errors.append(pred_d[i][1:] - yd[i][1:])
            return np.concatenate(errors)

        reference = least_squares(residuals, truth, bounds=(0., np.inf))
        assert reference.success
        np.testing.assert_allclose([fit.Kd_loo[omitted], fit.k_off_loo[omitted]],
                                   reference.x[:2], rtol=2e-6)


@pytest.mark.parametrize("omitted", [1, 2])
def test_untimed_wash_cannot_use_the_held_out_response(omitted):
    fit, index = incomplete_series("both")
    fit.fit_one_site_association()
    # With no duration for wash 2, neither holding out injection 2 nor
    # holding out injection 3 can supply a timed, known incoming state.
    options, _ = fit._loo_fit_inputs(omitted, n_global=2, association_only=True)
    assert index == 1
    assert options["fit_initial_state_at"] == (omitted,)
    assert len(options["time_lst"]) == 3
