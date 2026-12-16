"""Kinetic starting values must follow edited surface observations and Smax groups."""

import numpy as np
import pytest

from pykingenie import KineticsAnalyzer, KineticsFitter
from pykingenie.utils.signal_surface import one_site_association_analytical


def _fitter(scale=1.0, groups=None):
    time = np.arange(0.0, 501.0, 2.0)
    doses = [0.05, 0.1, 0.3, 1.0, 3.0, 6.0]
    assoc = [one_site_association_analytical(time, 0, 10 * scale, 0.04, 0.5, c) for c in doses]
    disso = [a[-1] * np.exp(-0.04 * time) for a in assoc]
    return KineticsFitter([time] * 6, assoc, doses, [time + 500] * 6, disso,
                          smax_id=groups, name_lst=["sample"] if groups is None else ["a", "b"])


@pytest.mark.parametrize("shared, scale", [(True, 0.1), (False, 1000.0)])
def test_rescaled_refit_matches_a_fresh_fitter(shared, scale):
    fitter = _fitter()
    analyzer = KineticsAnalyzer()
    analyzer.add_fitting(fitter, "sample")
    assert analyzer.submit_kinetics_fitting(shared_smax=shared) == ([fitter], [])
    fitter.save_fit_result("original")
    for trace in fitter.assoc_lst + fitter.disso_lst:
        trace *= scale

    assert analyzer.submit_kinetics_fitting(shared_smax=shared) == ([fitter], [])
    fresh = _fitter(scale)
    fresh.fit_one_site_assoc_and_disso(shared_smax=shared)
    np.testing.assert_allclose(fitter.params, fresh.params, rtol=1e-6)
    np.testing.assert_allclose(fitter.low_bounds, fresh.low_bounds)
    np.testing.assert_allclose(fitter.high_bounds, fresh.high_bounds)
    assert analyzer.postfit_qc_results["sample"]["flag"] == "pass"
    with pytest.raises(ValueError, match="Fitting data have changed"):
        fitter.restore_fit_result("original")


def test_regroup_after_clearing_rebuilds_shared_and_local_guesses():
    fitter = _fitter()
    fitter.fit_one_site_assoc_and_disso()
    fitter.clear_fittings()
    fitter.smax_id[:] = [0, 1, 0, 1, 0, 1]
    fitter.names = ["a", "b"]
    fitter.fit_one_site_association(shared_smax=True)

    fresh = _fitter(groups=fitter.smax_id)
    fresh.fit_one_site_association(shared_smax=True)
    np.testing.assert_allclose(fitter.params, fresh.params)
    np.testing.assert_allclose(fitter.smax_guesses_shared, fresh.smax_guesses_shared)
    np.testing.assert_allclose(fitter.lig_conc_lst_per_id, fresh.lig_conc_lst_per_id)


def test_revised_doses_drop_the_previous_steady_state_seed():
    fitter = _fitter()
    fitter.fit_steady_state_one_site()
    assert fitter.Kd_ss == pytest.approx(0.5)
    fitter.lig_conc_lst = [c * 10000 for c in fitter.lig_conc_lst]
    fitter.get_steady_state()
    start, _, _ = fitter.get_k_off_initial_guess()
    assert start[0] == np.median(fitter.lig_conc_lst)
    assert fitter.Smax_upper_bound_factor == _fitter().Smax_upper_bound_factor


def test_unchanged_data_keeps_manual_initialization():
    fitter = _fitter()
    fitter.get_steady_state()
    fitter.Kd_ss = 0.25
    fitter.smax_guesses_unq = [7.0]
    fitter.Smax_upper_bound_factor = 30
    fitter.fit_one_site_assoc_and_disso()
    np.testing.assert_allclose(fitter.p0[::2], [0.25, 7.0])
    assert fitter.high_bounds[-1] == 210.0


def test_edited_inputs_preserve_explicit_overrides_of_steady_state_defaults():
    fitter = _fitter()
    fitter.estimate_steady_state_kd()
    fitter.Kd_ss = 0.7
    fitter.Smax_upper_bound_factor = 20
    fitter.assoc_lst[-1] *= 2
    start, _, _ = fitter.get_k_off_initial_guess()
    assert start[0] == 0.7
    assert fitter.Smax_upper_bound_factor == 20
    assert fitter.smax_guesses_unq[0] == pytest.approx(1.5 * np.median(fitter.assoc_lst[-1][-10:]))


def test_switching_from_single_cycle_drops_the_old_dose_median():
    fitter = _fitter()
    fitter.is_single_cycle = True
    fitter.get_k_off_initial_guess()
    fitter.is_single_cycle = False
    fitter.lig_conc_lst = [2 * c for c in fitter.lig_conc_lst]
    start, _, _ = fitter.get_k_off_initial_guess()
    assert start[0] == np.median(fitter.lig_conc_lst)


@pytest.mark.parametrize("kd", [0.01, 0.30])
def test_restored_bound_limited_seed_uses_median_and_still_refreshes_after_edits(kd):
    from .test_fit_classification import _short_middle_dose

    fit = _short_middle_dose(kd)
    fit.fit_steady_state_one_site()
    fit.save_fit_result("bounded")
    estimate = fit.Kd_ss
    fit.Kd_ss = 0.8
    fit.fit_one_site_assoc_and_disso()
    assert fit.p0[0] == 0.8

    fit.restore_fit_result("bounded")
    fit.fit_one_site_assoc_and_disso()
    assert fit.Kd_ss == estimate
    assert fit.p0[0] == pytest.approx(0.35)
    np.testing.assert_allclose(fit.params, [kd, 0.02, 5.0], rtol=1e-5)

    # Restoring the bound flag must also restore the original seed provenance.
    fit.lig_conc_lst = [2 * c for c in fit.lig_conc_lst]
    start, _, _ = fit.get_k_off_initial_guess()
    assert fit.Kd_ss is None
    assert start[0] == pytest.approx(0.70)
