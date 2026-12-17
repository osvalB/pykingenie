"""Concentration and response scales should be derived from informative observations."""

import numpy as np
import pytest

from pykingenie.utils.signal_surface import steady_state_two_site

from .test_association_identifiability import series as kinetic_series
from .test_fitter_surface_two_site_heterogeneous_ligand import _create_heterogeneous_ligand_kinetic_fitter
from .test_steady_state_identifiability import series as equilibrium_series


def test_blanks_do_not_change_steady_state_kd_scale():
    doses = [0.1, 0.3, 0.6, 1.2]
    _, control = equilibrium_series(doses)
    _, fit = equilibrium_series([0.0] * 5 + doses)
    control.fit_steady_state()
    fit.fit_steady_state()
    assert fit.p0[0] == pytest.approx(control.p0[0])
    assert fit.low_bounds[0] == pytest.approx(1e-4)
    assert fit.Kd_ss == pytest.approx(control.Kd_ss)
    assert len(fit.signal_ss_fit[0]) == 9
    np.testing.assert_array_equal(fit.signal_ss_fit[0][:5], 0.0)


@pytest.mark.parametrize("linked", [False, True])
def test_blanks_stay_in_joint_fit_without_setting_kd_bounds(linked):
    fit = kinetic_series([0., 0., .3, 0., .6], linked=linked)
    fit.get_steady_state()
    if linked:
        assert fit.get_k_off_initial_guess()[0][0] == pytest.approx(.45)
    else:
        fit.Kd_ss = .6
    fit.fit_one_site_assoc_and_disso()
    assert fit.low_bounds[0] == pytest.approx((.45 if linked else .6) / 1000)
    np.testing.assert_allclose(fit.params[:2], [.6, .04], rtol=1e-5)
    assert len(fit.signal_assoc_fit) == 5
    np.testing.assert_allclose(fit.signal_assoc_fit[3], fit.assoc_lst[3], atol=1e-6)
    if linked:
        assert fit.signal_assoc_fit[3][0] > 0


@pytest.mark.parametrize("missing", ["signal", "time", "empty"])
def test_unmeasured_association_preserves_other_curves_and_output_positions(missing):
    _, fit = equilibrium_series([.1, 3., .6, 1., .3, 1.2], groups=[0, 0, 0, 0, 1, 1])
    if missing == "empty":
        fit.time_assoc_lst[1] = fit.assoc_lst[1] = np.array([])
    elif missing == "time":
        fit.time_assoc_lst[1] = np.full(501, np.inf)
    else:
        fit.assoc_lst[1][:] = np.nan
    fit.steady_state_excluded = (4,)
    fit.get_steady_state()
    assert np.isnan(fit.signal_ss[0][1])
    for guess, signals in zip(fit.smax_guesses_unq, fit.signal_ss):
        assert guess == pytest.approx(1.5 * np.nanmax(signals))
    fit.fit_steady_state()
    assert fit.Kd_ss == pytest.approx(.5, rel=1e-5)
    assert len(fit.assoc_lst) == 6 and fit.steady_state_excluded == (4,)
    np.testing.assert_array_equal(np.isfinite(fit.signal_ss_fit[0]), [True, False, True, False])
    assert np.isfinite(fit.signal_ss_fit[1]).all()


def test_missing_associations_cannot_hide_an_unsupported_group():
    _, fit = equilibrium_series([.1, .6, 1.2], groups=[0, 0, 1])
    fit.assoc_lst[2][:] = np.nan
    with pytest.raises(ValueError, match="no retained curves in an Smax group"):
        fit.fit_steady_state()
    assert len(fit.assoc_lst) == 3


def test_two_site_steady_state_uses_positive_doses_for_seed_and_bounds():
    doses = [0.] * 6 + [.01, .1, .5, 1., 5., 10.]
    _, fit = equilibrium_series(doses)
    for signal, response in zip(fit.assoc_lst, steady_state_two_site(np.array(doses), 4., 10., .5)):
        signal[:] = response
    fit.fit_steady_state_two_site()
    assert fit.p0[0] == pytest.approx(.75)
    assert fit.low_bounds[0] == pytest.approx(1e-5)
    assert fit.Kd_ss == pytest.approx(.5, rel=1e-5)


def test_blank_cannot_relax_heterogeneous_kd2_grid_limit():
    fit, _ = _create_heterogeneous_ligand_kinetic_fitter(smax_id=[0, 0, 0, 0])
    fit.lig_conc_lst[-1] = 0.
    fit.assoc_lst[-1][:] = fit.disso_lst[-1][:] = 0.
    with pytest.raises(ValueError, match="Kd2 >= 10"):
        fit.fit_two_site_heterogeneous_ligand_assoc_and_disso(
            Kd1_values=[.001, .002], Kd2_values=[.004, .005])
