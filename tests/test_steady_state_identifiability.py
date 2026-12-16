"""Dose information needed to estimate steady-state parameters with free amplitudes."""

import numpy as np
import pytest

from pykingenie import KineticsAnalyzer, KineticsFitter
from pykingenie.utils.fitting_surface import fit_steady_state_one_site
from pykingenie.utils.signal_surface import one_site_association_analytical

from .test_bivalent_analyte import COARSE_GRID, _fitter as bivalent_fitter
from .test_fitter_surface_two_site_heterogeneous_ligand import _create_heterogeneous_ligand_kinetic_fitter


def series(doses, groups=None):
    time = np.arange(501.0)
    assoc = [one_site_association_analytical(time, 0, 10, 0.04, 0.5, dose) for dose in doses]
    disso = [signal[-1] * np.exp(-0.04 * time) for signal in assoc]
    if groups is None:
        groups = [0] * len(doses)
    fitter = KineticsFitter([time] * len(doses), assoc, doses, [time + 500] * len(doses), disso,
                            smax_id=groups, name_lst=[str(group) for group in dict.fromkeys(groups)])
    analyzer = KineticsAnalyzer()
    analyzer.add_fitting(fitter, "sample")
    return analyzer, fitter


@pytest.mark.parametrize("doses, groups", [
    ([1], [0]),
    ([1, 1, 1], [0, 0, 0]),
    ([0.05, 0.05, 0.3, 0.3, 3, 3], [0, 0, 1, 1, 2, 2]),
    ([3, 3, 0.3, 0.3, 0.05, 0.05], [2, 2, 1, 1, 0, 0]),
])
def test_single_dose_per_group_blocks_steady_state_only(doses, groups):
    analyzer, fitter = series(doses, groups)
    result = analyzer.classify_fittings()["sample"]
    assert result["flags"] == ["steady_state_blocked", "kinetics_possible"]
    with pytest.warns(UserWarning, match="steady-state fit skipped.*distinct positive concentrations"):
        analyzer.submit_steady_state_fitting()
    assert fitter.fit_params_ss is None and fitter.Kd_ss is None and not fitter.fit_results
    with pytest.raises(ValueError, match="distinct positive concentrations"):
        fitter.fit_steady_state()
    assert analyzer.submit_kinetics_fitting(shared_smax=True) == ([fitter], [])
    np.testing.assert_allclose([fitter.Kd, fitter.k_off], [0.5, 0.04], rtol=1e-5)


@pytest.mark.parametrize("force", [False, True])
def test_forcing_or_disabling_qc_cannot_identify_a_single_dose(force):
    analyzer, fitter = series([0, 1, 1])
    if not force:
        analyzer.set_prefit_qc(False)
    with pytest.warns(UserWarning, match="steady-state fit failed.*distinct positive concentrations"):
        analyzer.submit_steady_state_fitting(force=force)
    assert fitter.fit_params_ss is None and not fitter.fit_results


def test_a_single_group_with_two_doses_identifies_the_shared_kd():
    analyzer, fitter = series([1, 0.1, 1, 2.0], [0, 1, 0, 1])
    assert analyzer.classify_fittings()["sample"]["flags"][0] == "steady_state_possible"
    analyzer.submit_steady_state_fitting()
    assert fitter.Kd_ss == pytest.approx(0.5, rel=1e-5)
    np.testing.assert_allclose(fitter.params[1:], 10, rtol=1e-5)


def test_one_dose_can_fit_amplitude_when_kd_is_fixed():
    signals = [np.array([6.5, 6.5])]
    doses = [np.array([1.0, 1.0])]
    with pytest.raises(ValueError, match="distinct positive concentrations"):
        fit_steady_state_one_site(signals, doses, [1, 10], [0.01, 1], [100, 100])
    fit, _, _ = fit_steady_state_one_site(
        signals, doses, [10], [1], [100], fixed_Kd=True, Kd_value=1)
    np.testing.assert_allclose(fit, [13.0])


@pytest.mark.parametrize("model, direct, fit_sigma, doses, groups", [
    ("two_to_one", "two_site", False, [0.1, 0.3, 1, 2], [0, 0, 1, 1]),
    ("two_to_one", "two_site", True, [0.1, 0.3, 1, 1], [0, 0, 0, 0]),
    ("two_to_one", "two_site", False, [0.1, 0.3, 1, 2, 3], [0, 0, 0, 0, 1]),
    ("heterogeneous_ligand", "two_site_heterogeneous_ligand", False,
     [0.1, 0.3, 1, 0.1, 0.3, 1], [0, 0, 0, 1, 1, 1]),
    ("two_to_one_heterogeneous_ligand", "two_site_heterogeneous_ligand", False,
     [0.1, 0.3, 1, 3], [0, 0, 1, 1]),
])
def test_model_specific_information_after_fitting_amplitudes(model, direct, fit_sigma, doses, groups):
    analyzer, fitter = series(doses, groups)
    assert analyzer.classify_fittings()["sample"]["flags"][0] == "steady_state_possible"
    result = analyzer.classify_fittings(steady_state_model=model, fit_sigma=fit_sigma)["sample"]
    assert result["flags"][0] == "steady_state_blocked"
    with pytest.warns(UserWarning, match="steady-state fit skipped.*distinct positive concentrations"):
        analyzer.submit_steady_state_fitting(model, fit_sigma=fit_sigma)
    with pytest.raises(ValueError, match="distinct positive concentrations"):
        fitter.fit_steady_state(model=direct, fit_sigma=fit_sigma)
    assert fitter.fit_params_ss is None and not fitter.fit_results


def test_shared_parameters_can_be_constrained_by_multiple_groups():
    analyzer, _ = series([0.1, 0.3, 1, 0.3, 1, 3], [0, 0, 0, 1, 1, 1])
    for model in ("two_to_one", "heterogeneous_ligand"):
        result = analyzer.classify_fittings(steady_state_model=model, fit_sigma=True)["sample"]
        assert result["flags"][0] == "steady_state_possible"


def test_excluded_doses_do_not_supply_information():
    analyzer, fitter = series([0.1, 0.3, 1, 3])
    fitter.assoc_lst[0] = np.linspace(0, 0.5, len(fitter.assoc_lst[0]))
    result = analyzer.classify_fittings(steady_state_model="two_to_one", fit_sigma=True)["sample"]
    assert result["excluded_curves"] == [1]
    assert result["flags"][0] == "steady_state_blocked"
    fitter.steady_state_excluded = [1]
    with pytest.raises(ValueError, match="distinct positive concentrations"):
        fitter.fit_steady_state_two_site(fit_sigma=True)
    assert len(fitter.assoc_lst) == 4


def test_direct_exclusions_cannot_remove_an_entire_group():
    _, fitter = series([0.1, 0.3, 1, 3], [0, 0, 0, 1])
    fitter.steady_state_excluded = [4]
    with pytest.raises(ValueError, match="no retained curves in an Smax group"):
        fitter.fit_steady_state_one_site()


def test_classification_rejects_unknown_steady_state_model():
    analyzer, _ = series([0.1, 0.3, 1])
    with pytest.raises(ValueError, match="Unknown steady-state fitting model"):
        analyzer.classify_fittings(steady_state_model="unknown")


def test_complex_kinetics_can_start_without_a_steady_state_kd():
    groups = [0, 1, 2, 3]
    heterogeneous, _ = _create_heterogeneous_ligand_kinetic_fitter(smax_id=groups, set_kd_ss=False)
    heterogeneous.fit_two_site_heterogeneous_ligand_assoc_and_disso(Kd1_values=[0.1], Kd2_values=[5.0])
    np.testing.assert_allclose(heterogeneous.params[:4], [0.1, 0.03, 5.0, 0.2], rtol=0.01)

    bivalent = bivalent_fitter(smax_id=groups, steady_state=False)
    bivalent.fit_bivalent_analyte_assoc_and_disso(**COARSE_GRID)
    np.testing.assert_allclose(bivalent.params[:4], [2, 0.05, 0.002, 0.01], rtol=0.01)
    for fitter in (heterogeneous, bivalent):
        assert fitter.Kd_ss is None and fitter.fit_params_ss is None
        assert set(fitter.fit_results) == {fitter.active_fit_result}


@pytest.mark.parametrize("scale", [1e-9, 1.0, 1e6])
def test_dose_roundoff_does_not_identify_steady_state_kd(scale):
    doses = np.array([0.3, 0.1 + 0.2, 0.3]) * scale
    signals = np.full(3, 3.75)
    with pytest.raises(ValueError, match="distinct positive concentrations"):
        fit_steady_state_one_site([signals], [doses], [scale, 10], [0.01 * scale, 1], [100 * scale, 100])

    # The same measurements can still determine amplitude at a fixed Kd.
    fit, _, predictions = fit_steady_state_one_site(
        [signals], [doses], [8], [1], [100], fixed_Kd=True, Kd_value=0.5 * scale,
    )
    np.testing.assert_allclose(fit, [10])
    np.testing.assert_allclose(predictions[0], signals)


@pytest.mark.parametrize("model, fit_sigma, doses, groups", [
    ("two_to_one", False, [0.1, 0.3, 0.1 + 0.2], [0, 0, 0]),
    ("two_to_one", True, [0.1, 0.3, 0.1 + 0.2, 1.0], [0, 0, 0, 0]),
    ("heterogeneous_ligand", False, [0.1, 0.3, 1.0, 0.1, 0.1 + 0.2, 1.0], [0, 0, 0, 1, 1, 1]),
])
def test_roundoff_does_not_add_an_independent_dose_comparison(model, fit_sigma, doses, groups):
    analyzer, fitter = series(doses, groups)
    result = analyzer.classify_fittings(steady_state_model=model, fit_sigma=fit_sigma)["sample"]
    assert result["flags"][0] == "steady_state_blocked"
    with pytest.warns(UserWarning, match="steady-state fit failed.*distinct positive concentrations"):
        analyzer.submit_steady_state_fitting(model, fit_sigma=fit_sigma, force=True)
    assert fitter.fit_params_ss is None and not fitter.fit_results


def test_dose_tolerance_counts_real_differences_without_rounding_the_model_inputs():
    doses = np.array([0.3, 0.1 + 0.2, 0.3000001, 1.0])
    original = doses.copy()
    signals = 10 * doses / (0.5 + doses)
    fit, _, predictions = fit_steady_state_one_site(
        [signals], [doses], [0.5, 10], [0.01, 1], [100, 100],
    )
    np.testing.assert_array_equal(doses, original)
    np.testing.assert_allclose(predictions[0], signals)
    np.testing.assert_allclose(fit, [0.5, 10])
