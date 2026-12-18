"""Association-only fits with an SCK acquisition clock and no cycle IDs."""

import numpy as np
import pytest

from pykingenie import KineticsAnalyzer, KineticsFitter

from .test_association_identifiability import KD, KOFF, SMAX, series


def test_association_uses_the_same_timing_as_joint_fit_without_cycle_ids():
    doses = [0.01, 0.03, 0.1, 0.3, 1.0]
    data = series(doses, linked=True, gap=24.0)
    fitter = KineticsFitter(data.time_assoc_lst, data.assoc_lst, doses,
                            data.time_disso_lst, data.disso_lst, is_single_cycle=True)
    analyzer = KineticsAnalyzer()
    analyzer.add_fitting(fitter, "sample")
    assert analyzer.submit_kinetics_fitting(shared_smax=True) == ([fitter], [])
    joint = fitter.params.copy()

    assert analyzer.submit_kinetics_fitting(
        fitting_region="association", shared_smax=True) == ([fitter], [])
    np.testing.assert_allclose(fitter.params, [KD, KOFF, SMAX])
    np.testing.assert_allclose(fitter.params, joint)
    assert fitter.signal_assoc_fit[1][0] == pytest.approx(data.disso_lst[0][-1])
    assert fitter.signal_disso_fit is None


@pytest.mark.parametrize("shared", [True, False])
def test_repeated_dose_can_use_timed_washes_in_association_loo(shared):
    fitter = series([0.5] * 3, linked=True, gap=6.0)
    fitter.cycle_id = None
    fitter.fit_one_site_association(shared_smax=shared, calc_loo=True)
    np.testing.assert_allclose(fitter.params[:2], [KD, KOFF])
    # The recorded clock can carry binding across a hidden injection.
    # A local capacity for that injection leaves the decay unresolved.
    count = 3 if shared else 2
    np.testing.assert_allclose(fitter.Kd_loo, [KD] * count)
    np.testing.assert_allclose(fitter.k_off_loo, [KOFF] * count)


def test_timing_and_explicit_ids_give_same_association_profiles_and_refits():
    data = series([0.1, 0.3, 0.6, 1.2], linked=True, gap=12.0)
    rng = np.random.default_rng(88)
    signals = [y + rng.normal(0.0, 0.01, y.size) for y in data.assoc_lst]
    results = []
    for ids in (data.cycle_id, None):
        fitter = KineticsFitter(data.time_assoc_lst, signals, data.lig_conc_lst,
                                data.time_disso_lst, data.disso_lst, is_single_cycle=True,
                                cycle_id=ids, trim_time=1.0)
        fitter.fit_one_site_association(calc_loo=True)
        fitter.calculate_ci95()
        limits = fitter.fit_params_kinetics_ci95.iloc[:, 1:].to_numpy()
        assert np.isfinite(limits).all()
        assert len(fitter.Kd_loo) == len(signals)
        results.append(np.r_[limits.ravel(), fitter.Kd_loo, fitter.k_off_loo])
    np.testing.assert_allclose(*results)


@pytest.mark.parametrize("timeline", ["independent", "none", "empty"])
def test_independent_injections_keep_empty_starts(timeline):
    data = series([0.1, 0.3, 0.6, 1.2])
    times = {"independent": data.time_disso_lst, "none": None, "empty": [np.array([])] * 4}
    fitter = KineticsFitter(data.time_assoc_lst, data.assoc_lst, data.lig_conc_lst,
                            times[timeline], is_single_cycle=timeline != "independent")
    fitter.fit_one_site_association(calc_loo=True)
    np.testing.assert_allclose(fitter.params, [KD, KOFF, SMAX])
    np.testing.assert_allclose(fitter.Kd_loo, [KD] * 4)
    np.testing.assert_allclose(fitter.k_off_loo, [KOFF] * 4)


def test_missing_dissociation_timestamps_break_only_the_affected_link():
    fitter = series([0.1, 0.3, 0.6, 1.2], linked=True)
    fitter.cycle_id = None
    # The third start must be estimated from its association, and the
    # remaining observed washes can still propagate the bound response.
    for i in (1, 3):
        fitter.time_disso_lst[i] = fitter.disso_lst[i] = np.array([])
    fitter.fit_one_site_association(calc_loo=True)
    np.testing.assert_allclose(fitter.params, [KD, KOFF, SMAX])
    np.testing.assert_allclose(fitter.Kd_loo, [KD] * 4)
    np.testing.assert_allclose(fitter.k_off_loo, [KOFF] * 4)
