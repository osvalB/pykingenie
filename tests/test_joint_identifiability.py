"""Identifiability of joint 1:1 fits with little direct dissociation data."""

import numpy as np
import pytest

from pykingenie import KineticsAnalyzer
from pykingenie.utils.fitting_surface import fit_one_site_assoc_and_disso
from pykingenie.utils.signal_surface import one_site_association_analytical
from .test_association_identifiability import KD, KOFF, SMAX, series


def _keep_switch_only(fitter, trace=0):
    fitter.time_disso_lst[trace] = fitter.time_disso_lst[trace][:1]
    fitter.disso_lst[trace] = fitter.disso_lst[trace][:1]


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("trim", [0, 1])
def test_joint_fit_needs_rate_information_after_trimming(shared, trim):
    fitter = series([1.0], gap=0.5, trim_time=trim)
    if not trim:
        _keep_switch_only(fitter)
    analyzer = KineticsAnalyzer()
    analyzer.add_fitting(fitter, "sample")
    assert "kinetics_possible" in analyzer.classify_fittings()["sample"]["flags"]
    with pytest.warns(UserWarning, match="sample: .*dissociation.*switch"):
        assert analyzer.submit_kinetics_fitting(shared_smax=shared) == ([], [fitter])
    assert fitter.params is None and not fitter.fit_results
    assert fitter.k_obs == pytest.approx([KOFF * (1 + 1 / KD)])
    assert not analyzer.postfit_qc_results
    with pytest.raises(ValueError, match="two distinct positive concentrations"):
        fitter.fit_one_site_assoc_and_disso(shared_smax=shared, fixed_t0=False)


def test_joint_loo_requires_each_fold_to_resolve_both_rates():
    fitter = series([0.5, 2.0])
    _keep_switch_only(fitter, 1)
    fitter.fit_one_site_assoc_and_disso(shared_smax=False, calc_loo=True)
    np.testing.assert_allclose(fitter.params[:2], [KD, KOFF])
    np.testing.assert_allclose(fitter.Kd_loo, [KD])
    np.testing.assert_allclose(fitter.k_off_loo, [KOFF])
    assert fitter.df_fit_loo.isna().all(axis=None)


@pytest.mark.parametrize("shared", [False, True])
def test_joint_fit_with_trimmed_dissociations_can_use_two_doses_or_sck_carryover(shared):
    independent = series([0.5, 2.0], gap=0.5, trim_time=1)
    linked = series([1.0] * 3, linked=True, gap=0.5, trim_time=1)
    for fitter in (independent, linked):
        fitter.fit_one_site_assoc_and_disso(shared_smax=shared, calc_loo=True)
        np.testing.assert_allclose(fitter.params[:2], [KD, KOFF])
    assert independent.Kd_loo == []
    # The middle exposure can transmit decay across the two measured
    # associations when they share its capacity.
    count = 3 if shared else 2
    np.testing.assert_allclose(linked.Kd_loo, [KD] * count, rtol=1e-4)
    np.testing.assert_allclose(linked.k_off_loo, [KOFF] * count, rtol=1e-4)


def test_joint_fit_respects_restarted_sck_injection():
    fitter = series([1.0, 1.0], linked=True, gap=0.5, trim_time=1, initial_state_traces=(1,))
    with pytest.raises(ValueError, match="SCK carryover"):
        fitter.fit_one_site_assoc_and_disso()


def test_independent_blank_cannot_supply_dissociation_information():
    fitter = series([0.0, 1.0])
    _keep_switch_only(fitter, 1)
    with pytest.raises(ValueError, match="two distinct positive concentrations"):
        fitter.fit_one_site_assoc_and_disso()


def test_one_site_seed_is_internal_and_failed_public_refit_restores_model():
    fitter = series([1.0])
    _keep_switch_only(fitter)
    fitter.fit_two_site_assoc_and_disso()
    model = "two_site_association_and_dissociation"
    assert set(fitter.fit_results) == {model}
    previous = fitter.params.copy()
    with pytest.raises(ValueError, match="two distinct positive concentrations"):
        fitter.fit_one_site_assoc_and_disso()
    assert fitter.fit_model == fitter.active_fit_result == model
    np.testing.assert_array_equal(fitter.params, previous)
    assert set(fitter.fit_results) == {model}


@pytest.mark.parametrize("recorded", [False, True])
def test_one_retained_point_after_switch_can_resolve_rates(recorded):
    fitter = series([1.0], gap=10.0, trim_time=0 if recorded else 10.0)
    if recorded:
        fitter.phase_switches = ((60.0, 10.0),)
        fitter.time_disso_lst[0] = fitter.time_disso_lst[0][-1:]
        fitter.disso_lst[0] = fitter.disso_lst[0][-1:]
    fitter.fit_one_site_assoc_and_disso()
    np.testing.assert_allclose(fitter.params, [KD, KOFF, SMAX])


def test_switch_observation_can_complete_a_sparse_association():
    fitter = series([0.5, 2.0])
    for i in range(2):
        _keep_switch_only(fitter, i)
    # The second curve has one positive association time plus the measured switch.
    fitter.time_assoc_lst[1] = fitter.time_assoc_lst[1][:2]
    fitter.assoc_lst[1] = fitter.assoc_lst[1][:2]
    fitter.phase_switches = (None, (60.0, 0.0))
    fitter.fit_one_site_assoc_and_disso(shared_smax=False)
    np.testing.assert_allclose(fitter.params, [KD, KOFF, SMAX, SMAX], rtol=1e-5)


@pytest.mark.parametrize("fixed", ["Kd", "koff"])
def test_joint_fixed_rate_refits_do_not_require_two_doses(fixed):
    fitter = series([1.0])
    _keep_switch_only(fitter)
    options = {"fixed_Kd": True, "Kd_value": KD} if fixed == "Kd" else {
        "fixed_koff": True, "koff_value": KOFF}
    params, _, _, _ = fit_one_site_assoc_and_disso(
        fitter.assoc_lst, fitter.time_assoc_lst, fitter.lig_conc_lst,
        fitter.disso_lst, fitter.time_disso_lst, [0.1, 8.0], [1e-6, 1.0], [10.0, 100.0],
        **options)
    np.testing.assert_allclose(params, [KOFF if fixed == "Kd" else KD, SMAX])


@pytest.mark.parametrize("doses, groups, shared", [
    ([0.1, 0.3, 0.6, 1.2], [0, 0, 0, 0], False),
    ([0.1, 0.3], [0, 1], True),
    ([0.5, 0.5], [0, 0], True),
    ([0.5], [0], True),
])
def test_decay_alone_cannot_resolve_kd_per_independent_scale(doses, groups, shared):
    fitter = series(doses, smax_id=groups, gap=180, trim_time=61)
    analyzer = KineticsAnalyzer()
    analyzer.add_fitting(fitter, "sample")
    with pytest.warns(UserWarning, match="sample: .*Kd.*Smax"):
        assert analyzer.submit_kinetics_fitting(shared_smax=shared, force=True) == ([], [fitter])
    assert fitter.params is None and not fitter.fit_results
    fitter.fit_one_site_dissociation()
    assert fitter.k_off == pytest.approx(KOFF, rel=1e-4)


def test_joint_loo_checks_each_retained_scale_after_trimming():
    fitter = series([0.1, 0.3, 1.0], gap=180, trim_time=61)
    # Only the last trace retains association measurements.
    fitter.time_assoc_lst[2] *= 2
    fitter.time_disso_lst[2] += 60
    fitter.assoc_lst[2] = one_site_association_analytical(
        fitter.time_assoc_lst[2], 0., SMAX, KOFF, KD, fitter.lig_conc_lst[2])
    fitter.disso_lst[2] = fitter.assoc_lst[2][-1] * np.exp(-KOFF * (fitter.time_disso_lst[2] - 120))
    fitter.fit_one_site_assoc_and_disso(shared_smax=False, calc_loo=True)
    np.testing.assert_allclose(fitter.params[:2], [KD, KOFF], rtol=1e-4)
    np.testing.assert_allclose(fitter.Kd_loo, [KD, KD], rtol=1e-4)


def test_distinct_doses_with_shared_scale_can_resolve_kd_from_decay_amplitudes():
    fitter = series([0.1, 0.3, 1.0], gap=180, trim_time=61)
    fitter.fit_one_site_assoc_and_disso(shared_smax=True, calc_loo=True)
    np.testing.assert_allclose(fitter.params[:2], [KD, KOFF], rtol=1e-4)
    np.testing.assert_allclose(fitter.Kd_loo, [KD] * 3, rtol=1e-4)


def test_sck_carryover_with_shared_scale_keeps_repeated_endpoints_informative():
    fitter = series([0.3] * 3, gap=90, trim_time=61, linked=True)
    fitter.fit_one_site_assoc_and_disso(shared_smax=True)
    np.testing.assert_allclose(fitter.params, [KD, KOFF, SMAX], rtol=1e-4)


@pytest.mark.parametrize("noise", [0., .01])
def test_two_endpoint_conditions_cannot_constrain_both_rates_and_amplitude(noise):
    """Duplicate doses add precision, but no independent decay measurement."""
    fitter = series([.1, .1, 1., 1.], gap=61, trim_time=61)
    rng = np.random.default_rng(42)
    for signal in fitter.disso_lst:
        signal += rng.normal(0., noise, size=signal.size)
    with pytest.raises(ValueError, match="both Kd and k_off"):
        fitter.fit_one_site_assoc_and_disso(shared_smax=True)


def test_free_start_time_requires_more_than_two_wash_amplitudes():
    """A long wash estimates k_off but cannot fix the start of association."""
    fitter = series([.1, 1.], gap=180, trim_time=61)
    with pytest.raises(ValueError, match="start times"):
        fitter.fit_one_site_assoc_and_disso(shared_smax=True, fixed_t0=False)
    fitter.fit_one_site_assoc_and_disso(shared_smax=True)
    np.testing.assert_allclose(fitter.params, [KD, KOFF, SMAX], rtol=1e-4)


def test_joint_rank_checked_again_after_each_omission():
    """Three doses support free t0 while each two-dose subset does not."""
    fitter = series([.1, .3, 1.], gap=180, trim_time=61)
    fitter.fit_one_site_assoc_and_disso(shared_smax=True, fixed_t0=False, calc_loo=True)
    assert fitter.params is not None
    assert fitter.Kd_loo == fitter.k_off_loo == []


def _onset_series(times, shift, doses=(1.,)):
    from pykingenie import KineticsFitter
    assoc, disso = [], []
    wash = np.linspace(0., 90., 31)
    for dose, t in zip(doses, times):
        elapsed = np.maximum(t - shift, 0.)
        y = SMAX * dose / (dose + KD) * (1 - np.exp(-KOFF * (1 + dose / KD) * elapsed))
        assoc.append(y)
        disso.append(y[-1] * np.exp(-KOFF * wash))
    return KineticsFitter(times, assoc, list(doses), [t[-1] + wash for t in times], disso)


@pytest.mark.parametrize("kd0", [.06, .6, 1., 6.])
def test_pre_onset_sample_does_not_identify_the_rates_at_the_fitted_delay(kd0):
    fit = _onset_series([np.array([0., .02, 10., 20.])], .20)
    fit.Kd_ss = kd0
    analyzer = KineticsAnalyzer()
    analyzer.add_fitting(fit, 'sample')
    with pytest.warns(UserWarning, match="both Kd and k_off"):
        result = analyzer.submit_kinetics_fitting(
            shared_smax=True, fixed_t0=False, compute_k_obs=False, force=True)
    assert result == ([], [fit])
    assert not fit.fit_results and fit.params is None and not analyzer.postfit_qc_results


@pytest.mark.parametrize("kd0", [.06, .6, 1., 6.])
def test_early_onset_can_make_first_observation_informative(kd0):
    fit = _onset_series([np.array([0., 30., 60.])], -.20)
    fit.Kd_ss = kd0
    fit.fit_one_site_assoc_and_disso(shared_smax=True, fixed_t0=False)
    np.testing.assert_allclose(fit.params, [KD, KOFF, -.2, SMAX], rtol=1e-5)


@pytest.mark.parametrize("shift", [0., .20])
@pytest.mark.parametrize("noise", [0., 1e-5])
def test_sparse_three_samples_cannot_resolve_nonnegative_start(shift, noise):
    fit = _onset_series([np.array([0., 30., 60.])], shift)
    rng = np.random.default_rng(14)
    for signal in fit.assoc_lst + fit.disso_lst:
        signal += rng.normal(0., noise, len(signal))
    with pytest.raises(ValueError, match="both Kd and k_off"):
        fit.fit_one_site_assoc_and_disso(shared_smax=True, fixed_t0=False)


def test_free_onset_is_rechecked_after_each_omission():
    fit = _onset_series([np.array([0., .02, 10., 20.]), np.linspace(0., 20., 81)],
                        .2, doses=(1., .3))
    fit.fit_one_site_assoc_and_disso(shared_smax=True, fixed_t0=False, calc_loo=True)
    np.testing.assert_allclose(fit.params, [KD, KOFF, .2, SMAX], rtol=1e-5)
    np.testing.assert_allclose(fit.Kd_loo, [KD], rtol=1e-5)
    assert fit.df_fit_loo.isna().all(axis=None)


def test_earlier_retry_recovers_supported_fit_after_a_degenerate_delay():
    fit = _onset_series([np.array([0., .02, 3., 6.])], 0.)
    fit.Kd_ss = .06
    fit.fit_one_site_assoc_and_disso(shared_smax=True, fixed_t0=False)
    np.testing.assert_allclose(fit.params, [KD, KOFF, 0., SMAX], atol=1e-6)
