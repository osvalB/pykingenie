# This file contains AI-generated code.
"""Surface QC settings use the same values in diagnostics and fitting decisions."""

from dataclasses import FrozenInstanceError
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from pykingenie import KineticsAnalyzer, KineticsFitter, PostFitQCConfig, PreFitQCConfig


TIME = np.arange(101.0)
ASSOCIATION = 100 * np.minimum(TIME / 10, 1)


def surface_fit(associations, dissociations=None, *, single_cycle=False, baselines=None):
    n = len(associations)
    starts = [225 * i if single_cycle else 0 for i in range(n)]
    return KineticsFitter(
        [TIME + start for start in starts], associations, [float(i + 1) for i in range(n)],
        [TIME + start + 101 for start in starts] if dissociations is not None else None,
        dissociations, is_single_cycle=single_cycle, dissociation_baselines=baselines,
    )


def with_fit(fit, **options):
    analyzer = KineticsAnalyzer(**options)
    analyzer.add_fitting(fit, 'sample')
    return analyzer


def test_settings_can_be_reused_updated_and_restored():
    pre = PreFitQCConfig(fast_association_min_points=4)
    post = PostFitQCConfig(rmse_warn_threshold_percent=6)
    analyzer = KineticsAnalyzer(prefit_qc=pre, postfit_qc=post)
    independent = KineticsAnalyzer(prefit_qc=pre, postfit_qc=post)
    assert analyzer.prefit_qc is pre and analyzer.postfit_qc is post

    new = analyzer.set_prefit_qc(below_baseline_window=[0.5, 0.8])
    assert new is analyzer.prefit_qc
    assert new.fast_association_min_points == 4
    assert new.below_baseline_window == (0.5, 0.8)
    assert independent.prefit_qc is pre
    assert pre.below_baseline_window == (0.75, 0.95)

    assert analyzer.set_postfit_qc(post, rmse_min_response=1).rmse_warn_threshold_percent == 6
    assert analyzer.postfit_qc.rmse_min_response == 1
    assert independent.postfit_qc is post
    with pytest.raises(FrozenInstanceError):
        pre.fast_association_min_points = 2
    with pytest.raises(ValueError, match='rmse_fail_threshold_percent'):
        analyzer.set_postfit_qc(rmse_fail_threshold_percent=5)
    with pytest.raises(TypeError, match='PreFitQCConfig'):
        analyzer.set_prefit_qc(post)
    with pytest.raises(TypeError, match='PostFitQCConfig'):
        KineticsAnalyzer(postfit_qc=pre)
    with pytest.raises(TypeError, match='unknown_setting'):
        analyzer.set_prefit_qc(unknown_setting=1)
    assert analyzer.prefit_qc is new
    assert analyzer.postfit_qc.rmse_fail_threshold_percent == 10
    assert analyzer.set_prefit_qc(PreFitQCConfig()) == PreFitQCConfig()
    assert analyzer.set_postfit_qc(PostFitQCConfig()) == PostFitQCConfig()


def test_analyzers_created_before_configs_use_defaults():
    analyzer = KineticsAnalyzer.__new__(KineticsAnalyzer)
    assert analyzer.prefit_qc == PreFitQCConfig()
    assert analyzer.postfit_qc == PostFitQCConfig()
    assert analyzer.set_prefit_qc(dose_order_response_tolerance=0).dose_order_response_tolerance == 0
    assert KineticsAnalyzer().prefit_qc == PreFitQCConfig()


@pytest.mark.parametrize(('kind', 'field', 'value'), [
    (PreFitQCConfig, 'association_min_signal_to_noise', np.inf),
    (PreFitQCConfig, 'association_min_points', 0),
    (PreFitQCConfig, 'fast_association_min_points', 0),
    (PreFitQCConfig, 'fast_dissociation_min_points', 5.5),
    (PreFitQCConfig, 'equilibrium_max_slope', True),
    (PreFitQCConfig, 'dose_order_min_concentration_ratio', 1),
    (PreFitQCConfig, 'dose_order_window_fraction', 0),
    (PreFitQCConfig, 'dose_order_loss_fraction', 0),
    (PreFitQCConfig, 'dose_order_loss_fraction', 1.01),
    (PreFitQCConfig, 'dose_order_loss_fraction', np.nan),
    (PreFitQCConfig, 'dose_order_loss_fraction', True),
    (PreFitQCConfig, 'dose_order_response_tolerance', 1.2),
    (PreFitQCConfig, 'dose_order_response_tolerance', 0.30),
    (PreFitQCConfig, 'dose_order_fail_threshold', 0.12),
    (PreFitQCConfig, 'dose_order_fail_threshold', 0.1),
    (PreFitQCConfig, 'dose_order_fail_threshold', 1.01),
    (PreFitQCConfig, 'dose_order_fail_threshold', np.nan),
    (PreFitQCConfig, 'dose_order_fail_threshold', True),
    (PreFitQCConfig, 'below_baseline_window', 0.9),
    (PreFitQCConfig, 'below_baseline_window', (0.9,)),
    (PreFitQCConfig, 'below_baseline_window', (-0.1, 0.4)),
    (PreFitQCConfig, 'below_baseline_window', (0.9, 0.8)),
    (PreFitQCConfig, 'weak_association_noise_lag_seconds', 0),
    (PreFitQCConfig, 'rising_dissociation_early_window', (0.6, 0.8)),
    (PostFitQCConfig, 'rmse_warn_threshold_percent', '5.0'),
    (PostFitQCConfig, 'rmse_fail_threshold_percent', 4),
    (PostFitQCConfig, 'rmse_min_flagged_curve_fraction', 0),
    (PostFitQCConfig, 'dissociation_fraction_threshold', 1),
    (PostFitQCConfig, 'signal_ratio_warn_threshold_percent', -1),
    (PostFitQCConfig, 'signal_ratio_warn_threshold_percent', np.nan),
])
def test_config_rejects_invalid_values(kind, field, value):
    with pytest.raises(ValueError, match=field):
        kind(**{field: value})


@pytest.mark.parametrize('single_cycle', [False, True])
def test_configured_fast_association_controls_kinetic_submission(single_cycle, monkeypatch):
    fit = surface_fit([ASSOCIATION], [np.linspace(100, 70, len(TIME))], single_cycle=single_cycle)
    analyzer = with_fit(fit)
    assert analyzer.classify_fittings()['sample']['flags'][1] == 'kinetics_possible'

    model = Mock()
    monkeypatch.setattr(fit, 'fit_one_site_assoc_and_disso', model)
    monkeypatch.setattr(fit, 'create_fitting_bounds_table', Mock())
    analyzer.set_prefit_qc(fast_association_min_points=7)
    with pytest.warns(UserWarning, match='association is too fast'):
        assert analyzer.submit_kinetics_fitting(compute_k_obs=False) == ([], [fit])
    model.assert_not_called()
    assert analyzer.submit_kinetics_fitting(force=True, compute_k_obs=False) == ([fit], [])
    model.reset_mock()
    analyzer.set_prefit_qc(fast_association_exception_loss_fraction=0.25)
    assert analyzer.submit_kinetics_fitting(compute_k_obs=False) == ([fit], [])
    model.assert_called_once()


def test_configured_equilibrium_and_saturation_control_steady_state(monkeypatch):
    fit = surface_fit([0.3 * ASSOCIATION, 0.6 * ASSOCIATION, TIME])
    analyzer = with_fit(fit, prefit_qc=PreFitQCConfig(steady_state_min_concentrations=2))
    assert analyzer.classify_fittings()['sample']['excluded_curves'] == [3]
    model = Mock()
    monkeypatch.setattr(fit, 'fit_steady_state_one_site', model)
    monkeypatch.setattr(fit, 'create_fitting_bounds_table', Mock())
    with pytest.warns(UserWarning, match='curves left out'):
        analyzer.submit_steady_state_fitting()
    model.assert_called_once()
    assert fit.steady_state_excluded == [3]

    analyzer.set_prefit_qc(steady_state_saturation_ratio=0.5)
    result = analyzer.classify_fittings()['sample']
    assert result['flags'][0] == 'steady_state_blocked'
    assert result['saturation']['Flag'].tolist() == ['saturated']
    analyzer.set_prefit_qc(equilibrium_max_slope=1.1)
    assert analyzer.classify_fittings()['sample']['flags'][0] == 'steady_state_possible'


def test_fast_decay_uses_configured_cutoffs_and_one_call_overrides():
    fit = surface_fit([ASSOCIATION], [100 * np.exp(-TIME / 14)])
    analyzer = with_fit(fit, prefit_qc=PreFitQCConfig(fast_dissociation_min_points=16))
    assert analyzer.check_fast_decay()['sample']['flag'] == 'warn'
    assert analyzer.check_fast_decay(min_points=5)['sample']['flag'] == 'pass'
    assert analyzer.classify_fittings()['sample']['reasons']['kinetics'] == 'the dissociation is too fast'
    analyzer.set_prefit_qc(fast_dissociation_min_signal_to_noise=1e8)
    assert analyzer.check_fast_decay()['sample']['flag'] == 'not_evaluated'
    assert analyzer.check_fast_decay(min_signal_to_noise=30)['sample']['flag'] == 'warn'


def test_configured_dose_order_uses_mck_comparison_window_and_tolerance():
    fit = surface_fit([ASSOCIATION, 1.1 * ASSOCIATION], [np.full_like(TIME, 100), np.full_like(TIME, 90)])
    analyzer = with_fit(fit)
    assert analyzer.check_dose_order_inversion()['sample']['flag'] == 'pass'
    analyzer.set_prefit_qc(dose_order_response_tolerance=0.05, dose_order_window_fraction=0.25)
    check = analyzer.check_dose_order_inversion()['sample']
    assert check['flag'] == 'warn' and check['window_end_seconds'] == 25
    assert analyzer.classify_fittings()['sample']['dose_order_inversion'] == check
    analyzer.set_prefit_qc(dose_order_min_concentration_ratio=3)
    assert analyzer.check_dose_order_inversion()['sample']['flag'] == 'not_evaluated'
    analyzer.set_prefit_qc(dose_order_min_concentration_ratio=2)
    fit.is_single_cycle = True
    assert analyzer.check_dose_order_inversion()['sample']['flag'] == 'not_evaluated'


def test_configured_dose_order_thresholds_control_kinetic_submission(monkeypatch):
    """A 20% deficit can warn, fail or pass without changing the input curves."""
    fit = surface_fit([ASSOCIATION, 1.1 * ASSOCIATION], [np.full_like(TIME, 100), np.full_like(TIME, 80)])
    analyzer = with_fit(fit, postfit_qc=False)
    model = Mock()
    monkeypatch.setattr(fit, 'fit_one_site_assoc_and_disso', model)
    monkeypatch.setattr(fit, 'create_fitting_bounds_table', Mock())
    assert analyzer.prefit_qc.dose_order_response_tolerance == 0.12
    assert analyzer.prefit_qc.dose_order_fail_threshold == 0.30
    assert analyzer.check_dose_order_inversion()['sample']['flag'] == 'warn'
    assert analyzer.submit_kinetics_fitting(compute_k_obs=False) == ([fit], [])
    model.assert_called_once()

    analyzer.set_prefit_qc(dose_order_fail_threshold=0.20)
    row = analyzer.get_surface_qc(stage='prefit')['sample']
    assert row['submission']['prefit']['dose_order_inversion']['flag'] == 'warn'
    assert row['prefit']['dose_order_inversion']['flag'] == 'fail'
    with pytest.warns(UserWarning, match='lower early dissociation response'):
        assert analyzer.submit_kinetics_fitting(compute_k_obs=False) == ([], [fit])
    model.assert_called_once()
    assert analyzer.get_surface_submissions()['sample']['prefit']['dose_order_inversion']['flag'] == 'fail'

    analyzer.set_prefit_qc(dose_order_response_tolerance=0.20, dose_order_fail_threshold=0.40)
    assert analyzer.check_dose_order_inversion()['sample']['flag'] == 'pass'
    assert analyzer.classify_fittings()['sample']['flags'][1] == 'kinetics_possible'


def test_configured_dose_order_loss_controls_the_window_and_fitting_decision():
    """The high dose falls from a median of 98 to 2, crossing 70% loss at sample 70."""
    fit = surface_fit([ASSOCIATION, 1.1 * ASSOCIATION], [np.full_like(TIME, 85), 100 - TIME])
    analyzer = with_fit(fit)
    assert analyzer.prefit_qc.dose_order_loss_fraction == 0.7
    check = analyzer.check_dose_order_inversion()['sample']
    assert check['window_end_seconds'] == 69
    assert check['flag'] == 'warn'
    assert analyzer.classify_fittings()['sample']['flags'][1] == 'kinetics_possible'

    analyzer.set_prefit_qc(dose_order_loss_fraction=0.4)
    result = analyzer.classify_fittings()['sample']
    assert result['dose_order_inversion']['window_end_seconds'] == 40
    assert result['dose_order_inversion']['flag'] == 'pass'
    assert result['flags'][1] == 'kinetics_possible'

    analyzer.set_prefit_qc(dose_order_loss_fraction=1)
    result = analyzer.classify_fittings()['sample']
    assert result['dose_order_inversion']['window_end_seconds'] == 97
    assert result['dose_order_inversion']['flag'] == 'fail'
    assert result['flags'][1] == 'kinetics_blocked'


def test_configured_rising_and_below_baseline_rules():
    rising = surface_fit([ASSOCIATION], [100 + 0.2 * TIME])
    late = np.interp(TIME, (0, 60, 100), (100, -15, -15))
    low = surface_fit([ASSOCIATION], [late], baselines=[(0, True)])
    analyzer = KineticsAnalyzer()
    analyzer.add_fitting(rising, 'rising')
    analyzer.add_fitting(low, 'low')
    prefit = analyzer.classify_fittings()
    assert prefit['rising']['reasons']['kinetics'] == 'the signal rises during dissociation'
    assert prefit['low']['curves']['Below-baseline flag'].tolist() == ['fail']
    analyzer.set_prefit_qc(rising_dissociation_late_window=(0.30, 0.45), below_baseline_response_fraction=0.2)
    prefit = analyzer.classify_fittings()
    assert all(result['flags'][1] == 'kinetics_possible' for result in prefit.values())
    assert prefit['low']['curves']['Below-baseline flag'].tolist() == ['pass']


def test_association_noise_cutoffs_are_independent():
    response = ASSOCIATION + 0.1 * np.sin(TIME)
    analyzer = with_fit(surface_fit([response]))
    analyzer.set_prefit_qc(weak_association_min_signal_to_noise=10000)
    assert analyzer.classify_fittings()['sample']['reasons']['kinetics'] == (
        'the highest concentration has an association rise below 10000 times the noise'
    )
    analyzer.set_prefit_qc(weak_association_min_signal_to_noise=25, association_min_signal_to_noise=1e6)
    assert analyzer.classify_fittings()['sample']['flags'] == ['steady_state_blocked', 'kinetics_blocked']


def fitted_example(errors, *, single_cycle=False, kd=5, signal_ratio=None):
    disso = np.linspace(100, 90, len(TIME))
    fit = surface_fit([ASSOCIATION] * len(errors), [disso] * len(errors), single_cycle=single_cycle)
    fit.signal_assoc_fit = [ASSOCIATION - err for err in errors]
    fit.signal_disso_fit = [disso] * len(errors)
    bounds = [('Kd', kd, 1, 100)]
    if signal_ratio is not None:
        bounds.append(('Signal ratio (AL/ALint)', signal_ratio, 0.1, 10))
    fit.fit_params_kinetics_bounds = pd.DataFrame(
        bounds, columns=['Parameter', 'Value', 'Lower bound', 'Upper bound'],
    )
    return fit


@pytest.mark.parametrize('single_cycle', [False, True])
def test_configured_rmse_thresholds_and_scored_curve_fraction(single_cycle):
    analyzer = with_fit(fitted_example([12, 0, 0], single_cycle=single_cycle))
    assert analyzer.classify_kinetics_fits()['sample']['flag'] == 'pass'
    analyzer.set_postfit_qc(rmse_min_flagged_curve_fraction=1/3, rmse_fail_threshold_percent=11)
    assert analyzer.classify_kinetics_fits()['sample']['flag'] == 'fail'
    assert 'above 11%' in analyzer.classify_kinetics_fits()['sample']['reasons'][0]
    assert analyzer.check_kinetics_fit_rmse(fail_threshold_percent=None)['sample']['flag'] == 'warn'
    assert analyzer.check_kinetics_fit_rmse()['sample']['flag'] == 'fail'

    analyzer.set_postfit_qc(rmse_warn_threshold_percent=7, rmse_fail_threshold_percent=None)
    assert analyzer.classify_kinetics_fits()['sample']['reasons'] == [
        'fit error of at least 7% in at least 33.3333% of the curves',
    ]
    analyzer.set_postfit_qc(rmse_min_response=100)
    assert analyzer.classify_kinetics_fits()['sample']['reasons'] == ['the fit error could not be evaluated']


def test_configured_bounds_and_dissociation_fraction_change_postfit_verdict():
    analyzer = with_fit(fitted_example([0], kd=1.02))
    assert analyzer.classify_kinetics_fits()['sample']['flag'] == 'pass'
    analyzer.set_postfit_qc(bounds_relative_tolerance=0.03)
    assert analyzer.classify_kinetics_fits()['sample']['flag'] == 'fail'
    assert analyzer.check_parameter_bounds(threshold=0.01)['sample']['flag'] == 'pass'
    analyzer.set_postfit_qc(dissociation_fraction_threshold=0.2)
    assert analyzer.classify_kinetics_fits()['sample']['flag'] == 'warn'
    assert analyzer.check_dissociation_fraction(threshold=0.05)['sample']['flag'] == 'pass'


@pytest.mark.parametrize('ratio, expected', [
    (0.79, 'warn'), (0.8, 'pass'), (1.0, 'pass'), (1.2, 'pass'), (1.21, 'warn'),
])
def test_induced_fit_signal_ratio_warning(ratio, expected):
    analyzer = with_fit(fitted_example([0], signal_ratio=ratio))
    verdict = analyzer.classify_kinetics_fits()['sample']
    assert verdict['flag'] == expected
    if expected == 'warn':
        assert 'signal ratio' in verdict['reasons'][0]
        assert '20%' in verdict['reasons'][0]
        assert str(ratio) in verdict['reasons'][0]


@pytest.mark.parametrize('threshold, lower, upper', [(17.1, 0.829, 1.171), (17.4, 0.826, 1.174)])
def test_signal_ratio_warns_only_beyond_decimal_endpoints(threshold, lower, upper):
    config = PostFitQCConfig(signal_ratio_warn_threshold_percent=threshold)
    for ratio, expected in [(lower, 'pass'), (upper, 'pass'),
                            (np.nextafter(lower, -np.inf), 'warn'),
                            (np.nextafter(upper, np.inf), 'warn')]:
        analyzer = with_fit(fitted_example([0], signal_ratio=ratio), postfit_qc=config)
        assert analyzer.classify_kinetics_fits()['sample']['flag'] == expected


@pytest.mark.parametrize('ratio, threshold', [(1.1, 10), (0.82, 18)])
def test_signal_ratio_custom_threshold_and_failure_priority(ratio, threshold):
    fit = fitted_example([0], kd=1, signal_ratio=ratio)
    analyzer = with_fit(fit, postfit_qc=PostFitQCConfig(signal_ratio_warn_threshold_percent=threshold))
    assert analyzer.classify_kinetics_fits()['sample']['reasons'] == ['at a fitting bound: Kd']
    analyzer.set_postfit_qc(signal_ratio_warn_threshold_percent=9)
    verdict = analyzer.classify_kinetics_fits()['sample']
    assert verdict['flag'] == 'fail'
    assert verdict['reasons'][0] == 'at a fitting bound: Kd'
    assert '9%' in verdict['reasons'][1]


def test_fast_decay_loss_and_slow_phase_requirements_can_be_changed():
    short_loss = 100 - 35 * (-np.expm1(-TIME / 2))
    biphasic = 70 * np.exp(-TIME) + 30 * np.exp(-TIME / 40)
    analyzer = KineticsAnalyzer()
    analyzer.add_fitting(surface_fit([ASSOCIATION], [short_loss]), 'short_loss')
    analyzer.add_fitting(surface_fit([ASSOCIATION], [biphasic]), 'biphasic')
    assert [r['flag'] for r in analyzer.check_fast_decay().values()] == ['pass', 'pass']
    analyzer.set_prefit_qc(fast_dissociation_min_loss_fraction=0.3)
    assert [r['flag'] for r in analyzer.check_fast_decay().values()] == ['warn', 'pass']
    analyzer.set_prefit_qc(fast_dissociation_slow_phase_loss_fraction=0.25)
    assert [r['flag'] for r in analyzer.check_fast_decay().values()] == ['warn', 'warn']


def test_weak_association_uses_configured_noise_lag():
    time = np.arange(600) * 0.2
    response = 0.2 * (-np.expm1(-time / 15)) + 0.012 * np.sin(2 * np.pi * time / 4)
    fit = KineticsFitter([time], [response], [1.0])
    analyzer = with_fit(fit)
    assert 'association rise' in analyzer.classify_fittings()['sample']['reasons']['kinetics']
    analyzer.set_prefit_qc(weak_association_noise_lag_seconds=4)
    assert analyzer.classify_fittings()['sample']['flags'][1] == 'kinetics_possible'


def test_configured_rmse_noise_cutoff_can_be_overridden_for_a_diagnostic():
    fit = fitted_example([np.sin(TIME)])
    fit.signal_disso_fit = None
    analyzer = with_fit(fit, postfit_qc=PostFitQCConfig(rmse_min_signal_to_noise=1000))
    assert analyzer.classify_kinetics_fits()['sample']['reasons'] == ['the fit error could not be evaluated']
    assert analyzer.check_kinetics_fit_rmse(min_signal_to_noise=0)['sample']['flag'] == 'pass'
    assert analyzer.postfit_qc.rmse_min_signal_to_noise == 1000


def simulated_submission(fit, monkeypatch):
    """Let the submitter evaluate the fit's supplied predictions and bounds."""
    model = Mock()
    monkeypatch.setattr(fit, 'fit_one_site_assoc_and_disso', model)
    monkeypatch.setattr(fit, 'create_fitting_bounds_table', Mock())
    return model


@pytest.mark.parametrize('single_cycle', [False, True])
def test_postfit_qc_runs_by_default_and_keeps_converged_failures(single_cycle, monkeypatch):
    fit = fitted_example([12], single_cycle=single_cycle)
    analyzer = with_fit(fit)
    model = simulated_submission(fit, monkeypatch)
    assert analyzer.postfit_qc_results == {}

    assert analyzer.submit_kinetics_fitting(compute_k_obs=False) == ([fit], [])
    assert analyzer.postfit_qc_results == {
        'sample': {'flag': 'fail', 'reasons': ['fit error above 10% in at least half of the curves']},
    }
    assert analyzer.classify_kinetics_fits() == analyzer.postfit_qc_results

    model.side_effect = RuntimeError('optimizer stopped')
    assert analyzer.submit_kinetics_fitting(compute_k_obs=False) == ([], [fit])
    assert analyzer.postfit_qc_results == {}


@pytest.mark.parametrize('model', [
    'one_to_one_mtl', 'one_to_one_if', 'two_to_one', 'two_to_one_heterogeneous_ligand',
    'heterogeneous_ligand', 'bivalent_analyte',
])
@pytest.mark.parametrize('region', ['association', 'dissociation'])
def test_joint_only_models_reject_phase_only_requests(model, region):
    analyzer = KineticsAnalyzer()
    with pytest.raises(ValueError, match="Choose from association_dissociation") as error:
        analyzer.submit_kinetics_fitting(fitting_model=model, fitting_region=region)
    assert repr(model) in str(error.value)
    assert repr(region) in str(error.value)


def test_unknown_region_lists_all_standard_one_site_options():
    analyzer = KineticsAnalyzer()
    with pytest.raises(ValueError, match=(
        "Unsupported fitting region 'association_dissocation' for model 'one_to_one'. "
        "Choose from association_dissociation, association, dissociation"
    )):
        analyzer.submit_kinetics_fitting(fitting_region='association_dissocation')


@pytest.mark.parametrize('force', [False, True])
def test_invalid_region_preserves_previous_fit_and_qc(force, monkeypatch):
    fit = fitted_example([0])
    analyzer = with_fit(fit)
    model = simulated_submission(fit, monkeypatch)
    assert analyzer.submit_kinetics_fitting(compute_k_obs=False) == ([fit], [])
    verdicts = analyzer.postfit_qc_results
    assert verdicts['sample']['flag'] == 'pass'
    bounds = fit.fit_params_kinetics_bounds
    predictions = fit.signal_assoc_fit
    fit.create_fitting_bounds_table.reset_mock()
    prefit = Mock()
    postfit = Mock()
    monkeypatch.setattr(analyzer, 'classify_fittings', prefit)
    monkeypatch.setattr(analyzer, 'classify_kinetics_fits', postfit)

    with pytest.raises(ValueError, match="Unsupported fitting region 'dissociation' for model 'bivalent_analyte'"):
        analyzer.submit_kinetics_fitting(fitting_model='bivalent_analyte', fitting_region='dissociation', force=force)

    assert analyzer.postfit_qc_results is verdicts
    assert fit.fit_params_kinetics_bounds is bounds
    assert fit.signal_assoc_fit is predictions
    model.assert_called_once()
    fit.create_fitting_bounds_table.assert_not_called()
    prefit.assert_not_called()
    postfit.assert_not_called()


def test_prefit_can_be_disabled_for_both_surface_submissions(monkeypatch):
    fit = fitted_example([0])
    fit.assoc_lst = [np.zeros_like(TIME)]
    analyzer = with_fit(fit, prefit_qc=False)
    assert analyzer.prefit_qc is False
    assert analyzer.classify_fittings() == {}
    assert 'sample' in analyzer.check_fast_decay()
    assert 'sample' in analyzer.check_dose_order_inversion()

    prefit = Mock(side_effect=AssertionError('pre-fit QC is disabled'))
    monkeypatch.setattr(analyzer, 'classify_fittings', prefit)
    steady_state = Mock()
    monkeypatch.setattr(fit, 'fit_steady_state_one_site', steady_state)
    model = simulated_submission(fit, monkeypatch)

    analyzer.submit_steady_state_fitting()
    assert analyzer.submit_kinetics_fitting(compute_k_obs=False) == ([fit], [])
    assert analyzer.postfit_qc_results['sample']['flag'] == 'warn'
    model.assert_called_once()
    steady_state.assert_called_once()
    prefit.assert_not_called()


def test_postfit_can_be_disabled_independently_of_prefit(monkeypatch):
    fit = fitted_example([12])
    analyzer = with_fit(fit, postfit_qc=False)
    assert analyzer.postfit_qc is False
    assert analyzer.classify_kinetics_fits() == {}
    assert analyzer.check_kinetics_fit_rmse()['sample']['flag'] == 'fail'
    assert analyzer.check_dissociation_fraction()['sample']['flag'] == 'pass'
    assert analyzer.check_parameter_bounds()['sample']['flag'] == 'pass'

    model = simulated_submission(fit, monkeypatch)
    postfit = Mock(side_effect=AssertionError('post-fit QC is disabled'))
    monkeypatch.setattr(analyzer, 'classify_kinetics_fits', postfit)
    assert analyzer.submit_kinetics_fitting(compute_k_obs=False) == ([fit], [])
    assert analyzer.postfit_qc_results == {}

    analyzer.set_prefit_qc(fast_association_min_points=7)
    with pytest.warns(UserWarning, match='association is too fast'):
        assert analyzer.submit_kinetics_fitting(compute_k_obs=False) == ([], [fit])
    model.assert_called_once()
    postfit.assert_not_called()


def test_prefit_force_still_runs_postfit_and_skips_previous_fits(monkeypatch):
    current = fitted_example([12])
    previous = fitted_example([0])
    analyzer = with_fit(current, prefit_qc=PreFitQCConfig(fast_association_min_points=7))
    analyzer.add_fitting(previous, 'previous')
    simulated_submission(current, monkeypatch)
    simulated_submission(previous, monkeypatch).side_effect = RuntimeError('optimizer stopped')

    assert analyzer.submit_kinetics_fitting(force=True, compute_k_obs=False) == ([current], [previous])
    assert set(analyzer.postfit_qc_results) == {'sample'}
    assert analyzer.postfit_qc_results['sample']['flag'] == 'fail'
    assert analyzer.classify_kinetics_fits(fitting_names=['previous']) == {}
    assert previous.create_export_df(type='fit').empty
    assert not current.create_export_df(type='fit').empty


def test_unexpected_kobs_error_keeps_successful_fit_and_postfit_qc(monkeypatch):
    fit = fitted_example([0])
    analyzer = with_fit(fit)
    simulated_submission(fit, monkeypatch)
    diagnostic = Mock(side_effect=RuntimeError("diagnostic unavailable"))
    monkeypatch.setattr(fit, "fit_single_exponentials", diagnostic)

    with pytest.warns(UserWarning, match="sample: k_obs could not be evaluated"):
        assert analyzer.submit_kinetics_fitting() == ([fit], [])

    diagnostic.assert_called_once()
    assert analyzer.postfit_qc_results["sample"] == {"flag": "pass", "reasons": []}


def test_unavailable_postfit_qc_warns_and_keeps_fits(monkeypatch):
    no_bounds = surface_fit([ASSOCIATION], [np.linspace(100, 85, len(TIME))])
    error = fitted_example([0])
    good = fitted_example([0])
    analyzer = with_fit(no_bounds)
    analyzer.add_fitting(error, 'error')
    analyzer.add_fitting(good, 'good')
    classify = analyzer.classify_kinetics_fits

    def evaluate(fitting_names):
        if fitting_names == ('error',):
            raise ValueError('bad prediction window')
        return classify(fitting_names=fitting_names)

    monkeypatch.setattr(analyzer, 'classify_kinetics_fits', evaluate)
    for fit in (no_bounds, error, good):
        simulated_submission(fit, monkeypatch)

    assert analyzer.submit_kinetics_fitting(compute_k_obs=False) == ([no_bounds, error, good], [])
    verdicts = analyzer.postfit_qc_results
    assert verdicts['sample'] == {
        'flag': 'warn', 'reasons': ['post-fit QC could not be evaluated without kinetic bounds'],
    }
    assert verdicts['error'] == {'flag': 'warn', 'reasons': ['post-fit QC could not be evaluated: bad prediction window']}
    assert verdicts['good'] == {'flag': 'pass', 'reasons': []}


def test_qc_setters_disable_reenable_and_clear_previous_verdicts(monkeypatch):
    fit = fitted_example([0])
    analyzer = with_fit(fit, prefit_qc=True, postfit_qc=True)
    simulated_submission(fit, monkeypatch)
    analyzer.submit_kinetics_fitting(compute_k_obs=False)
    assert analyzer.postfit_qc_results['sample']['flag'] == 'pass'
    assert analyzer.set_prefit_qc(False) is False
    assert analyzer.set_prefit_qc() is False
    assert analyzer.set_prefit_qc(fast_association_min_points=4).fast_association_min_points == 4
    assert analyzer.set_prefit_qc(True) == PreFitQCConfig()

    with pytest.raises(ValueError, match='False alone'):
        analyzer.set_postfit_qc(False, rmse_min_response=1)
    assert analyzer.postfit_qc_results
    assert analyzer.set_postfit_qc(False) is False
    assert analyzer.postfit_qc_results == {}
    assert analyzer.set_postfit_qc(True, rmse_min_response=1).rmse_min_response == 1
    analyzer.submit_kinetics_fitting(compute_k_obs=False)
    assert analyzer.postfit_qc_results
    analyzer.add_fitting(fit, 'sample')
    assert analyzer.postfit_qc_results == {}
    analyzer.submit_kinetics_fitting(compute_k_obs=False)
    analyzer.init_fittings()
    assert analyzer.postfit_qc_results == {}


@pytest.mark.parametrize('single_cycle', [False, True])
@pytest.mark.parametrize('missing', ['time', 'response', 'duplicate'])
def test_every_curve_needs_ten_valid_association_points(single_cycle, missing):
    fit = surface_fit([ASSOCIATION / 2, ASSOCIATION], single_cycle=single_cycle)
    fit.trim_time = 91
    analyzer = with_fit(fit)
    result = analyzer.classify_fittings()['sample']
    assert result['curves']['Valid association points'].tolist() == [10, 10]
    assert 'kinetics_possible' in result['flags']

    # A single lower-dose curve with nine usable times blocks the dataset.
    if missing == 'time':
        fit.time_assoc_lst[0][95] = np.nan
    elif missing == 'response':
        fit.assoc_lst[0][95] = np.inf
    else:
        fit.time_assoc_lst[0][95] = fit.time_assoc_lst[0][94]
    result = analyzer.classify_fittings()['sample']
    assert result['curves']['Valid association points'].tolist() == [9, 10]
    assert result['curves']['Untrimmed association points'].tolist() == [99, 100]
    steady = 'steady_state_blocked' if single_cycle else 'steady_state_possible'
    assert result['flags'] == [steady, 'kinetics_blocked']
    with pytest.warns(UserWarning, match='curve 1 has fewer than 10.*after trimming.*found 9'):
        analyzer.submit_kinetics_fitting()
    assert not fit.fit_results
    analyzer.set_prefit_qc(association_min_points=9)
    assert 'kinetics_possible' in analyzer.classify_fittings()['sample']['flags']


def test_replicate_with_only_nine_positive_times_blocks_both_fit_types():
    fit = surface_fit([ASSOCIATION.copy(), ASSOCIATION.copy()])
    fit.lig_conc_lst = [1., 1.]
    fit.assoc_lst[0][0] = np.nan
    fit.time_assoc_lst[1] = np.arange(10.)
    fit.assoc_lst[1] = fit.assoc_lst[1][:10]
    result = with_fit(fit).classify_fittings()['sample']
    assert result['curves']['Valid association points'].tolist() == [100, 9]
    assert result['curves']['Untrimmed association points'].tolist() == [100, 9]
    assert 'curve 2 has fewer than 10' in result['reasons']['steady_state']
    assert result['flags'] == ['steady_state_blocked', 'kinetics_blocked']


def test_repeated_timestamp_blocks_prefit_without_fitting_a_slope():
    fit = surface_fit([ASSOCIATION])
    fit.time_assoc_lst[0][:] = 0
    result = with_fit(fit).classify_fittings()['sample']
    assert result['curves']['Valid association points'].item() == 0
    assert result['flags'] == ['steady_state_blocked', 'kinetics_blocked']
