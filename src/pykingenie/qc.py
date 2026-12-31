# This file contains AI-generated code.
"""Reusable settings for surface fitting quality control."""

from dataclasses import dataclass
from math import inf
from numbers import Integral, Real


def _validate_number(name, value, minimum=0, maximum=inf, *, include_minimum=True, include_maximum=True):
    """Validate a finite numerical QC setting against its limits.

    Parameters
    ----------
    name : str
        Field name used in validation errors.
    value : numbers.Real
        Number to validate.
    minimum, maximum : float, optional
        Allowed interval, from zero to infinity by default.
    include_minimum, include_maximum : bool, optional
        Whether each endpoint is included. Both default to True.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If the value is Boolean, nonnumeric, nonfinite, or outside the interval.
    """
    if isinstance(value, bool) or not isinstance(value, Real) or not -inf < value < inf:
        raise ValueError(f"{name} must be a finite number")
    below = value < minimum if include_minimum else value <= minimum
    above = value > maximum if include_maximum else value >= maximum
    if below or above:
        left = '[' if include_minimum else '('
        right = ']' if include_maximum and maximum != inf else ')'
        raise ValueError(f"{name} must be in {left}{minimum}, {maximum}{right}")


def _validate_count(name, value):
    """Validate a positive count used by a QC check.

    Parameters
    ----------
    name : str
        Field name used in validation errors.
    value : numbers.Integral
        Count to validate.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If the count is Boolean, nonintegral, or below one.
    """
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _validated_window(name, window):
    """Validate an elapsed-time fraction window.

    Parameters
    ----------
    name : str
        Field name used in validation errors.
    window : tuple or list of float
        Start and end fractions with 0 <= start < end <= 1.

    Returns
    -------
    tuple of float
        The validated start and end fractions.

    Raises
    ------
    ValueError
        If the window is malformed or either fraction is outside the interval.
    """
    if not isinstance(window, (tuple, list)) or len(window) != 2:
        raise ValueError(f"{name} must contain two time fractions")
    start, end = window
    _validate_number(name, start, maximum=1)
    _validate_number(name, end, minimum=start, maximum=1, include_minimum=False)
    return start, end


@dataclass(frozen=True)
class PreFitQCConfig:
    """Thresholds and comparison windows for surface pre-fit QC.

    The defaults apply to both MCK and SCK, with dose order checked in MCK
    only. Time window pairs are inclusive fractions of the elapsed phase
    time. The dose-order loss fraction refers to the measured response drop.

    Parameters
    ----------
    association_min_signal_to_noise : float
        Minimum association end divided by point-to-point noise for evaluating
        equilibrium, and minimum rise divided by noise for timing association.
        Default is ``30.0``.
    equilibrium_max_slope : float
        Maximum absolute normalised association slope after its noise allowance.
        Default is ``0.5``.
    steady_state_min_concentrations : int
        Minimum distinct concentrations that pass equilibrium when any curve
        is excluded by the equilibrium check. Default is ``3``.
    steady_state_saturation_ratio : float
        Minimum ratio of lowest- to highest-dose plateaus for a group to be
        saturated. Default is ``0.95`` (95%).
    fast_association_min_points : int
        If every timed association reaches half its response in fewer points,
        block kinetics unless the dissociation exception applies. Default is ``5``.
    fast_association_exception_loss_fraction : float
        Minimum fraction of the association end lost by a highest-dose trace
        that passes fast-dissociation QC for the fast-association exception.
        Default is ``0.5`` (50%).
    fast_dissociation_min_points : int
        Minimum points before half the observed loss for a decay to clear the
        timing cutoff. The slow-phase check starts after four times this count.
        Default is ``5``.
    fast_dissociation_min_signal_to_noise : float
        Minimum loss divided by dissociation noise for evaluating fast decay.
        Default is ``30.0``.
    fast_dissociation_min_loss_fraction : float
        Minimum fraction of the association end lost for a fast decay to warn.
        Default is ``0.5`` (50%).
    fast_dissociation_slow_phase_loss_fraction : float
        Minimum late loss as a fraction of the association end that clears
        a fast decay because a slow phase remains. Default is ``0.1`` (10%).
    dose_order_min_concentration_ratio : float
        Minimum ratio of highest to comparison dose within each Smax group.
        Must be greater than 1. Default is ``2.0``.
    dose_order_window_fraction : float
        Fallback fraction of the shared dissociation time when the highest
        dose has no net signal loss. Default is ``0.5`` (50%).
    dose_order_response_tolerance : float
        Largest passing deficit as a fraction of the absolute lower-dose
        response. A larger deficit warns until it reaches the failure
        threshold. Default is ``0.12`` (12%).
    rising_dissociation_early_window : tuple of float
        Time window for the early dissociation median used to measure a rise.
        Default is ``(0.05, 0.20)`` (5%–20% of the phase).
    rising_dissociation_late_window : tuple of float
        Time window for the late dissociation median used to measure a rise.
        Default is ``(0.75, 0.95)`` (75%–95% of the phase).
    rising_dissociation_noise_multiplier : float
        Minimum rise as a multiple of dissociation noise. Default is ``5.0``.
    rising_dissociation_response_fraction : float
        Minimum rise as a fraction of the association end. Default is ``0.10`` (10%).
    below_baseline_window : tuple of float
        Late dissociation time window used to check for a drop below baseline.
        Default is ``(0.75, 0.95)`` (75%–95% of the phase).
    below_baseline_noise_multiplier : float
        Minimum drop below baseline as a multiple of dissociation noise.
        Default is ``10.0``.
    below_baseline_response_fraction : float
        Minimum drop as a fraction of the association end above baseline.
        Default is ``0.10`` (10%).
    weak_association_min_signal_to_noise : float
        Minimum rise divided by noise for a highest-dose association to clear
        the weak association gate. Default is ``25.0``.
    weak_association_rise_window : tuple of float
        Association time window for the late response median used to measure the rise.
        Default is ``(0.75, 0.95)`` (75%–95% of the phase).
    weak_association_noise_window : tuple of float
        Association time window from which to select pairs for lagged noise.
        Default is ``(0.05, 0.95)`` (5%–95% of the phase).
    weak_association_noise_lag_seconds : float
        Target time between observed samples used to estimate lagged noise.
        Default is ``1.0`` second.
    weak_association_noise_lag_tolerance_seconds : float
        Maximum distance from the target lag for an observed pair to count.
        Default is ``0.25`` seconds.
    association_min_points : int
        Minimum distinct positive elapsed times with finite responses per curve.
        Count before trimming for steady state and after trimming for kinetics.
        Default is 10.
    dose_order_loss_fraction : float
        Compare only points before the highest dose first loses this fraction
        of its observed dissociation drop. The endpoints are medians of the
        first and last five dissociation points. Must be in (0, 1].
        Default is ``0.7`` (70%).
    dose_order_fail_threshold : float
        Minimum deficit that fails dose order and blocks kinetic fitting.
        Must be greater than ``dose_order_response_tolerance`` and at most
        1. Default is ``0.30`` (30%).
    """

    association_min_signal_to_noise: float = 30.0
    equilibrium_max_slope: float = 0.5
    steady_state_min_concentrations: int = 3
    steady_state_saturation_ratio: float = 0.95
    fast_association_min_points: int = 5
    fast_association_exception_loss_fraction: float = 0.5
    fast_dissociation_min_points: int = 5
    fast_dissociation_min_signal_to_noise: float = 30.0
    fast_dissociation_min_loss_fraction: float = 0.5
    fast_dissociation_slow_phase_loss_fraction: float = 0.1
    dose_order_min_concentration_ratio: float = 2.0
    dose_order_window_fraction: float = 0.5
    dose_order_response_tolerance: float = 0.12
    rising_dissociation_early_window: tuple[float, float] = (0.05, 0.20)
    rising_dissociation_late_window: tuple[float, float] = (0.75, 0.95)
    rising_dissociation_noise_multiplier: float = 5.0
    rising_dissociation_response_fraction: float = 0.10
    below_baseline_window: tuple[float, float] = (0.75, 0.95)
    below_baseline_noise_multiplier: float = 10.0
    below_baseline_response_fraction: float = 0.10
    weak_association_min_signal_to_noise: float = 25.0
    weak_association_rise_window: tuple[float, float] = (0.75, 0.95)
    weak_association_noise_window: tuple[float, float] = (0.05, 0.95)
    weak_association_noise_lag_seconds: float = 1.0
    weak_association_noise_lag_tolerance_seconds: float = 0.25
    association_min_points: int = 10
    dose_order_loss_fraction: float = 0.7
    dose_order_fail_threshold: float = 0.30

    def __post_init__(self):
        """Validate thresholds and store each time window as a tuple.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If a threshold or time window falls outside its allowed range, or the
            rising-dissociation windows overlap.
        """
        for name in ('steady_state_min_concentrations', 'fast_association_min_points',
                     'fast_dissociation_min_points', 'association_min_points'):
            _validate_count(name, getattr(self, name))
        for name in ('association_min_signal_to_noise', 'fast_dissociation_min_signal_to_noise',
                     'weak_association_min_signal_to_noise', 'weak_association_noise_lag_seconds'):
            _validate_number(name, getattr(self, name), include_minimum=False)
        for name in ('equilibrium_max_slope', 'rising_dissociation_noise_multiplier',
                     'below_baseline_noise_multiplier', 'weak_association_noise_lag_tolerance_seconds'):
            _validate_number(name, getattr(self, name))
        for name in ('steady_state_saturation_ratio', 'dose_order_window_fraction',
                     'dose_order_loss_fraction', 'rising_dissociation_response_fraction'):
            _validate_number(name, getattr(self, name), maximum=1, include_minimum=False)
        for name in ('fast_association_exception_loss_fraction', 'fast_dissociation_min_loss_fraction',
                     'fast_dissociation_slow_phase_loss_fraction', 'dose_order_response_tolerance',
                     'below_baseline_response_fraction'):
            _validate_number(name, getattr(self, name), maximum=1)
        _validate_number('dose_order_min_concentration_ratio', self.dose_order_min_concentration_ratio,
                         minimum=1, include_minimum=False)
        _validate_number('dose_order_fail_threshold', self.dose_order_fail_threshold, maximum=1)
        if self.dose_order_fail_threshold <= self.dose_order_response_tolerance:
            raise ValueError('dose_order_fail_threshold must be greater than dose_order_response_tolerance')
        for name in ('rising_dissociation_early_window', 'rising_dissociation_late_window',
                     'below_baseline_window', 'weak_association_rise_window',
                     'weak_association_noise_window'):
            object.__setattr__(self, name, _validated_window(name, getattr(self, name)))
        if self.rising_dissociation_early_window[1] > self.rising_dissociation_late_window[0]:
            raise ValueError('rising_dissociation_early_window must end by the start of '
                             'rising_dissociation_late_window')


@dataclass(frozen=True)
class PostFitQCConfig:
    """Thresholds for surface post-fit QC in MCK and SCK.

    Parameters
    ----------
    bounds_relative_tolerance : float
        Relative distance from a fitted parameter to its bound, as a fraction
        of the absolute bound. Applies to both kinetics and steady-state
        parameter-bound diagnostics. Default is ``0.01`` (1%).
    rmse_warn_threshold_percent : float
        Warn at or above this nRMSE for a kinetic phase or steady-state
        Smax group. Default is ``5.0`` percent.
    rmse_fail_threshold_percent : float or None
        Fail a phase or group strictly above this nRMSE. ``None`` enables
        warnings only for this check. Default is ``10.0`` percent.
    rmse_min_response : float
        Skip a kinetic phase if its reference response is at or below this
        value. SCK uses the total response above the cycle baseline in both
        phases. Independent injections use the association span. For a
        steady-state group the cutoff applies to its maximum observed response.
        Default is ``0.0`` in response units.
    rmse_min_signal_to_noise : float
        A kinetic phase is unscored if the reference response divided by phase residual
        noise is below this cutoff. Set to 0 to skip the noise requirement.
        The incremental SCK association diagnostic applies both signal
        cutoffs separately to its own span. Default is ``20.0``. Does not
        apply to steady-state fits.
    rmse_min_flagged_curve_fraction : float
        Minimum fraction of scored kinetic curves or steady-state Smax groups
        that must fail for the fit to fail on nRMSE, or warn or fail for it to
        warn on nRMSE. Default is ``0.5`` (50%).
    dissociation_fraction_threshold : float
        The highest dose must lose more than this fraction of its dissociation
        start signal to clear the upper-limit warning. Default is ``0.05`` (5%).
    signal_ratio_warn_threshold_percent : float
        Warn when the fitted induced complex signal amplitude differs from the
        intermediate complex amplitude by more than this percentage. Default
        is ``20.0`` percent. Must be finite and nonnegative.
    """

    bounds_relative_tolerance: float = 0.01
    rmse_warn_threshold_percent: float = 5.0
    rmse_fail_threshold_percent: float | None = 10.0
    rmse_min_response: float = 0.0
    rmse_min_signal_to_noise: float = 20.0
    rmse_min_flagged_curve_fraction: float = 0.5
    dissociation_fraction_threshold: float = 0.05
    signal_ratio_warn_threshold_percent: float = 20.0

    def __post_init__(self):
        """Validate thresholds for the parameter, RMSE, and dissociation checks.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If a threshold falls outside its allowed range or the RMSE failure
            threshold is below the warning threshold.
        """
        _validate_number('bounds_relative_tolerance', self.bounds_relative_tolerance, include_minimum=False)
        _validate_number('rmse_warn_threshold_percent', self.rmse_warn_threshold_percent, include_minimum=False)
        if self.rmse_fail_threshold_percent is not None:
            _validate_number('rmse_fail_threshold_percent', self.rmse_fail_threshold_percent,
                             minimum=self.rmse_warn_threshold_percent)
        _validate_number('rmse_min_response', self.rmse_min_response)
        _validate_number('rmse_min_signal_to_noise', self.rmse_min_signal_to_noise)
        _validate_number('rmse_min_flagged_curve_fraction', self.rmse_min_flagged_curve_fraction,
                         maximum=1, include_minimum=False)
        _validate_number('dissociation_fraction_threshold', self.dissociation_fraction_threshold,
                         maximum=1, include_minimum=False, include_maximum=False)
        _validate_number('signal_ratio_warn_threshold_percent', self.signal_ratio_warn_threshold_percent)


@dataclass(frozen=True)
class PostErrorQCConfig:
    """Thresholds for surface leave-one-out (LOO) checks and RSS profile precision.

    Parameters
    ----------
    loo_cv_warn : float, optional
        Minimum coefficient of variation in percent for a warning. Default 30.
    loo_cv_fail : float, optional
        Minimum coefficient of variation in percent for a parameter failure.
        Default 60. Only a primary parameter can fail the overall check.
    rss_width_warn : float, optional
        Override the minimum upper/lower 95% confidence limit ratio for a
        warning across models. None uses 5 for plain 1:1 and 2.5 otherwise.
    rss_width_fail : float, optional
        Override the minimum ratio for a parameter failure across models.
        None uses 20 for plain 1:1 and 12.5 otherwise. Failure to reach
        the RSS threshold on either side also fails the parameter.
    loo_coverage_pass : float, optional
        Coverage must exceed this percentage to pass. Default 75.
    loo_coverage_fail : float, optional
        Coverage below this percentage fails. Default 40. A parameter with
        fewer than two valid estimates from eligible omissions also fails.
    loo_influence_warn : float, optional
        Minimum symmetric fold change for an influence warning. Default 3.
    loo_influence_fail : float, optional
        A primary parameter fails strictly above this fold change. Default 6.
        Secondary parameters can only warn or pass for influence.
    """

    loo_cv_warn: float = 30.0
    loo_cv_fail: float = 60.0
    rss_width_warn: float | None = None
    rss_width_fail: float | None = None
    loo_coverage_pass: float = 75.0
    loo_coverage_fail: float = 40.0
    loo_influence_warn: float = 3.0
    loo_influence_fail: float = 6.0

    def __post_init__(self):
        """Validate the ranges and ordering of the LOO and RSS thresholds."""
        _validate_number('loo_cv_warn', self.loo_cv_warn, include_minimum=False)
        _validate_number('loo_cv_fail', self.loo_cv_fail, minimum=self.loo_cv_warn, include_minimum=False)
        _validate_number('loo_coverage_pass', self.loo_coverage_pass, maximum=100, include_maximum=False)
        _validate_number('loo_coverage_fail', self.loo_coverage_fail, maximum=self.loo_coverage_pass,
                         include_maximum=False)
        _validate_number('loo_influence_warn', self.loo_influence_warn, minimum=1)
        _validate_number('loo_influence_fail', self.loo_influence_fail, minimum=self.loo_influence_warn,
                         include_minimum=False)
        for one_to_one in (False, True):
            warn, fail = self.rss_width_limits(one_to_one=one_to_one)
            _validate_number('rss_width_warn', warn, minimum=1)
            _validate_number('rss_width_fail', fail, minimum=warn, include_minimum=False)

    def rss_width_limits(self, *, one_to_one: bool) -> tuple[float, float]:
        """Return inclusive warning and failure widths for the selected model."""
        warn, fail = (5.0, 20.0) if one_to_one else (2.5, 12.5)
        return (warn if self.rss_width_warn is None else self.rss_width_warn,
                fail if self.rss_width_fail is None else self.rss_width_fail)


_DEFAULT_POSTERROR_QC = PostErrorQCConfig()
_DEFAULT_PREFIT_QC = PreFitQCConfig()
_DEFAULT_POSTFIT_QC = PostFitQCConfig()
