"""Quality checks of the measured and fitted sensorgrams of a KineticsFitter."""

from math import isclose

import numpy as np
import pandas as pd
from scipy.stats import median_abs_deviation

from .fitting_surface import _steady_state_dose_groups
from .processing import _kinetic_phase_arrays, _kinetic_trace_groups
from ..qc import _DEFAULT_PREFIT_QC
from .observations import observed_mask, observed_pairs, phase_origin


def _variability_flag(value, warn, fail):
    """Allow for roundoff at the two inclusive thresholds."""
    if value >= fail or isclose(value, fail, rel_tol=1e-14):
        return 'fail'
    if value >= warn or isclose(value, warn, rel_tol=1e-14):
        return 'warn'
    return 'pass'


def _posterror_result(parameters):
    """Only primary failures can fail the overall check."""
    primary = parameters.loc[parameters['Role'] == 'primary', 'Flag']
    if not primary.isin(['pass', 'warn', 'fail']).any():
        overall = 'not_evaluated'
    elif primary.eq('fail').any():
        overall = 'fail'
    elif parameters['Flag'].isin(['warn', 'fail']).any():
        overall = 'warn'
    else:
        overall = 'pass'
    reasons = [f'{label}: {reason}' for label, reason in zip(parameters['Parameter'], parameters['Reason'])
               if pd.notna(reason)]
    return {'flag': overall, 'reasons': reasons, 'parameters': parameters}


_LOO_TRACE_COLUMNS = ['Trace', 'Injection_concentration_micromolar', 'Cycle_ID', 'Smax_ID']


def _loo_applicable(fit):
    """Omitting a fitted curve must leave at least one other fitted curve."""
    if fit.model == 'one_site_dissociation' and 'S0' in fit.fit_params_kinetics:
        # Fully trimmed traces have no fitted amplitude and no omission.
        return fit.fit_params_kinetics['S0'].count() > 1
    return bool(fit._loo_omissions())


def _single_curve_loo(columns, omissions=None):
    """Preserve each check's table schema when there is nothing to omit."""
    result = {'flag': 'not_evaluated', 'reasons': ['LOO requires at least two fitted curves.'],
              'parameters': pd.DataFrame(columns=columns)}
    if omissions is not None:
        result['omissions'] = omissions
    return result


def loo_coverage(fit, config):
    """Score finite, informative estimates over eligible LOO omissions."""
    columns = ['Parameter', 'Role', 'Full fit', 'Valid refits', 'Eligible refits',
               'Coverage (%)', 'Flag', 'Reason']
    metadata = [*_LOO_TRACE_COLUMNS, 'Status', 'Reason']
    empty = pd.DataFrame(columns=['Parameter', *metadata])
    if not _loo_applicable(fit):
        return _single_curve_loo(columns, empty)
    details = getattr(fit, 'df_fit_loo_details', None)
    if details is None or details.empty:
        return {'flag': 'warn', 'reasons': ['No LOO omissions available.'],
                'parameters': pd.DataFrame(columns=columns), 'omissions': empty}

    rows, omissions = [], []
    for label, role, value, total, missing in fit._loo_coverage_inputs():
        valid = total - len(missing)
        coverage = 100 * valid / total if total else np.nan
        if not total:
            flag, reason = 'warn', 'No eligible omissions.'
        elif valid < 2:
            flag, reason = 'fail', 'Fewer than two valid refits.'
        elif coverage > config.loo_coverage_pass:
            flag, reason = 'pass', None
        else:
            flag = 'fail' if coverage < config.loo_coverage_fail else 'warn'
            reason = f'LOO coverage is {valid}/{total} ({coverage:.4g}%).'
        rows.append([label, role, value, valid, total, coverage, flag, reason])
        if not missing.empty:
            omissions.append(missing.reindex(columns=metadata).assign(Parameter=label))

    result = _posterror_result(pd.DataFrame(rows, columns=columns))
    result['omissions'] = pd.concat(omissions, ignore_index=True)[empty.columns] if omissions else empty
    return result


def loo_robustness(fit, config):
    """Score LOO CV per parameter and limit secondary contributions to warnings."""
    columns = ['Parameter', 'Role', 'Full fit', 'Valid refits', 'LOO mean', 'LOO SD',
               'CV (%)', 'Flag', 'Reason']
    if not _loo_applicable(fit):
        return _single_curve_loo(columns)
    details = getattr(fit, 'df_fit_loo_details', None)
    if details is None or details.columns.empty:
        return {'flag': 'not_evaluated', 'reasons': ['No LOO details available.'],
                'parameters': pd.DataFrame(columns=columns)}

    rows = []
    for label, role, value, (count, mean, sd) in fit._loo_cv_inputs():
        cv, flag, reason = np.nan, 'not_evaluated', None
        if count < 2:
            reason = 'Fewer than two informative refits.'
        elif not np.isfinite(mean) or mean == 0 or not np.isfinite(sd):
            reason = 'CV requires a finite nonzero mean and finite SD.'
        else:
            cv = 100 * (sd / abs(mean))
            flag = _variability_flag(cv, config.loo_cv_warn, config.loo_cv_fail)
            if flag != 'pass':
                reason = f'{role.capitalize()} parameter LOO CV is {cv:.4g}% ({flag}).'
        rows.append([label, role, value, count, mean, sd, cv, flag, reason])
    return _posterror_result(pd.DataFrame(rows, columns=columns))


def _influence_flag(fold, role, config):
    """Keep both thresholds in the warning range despite ratio roundoff."""
    warn, fail = config.loo_influence_warn, config.loo_influence_fail
    if fold < warn and not isclose(fold, warn, rel_tol=1e-15):
        return 'pass'
    if role == 'primary' and fold > fail and not isclose(fold, fail, rel_tol=1e-15):
        return 'fail'
    return 'warn'


def loo_influence(fit, config):
    """Identify the largest symmetric fold change for each fitted rate or affinity."""
    base = ['Parameter', 'Role', 'Full fit']
    comparison = ['LOO estimate', *_LOO_TRACE_COLUMNS]
    columns = [*base, 'Usable refits', 'Max fold change', *comparison, 'Flag', 'Reason']
    omission_columns = [*base, 'Fold change', *comparison, 'Flag']
    if not _loo_applicable(fit):
        return _single_curve_loo(columns, pd.DataFrame(columns=omission_columns))
    details = getattr(fit, 'df_fit_loo_details', None)
    if details is None or details.empty:
        return {'flag': 'warn', 'reasons': ['No LOO omissions available.'],
                'parameters': pd.DataFrame(columns=columns),
                'omissions': pd.DataFrame(columns=omission_columns)}

    rows, omissions = [], []
    traces = details.reindex(columns=_LOO_TRACE_COLUMNS)
    for label, role, value, valid in fit._loo_parameter_refits():
        usable = valid & (details[label] > 0)
        valid_full_fit = np.isfinite(value) and value > 0
        if not valid_full_fit or not usable.any():
            reason = ('No positive, finite, informative LOO estimates.' if valid_full_fit
                      else 'Full fit must be positive and finite.')
            rows.append([label, role, value, 0, np.nan, *([None] * len(comparison)), 'warn', reason])
            continue

        estimates = details.loc[usable, label].to_numpy(dtype=float)
        with np.errstate(over='ignore'):
            folds = np.maximum(estimates, value) / np.minimum(estimates, value)
        metadata = traces.loc[usable].itertuples(index=False, name=None)
        comparisons = [
            [fold, estimate, *trace, _influence_flag(fold, role, config)]
            for fold, estimate, trace in zip(folds, estimates, metadata)
        ]
        omissions.extend([label, role, value, *refit] for refit in comparisons)

        # Report the first maximum in the summary and keep ties in the detail table.
        fold, *refit, flag = comparisons[np.argmax(folds)]
        reason = None if flag == 'pass' else f'Maximum LOO change is {fold:.4g}-fold ({flag}).'
        rows.append([label, role, value, len(folds), fold, *refit, flag, reason])

    result = _posterror_result(pd.DataFrame(rows, columns=columns))
    result['omissions'] = pd.DataFrame(omissions, columns=omission_columns)
    return result


def _rss_interval(estimate, lower, upper, lower_status, upper_status, warn, fail):
    """Check endpoint status, containment of the saved estimate and fold width."""
    statuses = {'lower': lower_status, 'upper': upper_status}
    for status, flag, reason in (
        ('target_not_reached', 'fail', 'RSS target not reached'),
        ('nuisance_bound', 'warn', 'Nuisance parameter reached a bound'),
    ):
        sides = [side for side, outcome in statuses.items() if outcome == status]
        if sides:
            return np.nan, flag, f"{reason} ({' and '.join(sides)})."

    unresolved = [f'{side} {status}' for side, status in statuses.items() if status != 'resolved']
    if unresolved:
        return np.nan, 'warn', 'Unresolved RSS profile: ' + ', '.join(unresolved) + '.'
    if not 0 < lower <= upper < np.inf:
        return np.nan, 'warn', 'Width requires positive, finite, ordered limits.'

    width = upper / lower
    if not np.isfinite(estimate) or estimate <= 0:
        return width, 'fail', 'The saved estimate must be positive and finite.'
    # Independent optimizations can differ by roundoff at either endpoint.
    if ((estimate < lower and not isclose(estimate, lower, rel_tol=1e-6))
            or (estimate > upper and not isclose(estimate, upper, rel_tol=1e-6))):
        return width, 'fail', 'The 95% RSS interval excludes the saved estimate.'

    flag = _variability_flag(width, warn, fail)
    reason = None if flag == 'pass' else f'95% interval spans {width:.4g}-fold ({flag}).'
    return width, flag, reason


def rss_precision(fit, config):
    """Score the saved profile for each eligible kinetic or steady-state parameter."""
    endpoints = ['95% CI lower', '95% CI upper', 'Lower status', 'Upper status']
    columns = ['Parameter', 'Role', 'Full fit', *endpoints, 'Width (fold)', 'Flag', 'Reason']
    details = getattr(fit, 'df_fit_ci95_details', None)
    if details is None or details.empty:
        return {'flag': 'warn', 'reasons': ['No RSS profile details available.'],
                'parameters': pd.DataFrame(columns=columns)}

    # Joint 1:1 fits share their model name with mass transport.
    one_to_one = fit.model in ('steady_state_one_site', 'one_site_association', 'one_site_dissociation') or (
        fit.model == 'one_site_association_and_dissociation' and not fit.fit_ktr)
    limits = config.rss_width_limits(one_to_one=one_to_one)

    # Match by label because group order and excluded parameters vary by model.
    profiles = details.set_index('Parameter')
    rows = []
    for label, role, value in fit._posterror_parameters(rss=True):
        if label in profiles.index:
            lower, upper, left, right = profiles.loc[label, endpoints]
        else:
            lower, upper, left, right = np.nan, np.nan, 'not_evaluated', 'not_evaluated'
        width, flag, reason = _rss_interval(value, lower, upper, left, right, *limits)
        if label in profiles.index and flag != 'fail':
            profile = profiles.loc[label]
            regions = profile.get('95% CI regions')
            error = profile.get('Region error')
            if isinstance(error, str):
                flag, reason = 'warn', f'Unresolved RSS regions. {error}'
            elif isinstance(regions, tuple) and len(regions) > 1:
                if not any(lo * (1 - 1e-6) <= value <= hi * (1 + 1e-6) for lo, hi in regions):
                    flag, reason = 'fail', 'The 95% RSS regions exclude the saved estimate.'
                else:
                    flag = 'warn'
                    reason = f'The 95% RSS profile has {len(regions)} disconnected regions.'
        rows.append([label, role, value, lower, upper, left, right, width, flag, reason])
    return _posterror_result(pd.DataFrame(rows, columns=columns))


_POSTERROR_COLUMNS = {
    'loo_robustness': 'LOO CV',
    'loo_coverage': 'LOO coverage',
    'loo_influence': 'LOO influence',
    'rss_precision': 'RSS precision',
}


def _combined_flag(flags, role='primary'):
    """Ignore unscored cells and cap secondary failures at a warning."""
    flags = set(flags)
    if 'fail' in flags:
        return 'fail' if role == 'primary' else 'warn'
    if 'warn' in flags:
        return 'warn'
    return 'pass' if 'pass' in flags else 'not_evaluated'


def _recorded_uncertainty(fit, loo_applicable):
    """Detect saved uncertainty independently of whether QC is enabled."""
    # An empty table records an attempted calculation. Older fits may have
    # summaries but lack the per-omission or per-endpoint diagnostics.
    has_loo = loo_applicable and any(
        getattr(fit, name, None) is not None for name in ('df_fit_loo_details', 'df_fit_loo'))
    has_rss = (getattr(fit, 'df_fit_ci95_details', None) is not None
               or getattr(fit, 'fit_params_kinetics_ci95', None) is not None
               or (fit.fit_params_ss is not None and any(str(c).endswith('_min95') for c in fit.fit_params_ss)))
    return has_loo, has_rss


def posterror_summary(fit, config):
    """Combine only methods recorded for this fit, keeping raw check results intact."""
    checks = {}
    has_loo, has_rss = _recorded_uncertainty(fit, fit.fit_params_kinetics is not None and _loo_applicable(fit))
    if has_loo:
        checks['loo_robustness'] = loo_robustness(fit, config)
        checks['loo_coverage'] = loo_coverage(fit, config)
        checks['loo_influence'] = loo_influence(fit, config)
    if has_rss:
        checks['rss_precision'] = rss_precision(fit, config)

    rows, reasons = {}, []
    columns = list(_POSTERROR_COLUMNS.values())
    for key, check in checks.items():
        column = _POSTERROR_COLUMNS[key]
        table = check['parameters']
        if table.empty:
            reasons.extend(f'{column}: {reason}' for reason in check['reasons'])
            continue
        fields = table[['Parameter', 'Role', 'Full fit', 'Flag', 'Reason']]
        if key == 'rss_precision':
            aliases = fit._rss_summary_labels(has_loo=has_loo)
            if aliases:
                # Keep the raw profile in affinity order. Only relabel the summary.
                fields = fields.assign(Parameter=fields['Parameter'].replace(aliases))
                if not rows:
                    # No LOO rows established the order, even for some older saves.
                    order = [label for label, _, _ in fit._posterror_parameters()]
                    fields = fields.set_index('Parameter', drop=False).loc[order]
        for label, role, value, flag, reason in fields.itertuples(index=False, name=None):
            if label not in rows:
                rows[label] = {'Parameter': label, 'Role': role, 'Full fit': value,
                               **dict.fromkeys(columns, 'not_evaluated')}
            rows[label][column] = flag
            if pd.notna(reason):
                reasons.append(f'{column}: {label}: {reason}')

    for row in rows.values():
        row['Flag'] = _combined_flag((row[column] for column in columns), row['Role'])
    parameters = pd.DataFrame(rows.values(), columns=['Parameter', 'Role', 'Full fit', *columns, 'Flag'])
    overall = _combined_flag(check['flag'] for check in checks.values())
    if not checks:
        reasons.append('No LOO or RSS results available.')
    return {'flag': overall, 'reasons': reasons, 'parameters': parameters, 'checks': checks}


def successive_noise(signal):
    """
    Estimate the noise of a signal from the differences between successive points.

    It is the median absolute deviation of the differences, scaled to a standard
    deviation and divided by sqrt(2), because each difference has the noise of two
    points. Slow changes of the signal barely affect it.

    Parameters
    ----------
    signal : numpy.ndarray
        Signal of each point, in order of time.

    Returns
    -------
    float
        Noise of each point, in signal units. NaN with fewer than 4 points.
    """
    if len(signal) < 4:
        return np.nan
    return float(median_abs_deviation(np.diff(signal), scale='normal') / np.sqrt(2))


# Added with AI assistance.
def _in_time_window(fraction, window):
    """Identify samples inside an inclusive elapsed-time window.

    Parameters
    ----------
    fraction : numpy.ndarray
        Elapsed phase-time fraction for each sample.
    window : tuple of float
        Start and end fractions of the window.

    Returns
    -------
    numpy.ndarray
        Boolean mask with one entry per sample.
    """
    start, end = window
    return (fraction >= start) & (fraction <= end)


def _lagged_noise(time, signal, lag_seconds, tolerance_seconds):
    """Estimate point noise from pairs of observations separated by a target lag.

    Parameters
    ----------
    time, signal : numpy.ndarray
        Increasing sample times in seconds and their corresponding responses.
    lag_seconds : float
        Target time separation between paired observations.
    tolerance_seconds : float
        Maximum absolute deviation from that separation.

    Returns
    -------
    float or None
        Estimated point noise in response units, or None with fewer than ten
        matched pairs.
    """
    target = time + lag_seconds
    right = np.searchsorted(time, target)
    starts = np.flatnonzero(right < len(time))
    right = right[starts]
    left = right - 1
    prefer_left = ((left > starts)
                   & (np.abs(time[left] - target[starts]) < np.abs(time[right] - target[starts])))
    ends = np.where(prefer_left, left, right)
    matched = np.abs(time[ends] - target[starts]) <= tolerance_seconds
    if np.count_nonzero(matched) < 10:
        return None
    differences = signal[ends[matched]] - signal[starts[matched]]
    return float(median_abs_deviation(differences, scale='normal') / np.sqrt(2))


def has_weak_association(fit, min_signal_to_noise=None, *, config=_DEFAULT_PREFIT_QC):
    """Check whether every association at the highest positive dose lacks a measurable rise.

    The rise is the median in the configured late window minus the median of
    the first five samples of that injection. Use the larger of successive-point
    noise and lagged noise in the configured noise window. With fewer than ten
    lagged pairs, use successive-point noise alone. One sufficiently strong
    replicate at the highest dose clears the check. An unusable trace at that
    dose leaves the dataset unevaluated by this check.

    Parameters
    ----------
    fit : KineticsFitter
        Surface traces and analyte concentrations to check.
    min_signal_to_noise : float, optional
        Minimum rise divided by noise for a replicate to clear the check.
        Omit to use the configuration threshold.
    config : PreFitQCConfig, optional
        Settings for the signal-to-noise threshold, time windows, and lagged
        noise estimate. Defaults to the standard pre-fit settings.

    Returns
    -------
    bool
        True when every evaluable highest-dose replicate has a weak rise.
        False if one replicate clears the threshold or the dose is unevaluable.
    """
    return _weak_association_flags(fit, config, min_signal_to_noise)[0] == 'fail'


def _weak_association_flags(fit, config, min_signal_to_noise=None):
    """One strong replicate clears the dose. Unusable replicates prevent failure."""
    if min_signal_to_noise is None:
        min_signal_to_noise = config.weak_association_min_signal_to_noise
    concentrations = np.asarray(fit.lig_conc_lst, dtype=float)
    flags = ['not_evaluated'] * len(concentrations)
    positive = concentrations[np.isfinite(concentrations) & (concentrations > 0)]
    if not len(positive):
        return 'not_evaluated', flags
    highest = np.flatnonzero(concentrations == positive.max())
    for i in highest:
        time = np.asarray(fit.time_assoc_lst[i], dtype=float)
        response = np.asarray(fit.assoc_lst[i], dtype=float)
        time, response = observed_pairs(time, response)
        if len(time) < 10 or not (np.diff(time) > 0).all():
            continue

        fraction = (time - time[0]) / (time[-1] - time[0])
        late = _in_time_window(fraction, config.weak_association_rise_window)
        if np.count_nonzero(late) < 3:
            continue
        rise = np.median(response[late]) - np.median(response[:5])
        interior = _in_time_window(fraction, config.weak_association_noise_window)
        lagged_noise = _lagged_noise(
            time[interior], response[interior], config.weak_association_noise_lag_seconds,
            config.weak_association_noise_lag_tolerance_seconds,
        )
        noise = successive_noise(response)
        if lagged_noise is not None:
            noise = max(noise, lagged_noise)
        flags[i] = 'pass' if rise > 0 and rise >= min_signal_to_noise * noise else 'fail'

    top = {flags[i] for i in highest}
    return next(flag for flag in ('pass', 'not_evaluated', 'fail') if flag in top), flags


def _noise_residuals(time, signal, boundary, window):
    """
    Get the noise of one step near the transition between association and dissociation.

    The noise is what remains after subtracting a straight line from the points
    within the window. The two points nearest to the transition are left out, so
    that the jump being checked does not count as noise.

    Parameters
    ----------
    time : numpy.ndarray
        Time of each point, in seconds, ordered from the transition outward (reversed
        in time for the association step).
    signal : numpy.ndarray
        Signal of each point, in the same order as time.
    boundary : float
        Time of the transition, in seconds.
    window : float
        Largest distance to the transition of the points used, in seconds.

    Returns
    -------
    numpy.ndarray
        Signal minus the fitted line, for each finite point used. Empty if there are
        fewer than 5 points, or if they all have the same time.
    """
    offsets, signal = time[2:] - boundary, signal[2:]
    used = (np.abs(offsets) <= window) & np.isfinite(signal)
    offsets, signal = offsets[used], signal[used]
    if len(signal) < 5 or offsets[0] == offsets[-1]:
        return np.array([])
    return signal - np.polyval(np.polyfit(offsets, signal, 1), offsets)


def _corrected_residuals(time, signal, boundary, window, count):
    """Estimate endpoint deviations from local averages outside the correction."""
    offsets = np.asarray(time[count:], dtype=float) - boundary
    values = np.asarray(signal[count:], dtype=float)
    valid = np.isfinite(offsets) & (np.abs(offsets) <= window) & np.isfinite(values)
    indices = np.flatnonzero(valid)
    if indices.size < count:
        return np.array([])
    # Restrict the span without closing gaps between valid time-response pairs.
    span = slice(indices[0], indices[-1] + 1)
    values = np.where(valid[span], values[span], np.nan)
    windows = np.lib.stride_tricks.sliding_window_view(values, count)
    residuals = windows[:, 0] - windows.mean(axis=1)
    residuals = residuals[np.isfinite(residuals)]
    return residuals - np.median(residuals) if residuals.size else residuals


def inter_step_noise(time_assoc, assoc, time_disso, disso, window=20, correction_npoints=None):
    """
    Estimate the noise of the jump between association and dissociation.

    The jump is the difference between one point of each step. Its noise is the
    median absolute deviation, scaled to a standard deviation, of the differences
    between the noise of every dissociation point and every association point near
    the transition.

    Parameters
    ----------
    time_assoc : numpy.ndarray
        Time of the association points, in seconds.
    assoc : numpy.ndarray
        Association signal, one value per time point.
    time_disso : numpy.ndarray
        Time of the dissociation points, in seconds. The first one is the time of
        the transition.
    disso : numpy.ndarray
        Dissociation signal, one value per time point.
    window : float, optional
        Seconds of each step, counted from the transition, used to estimate the
        noise. Default is 20.
    correction_npoints : int or None, optional
        When given, exclude the correction samples and use deviations of
        endpoints from local means of this width. A one-point correction
        eliminates the gap.

    Returns
    -------
    float
        Noise of the jump, in signal units. NaN if either step has fewer than 5
        usable residuals in the window.
    """
    if not len(time_disso) or not np.isfinite(time_disso[0]):
        return np.nan
    if correction_npoints == 1:
        return 0.0
    boundary = time_disso[0]
    phases = [(time_assoc[::-1], assoc[::-1]), (time_disso, disso)]
    if correction_npoints is None:
        residuals = [_noise_residuals(t, y, boundary, window) for t, y in phases]
    else:
        residuals = [_corrected_residuals(t, y, boundary, window, correction_npoints) for t, y in phases]
    if min(map(len, residuals)) < 5:
        return np.nan

    # Quantiles bound the memory needed for densely sampled steps
    quantiles = np.linspace(0, 1, 256)
    before, after = [np.quantile(r, quantiles) if len(r) > len(quantiles) else r for r in residuals]
    return float(median_abs_deviation(np.subtract.outer(after, before), axis=None, scale='normal'))


def inter_step_jumps(fit, threshold, noise_multiplier, noise_window, correction_npoints=None):
    """
    Measure and flag the jump between association and dissociation of each trace.

    The jump is the absolute difference between the last association point and the
    first dissociation point, including points left out of the fits by trim_time.

    Parameters
    ----------
    fit : KineticsFitter
        Surface fitting with the traces to check. It does not need to be fitted.
    threshold : float
        Relative cutoff, as a fraction of the absolute value of the last association
        point (0.05 means 5%).
    noise_multiplier : float or None
        Noise cutoff, as a multiple of the estimated noise of the jump. With None,
        only the relative cutoff is used and the noise is not estimated.
    noise_window : float
        Seconds on each side of the transition used to estimate the noise.
    correction_npoints : int or None, optional
        Width of the applied inter-step correction, if any.

    Returns
    -------
    pandas.DataFrame
        One row per trace, with the columns:

        - Trace: number of the trace, from 1.
        - Association end: last association point.
        - Dissociation start: first dissociation point.
        - Jump: absolute difference between both points.
        - Relative jump: jump divided by the absolute value of the association end.
          NaN if the association ends at 0.
        - Local noise: estimated noise of the jump. NaN if it was not estimated or
          there are too few points.
        - Jump / noise: jump divided by the noise. NaN if the noise is 0 or NaN.
        - Flag: 'warn' if the jump is above both cutoffs, 'pass' if it is not, and
          'not_evaluated' if an endpoint is missing or not finite, or if the jump is
          above the relative cutoff and the noise could not be estimated.
    """
    rows = []
    for i in range(len(fit.assoc_lst)):
        time_assoc, assoc = _kinetic_phase_arrays(fit.time_assoc_lst, fit.assoc_lst, i)
        time_disso, disso = _kinetic_phase_arrays(fit.time_disso_lst, fit.disso_lst, i)
        end = assoc[-1] if len(assoc) else np.nan
        start = disso[0] if len(disso) else np.nan
        jump = abs(start - end)
        tolerance = threshold * abs(end)

        noise = np.nan
        if noise_multiplier is not None and np.isfinite(jump):
            noise = inter_step_noise(time_assoc, assoc, time_disso, disso, noise_window, correction_npoints)

        if not np.isfinite(jump):
            flag = 'not_evaluated'
        # Comparing endpoints keeps decimal values such as 1.05 within 5% of 1.0
        elif end - tolerance <= start <= end + tolerance:
            flag = 'pass'
        elif noise_multiplier is None:
            flag = 'warn'
        elif np.isnan(noise):
            flag = 'not_evaluated'
        else:
            flag = 'warn' if jump > noise_multiplier * noise else 'pass'

        rows.append({
            'Trace': i + 1,
            'Association end': end,
            'Dissociation start': start,
            'Jump': jump,
            'Relative jump': jump / abs(end) if end != 0 else np.nan,
            'Local noise': noise,
            'Jump / noise': jump / noise if noise > 0 else np.nan,
            'Flag': flag,
        })
    return pd.DataFrame(rows)


# AI-assisted SCK normalisation. Use observations only, independent of model and fitted Smax.
def _cycle_reference(fit, first, stop, starts_empty):
    """Find the original baseline without treating a fitted restart as an empty surface."""
    if fit.cycle_baselines is not None:
        reference = fit.cycle_baselines[first]
        if reference is not None and np.isfinite(reference[0]):
            return reference
    # Older files and direct fitters can carry the reference on the final wash.
    if fit.dissociation_baselines is not None:
        reference = fit.dissociation_baselines[stop - 1]
        if reference is not None and np.isfinite(reference[0]):
            return reference
    if starts_empty:
        time, signal = _kinetic_phase_arrays(fit.time_assoc_lst, fit.assoc_lst, first)
        if len(time) and np.isfinite(time[0]) and np.isfinite(signal[0]):
            return signal[0], False
    return np.nan, False


def _sck_rmse_references(fit):
    """Return wash tails for injection diagnostics and cycle origins for both phases."""
    tails, origins = {}, {}
    if not fit.is_single_cycle or (fit.signal_assoc_fit is None and fit.signal_disso_fit is None):
        return tails, origins

    empty, chained = fit._kinetic_state_flags(association_only=False)
    for i in np.flatnonzero(chained):
        time, signal = _kinetic_phase_arrays(fit.time_disso_lst, fit.disso_lst, i - 1)
        wash = signal[observed_mask(time, signal, fit.trim_time)]
        if len(wash) >= 3:
            tails[i] = float(np.median(wash[-3:]))

    # An omitted injection breaks adjacency but leaves the physical cycle baseline intact.
    ids = fit.cycle_id
    if ids is None:
        starts = np.flatnonzero(~chained)
    else:
        starts = [i for i, cycle in enumerate(ids) if i == 0 or cycle is None or cycle != ids[i - 1]]
    for first, stop in zip(starts, [*starts[1:], len(chained)]):
        if stop == first + 1 and first not in fit.initial_state_traces:
            continue
        if ids is not None and ids[first] is None:
            continue
        reference = _cycle_reference(fit, first, stop, empty[first])
        for i in range(first, stop):
            origins[i] = reference
    return tails, origins


def _association_magnitude(observed, baseline):
    """Measure the association response relative to a cycle or injection baseline."""
    if len(observed) < 3 or not np.isfinite(baseline):
        return np.nan
    return float(np.percentile(np.abs(observed - baseline), 95))


def _association_spans(fit, tails, origins):
    """Keep the incremental association span available even for wash-only fits."""
    spans = []
    for i, (time, signal) in enumerate(zip(fit.time_assoc_lst, fit.assoc_lst)):
        time, signal = np.asarray(time, dtype=float), np.asarray(signal, dtype=float)
        # Compare both SCK scales on the same prediction window. Independent
        # injections retain their original span for the paired wash.
        if i in origins and fit.signal_assoc_fit is not None and i < len(fit.signal_assoc_fit):
            limit = len(fit.signal_assoc_fit[i])
            time, signal = time[:limit], signal[:limit]
        observed = signal[observed_mask(time, signal, fit.trim_time)]
        baseline = tails.get(i)
        if baseline is None and len(observed) >= 3:
            baseline = np.median(signal[observed_mask(time, signal)][:3])
        spans.append(_association_magnitude(observed, baseline))
    return spans


def _phase_nrmse(rmse, scale, noise, min_response, min_signal_to_noise, *, sck_phase=None, missing_origin=False):
    """Apply the same eligibility rules independently to each measured denominator."""
    signal_to_noise = scale / noise if noise > 0 else np.nan
    flag, reason = 'not_evaluated', None
    if not np.isfinite(rmse):
        reason = 'The fitted window is empty or contains non-finite values.'
    elif missing_origin:
        reason = 'The cycle baseline is unavailable.'
    elif not np.isfinite(scale):
        reason = (f'The fitted {sck_phase.lower()} needs at least three observations.'
                  if sck_phase else 'The association response span is unavailable.')
    elif scale <= min_response:
        flag = 'low_signal'
        response = {'Association': 'total association response',
                    'Dissociation': 'dissociation start response'}.get(sck_phase, 'association response span')
        reason = f'The {response} is at or below the minimum.'
    elif min_signal_to_noise and np.isnan(noise):
        reason = 'The fitted phase needs at least four points and a finite noise estimate.'
    elif signal_to_noise < min_signal_to_noise:
        flag, reason = 'low_signal', 'The signal-to-noise ratio is below the minimum.'
    else:
        return rmse / scale * 100, signal_to_noise, None, None
    return np.nan, signal_to_noise, flag, reason


def _rmse_flag(percent, warn, fail):
    """The warning range includes both thresholds."""
    if fail is not None and percent > fail:
        return 'fail'
    return 'warn' if percent >= warn else 'pass'


def steady_state_fit_errors(fit, config):
    """Measure residuals relative to each Smax group's largest fitted observation."""
    columns = ['Smax_ID', 'Fitted points', 'Distinct positive concentrations',
               'Maximum observed response', 'RMSE', 'Normalised RMSE (%)', 'Flag', 'Reason']
    if fit.signal_ss_fit is None:
        return pd.DataFrame(columns=columns)

    groups = []
    for group, doses, observed, predicted in zip(
            np.unique(fit.smax_id), fit.lig_conc_lst_per_id, fit.signal_ss, fit.signal_ss_fit, strict=True):
        doses = np.asarray(doses, dtype=float)
        observed = np.asarray(observed, dtype=float)
        predicted = np.asarray(predicted, dtype=float)
        if observed.shape != predicted.shape or observed.shape != doses.shape:
            raise ValueError('Steady-state predictions do not match the fitted observations.')
        # The fitter restores excluded curves to their original positions with NaN predictions.
        keep = ~np.isnan(predicted)
        groups.append((group, doses[keep], observed[keep], predicted[keep]))

    distinct = _steady_state_dose_groups([doses for _, doses, _, _ in groups])
    n = sum(len(y) for _, _, y, _ in groups)
    k = getattr(fit, 'fit_parameter_count', None)
    if k is None and fit.params is not None:
        k = len(fit.params)

    rows = []
    for (group, doses, observed, predicted), levels in zip(groups, distinct, strict=True):
        maximum = float(np.max(observed)) if observed.size else np.nan
        rmse = float(np.sqrt(np.mean((observed - predicted) ** 2))) if observed.size else np.nan
        percent, flag, reason = np.nan, 'not_evaluated', None
        if not np.isfinite(rmse) or not np.isfinite(doses).all():
            reason = 'The fitted group is empty or contains non-finite values.'
        elif len(levels) < 3:
            reason = 'Fewer than three distinct positive concentrations in this Smax group.'
        elif k is None or n <= k:
            reason = 'The fit needs more observations than fitted parameters.'
        elif maximum <= config.rmse_min_response:
            flag, reason = 'low_signal', 'The maximum observed response is at or below the minimum.'
        else:
            percent = rmse / maximum * 100
            flag = _rmse_flag(percent, config.rmse_warn_threshold_percent, config.rmse_fail_threshold_percent)
        rows.append((group, len(observed), len(levels), maximum, rmse, percent, flag, reason))
    return pd.DataFrame(rows, columns=columns)


def kinetics_fit_errors(fit, threshold_percent, min_response, fail_threshold_percent, min_signal_to_noise):
    """
    Measure and flag the residual error of each trace in each fitted step.

    Only the fitted points count: those left out by trim_time, or by the time limit
    of a dissociation fit, are ignored in the residuals. SCK phases use the total
    observed response relative to the original cycle baseline. Independent traces
    use their association span for both phases.

    Parameters
    ----------
    fit : KineticsFitter
        Surface fitting whose active kinetics fit is checked.
    threshold_percent : float
        Normalised RMSE, in percent, from which a step warns.
    min_response : float
        Steps whose reference response is at or below this value, in signal units, are
        not scored.
    fail_threshold_percent : float or None
        Normalised RMSE, in percent, above which a step fails. With None, steps
        warn but never fail.
    min_signal_to_noise : float
        Steps whose reference response divided by the noise is below this value are not
        scored. With 0, the noise is ignored.

    Returns
    -------
    pandas.DataFrame
        One row per trace and fitted step, empty without a kinetics fit, with the
        columns:

        - Trace: number of the trace, from 1.
        - Phase: 'Association' or 'Dissociation'.
        - Analyte_concentration_micromolar: analyte concentration of the trace.
        - Fitted points: number of points used by the fit.
        - RMSE: root mean square error of the fit, in signal units.
        - Association response span: incremental association response.
        - Estimated noise: median absolute deviation of the successive residual
          differences, scaled to a standard deviation and divided by sqrt(2). NaN
          with fewer than 4 fitted points.
        - Signal / noise: reference response divided by the noise. NaN if the noise is 0
          or NaN.
        - Normalised RMSE (%): RMSE as a percentage of the reference response. NaN if the
          step was not scored.
        - Flag: 'pass', 'warn' or 'fail' for the scored steps, 'low_signal' if the
          response or the signal-to-noise ratio is too low, and 'not_evaluated' if
          the error, the reference response or the noise is not available.
        - Reason: why the step was not scored, missing for the scored steps.
        - Normalisation response: denominator for nRMSE and signal to noise.
        - Normalisation source: how the reference response was measured.
        - Incremental nRMSE (%): SCK association RMSE relative to the incremental
          span, subject to its own signal checks. Diagnostic only.
        - Incremental reference: starting level used for the SCK association span.
    """
    disso_times = getattr(fit, 'time_disso_lst_subset', fit.time_disso_lst)
    disso_signals = getattr(fit, 'disso_lst_subset', fit.disso_lst)
    steps = [('Association', fit.time_assoc_lst, fit.assoc_lst, fit.signal_assoc_fit),
             ('Dissociation', disso_times, disso_signals, fit.signal_disso_fit)]
    tails, origins = _sck_rmse_references(fit)
    spans = _association_spans(fit, tails, origins)

    rows = []
    for phase, times, signals, fits in steps:
        if fits is None:
            continue
        for i, (time, signal, fitted) in enumerate(zip(times, signals, fits)):
            # Score only the observation range covered by the predictions.
            time = np.asarray(time, dtype=float)[:len(fitted)]
            observed = np.asarray(signal, dtype=float)[:len(fitted)]
            keep = observed_mask(time, observed, fit.trim_time)
            observed = observed[keep]
            residuals = observed - np.asarray(fitted)[keep]

            rmse = float(np.sqrt(np.mean(residuals ** 2))) if len(residuals) else np.nan
            noise = successive_noise(residuals)
            scale, source = spans[i], 'Association span'
            incremental, reference = np.nan, None
            missing_origin = False
            sck_phase = phase if i in origins else None
            if sck_phase:
                baseline, recorded = origins[i]
                missing_origin = not np.isfinite(baseline)
                origin = 'recorded baseline' if recorded else 'first association sample'
                if sck_phase == 'Dissociation':
                    source = f'Dissociation start from {origin}'
                    scale = float(abs(np.median(observed[:3]) - baseline)) if len(observed) >= 3 else np.nan
                else:
                    source = f'Total association response from {origin}'
                    scale = _association_magnitude(observed, baseline)
                    reference = 'Previous wash tail' if i in tails else 'First association readings'
                    incremental, *_ = _phase_nrmse(rmse, spans[i], noise, min_response, min_signal_to_noise)
                if missing_origin:
                    source = 'Unavailable cycle baseline'

            percent, signal_to_noise, flag, reason = _phase_nrmse(
                rmse, scale, noise, min_response, min_signal_to_noise,
                sck_phase=sck_phase, missing_origin=missing_origin)
            if flag is None:
                flag = _rmse_flag(percent, threshold_percent, fail_threshold_percent)

            rows.append((i + 1, phase, float(fit.lig_conc_lst[i]), len(residuals), rmse, spans[i], noise,
                         signal_to_noise, percent, flag, reason, scale, source, incremental, reference))

    return pd.DataFrame(rows, columns=[
        'Trace', 'Phase', 'Analyte_concentration_micromolar', 'Fitted points', 'RMSE',
        'Association response span', 'Estimated noise', 'Signal / noise', 'Normalised RMSE (%)',
        'Flag', 'Reason', 'Normalisation response', 'Normalisation source',
        'Incremental nRMSE (%)', 'Incremental reference'])


def flagged_curves(errors):
    """
    List the curves that warn or fail, with the steps that triggered it.

    Parameters
    ----------
    errors : pandas.DataFrame
        Table returned by kinetics_fit_errors.

    Returns
    -------
    list of dict
        One entry per curve with at least one step flagged 'warn' or 'fail', with:

        - 'Trace': number of the trace, from 1.
        - 'Analyte_concentration_micromolar': analyte concentration of the trace.
        - 'Flag': 'fail' if any step fails, 'warn' otherwise.
        - 'Phases': list with the Phase, Flag and Normalised RMSE (%) of each step
          that warns or fails.
    """
    curves = []
    for trace, rows in errors[errors['Flag'].isin(['warn', 'fail'])].groupby('Trace'):
        curves.append({
            'Trace': int(trace),
            'Analyte_concentration_micromolar': float(rows['Analyte_concentration_micromolar'].iloc[0]),
            'Flag': 'fail' if 'fail' in set(rows['Flag']) else 'warn',
            'Phases': rows[['Phase', 'Flag', 'Normalised RMSE (%)']].to_dict('records'),
        })
    return curves


def points_before(reached):
    """
    Count the points before a condition is met for two points in a row.

    Two points are needed so that a single noisy point does not decide it.

    Parameters
    ----------
    reached : np.ndarray
        Boolean array, True for the points that meet the condition.

    Returns
    -------
    int or float
        Number of points before the first pair, NaN if there is none.
    """
    pairs = np.flatnonzero(reached[:-1] & reached[1:])
    return pairs[0] if len(pairs) else np.nan


def _dose_association_end(fit, indices):
    """Return the median association end across replicates of one dose.

    Use up to five final responses with finite timestamps and values per
    trace. Ignore empty traces and return NaN when no trace has an endpoint.
    """
    ends = []
    for i in indices:
        time, response = _kinetic_phase_arrays(fit.time_assoc_lst, fit.assoc_lst, i)
        _, response = observed_pairs(time, response)
        if response.size:
            ends.append(np.median(response[-5:]))
    return np.median(ends) if ends else np.nan


# Added with AI assistance.
def dissociation_dose_order(fit, config=_DEFAULT_PREFIT_QC):
    """Check early dissociation dose order independently in each Smax group.

    Only multi-cycle data are compared. Within each group, start at the
    highest dose and consider lower doses in descending order. Select the
    first that meets the minimum concentration ratio and has a strictly
    lower association end. Use the median of each curve's last five finite
    association responses, then the median across replicates of the same
    dose in the group.

    Rebase each curve to its first dissociation point. Stop before the
    highest dose first loses the configured fraction of its measured drop
    (70% by default). Estimate the start and end from the first and last
    five dissociation points. For flat or rising endpoints use the configured
    fraction of the shared duration instead. Compare the two doses on a
    uniform grid, taking the median across replicates at each time.

    For each threshold, take the median of the high-dose response minus
    the lower-dose response plus the threshold times its absolute value.
    A nonnegative margin at 12% passes. Otherwise, a nonpositive margin
    at 30% fails and a positive one warns. Only a failure blocks kinetics.

    Parameters
    ----------
    fit : KineticsFitter
        Surface fitting with the curves to check. It does not need to be fitted.
    config : PreFitQCConfig, optional
        Settings for dose spacing, the comparison window and the two
        response thresholds. Defaults to the standard pre-fit settings.

    Returns
    -------
    dict
        With the keys:

        - 'flag': worst evaluated group flag ('fail', 'warn', 'pass' in
          descending order), or 'not_evaluated' if no group can be checked.
        - 'groups': list of individual results in fitter group order. Each
          has the same fields as the summary except 'groups'.
        - 'smax_id': zero-based ID of the first group with the overall flag.
          The remaining fields describe that group's comparison.
        - 'highest_concentration_micromolar': highest analyte concentration in the group, in µM.
        - 'comparison_concentration_micromolar': concentration it is compared with, in µM.
        - 'window_end_seconds': last included time in seconds from dissociation start.
        - 'median_response_difference': median over the compared time of the signal of the
          highest concentration minus the signal of the other one, before applying the tolerance.

        Values that were not calculated are None.
    """
    groups = [_group_dose_order(fit, group_id, curves, config)
              for group_id, curves in enumerate(_kinetic_trace_groups(fit))]
    priority = {'fail': 3, 'warn': 2, 'pass': 1, 'not_evaluated': 0}
    summary = max(groups, key=lambda group: priority[group['flag']], default=None)
    if summary is None:
        summary = _group_dose_order(fit, None, [], config)
    return {**summary, 'groups': groups}


def _dose_order_grid(traces, end):
    """Sample a shared interval at the smallest available in-window point count."""
    count = min(np.searchsorted(time, end, side='right') for time, _ in traces)
    return np.linspace(0, end, max(2, count))


def _dose_order_response(traces, grid):
    """Return the median across replicate responses at each elapsed time."""
    return np.median([np.interp(grid, time, response) for time, response in traces], axis=0)


def _dose_order_window_end(higher_traces, shared_end, config):
    """Find the last usable time strictly before the first high-dose loss crossing.

    Measure the drop over the full high-dose dissociation, independent of
    the lower dose's duration. Use the observed times for a single trace
    and a common grid over the high-dose replicates' overlap otherwise.
    Use up to five points per endpoint without overlapping the two ends.
    Return None if fewer than two points precede the crossing. A nonpositive
    drop has no loss crossing, so retain the time-based window in that case.
    """
    if len(higher_traces) == 1:
        time, response = higher_traces[0]
    else:
        time = _dose_order_grid(higher_traces, min(t[-1] for t, _ in higher_traces))
        response = _dose_order_response(higher_traces, time)

    n = min(5, len(response) // 2)
    start, end = np.median(response[:n]), np.median(response[-n:])
    if start <= end:
        return shared_end * config.dose_order_window_fraction

    loss = config.dose_order_loss_fraction * (start - end)
    stop = np.flatnonzero(start - response >= loss)[0]
    if stop < 2:
        return None
    return min(shared_end, time[stop - 1])


def _dose_order_flag(higher, lower, config):
    """Score both thresholds on the same grid, allowing for roundoff at equality."""
    scale = np.abs(lower)
    roundoff = 8 * np.finfo(float).eps * np.median(scale)
    pass_limit = lower - config.dose_order_response_tolerance * scale
    if np.median(higher - pass_limit) >= -roundoff:
        return 'pass'
    fail_limit = lower - config.dose_order_fail_threshold * scale
    return 'fail' if np.median(higher - fail_limit) <= roundoff else 'warn'


def _group_dose_order(fit, group_id, curves, config):
    """Compare doses using only the (trace index, concentration) pairs in one Smax group."""
    result = {
        'flag': 'not_evaluated',
        'smax_id': group_id,
        'highest_concentration_micromolar': None,
        'comparison_concentration_micromolar': None,
        'window_end_seconds': None,
        'median_response_difference': None,
    }
    if fit.is_single_cycle or fit.disso_lst is None or fit.time_disso_lst is None:
        return result

    by_dose = {}
    for i, dose in curves:
        if dose is None:
            continue
        dose = float(dose)
        if np.isfinite(dose) and dose > 0:
            by_dose.setdefault(dose, []).append(i)
    if len(by_dose) < 2:
        return result
    higher, *lower_doses = sorted(by_dose, reverse=True)
    result['highest_concentration_micromolar'] = higher
    higher_end = _dose_association_end(fit, by_dose[higher])
    if not np.isfinite(higher_end):
        return result
    for lower in lower_doses:
        if lower > higher / config.dose_order_min_concentration_ratio:
            continue
        lower_end = _dose_association_end(fit, by_dose[lower])
        if lower_end < higher_end:
            break
    else:
        return result
    result['comparison_concentration_micromolar'] = lower

    traces = {lower: [], higher: []}
    for dose in traces:
        for i in by_dose[dose]:
            time, response = _kinetic_phase_arrays(fit.time_disso_lst, fit.disso_lst, i)
            time, response = observed_pairs(time, response)
            if len(time) < 2 or not (np.diff(time) > 0).all():
                continue
            traces[dose].append((time - time[0], response))
    if not all(traces.values()):
        return result

    pair = traces[lower] + traces[higher]
    shared_end = min(time[-1] for time, _ in pair)
    window_end = _dose_order_window_end(traces[higher], shared_end, config)
    if window_end is None:
        return result
    grid = _dose_order_grid(pair, window_end)
    lower_response = _dose_order_response(traces[lower], grid)
    higher_response = _dose_order_response(traces[higher], grid)
    flag = _dose_order_flag(higher_response, lower_response, config)
    result.update(flag=flag, window_end_seconds=float(window_end),
                  median_response_difference=float(np.median(higher_response - lower_response)))
    return result


def dissociation_decays(fit, min_points, min_signal_to_noise, config=_DEFAULT_PREFIT_QC):
    """Measure how many points each curve takes to lose half of its signal, and flag it.

    The signal lost is the difference between the end of the association and the end
    of the dissociation. Using the association means that a signal that is gone before
    the first dissociation point still counts as a fast decay.

    Parameters
    ----------
    fit : KineticsFitter
        Surface fitting with the curves to check. It does not need to be fitted.
    min_points : int
        Dissociation points a curve must keep above half of the signal lost.
    min_signal_to_noise : float
        Curves that lose less than this multiple of the noise are not evaluated.
    config : PreFitQCConfig, optional
        Settings for the minimum decay and the slow-phase exception. Defaults
        to the standard pre-fit settings.

    Returns
    -------
    pandas.DataFrame
        One row per curve, empty without dissociation data, with the columns:

        - Curve: number of the curve, from 1.
        - Concentration [µM]: analyte concentration of the curve.
        - Association end: median of the last 5 association points.
        - Dissociation end: median of the last 5 dissociation points.
        - Noise: noise of the dissociation points.
        - Points above half: dissociation points before the signal falls below half of
          the signal lost, for two points in a row. Points left out by trim_time count
          as part of the dissociation. NaN if it never falls or was not evaluated.
        - Flag: 'warn' if there are fewer than min_points points above half and the
          loss reaches the configured fraction of the association end, unless enough
          slow decay remains after 4 * min_points points. 'pass' otherwise, and
          'not_evaluated' if the loss is too small compared with the noise or there
          are fewer than 10 dissociation points.
    """
    slow_loss = config.fast_dissociation_slow_phase_loss_fraction
    slow_loss_divisor = 1 / slow_loss if slow_loss else np.inf
    rows = []
    if fit.disso_lst is not None and len(fit.disso_lst):
        # Include missing curves so a lower dose cannot stand in for the highest dose.
        for i, (conc, assoc) in enumerate(zip(fit.lig_conc_lst, fit.assoc_lst)):
            assoc = np.asarray(assoc, dtype=float)
            _, disso = _kinetic_phase_arrays(fit.time_disso_lst, fit.disso_lst, i)
            start, end = np.median(assoc[-5:]), np.nan
            if len(disso):
                _, disso = observed_pairs(fit.time_disso_lst[i], disso)
            if not np.isfinite(assoc).all() or not np.isfinite(fit.time_assoc_lst[i]).all():
                _, observed = observed_pairs(fit.time_assoc_lst[i], assoc)
                start = np.median(observed[-5:]) if observed.size else np.nan
            points, flag, noise = np.nan, 'not_evaluated', successive_noise(disso)
            if len(disso) >= 10:
                end = np.median(disso[-5:])
                lost = start - end
                if lost > 0 and lost >= min_signal_to_noise * noise:
                    points = points_before(disso < end + lost / 2)
                    # A jump between steps can be most of a small loss, so a small loss never warns
                    fast = points < min_points and lost >= start * config.fast_dissociation_min_loss_fraction
                    later = disso[4 * min_points:][:5]
                    slow_phase = len(later) > 0 and np.median(later) - end >= start / slow_loss_divisor
                    flag = 'warn' if fast and not slow_phase else 'pass'
            rows.append((i + 1, conc, start, end, noise, points, flag))

    return pd.DataFrame(rows, columns=['Curve', 'Concentration [µM]', 'Association end', 'Dissociation end',
                                       'Noise', 'Points above half', 'Flag'])


def has_rising_dissociation(fit, association_checks, config=_DEFAULT_PREFIT_QC):
    """Detect a sustained rise during dissociation before any fitting.

    Use the highest concentration in multi-cycle data and the final injection
    in single-cycle data. If several curves share that dose or start time, any
    one can trigger the check. A curve needs an evaluable association and at
    least three samples in each comparison window. The rise between windows
    must meet both the configured noise multiple and the configured fraction
    of the end-of-association response.

    Parameters
    ----------
    fit : KineticsFitter
        Surface fitting with the measured association and dissociation traces.
    association_checks : pandas.DataFrame
        Association diagnostics in trace order. Uses the equilibrium flag,
        association end response, and, for multi-cycle data, concentration.
    config : PreFitQCConfig, optional
        Settings for the comparison windows and minimum rise. Defaults to the
        standard pre-fit settings.

    Returns
    -------
    bool
        True when any selected, evaluable curve has a sustained rise that
        meets both thresholds.
    """
    return 'fail' in _rising_dissociation_flags(fit, association_checks, config)


def _rising_dissociation_flags(fit, association_checks, config):
    """Retain the individual wash decisions, including unevaluable windows."""
    flags = ['not_evaluated'] * len(association_checks)
    if fit.time_disso_lst is None or fit.disso_lst is None:
        return flags

    if fit.is_single_cycle:
        cycle_id = getattr(fit, 'cycle_id', None)
        if cycle_id is None:
            starts = np.asarray([time[0] if len(time) else np.nan for time in fit.time_assoc_lst])
            if not np.isfinite(starts).any():
                return flags
            selected = starts == np.max(starts[np.isfinite(starts)])
        else:
            last_by_cycle = {cycle: i for i, cycle in enumerate(cycle_id) if cycle is not None}
            selected = np.isin(np.arange(len(cycle_id)), list(last_by_cycle.values()))
    else:
        doses = association_checks['Concentration [µM]']
        selected = doses == doses.max()

    evaluable = selected & (association_checks['Equilibrium flag'] != 'not_evaluated')
    for i in np.flatnonzero(evaluable):
        time, signal = _kinetic_phase_arrays(fit.time_disso_lst, fit.disso_lst, i)
        if time.ndim != 1 or time.shape != signal.shape or len(time) < 6:
            continue
        time, signal = observed_pairs(time, signal)
        if len(time) < 6 or not (np.diff(time) > 0).all():
            continue

        fraction = (time - time[0]) / (time[-1] - time[0])
        early = signal[_in_time_window(fraction, config.rising_dissociation_early_window)]
        late = signal[_in_time_window(fraction, config.rising_dissociation_late_window)]
        if len(early) < 3 or len(late) < 3:
            continue

        rise = np.median(late) - np.median(early)
        end = association_checks['Association end'].iloc[i]
        min_rise = config.rising_dissociation_response_fraction * end
        rising = rise >= min_rise and rise >= config.rising_dissociation_noise_multiplier * successive_noise(signal)
        flags[i] = 'fail' if rising else 'pass'
    return flags


def dissociation_baseline_flags(fit, config=_DEFAULT_PREFIT_QC):
    """Flag late dissociation that falls clearly below its baseline.

    Use the highest dose in multi-cycle data and the final injection per cycle
    in single-cycle data. The late dissociation is the median of the configured
    window, which needs at least three points. A drop must meet both the noise
    multiple and the fraction of the association end measured from baseline.
    A drop below a recorded baseline fails. A drop below a provisional reference
    warns.

    Parameters
    ----------
    fit : KineticsFitter
        Surface fitting with the curves to check. It needs a
        ``dissociation_baselines`` attribute with one entry per curve: None, or
        a (baseline, recorded) pair where recorded is True for a recorded
        baseline and False for a provisional reference.
    config : PreFitQCConfig, optional
        Settings for the late window and the two minimum-drop thresholds.
        Defaults to the standard pre-fit settings.

    Returns
    -------
    list of str
        One flag per curve: 'fail' for a drop below a recorded baseline, 'warn'
        for a drop below a provisional reference, 'pass' for a checked curve
        with a recorded baseline and no drop, and 'not_evaluated' otherwise.
    """
    flags = ['not_evaluated'] * len(fit.lig_conc_lst)
    references = getattr(fit, 'dissociation_baselines', None)
    if references is None or fit.time_disso_lst is None or fit.disso_lst is None:
        return flags

    highest = max(fit.lig_conc_lst, default=np.nan)
    for i, (dose, reference, assoc, time, response) in enumerate(zip(
        fit.lig_conc_lst, references, fit.assoc_lst, fit.time_disso_lst, fit.disso_lst
    )):
        if reference is None or (not fit.is_single_cycle and dose != highest):
            continue
        time, response = np.asarray(time, dtype=float), np.asarray(response, dtype=float)
        time, response = observed_pairs(time, response)
        if len(time) < 4 or not (np.diff(time) > 0).all():
            continue

        fraction = (time - time[0]) / (time[-1] - time[0])
        late = response[_in_time_window(fraction, config.below_baseline_window)]
        if len(late) < 3:
            continue
        baseline, recorded = reference
        if not np.isfinite(baseline):
            continue
        drop = baseline - np.median(late)
        _, assoc = observed_pairs(fit.time_assoc_lst[i], assoc)
        height = np.median(assoc[-5:]) - baseline if len(assoc) else np.nan
        min_drop = config.below_baseline_response_fraction * height
        if drop > 0 and drop >= min_drop and drop >= config.below_baseline_noise_multiplier * successive_noise(response):
            flags[i] = 'fail' if recorded else 'warn'
        elif recorded:
            flags[i] = 'pass'

    return flags


def association_equilibria(fit, min_signal_to_noise, max_slope):
    """
    Check whether each association curve has levelled off, and how fast it rises.

    The slope of the last 20% of the association is normalised by the duration of the
    association and by the signal at its end. A value of 0.5 means that the signal would
    change by 50% if that slope were kept for another whole association.

    Parameters
    ----------
    fit : KineticsFitter
        Surface fitting with the curves to check. It does not need to be fitted.
    min_signal_to_noise : float
        Curves whose association end is below this multiple of the noise are not
        evaluated.
    max_slope : float
        Largest normalised slope of a curve that has levelled off.

    Returns
    -------
    pandas.DataFrame
        One row per curve, with the columns:

        - Curve: number of the curve, from 1.
        - Concentration [µM]: analyte concentration of the curve.
        - Valid association points: distinct positive elapsed times with finite
          responses after trimming.
        - Untrimmed association points: the same count before kinetic trimming.
        - Association end: median of the last 5 association points.
        - Association noise: noise of the association points.
        - Normalised slope: absolute normalised slope at the end of the association. NaN if
          it was not evaluated.
        - Slope error: standard error of the normalised slope caused by the noise.
        - Points to half: association points before the signal reaches half of the
          association end, for two points in a row. In single-cycle data, each injection
          starts on the signal left by the earlier ones, so it is the points before the
          signal reaches half-way from the first association point to the association
          end. NaN if it was not evaluated, and in single-cycle data also if that rise is
          below min_signal_to_noise times the noise.
        - Equilibrium flag: 'warn' if the normalised slope is above max_slope by more than
          its error, 'pass' if it is not, and 'not_evaluated' if the signal is too low or
          there are fewer than 10 association points.
    """
    rows = []
    for i, (conc, time, assoc) in enumerate(zip(fit.lig_conc_lst, fit.time_assoc_lst, fit.assoc_lst)):
        time, assoc = observed_pairs(time, assoc)
        elapsed = time - phase_origin(fit.time_assoc_lst[i]) if time.size else time
        positive = np.unique(elapsed[elapsed > 0])
        count = np.count_nonzero(positive >= fit.trim_time)
        end = noise = slope = error = points = np.nan
        flag = 'not_evaluated'
        if len(assoc) >= 10:
            end, noise = np.median(assoc[-5:]), successive_noise(assoc)
            n = max(len(assoc) // 5, 3)
            last = time[-n:]
            if end > 0 and end >= min_signal_to_noise * noise and np.ptp(last) > 0:
                scale = (time[-1] - time[0]) / end
                slope = abs(np.polyfit(last, assoc[-n:], 1)[0]) * scale
                error = noise / (np.std(last) * np.sqrt(n)) * scale
                flag = 'warn' if slope - error > max_slope else 'pass'
                # In single-cycle data, an injection starts on the signal left by the earlier ones
                start = assoc[0] if fit.is_single_cycle else 0.0
                if end - start >= min_signal_to_noise * noise:
                    points = points_before(assoc > (start + end) / 2)
        rows.append((i + 1, conc, end, noise, slope, error, points, flag, count, positive.size))

    return pd.DataFrame(rows, columns=['Curve', 'Concentration [µM]', 'Association end', 'Association noise',
                                       'Normalised slope', 'Slope error', 'Points to half',
                                       'Equilibrium flag', 'Valid association points',
                                       'Untrimmed association points'])



def plateau_saturation(curves, smax_id, limit):
    """
    Check whether all the curves are close to saturation, without estimating the Kd.

    The saturation ratio is the plateau of the lowest concentration divided by the plateau
    of the highest one, within each Smax group. Close to 1 means that all the curves are
    saturated: the Kd is then below the concentrations, and a steady-state fit can only give
    an upper limit. A curve with more than one binding site still passes if one of its sites
    saturates within the concentrations.

    Only curves passing the equilibrium check contribute to the saturation ratio.
    The plateau of a curve is its association end. With replicates of a
    concentration, their median plateau is used.

    Parameters
    ----------
    curves : pandas.DataFrame
        One row per curve, in the order of the fitting, with the columns Concentration [µM],
        Association end (median of the last 5 association points) and Equilibrium flag, as
        returned by association_equilibria. Only positive concentrations with equilibrium
        flag 'pass' are used.
    smax_id : array-like
        Smax group of each curve, in the same order.
    limit : float
        Saturation ratio from which a group is flagged as 'saturated'.

    Returns
    -------
    pandas.DataFrame
        One row per Smax group, with the columns:

        - Smax group: the Smax ID of the group.
        - Lowest concentration [µM] and Highest concentration [µM]: the concentrations that
          were compared. NaN if not evaluated.
        - Saturation ratio: plateau of the lowest concentration divided by the plateau of the
          highest one. NaN if not evaluated.
        - Flag: 'saturated' if the saturation ratio is at least limit, 'pass' if it is not,
          and 'not_evaluated' if fewer than two concentrations are used or the plateau of the
          highest one is not positive.
    """
    smax_id = np.asarray(smax_id)
    used = ((curves['Equilibrium flag'] == 'pass') & (curves['Concentration [µM]'] > 0)).to_numpy()

    rows = []
    for group in pd.unique(smax_id):
        plateaus = curves[used & (smax_id == group)].groupby('Concentration [µM]')['Association end'].median()
        low = high = ratio = np.nan
        flag = 'not_evaluated'
        if len(plateaus) >= 2 and plateaus.iloc[-1] > 0:
            low, high = plateaus.index[0], plateaus.index[-1]
            ratio = plateaus.iloc[0] / plateaus.iloc[-1]
            flag = 'saturated' if ratio >= limit else 'pass'
        rows.append((group, low, high, ratio, flag))

    return pd.DataFrame(rows, columns=['Smax group', 'Lowest concentration [µM]', 'Highest concentration [µM]',
                                       'Saturation ratio', 'Flag'])
