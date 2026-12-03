"""Quality checks of the measured and fitted sensorgrams of a KineticsFitter."""

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy.stats import median_abs_deviation


def _noise_residuals(time, signal, boundary, window, correction_npoints):
    """Fluctuations of one step near the transition. Points are ordered from it outward."""
    excluded = 2 if correction_npoints is None else correction_npoints
    offsets, signal = time[excluded:] - boundary, signal[excluded:]
    nearby = np.abs(offsets) <= window
    offsets, signal = offsets[nearby], signal[nearby]

    if correction_npoints is None:
        finite = np.isfinite(signal)
        offsets, signal = offsets[finite], signal[finite]
        if len(signal) < 5 or offsets[0] == offsets[-1]:
            return np.array([])
        return signal - np.polyval(np.polyfit(offsets, signal, 1), offsets)

    if len(signal) < correction_npoints:
        return np.array([])
    # The correction matches the means of correction_npoints points, so each
    # endpoint keeps its deviation from the mean of its window.
    windows = sliding_window_view(signal, correction_npoints)
    residuals = windows[:, 0] - windows.mean(axis=1)
    residuals = residuals[np.isfinite(residuals)]
    return residuals - np.median(residuals) if len(residuals) else residuals


def inter_step_noise(time_assoc, assoc, time_disso, disso, window=20, correction_npoints=None):
    """
    Noise of the jump between the last association and first dissociation points.

    It is the scaled median absolute deviation of the differences between the
    fluctuations on both sides of the transition. The points nearest to it (2 per
    step, or correction_npoints) are left out.

    Parameters
    ----------
    time_assoc, assoc, time_disso, disso : numpy.ndarray
        Time and signal of both steps.
    window : float, optional
        Seconds of each step used to estimate the noise. Default is 20.
    correction_npoints : int or None, optional
        Points per step averaged by the inter-step correction, None if the traces
        were not corrected.

    Returns
    -------
    float
        NaN if there are fewer than 5 fluctuations in a step. 0 after a one-point
        correction, which matches both endpoints exactly.
    """
    if correction_npoints == 1:
        return 0.0

    boundary = time_disso[0]
    residuals = [_noise_residuals(time_assoc[::-1], assoc[::-1], boundary, window, correction_npoints),
                 _noise_residuals(time_disso, disso, boundary, window, correction_npoints)]
    if min(map(len, residuals)) < 5:
        return np.nan

    # Quantiles bound the memory needed for densely sampled steps
    quantiles = np.linspace(0, 1, 256)
    before, after = [np.quantile(r, quantiles) if len(r) > len(quantiles) else r for r in residuals]
    return float(median_abs_deviation(np.subtract.outer(after, before), axis=None, scale='normal'))


def inter_step_jumps(fit, threshold, noise_multiplier, noise_window, correction_npoints):
    """
    Jump between association and dissociation of each trace.

    See KineticsAnalyzer.check_inter_step_correction for the parameters and the
    meaning of the flags.

    Returns
    -------
    pandas.DataFrame
        One row per trace.
    """
    n = len(fit.assoc_lst)
    time_disso_lst = [[]] * n if fit.disso_lst is None else fit.time_disso_lst
    disso_lst = [[]] * n if fit.disso_lst is None else fit.disso_lst

    rows = []
    for i, steps in enumerate(zip(fit.time_assoc_lst, fit.assoc_lst, time_disso_lst, disso_lst)):
        time_assoc, assoc, time_disso, disso = [np.asarray(x, dtype=float) for x in steps]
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


def _response_span(time, signal, trim_time):
    """95th percentile of the distances between the fitted association and its first 3 points."""
    response = signal[time - time[0] >= trim_time]
    if len(response) < 3:
        return np.nan
    return float(np.percentile(np.abs(response - np.median(signal[:3])), 95))


def kinetics_fit_errors(fit, threshold_percent, min_response, fail_threshold_percent, min_signal_to_noise):
    """
    Residual error of each trace in each fitted step.

    See KineticsAnalyzer.check_kinetics_fit_rmse for the parameters and the meaning
    of the flags.

    Returns
    -------
    pandas.DataFrame
        One row per trace and fitted step, empty without a kinetics fit.
    """
    steps = [('Association', fit.time_assoc_lst, fit.assoc_lst, fit.signal_assoc_fit),
             ('Dissociation', fit.time_disso_lst, fit.disso_lst, fit.signal_disso_fit)]
    spans = [_response_span(np.asarray(t, dtype=float), np.asarray(y, dtype=float), fit.trim_time)
             for t, y in zip(fit.time_assoc_lst, fit.assoc_lst)]

    rows = []
    for phase, times, signals, fits in steps:
        if fits is None:
            continue
        for i, (time, signal, fitted) in enumerate(zip(times, signals, fits)):
            # A dissociation fit with a time limit only predicts the first points
            time = np.asarray(time, dtype=float)[:len(fitted)]
            residuals = np.asarray(signal, dtype=float)[:len(fitted)] - fitted
            residuals = residuals[time - time[0] >= fit.trim_time]

            span = spans[i]
            rmse = noise = percent = np.nan
            if len(residuals):
                rmse = float(np.sqrt(np.mean(residuals ** 2)))
            if len(residuals) >= 4:
                noise = float(median_abs_deviation(np.diff(residuals), scale='normal') / np.sqrt(2))
            signal_to_noise = span / noise if noise > 0 else np.nan

            flag, reason = 'not_evaluated', None
            if not np.isfinite(rmse):
                reason = 'The fitted window is empty or contains non-finite values.'
            elif not np.isfinite(span):
                reason = 'The association response span is unavailable.'
            elif span <= min_response:
                flag, reason = 'low_signal', 'The association response span is at or below the minimum.'
            elif min_signal_to_noise and np.isnan(noise):
                reason = 'The fitted phase needs at least four points and a finite noise estimate.'
            elif signal_to_noise < min_signal_to_noise:
                flag, reason = 'low_signal', 'The signal-to-noise ratio is below the minimum.'
            else:
                percent = rmse / span * 100
                if fail_threshold_percent is not None and percent > fail_threshold_percent:
                    flag = 'fail'
                else:
                    flag = 'warn' if percent >= threshold_percent else 'pass'

            rows.append((i + 1, phase, float(fit.lig_conc_lst[i]), len(residuals), rmse, span, noise,
                         signal_to_noise, percent, flag, reason))

    return pd.DataFrame(rows, columns=[
        'Trace', 'Phase', 'Analyte_concentration_micromolar', 'Fitted points', 'RMSE',
        'Association response span', 'Estimated noise', 'Signal / noise', 'Normalised RMSE (%)',
        'Flag', 'Reason'])


def flagged_curves(errors):
    """List the curves that warn or fail in a kinetics_fit_errors table, with the steps that did."""
    curves = []
    for trace, rows in errors[errors['Flag'].isin(['warn', 'fail'])].groupby('Trace'):
        curves.append({
            'Trace': int(trace),
            'Analyte_concentration_micromolar': float(rows['Analyte_concentration_micromolar'].iloc[0]),
            'Flag': 'fail' if 'fail' in set(rows['Flag']) else 'warn',
            'Phases': rows[['Phase', 'Flag', 'Normalised RMSE (%)']].to_dict('records'),
        })
    return curves
