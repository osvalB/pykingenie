"""Quality checks of the measured and fitted sensorgrams of a KineticsFitter."""

import numpy as np
import pandas as pd
from scipy.stats import median_abs_deviation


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


def inter_step_noise(time_assoc, assoc, time_disso, disso, window=20):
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

    Returns
    -------
    float
        Noise of the jump, in signal units. NaN if either step has fewer than 5
        usable points in the window.
    """
    boundary = time_disso[0]
    residuals = [_noise_residuals(time_assoc[::-1], assoc[::-1], boundary, window),
                 _noise_residuals(time_disso, disso, boundary, window)]
    if min(map(len, residuals)) < 5:
        return np.nan

    # Quantiles bound the memory needed for densely sampled steps
    quantiles = np.linspace(0, 1, 256)
    before, after = [np.quantile(r, quantiles) if len(r) > len(quantiles) else r for r in residuals]
    return float(median_abs_deviation(np.subtract.outer(after, before), axis=None, scale='normal'))


def inter_step_jumps(fit, threshold, noise_multiplier, noise_window):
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
            noise = inter_step_noise(time_assoc, assoc, time_disso, disso, noise_window)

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
    """
    Get the size of the association response of one trace.

    It is the 95th percentile of the absolute differences between the fitted
    association points and the baseline, which is the median of the first three
    association points (before trimming).

    Parameters
    ----------
    time : numpy.ndarray
        Time of the association points, in seconds.
    signal : numpy.ndarray
        Association signal, one value per time point.
    trim_time : float
        Seconds, from the first point, left out of the fit.

    Returns
    -------
    float
        Response span, in signal units. NaN if fewer than 3 points were fitted or if
        the signal contains NaN.
    """
    response = signal[time - time[0] >= trim_time]
    if len(response) < 3:
        return np.nan
    return float(np.percentile(np.abs(response - np.median(signal[:3])), 95))


def kinetics_fit_errors(fit, threshold_percent, min_response, fail_threshold_percent, min_signal_to_noise):
    """
    Measure and flag the residual error of each trace in each fitted step.

    Only the fitted points count: those left out by trim_time, or by the time limit
    of a dissociation fit, are ignored. The normalised RMSE divides the error by the
    association response span of the trace, which is used for both steps.

    Parameters
    ----------
    fit : KineticsFitter
        Surface fitting whose active kinetics fit is checked.
    threshold_percent : float
        Normalised RMSE, in percent, from which a step warns.
    min_response : float
        Steps whose response span is at or below this value, in signal units, are
        not scored.
    fail_threshold_percent : float or None
        Normalised RMSE, in percent, above which a step fails. With None, steps
        warn but never fail.
    min_signal_to_noise : float
        Steps whose response span divided by the noise is below this value are not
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
        - Association response span: size of the association response.
        - Estimated noise: median absolute deviation of the successive residual
          differences, scaled to a standard deviation and divided by sqrt(2). NaN
          with fewer than 4 fitted points.
        - Signal / noise: response span divided by the noise. NaN if the noise is 0
          or NaN.
        - Normalised RMSE (%): RMSE as a percentage of the response span. NaN if the
          step was not scored.
        - Flag: 'pass', 'warn' or 'fail' for the scored steps, 'low_signal' if the
          response or the signal-to-noise ratio is too low, and 'not_evaluated' if
          the error, the response span or the noise is not available.
        - Reason: why the step was not scored, missing for the scored steps.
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
            rmse = percent = np.nan
            if len(residuals):
                rmse = float(np.sqrt(np.mean(residuals ** 2)))
            noise = successive_noise(residuals)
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


def dissociation_decays(fit, min_points, min_signal_to_noise):
    """
    Measure how many points each curve takes to lose half of its signal, and flag it.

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
          curve loses at least half of the association end, 'pass' otherwise, and
          'not_evaluated' if the signal lost is too small compared with the noise, or if
          there are fewer than 10 dissociation points.
    """
    rows = []
    if fit.disso_lst is not None:
        for i, (conc, assoc, disso) in enumerate(zip(fit.lig_conc_lst, fit.assoc_lst, fit.disso_lst)):
            assoc, disso = np.asarray(assoc, dtype=float), np.asarray(disso, dtype=float)
            start, end = np.median(assoc[-5:]), np.nan
            points, flag, noise = np.nan, 'not_evaluated', successive_noise(disso)
            if len(disso) >= 10:
                end = np.median(disso[-5:])
                lost = start - end
                if lost > 0 and lost >= min_signal_to_noise * noise:
                    below = disso < end + lost / 2
                    # Two points in a row, so that a single noisy point does not decide it
                    falls = np.flatnonzero(below[:-1] & below[1:])
                    points = falls[0] if len(falls) else np.nan
                    # A jump between steps can be most of a small loss, so a small loss never warns
                    flag = 'warn' if points < min_points and lost >= start / 2 else 'pass'
            rows.append((i + 1, conc, start, end, noise, points, flag))

    return pd.DataFrame(rows, columns=['Curve', 'Concentration [µM]', 'Association end', 'Dissociation end',
                                       'Noise', 'Points above half', 'Flag'])


def _equilibrium_reached(assoc, end, noise):
    """
    Estimate the fraction of the equilibrium signal that an association curve reaches.

    The last 60% of the points are split into three blocks. The rise between the last two
    blocks, compared with the rise between the first two, tells how fast the curve levels
    off, and therefore how much signal is missing. Only the slowest phase is left by then,
    so curves with a fast and a slow phase are also described.

    Parameters
    ----------
    assoc : numpy.ndarray
        Association signal, evenly sampled, with at least 10 points.
    end : float
        Signal at the end of the association. It must be positive.
    noise : float
        Noise of each point, in signal units.

    Returns
    -------
    float
        Fraction from 0 to 1. It is 1 if the last rise is within the noise or below 1% of
        the signal, and 0 if the rise is not slowing down.
    """
    blocks = np.array_split(assoc[int(0.4 * len(assoc)):], 3)
    first, middle, last = [np.mean(block) for block in blocks]
    previous_rise, last_rise = middle - first, last - middle
    # A small drift on a plateau never slows down, so it must not count as binding
    if last_rise <= max(4 * noise * np.sqrt(2 / len(blocks[-1])), 0.01 * end):
        return 1.0
    if last_rise >= previous_rise:
        return 0.0
    # Each rise is a constant fraction of the previous one, so the missing ones add up to this
    plateau = last + last_rise ** 2 / (previous_rise - last_rise)
    return float(min(end / plateau, 1.0))


def association_equilibria(fit, min_signal_to_noise, min_equilibrium):
    """
    Measure how close each association curve gets to equilibrium, and flag it.

    The equilibrium signal is extrapolated from how the rise slows down in the last 60% of
    the association.

    Parameters
    ----------
    fit : KineticsFitter
        Surface fitting with the curves to check. It does not need to be fitted.
    min_signal_to_noise : float
        Curves whose association end is below this multiple of the noise are not
        evaluated.
    min_equilibrium : float
        Fraction of the equilibrium signal that a curve must reach, from 0 to 1.

    Returns
    -------
    pandas.DataFrame
        One row per curve, with the columns:

        - Curve: number of the curve, from 1.
        - Concentration [µM]: analyte concentration of the curve.
        - Association end: median of the last 5 association points.
        - Association noise: noise of the association points.
        - Equilibrium reached: estimated fraction of the equilibrium signal reached at
          the end of the association, from 0 to 1. NaN if it was not evaluated.
        - Equilibrium flag: 'pass' if the fraction is at least min_equilibrium, 'warn' if
          it is not, and 'not_evaluated' if the signal is too low or there are fewer than
          10 association points.
    """
    rows = []
    for i, (conc, assoc) in enumerate(zip(fit.lig_conc_lst, fit.assoc_lst)):
        assoc = np.asarray(assoc, dtype=float)
        end = noise = reached = np.nan
        flag = 'not_evaluated'
        if len(assoc) >= 10:
            end, noise = np.median(assoc[-5:]), successive_noise(assoc)
            if end > 0 and end >= min_signal_to_noise * noise:
                reached = _equilibrium_reached(assoc, end, noise)
                flag = 'pass' if reached >= min_equilibrium else 'warn'
        rows.append((i + 1, conc, end, noise, reached, flag))

    return pd.DataFrame(rows, columns=['Curve', 'Concentration [µM]', 'Association end', 'Association noise',
                                       'Equilibrium reached', 'Equilibrium flag'])
