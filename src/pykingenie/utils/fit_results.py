"""Data identity and statistics for saved kinetic fitting results."""

import hashlib

import numpy as np

from .observations import observed_mask, within_time_limit


def _validate_active_result(name, fit):
    """Identify the affected sample when a recorded fit no longer matches its inputs."""
    if getattr(fit, 'active_fit_result', None) is not None:
        try:
            fit.validate_fit_result()
        except ValueError as error:
            raise ValueError(f"{name}: {error}") from error


def _validate_plotted_fits(fittings, *, steady_state=False):
    """Check only the predictions used by this plot, before reading the plot data."""
    for name, fit in fittings.items():
        if steady_state:
            uses_fit = fit.signal_ss_fit is not None
            if not uses_fit and hasattr(fit, 'get_steady_state'):
                # The raw panel uses grouped doses and endpoint medians. These
                # can predate in-place edits even when no prediction is drawn.
                fit.get_steady_state()
        else:
            uses_fit = fit.signal_assoc_fit is not None or fit.signal_disso_fit is not None
        if uses_fit:
            _validate_active_result(name, fit)


def _hash_array(digest, value):
    """Hash the array shape and its contiguous little-endian float64 representation."""
    array = np.ascontiguousarray(value, dtype='<f8')
    digest.update(repr(array.shape).encode('ascii'))
    digest.update(array.tobytes())


def _cycle_label(value):
    """Keep composite labels intact and compare NumPy scalars by their Python values."""
    if isinstance(value, tuple):
        return tuple(_cycle_label(part) for part in value)
    return value.item() if isinstance(value, np.generic) else value


def surface_seed_fingerprint(fitter):
    """Identify the observations used for cached steady-state and Smax guesses.

    The dissociation seed is estimated afresh for each fit. Its timestamps
    and signals can be incomplete and are validated by that estimator.
    """
    digest = hashlib.sha256()
    for values in (fitter.lig_conc_lst, fitter.smax_id, fitter.is_single_cycle):
        _hash_array(digest, values)
    for signal in fitter.assoc_lst:
        _hash_array(digest, signal)
    for time in fitter.time_assoc_lst:
        _hash_array(digest, np.isfinite(time))
    return digest.hexdigest()


def fitting_data_fingerprint(fitter):
    """Identify numeric inputs, including trace order, Smax grouping and trimming.

    Hash values rather than Python container types, so converting a list to an
    equivalent array does not invalidate a fit. Display names are excluded.
    """
    digest = hashlib.sha256()
    for name in (
        'assoc_lst', 'disso_lst', 'time_assoc_lst', 'time_disso_lst',
        'lig_conc_lst', 'lig_conc', 'prot_conc', 'smax_id', 'is_single_cycle', 'trim_time',
    ):
        digest.update(name.encode('ascii'))
        value = getattr(fitter, name, None)
        if value is None:
            digest.update(b'None')
        elif name in ('assoc_lst', 'disso_lst', 'time_assoc_lst', 'time_disso_lst'):
            digest.update(str(len(value)).encode('ascii'))
            for trace in value:
                _hash_array(digest, trace)
        else:
            _hash_array(digest, value)
    # Preserve the original fingerprint format for inputs without explicit cycles.
    cycle_id = getattr(fitter, 'cycle_id', None)
    if cycle_id is not None:
        digest.update(b'cycle_id')
        digest.update(repr(_cycle_label(tuple(cycle_id))).encode('utf-8'))
    cycle_transitions = getattr(fitter, 'cycle_transitions', None)
    if cycle_transitions is not None:
        digest.update(b'cycle_transitions')
        digest.update(repr(cycle_transitions).encode('utf-8'))
    phase_switches = getattr(fitter, 'phase_switches', None)
    if phase_switches is not None:
        digest.update(b'phase_switches')
        digest.update(repr(phase_switches).encode('utf-8'))
    association_delays = getattr(fitter, 'association_delays', None)
    if association_delays is not None:
        digest.update(b'association_delays')
        _hash_array(digest, association_delays)
    initial_state_traces = getattr(fitter, 'initial_state_traces', ())
    if len(initial_state_traces):
        digest.update(b'initial_state_traces')
        _hash_array(digest, initial_state_traces)
    return digest.hexdigest()


def dissociation_window(signal, time, time_limit):
    """Select each trace's fitted time range before the initial trim."""
    time = np.asarray(time)
    signal = np.asarray(signal)
    if time_limit > 0 and time.size:
        keep = within_time_limit(time, time_limit)
        return signal[keep], time[keep]
    return signal, time


def saved_fit_residuals(fitter, state):
    """Return RSS, observation count and identity for exactly the fitted points.

    Missing or non-finite predictions are rejected instead of silently scoring
    a different set of observations. Dissociation-only time limits are applied
    to the current, validated raw inputs.
    """
    digest = hashlib.sha256()
    rss = 0.0
    n = 0
    for phase, prediction_name, signals_name, times_name in (
        ('steady_state', 'signal_ss_fit', 'signal_ss', 'lig_conc_lst_per_id'),
        ('association', 'signal_assoc_fit', 'assoc_lst', 'time_assoc_lst'),
        ('dissociation', 'signal_disso_fit', 'disso_lst', 'time_disso_lst'),
    ):
        predictions = state.get(prediction_name)
        if predictions is None:
            continue
        if phase == 'steady_state':
            signals, times = state.get(signals_name), state.get(times_name)
        elif phase == 'dissociation' and state.get('fit_model') == 'one_site_dissociation':
            signals, times = fitter._dissociation_observations()
        else:
            signals = getattr(fitter, signals_name, None)
            times = getattr(fitter, times_name, None)
        if signals is None or times is None or not (len(predictions) == len(signals) == len(times)):
            raise ValueError(f'Saved {phase} predictions do not match the observed traces.')

        digest.update(phase.encode('ascii'))
        digest.update(str(len(signals)).encode('ascii'))
        for observed, time, predicted in zip(signals, times, predictions):
            if predicted is None:
                raise ValueError(f'Saved {phase} fit has missing predictions.')
            observed = np.asarray(observed, dtype=float)
            time = np.asarray(time, dtype=float)
            predicted = np.asarray(predicted, dtype=float)
            if phase == 'dissociation':
                time_limit = state['fit_settings'].get('time_limit', 0)
                observed, time = dissociation_window(observed, time, time_limit)
            if observed.shape != predicted.shape or time.shape != observed.shape:
                raise ValueError(f'Saved {phase} predictions do not match the fitted time range.')
            if phase == 'steady_state':
                # Curves left out of the fit have no prediction
                keep = np.isfinite(predicted)
                observed, predicted, time = observed[keep], predicted[keep], time[keep]
            if phase != 'steady_state':
                trim_time = getattr(fitter, 'trim_time', 0)
                keep = observed_mask(time, observed, trim_time)
                observed, predicted, time = observed[keep], predicted[keep], time[keep]
            if (phase == 'dissociation' and state['fit_model'] == 'one_site_dissociation'
                    and not np.any(observed) and np.isnan(predicted).all()):
                # All-zero retained responses have no fitted amplitude.
                continue
            if not (np.isfinite(observed).all() and np.isfinite(predicted).all() and
                    np.isfinite(time).all()):
                raise ValueError(f'Saved {phase} fit contains non-finite observations or predictions.')
            _hash_array(digest, time)
            _hash_array(digest, observed)
            residuals = observed - predicted
            rss += float(np.sum(residuals ** 2))
            n += observed.size

    if not n:
        raise ValueError('Saved fit has no fitted observations to compare.')
    return rss, n, digest.hexdigest()


def saved_fit_statistics(rss, n, k):
    """Unweighted reduced chi squared and Bayesian information criterion.

    BIC = n*log(RSS/n) + k*log(n). A perfect fit has BIC = -infinity.
    Positive residual degrees of freedom are required for comparison.
    """
    if n <= k:
        raise ValueError('Fit comparison requires more observations than fitted parameters (n > k).')
    if not np.isfinite(rss) or rss < 0:
        raise ValueError('Fit comparison requires a finite, non-negative residual sum of squares.')
    redchi = rss / (n - k)
    bic = -np.inf if rss == 0 else n * np.log(rss / n) + k * np.log(n)
    return redchi, bic
