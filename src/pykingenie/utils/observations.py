"""Select measured time-response pairs without moving the phase origin."""

import numpy as np


def phase_edges(time):
    """Return the first and last finite timestamps in acquisition order, or two Nones."""
    if time is None or not len(time):
        return None, None
    if np.isfinite(time[0]) and np.isfinite(time[-1]):
        return time[0], time[-1]
    times = np.asarray(time, dtype=float)
    valid = np.flatnonzero(np.isfinite(times))
    if not valid.size:
        return None, None
    return times[valid[0]], times[valid[-1]]


def phase_origin(time):
    """Use the first recorded timestamp, even when its response is missing."""
    start, _ = phase_edges(time)
    if start is None:
        raise ValueError("No finite timestamps in phase.")
    return start


def time_mask(time, trim_time):
    """Apply the trim to elapsed time, excluding unrecorded timestamps."""
    time = np.asarray(time, dtype=float)
    keep = np.isfinite(time)
    if trim_time and keep.any():
        keep &= time - time[keep.argmax()] >= trim_time
    return keep


def within_time_limit(time, limit):
    """Select the measured interval without letting a missing clock drop the trace."""
    valid = np.isfinite(time)
    if not valid.any():
        return valid
    return valid & (time < np.min(time[valid]) + limit)


def observed_mask(time, signal, trim_time=0):
    """Keep finite pairs after trimming relative to the original phase clock."""
    time = np.asarray(time, dtype=float)
    signal = np.asarray(signal, dtype=float)
    if time.ndim != 1 or time.shape != signal.shape:
        raise ValueError("Each response must have a matching time.")
    return time_mask(time, trim_time) & np.isfinite(signal)


def observed_pairs(time, signal):
    """Return only the recorded finite pairs in their original order."""
    time, signal = np.asarray(time, dtype=float), np.asarray(signal, dtype=float)
    if time.ndim != 1 or time.shape != signal.shape:
        return np.empty(0), np.empty(0)
    keep = observed_mask(time, signal)
    return time[keep], signal[keep]


def observation_masks(times, signals, trim_time):
    """Build per-phase masks, preserving the unmasked fast path for complete data."""
    if times is None or signals is None:
        return None
    masks = [observed_mask(t, y, trim_time) for t, y in zip(times, signals, strict=True)]
    return masks if trim_time or any(not mask.all() for mask in masks) else None
