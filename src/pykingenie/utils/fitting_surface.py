# This file contains AI-generated changes (PR #15).
"""Fit steady-state and kinetic models for surface-based experiments."""

from numbers import Real

import numpy as np

from .observations import phase_edges, time_mask
from .processing import association_state_flags, concat_signal_lst

from .signal_surface import (
    steady_state_one_site,
    steady_state_two_site,
    steady_state_two_site_cooperative,
    steady_state_two_site_heterogeneous_ligand,
    one_site_association_analytical,
    one_site_dissociation_analytical,
    one_site_mass_transport_association_analytical,
    one_site_mass_transport_dissociation_analytical,
    solve_induced_fit_association,
    solve_induced_fit_dissociation,
    solve_two_site_association,
    solve_two_site_cooperative_association,
    solve_two_site_dissociation,
    solve_two_site_cooperative_dissociation,
    solve_two_site_heterogeneous_ligand_association,
    solve_two_site_heterogeneous_ligand_dissociation,
    solve_bivalent_analyte_association,
    solve_bivalent_analyte_dissociation,
)

from .math import get_rss, rss_p

from .fitting_general import (
    _curve_fit_with_local_smax, _curve_fit_with_rank, curve_fit_log_scale, expand_high_bound, expand_low_bound,
)

from .math import single_exponential

from scipy.optimize import curve_fit
from scipy.optimize import minimize_scalar, brentq, lsq_linear

__all__ = [
    'guess_initial_signal',
    'trim_masks',
    'fit_steady_state_one_site',
    'fit_steady_state_two_site',
    'fit_steady_state_two_site_heterogeneous_ligand',
    'steady_state_one_site_asymmetric_ci95',
    'fit_one_site_association',
    'fit_one_site_dissociation',
    'fit_one_site_assoc_and_disso',
    'fit_two_site_assoc_and_disso',
    'fit_two_site_heterogeneous_ligand_assoc_and_disso',
    'fit_bivalent_analyte_assoc_and_disso',
    'fit_induced_fit_sites_assoc_and_disso',
    'fit_one_site_assoc_and_disso_ktr',
    'one_site_assoc_and_disso_asymmetric_ci95',
    'one_site_assoc_and_disso_asymmetric_ci95_koff',
    'get_smax_upper_bound_factor',
    'fit_single_exponential_fast'
]

def fit_single_exponential_fast(y, t, min_log_k=-5, max_log_k=5, log_k_points=50):
    """
    Fit a single exponential y = a0 + a1 * exp(-k_obs * t) to a signal.

    Gives the same result as fitting_general.fit_single_exponential, faster. Both
    try a grid of k_obs values and refine the best one with a nonlinear fit. With
    k_obs fixed, the model is linear in a0 and a1, so here each grid point is
    solved in closed form instead of with curve_fit.

    Parameters
    ----------
    y : np.ndarray
        Signal values.
    t : np.ndarray
        Time values.
    min_log_k : float, optional
        Minimum log10 k_obs of the grid, default is -5.
    max_log_k : float, optional
        Maximum log10 k_obs of the grid, default is 5.
    log_k_points : int, optional
        Number of grid points, default is 50.

    Returns
    -------
    np.ndarray
        Fitted parameters (a0, a1, k_obs).
    np.ndarray
        Covariance matrix of the fitted parameters.
    np.ndarray
        Fitted y values.
    """
    # This function is AI generated.
    y = np.asarray(y, dtype=float)
    t = np.asarray(t, dtype=float)
    t = t - np.min(t)
    n = len(t)
    sum_y = np.sum(y)

    best_rss, best_p0 = np.inf, None
    for k_obs in np.logspace(min_log_k, max_log_k, log_k_points):
        e = np.exp(-k_obs * t)
        sum_e, sum_ee, sum_ey = np.sum(e), np.dot(e, e), np.dot(e, y)
        det = n * sum_ee - sum_e ** 2
        # e is (almost) constant: a0 and a1 cannot be told apart
        if det <= 1e-12 * n * sum_ee:
            continue
        a1 = (n * sum_ey - sum_e * sum_y) / det
        a0 = (sum_y - a1 * sum_e) / n
        rss = np.sum((y - a0 - a1 * e) ** 2)
        if rss < best_rss:
            best_rss, best_p0 = rss, [a0, a1, k_obs]

    if best_p0 is None:
        raise RuntimeError('No k_obs in the grid gives a well-posed fit.')

    fit_params, cov = curve_fit(single_exponential, t, y, p0=best_p0)

    return fit_params, cov, single_exponential(t, *fit_params)


def guess_initial_signal(assoc_time_lst, assoc_signal_lst, time_limit=30, mask_lst=None):
    """
    Guess the initial signal for each signal in the list by fitting single exponentials.
    
    Used only for the one-to-one binding model in case one of the steps is not present.

    Parameters
    ----------
    assoc_time_lst : list
        List of association time arrays.
    assoc_signal_lst : list
        List of association signal arrays.
    time_limit : float, optional
        Duration from the first retained sample, default is 30 seconds.
        The starting response still refers to the original phase boundary.
    mask_lst : list, optional
        Boolean array per trace, True for the points to use (see trim_masks).
        The exponential is still extrapolated to the first time point. Default
        uses every point.

    Returns
    -------
    list
        List of initial signals for each association signal.
    """
    # Edited with AI assistance: optional masks of the points to use (trim_time).
    s0s = []

    if mask_lst is None:
        mask_lst = [None] * len(assoc_time_lst)

    for t, y, mask in zip(assoc_time_lst, assoc_signal_lst, mask_lst):
        t = np.asarray(t)
        if np.isfinite(t).any():
            t = t - t[np.isfinite(t)][0]
        y = np.asarray(y)
        valid = np.isfinite(t) & np.isfinite(y)
        if mask is not None:
            valid &= mask
        y, t = y[valid], t[valid]
        if not len(t):
            # A fully masked step has no measured start. A later restart
            # can still supply the next observed response during LOO.
            s0s.append(np.nan)
            continue

        # The fit window starts at the first usable reading. Keep elapsed
        # time relative to the original switch for extrapolation below.
        window = t < t[0] + time_limit
        y, t = y[window], t[window]
        if not len(t):
            raise ValueError("The starting response needs a positive time window.")
        if np.unique(t).size < 3:
            if t[0] > 0:
                raise ValueError("Extrapolating the starting response requires three distinct "
                                 "retained times in the initial fit window. Reduce trim_time.")
            s0s.append(y[0])
            continue

        try:
            (a0, a1, kobs), _, _ = fit_single_exponential_fast(y, t)
            # The exponential fitter sets time zero at the first supplied point.
            s0s.append(a0 + a1 * np.exp(kobs * t[0]))
        except (RuntimeError, ValueError, FloatingPointError) as error:
            if t[0] > 0:
                raise ValueError("Cannot extrapolate the starting response from the retained data.") from error

            # A fully masked SCK step has no initial observation. Its
            # successor restarts before any measured points are evaluated.
            s0s.append(y[0] if len(y) else np.nan)

    return s0s

def initial_signal_guesses_where_needed(assoc_time_lst, assoc_signal_lst, disso_time_lst,
                                        assoc_mask_lst=None, *, cycle_id=None, guess_s0_at=None,
                                        fit_initial_state_at=None,
                                        cycle_transitions=None):
    """
    Guess the initial signal only for the association traces that need it.

    The one-to-one fit chains each association from the previous dissociation when
    the two are continuous in time, or starts it from zero. Only the other traces use
    the guess from guess_initial_signal, so the single-exponential fits are skipped
    for the rest.

    Parameters
    ----------
    assoc_time_lst : list
        List of association time arrays.
    assoc_signal_lst : list
        List of association signal arrays.
    disso_time_lst : list
        List of dissociation time arrays, as given to the fit.
    assoc_mask_lst : list, optional
        Boolean array per association trace, True for the points to use (see
        trim_masks). Default uses every point.

    cycle_id : sequence, optional
        One cycle ID per trace in acquisition order, with each cycle in a
        consecutive block. Use None for independent traces. When omitted,
        the fitter uses its historical timing rules.

    cycle_transitions : sequence, optional
        A (dissociation tail, association head) pair for each recorded
        transition from a preceding injection, otherwise None.
    guess_s0_at : int or sequence of int, optional
        Traces that need their starting signal estimated from the observations.
    fit_initial_state_at : int or sequence of int, optional
        Skip fixed guesses for traces whose occupancy is fitted.

    Returns
    -------
    list
        Initial signal guess for each association trace, None where it is not used.
    """
    # This function is AI generated.
    starts_empty, chained = association_state_flags(
        assoc_time_lst, disso_time_lst, cycle_id, cycle_transitions=cycle_transitions)
    needed = set(np.flatnonzero(~(starts_empty | chained))) | set(_trace_indices(guess_s0_at))
    needed = sorted(needed.difference(_trace_indices(fit_initial_state_at)))

    s0s = [None] * len(assoc_time_lst)
    if not needed:
        return s0s

    guesses = guess_initial_signal([assoc_time_lst[i] for i in needed],
                                   [assoc_signal_lst[i] for i in needed],
                                   mask_lst=None if assoc_mask_lst is None else [assoc_mask_lst[i] for i in needed])
    for i, guess in zip(needed, guesses):
        s0s[i] = guess

    return s0s

def _sck_sampling_gaps(cycle_transitions, count, association_delays=None):
    """Use first-reading delays for empty starts and recorded gaps for linked steps."""
    tails = np.zeros(count)
    heads = np.zeros(count)
    if association_delays is not None:
        delays = np.asarray(association_delays, dtype=float)
        if delays.shape != (count,) or not np.isfinite(delays).all() or (delays < 0).any():
            raise ValueError("association_delays must have one finite nonnegative delay per trace.")
        heads[:] = delays
    if cycle_transitions is not None:
        if len(cycle_transitions) != count:
            raise ValueError("cycle_transitions must have one entry per association trace.")
        for trace, transition in enumerate(cycle_transitions[1:], start=1):
            if transition is not None:
                gaps = np.asarray(transition, dtype=float)
                if gaps.shape != (2,) or not np.isfinite(gaps).all() or (gaps < 0).any():
                    raise ValueError(f"cycle_transitions[{trace}] needs two finite nonnegative gaps.")
                if heads[trace]:
                    raise ValueError("A linked injection already has a delay in cycle_transitions.")
                tails[trace - 1], heads[trace] = gaps
    return tails, heads


def _association_switch_gaps(assoc_times, phase_switches):
    """Unobserved association tails and dissociation heads at the recorded switch."""
    assoc_tails = np.zeros(len(assoc_times))
    disso_heads = np.zeros(len(assoc_times))
    if phase_switches is not None:
        if len(phase_switches) != len(assoc_times):
            raise ValueError("phase_switches must have one entry per association trace.")
        for i, (time, switch) in enumerate(zip(assoc_times, phase_switches)):
            if switch is None:
                continue
            try:
                duration, delay = switch
            except (TypeError, ValueError) as exc:
                raise ValueError(f"phase_switches[{i}] must be a duration and delay pair or None.") from exc
            if not all(isinstance(x, Real) and not isinstance(x, bool) and np.isfinite(x) and x >= 0
                       for x in (duration, delay)):
                raise ValueError(f"phase_switches[{i}] needs finite nonnegative times in seconds.")
            first, last = phase_edges(time)
            if first is None:
                raise ValueError(f"No finite timestamps for trace {i + 1}.")
            span = float(last) - float(first)
            if duration < span and not np.isclose(duration, span, rtol=1e-12, atol=1e-12):
                raise ValueError(f"phase_switches[{i}] precedes the last association reading.")
            assoc_tails[i] = max(0.0, duration - span)
            disso_heads[i] = delay
    return assoc_tails, disso_heads


def _phase_grid(time, head, tail):
    """Evaluate through both boundaries, with a slice naming the measured times."""
    first = int(bool(head))
    observed = slice(first, first + len(time))
    if head:
        time = np.r_[time[0] - head, time]
    if tail:
        time = np.r_[time, time[-1] + tail]
    return time, observed


def _phase_evaluation_times(assoc_times, disso_times, cycle_transitions, phase_switches, association_delays):
    """Build both phase grids across sampling gaps and return slices for the measured points."""
    disso_tails, assoc_heads = _sck_sampling_gaps(cycle_transitions, len(assoc_times), association_delays)
    assoc_tails, disso_heads = _association_switch_gaps(assoc_times, phase_switches)
    assoc_grid, assoc_points = zip(*[
        _phase_grid(time, head, tail) for time, head, tail in zip(assoc_times, assoc_heads, assoc_tails)
    ])
    disso_grid, disso_points = zip(*[
        _phase_grid(time, head, tail) for time, head, tail in zip(disso_times, disso_heads, disso_tails)
    ])
    return assoc_grid, disso_grid, assoc_points, disso_points


def trim_masks(time_lst, trim_time):
    """
    Masks of the points at least trim_time after the start of each step.

    Used to leave the first seconds of each association and dissociation out of
    the fit, for example to skip the bulk refractive index spike at the start of
    an SPR injection. The model still starts at the first time point of each step.

    Parameters
    ----------
    time_lst : list or None
        Time array of each step.
    trim_time : float
        Time, from the first point of each step, to leave out of the fit.

    Returns
    -------
    list or None
        Boolean array per step, True for finite timestamps after trimming.
        None for complete clocks without trimming or when time_lst is None.
    """
    # This function is AI generated.
    if time_lst is None:
        return None
    if any(t is not None and not np.isfinite(t).all() for t in time_lst):
        return [time_mask(t, trim_time) if t is not None else np.empty(0, dtype=bool)
                for t in time_lst]
    if not trim_time:
        return None
    masks = []
    for t in time_lst:
        t = np.asarray(() if t is None else t, dtype=float)
        masks.append(t - t[:1] >= trim_time)
    return masks


def _model_clocks(times, masks):
    """Return finite integration grids and exclude every unknown timestamp from scoring."""
    clocks = [np.asarray(t, dtype=float) for t in times]
    for i, time in enumerate(clocks):
        valid = np.isfinite(time)
        if valid.all():
            continue
        if not valid.any():
            raise ValueError(f"No finite timestamps for trace {i + 1}.")
        # The model still needs one output slot per input row. Only fill the
        # integration grid. Neither responses nor exported times are imputed.
        if masks is None:
            masks = [np.ones(len(t), dtype=bool) for t in times]
        else:
            masks = list(masks)
        masks[i] = valid & masks[i]
        clocks[i] = np.interp(np.arange(len(time)), np.flatnonzero(valid), time[valid])
    return clocks, masks


def _concat_masks(mask_lsts, signal_lsts):
    """
    One mask over the concatenated traces, in the order the fits concatenate them.

    Parameters
    ----------
    mask_lsts : list
        Mask lists (one boolean array per trace, or None to fit every point of the
        traces), e.g. [assoc_mask_lst, disso_mask_lst].
    signal_lsts : list
        The matching signal lists, giving the trace lengths.

    Returns
    -------
    np.ndarray or None
        Boolean mask, or None if every point is fitted.
    """
    parts = []
    for masks, signals in zip(mask_lsts, signal_lsts, strict=True):
        if masks is not None and len(masks) != len(signals):
            raise ValueError("Each fit mask must have one value per data point.")
        for i, y in enumerate(signals):
            finite = np.isfinite(y)
            if masks is not None:
                if len(masks[i]) != len(y):
                    raise ValueError("Each fit mask must have one value per data point.")
                finite &= np.asarray(masks[i], dtype=bool)
            if len(y) and not finite.any() and not np.isfinite(y).all():
                raise ValueError(f"No finite observations remain for trace {i + 1} in the fit window.")
            parts.append(finite)
    if all(masks is None for masks in mask_lsts) and all(part.all() for part in parts):
        return None
    mask = np.concatenate(parts)
    if not mask.any():
        raise ValueError("No data points are left to fit; reduce trim_time.")
    return mask

def _fit_points(fit_fx, all_signal, mask):
    """
    The model and data restricted to the points to fit.

    Parameters
    ----------
    fit_fx : callable
        Model, fit_fx(x, *params), returning one value per point of all_signal.
    all_signal : np.ndarray
        Concatenated signal.
    mask : np.ndarray or None
        Points to fit, from _concat_masks. None fits every point.

    Returns
    -------
    callable
        Model returning only the points to fit.
    np.ndarray
        Signal at the points to fit.
    """
    # This function is AI generated.
    if mask is None:
        return fit_fx, all_signal

    def fit_fx_points(x, *args):
        """Select model predictions at the observations retained by the fit mask."""
        return fit_fx(x, *args)[mask]

    return fit_fx_points, all_signal[mask]


def _jac_points(jac_fx, mask):
    """
    The Jacobian restricted to the points to fit, matching _fit_points.

    Parameters
    ----------
    jac_fx : callable
        Jacobian, jac_fx(x, *params), with one row per point of all_signal.
    mask : np.ndarray or None
        Points to fit, from _concat_masks. None fits every point.

    Returns
    -------
    callable
        Jacobian with one row per point to fit.
    """
    # This function is AI generated.
    if mask is None:
        return jac_fx

    def jac_fx_points(x, *args):
        """Select the Jacobian rows corresponding to the retained observations."""
        return jac_fx(x, *args)[mask]

    return jac_fx_points


def _initial_occupancy_guess(signals, masks, trace, capacity_signal):
    """Seed the initial occupancy from the first retained association point."""
    signal = np.asarray(signals[trace])
    if masks is not None:
        signal = signal[np.asarray(masks[trace], dtype=bool)]
    signal = signal[np.isfinite(signal)]
    if not signal.size or capacity_signal == 0:
        return 0.5
    return np.clip(signal[0] / capacity_signal, 0.01, 0.99)


def _append_initial_state_parameters(p0, lower, upper, *fractions):
    """Add model-specific initial fractions on a linear scale with unit bounds."""
    zeros = [0.0] * len(fractions)
    ones = [1.0] * len(fractions)
    return [*p0, *fractions], [*lower, *zeros], [*upper, *ones]


def _trace_indices(indices):
    """Normalize a single trace index or a sequence of trace indices."""
    if indices is None:
        return ()
    return (indices,) if np.isscalar(indices) else tuple(indices)


def _initial_state_layout(p0, lower, upper, traces, signals, masks, response_start,
                          response_ids, *, response_width=1, fractions=(None, 0.5), signal_scale=1.0):
    """Prepare trailing occupancy parameters and locate their slices by trace.

    Fresh fits seed occupancies from the measured start. A refit can supply
    an existing state block after the response amplitudes, with its bounds.
    """
    traces = _trace_indices(traces)
    if not traces:
        return p0, lower, upper, {}

    count = len(signals)
    if len(set(traces)) != len(traces) or any(not 0 <= trace < count for trace in traces):
        raise ValueError("fit_initial_state_at must identify distinct association traces.")
    base = response_start + (max(response_ids) + 1) * response_width
    width = len(fractions)
    layout = {trace: slice(base + i * width, base + (i + 1) * width) for i, trace in enumerate(traces)}
    if len(p0) == base:
        starts = []
        for trace in traces:
            first = response_start + response_ids[trace] * response_width
            capacity = np.mean(p0[first:first + response_width]) * signal_scale
            occupied = _initial_occupancy_guess(signals, masks, trace, capacity)
            starts.extend(occupied if fraction is None else fraction for fraction in fractions)
        p0, lower, upper = _append_initial_state_parameters(p0, lower, upper, *starts)
    elif len(p0) != base + len(traces) * width:
        raise ValueError("Starting parameters must include a complete initial-state block.")
    return p0, lower, upper, layout


def _population_profile_solver(solver, n_pairs):
    """Fit each starting population directly during constrained RSS refits.

    With total occupancy r and partition p, the bound forms are r*(1-p)
    and r*p. At r=0 the derivative with respect to p vanishes. A refit
    can then get stuck at whichever split the previous trial used.
    Instead vary a and b in [0, 1] for populations a and (1-a)*b. Both
    directions remain accessible at zero and the two forms sum to at most one.
    """
    if not n_pairs:
        return solver

    starts = range(-2 * n_pairs, 0, 2)

    def as_fractions(coordinates):
        """Restore the model's total and split. The split is arbitrary at zero."""
        params = np.array(coordinates, dtype=float, copy=True)
        for i in starts:
            first = params[i]
            second = (1 - first) * params[i + 1]
            total = first + second
            params[i] = total
            params[i + 1] = second / total if total else 0.5
        return params

    def profile_fit(model, xdata, ydata, *, p0, bounds, **kwargs):
        """Return estimates in the original coordinates for the next trial."""
        start = np.array(p0, dtype=float, copy=True)
        for i in starts:
            total, split = start[i], start[i + 1]
            first, second = total * (1 - split), total * split
            start[i] = first
            start[i + 1] = min(1., second / (1 - first)) if first < 1 else 0.

        def evaluate(x, *params):
            """Evaluate the unchanged binding model at a feasible pair of populations."""
            return model(x, *as_fractions(params))

        kwargs.setdefault('x_scale', 'jac')
        kwargs.setdefault('ftol', 1e-11)
        fitted, _ = solver(evaluate, xdata, ydata, p0=start, bounds=bounds,
                           gtol=1e-12, xtol=1e-12, **kwargs)
        # Only RSS and the next start are used. A covariance in the internal
        # coordinates would not describe the original occupancy and split.
        return as_fractions(fitted), None

    return profile_fit


def get_smax_upper_bound_factor(Kd_ss):
    """
    Get a factor to determine the upper bound for Smax based on Kd_ss value.
    
    Parameters
    ----------
    Kd_ss : float
        Steady state Kd value.
        
    Returns
    -------
    float or None
        Factor to multiply for setting Smax upper bound, or None if no matching range found.
    """
    factor_dict = {
        (10, float('inf')): 1e3,
        (1, 10): 1e2,
        (float('-inf'), 1): 50
    }
    for (low, high), factor in factor_dict.items():
        if low <= Kd_ss < high:
            return factor

class _UnidentifiableSteadyState(ValueError):
    """The retained doses cannot separate binding parameters from amplitudes."""


def _steady_state_dose_groups(ligand_lst):
    """Return distinct positive doses per Smax group, ignoring roundoff."""
    # Pool dose labels across groups for the design check only. Keep the
    # original concentrations and all observations in the fitted model.
    raw = [np.asarray(c, dtype=float) for c in ligand_lst]
    valid = [v[np.isfinite(v) & (v > 0)] for v in raw]
    labels = {}
    representative = None
    for value in sorted({dose for doses in valid for dose in doses}):
        if representative is None or _has_distinct_doses((representative, value)):
            representative = value
        labels[value] = representative
    return [{labels[value] for value in values} for values in valid]


def _check_steady_state_doses(ligand_lst, amplitudes, shared):
    """Check for enough independent dose comparisons after fitting group amplitudes.

    Each group is sampled once per distinct positive dose, regardless of the
    number of replicate measurements. This is a necessary design check only.
    """
    groups = _steady_state_dose_groups(ligand_lst)
    for doses in groups:
        if len(doses) < amplitudes:
            raise _UnidentifiableSteadyState(
                "too few distinct positive concentrations in an Smax group "
                f"(minimum {amplitudes})")

    if amplitudes == 1:
        # Every group scales the same response curve. Overlapping dose sets
        # can be aligned at their common dose, so repeated ratios count once.
        components = []
        for doses in groups:
            separate = []
            for component in components:
                if doses.isdisjoint(component):
                    separate.append(component)
                else:
                    doses.update(component)
            components = separate + [doses]
        groups = components

    available = sum(len(group) - amplitudes for group in groups)
    if available < shared:
        raise _UnidentifiableSteadyState(
            "too few distinct positive concentrations within Smax groups "
            f"(independent dose comparisons available {available}, required {shared})")


def fit_steady_state_one_site(signal_lst, ligand_lst, initial_parameters,
                              low_bounds, high_bounds, fixed_Kd=False, Kd_value=None):
    """
    Fit a one-site binding model to a set of steady state signals.

    If the largest absolute response across groups is positive and below
    0.0005 signal units, fit at unit peak magnitude. Returned amplitudes,
    predictions and covariance use the original response units.
    
    Parameters
    ----------
    signal_lst : list
        List of signals to fit, each signal is a numpy array.
    ligand_lst : list
        List of ligand concentrations, each concentration is a numpy array.
    initial_parameters : list
        Initial guess for the parameters.
    low_bounds : list
        Lower bounds for the parameters.
    high_bounds : list
        Upper bounds for the parameters.
    fixed_Kd : bool, optional
        If True, Kd is fixed to Kd_value, default is False.
    Kd_value : float, optional
        Value of Kd to use if fixed_Kd is True.
        
    Returns
    -------
    list
        Fitted parameters.
    np.ndarray
        Covariance matrix of the fitted parameters.
    list
        Fitted values for each signal, same dimensions as signal_lst.
    """
    _check_steady_state_doses(ligand_lst, amplitudes=1, shared=int(not fixed_Kd))
    all_signal = concat_signal_lst(signal_lst)

    start = 1
    if fixed_Kd:

        # relax bounds
        low_bounds  = [x / 5 for x in low_bounds]
        high_bounds = [x * 5 for x in high_bounds]
        start       = 0

    # Pre-compute slice boundaries for output array
    _lengths = [len(C) for C in ligand_lst]
    _total   = sum(_lengths)
    _offsets = np.empty(len(_lengths) + 1, dtype=int)
    _offsets[0] = 0
    for _k, _n in enumerate(_lengths):
        _offsets[_k + 1] = _offsets[_k] + _n

    def fit_fx(dummyVariable, *args):
        """Evaluate the one-site steady-state binding model for the optimizer."""

        Kd = Kd_value if fixed_Kd else args[0]

        Rmax_all = args[start:]

        out = np.empty(_total)
        for _k, (C, Rmax) in enumerate(zip(ligand_lst, Rmax_all)):
            out[_offsets[_k]:_offsets[_k + 1]] = steady_state_one_site(C, Rmax, Kd)
        return out

    # Tiny residuals can satisfy the gradient tolerance at the starting Kd.
    # One scale preserves group weights. Only the amplitudes change units.
    peak = np.max(np.abs(all_signal), initial=0.)
    units = None
    if 0 < peak < 0.0005:
        units = np.ones(len(initial_parameters))
        units[start:] = peak
        all_signal = all_signal / peak
        initial_parameters = np.asarray(initial_parameters) / units
        low_bounds = np.asarray(low_bounds) / units
        high_bounds = np.asarray(high_bounds) / units

    global_fit_params, cov = curve_fit(fit_fx, 1, all_signal,
                                       p0=initial_parameters,
                                       bounds=(low_bounds, high_bounds))
    if units is not None:
        global_fit_params *= units
        cov *= np.outer(units, units)

    Kd = Kd_value if fixed_Kd else global_fit_params[0]

    Rmax_all      = global_fit_params[start:]
    fitted_values = [steady_state_one_site(C, Rmax, Kd) for C, Rmax in zip(ligand_lst, Rmax_all)]

    return global_fit_params, cov, fitted_values


def _project_two_site_amplitudes(kd, signal_lst, doses, bounds):
    """Minimize independent-site RSS at fixed Kd, with two bounded amplitudes per group."""
    amplitudes = np.empty(2 * len(doses))
    rss = 0.
    for i, (c, signal) in enumerate(zip(doses, signal_lst, strict=True)):
        theta = c / (c + kd)
        design = np.column_stack((2 * theta * (1 - theta), theta**2))
        group = slice(2 * i, 2 * i + 2)
        result = lsq_linear(design, signal, bounds=bounds[:, group], method="bvls")
        if not result.success:
            raise RuntimeError(result.message)
        amplitudes[group] = result.x
        rss += 2 * result.cost
    return rss, amplitudes


def _two_site_profile_seed(signal_lst, ligand_lst, initial, lower, upper, minima):
    """Compare the minima of the noncooperative two-site RSS before the joint fit.

    At a given Kd each group's two response coefficients enter linearly.
    Solving these bounded subproblems isolates the one nonlinear coordinate.
    The subsequent simultaneous fit refines the result and supplies covariance
    in the original parameter order.
    """
    doses = [np.asarray(c, dtype=float) for c in ligand_lst]
    bounds = np.asarray([lower[1:], upper[1:]], dtype=float)
    positive = np.concatenate(doses)
    positive = positive[np.isfinite(positive) & (positive > 0)]
    if not positive.size:
        return initial
    # A zero lower bound is common when a blank is present. Only the
    # exploratory log grid needs finite, strictly positive endpoints.
    lo = lower[0] if lower[0] > 0 else positive.min() * 1e-8
    hi = upper[0] if np.isfinite(upper[0]) else positive.max() * 1e8
    if lo >= hi:
        return initial

    def project(log_kd):
        """Return RSS and the optimal bounded response terms at one Kd."""
        kd = np.clip(np.exp(log_kd), lower[0], upper[0])
        rss, amplitudes = _project_two_site_amplitudes(kd, signal_lst, doses, bounds)
        return rss, [kd, *amplitudes]

    # The best basin can lie on either side of the initial Kd. Search the
    # full dose scale, including both bounds and the caller's starting value.
    steps = int(np.ceil(64 * (np.log10(hi) - np.log10(lo))))
    grid = np.linspace(np.log(lo), np.log(hi), steps + 1)
    grid = np.unique(np.append(grid, np.log(np.clip(initial[0], lo, hi))))
    samples = [project(value) for value in grid]
    candidates = [samples[0], samples[-1], min(samples, key=lambda pair: pair[0])]
    for i in range(1, len(grid) - 1):
        if samples[i - 1][0] > samples[i][0] <= samples[i + 1][0]:
            result = minimize_scalar(lambda x: project(x)[0], method="bounded",
                                     bounds=(grid[i - 1], grid[i + 1]), options={"xatol": 1e-12})
            candidates.append(project(result.x))
    if minima is not None:
        minima.extend((rss, params[0]) for rss, params in candidates)
    return min(candidates, key=lambda pair: pair[0])[1]


def fit_steady_state_two_site(
    signal_lst,
    ligand_lst,
    initial_parameters,
    low_bounds,
    high_bounds,
    fixed_Kd=False,
    Kd_value=None,
    fit_sigma=False,
    *,
    fixed_sigma=False,
    sigma_value=None,
    _profile_minima=None,
):
    """Fit a two-site steady-state binding model with optional cooperativity.

    Model parameters are one shared Kd and, for each trace, two response terms:
    Rmax_PL (singly-bound state) and Rmax_LPL (doubly-bound state).
    Optionally, a shared cooperativity factor sigma can also be fitted.
    If fit_sigma=False, the non-cooperative model is used (sigma=1).
    In this case a free Kd is initialized by comparing local minima of the
    bounded linear least-squares residuals over a log-spaced Kd grid.

    Parameter order when fitting:
    - fixed_Kd=False, fit_sigma=False: [Kd, Rmax_PL_1, Rmax_LPL_1, ...]
    - fixed_Kd=False, fit_sigma=True : [Kd, sigma, Rmax_PL_1, Rmax_LPL_1, ...]
    - fixed_Kd=True,  fit_sigma=False: [Rmax_PL_1, Rmax_LPL_1, ...]
    - fixed_Kd=True,  fit_sigma=True : [sigma, Rmax_PL_1, Rmax_LPL_1, ...]
    - remove sigma from the vector when fit_sigma=True and fixed_sigma=True

    Parameters
    ----------
    signal_lst : list
        List of steady-state signal arrays.
    ligand_lst : list
        List of ligand concentration arrays (same structure as signal_lst).
    initial_parameters : list
        Initial guess vector in the order documented above.
    low_bounds : list
        Lower bounds for each fitted parameter.
    high_bounds : list
        Upper bounds for each fitted parameter.
    fixed_Kd : bool, optional
        If True, keep Kd fixed to Kd_value.
    Kd_value : float, optional
        Value to use when fixed_Kd=True.
    fit_sigma : bool, optional
        If True, use the cooperative model with a shared sigma.
    fixed_sigma : bool, optional
        Keep sigma fixed in the cooperative model.
    sigma_value : float, optional
        Value of sigma when fixed.
    _profile_minima : list, optional
        Internal output for candidate RSS and Kd values used to cover
        disconnected noncooperative confidence regions.

    Returns
    -------
    numpy.ndarray
        Fitted parameters in the order described above, with fixed values
        omitted.
    numpy.ndarray
        Covariance matrix in the same parameter order.
    list
        Fitted values for each trace, same dimensions as signal_lst.
    """
    shared = int(not fixed_Kd) + int(fit_sigma and not fixed_sigma)
    _check_steady_state_doses(ligand_lst, amplitudes=2, shared=shared)
    all_signal = concat_signal_lst(signal_lst)

    # Pre-compute slice boundaries for output array
    _lengths = [len(C) for C in ligand_lst]
    _total = sum(_lengths)
    _offsets = np.empty(len(_lengths) + 1, dtype=int)
    _offsets[0] = 0
    for _k, _n in enumerate(_lengths):
        _offsets[_k + 1] = _offsets[_k] + _n

    def fit_fx(dummyVariable, *args):
        """Evaluate the two-site steady-state model for the optimizer.

        Parameters
        ----------
        dummyVariable : object
            Unused independent variable required by the curve-fitting interface.
        *args : float
            Free shape parameters followed by each trace's two response amplitudes.

        Returns
        -------
        numpy.ndarray
            Predicted responses concatenated in the order of the input traces.
        """
        _ = dummyVariable

        idx = 0
        Kd = Kd_value if fixed_Kd else args[idx]
        if not fixed_Kd:
            idx += 1

        sigma = None
        if fit_sigma:
            sigma = sigma_value if fixed_sigma else args[idx]
            idx += not fixed_sigma

        out = np.empty(_total)
        for _k, C in enumerate(ligand_lst):
            rmax_pl = args[idx + 2 * _k]
            rmax_lpl = args[idx + 2 * _k + 1]

            if fit_sigma:
                out[_offsets[_k]:_offsets[_k + 1]] = steady_state_two_site_cooperative(
                    C, rmax_pl, rmax_lpl, Kd, sigma
                )
            else:
                out[_offsets[_k]:_offsets[_k + 1]] = steady_state_two_site(
                    C, rmax_pl, rmax_lpl, Kd
                )

        return out

    if not fixed_Kd and not fit_sigma:
        initial_parameters = _two_site_profile_seed(
            signal_lst, ligand_lst, initial_parameters, low_bounds, high_bounds, _profile_minima)

    global_fit_params, cov = curve_fit(
        fit_fx,
        1,
        all_signal,
        p0=initial_parameters,
        bounds=(low_bounds, high_bounds),
    )

    fit_values_flat = fit_fx(1, *global_fit_params)
    fitted_values = []
    for _k in range(len(ligand_lst)):
        fitted_values.append(fit_values_flat[_offsets[_k]:_offsets[_k + 1]])

    return global_fit_params, cov, fitted_values


def fit_steady_state_two_site_heterogeneous_ligand(
    signal_lst,
    ligand_lst,
    initial_parameters,
    low_bounds,
    high_bounds,
    fixed_Kd1=False,
    Kd1_value=None,
    fixed_Kd2=False,
    Kd2_value=None,
    fixed_fraction_site1=False,
    fraction_site1_value=None,
    *,
    order_kd=False,
):
    """
    Fit a 2:1 heterogeneous ligand steady-state binding model.

    The fitted curve is the sum of two 1:1 binding curves. ``fraction_site1``
    sets the fraction of the total response assigned to interaction 1, while
    ``1 - fraction_site1`` is assigned to interaction 2. Kd1, Kd2, and
    fraction_site1 are shared across all traces; each trace gets its own Rmax.

    Parameter order when fitting:
    - default: [Kd1, Kd2, fraction_site1, Rmax_1, Rmax_2, ...]
    - remove Kd1 from the vector when fixed_Kd1=True
    - remove Kd2 from the vector when fixed_Kd2=True
    - remove fraction_site1 when fixed_fraction_site1=True

    Parameters
    ----------
    signal_lst : list
        List of steady-state signal arrays.
    ligand_lst : list
        List of ligand concentration arrays (same structure as signal_lst).
    initial_parameters : list
        Initial guess vector in the order documented above.
    low_bounds : list
        Lower bounds for each fitted parameter.
    high_bounds : list
        Upper bounds for each fitted parameter.
    fixed_Kd1 : bool, optional
        If True, keep Kd1 fixed to Kd1_value.
    Kd1_value : float, optional
        Value to use when fixed_Kd1=True.
    fixed_Kd2 : bool, optional
        If True, keep Kd2 fixed to Kd2_value.
    Kd2_value : float, optional
        Value to use when fixed_Kd2=True.
    fixed_fraction_site1 : bool, optional
        If True, keep fraction_site1 fixed to fraction_site1_value.
    fraction_site1_value : float, optional
        Value to use when fixed_fraction_site1=True.
    order_kd : bool, optional
        Constrain Kd1 <= Kd2 within the supplied bounds. This assigns the
        higher-affinity interaction to site 1 in fits and fixed-parameter refits.
        With all three shared parameters free, refine the solution within the
        same bounds to resolve weak-site fits before testing for bound hits.
        The default leaves the labels in the caller's parameter order.

    Returns
    -------
    list
        Fitted parameters.
    np.ndarray
        Covariance matrix of the fitted parameters.
    list
        Fitted values for each trace, same dimensions as signal_lst.
    """
    shared = 3 - sum((fixed_Kd1, fixed_Kd2, fixed_fraction_site1))
    _check_steady_state_doses(ligand_lst, amplitudes=1, shared=shared)
    all_signal = concat_signal_lst(signal_lst)

    _lengths = [len(C) for C in ligand_lst]
    _total = sum(_lengths)
    _offsets = np.empty(len(_lengths) + 1, dtype=int)
    _offsets[0] = 0
    for _k, _n in enumerate(_lengths):
        _offsets[_k + 1] = _offsets[_k] + _n

    def fit_fx(dummyVariable, *args):
        """Evaluate the heterogeneous-ligand steady-state model for the optimizer."""
        _ = dummyVariable

        idx = 0
        Kd1 = Kd1_value if fixed_Kd1 else args[idx]
        if not fixed_Kd1:
            idx += 1

        Kd2 = Kd2_value if fixed_Kd2 else args[idx]
        if not fixed_Kd2:
            idx += 1

        fraction_site1 = fraction_site1_value if fixed_fraction_site1 else args[idx]
        if not fixed_fraction_site1:
            idx += 1

        out = np.empty(_total)
        for _k, C in enumerate(ligand_lst):
            Rmax = args[idx + _k]
            out[_offsets[_k]:_offsets[_k + 1]] = steady_state_two_site_heterogeneous_ligand(
                C, Rmax, Kd1, Kd2, fraction_site1
            )

        return out

    # The Kds and Rmax span orders of magnitude: on a linear scale, many fits do not converge
    if order_kd:
        kd_indices = (None if fixed_Kd1 else 0, None if fixed_Kd2 else int(not fixed_Kd1))

        def solve(start, **options):
            """Apply the same ordering and bounds to both solver passes."""
            return _fit_ordered_heterogeneous_kds(
                fit_fx, all_signal, start, low_bounds, high_bounds,
                kd_indices, (Kd1_value, Kd2_value), **options,
            )

        # One common residual scale makes the gradient tolerance independent
        # of response units without changing the relative weights of groups.
        response_scale = np.max(np.abs(all_signal)) or 1.0
        if fixed_Kd1 or fixed_Kd2 or fixed_fraction_site1:
            # Constrained profiles already compare multiple starts.
            global_fit_params, cov = solve(initial_parameters, sigma=response_scale, gtol=1e-12)
        else:
            # Keep the usual search path, then refine before re_fit checks
            # bounds. Kd2 and Rmax can grow together with very little change
            # in RSS, so the default stopping criteria can miss a bound hit.
            budget = 400 * len(initial_parameters)
            start, _ = solve(initial_parameters, max_nfev=budget)
            global_fit_params, cov = solve(
                start, sigma=response_scale, jac='3-point', max_nfev=budget,
                ftol=1e-12, xtol=1e-12, gtol=1e-12,
            )
    else:
        global_fit_params, cov = curve_fit_log_scale(
            fit_fx, 1, all_signal, p0=initial_parameters, bounds=(low_bounds, high_bounds),
        )

    fit_values_flat = fit_fx(1, *global_fit_params)
    fitted_values = []
    for _k in range(len(ligand_lst)):
        fitted_values.append(fit_values_flat[_offsets[_k]:_offsets[_k + 1]])

    return global_fit_params, cov, fitted_values



# At most three attempts, relative to the final fit bounds.
_STEADY_STATE_AMPLITUDE_FACTORS = (5, 50, 1000)


def _relaxed_steady_state_bounds(low_bounds, high_bounds, *, amplitude_start,
                                 amplitude_factor, high_limits=np.inf):
    """Widen nuisance bounds for one profile attempt.

    Parameters
    ----------
    low_bounds, high_bounds : array_like
        Final lower and upper fit bounds in parameter order.
    amplitude_start : int
        Index of the first response amplitude. Earlier parameters use a factor
        of five.
    amplitude_factor : int
        Widening factor for response amplitudes, relative to their final bounds.
    high_limits : float or array_like, optional
        Physical upper limits applied after widening. Defaults to infinity.

    Returns
    -------
    lower, upper : numpy.ndarray
        Widened bounds in the same parameter order.
    """
    factors = np.full(len(low_bounds), 5)
    factors[amplitude_start:] = amplitude_factor
    lower = np.array([expand_low_bound(bound, factor) for bound, factor in zip(low_bounds, factors)])
    upper = np.minimum([expand_high_bound(bound, factor) for bound, factor in zip(high_bounds, factors)],
                       high_limits)
    return lower, upper


def _steady_state_log_bounds(estimate, bounds):
    """Convert a positive parameter search range to log scale.

    Parameters
    ----------
    estimate : float
        Positive fitted value.
    bounds : tuple of float
        Lower and upper bounds in the parameter's original units.

    Returns
    -------
    numpy.ndarray
        Logarithms of the two search endpoints. A zero lower bound is replaced
        with a small positive floor relative to the estimate.
    """
    lower, upper = bounds
    # When zero is allowed, the log search can approach it to machine precision
    # relative to the estimate without evaluating singular models at zero.
    positive_floor = max(estimate * np.finfo(float).eps, np.nextafter(0.0, 1.0))
    return np.log([lower if lower > 0 else positive_floor, upper])


class _ProfileDiagnostic:
    """Record why either side of a single RSS profile did or did not resolve."""

    def __init__(self):
        """Start with no bound retries and mark both profile limits as unresolved."""
        self.factors = []
        self.regions = None
        self.region_error = None
        self.both('invalid_reference', 'The profile needs more observations than fitted parameters.')

    def both(self, status, reason):
        """Assign the same status and explanation to both confidence limits."""
        self.status = [status, status]
        self.reason = [reason, reason]

    def side(self, side, status, reason=None):
        """Update the status and optional explanation for one confidence limit."""
        self.status[side] = status
        self.reason[side] = reason

    def stop_kinetic_search(self, side, nuisance):
        """Record which bound stopped the search and invalidate the other endpoint."""
        # A bound invalidates the whole attempt, including an earlier crossing.
        if nuisance:
            self.side(side, 'nuisance_bound', 'A nuisance parameter reached a bound during the search.')
        else:
            self.side(side, 'target_not_reached', 'No RSS crossing inside the profile bound.')
        if side == 0:
            self.side(1, 'not_evaluated', 'The lower search stopped this attempt.')
        elif self.status[0] == 'resolved':
            self.side(0, 'discarded', 'The upper search invalidated this crossing.')


def _supported_kd_regions(trial, inside, limits):
    """Split the outer limits only at confirmed above-threshold gaps between minima."""
    def excess(log_kd):
        return trial(log_kd)[0]

    regions = []
    lower, upper = limits
    points = np.unique(np.log(inside))
    for left, right in zip(points[:-1], points[1:]):
        # Neighboring supported minima can belong to the same confidence region.
        peak = minimize_scalar(lambda x: -excess(x), bounds=(left, right), method="bounded")
        if not peak.success or not np.isfinite(peak.fun):
            raise RuntimeError("Could not locate the RSS maximum between candidate minima.")
        if peak.fun >= 0:
            continue
        end = brentq(excess, left, peak.x)
        start = brentq(excess, peak.x, right)
        if trial(end)[1] or trial(start)[1]:
            return (), True
        regions.append((lower, np.exp(end)))
        lower = np.exp(start)
    regions.append((lower, upper))
    return tuple(regions), False


def _steady_state_profile_limits(profile_at, estimate, bounds, rss_desired, *, diagnostic=None, minima=()):
    """Find the outer limits spanning all detected regions below the RSS threshold.

    Parameters
    ----------
    profile_at : callable
        Accepts a parameter value and returns its refitted RSS and a Boolean
        indicating whether any response amplitude is at a bound.
    estimate : float
        Positive reference estimate for that parameter.
    bounds : tuple of float
        Lower and upper search bounds in the parameter's original units.
    rss_desired : float
        Target residual sum of squares for the confidence endpoints.
    minima : sequence of pairs, optional
        Candidate (RSS, Kd) values from the reference fit, including bounds.

    Returns
    -------
    limits : numpy.ndarray
        Lower and upper endpoints. A side without a usable crossing is NaN.
    amplitude_blocked : bool
        Whether a response amplitude bound prevented a usable crossing or
        restricted the reference fit.
    """
    diagnostic = diagnostic or _ProfileDiagnostic()
    diagnostic.regions = diagnostic.region_error = None
    diagnostic.both('invalid_reference', 'The RSS threshold must be positive and finite.')
    limits = np.full(2, np.nan)
    if not np.isfinite(rss_desired) or rss_desired <= 0:
        return limits, False

    log_estimate = np.log(estimate)

    def trial(log_value):
        """Evaluate a trial value against the RSS threshold.

        Parameters
        ----------
        log_value : float
            Logarithm of the trial parameter value.

        Returns
        -------
        excess : float
            Refitted RSS minus the threshold.
        amplitude_at_bound : bool
            Whether a response amplitude reached a bound at this trial.
        """
        value = estimate if log_value == log_estimate else np.clip(np.exp(log_value), *bounds)
        rss, amplitude_at_bound = profile_at(value)
        return rss - rss_desired, amplitude_at_bound

    best_excess, reference_at_bound = trial(log_estimate)
    if not np.isfinite(best_excess) or best_excess > 0:
        diagnostic.both('invalid_reference', 'The reference RSS is non-finite or exceeds the threshold.')
        return limits, False
    if reference_at_bound:
        diagnostic.both('nuisance_bound', 'A reference amplitude reached a bound.')
        return limits, True

    # A competing minimum can also be within the threshold. A single pair
    # of endpoints should enclose both supported regions in that case.
    inside = [estimate] + [value for rss, value in minima if rss < rss_desired]
    starts = np.log([min(inside), max(inside)])
    # Scale the check to the required RSS increase, allowing for roundoff
    # in the subtraction when the target is very close to the reference.
    rss_tolerance = max(-best_excess * 1e-5, 32 * np.finfo(float).eps * rss_desired)
    amplitude_blocked = False
    for side, bound in enumerate(_steady_state_log_bounds(estimate, bounds)):
        diagnostic.side(side, 'target_not_reached', 'No RSS crossing within the profile bounds.')
        inner = starts[side]
        # Step outward by at most a factor of two before refining the crossing.
        n_steps = int(np.ceil(abs(bound - inner) / np.log(2)))
        for outer in np.linspace(inner, bound, n_steps + 1)[1:]:
            try:
                excess, amplitude_at_bound = trial(outer)
                if excess >= 0:
                    root = brentq(lambda value: trial(value)[0], *sorted((inner, outer)))
                    # A switch between local minima can shrink the bracket
                    # without reaching the target. Check both RSS and amplitude
                    # at the root, since the outer trial can hit a bound first.
                    excess, amplitude_at_bound = trial(root)
                    if not amplitude_at_bound and abs(excess) <= rss_tolerance:
                        limits[side] = np.clip(np.exp(root), *bounds)
                        diagnostic.side(side, 'resolved')
                        break
                if amplitude_at_bound:
                    diagnostic.side(side, 'nuisance_bound', 'A response amplitude reached a bound.')
                    amplitude_blocked = True
                    break
                if not np.isfinite(excess):
                    diagnostic.side(side, 'optimization_failed', 'The constrained refit returned non-finite RSS.')
            except (RuntimeError, ValueError) as error:
                diagnostic.side(side, 'optimization_failed', str(error))
                break
            inner = outer

    if minima and np.all(np.isfinite(limits)):
        try:
            diagnostic.regions, amplitude_blocked = _supported_kd_regions(trial, inside, limits)
            if amplitude_blocked:
                diagnostic.region_error = 'A response amplitude reached a bound at an inner crossing.'
        except (RuntimeError, ValueError) as error:
            diagnostic.region_error = str(error)
    return limits, amplitude_blocked


def steady_state_one_site_asymmetric_ci95(kd_estimated, signal_lst, ligand_lst, initial_parameters,
                                          low_bounds, high_bounds, rss_desired=None, *, kd_bounds=None,
                                          diagnostics=None):
    """
    Calculate a profile-RSS 95% confidence interval for one-site steady-state Kd.

    Parameters
    ----------
    kd_estimated : float
        Positive Kd from the full fit.
    signal_lst : list
        Observed steady-state signals for each Smax group.
    ligand_lst : list
        Ligand concentrations for each Smax group.
    initial_parameters : list
        Former starting values for Smax, retained for compatibility. The
        optimum Smax at fixed Kd is calculated directly.
    low_bounds, high_bounds : list
        Final fit bounds for each Smax, excluding Kd. Profile refits widen
        these bounds by factors of 5, 50, and at most 1000 as needed.
    rss_desired : float, optional
        Residual sum of squares at the confidence threshold. By default,
        compute the F-test threshold from the fit with widened Smax bounds.
    kd_bounds : tuple of float, optional
        Final fit bounds for Kd. The lower bound can be zero and the upper
        bound must be finite. If omitted, use the historical search range
        from kd_estimated / 50000 to kd_estimated * 50000.
    diagnostics : dict, optional
        If given, record the Kd endpoint outcomes and attempted amplitude factors.

    Returns
    -------
    np.ndarray
        Lower and upper Kd limits, with NaN on any side where a Kd or Smax
        bound prevents an RSS threshold crossing.
    """
    if kd_bounds is None:
        kd_bounds = (kd_estimated / 5e4, kd_estimated * 5e4)
    kd_lower, kd_upper = kd_bounds
    if not (0 <= kd_lower <= kd_estimated <= kd_upper < np.inf and kd_estimated > 0):
        raise ValueError("Kd bounds must be finite, nonnegative, and contain the positive estimate.")

    groups = [(np.asarray(signal, dtype=float), np.asarray(conc, dtype=float))
              for signal, conc in zip(signal_lst, ligand_lst, strict=True)]
    n_points = sum(map(len, signal_lst))
    n_params = 1 + len(groups)
    diagnostic = _ProfileDiagnostic()
    if diagnostics is not None:
        diagnostics['Kd'] = diagnostic
    if rss_desired is None and n_points <= n_params:
        return np.full(2, np.nan)

    for amplitude_factor in _STEADY_STATE_AMPLITUDE_FACTORS:
        diagnostic.factors.append(amplitude_factor)
        lower, upper = _relaxed_steady_state_bounds(
            low_bounds, high_bounds, amplitude_start=0, amplitude_factor=amplitude_factor,
        )

        def profile_at(kd):
            """Fit each response amplitude at fixed Kd.

            Parameters
            ----------
            kd : float
                Positive dissociation constant in the input concentration units.

            Returns
            -------
            rss : float
                Total residual sum of squares across response groups.
            amplitude_at_bound : bool
                Whether the optimal amplitude reaches or would exceed a bound.
            """
            rss = 0.0
            amplitude_at_bound = False
            for (signal, concentrations), lo, hi in zip(groups, lower, upper, strict=True):
                # At fixed Kd, each group's Smax is a linear fit.
                basis = steady_state_one_site(concentrations, 1.0, kd)
                basis_norm = np.dot(basis, basis)
                if basis_norm == 0:
                    residual = signal
                else:
                    unconstrained_smax = np.dot(basis, signal) / basis_norm
                    smax = np.clip(unconstrained_smax, lo, hi)
                    residual = signal - smax * basis
                    amplitude_at_bound |= unconstrained_smax <= lo or unconstrained_smax >= hi
                rss += np.dot(residual, residual)
            return rss, amplitude_at_bound

        rss_target = rss_desired
        if rss_target is None:
            def rss_at(kd):
                """Evaluate the bounded amplitude fit at a fixed Kd.

                Parameters
                ----------
                kd : float
                    Trial dissociation constant in the input concentration units.

                Returns
                -------
                float
                    Residual sum of squares with the amplitudes refitted.
                """
                return profile_at(kd)[0]

            log_bounds = _steady_state_log_bounds(kd_estimated, kd_bounds)
            baseline = minimize_scalar(lambda log_kd: rss_at(np.exp(log_kd)),
                                       bounds=log_bounds, method='bounded', options={'xatol': 1e-11})
            # Check the original estimate and the bounds too, since bounded
            # minimization only evaluates points in the interior.
            candidates = np.clip(np.exp([baseline.x, *log_bounds]), *kd_bounds)
            kd_estimated = min([kd_estimated, *candidates], key=rss_at)
            rss_target = rss_p(rss_at(kd_estimated), n_points, n_params, 0.05)

        limits, amplitude_blocked = _steady_state_profile_limits(
            profile_at, kd_estimated, kd_bounds, rss_target, diagnostic=diagnostic,
        )
        if not amplitude_blocked:
            break

    return limits


def _best_steady_state_refit(fit_model, observed, starts, lower, upper, **kwargs):
    """Return the lowest finite RSS and nuisance parameters at one fixed value."""
    lowest = np.inf
    for initial in starts:
        try:
            candidate, _, predictions = fit_model(
                initial_parameters=np.clip(initial, lower, upper),
                low_bounds=lower, high_bounds=upper, **kwargs,
            )
        except (RuntimeError, ValueError):
            # A failed start need not invalidate another solution at this value.
            continue
        rss = get_rss(observed, concat_signal_lst(predictions))
        if rss < lowest:
            lowest, fitted = rss, candidate
    if not np.isfinite(lowest):
        raise ValueError("No constrained refit returned a finite RSS.")
    return lowest, fitted


def _steady_state_asymmetric_ci95(fit_model, signal_lst, ligand_lst, params, low_bounds, high_bounds,
                                  profile_names, *, amplitude_start, high_limits=np.inf,
                                  diagnostics=None, profile_starts=None, **fit_options):
    """Compute 95% RSS-profile intervals with relaxed nuisance bounds.

    Parameters
    ----------
    fit_model : callable
        Fits the full or constrained model and returns parameters, covariance,
        and predicted responses. It accepts fixed-parameter flags and values
        for each name in profile_names.
    signal_lst, ligand_lst : list of numpy.ndarray
        Observed steady-state responses and their concentrations by group.
    params, low_bounds, high_bounds : array_like
        Final fit values and bounds in the model's parameter order.
    profile_names : sequence of str
        Names of the leading parameters to profile, in parameter-vector order.
    amplitude_start : int
        Zero-based index of the first response amplitude in the full vector.
    high_limits : float or array_like, optional
        Physical upper limits on widened nuisance bounds. Defaults to infinity.
    profile_starts : callable, optional
        Given the profile name and trial value, yield extra starting points
        in the full parameter order. Compare these with the nearest cached
        solution and keep the lowest finite RSS.
    **fit_options : dict
        Extra arguments forwarded to the model fitter.

    Returns
    -------
    dict of str to float
        Lower and upper endpoints under the keys ``<name>_min95`` and
        ``<name>_max95``. A side without a usable crossing is NaN.
    """
    observed = concat_signal_lst(signal_lst)
    kwargs = dict(signal_lst=signal_lst, ligand_lst=ligand_lst, **fit_options)
    intervals = {}
    independent = fit_model is fit_steady_state_two_site and not fit_options.get("fit_sigma")
    if independent:
        doses = [np.asarray(c, dtype=float) for c in ligand_lst]

    for index, name in enumerate(profile_names):
        diagnostic = _ProfileDiagnostic()
        if diagnostics is not None:
            diagnostics[name] = diagnostic
        limits = np.full(2, np.nan)
        if observed.size > len(params):
            bounds = (low_bounds[index], high_bounds[index])
            free = np.arange(len(params)) != index
            # Removing the profiled parameter shifts the trailing amplitude block.
            amplitudes = slice(amplitude_start - 1, None)
            start = params
            for amplitude_factor in _STEADY_STATE_AMPLITUDE_FACTORS:
                diagnostic.factors.append(amplitude_factor)
                lower, upper = _relaxed_steady_state_bounds(
                    low_bounds, high_bounds, amplitude_start=amplitude_start,
                    amplitude_factor=amplitude_factor, high_limits=high_limits,
                )
                lower[index], upper[index] = bounds

                minima = []
                reference_options = dict(kwargs)
                if independent:
                    reference_options["_profile_minima"] = minima
                try:
                    best, _, fitted = fit_model(initial_parameters=np.clip(start, lower, upper),
                                                low_bounds=lower, high_bounds=upper, **reference_options)
                except (RuntimeError, ValueError) as error:
                    # An earlier attempt may still supply one usable endpoint.
                    for side in np.flatnonzero(~np.isfinite(limits)):
                        diagnostic.side(side, 'optimization_failed', str(error))
                    break

                rss_best = get_rss(observed, concat_signal_lst(fitted))
                target = rss_p(rss_best, observed.size, len(params), 0.05)
                free_lower, free_upper = lower[free], upper[free]
                if independent:
                    amplitude_bounds = np.asarray([free_lower, free_upper])
                refits = {best[index]: (rss_best, best[free])}

                def profile_at(value):
                    """Refit the nuisance parameters at a fixed profile value.

                    Parameters
                    ----------
                    value : float
                        Trial value in the profiled parameter's original units.

                    Returns
                    -------
                    rss : float
                        Residual sum of squares of the constrained refit.
                    amplitude_at_bound : bool
                        Whether any refitted amplitude is at a bound.
                    """
                    if independent and value not in refits:
                        refits[value] = _project_two_site_amplitudes(value, signal_lst, doses, amplitude_bounds)
                    elif value not in refits:
                        nearest = min(refits, key=lambda tried: abs(np.log(tried) - np.log(value)))
                        starts = [refits[nearest][1]]
                        if profile_starts is not None:
                            starts.extend(np.asarray(seed)[free] for seed in profile_starts(name, value))
                        refits[value] = _best_steady_state_refit(
                            fit_model, observed, starts, free_lower, free_upper,
                            **kwargs, **{f'fixed_{name}': True, f'{name}_value': value},
                        )
                    rss, fitted_params = refits[value]
                    # The numerical solver can stop just inside an active bound.
                    response = fitted_params[amplitudes]
                    at_lower = np.isclose(response, free_lower[amplitudes], rtol=1e-6, atol=1e-12)
                    at_upper = np.isclose(response, free_upper[amplitudes], rtol=1e-6, atol=1e-12)
                    return rss, bool(np.any(at_lower | at_upper))

                limits, amplitude_blocked = _steady_state_profile_limits(
                    profile_at, best[index], bounds, target, diagnostic=diagnostic, minima=minima,
                )
                if not amplitude_blocked:
                    break
                start = best

        intervals[f'{name}_min95'], intervals[f'{name}_max95'] = limits

    return intervals


class _UnidentifiableAssociation(ValueError):
    """The association observations cannot separate Kd and k_off with free Smax."""


def _has_distinct_doses(doses):
    """Ignore roundoff between positive doses without rounding the model inputs."""
    if len(doses) < 2:
        return False
    largest = max(doses)
    # Use a relative tolerance only, so the result is independent of concentration units.
    return largest - min(doses) > 8 * np.finfo(float).eps * largest


def _distinct_dose_times(points):
    """Count repeat measurements at one time using the same tolerance as the dose check."""
    distinct = []
    for dose, elapsed in sorted(points, key=lambda pair: (pair[1], pair[0])):
        if distinct:
            previous, time = distinct[-1]
            if time == elapsed and not _has_distinct_doses((previous, dose)):
                continue
        distinct.append((dose, elapsed))
    return distinct


def _has_unscored_predecessor(chained, retained):
    """Does a fully masked exposure supply the starting signal of a later trace?"""
    return any(link and not samples.size for link, samples in zip(chained[1:], retained))


def _check_association_doses(concentrations, times, chained, disso_durations, smax_groups):
    """Check the dose information actually retained in this fit or refit."""
    previous_samples = 0
    by_smax = {}
    for i, (dose, retained) in enumerate(zip(concentrations, times)):
        positive = retained[np.isfinite(retained) & (retained > 0)]
        if previous_samples and chained[i] and positive.size and disso_durations[i - 1] > 0:
            # The first injection supplies at most a plateau and k_obs.
            # The second can measure carryover directly at t=0. The pair
            # needs one observation per Smax plus two for the rates.
            current_samples = np.unique(positive).size + int(np.any(retained == 0))
            n_scales = 1 if smax_groups[i - 1] == smax_groups[i] else 2
            if previous_samples + current_samples >= n_scales + 2:
                return
        previous_samples = 0
        if positive.size and np.isfinite(dose) and dose > 0:
            # Endpoints suffice to distinguish one elapsed time from two or more.
            first, last = positive.min(), positive.max()
            previous_samples = 1 if first == last else 2
            points = by_smax.setdefault(smax_groups[i], set())
            dose = np.asarray(dose).item()
            points.add((dose, first))
            points.add((dose, last))

    # One observation per fitted Smax determines only its scale. Independent
    # traces need two distinct positive times each. A shared scale can also
    # connect a single observation at a second concentration to a full trace.
    distinct = (_distinct_dose_times(points) for points in by_smax.values() if len(points) > 1)
    informative = [points for points in distinct if len(points) > 1]
    doses = {dose for points in informative for dose, _ in points}
    if _has_distinct_doses(doses) and sum(len(points) - 1 for points in informative) >= 2:
        return

    raise _UnidentifiableAssociation(
        "A 1:1 fit with free Smax and no retained dissociation data after the switch "
        "requires two distinct positive concentrations or sufficiently sampled SCK "
        "carryover to estimate Kd and k_off. "
        "With local Smax, independent traces need two distinct positive elapsed times "
        "to qualify and one point after a wash cannot establish carryover. "
        "Include post-switch observations or use fit_single_exponentials() for k_obs."
    )


def fit_one_site_association(signal_lst, time_lst, analyte_conc_lst,
                             initial_parameters, low_bounds, high_bounds,
                             smax_idx=None,
                             shared_smax=False,
                             fixed_t0=True,
                             fixed_Kd=False, Kd_value=None,
                             fixed_koff=False, koff_value=None,
                             mask_lst=None, *, disso_time_lst=None, cycle_id=None,
                             fit_initial_state_at=None, guess_s0_at=None,
                             cycle_transitions=None, phase_switches=None, association_delays=None):
    """
    Global fit to a list of association traces - one-to-one binding model.

    Parameters
    ----------
    signal_lst : list
        List of signals to fit, each signal is a numpy array.
    time_lst : list
        List of time arrays.
    analyte_conc_lst : list
        List of analyte concentrations, each element is a numpy array.
    initial_parameters : list
        Initial guess for the parameters.
    low_bounds : list
        Lower bounds for the parameters.
    high_bounds : list
        Upper bounds for the parameters.
    smax_idx : list, optional
        List of indices for the s_max parameters, used if shared_smax is True.
    shared_smax : bool, optional
        If True, the s_max parameters are shared between the signals, default is False.
    fixed_t0 : bool, optional
        If True, t0 is fixed to 0, otherwise we fit it, default is True.
    fixed_Kd : bool, optional
        If True, Kd is fixed to Kd_value, default is False.
    Kd_value : float, optional
        Value of Kd to use if fixed_Kd is True.
    fixed_koff : bool, optional
        If True, koff is fixed to koff_value, default is False.
    koff_value : float, optional
        Value of koff to use if fixed_koff is True.
    mask_lst : list, optional
        Boolean array per trace, True for the points to fit (see trim_masks).
        The model is still evaluated at every point. Default fits every point.

    cycle_id : sequence, optional
        One cycle ID per trace in acquisition order, with each cycle in a
        consecutive block. Use None for independent traces. When omitted,
        the fitter uses its historical timing rules.
    disso_time_lst : sequence of array_like, optional
        Dissociation times on the same clock as association. Without cycle
        IDs, these times identify consecutive injections using the same
        timing rules as the joint fit. Only association responses are scored.
    cycle_transitions : sequence, optional
        A (dissociation tail, association head) pair for each recorded
        transition from a preceding injection, otherwise None.
    association_delays : sequence, optional
        Seconds from a known empty start to the first association reading per
        trace. Use zero for linked steps and fitted starting occupancies.
    phase_switches : sequence, optional
        Each entry is None or (association duration from first sample,
        delay to first dissociation sample) in seconds at the recorded switch.
    fit_initial_state_at : int or sequence of int, optional
        Fit one initial occupancy fraction in [0, 1] per specified trace.
        Fractions follow the capacities in the parameter vector. The starting
        response is the fraction times the trace's Smax. This takes precedence
        over a fixed starting signal for the same trace.
    guess_s0_at : int or sequence of int, optional
        Estimate the starting signal at this trace if a previous injection
        was omitted.

    Returns
    -------
    list
        Fitted parameters.
    np.ndarray
        Covariance matrix of the fitted parameters.
    list
        Fitted values for each signal, same dimensions as signal_lst.

    Raises
    ------
    ValueError
        When Kd and k_off are both free, independent association curves
        require two distinct positive concentrations after masking. With local
        Smax, at least one trace per qualifying dose must retain two distinct
        positive elapsed times with finite responses. A linked SCK pair across a nonzero dissociation
        must supply two rate constraints in addition to its fitted Smax values.
    """
    all_signal = concat_signal_lst(signal_lst)

    time_lst, mask_lst = _model_clocks(time_lst, mask_lst)
    # Reference each association to the same phase start as the joint fit.
    chained = [False] * len(time_lst)
    s0_guesses = [0.0] * len(time_lst)
    guess_s0_at = frozenset(_trace_indices(guess_s0_at))
    restarts = set(guess_s0_at).union(_trace_indices(fit_initial_state_at))
    if cycle_id is not None and disso_time_lst is None:
        raise ValueError("disso_time_lst is required for cycle-aware association fitting.")
    if disso_time_lst is not None:
        starts_empty, chained = association_state_flags(
            time_lst, disso_time_lst, cycle_id, cycle_transitions=cycle_transitions)
        s0_guesses = initial_signal_guesses_where_needed(
            time_lst, signal_lst, disso_time_lst, assoc_mask_lst=mask_lst,
            fit_initial_state_at=fit_initial_state_at,
            cycle_id=cycle_id, guess_s0_at=guess_s0_at, cycle_transitions=cycle_transitions)
        for i, empty in enumerate(starts_empty):
            if i in restarts:
                chained[i] = False
            elif empty:
                s0_guesses[i] = 0.0
            elif not chained[i]:
                # Without a wash clock the estimate already refers to the first reading.
                restarts.add(i)
    tails, heads = _sck_sampling_gaps(cycle_transitions, len(time_lst), association_delays)
    assoc_tails, disso_heads = _association_switch_gaps(time_lst, phase_switches)
    # A fitted or extrapolated restart refers to the first sample.
    # Empty starts and propagated states include the pre-sample delay.
    time_lst = [np.array(t) - np.min(t) + (0. if i in restarts else heads[i])
                for i, t in enumerate(time_lst)]
    assoc_grid = [np.r_[t, t[-1] + tail] if tail else t for t, tail in zip(time_lst, assoc_tails)]
    durations = None
    if disso_time_lst is not None:
        spans = [last - first if first is not None else 0.0
                 for first, last in map(phase_edges, disso_time_lst)]
        durations = np.asarray(spans) + disso_heads + tails
    mask = _concat_masks([mask_lst], [signal_lst])

    start = 3 - sum([fixed_t0, fixed_Kd, fixed_koff])
    responses = smax_idx if shared_smax else range(len(signal_lst))
    initial_parameters, low_bounds, high_bounds, state_layout = _initial_state_layout(
        initial_parameters, low_bounds, high_bounds, fit_initial_state_at,
        signal_lst, mask_lst, start, responses, fractions=(None,))

    # Pre-compute slice boundaries
    _n_traces = len(time_lst)
    _lengths  = [len(t) for t in time_lst]
    _total    = sum(_lengths)
    _offsets  = np.empty(_n_traces + 1, dtype=int)
    _offsets[0] = 0
    for _k, _n in enumerate(_lengths):
        _offsets[_k + 1] = _offsets[_k] + _n

    def fit_fx(dummyVariable, *args):
        """Evaluate the global one-site association model for the optimizer."""
        Kd = Kd_value if fixed_Kd else args[0]
        Koff = koff_value if fixed_koff else args[1 - sum([fixed_Kd])]
        t0 = args[2 - sum([fixed_Kd, fixed_koff])] if not fixed_t0 else 0

        # The design check passes a complex parameter vector.
        out = np.empty(_total, dtype=np.result_type(float, Kd))
        prev_disso_end = 0.0
        for i in range(_n_traces):
            t            = assoc_grid[i]
            analyte_conc = analyte_conc_lst[i]
            s_max        = args[start+smax_idx[i]] if shared_smax else args[start + i]
            if i in state_layout:
                s0 = s_max * args[state_layout[i].start]
            else:
                s0 = prev_disso_end if chained[i] and i not in guess_s0_at else s0_guesses[i]
            predicted = one_site_association_analytical(t, s0, s_max, Koff, Kd, analyte_conc, t0)
            out[_offsets[i]:_offsets[i + 1]] = predicted[:_lengths[i]]
            if durations is not None:
                prev_disso_end = predicted[-1] * np.exp(-Koff * durations[i])
        return out

    # Edited with AI assistance: optional masks of the points to fit (trim_time).
    fit_fx_points, signal_points = _fit_points(fit_fx, all_signal, mask)

    if not fixed_Kd and not fixed_koff:
        retained = time_lst if mask is None else [
            t[m] for t, m in zip(time_lst, np.split(mask, _offsets[1:-1]))]
        masked_predecessor = _has_unscored_predecessor(chained, retained)
        if not masked_predecessor:
            _check_association_doses(analyte_conc_lst, retained, chained, durations, responses)
        if masked_predecessor or state_layout:
            # The dose count cannot account for a masked exposure's private
            # Smax or a free starting occupancy, even after a terminal omission.
            def jac_points(x, *args):
                """Complex-step derivatives through every association and wash."""
                params = np.array(args, dtype=complex)
                jac = np.empty((signal_points.size, len(args)))
                for j, value in enumerate(args):
                    params[j] = value + 1e-20j
                    jac[:, j] = fit_fx_points(x, *params).imag / 1e-20
                    params[j] = value
                return jac

            shifts = () if fixed_t0 else (0.,)
            _check_kinetic_rate_rank(jac_points, analyte_conc_lst, assoc_grid, shifts, len(initial_parameters))

    global_fit_params, cov = _curve_fit_with_local_smax(
        fit_fx_points, 1, signal_points, initial_parameters, (low_bounds, high_bounds),
        local_smax=None if shared_smax else slice(start, start + _n_traces),
    )

    predicted_curve = fit_fx(1, *global_fit_params)

    fitted_values_assoc = []
    for _k in range(_n_traces):
        fitted_values_assoc.append(predicted_curve[_offsets[_k]:_offsets[_k + 1]])

    return global_fit_params, cov, fitted_values_assoc

def fit_one_site_dissociation(signal_lst, time_lst,
                             initial_parameters, low_bounds, high_bounds,
                             fixed_t0=True,
                             fixed_koff=False, koff_value=None,
                             fit_s0=True,
                             mask_lst=None):
    """
    Global fit to a list of dissociation traces - one-to-one binding model.

    Parameters
    ----------
    signal_lst : list
        List of signals to fit, each signal is a numpy array.
    time_lst : list
        List of time arrays.
    initial_parameters : list
        Initial guess for the parameters.
    low_bounds : list
        Lower bounds for the parameters.
    high_bounds : list
        Upper bounds for the parameters.
    fixed_t0 : bool, optional
        If True, t0 is fixed to 0, otherwise we fit it, default is True.
    fixed_koff : bool, optional
        If True, koff is fixed to koff_value, default is False.
    koff_value : float, optional
        Value of koff to use if fixed_koff is True.
    fit_s0 : bool, optional
        If True, s0 is fitted, otherwise it is fixed to the first value of the signal, default is True.
    mask_lst : list, optional
        Boolean array per trace, True for the points to fit (see trim_masks).
        The model is still evaluated at every point. Default fits every point.

    Returns
    -------
    list
        Fitted parameters.
    np.ndarray
        Covariance matrix of the fitted parameters.
    list
        Fitted values for each signal, same dimensions as signal_lst.
    """
    all_signal = concat_signal_lst(signal_lst)

    time_lst, mask_lst = _model_clocks(time_lst, mask_lst)

    # Start at time zero
    time_lst = [t - t[0] for t in time_lst]

    if not fit_s0:
        s0_all = [s[0] for s in signal_lst]

    # Pre-compute slice boundaries
    _n_traces = len(time_lst)
    _lengths  = [len(t) for t in time_lst]
    _total    = sum(_lengths)
    _offsets  = np.empty(_n_traces + 1, dtype=int)
    _offsets[0] = 0
    for _k, _n in enumerate(_lengths):
        _offsets[_k + 1] = _offsets[_k] + _n

    def fit_fx(dummyVariable, *args):
        """Evaluate the global one-site dissociation model for the optimizer."""
        Koff = koff_value if fixed_koff else args[0]
        t0 = args[1 - sum([fixed_koff])] if not fixed_t0 else 0

        if fit_s0:
            s0_vals = args[( 2 - sum([fixed_koff,fixed_t0]) ):]
        else:
            s0_vals = s0_all

        out = np.empty(_total)
        for _k, (t, s0) in enumerate(zip(time_lst, s0_vals)):
            out[_offsets[_k]:_offsets[_k + 1]] = one_site_dissociation_analytical(t, s0, Koff, t0)
        return out

    # Edited with AI assistance: analytic Jacobian of s0 * exp(-koff * (t + t0)), so
    # each iteration needs no extra model evaluations for finite differences.
    def jac_fx(dummyVariable, *args):
        """Derivatives of the global dissociation model with respect to the fitted parameters."""
        Koff = koff_value if fixed_koff else args[0]
        t0 = args[1 - sum([fixed_koff])] if not fixed_t0 else 0
        s0_start = 2 - sum([fixed_koff, fixed_t0])
        s0_vals = args[s0_start:] if fit_s0 else s0_all

        jac = np.zeros((_total, len(args)))
        for _k, (t, s0) in enumerate(zip(time_lst, s0_vals)):
            rows = slice(_offsets[_k], _offsets[_k + 1])
            decay = np.exp(-Koff * (t + t0))
            if not fixed_koff:
                jac[rows, 0] = -(t + t0) * s0 * decay
            if not fixed_t0:
                jac[rows, s0_start - 1] = -Koff * s0 * decay
            if fit_s0:
                jac[rows, s0_start + _k] = decay
        return jac

    # Edited with AI assistance: optional masks of the points to fit (trim_time).
    mask = _concat_masks([mask_lst], [signal_lst])
    fit_fx_points, signal_points = _fit_points(fit_fx, all_signal, mask)

    global_fit_params, cov = curve_fit(fit_fx_points, 1, signal_points,
                                       p0=initial_parameters,
                                       bounds=(low_bounds, high_bounds),
                                       jac=_jac_points(jac_fx, mask))

    predicted_curve = fit_fx(1, *global_fit_params)

    fitted_values_disso = []
    for _k in range(_n_traces):
        fitted_values_disso.append(predicted_curve[_offsets[_k]:_offsets[_k + 1]])

    return global_fit_params, cov, fitted_values_disso



def _check_joint_affinity(concentrations, times, groups, initial_states):
    """Require a response comparison that cannot be absorbed by one Smax per group.

    Once decay determines k_off, each dissociation series still supplies
    just one association endpoint. Compare positive doses, exposure times
    and starting states, allowing a linked injection to inherit binding.
    """
    by_group = {}
    for i, (dose, elapsed, group) in enumerate(zip(concentrations, times, groups)):
        if not np.isfinite(dose) or dose <= 0:
            continue
        positive = elapsed[np.isfinite(elapsed) & (elapsed > 0)]
        if not positive.size:
            continue
        if positive.min() != positive.max():
            return
        # Repeated independent injections with the same exposure and
        # initial response measure the same amplitude, even across washes.
        point = (dose, positive[0], initial_states[i])
        if group in by_group and by_group[group] != point:
            return
        by_group[group] = point

    raise _UnidentifiableAssociation(
        "The retained 1:1 observations cannot distinguish Kd from Smax. "
        "Retain more association samples, share Smax across distinct doses "
        "when appropriate, or fit dissociation alone for k_off."
    )


def _check_kinetic_rate_rank(jacobian, concentrations, times, shifts, n_params):
    """Require two rate directions after accounting for capacities, starts and timing.

    A single post-switch sample need not identify a decay, and an unknown
    start time can absorb a change in affinity. Probe the actual retained
    design with its Jacobian, including linked starting states.
    Use representative rates independent of the optimizer seed so that a
    saturated starting guess cannot rule out an informative experiment.
    """
    dose_scale = max(concentrations)
    time_scale = max(t[-1] for t in times)
    if dose_scale <= 0 or time_scale <= 0:
        raise _UnidentifiableAssociation("A positive dose and exposure time are required to estimate both rates.")
    probe = np.ones(n_params)
    probe[2:2 + len(shifts)] = shifts
    # Retry at another point to avoid a coincidental dependence (for
    # instance, a nonzero initial response equal to a trial equilibrium).
    for factor in (1., 0.4):
        probe[:2] = dose_scale * factor, factor / time_scale
        jac = jacobian(1, *probe)
        # Normalize nonempty columns to make the test independent of units.
        norms = np.linalg.norm(jac, axis=0)
        jac /= np.where(norms > 0, norms, 1.)
        nuisance = np.linalg.matrix_rank(jac[:, 2:], tol=1e-10)
        if np.linalg.matrix_rank(jac, tol=1e-10) == nuisance + 2:
            return

    raise _UnidentifiableAssociation(
        "The retained observations cannot distinguish both Kd and k_off "
        "from Smax and any fitted starting occupancies or start times. "
        "Retain more distinct samples or fix known starting conditions."
    )


def fit_one_site_assoc_and_disso(assoc_signal_lst, assoc_time_lst, analyte_conc_lst,
                                 disso_signal_lst, disso_time_lst,
                                 initial_parameters, low_bounds, high_bounds,
                                 smax_idx=None,
                                 shared_smax=False,
                                 fixed_t0=True,
                                 fixed_Kd=False, Kd_value=None,
                                 fixed_koff=False, koff_value=None,
                                 s0_guesses=None,
                                 assoc_mask_lst=None, disso_mask_lst=None,
                                 *, cycle_id=None, fit_initial_state_at=None, guess_s0_at=None,
                                 cycle_transitions=None, phase_switches=None, association_delays=None,
                                 _seed_only=False):
    """
    Global fit to a set of association and dissociation traces - one-to-one binding model.
    
    Parameters
    ----------
    assoc_signal_lst : list
        List of association signals to fit, each signal is a numpy array.
    assoc_time_lst : list
        List of association time arrays.
    analyte_conc_lst : list
        List of analyte concentrations, each element is a numpy array.
    disso_signal_lst : list
        List of dissociation signals to fit, each signal is a numpy array.
    disso_time_lst : list
        List of dissociation time arrays.
    initial_parameters : list
        Initial guess for the parameters.
    low_bounds : list
        Lower bounds for the parameters.
    high_bounds : list
        Upper bounds for the parameters.
    smax_idx : list, optional
        List of indices for the s_max parameters, used if shared_smax is True.
    shared_smax : bool, optional
        If True, the s_max parameters are shared between traces, default is False.
    fixed_t0 : bool, optional
        If True, t0 is fixed to 0, otherwise we fit it, default is True.
    fixed_Kd : bool, optional
        If True, Kd is fixed to Kd_value, default is False.
    Kd_value : float, optional
        Value of Kd to use if fixed_Kd is True.
    fixed_koff : bool, optional
        If True, koff is fixed to koff_value, default is False.
    koff_value : float, optional
        Value of koff to use if fixed_koff is True.
    s0_guesses : list, optional
        Initial signal of each association trace that is not continuous with the
        previous dissociation, from initial_signal_guesses_where_needed. Computed
        here if None; pass it to avoid recomputing it when fitting the same data
        many times.
        
    assoc_mask_lst, disso_mask_lst : list, optional
        Boolean array per association / dissociation trace, True for the points
        to fit (see trim_masks). The model is still evaluated at every point,
        from the first time point of each step. Default fits every point.

    cycle_id : sequence, optional
        One cycle ID per trace in acquisition order, with each cycle in a
        consecutive block. Use None for independent traces. When omitted,
        the fitter uses its historical timing rules.
    cycle_transitions : sequence, optional
        A (dissociation tail, association head) pair for each recorded
        transition from a preceding injection, otherwise None.
    association_delays : sequence, optional
        Seconds from a known empty start to the first association reading per
        trace. Use zero for linked steps and fitted starting occupancies.
    phase_switches : sequence, optional
        Each entry is None or (association duration from first sample,
        delay to first dissociation sample) in seconds at the recorded switch.
    fit_initial_state_at : int or sequence of int, optional
        Fit one initial occupancy fraction in [0, 1] per specified trace.
        Fractions follow the capacities in the parameter vector. The starting
        response is the fraction times the trace's Smax. This takes precedence
        over a fixed starting signal for the same trace.
    guess_s0_at : int or sequence of int, optional
        Estimate the starting signal from the observations at this injection.
        Used when a preceding injection is omitted during leave-one-out.
    _seed_only : bool, optional
        Internal optimization used only to initialize another kinetic model.

    Returns
    -------
    list
        Fitted parameters.
    np.ndarray
        Covariance matrix of the fitted parameters.
    list
        Fitted values for each association signal, same dimensions as assoc_signal_lst.
    list
        Fitted values for each dissociation signal, same dimensions as disso_signal_lst.

    Raises
    ------
    ValueError
        If Kd and k_off are both free and the retained observations
        cannot distinguish them from each other or from Smax.
    """

    all_signal_assoc = concat_signal_lst(assoc_signal_lst)
    all_signal_disso = concat_signal_lst(disso_signal_lst)

    time_lst_assoc, assoc_mask_lst = _model_clocks(assoc_time_lst, assoc_mask_lst)
    time_lst_disso, disso_mask_lst = _model_clocks(disso_time_lst, disso_mask_lst)

    time_lst_disso = [t - t[0] for t in time_lst_disso]

    start = 2 - sum([fixed_Kd, fixed_koff])

    n_t0s = len(np.unique(smax_idx))*(not fixed_t0)
    responses = smax_idx if shared_smax else range(len(assoc_signal_lst))
    initial_parameters, low_bounds, high_bounds, state_layout = _initial_state_layout(
        initial_parameters, low_bounds, high_bounds, fit_initial_state_at,
        assoc_signal_lst, assoc_mask_lst, start + n_t0s, responses, fractions=(None,))

    starts_empty, chained = association_state_flags(
        time_lst_assoc, disso_time_lst, cycle_id, cycle_transitions=cycle_transitions)
    tails, heads = _sck_sampling_gaps(cycle_transitions, len(time_lst_assoc), association_delays)
    assoc_tails, disso_heads = _association_switch_gaps(time_lst_assoc, phase_switches)
    time_lst_disso = [t + head if head else t for t, head in zip(time_lst_disso, disso_heads)]
    dissociation_end = [t[-1] + tail for t, tail in zip(time_lst_disso, tails)]

    # Edited with AI assistance: the guess is used only for traces that are not
    # continuous in time, and can be passed in when the same data is refitted many
    # times (the confidence intervals refit it about a hundred times).
    guess_s0_at = frozenset(_trace_indices(guess_s0_at))
    if s0_guesses is None:
        s0_guesses = initial_signal_guesses_where_needed(
            assoc_time_lst, assoc_signal_lst, disso_time_lst, assoc_mask_lst=assoc_mask_lst,
            fit_initial_state_at=fit_initial_state_at,
            cycle_id=cycle_id, guess_s0_at=guess_s0_at, cycle_transitions=cycle_transitions)
    missing_guesses = [i for i in guess_s0_at if i not in state_layout and s0_guesses[i] is None]
    if missing_guesses:
        s0_guesses = list(s0_guesses)
        guesses = guess_initial_signal(
            [assoc_time_lst[i] for i in missing_guesses], [assoc_signal_lst[i] for i in missing_guesses],
            mask_lst=None if assoc_mask_lst is None else [assoc_mask_lst[i] for i in missing_guesses])
        for i, value in zip(missing_guesses, guesses):
            s0_guesses[i] = value

    s0s = s0_guesses

    # Pre-compute slice boundaries for output array
    _n_traces = len(time_lst_assoc)
    _a_lengths = [len(t) for t in time_lst_assoc]
    _d_lengths = [len(t) for t in time_lst_disso]
    _total_a = sum(_a_lengths)
    _total_d = sum(_d_lengths)
    _total   = _total_a + _total_d

    _a_offsets = np.empty(_n_traces + 1, dtype=int)
    _a_offsets[0] = 0
    for _k in range(_n_traces):
        _a_offsets[_k + 1] = _a_offsets[_k] + _a_lengths[_k]

    _d_offsets = np.empty(_n_traces + 1, dtype=int)
    _d_offsets[0] = _total_a
    for _k in range(_n_traces):
        _d_offsets[_k + 1] = _d_offsets[_k] + _d_lengths[_k]

    # Edited with AI assistance: the model and its analytic Jacobian share one
    # evaluation. The optimizer asks for the Jacobian at the point where it has just
    # evaluated the model, so the exponentials of that call are kept and reused.
    # An association that starts where the previous dissociation ended inherits the
    # derivatives of that signal.
    t_rel_assoc = []
    for time, head, tail in zip(time_lst_assoc, heads, assoc_tails):
        relative = time - time[0] + head
        t_rel_assoc.append(np.r_[relative, relative[-1] + tail] if tail else relative)
    i_kd   = None if fixed_Kd else 0
    i_koff = None if fixed_koff else 1 - sum([fixed_Kd])
    _last  = {'args': None}

    def evaluate(args):
        """Model values, and per trace the terms the Jacobian needs."""
        if _last['args'] == args:
            return _last['out'], _last['terms']

        Kd   = Kd_value if fixed_Kd else args[0]
        Koff = koff_value if fixed_koff else args[1 - sum([fixed_Kd])]

        out = np.empty(_total)
        terms = []
        prev_disso_end = 0.0

        for i in range(_n_traces):
            analyte_conc = analyte_conc_lst[i]

            t0    = args[start + smax_idx[i]] if not fixed_t0 else 0
            s_max = args[start+smax_idx[i]+n_t0s] if shared_smax else args[start + i + n_t0s]

            if i in state_layout:
                s0, carries_state = s_max * args[state_layout[i].start], False
            elif i in guess_s0_at:
                s0, carries_state = s0s[i], False
            elif starts_empty[i]:
                s0, carries_state = 0.0, False
            elif chained[i]:
                s0, carries_state = prev_disso_end, True
            else:
                s0, carries_state = s0s[i], False

            # Before onset keep the starting signal, including any SCK carryover.
            tau   = np.maximum(t_rel_assoc[i] - t0, 0.)
            rate  = Koff * (analyte_conc + Kd) / Kd
            s_eq  = (analyte_conc / (analyte_conc + Kd)) * s_max
            decay = np.exp(-rate * tau)
            y_assoc = s_eq + (s0 - s_eq) * decay
            out[_a_offsets[i]:_a_offsets[i + 1]] = y_assoc[:_a_lengths[i]]

            s0_d    = y_assoc[-1]
            decay_d = np.exp(-Koff * time_lst_disso[i])
            y_disso = s0_d * decay_d
            out[_d_offsets[i]:_d_offsets[i + 1]] = y_disso

            terminal_decay = np.exp(-Koff * dissociation_end[i])
            prev_disso_end = s0_d * terminal_decay
            terms.append((tau, rate, s_eq, s0, carries_state, decay, s0_d, decay_d, s_max, terminal_decay))

        _last.update(args=args, out=out, terms=terms)
        return out, terms

    def fit_fx(dummyVariable, *args):
        """Evaluate the global one-site association and dissociation model."""
        return evaluate(args)[0].copy()

    def jac_fx(dummyVariable, *args):
        """Derivatives of the global one-site model with respect to the fitted parameters."""
        _, terms = evaluate(args)
        Kd   = Kd_value if fixed_Kd else args[0]
        Koff = koff_value if fixed_koff else args[1 - sum([fixed_Kd])]

        jac = np.zeros((_total, len(args)))
        prev_disso_grad = None

        for i, (tau, rate, s_eq, s0, carries_state, decay, s0_d, decay_d, s_max, terminal_decay) in enumerate(terms):
            analyte_conc = analyte_conc_lst[i]
            i_t0   = start + smax_idx[i] if not fixed_t0 else None
            i_smax = start + smax_idx[i] + n_t0s if shared_smax else start + i + n_t0s
            rows_a = slice(_a_offsets[i], _a_offsets[i + 1])
            rows_d = slice(_d_offsets[i], _d_offsets[i + 1])

            # Association: d/dp [s_eq + (s0 - s_eq) * exp(-rate * (t - t0))]
            block = np.zeros((len(tau), len(args))) if assoc_tails[i] else jac[rows_a]
            if carries_state:
                np.multiply(decay[:, None], prev_disso_grad, out=block)
            elif i in state_layout:
                # s0 = Smax * occupancy. Both derivatives propagate into later injections.
                i_state = state_layout[i].start
                block[:, i_state] = s_max * decay
                block[:, i_smax] = args[i_state] * decay
            amplitude = (s0 - s_eq) * decay
            block[:, i_smax] += (1 - decay) * (analyte_conc / (analyte_conc + Kd))
            if i_kd is not None:
                block[:, i_kd] += ((1 - decay) * (-analyte_conc * s_max / (analyte_conc + Kd) ** 2)
                                   + amplitude * tau * (Koff * analyte_conc / Kd ** 2))
            if i_koff is not None:
                block[:, i_koff] -= amplitude * tau * ((analyte_conc + Kd) / Kd)
            if i_t0 is not None:
                # Use the flat side of the delayed response at the onset.
                block[:, i_t0] += amplitude * rate * (tau > 0)
            if assoc_tails[i]:
                jac[rows_a] = block[:_a_lengths[i]]

            # Dissociation: d/dp [s0_d * exp(-koff * t)], s0_d = end of the association
            block_d = jac[rows_d]
            np.multiply(decay_d[:, None], block[-1], out=block_d)
            if i_koff is not None:
                block_d[:, i_koff] -= time_lst_disso[i] * (s0_d * decay_d)

            prev_disso_grad = terminal_decay * block[-1]
            if i_koff is not None:
                prev_disso_grad[i_koff] -= dissociation_end[i] * s0_d * terminal_decay

        return jac

    all_signal = np.concatenate([all_signal_assoc,all_signal_disso], axis=0)

    # Edited with AI assistance: optional masks of the points to fit (trim_time).
    mask = _concat_masks([assoc_mask_lst, disso_mask_lst], [assoc_signal_lst, disso_signal_lst])
    jac_points = _jac_points(jac_fx, mask)
    check_rates = not (_seed_only or fixed_Kd or fixed_koff)
    if check_rates:
        # A sample at the switch measures the association endpoint. Only
        # later samples can add a direct dissociation constraint.
        retained_assoc = []
        has_decay = False
        for i, td in enumerate(time_lst_disso):
            if mask is not None:
                td = td[mask[_d_offsets[i]:_d_offsets[i + 1]]]
            if np.any(td > 0) and (analyte_conc_lst[i] > 0 or not starts_empty[i] or i in guess_s0_at):
                has_decay = True
            ta = t_rel_assoc[i][:_a_lengths[i]]
            if mask is not None:
                ta = ta[mask[_a_offsets[i]:_a_offsets[i + 1]]]
            if td.size:
                ta = np.append(ta, t_rel_assoc[i][-1])
            retained_assoc.append(ta)
        links = [linked and i not in guess_s0_at and i not in state_layout
                 for i, linked in enumerate(chained)]
        groups = smax_idx if shared_smax else range(_n_traces)
        if has_decay:
            # A linked injection inherits a model-dependent starting level.
            initial_states = [
                ('fitted', i) if i in state_layout else ('carry', i) if links[i] else
                0.0 if starts_empty[i] and i not in guess_s0_at else s0s[i]
                for i in range(_n_traces)
            ]
            _check_joint_affinity(analyte_conc_lst, retained_assoc, groups, initial_states)
        elif not _has_unscored_predecessor(links, retained_assoc):
            # With masked exposures the rank check below includes their
            # carryover, even when no dissociation samples are scored.
            _check_association_doses(analyte_conc_lst, retained_assoc, links, dissociation_end, groups)

    fit_fx_points, signal_points = _fit_points(fit_fx, all_signal, mask)
    smax_start = start + n_t0s
    t0_slice = slice(start, smax_start)

    # Near a timing limit the bound-scaled gradient can be tiny while
    # the optimum is still on the limit. Resolve that distinction in
    # fixed-rate profiles without changing the primary fit or LOO.
    tolerances = dict(gtol=None, ftol=1e-12, xtol=1e-12) if n_t0s and (fixed_Kd or fixed_koff) else {}

    def solve(seed):
        return curve_fit_log_scale(
            fit_fx_points, 1, signal_points, p0=seed, bounds=(low_bounds, high_bounds),
            jac=jac_points, **tolerances,
            local_smax=None if shared_smax else slice(smax_start, smax_start + _n_traces),
        )

    def check_timing(shifts):
        _check_kinetic_rate_rank(jac_points, analyte_conc_lst, t_rel_assoc, shifts, len(initial_parameters))

    def check_solution(params):
        # Treat roundoff at a sample time like the flat side of onset.
        # The fitted parameters and the optimizer Jacobian are unchanged.
        shifts = params[t0_slice].copy()
        for group, times in zip(smax_idx, t_rel_assoc):
            near = times[np.abs(times - shifts[group]) <= 1e-7]
            if near.size:
                shifts[group] = max(shifts[group], near.max())
        check_timing(shifts)

    if not check_rates or not n_t0s:
        if check_rates:
            check_timing(())
        global_fit_params, cov = solve(initial_parameters)
    else:
        lower = np.asarray(low_bounds[t0_slice])
        baseline = np.clip(np.zeros(n_t0s), lower, high_bounds[t0_slice])
        # At zero onset a sample at t=0 carries no rate information. A
        # fitted delay can also remove a point that was informative at zero.
        rejected = None
        try:
            check_timing(baseline)
            global_fit_params, cov = solve(initial_parameters)
            rejected = global_fit_params
            check_solution(global_fit_params)
        except _UnidentifiableAssociation:
            seed = initial_parameters if rejected is None else rejected
            earlier = np.array(seed, dtype=float, copy=True)
            earlier[t0_slice] = (lower + baseline) / 2
            check_timing(earlier[t0_slice])
            global_fit_params, cov = solve(earlier)
            check_solution(global_fit_params)
            # An equally good rank-deficient solution still leaves the rates
            # ambiguous. This also prevents noise at t=0 alone from making
            # a slightly negative onset appear to resolve a sparse design.
            if rejected is None:
                rejected = global_fit_params.copy()
                rejected[t0_slice] = baseline
            rss = get_rss(signal_points, fit_fx_points(1, *global_fit_params))
            alternative = get_rss(signal_points, fit_fx_points(1, *rejected))
            n, p = signal_points.size, len(global_fit_params)
            if alternative <= (rss_p(rss, n, p, .05) if n > p else rss):
                raise

    predicted_curve = fit_fx(1, *global_fit_params)

    fitted_values_assoc = []
    for _k in range(_n_traces):
        fitted_values_assoc.append(predicted_curve[_a_offsets[_k]:_a_offsets[_k + 1]])

    fitted_values_disso = []
    for _k in range(_n_traces):
        fitted_values_disso.append(predicted_curve[_d_offsets[_k]:_d_offsets[_k + 1]])

    return global_fit_params, cov, fitted_values_assoc, fitted_values_disso


def fit_two_site_assoc_and_disso(assoc_signal_lst, assoc_time_lst, analyte_conc_lst,
                                 disso_signal_lst, disso_time_lst,
                                 initial_parameters, low_bounds, high_bounds,
                                 smax_idx=None,
                                 shared_smax=False,
                                 fixed_t0=True,
                                 fixed_Kd=False, Kd_value=None,
                                 fixed_koff=False, koff_value=None,
                                 fit_sigma=False,
                                 assoc_mask_lst=None, disso_mask_lst=None,
                                 *, fit_initial_state_at=None, cycle_id=None, cycle_transitions=None,
                                 phase_switches=None, association_delays=None, _profile_populations=False,
                                 fixed_sigma=False, sigma_value=None):
    """
    Global fit to association and dissociation traces - two-site binding model.

    Parameters follow the same structure as `fit_one_site_assoc_and_disso`,
    but each trace uses two amplitudes: Rmax_PL and Rmax_LPL.
    Optional cooperativity can be fitted through a shared sigma.

    With both kinetic parameters free, the parameter order depends on cooperativity.

    - With ``fit_sigma=False``, use ``[Kd, koff, (t0...), (Rmax_PL, Rmax_LPL)...]``.
    - With ``fit_sigma=True``, use ``[Kd, koff, sigma, (t0...), (Rmax_PL, Rmax_LPL)...]``.

    Omit any fixed parameter from the input vector and its bounds.

    Parameters
    ----------
    assoc_signal_lst : list
        List of association signals to fit, each signal is a numpy array.
    assoc_time_lst : list
        List of association time arrays.
    analyte_conc_lst : list
        List of analyte concentrations, each element is a numpy array.
    disso_signal_lst : list
        List of dissociation signals to fit, each signal is a numpy array.
    disso_time_lst : list
        List of dissociation time arrays.
    initial_parameters : list
        Initial guess for the parameters.
    low_bounds : list
        Lower bounds for the parameters.
    high_bounds : list
        Upper bounds for the parameters.
    smax_idx : list, optional
        List of indices for the s_max parameters, used if shared_smax is True.
    shared_smax : bool, optional
        If True, the s_max parameters are shared between traces, default is False.
    fixed_t0 : bool, optional
        If True, t0 is fixed to 0, otherwise we fit it, default is True.
    fixed_Kd : bool, optional
        If True, Kd is fixed to Kd_value, default is False.
    Kd_value : float, optional
        Value of Kd to use if fixed_Kd is True.
    fixed_koff : bool, optional
        If True, koff is fixed to koff_value, default is False.
    koff_value : float, optional
        Value of koff to use if fixed_koff is True.
    fit_sigma : bool, optional
        If True, fit sigma as a shared parameter for cooperativity, default is False.
    fixed_sigma : bool, optional
        Use the cooperative model with sigma fixed to ``sigma_value``.
    sigma_value : float, optional
        Positive value of sigma when ``fixed_sigma`` is True.
    cycle_transitions : sequence, optional
        A (dissociation tail, association head) pair for each recorded
        transition from a preceding injection, otherwise None.
    association_delays : sequence, optional
        Seconds from a known empty start to the first association reading per
        trace. Use zero for linked steps and fitted starting occupancies.
    phase_switches : sequence, optional
        Each entry is None or (association duration from first sample,
        delay to first dissociation sample) in seconds at the recorded switch.
    fit_initial_state_at : int or sequence of int, optional
        Association index at which to fit a new starting state. Appends the
        fraction of bound ligand and the fraction of that ligand that is doubly bound.
    
    assoc_mask_lst, disso_mask_lst : list, optional
        Boolean array per association / dissociation trace, True for the points
        to fit (see trim_masks). The model is still evaluated at every point,
        from the first time point of each step. Default fits every point.

    cycle_id : sequence, optional
        One cycle ID per trace in acquisition order, with each cycle in a
        consecutive block. Use None for independent traces. When omitted,
        the fitter uses its historical timing rules.

    Returns
    -------
    list
        Fitted parameters.
    np.ndarray
        Covariance matrix of the fitted parameters.
    list
        Fitted values for each association signal, same dimensions as assoc_signal_lst.
    list
        Fitted values for each dissociation signal, same dimensions as disso_signal_lst.

    """
    # Edited with AI assistance and reviewed by a human in PR #16: t0 is passed to the solver instead of being cancelled.
    if smax_idx is None:
        smax_idx = list(range(len(assoc_signal_lst)))

    if fixed_sigma and (sigma_value is None or not np.isfinite(sigma_value) or sigma_value <= 0):
        raise ValueError("A fixed sigma must be finite and positive.")
    cooperative = fit_sigma or fixed_sigma
    free_sigma = fit_sigma and not fixed_sigma
    sigma_default = sigma_value if fixed_sigma else 1.0

    all_signal_assoc = concat_signal_lst(assoc_signal_lst)
    all_signal_disso = concat_signal_lst(disso_signal_lst)

    time_lst_assoc, assoc_mask_lst = _model_clocks(assoc_time_lst, assoc_mask_lst)
    time_lst_disso, disso_mask_lst = _model_clocks(disso_time_lst, disso_mask_lst)
    time_lst_disso = [t - t[0] for t in time_lst_disso]

    n_unq_smax = len(np.unique(smax_idx))
    n_traces = len(time_lst_assoc)

    response_start = 2 - fixed_Kd - fixed_koff + free_sigma + n_unq_smax * (not fixed_t0)
    responses = smax_idx if shared_smax else range(n_traces)
    initial_parameters, low_bounds, high_bounds, state_layout = _initial_state_layout(
        initial_parameters, low_bounds, high_bounds, fit_initial_state_at,
        assoc_signal_lst, assoc_mask_lst, response_start, responses, response_width=2)

    _, chained = association_state_flags(
        time_lst_assoc, disso_time_lst, cycle_id, cycle_transitions=cycle_transitions)

    # Pre-compute slice boundaries for output array
    _a_lengths = [len(t) for t in time_lst_assoc]
    _d_lengths = [len(t) for t in time_lst_disso]
    _total_a = sum(_a_lengths)
    _total_d = sum(_d_lengths)
    _total = _total_a + _total_d

    assoc_grid, disso_grid, assoc_points, disso_points = _phase_evaluation_times(
        time_lst_assoc, time_lst_disso, cycle_transitions, phase_switches, association_delays)

    _a_offsets = np.empty(n_traces + 1, dtype=int)
    _a_offsets[0] = 0
    for _k in range(n_traces):
        _a_offsets[_k + 1] = _a_offsets[_k] + _a_lengths[_k]

    _d_offsets = np.empty(n_traces + 1, dtype=int)
    _d_offsets[0] = _total_a
    for _k in range(n_traces):
        _d_offsets[_k + 1] = _d_offsets[_k] + _d_lengths[_k]

    def fit_fx(dummyVariable, *args):
        """Evaluate the global two-site association and dissociation model."""
        _ = dummyVariable

        idx = 0
        Kd = Kd_value if fixed_Kd else args[idx]
        if not fixed_Kd:
            idx += 1

        k_off = koff_value if fixed_koff else args[idx]
        if not fixed_koff:
            idx += 1

        sigma = args[idx] if free_sigma else sigma_default
        if free_sigma:
            idx += 1

        t0_vals = None
        if not fixed_t0:
            t0_vals = args[idx:idx + n_unq_smax]
            idx += n_unq_smax

        out = np.empty(_total)

        prev_fpl_end = 0.0
        prev_flpl_end = 0.0

        for i in range(n_traces):
            t_assoc = assoc_grid[i]
            t_dissoc = disso_grid[i]
            analyte_conc = analyte_conc_lst[i]
            sidx = smax_idx[i]

            if shared_smax:
                rmax_base = idx + 2 * sidx
            else:
                rmax_base = idx + 2 * i

            rmax_pl = args[rmax_base]
            rmax_lpl = args[rmax_base + 1]

            t0 = t0_vals[sidx] if (t0_vals is not None) else 0.0
            t_assoc_rel = t_assoc - t_assoc[0]

            if i in state_layout:
                occupied, double_fraction = args[state_layout[i]]
                fpl0 = occupied * (1 - double_fraction)
                flpl0 = occupied * double_fraction
            elif chained[i]:
                fpl0, flpl0 = prev_fpl_end, prev_flpl_end
            else:
                fpl0, flpl0 = 0.0, 0.0

            if cooperative:
                y_assoc = solve_two_site_cooperative_association(
                    t_assoc_rel, analyte_conc, k_off / Kd, k_off, sigma,
                    Rmax_PL=rmax_pl, Rmax_LPL=rmax_lpl,
                    fPL_0=fpl0, fLPL_0=flpl0, t0=t0,
                )
            else:
                y_assoc = solve_two_site_association(
                    t_assoc_rel, analyte_conc, k_off / Kd, k_off,
                    Rmax_PL=rmax_pl, Rmax_LPL=rmax_lpl,
                    fPL_0=fpl0, fLPL_0=flpl0, t0=t0,
                )

            out[_a_offsets[i]:_a_offsets[i + 1]] = y_assoc[assoc_points[i], 0]

            # Convert end signals back to fractions for dissociation initialization.
            fpl0_d = y_assoc[-1, 1] / rmax_pl if np.abs(rmax_pl) > 1e-15 else 0.0
            flpl0_d = y_assoc[-1, 2] / rmax_lpl if np.abs(rmax_lpl) > 1e-15 else 0.0

            if cooperative:
                y_disso = solve_two_site_cooperative_dissociation(
                    t_dissoc, k_off, sigma,
                    Rmax_PL=rmax_pl, Rmax_LPL=rmax_lpl,
                    fPL_0=fpl0_d, fLPL_0=flpl0_d,
                )
            else:
                y_disso = solve_two_site_dissociation(
                    t_dissoc, k_off,
                    Rmax_PL=rmax_pl, Rmax_LPL=rmax_lpl,
                    fPL_0=fpl0_d, fLPL_0=flpl0_d,
                )

            out[_d_offsets[i]:_d_offsets[i + 1]] = y_disso[disso_points[i], 0]

            prev_fpl_end = y_disso[-1, 1] / rmax_pl if np.abs(rmax_pl) > 1e-15 else 0.0
            prev_flpl_end = y_disso[-1, 2] / rmax_lpl if np.abs(rmax_lpl) > 1e-15 else 0.0

        return out

    all_signal = np.concatenate([all_signal_assoc, all_signal_disso], axis=0)

    # Edited with AI assistance: optional masks of the points to fit (trim_time).
    fit_fx_points, signal_points = _fit_points(
        fit_fx, all_signal,
        _concat_masks([assoc_mask_lst, disso_mask_lst], [assoc_signal_lst, disso_signal_lst]))

    # Edited with AI assistance: positive parameters are fitted on a log scale (curve_fit_log_scale)
    solver = _population_profile_solver(curve_fit_log_scale, len(state_layout) if _profile_populations else 0)
    global_fit_params, cov = solver(
        fit_fx_points,
        1,
        signal_points,
        p0=initial_parameters,
        bounds=(low_bounds, high_bounds),
    )

    predicted_curve = fit_fx(1, *global_fit_params)

    fitted_values_assoc = []
    for _k in range(n_traces):
        fitted_values_assoc.append(predicted_curve[_a_offsets[_k]:_a_offsets[_k + 1]])

    fitted_values_disso = []
    for _k in range(n_traces):
        fitted_values_disso.append(predicted_curve[_d_offsets[_k]:_d_offsets[_k + 1]])

    return global_fit_params, cov, fitted_values_assoc, fitted_values_disso


def _fit_ordered_heterogeneous_kds(model, signal, initial, low_bounds, high_bounds, kd_indices, kd_values,
                                   **solver_options):
    """Fit within the original box and the additional constraint Kd1 <= Kd2."""
    initial, lower, upper = [
        np.array(values, dtype=float, copy=True) for values in (initial, low_bounds, high_bounds)
    ]
    first, second = kd_indices
    first_value, second_value = kd_values
    if first is None and second is None:
        if first_value > second_value:
            raise ValueError("Fixed affinities must satisfy Kd1 <= Kd2.")
    elif first is None:
        lower[second] = max(lower[second], first_value)
    elif second is None:
        upper[first] = min(upper[first], second_value)
    else:
        upper[first] = min(upper[first], upper[second])
        lower[second] = max(lower[second], lower[first])

    if np.any(lower > upper):
        raise ValueError("The saved bounds cannot satisfy Kd1 <= Kd2.")

    def optimize(evaluate):
        """Optimize the free coordinates within the ordered affinity bounds."""
        start = np.clip(initial, lower, upper)
        free = lower < upper
        if free.all():
            return curve_fit_log_scale(evaluate, 1, signal, start, bounds=(lower, upper), **solver_options)

        # A fixed profile value can force the other Kd to a single feasible value.
        def evaluate_free(x, *args):
            """Reinsert coordinates fixed by coincident bounds before evaluating the model."""
            params = start.copy()
            params[free] = args
            return evaluate(x, *params)

        fitted, cov = curve_fit_log_scale(
            evaluate_free, 1, signal, start[free], bounds=(lower[free], upper[free]),
            **solver_options,
        )
        start[free] = fitted
        expanded_cov = np.zeros((len(start), len(start)))
        expanded_cov[np.ix_(free, free)] = cov
        return start, expanded_cov

    if first is None or second is None or upper[first] <= lower[second]:
        return optimize(model)

    # A fraction along the available log Kd2 range enforces ordering while
    # allowing the reference and nuisance refits to explore the full feasible box.
    min_second = lower[second]
    log_upper_second = np.log(upper[second])

    def log_floor(kd1):
        """Return the logarithm of the smallest feasible second affinity for this Kd1."""
        return np.log(max(kd1, min_second, np.finfo(float).tiny))

    def physical(params):
        """Convert the fractional log-range coordinate into an ordered Kd2 value."""
        values = np.asarray(params).copy()
        log_lower = log_floor(values[first])
        log_span = log_upper_second - log_lower
        values[second] = np.clip(
            np.exp(log_lower + values[second] * log_span),
            max(values[first], min_second), physical_upper_second,
        )
        return values

    def ordered_model(x, *params):
        """Evaluate the model with the optimizer coordinates converted to ordered affinities."""
        return model(x, *physical(params))

    physical_upper_second = upper[second]
    initial[first] = np.clip(initial[first], lower[first], upper[first])
    start_floor = log_floor(initial[first])
    start_kd2 = np.clip(initial[second], np.exp(start_floor), physical_upper_second)
    start_span = log_upper_second - start_floor
    initial[second] = (np.log(start_kd2) - start_floor) / start_span if start_span > 0 else 0.0
    lower[second], upper[second] = 0.0, 1.0
    fitted, cov = optimize(ordered_model)
    params = physical(fitted)

    if np.isfinite(cov).all():
        jacobian = np.eye(len(params))
        jacobian[second, second] = params[second] * (log_upper_second - log_floor(params[first]))
        if params[first] > min_second:
            jacobian[second, first] = params[second] * (1 - fitted[second]) / params[first]
        cov = jacobian @ cov @ jacobian.T
    return params, cov


def fit_two_site_heterogeneous_ligand_assoc_and_disso(
    assoc_signal_lst,
    assoc_time_lst,
    analyte_conc_lst,
    disso_signal_lst,
    disso_time_lst,
    initial_parameters,
    low_bounds,
    high_bounds,
    smax_idx=None,
    shared_smax=False,
    fixed_t0=True,
    fixed_Kd1=False,
    Kd1_value=None,
    fixed_koff1=False,
    koff1_value=None,
    fixed_Kd2=False,
    Kd2_value=None,
    fixed_koff2=False,
    koff2_value=None,
    fixed_fraction_site1=False,
    fraction_site1_value=None,
    assoc_mask_lst=None,
    disso_mask_lst=None,
    *, fit_initial_state_at=None, cycle_id=None, cycle_transitions=None,
    phase_switches=None, association_delays=None, order_kd=False,
):
    """
    Global fit to association and dissociation traces for a 2:1 heterogeneous ligand model.

    The kinetic model is a sum of two independent 1:1 interactions. The shared
    ``fraction_site1`` parameter splits each trace's total Rmax between the two
    interactions. Each trace has one Rmax value, optionally shared through
    ``smax_idx``.

    The default parameter order is
    ``[Kd1, koff1, Kd2, koff2, fraction_site1, (t0...), Rmax_1, Rmax_2, ...]``.

    - Omit each kinetic parameter or site fraction whose ``fixed_*`` flag is true.
    - Omit the time offsets when ``fixed_t0=True``.

    Parameters
    ----------
    assoc_signal_lst : list
        List of association signals to fit, each signal is a numpy array.
    assoc_time_lst : list
        List of association time arrays.
    analyte_conc_lst : list
        List of analyte concentrations, one per association trace.
    disso_signal_lst : list
        List of dissociation signals to fit, each signal is a numpy array.
    disso_time_lst : list
        List of dissociation time arrays.
    initial_parameters : list
        Initial guess vector in the order documented above.
    low_bounds : list
        Lower bounds for each fitted parameter.
    high_bounds : list
        Upper bounds for each fitted parameter.
    smax_idx : list, optional
        List of indices for the Rmax parameters, used if shared_smax is True.
    shared_smax : bool, optional
        If True, Rmax values are shared between traces with the same smax_idx.
    fixed_t0 : bool, optional
        If True, fix t0 to zero.
    fixed_Kd1 : bool, optional
        If True, keep Kd1 fixed to Kd1_value.
    Kd1_value : float, optional
        Value to use when fixed_Kd1=True.
    fixed_koff1 : bool, optional
        If True, keep koff1 fixed to koff1_value.
    koff1_value : float, optional
        Value to use when fixed_koff1=True.
    fixed_Kd2 : bool, optional
        If True, keep Kd2 fixed to Kd2_value.
    Kd2_value : float, optional
        Value to use when fixed_Kd2=True.
    fixed_koff2 : bool, optional
        If True, keep koff2 fixed to koff2_value.
    koff2_value : float, optional
        Value to use when fixed_koff2=True.
    fixed_fraction_site1 : bool, optional
        If True, keep fraction_site1 fixed to fraction_site1_value.
    fraction_site1_value : float, optional
        Value to use when fixed_fraction_site1=True.
    cycle_transitions : sequence, optional
        A (dissociation tail, association head) pair for each recorded
        transition from a preceding injection, otherwise None.
    association_delays : sequence, optional
        Seconds from a known empty start to the first association reading per
        trace. Use zero for linked steps and fitted starting occupancies.
    phase_switches : sequence, optional
        Each entry is None or (association duration from first sample,
        delay to first dissociation sample) in seconds at the recorded switch.
    fit_initial_state_at : int or sequence of int, optional
        Association index at which to fit a new starting state. Appends an
        initial occupancy fraction for each ligand population.

    order_kd : bool, optional
        Require Kd1 <= Kd2 while retaining the supplied parameter bounds.
        With all five site parameters free, try both assignments of the
        starting off-rates and fractions and retain the lower masked RSS.
    assoc_mask_lst, disso_mask_lst : list, optional
        Boolean array per association / dissociation trace, True for the points
        to fit (see trim_masks). The model is still evaluated at every point,
        from the first time point of each step. Default fits every point.

    cycle_id : sequence, optional
        One cycle ID per trace in acquisition order, with each cycle in a
        consecutive block. Use None for independent traces. When omitted,
        the fitter uses its historical timing rules.

    Returns
    -------
    list
        Fitted parameters.
    np.ndarray
        Covariance matrix of the fitted parameters.
    list
        Fitted values for each association signal, same dimensions as assoc_signal_lst.
    list
        Fitted values for each dissociation signal, same dimensions as disso_signal_lst.
    """
    if smax_idx is None:
        smax_idx = list(range(len(assoc_signal_lst)))


    all_signal_assoc = concat_signal_lst(assoc_signal_lst)
    all_signal_disso = concat_signal_lst(disso_signal_lst)

    time_lst_assoc, assoc_mask_lst = _model_clocks(assoc_time_lst, assoc_mask_lst)
    time_lst_disso, disso_mask_lst = _model_clocks(disso_time_lst, disso_mask_lst)
    time_lst_disso = [t - t[0] for t in time_lst_disso]

    n_unq_smax = len(np.unique(smax_idx))
    n_traces = len(time_lst_assoc)
    n_t0s = n_unq_smax * (not fixed_t0)

    response_start = 5 - sum((fixed_Kd1, fixed_koff1, fixed_Kd2, fixed_koff2, fixed_fraction_site1)) + n_t0s
    responses = smax_idx if shared_smax else range(n_traces)
    initial_parameters, low_bounds, high_bounds, state_layout = _initial_state_layout(
        initial_parameters, low_bounds, high_bounds, fit_initial_state_at,
        assoc_signal_lst, assoc_mask_lst, response_start, responses, fractions=(None, None))

    _, chained = association_state_flags(
        time_lst_assoc, disso_time_lst, cycle_id, cycle_transitions=cycle_transitions)

    _a_lengths = [len(t) for t in time_lst_assoc]
    _d_lengths = [len(t) for t in time_lst_disso]
    _total_a = sum(_a_lengths)
    _total_d = sum(_d_lengths)
    _total = _total_a + _total_d

    assoc_grid, disso_grid, assoc_points, disso_points = _phase_evaluation_times(
        time_lst_assoc, time_lst_disso, cycle_transitions, phase_switches, association_delays)

    _a_offsets = np.empty(n_traces + 1, dtype=int)
    _a_offsets[0] = 0
    for _k in range(n_traces):
        _a_offsets[_k + 1] = _a_offsets[_k] + _a_lengths[_k]

    _d_offsets = np.empty(n_traces + 1, dtype=int)
    _d_offsets[0] = _total_a
    for _k in range(n_traces):
        _d_offsets[_k + 1] = _d_offsets[_k] + _d_lengths[_k]

    def fit_fx(dummyVariable, *args):
        """Evaluate the global heterogeneous-ligand association and dissociation model."""
        _ = dummyVariable

        idx = 0
        Kd1 = Kd1_value if fixed_Kd1 else args[idx]
        if not fixed_Kd1:
            idx += 1

        koff1 = koff1_value if fixed_koff1 else args[idx]
        if not fixed_koff1:
            idx += 1

        Kd2 = Kd2_value if fixed_Kd2 else args[idx]
        if not fixed_Kd2:
            idx += 1

        koff2 = koff2_value if fixed_koff2 else args[idx]
        if not fixed_koff2:
            idx += 1

        fraction_site1 = fraction_site1_value if fixed_fraction_site1 else args[idx]
        if not fixed_fraction_site1:
            idx += 1

        t0_vals = None
        if not fixed_t0:
            t0_vals = args[idx:idx + n_unq_smax]
            idx += n_unq_smax

        out = np.empty(_total)
        prev_s1_end = 0.0
        prev_s2_end = 0.0

        for i in range(n_traces):
            t_assoc = assoc_grid[i]
            t_dissoc = disso_grid[i]
            analyte_conc = analyte_conc_lst[i]
            sidx = smax_idx[i]

            if shared_smax:
                Rmax = args[idx + sidx]
            else:
                Rmax = args[idx + i]

            t0 = t0_vals[sidx] if (t0_vals is not None) else 0.0
            t_assoc_rel = t_assoc - t_assoc[0]

            if i in state_layout:
                occupied1, occupied2 = args[state_layout[i]]
                s1_0 = occupied1 * Rmax * fraction_site1
                s2_0 = occupied2 * Rmax * (1 - fraction_site1)
            elif chained[i]:
                s1_0, s2_0 = prev_s1_end, prev_s2_end
            else:
                s1_0, s2_0 = 0.0, 0.0

            y_assoc = solve_two_site_heterogeneous_ligand_association(
                t_assoc_rel,
                analyte_conc,
                Kd1,
                koff1,
                Kd2,
                koff2,
                Rmax=Rmax,
                fraction_site1=fraction_site1,
                s1_0=s1_0,
                s2_0=s2_0,
                t0=t0,
            )
            out[_a_offsets[i]:_a_offsets[i + 1]] = y_assoc[assoc_points[i], 0]

            y_disso = solve_two_site_heterogeneous_ligand_dissociation(
                t_dissoc - t_dissoc[0],
                koff1,
                koff2,
                fraction_site1=fraction_site1,
                s1_0=y_assoc[-1, 1],
                s2_0=y_assoc[-1, 2],
            )
            out[_d_offsets[i]:_d_offsets[i + 1]] = y_disso[disso_points[i], 0]

            prev_s1_end = y_disso[-1, 1]
            prev_s2_end = y_disso[-1, 2]

        return out

    all_signal = np.concatenate([all_signal_assoc, all_signal_disso], axis=0)

    # Edited with AI assistance: optional masks of the points to fit (trim_time).
    fit_fx_points, signal_points = _fit_points(
        fit_fx, all_signal,
        _concat_masks([assoc_mask_lst, disso_mask_lst], [assoc_signal_lst, disso_signal_lst]))

    # Edited with AI assistance: positive parameters are fitted on a log scale (curve_fit_log_scale)
    if order_kd:
        kd_indices = (
            None if fixed_Kd1 else 0,
            None if fixed_Kd2 else int(not fixed_Kd1) + int(not fixed_koff1),
        )
        starts = [initial_parameters]
        if not any((fixed_Kd1, fixed_koff1, fixed_Kd2, fixed_koff2, fixed_fraction_site1)):
            # A grid optimum can assign the fast decay to the wrong population.
            # The ordered Kds cannot cross to undo that assignment during fitting.
            alternate = np.array(initial_parameters, dtype=float, copy=True)
            alternate[[1, 3]] = alternate[[3, 1]]
            alternate[4] = 1 - alternate[4]
            if not np.array_equal(alternate, initial_parameters):
                starts.append(alternate)

        best_rss = np.inf
        for attempt, start in enumerate(starts, 1):
            try:
                params, candidate_cov = _fit_ordered_heterogeneous_kds(
                    fit_fx_points, signal_points, start, low_bounds, high_bounds,
                    kd_indices, (Kd1_value, Kd2_value),
                )
            except (RuntimeError, ValueError):
                if attempt == len(starts) and not np.isfinite(best_rss):
                    raise
                continue
            rss = get_rss(signal_points, fit_fx_points(1, *params))
            if rss < best_rss:
                global_fit_params, cov, best_rss = params, candidate_cov, rss
        if not np.isfinite(best_rss):
            raise RuntimeError("No ordered heterogeneous-ligand fit returned a finite RSS.")
    else:
        global_fit_params, cov = curve_fit_log_scale(
            fit_fx_points,
            1,
            signal_points,
            p0=initial_parameters,
            bounds=(low_bounds, high_bounds),
        )

    predicted_curve = fit_fx(1, *global_fit_params)

    fitted_values_assoc = []
    for _k in range(n_traces):
        fitted_values_assoc.append(predicted_curve[_a_offsets[_k]:_a_offsets[_k + 1]])

    fitted_values_disso = []
    for _k in range(n_traces):
        fitted_values_disso.append(predicted_curve[_d_offsets[_k]:_d_offsets[_k + 1]])

    return global_fit_params, cov, fitted_values_assoc, fitted_values_disso


def fit_induced_fit_sites_assoc_and_disso(
    assoc_signal_lst, assoc_time_lst, analyte_conc_lst,
    disso_signal_lst, disso_time_lst,
    initial_parameters, low_bounds, high_bounds,
    smax_idx=None,
    shared_smax=False,
    fixed_t0=True,
    fixed_kon1=False, kon1_value=None,
    fixed_koff1=False, koff1_value=None,
    fixed_kon2=False, kon2_value=None,
    fixed_koff2=False, koff2_value=None,
    max_nfev=None,
    fit_signal_ratio=False, signal_ratio_value=1.0,
    assoc_mask_lst=None, disso_mask_lst=None,
    *, fit_initial_state_at=None, cycle_id=None, cycle_transitions=None,
    phase_switches=None, association_delays=None, _profile_populations=False, _return_rank=False,
):
    """
    Global fit to association and dissociation traces - one-to-one binding model with induced fit.

    The parameters are ordered as: kon1, koff1, kon2 (kc), koff2 (krev) -
    each only if not fixed -, the signal ratio (if fit_signal_ratio), the t0
    values (if not fixed_t0), and the Smax values.
    
    Parameters
    ----------
    assoc_signal_lst : list
        List of association signals to fit, each signal is a numpy array.
    assoc_time_lst : list
        List of association time arrays.
    analyte_conc_lst : list
        List of analyte concentrations, each element is a numpy array.
    disso_signal_lst : list
        List of dissociation signals to fit, each signal is a numpy array.
    disso_time_lst : list
        List of dissociation time arrays.
    initial_parameters : list
        Initial guess for the parameters.
    low_bounds : list
        Lower bounds for the parameters.
    high_bounds : list
        Upper bounds for the parameters.
    smax_idx : list, optional
        List of indices for the s_max parameters, used if shared_smax is True.
    shared_smax : bool, optional
        If True, the s_max parameters are shared between traces, default is False.
    fixed_t0 : bool, optional
        If True, t0 is fixed to 0, otherwise we fit it, default is True.
    fixed_kon1 : bool, optional
        If True, kon1 is fixed to kon1_value, default is False.
    kon1_value : float, optional
        Value of kon1 to use if fixed_kon1 is True.
    fixed_koff1 : bool, optional
        If True, koff1 is fixed to koff1_value, default is False.
    koff1_value : float, optional
        Value of koff1 to use if fixed_koff1 is True.
    fixed_kon2 : bool, optional
        If True, kon2 is fixed to kon2_value, default is False.
    kon2_value : float, optional
        Value of kon2 to use if fixed_kon2 is True.
    fixed_koff2 : bool, optional
        If True, koff2 is fixed to koff2_value, default is False.
    koff2_value : float, optional
        Value of koff2 to use if fixed_koff2 is True.
    max_nfev : int, optional
        Maximum number of function evaluations.
    fit_signal_ratio : bool, optional
        If True, fit the signal of the induced complex (AL) relative to the
        intermediate complex (ALint) as one global parameter, default is False.
        A is the analyte and L the immobilised ligand (E·S and ES in the
        signal functions).
    signal_ratio_value : float, optional
        Signal of AL relative to ALint used if fit_signal_ratio is False,
        default is 1 (both complexes produce the same signal).
    cycle_transitions : sequence, optional
        A (dissociation tail, association head) pair for each recorded
        transition from a preceding injection, otherwise None.
    association_delays : sequence, optional
        Seconds from a known empty start to the first association reading per
        trace. Use zero for linked steps and fitted starting occupancies.
    phase_switches : sequence, optional
        Each entry is None or (association duration from first sample,
        delay to first dissociation sample) in seconds at the recorded switch.
    fit_initial_state_at : int or sequence of int, optional
        Association index at which to fit a new starting state. Appends the
        fraction of bound ligand and the fraction of that ligand in the induced state.
    
    assoc_mask_lst, disso_mask_lst : list, optional
        Boolean array per association / dissociation trace, True for the points
        to fit (see trim_masks). The model is still evaluated at every point,
        from the first time point of each step. Default fits every point.

    cycle_id : sequence, optional
        One cycle ID per trace in acquisition order, with each cycle in a
        consecutive block. Use None for independent traces. When omitted,
        the fitter uses its historical timing rules.

    _return_rank : bool, optional
        Append the numerical Jacobian rank for internal start comparisons.

    Returns
    -------
    list
        Fitted parameters.
    np.ndarray
        Covariance matrix of the fitted parameters.
    list
        Fitted values for each association signal, same dimensions as assoc_signal_lst.
    list
        Fitted values for each dissociation signal, same dimensions as disso_signal_lst.
    int, optional
        Jacobian rank, only when requested by the full-data fitter.
    """
    # Edited with AI assistance and reviewed by a human in PR #16: carry-over only for single-cycle steps, and t0 is passed to the model.
    # Edited with AI assistance: optional global signal ratio between the induced (ES) and intermediate (E·S) complex.

    # Flag associations that follow directly after the previous dissociation
    _, chained = association_state_flags(
        assoc_time_lst, disso_time_lst, cycle_id, cycle_transitions=cycle_transitions)

    # Preprocess time
    time_lst_assoc, assoc_mask_lst = _model_clocks(assoc_time_lst, assoc_mask_lst)
    time_lst_disso, disso_mask_lst = _model_clocks(disso_time_lst, disso_mask_lst)
    time_lst_disso = [t - t[0] for t in time_lst_disso]

    # Indexing logic
    start = 4 - sum([fixed_kon1, fixed_koff1, fixed_kon2, fixed_koff2]) + bool(fit_signal_ratio)
    n_unq_smax = len(np.unique(smax_idx))
    n_t0s = n_unq_smax * (not fixed_t0)

    responses = smax_idx if shared_smax else range(len(time_lst_assoc))
    fit_initial_state_at = _trace_indices(fit_initial_state_at)
    ratio = initial_parameters[start - 1] if fit_signal_ratio and fit_initial_state_at else signal_ratio_value
    initial_parameters, low_bounds, high_bounds, state_layout = _initial_state_layout(
        initial_parameters, low_bounds, high_bounds, fit_initial_state_at,
        assoc_signal_lst, assoc_mask_lst, start + n_t0s, responses, signal_scale=(1 + ratio) / 2)

    # Pre-compute slice boundaries for output array
    _n_traces  = len(time_lst_assoc)
    _a_lengths = [len(t) for t in time_lst_assoc]
    _d_lengths = [len(t) for t in time_lst_disso]
    _total_a   = sum(_a_lengths)
    _total_d   = sum(_d_lengths)
    _total     = _total_a + _total_d

    assoc_grid, disso_grid, assoc_points, disso_points = _phase_evaluation_times(
        time_lst_assoc, time_lst_disso, cycle_transitions, phase_switches, association_delays)

    _a_offsets = np.empty(_n_traces + 1, dtype=int)
    _a_offsets[0] = 0
    for _k in range(_n_traces):
        _a_offsets[_k + 1] = _a_offsets[_k] + _a_lengths[_k]

    _d_offsets = np.empty(_n_traces + 1, dtype=int)
    _d_offsets[0] = _total_a
    for _k in range(_n_traces):
        _d_offsets[_k + 1] = _d_offsets[_k] + _d_lengths[_k]

    # Flatten signals once
    all_signal = np.concatenate(
        [np.concatenate(assoc_signal_lst), np.concatenate(disso_signal_lst)]
    )

    def fit_fx(_, *args):
        """Evaluate the induced-fit surface binding model for the optimizer."""
        # Efficient argument unpacking
        idx = 0
        kon1 = kon1_value if fixed_kon1 else args[idx]; idx += not fixed_kon1
        koff1 = koff1_value if fixed_koff1 else args[idx]; idx += not fixed_koff1
        kon2 = kon2_value if fixed_kon2 else args[idx]; idx += not fixed_kon2
        koff2 = koff2_value if fixed_koff2 else args[idx]; idx += not fixed_koff2
        ratio = args[idx] if fit_signal_ratio else signal_ratio_value

        out = np.empty(_total)

        i = 0
        for t_assoc, t_dissoc in zip(assoc_grid, disso_grid):

            conc = analyte_conc_lst[i]
            t0 = 0 if fixed_t0 else args[start + smax_idx[i]]
            smax = args[start + smax_idx[i] + n_t0s] if shared_smax else args[start + i + n_t0s]

            # Single-cycle: continue from the previous dissociation. Otherwise start empty.
            if i in state_layout:
                occupied, induced_fraction = args[state_layout[i]]
                sP1L = smax * occupied * (1 - induced_fraction)
                sP2l = smax * occupied * induced_fraction
            elif chained[i]:
                _, sP1L, sP2l = last
            else:
                sP1L, sP2l = 0, 0

            mat_assoc = solve_induced_fit_association(t_assoc, conc, kon1, koff1, kon2, koff2, sP1L=sP1L, sP2L=sP2l, smax=smax, t0=t0,
                                                      signal_ratio=ratio)
            out[_a_offsets[i]:_a_offsets[i + 1]] = mat_assoc[assoc_points[i], 0]
            last = mat_assoc[-1]

            s0, sP1L, sP2l = last
            mat_disso = solve_induced_fit_dissociation(t_dissoc, koff1, kon2, koff2, s0=s0, sP2L=sP2l, smax=smax,
                                                       signal_ratio=ratio)
            out[_d_offsets[i]:_d_offsets[i + 1]] = mat_disso[disso_points[i], 0]

            last = mat_disso[-1]

            i += 1

        return out

    # Run fitting
    # Edited with AI assistance: optional masks of the points to fit (trim_time).
    fit_fx_points, signal_points = _fit_points(
        fit_fx, all_signal,
        _concat_masks([assoc_mask_lst, disso_mask_lst], [assoc_signal_lst, disso_signal_lst]))
    # Only the full-data start comparison needs the optimizer's numerical rank.
    # Grid fits and constrained profile / LOO refits retain their original solver.
    solver = (_curve_fit_with_rank if _return_rank else
              _population_profile_solver(curve_fit, len(state_layout) if _profile_populations else 0))
    solution = solver(
        fit_fx_points, xdata=1, ydata=signal_points,
        p0=initial_parameters,
        bounds=(low_bounds, high_bounds),
        max_nfev=max_nfev
    )

    # Predict
    global_fit_params, cov = solution[:2]
    predicted = fit_fx(1, *global_fit_params)

    # Split fitted values using pre-computed offsets
    fitted_values_assoc = []
    for _k in range(_n_traces):
        fitted_values_assoc.append(predicted[_a_offsets[_k]:_a_offsets[_k + 1]])

    fitted_values_disso = []
    for _k in range(_n_traces):
        fitted_values_disso.append(predicted[_d_offsets[_k]:_d_offsets[_k + 1]])

    result = global_fit_params, cov, fitted_values_assoc, fitted_values_disso
    return (*result, solution[2]) if _return_rank else result


def fit_one_site_assoc_and_disso_ktr(assoc_signal_lst, assoc_time_lst, analyte_conc_lst,
                                 disso_signal_lst, disso_time_lst,
                                 initial_parameters, low_bounds, high_bounds,
                                 smax_idx=None,
                                 shared_smax=False,
                                 fixed_t0=True,
                                 fixed_Kd=False, Kd_value=None,
                                 fixed_koff=False, koff_value=None,
                                 start_candidates=None,
                                 assoc_mask_lst=None, disso_mask_lst=None,
                                 *, fit_initial_state_at=None, cycle_id=None, cycle_transitions=None,
                                 phase_switches=None, association_delays=None,
                                 fixed_ktr_group=None, ktr_value=None):
    """
    Global fit to a set of association and dissociation traces - one-to-one with mass transport limitation binding model.

    Omit fixed parameters from initial values, bounds, and any start candidates.

    Parameters
    ----------
    assoc_signal_lst : list
        List of association signals to fit, each signal is a numpy array.
    assoc_time_lst : list
        List of association time arrays.
    analyte_conc_lst : list
        List of analyte concentrations, each element is a numpy array.
    disso_signal_lst : list
        List of dissociation signals to fit, each signal is a numpy array.
    disso_time_lst : list
        List of dissociation time arrays.
    initial_parameters : list
        Initial guess for the parameters.
    low_bounds : list
        Lower bounds for the parameters.
    high_bounds : list
        Upper bounds for the parameters.
    smax_idx : list, optional
        List of indices for the s_max parameters, used if shared_smax is True.
    shared_smax : bool, optional
        If True, the s_max parameters are shared between traces, default is False.
    fixed_t0 : bool, optional
        If True, t0 is fixed to 0, otherwise we fit it, default is True.
    fixed_Kd : bool, optional
        If True, Kd is fixed to Kd_value, default is False.
    Kd_value : float, optional
        Value of Kd to use if fixed_Kd is True.
    fixed_koff : bool, optional
        If True, koff is fixed to koff_value, default is False.
    koff_value : float, optional
        Value of koff to use if fixed_koff is True.
    fixed_ktr_group : int, optional
        Zero-based Smax group whose transport coefficient is fixed.
    ktr_value : float, optional
        Finite positive transport coefficient for the fixed group.
    start_candidates : list of list, optional
        Other starting points, ordered like initial_parameters. The model is
        evaluated once at each; a second fit starts from the one with the
        lowest sum of squared residuals, and the better of the two fits is
        returned, default is None.
    cycle_transitions : sequence, optional
        A (dissociation tail, association head) pair for each recorded
        transition from a preceding injection, otherwise None.
    association_delays : sequence, optional
        Seconds from a known empty start to the first association reading per
        trace. Use zero for linked steps and fitted starting occupancies.
    phase_switches : sequence, optional
        Each entry is None or (association duration from first sample,
        delay to first dissociation sample) in seconds at the recorded switch.
    fit_initial_state_at : int or sequence of int, optional
        Association index at which to fit a new starting state. Appends the
        initial fraction of bound ligand.

    assoc_mask_lst, disso_mask_lst : list, optional
        Boolean array per association / dissociation trace, True for the points
        to fit (see trim_masks). The model is still evaluated at every point,
        from the first time point of each step. Default fits every point.

    cycle_id : sequence, optional
        One cycle ID per trace in acquisition order, with each cycle in a
        consecutive block. Use None for independent traces. When omitted,
        the fitter uses its historical timing rules.

    Returns
    -------
    list
        Fitted parameters.
    np.ndarray
        Covariance matrix of the fitted parameters.
    list
        Fitted values for each association signal, same dimensions as assoc_signal_lst.
    list
        Fitted values for each dissociation signal, same dimensions as disso_signal_lst.
    """
    # Edited with AI assistance and reviewed by a human in PR #18: carry-over only for single-cycle steps, and a second fit from the best start candidate.
    all_signal_assoc = concat_signal_lst(assoc_signal_lst)
    all_signal_disso = concat_signal_lst(disso_signal_lst)

    time_lst_assoc, assoc_mask_lst = _model_clocks(assoc_time_lst, assoc_mask_lst)
    time_lst_disso, disso_mask_lst = _model_clocks(disso_time_lst, disso_mask_lst)


    # Flag associations that follow directly after the previous dissociation
    _, chained = association_state_flags(
        assoc_time_lst, disso_time_lst, cycle_id, cycle_transitions=cycle_transitions)

    time_lst_disso = [t - t[0] for t in time_lst_disso]

    start = 2 - sum([fixed_Kd, fixed_koff])

    n_groups = len(np.unique(smax_idx))
    if fixed_ktr_group is not None:
        if not isinstance(fixed_ktr_group, (int, np.integer)) or not 0 <= fixed_ktr_group < n_groups:
            raise ValueError("A fixed Ktr must identify a valid Smax group.")
        if ktr_value is None or not np.isfinite(ktr_value) or ktr_value <= 0:
            raise ValueError("A fixed Ktr must be finite and positive.")

    n_t0s = 0 if fixed_t0 else n_groups
    ktr_start = start + n_t0s
    smax_start = ktr_start + n_groups - (fixed_ktr_group is not None)

    responses = smax_idx if shared_smax else range(len(time_lst_assoc))
    base_count = len(initial_parameters)
    initial_parameters, low_bounds, high_bounds, state_layout = _initial_state_layout(
        initial_parameters, low_bounds, high_bounds, fit_initial_state_at,
        assoc_signal_lst, assoc_mask_lst, smax_start, responses, fractions=(None,))
    if start_candidates and base_count < len(initial_parameters):
        start_candidates = [[*candidate, *initial_parameters[base_count:]] for candidate in start_candidates]

    # Pre-compute slice boundaries
    _n_traces  = len(time_lst_assoc)
    _a_lengths = [len(t) for t in time_lst_assoc]
    _d_lengths = [len(t) for t in time_lst_disso]
    _total_a   = sum(_a_lengths)
    _total_d   = sum(_d_lengths)
    _total     = _total_a + _total_d

    assoc_grid, disso_grid, assoc_points, disso_points = _phase_evaluation_times(
        time_lst_assoc, time_lst_disso, cycle_transitions, phase_switches, association_delays)

    _a_offsets = np.empty(_n_traces + 1, dtype=int)
    _a_offsets[0] = 0
    for _k in range(_n_traces):
        _a_offsets[_k + 1] = _a_offsets[_k] + _a_lengths[_k]

    _d_offsets = np.empty(_n_traces + 1, dtype=int)
    _d_offsets[0] = _total_a
    for _k in range(_n_traces):
        _d_offsets[_k + 1] = _d_offsets[_k] + _d_lengths[_k]

    def fit_fx(dummyVariable, *args):
        """Evaluate the one-site kinetic model including mass transport."""
        Kd   = Kd_value if fixed_Kd else args[0]
        Koff = koff_value if fixed_koff else args[1 - sum([fixed_Kd])]
        ktr_by_group = args[ktr_start:smax_start]
        if fixed_ktr_group is not None:
            ktr_by_group = (
                ktr_by_group[:fixed_ktr_group] + (ktr_value,) + ktr_by_group[fixed_ktr_group:]
            )

        out = np.empty(_total)
        prev_disso_end = 0.0

        for i in range(_n_traces):
            t_assoc  = assoc_grid[i]
            t_dissoc = disso_grid[i]
            analyte_conc = analyte_conc_lst[i]

            group = smax_idx[i]
            t0 = args[start + group] if not fixed_t0 else 0
            k_tr = ktr_by_group[group]
            s_max = args[smax_start + (group if shared_smax else i)]

            # Single-cycle: continue from the previous dissociation. Otherwise start empty.
            if i in state_layout:
                occupied, = args[state_layout[i]]
                s0 = s_max * occupied
            elif chained[i]:
                s0 = prev_disso_end
            else:
                s0 = 0.0

            relative = t_assoc - t_assoc[0]
            if t0 > 0:
                # The analytical solver subtracts the first timestamp.
                relative = np.maximum(relative - t0, 0.)
                t0 = 0.
            y_assoc = one_site_mass_transport_association_analytical(
                relative, s0, analyte_conc, Kd, Koff, k_tr, s_max, t0,
            )
            out[_a_offsets[i]:_a_offsets[i + 1]] = y_assoc[assoc_points[i]]

            y_disso = one_site_mass_transport_dissociation_analytical(t_dissoc,y_assoc[-1],Kd,Koff,k_tr,s_max)
            out[_d_offsets[i]:_d_offsets[i + 1]] = y_disso[disso_points[i]]

            prev_disso_end = y_disso[-1]

        return out

    all_signal = np.concatenate([all_signal_assoc,all_signal_disso], axis=0)

    # Edited with AI assistance: optional masks of the points to fit (trim_time).
    fit_fx_points, signal_points = _fit_points(
        fit_fx, all_signal,
        _concat_masks([assoc_mask_lst, disso_mask_lst], [assoc_signal_lst, disso_signal_lst]))

    # Fit from initial_parameters and, if given, from the start candidate whose
    # curves are closest to the data. Keep the fit with the lower residual.
    starts = [list(initial_parameters)]
    if start_candidates:
        candidates = [np.clip(p, low_bounds, high_bounds) for p in start_candidates]
        ssr = [np.sum((fit_fx_points(1, *p) - signal_points) ** 2) for p in candidates]
        best = list(candidates[int(np.nanargmin(ssr))])
        if not np.allclose(best, starts[0], rtol=1e-12, atol=0):
            starts.append(best)

    best_fit, best_ssr, last_error = None, np.inf, None
    for p0 in starts:
        try:
            # Kd, koff, Ktr and Smax differ by orders of magnitude. Without scaling
            # by the Jacobian, the trust region can stop on xtol far from the minimum.
            # Edited with AI assistance: fitting them on a log scale also needs fewer evaluations.
            fit = curve_fit_log_scale(
                fit_fx_points, 1, signal_points, p0=p0, bounds=(low_bounds, high_bounds),
                x_scale="jac",
                local_smax=None if shared_smax else slice(smax_start, smax_start + _n_traces),
            )
        except RuntimeError as error:
            last_error = error
            continue
        fit_ssr = np.sum((fit_fx_points(1, *fit[0]) - signal_points) ** 2)
        if fit_ssr < best_ssr:
            best_fit, best_ssr = fit, fit_ssr

    if best_fit is None:
        raise last_error

    global_fit_params, cov = best_fit

    predicted_curve = fit_fx(1, *global_fit_params)

    fitted_values_assoc = []
    for _k in range(_n_traces):
        fitted_values_assoc.append(predicted_curve[_a_offsets[_k]:_a_offsets[_k + 1]])

    fitted_values_disso = []
    for _k in range(_n_traces):
        fitted_values_disso.append(predicted_curve[_d_offsets[_k]:_d_offsets[_k + 1]])

    return global_fit_params, cov, fitted_values_assoc, fitted_values_disso


_KD_CI_FACTORS = (1.001, 1.003, 1.01, 1.03, 1.06, 1.1, 1.5, 2, 5, 10, 25, 50, 100)
_KOFF_CI_FACTORS = (*_KD_CI_FACTORS[:3], 1.02, *_KD_CI_FACTORS[3:])
_KINETIC_BOUND_FACTORS = (1, 5, 50, 1000)
_KINETIC_BOUND_RTOL = 1e-6
_KINETIC_ZERO_BOUND_ATOL = 1e-12


def _asymmetric_ci95_limits(fit_fixed, estimate, rss_desired, initial_parameters, test_factors,
                            *, bounds=None, best_rss=None):
    """Find RSS threshold crossings around a positive fitted parameter.

    Refits start from the nuisance parameters of the nearest evaluated
    trial, measured in log parameter space.

    Parameters
    ----------
    fit_fixed : callable
        Function called as ``fit_fixed(value, start)`` to fix the profiled
        parameter at a trial value and refit the remaining parameters. It
        returns the residual sum of squares (RSS) and the refitted parameters.
    estimate : float
        Fitted value of the profiled parameter.
    rss_desired : float
        RSS threshold for the interval.
    initial_parameters : array_like
        Starting values for the parameters that will be refitted.
    test_factors : sequence of float
        Increasing multipliers greater than one used to bracket the crossings.
    bounds : tuple of float, optional
        Lower and upper search bounds. Defaults to ``estimate / 1e4`` and
        ``estimate * 1e4``.
    best_rss : float, optional
        RSS of the original fit. When omitted, refit at ``estimate`` to obtain it.

    Returns
    -------
    lower, upper : float
        Interval endpoints in the units of ``estimate``. A side without
        a bracketed crossing is NaN.
    """
    limits, _ = _profile_kinetic_ci95(
        fit_fixed, estimate, rss_desired, initial_parameters, test_factors,
        bounds=bounds, best_rss=best_rss,
    )
    return limits


class _KineticProfileBoundHit(Exception):
    """Signal that a reference fit or trial touched a bound."""

    def __init__(self, *, retry, above_target=False):
        """Record whether to refine this step or retry with wider bounds."""
        self.retry = retry
        self.above_target = above_target


def _kinetic_bound_touched(values, lower, upper, *, initial_state_roles=()):
    """Detect a blocking bound, allowing empty populations in fitted starting states.

    The optional roles describe only the trailing initial-state parameters.
    They stay last when a kinetic parameter is fixed for a profile refit.
    """
    values = np.asarray(values, dtype=float)
    at_lower = (values <= lower) | np.isclose(
        values, lower, rtol=_KINETIC_BOUND_RTOL, atol=np.where(np.equal(lower, 0), _KINETIC_ZERO_BOUND_ATOL, 0),
    )
    at_upper = (values >= upper) | np.isclose(
        values, upper, rtol=_KINETIC_BOUND_RTOL, atol=np.where(np.equal(upper, 0), _KINETIC_ZERO_BOUND_ATOL, 0),
    )
    for i, role in enumerate(initial_state_roles, start=-len(initial_state_roles)):
        if not 0 <= values[i] <= 1:
            return True
        if lower[i] == 0 and upper[i] == 1:
            # An occupancy of zero is physical. Either end of a partition
            # also means one component is empty, even on a partially bound surface.
            at_lower[i] = False
            if role == 'partition':
                at_upper[i] = False
    return bool(np.any(at_lower | at_upper))


def _kinetic_retry_bounds(lower, upper, factor, high_limits=np.inf):
    """Expand the supplied fit bounds without going beyond a physical limit."""
    return (
        np.array([expand_low_bound(value, factor) for value in lower]),
        np.minimum([expand_high_bound(value, factor) for value in upper], high_limits),
    )


def _profile_kinetic_ci95(fit_fixed, estimate, rss_desired, initial_parameters, test_factors,
                          *, bounds=None, best_rss=None, at_bound=None, linear=False, diagnostic=None):
    """Find RSS threshold crossings around a fitted parameter.

    Refits start from the nearest admissible trial on the search scale.
    A coarse trial can hit a nuisance bound beyond a valid RSS crossing.
    Refine that step before retrying with wider bounds.

    Parameters
    ----------
    fit_fixed : callable
        Function called as ``fit_fixed(value, start)`` to fix the profiled
        parameter at a trial value and refit the remaining parameters. It
        returns the residual sum of squares (RSS) and the refitted parameters.
    estimate : float
        Fitted value of the profiled parameter.
    rss_desired : float
        RSS threshold for the interval.
    initial_parameters : array_like
        Starting values for the parameters that will be refitted.
    test_factors : sequence of float
        Increasing multipliers greater than one used to bracket the crossings.
    bounds : tuple of float, optional
        Lower and upper search bounds. Defaults to ``estimate / 1e4`` and
        ``estimate * 1e4``. When checking for bound hits, the last trial on
        each side is just inside the original bound and outside its tolerance.
    best_rss : float, optional
        RSS of the original fit. When omitted, refit at ``estimate`` to obtain it.
    at_bound : callable, optional
        Receives the trial value and refitted nuisance parameters. Returns
        True if a parameter has reached its bound.
    linear : bool, optional
        Search in the original parameter units, including zero or negative
        values within the supplied bounds. Default is a positive log-scale search.

    Returns
    -------
    limits : tuple of float
        Lower and upper endpoints in the units of ``estimate``. A side is NaN
        when the search fails to establish an unblocked threshold crossing.
    retry : bool
        Whether a nuisance bound invalidated the attempt and can be widened.
        A hit on the profiled parameter invalidates both endpoints and ends
        the search because its bounds remain fixed.
    """
    diagnostic = diagnostic or _ProfileDiagnostic()
    diagnostic.both('invalid_reference', 'Invalid estimate, search bounds or RSS threshold.')
    limits = (np.nan, np.nan)
    if not (np.isfinite(estimate) and np.isfinite(rss_desired) and rss_desired > 0):
        return limits, False

    lower, upper = bounds if bounds is not None else (estimate / 1e4, estimate * 1e4)
    if not np.isfinite(lower) or not lower <= estimate <= upper < np.inf:
        return limits, False
    if not linear and (lower < 0 or estimate <= 0):
        return limits, False
    check_profile_bound = at_bound is not None and bounds is not None
    if not linear and lower == 0 and not check_profile_bound:
        # Approach a zero lower bound without evaluating a rate or Kd at zero.
        lower = max(estimate * np.finfo(float).eps, np.nextafter(0.0, 1.0))

    refits = {} if best_rss is None else {estimate: (best_rss, initial_parameters)}

    def excess(value):
        """Evaluate the profile RSS relative to its threshold.

        Parameters
        ----------
        value : float
            Trial value of the profiled parameter, in its original units.

        Returns
        -------
        float
            RSS of the refit minus the threshold. Reuses a cached refit at the same
            value if available.

        Raises
        ------
        ValueError
            If the refit returns a non-finite RSS.
        """
        if check_profile_bound and _kinetic_bound_touched(value, *bounds):
            raise _KineticProfileBoundHit(retry=False)
        if value not in refits:
            start = initial_parameters
            if refits:
                if linear:
                    nearest = min(refits, key=lambda tried: abs(tried - value))
                else:
                    nearest = min(refits, key=lambda tried: abs(np.log(tried / value)))
                start = refits[nearest][1]
            rss, fitted = fit_fixed(value, start)
            if not np.isfinite(rss):
                raise ValueError("The profile refit returned a non-finite RSS.")
            refits[value] = rss, fitted
        rss, fitted = refits[value]
        if at_bound is not None and at_bound(value, fitted):
            # Never seed a refit from a rejected trial.
            del refits[value]
            raise _KineticProfileBoundHit(retry=True, above_target=rss > rss_desired)
        return rss - rss_desired

    try:
        center = excess(estimate)
        if not np.isfinite(center) or center > 0:
            diagnostic.both('invalid_reference', 'The reference RSS is non-finite or exceeds the threshold.')
            return limits, False
    except _KineticProfileBoundHit as hit:
        diagnostic.both('nuisance_bound' if hit.retry else 'fit_at_bound',
                        'A parameter in the profile reference reached a bound.')
        return limits, hit.retry
    except (RuntimeError, ValueError) as error:
        diagnostic.both('optimization_failed', str(error))
        return limits, False

    def bracket(inner, outer):
        """Find a clean bracket if the trial overshot a nuisance limit."""
        trial = outer
        for _ in range(25):
            try:
                if excess(trial) >= 0:
                    return inner, trial
                if trial == outer:
                    return None  # Still below target. Continue the coarse search.
                inner = trial
            except _KineticProfileBoundHit as hit:
                if not hit.above_target:
                    raise
                outer = trial
            # The blocked point is outside the target. Only an interior
            # refit can supply the opposite sign for the root solver.
            trial = (inner + outer) / 2
            if trial == inner or trial == outer:
                break
        raise _KineticProfileBoundHit(retry=True)

    if not linear:
        log_estimate = np.log(estimate)
        log_steps = np.log(test_factors)
    xtol = 1e-12 * (max(1.0, abs(estimate)) if linear else estimate)
    endpoints = []
    for side, (direction, bound) in enumerate(((-1, lower), (1, upper))):
        diagnostic.side(side, 'target_not_reached', 'No RSS crossing within the profile bounds.')
        inner = estimate
        limit = np.nan
        if check_profile_bound:
            tolerance = _KINETIC_BOUND_RTOL * abs(bound) if bound else _KINETIC_ZERO_BOUND_ATOL
            # Step one float farther inward to clear the inclusive tolerance.
            bound = np.nextafter(bound - direction * tolerance, estimate)
        if linear:
            # Sample progressively farther from the estimate through the final trial.
            fractions = np.geomspace(1e-4, 1.0, 13)
            trials = np.r_[estimate + (bound - estimate) * np.sort(np.r_[fractions[:-1], 0.9, 0.99]), bound]
        else:
            distance = abs(np.log(bound) - log_estimate)
            steps = np.minimum(log_steps, distance)
            # Extend the search using log-spaced brackets through the final trial.
            extra_steps = int(np.ceil((distance - steps[-1]) / np.log(2)))
            steps = np.r_[steps, np.linspace(steps[-1], distance, extra_steps + 1)[1:]]
            steps = np.unique(np.r_[steps, distance * 0.9, distance * 0.99])
            trials = (
                bound if step == distance else np.exp(log_estimate + direction * step)
                for step in steps
            )
        for trial in trials:
            outer = np.clip(trial, lower, upper)
            if outer == inner:
                continue
            try:
                interval = bracket(inner, outer)
                if interval is not None:
                    root = brentq(excess, *sorted(interval), xtol=xtol, rtol=1e-8)
                    excess(root)
                    limit = root
                    diagnostic.side(side, 'resolved')
                    break
            except _KineticProfileBoundHit as hit:
                diagnostic.stop_kinetic_search(side, hit.retry)
                return limits, hit.retry
            except (RuntimeError, ValueError) as error:
                diagnostic.side(side, 'optimization_failed', str(error))
                break
            inner = outer
        else:
            if check_profile_bound:
                # Keep the bound-limited result if there is no interior bracket.
                diagnostic.stop_kinetic_search(side, nuisance=False)
                return limits, False
        endpoints.append(limit)

    return tuple(endpoints), False


def _kinetic_ci95(fit_model, signal_groups, fitted_groups, mask_groups,
                  params, low_bounds, high_bounds, profile_indices, *,
                  fixed_options=None, linear_profiles=(), reference_start=None,
                  high_limits=np.inf, adapt_model=None, preserve_bounds=None,
                  initial_state_roles=(), diagnostics=None):
    """Calculate RSS-profile limits for selected parameters of a kinetic model.

    Parameters
    ----------
    fit_model : callable
        Fitter with the experimental data and fit settings already supplied.
        Accepts starting values, bounds, and the flag and value for the
        parameter to fix. Returns fitted parameters, covariance, and
        predictions grouped by phase.
    signal_groups, fitted_groups : sequence of sequences of array_like
        Observed and fitted traces grouped by phase, in matching order.
    mask_groups : sequence of sequences of array_like or None
        One group per phase, with a boolean mask per trace or None to include
        every point in that phase. Only included points count toward the RSS.
    params, low_bounds, high_bounds : array_like
        Reference parameters and the final lower and upper fit bounds.
        A missing reference or a blocking bound leaves every endpoint unresolved.
    profile_indices : dict of str to int
        Names and indices of the fitted parameters to profile. Each name matches
        the fixed-parameter options of ``fit_model`` unless overridden.
    fixed_options : dict of str to callable, optional
        Overrides for parameters with model-specific fixing options. Each
        callable accepts a trial value and returns keyword arguments for the fitter.
    linear_profiles : sequence of str, optional
        Names of parameters to search in their original units. The other
        parameters use the positive log-scale search.
    reference_start : array_like, optional
        Second starting point for reference refits with wider nuisance bounds.
        Use the refit with lower RSS when both starting points succeed.
    high_limits : float or array_like, optional
        Physical upper limits on widened bounds. Defaults to infinity.
    adapt_model : callable, optional
        Receives the expansion factor and returns the fitter for that attempt
        and an additional bound check for derived parameterizations.
    preserve_bounds : slice, optional
        Nuisance parameters whose original lower and upper bounds apply to
        every reference and trial refit, even when other bounds expand.
    initial_state_roles : tuple of str, optional
        Roles of the trailing starting fractions. Occupancies may reach zero.
        A partition may reach either endpoint without blocking an interval.

    Returns
    -------
    dict
        Maps each requested parameter name to its lower and upper 95% RSS
        profile endpoints. Unresolved endpoints are NaN.
    """
    intervals = dict.fromkeys(profile_indices, (np.nan, np.nan))
    profiles = {name: _ProfileDiagnostic() for name in profile_indices}
    if diagnostics is not None:
        diagnostics.update(profiles)
    if params is None or _kinetic_bound_touched(
            params, low_bounds, high_bounds, initial_state_roles=initial_state_roles):
        for diagnostic in profiles.values():
            if params is None:
                diagnostic.both('invalid_reference', 'No usable reference fit was available.')
            else:
                diagnostic.both('fit_at_bound', 'A parameter in the saved kinetic fit touched a bound.')
        return intervals

    mask = _concat_masks(mask_groups, signal_groups)
    if mask is None:
        mask = slice(None)

    def vector(groups):
        """Flatten phase groups and select the points used in the fit.

        Parameters
        ----------
        groups : sequence of sequences of array_like
            Observed or predicted traces in the same phase and trace order
            as the fitted observations.

        Returns
        -------
        numpy.ndarray
            Concatenated values after applying the fit mask.
        """
        return concat_signal_lst([trace for group in groups for trace in group])[mask]

    observed = vector(signal_groups)
    if observed.size <= len(params):
        return intervals

    params, low_bounds, high_bounds = (
        np.asarray(values, dtype=float) for values in (params, low_bounds, high_bounds)
    )
    original_rss = get_rss(observed, vector(fitted_groups))
    fixed_options = fixed_options or {}
    for name, index in profile_indices.items():
        diagnostic = profiles[name]
        free = np.arange(len(params)) != index
        bounds = (low_bounds[index], high_bounds[index])
        # The induced-fit ratio retains its fit bounds even as a nuisance parameter.
        keep_bounds = ~free
        if 'signal_ratio' in profile_indices:
            keep_bounds[profile_indices['signal_ratio']] = True
        reference = params
        best_rss = original_rss
        factors = _KOFF_CI_FACTORS if name in ('koff', 'koff1', 'koff2') else _KD_CI_FACTORS

        for factor in _KINETIC_BOUND_FACTORS:
            diagnostic.factors.append(factor)
            lower, upper = _kinetic_retry_bounds(low_bounds, high_bounds, factor, high_limits)
            lower[keep_bounds] = low_bounds[keep_bounds]
            upper[keep_bounds] = high_bounds[keep_bounds]
            if preserve_bounds is not None:
                lower[preserve_bounds] = low_bounds[preserve_bounds]
                upper[preserve_bounds] = high_bounds[preserve_bounds]
            fit, extra_at_bound = (fit_model, None) if adapt_model is None else adapt_model(factor)

            if factor != 1:
                starts = (reference,) if reference_start is None else (reference, reference_start)
                retry_rss = np.inf
                diagnostic.both('invalid_reference', 'No widened reference refit produced a finite RSS.')
                for start in starts:
                    try:
                        candidate, _, *predictions = fit(
                            initial_parameters=np.clip(start, lower, upper),
                            low_bounds=lower, high_bounds=upper,
                        )
                    except (RuntimeError, ValueError) as error:
                        diagnostic.both('optimization_failed', str(error))
                        continue
                    candidate_rss = get_rss(observed, vector(predictions))
                    if candidate_rss < retry_rss:
                        reference, retry_rss = candidate, candidate_rss
                if not np.isfinite(retry_rss):
                    continue
                best_rss = retry_rss

            free_lower, free_upper = lower[free], upper[free]

            def fit_fixed(value, start):
                """Refit the nuisance parameters for this trial value and bound set."""
                if name in fixed_options:
                    fixed = fixed_options[name](value)
                else:
                    fixed = {f'fixed_{name}': True, f'{name}_value': value}
                refitted, _, *predictions = fit(
                    initial_parameters=np.clip(start, free_lower, free_upper),
                    low_bounds=free_lower, high_bounds=free_upper, **fixed,
                )
                return get_rss(observed, vector(predictions)), refitted

            def bound_hit(value, nuisance):
                """Check the fitted nuisance parameters in their original units."""
                if _kinetic_bound_touched(nuisance, free_lower, free_upper,
                                          initial_state_roles=initial_state_roles):
                    return True
                return extra_at_bound is not None and extra_at_bound(np.insert(nuisance, index, value))

            if bound_hit(reference[index], reference[free]):
                diagnostic.both('nuisance_bound', 'A nuisance parameter reached a reference bound.')
                continue
            if _kinetic_bound_touched(reference[index], *bounds):
                diagnostic.both('fit_at_bound', 'The widened reference reached the profile bound.')
                break
            rss_target = rss_p(best_rss, observed.size, len(params), 0.05)
            limits, blocked = _profile_kinetic_ci95(
                fit_fixed, reference[index], rss_target, reference[free], factors,
                bounds=bounds, best_rss=best_rss, at_bound=bound_hit,
                linear=name in linear_profiles, diagnostic=diagnostic,
            )
            if not blocked:
                intervals[name] = limits
                break

    return intervals


def _bivalent_kd2_ci95(fit_model, signal_groups, fitted_groups, mask_groups,
                      params, low_bounds, high_bounds, *, reference_start=None, high_limits=np.inf,
                      initial_state_roles=(), preserve_bounds=None, diagnostics=None):
    """Profile the derived second-arm Kd2 while respecting rate and onset bounds."""
    if _kinetic_bound_touched(params, low_bounds, high_bounds, initial_state_roles=initial_state_roles):
        if diagnostics is not None:
            diagnostics['Kd2'] = _ProfileDiagnostic()
            diagnostics['Kd2'].both('fit_at_bound', 'A parameter in the saved kinetic fit touched a bound.')
        return np.nan, np.nan

    ratio_params, ratio_lower, ratio_upper = (
        np.array(values, dtype=float, copy=True) for values in (params, low_bounds, high_bounds)
    )
    kd2_lower, kd2_upper = ratio_lower[3], ratio_upper[3]
    ratio_params[3] /= ratio_params[2]
    ratio_lower[3] = kd2_lower / ratio_upper[2]
    ratio_upper[3] = kd2_upper / ratio_lower[2]
    if reference_start is not None:
        reference_start = np.array(reference_start, dtype=float, copy=True)
        reference_start[3] /= reference_start[2]

    def adapt_ratio_model(factor):
        """Build a second-arm ratio refit and bound check for this expansion factor."""
        lo = expand_low_bound(kd2_lower, factor)
        hi = expand_high_bound(kd2_upper, factor)

        def fit_ratio(initial_parameters, low_bounds, high_bounds, *, fixed_Kd2=False, Kd2_value=None):
            """Refit with a fixed or free second-arm Kd2 while enforcing the native rate bounds."""
            # Coordinate 3 is the derived ratio in the profiler and kd2 in the full fit.
            start, lower, upper = (
                np.array(values, dtype=float, copy=True) for values in (initial_parameters, low_bounds, high_bounds)
            )
            if not fixed_Kd2:
                lower[3], upper[3] = lo, hi
                start[3] = np.clip(start[3] * start[2], lo, hi)
                params, cov, *predictions = fit_model(start, lower, upper)
                params[3] /= params[2]
                return params, cov, *predictions

            # The active kd2 bounds also constrain ka2 at a fixed Kd2.
            lower[2] = max(lower[2], lo / Kd2_value)
            upper[2] = min(upper[2], hi / Kd2_value)
            return fit_model(np.clip(start, lower, upper), lower, upper, Kd2_value=Kd2_value)

        def native_kd2_at_bound(parameters):
            """Reconstruct the second-arm off-rate and check it against its current bounds."""
            return _kinetic_bound_touched(parameters[2] * parameters[3], lo, hi)

        return fit_ratio, native_kd2_at_bound

    return _kinetic_ci95(
        fit_model, signal_groups, fitted_groups, mask_groups,
        ratio_params, ratio_lower, ratio_upper, {'Kd2': 3},
        reference_start=reference_start, high_limits=high_limits, adapt_model=adapt_ratio_model,
        preserve_bounds=preserve_bounds, initial_state_roles=initial_state_roles, diagnostics=diagnostics,
    )['Kd2']


def _kinetic_ci95_fixed_threshold(fit_fixed, estimate, target, start, low_bounds, high_bounds, test_factors,
                                    *, preserve_bounds=None):
    """Adapt nuisance bounds while keeping the supplied timing limits fixed."""
    for factor in _KINETIC_BOUND_FACTORS:
        lower, upper = _kinetic_retry_bounds(low_bounds, high_bounds, factor)
        if preserve_bounds is not None:
            lower[preserve_bounds] = low_bounds[preserve_bounds]
            upper[preserve_bounds] = high_bounds[preserve_bounds]

        def refit(value, initial):
            """Refit the nuisance parameters at a fixed trial value using the current bounds."""
            return fit_fixed(value, initial, lower, upper)

        def at_bound(value, nuisance):
            """Check whether a nuisance parameter reached either bound during the refit."""
            return _kinetic_bound_touched(nuisance, lower, upper)

        limits, blocked = _profile_kinetic_ci95(
            refit, estimate, target, start, test_factors, at_bound=at_bound,
        )
        if not blocked:
            return limits

    return np.nan, np.nan


def one_site_assoc_and_disso_asymmetric_ci95(kd_estimated, rss_desired,
                                             assoc_signal_lst, assoc_time_lst, analyte_conc_lst,
                                             disso_signal_lst, disso_time_lst,
                                             initial_parameters, low_bounds, high_bounds,
                                             smax_idx=None,
                                             shared_smax=False,
                                             fixed_t0=True,
                                             fixed_koff=False, koff_value=None,
                                             assoc_mask_lst=None, disso_mask_lst=None, *, cycle_id=None,
                                             cycle_transitions=None, phase_switches=None, association_delays=None):
    """Calculate the Kd profile interval for a supplied RSS threshold.

    Parameters
    ----------
    kd_estimated : float
        Estimated Kd value.
    rss_desired : float
        Desired RSS value.
    assoc_signal_lst : list
        List of association signals to fit, each signal is a numpy array.
    assoc_time_lst : list
        List of association time arrays.
    analyte_conc_lst : array_like
        One analyte concentration per association trace, in trace order.
    disso_signal_lst : list
        List of dissociation signals to fit, each signal is a numpy array.
    disso_time_lst : list
        List of dissociation time arrays.
    initial_parameters : list
        Starting values of the free parameters, excluding Kd and any fixed k_off.
    low_bounds : list
        Lower bounds in the same order as ``initial_parameters``.
    high_bounds : list
        Upper bounds in the same order as ``initial_parameters``.
    smax_idx : list, optional
        List of indices for the s_max parameters, used if shared_smax is True.
    shared_smax : bool, optional
        If True, the s_max parameters are shared between traces, default is False.
    fixed_t0 : bool, optional
        If True, fix t0 at zero. Otherwise fit one t0 per Smax group and
        retain its supplied bounds on every retry. Default is True.
    fixed_koff : bool, optional
        If True, koff is fixed to koff_value, default is False.
    koff_value : float, optional
        Value of koff to use if fixed_koff is True.

    assoc_mask_lst, disso_mask_lst : list, optional
        Boolean array per association / dissociation trace, True for the points
        to fit (see trim_masks). Only these points count in the RSS. Default
        fits every point.

    cycle_id : sequence, optional
        One cycle ID per trace in acquisition order, with each cycle in a
        consecutive block. Use None for independent traces. When omitted,
        the fitter uses its historical timing rules.
    cycle_transitions : sequence, optional
        A (dissociation tail, association head) pair for each recorded
        transition from a preceding injection, otherwise None.
    association_delays : sequence, optional
        Seconds from a known empty start to the first association reading per
        trace. Use zero for linked steps and fitted starting occupancies.
    phase_switches : sequence, optional
        Each entry is None or (association duration from first sample,
        delay to first dissociation sample) in seconds at the recorded switch.

    Returns
    -------
    lower, upper : float
        Lower and upper profile endpoints. A side without an RSS crossing
        is NaN.
    """
    # This function contains AI-generated changes (PR #15).
    # Edited with AI assistance: the limits are found with a root search and warm-started
    # refits (_asymmetric_ci95_limits).
    # Edited with AI assistance: only the points to fit count in the RSS (trim_time).
    _mask = _concat_masks([assoc_mask_lst, disso_mask_lst], [assoc_signal_lst, disso_signal_lst])
    _ref = concat_signal_lst(list(assoc_signal_lst) + list(disso_signal_lst))
    if _mask is not None:
        _ref = _ref[_mask]

    # Guess the initial signals once for all the refits
    s0_guesses = initial_signal_guesses_where_needed(assoc_time_lst, assoc_signal_lst, disso_time_lst,
                                                     assoc_mask_lst=assoc_mask_lst, cycle_id=cycle_id,
                                                     cycle_transitions=cycle_transitions)

    def fit_fixed_kd(Kd, start, lower, upper):
        """Refit the joint association and dissociation model with Kd fixed.

        Parameters
        ----------
        Kd : float
            Trial Kd value in the same units as the estimate.
        start : array_like
            Starting values of the free parameters, clipped to their fit bounds.

        Returns
        -------
        rss : float
            Residual sum of squares over the retained association and
            dissociation observations.
        params : numpy.ndarray
            Optimized parameters in fit order, excluding Kd and any fixed k_off.
        """
        params, _, fitted_values_assoc, fitted_values_disso = fit_one_site_assoc_and_disso(
            assoc_signal_lst, assoc_time_lst, analyte_conc_lst,
            disso_signal_lst, disso_time_lst,
            np.clip(start, lower, upper), lower, upper,
            smax_idx=smax_idx,
            shared_smax=shared_smax,
            fixed_t0=fixed_t0,
            s0_guesses=s0_guesses,
            cycle_id=cycle_id, cycle_transitions=cycle_transitions, phase_switches=phase_switches,
            association_delays=association_delays,
            fixed_Kd=True, Kd_value=Kd,
            fixed_koff=fixed_koff, koff_value=koff_value,
            assoc_mask_lst=assoc_mask_lst, disso_mask_lst=disso_mask_lst)

        fitted = concat_signal_lst(list(fitted_values_assoc) + list(fitted_values_disso))
        rss = get_rss(_ref, fitted if _mask is None else fitted[_mask])
        return rss, params

    first_t0 = 0 if fixed_koff else 1
    timing = None if fixed_t0 else slice(first_t0, first_t0 + len(np.unique(smax_idx)))
    return _kinetic_ci95_fixed_threshold(fit_fixed_kd, kd_estimated, rss_desired, initial_parameters,
                                         low_bounds, high_bounds, _KD_CI_FACTORS, preserve_bounds=timing)

def one_site_assoc_and_disso_asymmetric_ci95_koff(koff_estimated, rss_desired,
                                             assoc_signal_lst, assoc_time_lst, analyte_conc_lst,
                                             disso_signal_lst, disso_time_lst,
                                             initial_parameters, low_bounds, high_bounds,
                                             smax_idx=None,
                                             shared_smax=False,
                                             fixed_t0=True,
                                             assoc_mask_lst=None, disso_mask_lst=None, *, cycle_id=None,
                                             cycle_transitions=None, phase_switches=None, association_delays=None):
    """Calculate the k_off profile interval for a supplied RSS threshold.

    Parameters
    ----------
    koff_estimated : float
        Estimated koff value.
    rss_desired : float
        Desired RSS value.
    assoc_signal_lst : list
        List of association signals to fit, each signal is a numpy array.
    assoc_time_lst : list
        List of association time arrays.
    analyte_conc_lst : array_like
        One analyte concentration per association trace, in trace order.
    disso_signal_lst : list
        List of dissociation signals to fit, each signal is a numpy array.
    disso_time_lst : list
        List of dissociation time arrays.
    initial_parameters : list
        Starting values of the free parameters, including Kd and excluding k_off.
    low_bounds : list
        Lower bounds in the same order as ``initial_parameters``.
    high_bounds : list
        Upper bounds in the same order as ``initial_parameters``.
    smax_idx : list, optional
        List of indices for the s_max parameters, used if shared_smax is TRUE
    shared_smax : bool, optional
        If True, the s_max parameters are shared between traces
    fixed_t0 : bool, optional
        If True, fix t0 at zero. Otherwise fit one t0 per Smax group and
        retain its supplied bounds on every retry. Default is True.

    assoc_mask_lst, disso_mask_lst : list, optional
        Boolean array per association / dissociation trace, True for the points
        to fit (see trim_masks). Only these points count in the RSS. Default
        fits every point.

    cycle_id : sequence, optional
        One cycle ID per trace in acquisition order, with each cycle in a
        consecutive block. Use None for independent traces. When omitted,
        the fitter uses its historical timing rules.
    cycle_transitions : sequence, optional
        A (dissociation tail, association head) pair for each recorded
        transition from a preceding injection, otherwise None.
    association_delays : sequence, optional
        Seconds from a known empty start to the first association reading per
        trace. Use zero for linked steps and fitted starting occupancies.
    phase_switches : sequence, optional
        Each entry is None or (association duration from first sample,
        delay to first dissociation sample) in seconds at the recorded switch.

    Returns
    -------
    lower, upper : float
        Lower and upper profile endpoints. A side without an RSS crossing
        is NaN.
    """
    # This function contains AI-generated changes (PR #15).
    # Edited with AI assistance: the limits are found with a root search and warm-started
    # refits (_asymmetric_ci95_limits).
    # Edited with AI assistance: only the points to fit count in the RSS (trim_time).
    _mask = _concat_masks([assoc_mask_lst, disso_mask_lst], [assoc_signal_lst, disso_signal_lst])
    _ref = concat_signal_lst(list(assoc_signal_lst) + list(disso_signal_lst))
    if _mask is not None:
        _ref = _ref[_mask]

    # Guess the initial signals once for all the refits
    s0_guesses = initial_signal_guesses_where_needed(assoc_time_lst, assoc_signal_lst, disso_time_lst,
                                                     assoc_mask_lst=assoc_mask_lst, cycle_id=cycle_id,
                                                     cycle_transitions=cycle_transitions)

    def fit_fixed_koff(Koff, start, lower, upper):
        """Refit the joint association and dissociation model with k_off fixed.

        Parameters
        ----------
        Koff : float
            Trial k_off value in the same units as the estimate.
        start : array_like
            Starting values of the free parameters, clipped to their fit bounds.

        Returns
        -------
        rss : float
            Residual sum of squares over the retained association and
            dissociation observations.
        params : numpy.ndarray
            Optimized parameters in fit order, excluding k_off.
        """
        params, _, fitted_values_assoc, fitted_values_disso = fit_one_site_assoc_and_disso(
            assoc_signal_lst, assoc_time_lst, analyte_conc_lst,
            disso_signal_lst, disso_time_lst,
            np.clip(start, lower, upper), lower, upper,
            smax_idx=smax_idx,
            shared_smax=shared_smax,
            fixed_t0=fixed_t0,
            s0_guesses=s0_guesses,
            cycle_id=cycle_id, cycle_transitions=cycle_transitions, phase_switches=phase_switches,
            association_delays=association_delays,
            fixed_koff=True, koff_value=Koff,
            assoc_mask_lst=assoc_mask_lst, disso_mask_lst=disso_mask_lst)

        fitted = concat_signal_lst(list(fitted_values_assoc) + list(fitted_values_disso))
        rss = get_rss(_ref, fitted if _mask is None else fitted[_mask])
        return rss, params

    timing = None if fixed_t0 else slice(1, 1 + len(np.unique(smax_idx)))
    return _kinetic_ci95_fixed_threshold(fit_fixed_koff, koff_estimated, rss_desired, initial_parameters,
                                         low_bounds, high_bounds, _KOFF_CI_FACTORS, preserve_bounds=timing)


def fit_bivalent_analyte_assoc_and_disso(
    assoc_signal_lst, assoc_time_lst, analyte_conc_lst,
    disso_signal_lst, disso_time_lst,
    initial_parameters, low_bounds, high_bounds,
    smax_idx=None,
    shared_smax=False,
    fixed_t0=True,
    fixed_ka2=False, ka2_value=None,
    fixed_kd2=False, kd2_value=None,
    assoc_mask_lst=None, disso_mask_lst=None,
    rtol=1e-8, coarse=False,
    *, fit_initial_state_at=None, cycle_id=None, cycle_transitions=None,
    phase_switches=None, association_delays=None, _profile_populations=False,
    fixed_Kd1=False, Kd1_value=None, fixed_koff1=False, koff1_value=None,
    Kd2_value=None,
):
    """
    Global fit to association and dissociation traces - bivalent analyte model.

    The analyte binds the immobilised ligand with one arm (Kd1, koff1) and the
    bound analyte binds a second ligand with its other arm (ka2, kd2). See
    ode_bivalent_analyte in signal_surface for the rate equations.

    Parameter order when fitting:
    [Kd1, koff1, ka2, kd2, (t0...), Rmax_1, Rmax_2, ...]
    Omit fixed parameters, including kd2 when Kd2_value is supplied.
    Omit t0 when fixed_t0 is True (one t0 per Rmax group otherwise).
    When fit_initial_state_at is set, the
    fit appends the initial fraction of occupied ligand and the fraction of
    that occupancy due to doubly bound analyte.

    Parameters
    ----------
    assoc_signal_lst : list
        List of association signals to fit, each signal is a numpy array.
    assoc_time_lst : list
        List of association time arrays.
    analyte_conc_lst : list
        Analyte concentration of each association trace, µM.
    disso_signal_lst : list
        List of dissociation signals to fit, each signal is a numpy array.
    disso_time_lst : list
        List of dissociation time arrays.
    initial_parameters : list
        Initial guess, in the order above.
    low_bounds : list
        Lower bounds for the parameters.
    high_bounds : list
        Upper bounds for the parameters.
    smax_idx : list, optional
        Rmax group of each trace, used if shared_smax is True.
    shared_smax : bool, optional
        If True, traces with the same smax_idx share Rmax, default is False.
    fixed_t0 : bool, optional
        If True, t0 is fixed to 0, otherwise one t0 per Rmax group is fitted,
        default is True.
    fixed_Kd1 : bool, optional
        If True, Kd1 is fixed to Kd1_value.
    Kd1_value : float, optional
        Fixed first-arm dissociation constant in µM.
    fixed_koff1 : bool, optional
        If True, koff1 is fixed to koff1_value.
    koff1_value : float, optional
        Fixed first-arm dissociation rate in 1/s.
    Kd2_value : float, optional
        Fix the derived second-arm dissociation constant in signal units.
        The model uses kd2 = ka2 * Kd2_value, taking precedence over kd2_value.
    fixed_ka2 : bool, optional
        If True, ka2 is fixed to ka2_value, default is False.
    ka2_value : float, optional
        Value of ka2 [1/(signal·s)] to use if fixed_ka2 is True.
    fixed_kd2 : bool, optional
        If True, kd2 is fixed to kd2_value, default is False.
    kd2_value : float, optional
        Value of kd2 [1/s] to use if fixed_kd2 is True.
    assoc_mask_lst, disso_mask_lst : list, optional
        Boolean array per association / dissociation trace, True for the points
        to fit (see trim_masks). The model is still evaluated at every point,
        from the first time point of each step. Default fits every point.
    rtol : float, optional
        Relative tolerance of the ODE integration, default is 1e-8.
    coarse : bool, optional
        If True, stop the optimizer at a relative change of 1e-4 and use a 1e-3
        finite-difference step, so a looser rtol does not make the Jacobian noisy.
        Used by the grid search, where the fit only ranks starting points.
        Default is False.
    cycle_transitions : sequence, optional
        A (dissociation tail, association head) pair for each recorded
        transition from a preceding injection, otherwise None.
    association_delays : sequence, optional
        Seconds from a known empty start to the first association reading per
        trace. Use zero for linked steps and fitted starting occupancies.
    phase_switches : sequence, optional
        Each entry is None or (association duration from first sample,
        delay to first dissociation sample) in seconds at the recorded switch.
    fit_initial_state_at : int or sequence of int, optional
        Index of an association trace whose starting state should be fitted
        from the data, for example after an omitted single-cycle injection.
        Initial guesses and bounds for the two additional fractions are
        supplied automatically.

    cycle_id : sequence, optional
        One cycle ID per trace in acquisition order, with each cycle in a
        consecutive block. Use None for independent traces. When omitted,
        the fitter uses its historical timing rules.

    Returns
    -------
    list
        Fitted parameters.
    np.ndarray
        Covariance matrix of the fitted parameters.
    list
        Fitted values for each association signal, same dimensions as assoc_signal_lst.
    list
        Fitted values for each dissociation signal, same dimensions as disso_signal_lst.
    """
    # This function is AI generated.
    if smax_idx is None:
        smax_idx = list(range(len(assoc_signal_lst)))

    # An association that starts after a dissociation of the same cycle (single
    # cycle kinetics) continues from the complexes left at its end
    _, chained = association_state_flags(
        assoc_time_lst, disso_time_lst, cycle_id, cycle_transitions=cycle_transitions)

    time_lst_assoc, assoc_mask_lst = _model_clocks(assoc_time_lst, assoc_mask_lst)
    time_lst_disso, disso_mask_lst = _model_clocks(disso_time_lst, disso_mask_lst)

    n_traces = len(time_lst_assoc)
    n_t0s = len(np.unique(smax_idx)) * (not fixed_t0)
    free_kd2 = not fixed_kd2 and Kd2_value is None
    n_kinetic = 3 - fixed_Kd1 - fixed_koff1 - fixed_ka2 + free_kd2
    rmax_start = n_kinetic + n_t0s
    responses = smax_idx if shared_smax else range(n_traces)
    rmax_indices = rmax_start + np.asarray(responses)

    initial_parameters, low_bounds, high_bounds, state_layout = _initial_state_layout(
        initial_parameters, low_bounds, high_bounds, fit_initial_state_at,
        assoc_signal_lst, assoc_mask_lst, rmax_start, responses, signal_scale=0.75)

    assoc_grid, disso_grid, assoc_points, disso_points = _phase_evaluation_times(
        time_lst_assoc, time_lst_disso, cycle_transitions, phase_switches, association_delays)

    _a_offsets = np.concatenate([[0], np.cumsum([len(t) for t in time_lst_assoc])]).astype(int)
    _d_offsets = (_a_offsets[-1] + np.concatenate([[0], np.cumsum([len(t) for t in time_lst_disso])])).astype(int)
    _total = _d_offsets[-1]

    def fit_fx(dummyVariable, *args):
        """Evaluate the global bivalent analyte association and dissociation model."""
        Kd1 = Kd1_value if fixed_Kd1 else args[0]
        idx = int(not fixed_Kd1)
        koff1 = koff1_value if fixed_koff1 else args[idx]
        idx += not fixed_koff1
        ka2 = ka2_value if fixed_ka2 else args[idx]
        idx += not fixed_ka2
        if Kd2_value is not None:
            kd2 = ka2 * Kd2_value
        else:
            kd2 = kd2_value if fixed_kd2 else args[idx]

        out = np.empty(_total)
        previous_end = (0.0, 0.0)

        for i in range(n_traces):
            group = smax_idx[i]
            t0 = 0.0 if fixed_t0 else args[n_kinetic + group]
            Rmax = args[rmax_indices[i]]

            if i in state_layout:
                occupied_fraction, double_fraction = args[state_layout[i]]
                occupied = Rmax * occupied_fraction
                x1_0 = occupied * (1 - double_fraction)
                x2_0 = occupied * double_fraction / 2
            elif chained[i]:
                x1_0, x2_0 = previous_end
            else:
                x1_0, x2_0 = 0.0, 0.0

            y_assoc = solve_bivalent_analyte_association(
                assoc_grid[i], analyte_conc_lst[i], Kd1, koff1, ka2, kd2, Rmax,
                x1_0=x1_0, x2_0=x2_0, t0=t0, rtol=rtol)
            out[_a_offsets[i]:_a_offsets[i + 1]] = y_assoc[assoc_points[i], 0]

            y_disso = solve_bivalent_analyte_dissociation(
                disso_grid[i], koff1, ka2, kd2, Rmax,
                x1_0=y_assoc[-1, 1], x2_0=y_assoc[-1, 2], rtol=rtol)
            out[_d_offsets[i]:_d_offsets[i + 1]] = y_disso[disso_points[i], 0]

            previous_end = (y_disso[-1, 1], y_disso[-1, 2])

        return out

    all_signal = np.concatenate([concat_signal_lst(assoc_signal_lst), concat_signal_lst(disso_signal_lst)])

    fit_fx_points, signal_points = _fit_points(
        fit_fx, all_signal,
        _concat_masks([assoc_mask_lst, disso_mask_lst], [assoc_signal_lst, disso_signal_lst]))

    # Rate constants, Kd1 and Rmax span orders of magnitude: fit them on a log scale
    coarse_kwargs = dict(ftol=1e-4, xtol=1e-4, diff_step=1e-3) if coarse else {}
    solver = _population_profile_solver(curve_fit_log_scale, len(state_layout) if _profile_populations else 0)
    global_fit_params, cov = solver(
        fit_fx_points, 1, signal_points,
        p0=initial_parameters,
        bounds=(low_bounds, high_bounds),
        x_scale='jac',
        # Limit the covariance check to local capacities, before any initial states.
        local_smax=None if shared_smax else slice(rmax_start, rmax_start + n_traces),
        **coarse_kwargs,
    )

    predicted = fit_fx(1, *global_fit_params)
    fitted_values_assoc = [predicted[_a_offsets[k]:_a_offsets[k + 1]] for k in range(n_traces)]
    fitted_values_disso = [predicted[_d_offsets[k]:_d_offsets[k + 1]] for k in range(n_traces)]

    return global_fit_params, cov, fitted_values_assoc, fitted_values_disso
