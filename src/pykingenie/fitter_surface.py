# This file contains AI-generated changes (PR #15).
"""Fit steady-state and kinetic models to surface-based experimental data."""

import itertools
from numbers import Real
import copy
from collections import Counter
from functools import partial, wraps

import numpy as np
from .surface_selection import validate_trim_time
import pandas as pd

from .utils.observations import observation_masks, observed_mask, observed_pairs, phase_origin
from .utils.fitting_surface import (
    fit_steady_state_one_site,
    fit_steady_state_two_site,
    fit_steady_state_two_site_heterogeneous_ligand,
    _UnidentifiableSteadyState,
    _check_steady_state_doses,
    fit_two_site_assoc_and_disso,
    steady_state_one_site_asymmetric_ci95,
    _steady_state_asymmetric_ci95,
    fit_one_site_association,
    fit_one_site_dissociation,
    fit_one_site_assoc_and_disso,
    fit_induced_fit_sites_assoc_and_disso,
    fit_one_site_assoc_and_disso_ktr,
    fit_two_site_heterogeneous_ligand_assoc_and_disso,
    fit_bivalent_analyte_assoc_and_disso,
    _UnidentifiableAssociation,
    _kinetic_ci95,
    _kinetic_bound_touched,
    _distinct_dose_times,
    _association_switch_gaps,
    _sck_sampling_gaps,
    _append_initial_state_parameters,
    _bivalent_kd2_ci95,
    initial_signal_guesses_where_needed,
    trim_masks,
    get_smax_upper_bound_factor,
    fit_single_exponential_fast
)

from .utils.fitting_general import (
    _least_squares_covariance,
    re_fit,
    re_fit_2
)

from .utils.processing      import (
    _has_kinetic_phase,
    _kinetic_phase_arrays,
    subset_data,
    concat_signal_lst,
    association_state_flags,
    expand_parameter_list,
    remove_at
)

from .utils.math import get_desired_rss, get_rss, correlation_from_covariance
from .utils.signal_surface import one_site_dissociation_analytical
from .utils.fit_results import surface_seed_fingerprint

from .utils.fit_results import dissociation_window
from .fitter import KineticsFitterGeneral, _StaleFitError, store_fit_result, update_fit_result
from .qc import _DEFAULT_POSTFIT_QC


_ONSET_LIMIT_SECONDS = 0.25
_DISSOCIATION_RATE_BOUNDS = (1e-7, 10.0)
_HETEROGENEOUS_KOFF_FLOOR = 1e-9
_MAX_WASH_GAIN = 100.


def _if_sampling_interval(assoc_times, disso_times, options):
    """Median positive step between adjacent fitted samples within a phase."""
    intervals = []
    for times, masks in ((assoc_times, options['assoc_mask_lst']),
                         (disso_times, options['disso_mask_lst'])):
        for i, time in enumerate(times):
            steps = np.diff(np.asarray(time, dtype=float))
            valid = np.isfinite(steps) & (steps > 0)
            if masks is not None:
                valid &= masks[i][1:] & masks[i][:-1]
            if valid.any():
                intervals.append(steps[valid])
    return float(np.median(np.concatenate(intervals))) if intervals else None


def _if_retry_start(grid, tried, start, rank_deficient, dt):
    """Choose at most one untried grid point with a well-sampled starting transition."""
    if dt is None or (not rank_deficient and (start[2] + start[3]) * dt <= 1):
        return None
    # Aim for ten samples per relaxation time at initialization only. The
    # optimizer can still converge to a faster transition.
    for candidate in grid[tried:]:
        _, kc, krev, _ = candidate
        if (kc + krev) * dt <= 0.1:
            return candidate
    return None


def _relative_standard_errors(fit, cov):
    """Return percentage standard errors, undefined for zero estimates."""
    magnitude = np.abs(np.asarray(fit, dtype=float))
    standard_error = np.sqrt(np.diag(cov))
    relative = np.full_like(magnitude, np.nan)
    np.divide(standard_error, magnitude, out=relative, where=magnitude != 0)
    return relative * 100


def _dissociation_fit_start(signals):
    """Return the starting values and bounds for a shared rate and local responses."""
    amplitudes = []
    for i, signal in enumerate(signals):
        values = np.asarray(signal)[np.isfinite(signal)]
        if not values.size:
            raise ValueError(f"No finite dissociation observations remain for trace {i + 1}.")
        amplitudes.append(np.max(values))
    lower, upper = _DISSOCIATION_RATE_BOUNDS
    low_bounds = [lower] + [value / 5 for value in amplitudes]
    high_bounds = [upper] + [value * 5 for value in amplitudes]
    return [0.1, *amplitudes], low_bounds, high_bounds


def _fit_dissociation_window(signals, times, initial_parameters, low_bounds, high_bounds):
    """Fit a free rate and one amplitude per trace on the retained samples."""
    fit, cov, predictions = fit_one_site_dissociation(
        signals, times, initial_parameters, low_bounds, high_bounds,
    )

    # On flat or rising traces the solver can stop short of the minimum rate.
    # At that rate each bounded amplitude has an exact least-squares solution.
    rate = low_bounds[0]
    elapsed = [t - t[0] for t in times]
    decays = [np.exp(-rate * t) for t in elapsed]
    amplitudes = np.clip(
        [(x @ y) / (x @ x) for x, y in zip(decays, signals)],
        low_bounds[1:], high_bounds[1:],
    )
    candidate = [a * x for a, x in zip(amplitudes, decays)]

    # Half the right derivative of the minimized RSS with respect to k_off.
    slope = sum(((y - p) * p) @ t for y, p, t in zip(signals, candidate, elapsed))
    if slope < 0 or not np.isfinite(slope):
        return fit, cov, predictions

    rss = sum(get_rss(y, p) for y, p in zip(signals, candidate))
    solver_rss = sum(get_rss(y, p) for y, p in zip(signals, predictions))
    if rss >= solver_rss:
        return fit, cov, predictions

    # Recompute uncertainty at the selected solution before transforming to S0.
    # With no residual degrees of freedom curve_fit already returned infinite covariance.
    n_obs = sum(map(len, signals))
    if n_obs > len(fit):
        jac = np.zeros((n_obs, len(fit)))
        start = 0
        for i, (t, p, x) in enumerate(zip(elapsed, candidate, decays), start=1):
            rows = slice(start, start + len(t))
            jac[rows, 0] = -t * p
            jac[rows, i] = x
            start += len(t)
        cov = _least_squares_covariance(jac, rss)
    return np.r_[rate, amplitudes], cov, candidate


def _has_distinct_dissociation_times(times, signals):
    """Require a trace with finite responses at two distinct measured times."""
    for time, signal in zip(times, signals, strict=True):
        observed, _ = observed_pairs(time, signal)
        if observed.size >= 2 and np.ptp(observed) > 0:
            return True
    return False


def _kd_values(name, values):
    """Validate supplied candidates without silently coercing strings or booleans."""
    data = np.asarray(values, dtype=object)
    if data.ndim != 1 or not data.size or any(
        isinstance(v, (bool, np.bool_)) or not isinstance(v, Real)
        or not np.isfinite(float(v)) or v <= 0 for v in data
    ):
        raise ValueError(f"{name} must be a nonempty sequence of finite positive numbers.")
    return data.astype(float)


def _positive_doses(concentrations):
    """Blanks are observations, but cannot set a scale for a positive affinity."""
    doses = np.asarray(concentrations, dtype=float)
    return doses[np.isfinite(doses) & (doses > 0)]


def _steady_state_kd_range(concentrations):
    """Seed and bound Kd on the same positive concentration scale."""
    doses = _positive_doses(concentrations)
    if not doses.size:
        raise _UnidentifiableSteadyState("too few distinct positive concentrations in an Smax group")
    return np.median(doses), np.min(doses) / 1e3, np.max(doses) * 1e3


def _group_smax_guess(signals):
    """Estimate capacity from measured responses without filling missing signals."""
    measured = np.asarray(signals)[np.isfinite(signals)]
    return 1.5 * np.max(measured) if measured.size else np.nan


def without_excluded_curves(method):
    """
    Omit excluded curves and curves without a measured association response.

    The other curves of the fitter are not changed. The steady-state signals of all the
    curves are kept for the plots, and the curves that were left out have no fitted signal.

    Parameters
    ----------
    method : callable
        Steady-state fit method of a KineticsFitter.

    Returns
    -------
    callable
        The method, run on the remaining curves.
    """
    @wraps(method)
    def wrapped(self, *args, **kwargs):
        """Fit the retained curves and restore the complete input lists even if fitting fails."""
        kept = [
            i for i, (time, signal) in enumerate(zip(self.time_assoc_lst, self.assoc_lst, strict=True))
            if i + 1 not in self.steady_state_excluded and observed_mask(time, signal).any()
        ]
        if len(kept) == len(self.assoc_lst):
            return method(self, *args, **kwargs)

        names = ('time_assoc_lst', 'assoc_lst', 'lig_conc_lst', 'smax_id')
        all_curves = {name: getattr(self, name) for name in names}
        if {self.smax_id[i] for i in kept} != set(self.smax_id):
            raise _UnidentifiableSteadyState("no retained curves in an Smax group")
        # Resolve per-trace names before exclusions can change the group order.
        all_curves['names'] = self.names
        try:
            self.names = self._steady_state_names(len(set(self.smax_id)))
            for name in names:
                setattr(self, name, [all_curves[name][i] for i in kept])
            value = method(self, *args, **kwargs)
        finally:
            self.__dict__.update(all_curves)

        self.get_steady_state()
        smax_id = np.asarray(self.smax_id)
        fitted = []
        for group, fit in zip(np.unique(smax_id), self.signal_ss_fit):
            curves = np.flatnonzero(smax_id == group)
            signal = np.full(len(curves), np.nan)
            signal[np.isin(curves, kept)] = fit
            fitted.append(signal)
        self.signal_ss_fit = fitted
        return value
    return wrapped


def _one_site_subset(fit, indices):
    """Build a view with only the injections that contribute to the model."""
    view = copy.copy(fit)
    view._fit_in_progress = True
    for name in ('assoc_lst', 'time_assoc_lst', 'disso_lst', 'time_disso_lst',
                 'lig_conc_lst', 'signal_assoc_fit', 'signal_disso_fit'):
        values = getattr(fit, name)
        if values is not None:
            setattr(view, name, [values[i] for i in indices if i < len(values)])
    for name in ('cycle_id', 'cycle_transitions', 'phase_switches', 'association_delays'):
        values = getattr(fit, name)
        if values is not None:
            setattr(view, name, tuple(values[i] for i in indices))
    # Dropping a predecessor must not turn a restart into a fresh cycle
    # or connect a recorded transition to a different injection.
    empty, chained = fit._kinetic_state_flags(fit.fit_model == 'one_site_association')
    view.initial_state_traces = tuple(
        j for j, i in enumerate(indices) if not empty[i] and not chained[i])
    if view.cycle_transitions is not None:
        view.cycle_transitions = tuple(
            transition if j and indices[j - 1] == indices[j] - 1 else None
            for j, transition in enumerate(view.cycle_transitions))
    groups = sorted({fit.smax_id[i] for i in indices})
    remap = {group: i for i, group in enumerate(groups)}
    view.smax_id = [remap[fit.smax_id[i]] for i in indices]
    # Recalculate bounds on the retained data, even after a steady-state fit.
    view.smax_guesses_unq = view.smax_guesses_shared = None
    seed = getattr(fit, '_steady_state_seed', None)
    if seed is not None:
        if view.Kd_ss == seed[0]:
            view.Kd_ss = None
        if view.Smax_upper_bound_factor == seed[1]:
            view._set_default_smax_factor()
    return view, groups


def _restore_omission_ids(details, indices, groups):
    """Keep the public trace and Smax identifiers in filtered omission records."""
    if details is not None and not details.empty:
        details['Trace'] = [indices[i - 1] + 1 for i in details['Trace']]
        details['Smax_ID'] = [groups[g] for g in details['Smax_ID']]


def _fit_observed_one_site(method):
    """Retain observations and the predecessors that supply their starting states."""
    @wraps(method)
    def wrapped(self, *args, **kwargs):
        """Run the compact optimization and align its outputs with the raw traces."""
        model = self.fit_model
        if not self.trim_time or model not in ('one_site_association', 'one_site_association_and_dissociation'):
            return method(self, *args, **kwargs)
        phases = [self.time_assoc_lst]
        if model != 'one_site_association':
            # Leave missing-phase validation to the joint fit itself.
            if any(values is None or len(values) != len(self.assoc_lst)
                   or any(t is None or not np.size(t) for t in values)
                   for values in (self.time_disso_lst, self.disso_lst)):
                return method(self, *args, **kwargs)
            phases.append(self.time_disso_lst)
        keep = {i for times in phases for i, mask in enumerate(trim_masks(times, self.trim_time))
                if mask.any()}
        if keep and len(keep) < len(self.assoc_lst):
            # Walk backwards so a run of masked injections is retained only
            # when it carries state to a measured response.
            _, chained = self._kinetic_state_flags(model == 'one_site_association')
            for i in range(max(keep), 0, -1):
                if i in keep and chained[i]:
                    keep.add(i - 1)
        if not keep or len(keep) == len(self.assoc_lst):
            return method(self, *args, **kwargs)

        # Preserve the complete steady-state observations used by raw plots.
        if getattr(self, 'signal_ss', None) is None:
            self.get_steady_state()
        indices = sorted(keep)
        view, groups = _one_site_subset(self, indices)
        method(view, *args, **kwargs)
        # Only fitted outputs belong on the original fitter. Its inputs and
        # cached steady-state data remain in acquisition order.
        for name in self._fit_output_attributes:
            if name in view.__dict__:
                setattr(self, name, getattr(view, name))
        self._one_site_traces = indices
        for name, times in (('signal_assoc_fit', self.time_assoc_lst),
                            ('signal_disso_fit', self.time_disso_lst)):
            values = getattr(view, name)
            if values is not None:
                by_trace = dict(zip(indices, values))
                setattr(self, name, [by_trace[i] if i in keep else np.full(len(t), np.nan)
                                     for i, t in enumerate(times)])

        rows = groups if self.shared_smax else indices
        n_rows = len(set(self.smax_id)) if self.shared_smax else len(self.smax_id)
        for name in ('fit_params_kinetics', 'fit_params_kinetics_error'):
            table = getattr(view, name)
            table.index = rows
            table = table.reindex(range(n_rows))
            if not self.shared_smax:
                table['Concentration [µM]'] = self.lig_conc_lst
            setattr(self, name, table)

        # Bounds and correlation matrices list only actual fitted parameters.
        labels = ['Kd [µM]', 'k_off [1/s]']
        if not getattr(self, 'fixed_t0', True):
            labels += [f't0 {g + 1}' for g in groups]
        amplitudes = self._amplitude_labels('Smax', self.shared_smax)
        labels += [amplitudes[i] for i in rows]
        correlation = self.fit_params_kinetics_correlation
        if correlation is not None:
            # Fitted restarts follow the response block. The compact trace
            # numbers must map back to the original injection numbers.
            if len(correlation) > len(labels):
                labels += [f'Initial state 1 (curve {indices[i] + 1})'
                           for i in view.initial_state_traces]
            correlation.columns = correlation.index = labels
        _restore_omission_ids(getattr(self, 'df_fit_loo_details', None), indices, groups)
    return wrapped


def _refit_observed_one_site(method):
    """Use the same compact data and parameter layout for later LOO and RSS refits."""
    @wraps(method)
    def wrapped(self, *args, **kwargs):
        """Run the refit on the retained traces and publish its diagnostic tables."""
        indices = getattr(self, '_one_site_traces', None)
        if indices is None:
            return method(self, *args, **kwargs)
        view, groups = _one_site_subset(self, indices)
        method(view, *args, **kwargs)
        if getattr(view, 'df_fit_loo_details', None) is not getattr(self, 'df_fit_loo_details', None):
            _restore_omission_ids(view.df_fit_loo_details, indices, groups)
        for name in self._fit_output_attributes:
            if ('loo' in name or 'ci95' in name) and name in view.__dict__:
                setattr(self, name, getattr(view, name))
    return wrapped


def _leave_one_out_parameters(params, low_bounds, high_bounds, smax_ids, omitted,
                              shared_smax, n_global, group_blocks=(), response_width=1):
    """Select parameters and bounds for the traces and groups retained by a LOO fit.

    With omitted=None all injections remain in the model. The held-out
    responses are excluded by masks. The solver rebuilds the original
    restart parameters from the retained observations in either case.

    Parameters are ordered as global rates, optional per-group blocks (such as
    t0 and Ktr), then one response block per group or per trace. Return the
    original retained group IDs as well, so group-specific results stay aligned.
    """
    # This function is AI generated (PR #15).
    retained_traces = [i for i in range(len(smax_ids)) if i != omitted]
    retained_groups = sorted({smax_ids[i] for i in retained_traces})
    group_map = {group: i for i, group in enumerate(retained_groups)}
    remapped_ids = [group_map[smax_ids[i]] for i in retained_traces]
    n_groups = len(set(smax_ids))

    indices = list(range(n_global))
    offset = n_global
    for width in group_blocks:
        for group in retained_groups:
            indices.extend(range(offset + width * group, offset + width * (group + 1)))
        offset += width * n_groups

    responses = retained_groups if shared_smax else retained_traces
    for response in responses:
        indices.extend(range(offset + response_width * response,
                             offset + response_width * (response + 1)))

    selected = [[values[i] for i in indices] for values in (params, low_bounds, high_bounds)]
    return *selected, remapped_ids, retained_groups


_LOO_COLUMNS = {
    'Kd': 'Kd [µM]', 'k_off': 'k_off [1/s]', 'sigma': 'sigma',
    'Kd1': 'Kd1 [µM]', 'k_off1': 'k_off1 [1/s]',
    'Kd2': 'Kd2 [µM]', 'k_off2': 'k_off2 [1/s]', 'fraction_site1': 'fraction_site1',
    'k_a2': 'k_a2 [1/(signal·s)]', 'k_d2': 'k_d2 [1/s]',
    'k_on': 'k_on [1/(s*µM)]', 'k_c': 'k_c [1/s]', 'k_rev': 'k_rev [1/s]',
    'signal_ratio': 'Signal ratio (AL/ALint)',
}


def _ci95_details(diagnostics, intervals, labels=None):
    """Pair endpoint outcomes with the limits already returned by the profiler."""
    rows = []
    for name, diagnostic in diagnostics.items():
        if labels is None:
            # Steady-state results repeat the same interval for every response group.
            label = f'{name} [µM]' if name.startswith('Kd') else name
            lower, upper = intervals[f'{name}_min95'], intervals[f'{name}_max95']
        else:
            label = labels[name]
            lower, upper = intervals[name]
        rows.append({
            'Parameter': label, '95% CI lower': lower, '95% CI upper': upper,
            'Lower status': diagnostic.status[0], 'Upper status': diagnostic.status[1],
            'Lower reason': diagnostic.reason[0], 'Upper reason': diagnostic.reason[1],
            'Bound factors': tuple(diagnostic.factors),
        })
        if diagnostic.regions is not None:
            rows[-1]['95% CI regions'] = diagnostic.regions
        if diagnostic.region_error is not None:
            rows[-1]['Region error'] = diagnostic.region_error
    return pd.DataFrame(rows)


def _swap_heterogeneous_sites(params):
    """Exchange both affinity/rate pairs and complement the site-1 fraction."""
    swapped = np.array(params, dtype=float, copy=True)
    swapped[:4] = swapped[[2, 3, 0, 1]]
    swapped[4] = 1 - swapped[4]
    return swapped


def _ktr_column(group, *, rss=False):
    """Format a zero-based transport group as an LOO label or a one-based RSS label."""
    if rss:
        return f'Ktr {group + 1} [signal/(µM·s)]'
    return f'Ktr [signal/(µM·s)] - Replicate {group}'


class _LOORefits:
    """Keep each omission tied to its original curve, even when the refit fails."""

    def __init__(self, fitter, *names, fit_ktr=False):
        """Prepare the estimate columns and omission records for one LOO calculation."""
        self.fitter = fitter
        self.columns = {name: _LOO_COLUMNS[name] for name in names}
        self.ktr_columns = [_ktr_column(g) for g in range(len(set(fitter.smax_id)))] if fit_ktr else []
        self.rows = []
        self.informative = []

    def _row(self, i, status, reason):
        """Build a status record for the omitted curve using its original trace number."""
        fit = self.fitter
        return {
            'Trace': i + 1,
            'Injection_concentration_micromolar': fit.lig_conc_lst[i],
            'Cycle_ID': fit.cycle_id[i] if fit.cycle_id is not None else None,
            'Smax_ID': fit.smax_id[i],
            'Status': status,
            'Reason': reason,
        }

    def failed(self, i, error):
        """Record a refit exception, distinguishing insufficient data from solver failures."""
        if isinstance(error, _UnidentifiableAssociation):
            self.insufficient(i, str(error))
        else:
            self.rows.append(self._row(i, 'failed', f'{type(error).__name__}: {error}'))

    def insufficient(self, i, reason):
        """Record why the retained curves cannot identify the fitted parameters."""
        self.rows.append(self._row(i, 'insufficient_information', reason))

    def record(self, i, params, *, ktrs=(), uninformative_reason=None):
        """Store the shared estimates and available group rates with the omission status."""
        # The shared parameters precede nuisance parameters in every model.
        values = {label: params[j] for j, label in enumerate(self.columns.values())}
        values.update((self.ktr_columns[group], value) for group, value in ktrs)
        status, reason = 'success', None
        if uninformative_reason is not None:
            status, reason = 'uninformative', uninformative_reason
        elif not all(np.isfinite(v) for v in values.values()):
            status, reason = 'non_finite', 'One or more refit estimates are non-finite.'
        self.rows.append({**self._row(i, status, reason), **values})
        self.informative.append(uninformative_reason is None)

    def store(self):
        """Update the fitter with per-parameter summaries and a row for every omission."""
        # Missing keys distinguish failed refits and absent groups from a
        # non-finite estimate actually returned by the solver.
        estimates = {name: [row[label] for row in self.rows if label in row]
                     for name, label in self.columns.items()}
        ktrs = [[row[label] for row in self.rows if label in row] for label in self.ktr_columns]
        self.fitter._store_loo_results(ktrs=ktrs or None, informative=self.informative, **estimates)
        parameters = [*self.columns.values(), *self.ktr_columns]
        columns = ['Trace', 'Injection_concentration_micromolar', 'Cycle_ID', 'Smax_ID',
                   'Status', 'Reason', *parameters]
        details = pd.DataFrame(self.rows, columns=columns)
        self.fitter.df_fit_loo_details = details.astype({label: float for label in parameters})


def _loo_statistics(estimates, informative=None):
    """Count and summarize finite, informative estimates of one parameter."""
    values = np.asarray(estimates, dtype=float)
    if informative is not None:
        values = values[np.asarray(informative, dtype=bool)]
    values = values[np.isfinite(values)]
    if values.size < 2:
        return values.size, np.nan, np.nan
    return values.size, np.mean(values), np.std(values)


def _loo_summary(estimates, informative=None):
    """Return the mean, SD and table entry for one parameter or one Ktr group."""
    count, mean, std = _loo_statistics(estimates, informative)
    summary = f'{mean:.2e} ± {std:.2e}' if count >= 2 else np.nan
    return mean, std, summary


def _held_out_phase(signals, masks, index):
    """Supply finite placeholders and exclude every held-out sample.

    The solver requires one response per clock entry and rejects phases
    with only missing values. No held-out reading can enter a start guess.
    """
    signals = list(signals)
    signals[index] = np.zeros(len(signals[index]))
    if masks is None:
        masks = [np.ones(len(y), dtype=bool) for y in signals]
    else:
        masks = list(masks)
    masks[index] = np.zeros(len(signals[index]), dtype=bool)
    return signals, masks


class KineticsFitter(KineticsFitterGeneral):
    """
    A class used to fit kinetics data with shared thermodynamic parameters.

    Parameters
    ----------
    time_assoc_lst : list
        List of time points for the association signals, one per replicate.
    association_signal_lst : list
        List of association signals, one per replicate.
    lig_conc_lst : list
        List of ligand concentrations, one per replicate.
    time_diss_lst : list, optional
        List of time points for the dissociation signals, one per replicate.
    dissociation_signal_lst : list, optional
        List of dissociation signals, one per replicate.
    smax_id : list, optional
        List containing the Smax IDs (maximum amplitude identifiers).
    name_lst : list, optional
        Experiment names. Steady-state tables use one label per Smax group
        in first-seen order. Per-trace names are accepted when they agree
        within each group. Otherwise the first name labels the panel.
    is_single_cycle : bool, optional
        Whether the experiment is a single cycle kinetics experiment.

    cycle_id : sequence, optional
        Cycle identifier per trace. Injections in each cycle are consecutive
        and ordered. When omitted, the fit uses the historical timing rules.

    Attributes
    ----------
    names : list
        List of experiment names.
    assoc_lst : list
        List of association signals, one per replicate.
        Each signal is a numpy matrix of size n*m where n is the number of time points and m
        is the number of ligand concentrations.
    disso_lst : list
        List of dissociation signals, one per replicate.
        Each signal is a numpy matrix of size n*m where n is the number of time points and m
        is the number of ligand concentrations (different from zero).
    lig_conc_lst : list
        List of ligand concentrations, one per replicate.
    time_assoc_lst : list
        List of time points for the association signals, one per replicate.
    time_disso_lst : list
        List of time points for the dissociation signals, one per replicate.
    is_single_cycle : bool
        Whether the experiment is a single cycle kinetics experiment.
    signal_ss : list
        List of steady state signals, one per replicate.
    signal_ss_fit : list
        List of steady state fitted signals, one per replicate.
    signal_assoc_fit : list
        List of association kinetics fitted signals, one per replicate.
    signal_disso_fit : list
        List of dissociation kinetics fitted signals, one per replicate.
    lig_conc_lst_per_id : list
        Ligand concentrations per Smax ID.
    smax_guesses_unq : list
        Smax guesses per Smax ID.
    smax_guesses_shared : list
        Smax guesses per association signal, in trace order.
    fit_params_kinetics : pd.DataFrame
        DataFrame with the fitted parameters for the association/dissociation kinetics.
    fit_params_kinetics_error : pd.DataFrame
        Relative standard errors in percent. Each standard error is divided by
        the absolute fitted value. A zero estimate has an undefined percentage
        error (NaN). Fitted time offsets retain their sign.
    fit_params_ss : pd.DataFrame
        DataFrame with the values of the fitted parameters - steady state.
    """

    _kd_ss_at_bound = False
    #: One-based curve numbers excluded from steady-state fits. Empty by default.
    steady_state_excluded = ()
    _fit_context_attributes = KineticsFitterGeneral._fit_context_attributes + (
        '_kd_ss_at_bound', '_seed_fingerprint', '_steady_state_seed', '_manual_smax_factor',
    )
    #: Sample identifier for the whole dataset, independent of the group
    #: labels in ``names``. Set by the analyzer or the surface CSV reader.
    sample_id = None
    # A filename or legacy placeholder is local to this import.
    _inferred_sample_id = None
    # Keep the original stem when a later explicit ID requires renumbering.
    _sample_id_base = None
    cycle_id = None
    cycle_baselines = None
    initial_state_traces = ()
    cycle_transitions = None
    phase_switches = None
    association_delays = None
    #: Equilibrium analyte concentration in µM for half site occupancy,
    #: assuming negligible analyte depletion and no surface avidity.
    #: None before fitting or for dissociation alone. See :meth:`get_C50`
    #: and the :doc:`/c50` guide.
    C50 = None
    #: Bivalent analyte concentration in µM at half surface-site occupancy.
    #: A float for one Rmax or an array in fit table order for multiple
    #: Rmax values. None before fitting and for all other models.
    C50_surface = None
    _fit_output_attributes = KineticsFitterGeneral._fit_output_attributes + (
        'C50', 'C50_surface', 'dissociation_fit_indices', '_submission_id',
    )

    def __init__(self,time_assoc_lst,association_signal_lst,lig_conc_lst,
                 time_diss_lst=None,dissociation_signal_lst=None,
                 smax_id=None,name_lst=None,is_single_cycle=False,trim_time=0,
                 dissociation_baselines=None, cycle_id=None, initial_state_traces=(),
                 cycle_transitions=None, phase_switches=None, association_delays=None,
                 cycle_baselines=None):
        """
        Initialize the KineticsFitter class.
        
        Parameters
        ----------
        time_assoc_lst : list
            List of time points for the association signals, one per replicate.
        association_signal_lst : list
            List of association signals, one per replicate.
        lig_conc_lst : list
            List of ligand concentrations, one per replicate.
        time_diss_lst : list, optional
            List of time points for the dissociation signals, one per replicate.
        dissociation_signal_lst : list, optional
            List of dissociation signals, one per replicate.
        smax_id : list, optional
            List containing the Smax IDs (maximum amplitude identifiers).
        name_lst : list, optional
            Experiment names. Steady-state tables use one label per Smax group
            in first-seen order. Per-trace names are accepted when they agree
            within each group. Otherwise the first name labels the panel.
        is_single_cycle : bool, optional
            Whether the experiment is a single cycle kinetics experiment, default is False.
        trim_time : float, optional
            Time, in seconds from the first point of each association and each
            dissociation, left out of the kinetic fits, their errors and
            confidence intervals. Trimming does not move the modeled phase
            boundaries. Default is 0
            (every point is fitted).
        dissociation_baselines : list, optional
            A (reference response, recorded) pair for each dissociation with a
            baseline reference. Use None for intermediate single-cycle phases or
            unavailable references. Recorded baselines can block kinetics and
            provisional references can warn.
        cycle_id : sequence, optional
            One ID per association and dissociation pair, with each cycle in a
            consecutive block in injection order. Separate cycles can share an
            Smax ID. None marks an independent injection. Omitting the entire
            sequence preserves the historical timing rules.
        initial_state_traces : sequence of int, optional
            Zero-based indices whose preceding injections were excluded.
            For 1:1 fits, each listed trace adds one fitted occupancy
            fraction after the capacities. RSS profiles refit these fractions
            together with the other free parameters.
        cycle_transitions : sequence, optional
            Each entry is None or the (dissociation tail, association head)
            in seconds at a recorded transition from the preceding injection.
        phase_switches : sequence, optional
            One entry per trace. Each is None or a pair in seconds containing the
            recorded association-to-dissociation switch measured from the first
            association sample, and the delay from that switch to the first
            dissociation sample. None retains sample-based phase timing.
            Both times must be finite and nonnegative. The switch cannot
            precede the last measured association point.
        association_delays : sequence, optional
            Seconds from each known empty start to the first association
            reading. Use zero for linked injections or fitted initial states.
        cycle_baselines : sequence, optional
            One (response, recorded) pair or None per injection. Stores the
            original cycle baseline for SCK nRMSE in both phases after selections.
            Only dissociation_baselines controls the pre-fit below-baseline check.
        """
        # This function contains AI-generated changes (PR #15).
        # Edited with AI assistance: trim_time.

        validate_trim_time(trim_time)

        super().__init__()

        self.names            = name_lst
        self.assoc_lst        = association_signal_lst
        self.disso_lst        = dissociation_signal_lst
        self.lig_conc_lst     = lig_conc_lst
        self.time_assoc_lst   = time_assoc_lst
        self.time_disso_lst   = time_diss_lst
        self.cycle_id = tuple(cycle_id) if cycle_id is not None else None
        # Keep parameter labels in the same trace order as the state block.
        self.initial_state_traces = tuple(sorted(set(initial_state_traces)))
        self.cycle_transitions = tuple(cycle_transitions) if cycle_transitions is not None else None
        self.phase_switches = tuple(phase_switches) if phase_switches is not None else None
        if self.phase_switches is not None:
            _association_switch_gaps(time_assoc_lst, self.phase_switches)
        if association_delays is not None:
            self.association_delays = tuple(association_delays)
            _sck_sampling_gaps(self.cycle_transitions, len(time_assoc_lst), self.association_delays)
            if any(self.association_delays[i] for i in self.initial_state_traces):
                raise ValueError("An estimated starting occupancy is defined at the first reading.")
        if self.cycle_id is not None and len(self.cycle_id) != len(time_assoc_lst):
            raise ValueError("cycle_id must have one entry per association trace.")
        self.is_single_cycle = (
            is_single_cycle or (self.cycle_id is not None and any(
                identity is not None for identity in self.cycle_id))
        )
        self.trim_time        = trim_time
        self.dissociation_baselines = dissociation_baselines
        if cycle_baselines is not None and len(cycle_baselines) != len(time_assoc_lst):
            raise ValueError("cycle_baselines must have one entry per association trace.")
        self.cycle_baselines = cycle_baselines

        self.lig_conc_lst_per_id = None  # Ligand concentrations per Smax ID
        self.smax_guesses_unq    = None  # Smax guesses per association signal
        self.smax_guesses_shared = None  # Smax guesses per Smax ID

        self.Kd_ss = None

        # If smax_id is None, set it to a list of zeros
        if smax_id is None:
            smax_id = [0 for _ in range(len(association_signal_lst))]

        # Renumber groups in first-seen order without changing trace membership.
        group_map = {group: i for i, group in enumerate(dict.fromkeys(smax_id))}
        self.smax_id = [group_map[group] for group in smax_id]

        self.signal_assoc_fit = None
        self.signal_disso_fit = None
        self.signal_ss_fit    = None

        self._manual_smax_factor = False
        self._set_default_smax_factor()

    def _finalize_fit(self):
        super()._finalize_fit()
        self.C50 = None if self.fit_model == 'one_site_dissociation' else self.get_C50()

    def get_C50(self, name=None, *, midpoint='sites'):
        """Return the equilibrium half-occupancy concentration in µM.

        Parameters
        ----------
        name : str, optional
            Defaults to the active fit. A model name selects its latest saved
            result. To retrieve a particular configuration, pass the alias
            given to ``save_fit_result`` or read the ``C50`` column directly
            from ``compare_saved_fits()`` for the default value. Numbered row
            labels are for display only. The active fit stays unchanged.
        midpoint : {'sites', 'proteins'}, optional
            'sites' counts individual occupied sites and gives the stored
            ``C50``. For immobilized proteins with two sites, 'proteins'
            gives the concentration at which half the proteins have at
            least one occupied site. Both settings give the same result
            for other models.

        Returns
        -------
        float
            Free analyte concentration at the chosen midpoint. With negligible
            depletion this approximates the total concentration to add.
            Bivalent analytes give ``Kd1 / 2`` for the first binding event
            without surface avidity. Use ``C50_surface`` for the midpoint including
            second-arm binding. Heterogeneous ligands assume equal response
            per occupied site. See :doc:`/c50` for examples and assumptions.

        Raises
        ------
        ValueError
            If the active fit is missing, stale or dissociation-only, or the midpoint
            is invalid.
        KeyError
            If the requested saved fit does not exist.
        """
        if midpoint not in ('sites', 'proteins'):
            raise ValueError("midpoint must be 'sites' or 'proteins'.")
        if name is None:
            if not self._fit_in_progress:
                self.validate_fit_result()
            state = vars(self)
        else:
            state = self._select_fit_result(name, {})
            self._validate_fit_data(state)

        model = state['fit_model']
        params = state['params']
        if model == 'one_site_dissociation':
            raise ValueError('A dissociation-only fit cannot determine C50.')
        if model in ('steady_state_one_site', 'one_site_association',
                     'one_site_association_and_dissociation', 'one_site_mass_transport'):
            return float(params[0])
        if model in ('one_site_if_assoc_and_disso', 'one_site_if_variable_signal'):
            kon, koff, kc, krev = params[:4]
            return float((koff / kon) * krev / (kc + krev))
        if model == 'bivalent_analyte_association_and_dissociation':
            # Either arm can bind first, giving an association rate of 2 * k_on1.
            return float(params[0] / 2)
        if model in ('steady_state_two_site_heterogeneous_ligand',
                     'two_site_heterogeneous_ligand_association_and_dissociation'):
            if model.startswith('steady_state'):
                kd1, kd2, fraction = params[:3]
            else:
                kd1, _, kd2, _, fraction = params[:5]
            # Solve C² + 2 b C - Kd1 Kd2 = 0 without subtracting close numbers.
            b = (fraction - 0.5) * (kd2 - kd1)
            root = np.sqrt(b * b + kd1 * kd2)
            return float(kd1 * kd2 / (root + b) if b > 0 else root - b)
        if model in ('steady_state_two_site', 'steady_state_two_site_cooperative',
                     'two_site_association_and_dissociation', 'two_site_cooperative'):
            kd = params[0]
            sigma = 1.0
            if state['fit_settings']['fit_sigma']:
                sigma = params[1] if model.startswith('steady_state') else params[2]
            # With r = C/Kd, half the sites requires sigma*r² = 1.
            # Half the proteins requires 2*r + sigma*r² = 1.
            if midpoint == 'proteins':
                return float(kd / (1 + np.sqrt(1 + sigma)))
            return float(kd / np.sqrt(sigma))
        raise ValueError(f'Cannot determine C50 for {model!r}.')

    @property
    def Smax_upper_bound_factor(self):
        """Multiplier for the Smax upper bound, including explicit overrides."""
        return self.__dict__.get('Smax_upper_bound_factor', 1e2)

    @Smax_upper_bound_factor.setter
    def Smax_upper_bound_factor(self, value):
        # An explicit factor of 100 must remain distinct from the default 100.
        self.__dict__['Smax_upper_bound_factor'] = value
        self._manual_smax_factor = True

    def _set_default_smax_factor(self, factor=1e2):
        """Keep manual limits through automatic initialization and refits."""
        if not getattr(self, '_manual_smax_factor', False):
            self.__dict__['Smax_upper_bound_factor'] = factor

    @property
    def Kd_ss(self):
        """Steady-state Kd in µM, or a user-supplied kinetic starting value."""
        # Keep the public key used by existing fit snapshots and their restoration.
        return self.__dict__.get('Kd_ss')

    @Kd_ss.setter
    def Kd_ss(self, value):
        self.__dict__['Kd_ss'] = value
        self._kd_ss_at_bound = False

    def _set_fitted_kd_ss(self, value, lower, upper):
        """Remember the final Kd bounds check even for a temporary steady-state fit."""
        self.Kd_ss = value
        # Use the default steady-state tolerance independently of post-fit reporting settings.
        self._kd_ss_at_bound = bool(np.isclose(
            value, (lower, upper), rtol=_DEFAULT_POSTFIT_QC.bounds_relative_tolerance, atol=0,
        ).any())

    def _fit_masks(self, time_assoc_lst, time_disso_lst, *, omitted=None, signals=None):
        """Mask missing observations and trimmed points on each original phase clock."""
        if signals is None:
            signals = self.assoc_lst, self.disso_lst
            if omitted is not None:
                signals = tuple(remove_at(group, omitted) for group in signals)
        return {
            'assoc_mask_lst': observation_masks(time_assoc_lst, signals[0], self.trim_time),
            'disso_mask_lst': observation_masks(time_disso_lst, signals[1], self.trim_time),
        }

    def _kinetic_state_flags(self, association_only):
        """Resolve known empty starts and actual carryover links before filtering."""
        times, cycles, transitions = self.time_disso_lst, self.cycle_id, self.cycle_transitions
        estimated = set(self.initial_state_traces)
        if association_only:
            # Use the solver's timing policy, including any untimed starts
            # estimated independently from the association measurements.
            options = self._association_fit_options(self.time_assoc_lst, times)
            times = options.get('disso_time_lst')
            cycles = options.get('cycle_id')
            transitions = options.get('cycle_transitions')
            estimated.update(options.get('guess_s0_at', ()))
        if times is None or not any(t is not None and len(t) for t in times):
            empty = np.ones(len(self.time_assoc_lst), dtype=bool)
            chained = np.zeros_like(empty)
        else:
            empty, chained = association_state_flags(
                self.time_assoc_lst, times, cycles, cycle_transitions=transitions)
        for i in estimated:
            empty[i] = chained[i] = False
        return empty, chained

    def _initial_state_options(self, omitted, restart):
        """Remap selected starting states and add any trace affected by LOO."""
        traces = set(self.initial_state_traces)
        if omitted is not None:
            traces = {trace - (trace > omitted) for trace in traces if trace != omitted}
            if restart:
                traces.add(omitted)
        return {'fit_initial_state_at': tuple(sorted(traces))} if traces else {}

    def _cycle_fit_options(self, omitted):
        """Return cycle IDs and transitions, breaking carryover after an omitted trace."""
        if self.cycle_id is None:
            return {}
        if omitted is None:
            options = {'cycle_id': self.cycle_id}
            if self.cycle_transitions is not None:
                options['cycle_transitions'] = self.cycle_transitions
            return options

        cycles = tuple(self.cycle_id)
        options = {'cycle_id': cycles[:omitted] + cycles[omitted + 1:]}
        if self.cycle_transitions is not None:
            transitions = list(self.cycle_transitions)
            del transitions[omitted]
            if omitted < len(transitions):
                # The next trace can no longer use the omitted dissociation.
                transitions[omitted] = None
            options['cycle_transitions'] = tuple(transitions)
        return options

    def _phase_switch_options(self, omitted):
        """Keep recorded switches and delays aligned with retained injections."""
        options = {}
        for name in ('phase_switches', 'association_delays'):
            values = getattr(self, name)
            if values is not None:
                options[name] = values if omitted is None else values[:omitted] + values[omitted + 1:]
        return options

    def _grid_search_data(self):
        """Subsample long traces while preserving both endpoints of each phase."""
        def indices(time):
            """Select grid-search sample indices while retaining the last measured point."""
            finite = np.flatnonzero(np.isfinite(time))
            if not finite.size:
                raise ValueError("No finite timestamps in phase.")
            selected = subset_data(finite)
            selected[-1:] = finite[-1]
            return selected

        assoc = [indices(t) for t in self.time_assoc_lst]
        disso = [indices(t) for t in self.time_disso_lst]
        return (
            [np.asarray(t)[idx] for t, idx in zip(self.time_assoc_lst, assoc)],
            [np.asarray(t)[idx] for t, idx in zip(self.time_disso_lst, disso)],
            [np.asarray(y)[idx] for y, idx in zip(self.assoc_lst, assoc)],
            [np.asarray(y)[idx] for y, idx in zip(self.disso_lst, disso)],
        )

    def _joint_fit_options(self, time_assoc_lst, time_disso_lst, omitted=None, *,
                           restart=False, signals=None):
        """Return the point masks, cycle IDs and starting-state setup for a joint refit."""
        options = self._fit_masks(time_assoc_lst, time_disso_lst, omitted=omitted, signals=signals)
        options.update(self._cycle_fit_options(omitted))
        options.update(self._initial_state_options(omitted, restart))
        options.update(self._phase_switch_options(omitted))
        return options

    @staticmethod
    def _aligned_wash_values(values, count):
        """Keep one entry per injection, including missing or trailing washes."""
        if values is None:
            values = ()
        if len(values) > count:
            raise ValueError("More dissociation traces than association traces.")
        return [np.asarray(values[i]) if i < len(values) and values[i] is not None
                else np.empty(0) for i in range(count)]

    def _dissociation_observations(self, *, require_complete=False):
        """Pair wash samples by original injection index without modifying raw inputs."""
        times = self._aligned_wash_values(self.time_disso_lst, len(self.time_assoc_lst))
        signals = self._aligned_wash_values(self.disso_lst, len(self.time_assoc_lst))
        for i, (time, signal) in enumerate(zip(times, signals)):
            if not time.size or not signal.size:
                if require_complete:
                    raise _UnidentifiableAssociation(
                        f"Joint fitting requires dissociation times and responses for trace {i + 1}. "
                        "Choose association-only or dissociation-only fitting instead.")
                times[i] = signals[i] = np.empty(0)
            elif time.ndim != 1 or time.shape != signal.shape:
                raise ValueError(f"Unmatched dissociation times and responses for trace {i + 1}.")
        return signals, times

    def _uses_association_timing(self):
        """Use the wash timeline for SCK and respect explicit independent injections."""
        return ((self.is_single_cycle or self.cycle_id is not None)
                and self.time_disso_lst is not None
                and any(t is not None and len(t) for t in self.time_disso_lst))

    def _association_fit_options(self, time_assoc_lst, time_disso_lst, omitted=None, *, restart=False):
        """Keep the dissociation timeline when scoring only association points."""
        options = {'mask_lst': trim_masks(time_assoc_lst, self.trim_time)}
        if self._uses_association_timing():
            options['disso_time_lst'] = self._aligned_wash_values(time_disso_lst, len(time_assoc_lst))
            options.update(self._cycle_fit_options(omitted))
            options.update(self._initial_state_options(omitted, restart))
        elif self.initial_state_traces or (self.is_single_cycle and self.cycle_id is not None):
            # Without a wash clock we can estimate the start from the retained
            # association, but cannot propagate the previous response. Determine
            # which starts need estimates before dropping an injection for LOO.
            traces = set(self.initial_state_traces)
            if self.is_single_cycle:
                empty, _ = association_state_flags(
                    self.time_assoc_lst, [()] * len(self.time_assoc_lst), self.cycle_id)
                traces.update(np.flatnonzero(~empty))
            if omitted is not None:
                traces = {i - (i > omitted) for i in traces if i != omitted}
            options.update(disso_time_lst=[()] * len(time_assoc_lst),
                           cycle_id=(None,) * len(time_assoc_lst),
                           guess_s0_at=tuple(sorted(traces)))
        options.update(self._phase_switch_options(omitted))
        return options

    @staticmethod
    def _include_initial_state_bounds(fit, initial, low, high):
        """Keep the fitted state block available to subsequent refits and RSS profiles."""
        if len(fit) == len(initial):
            return initial, low, high
        return _append_initial_state_parameters(initial, low, high, *fit[len(initial):])

    def _grid_rss(self, assoc_lst, fit_assoc_lst, time_assoc_lst,
                  disso_lst, fit_disso_lst, time_disso_lst):
        """Residual sum of squares over the points to fit (see trim_time)."""
        # This function is AI generated.
        masks = self._fit_masks(time_assoc_lst, time_disso_lst, signals=(assoc_lst, disso_lst))
        rss = 0.0
        for signals, fits, mask_lst in [(assoc_lst, fit_assoc_lst, masks['assoc_mask_lst']),
                                        (disso_lst, fit_disso_lst, masks['disso_mask_lst'])]:
            if mask_lst is None:
                mask_lst = [slice(None)] * len(signals)
            for y, fit_y, mask in zip(signals, fits, mask_lst):
                rss += np.sum((np.asarray(y)[mask] - np.asarray(fit_y)[mask]) ** 2)
        return rss

    def get_dissociated_fractions(self, npoints=5):
        """
        Fraction of the signal each curve loses during its dissociation step.

        The fraction is (start - end) / start, where start and end are the medians
        of the first and last fitted points, so that a single noisy point does not
        decide it. The first trim_time seconds of the step are not fitted, so they
        are ignored here too. An active dissociation-only fit also applies its
        time limit.

        Parameters
        ----------
        npoints : int, optional
            Number of points in each median. Default is 5. Steps with fewer than
            2 * npoints points use half of their points.

        Returns
        -------
        pandas.DataFrame
            One row per curve, empty without dissociation data, with the columns:

            - Curve: number of the curve, from 1.
            - Concentration [µM]: analyte concentration of the curve.
            - Start signal: median of the first fitted points.
            - End signal: median of the last fitted points.
            - Dissociated fraction: fraction of the start signal lost. NaN if the
              step has fewer than 2 points or its start signal is not positive.
        """
        # A dissociation-only fit can supply a saved, time-limited window.
        if self.active_fit_result is not None and self.fit_model == 'one_site_dissociation':
            self.validate_fit_result()
        signals = getattr(self, 'disso_lst_subset', self.disso_lst)
        times = getattr(self, 'time_disso_lst_subset', self.time_disso_lst)

        rows = []
        doses = self.lig_conc_lst if signals is not None and len(signals) else ()
        for i, conc in enumerate(doses):
            time, y = _kinetic_phase_arrays(times, signals, i)
            y = y[observed_mask(time, y, self.trim_time)]
            n = min(npoints, len(y) // 2)
            start, end = (np.median(y[:n]), np.median(y[-n:])) if n > 0 else (np.nan, np.nan)
            rows.append((len(rows) + 1, conc, start, end, (start - end) / start if start > 0 else np.nan))

        return pd.DataFrame(rows, columns=['Curve', 'Concentration [µM]', 'Start signal',
                                           'End signal', 'Dissociated fraction'])

    def _refresh_seed_inputs(self):
        """Discard guesses from a different dataset, including edits made in place."""
        fingerprint = surface_seed_fingerprint(self)
        if getattr(self, '_seed_fingerprint', fingerprint) != fingerprint:
            self.smax_guesses_unq = self.smax_guesses_shared = None
            self.signal_ss = self.lig_conc_lst_per_id = None
            # Keep explicit user settings independent of the fitted defaults.
            seed = getattr(self, '_steady_state_seed', None)
            if seed is not None:
                kd, factor = seed
                if self.Kd_ss == kd:
                    self.Kd_ss = None
                if self.Smax_upper_bound_factor == factor:
                    self._set_default_smax_factor()
                self._steady_state_seed = None
        self._seed_fingerprint = fingerprint

    def _clear_active_fit_state(self):
        """Refresh initialization before any nested kinetic model selects its seed."""
        super()._clear_active_fit_state()
        self._refresh_seed_inputs()

    def _record_steady_state_seed(self):
        """Remember which starting values came from fitting the steady-state data."""
        self._set_default_smax_factor(get_smax_upper_bound_factor(self.Kd_ss))
        self._steady_state_seed = (self.Kd_ss, self.Smax_upper_bound_factor)

    def get_steady_state(self):

        """
        Calculate the steady state signal and group it by Smax ID.
        
        This function calculates the steady state signal for each association curve
        and groups the signals by Smax ID. It also calculates the Smax guesses
        for each association signal.
        
        Returns
        -------
        None
            Updates the following instance attributes:
            - signal_ss: List of steady state signals grouped by Smax ID
            - lig_conc_lst_per_id: List of ligand concentrations grouped by Smax ID
            - smax_guesses_unq: Smax guesses for each association signal
            - smax_guesses_shared: Smax guesses for each Smax ID
        """

        # During a fit the public entry point has already checked the full
        # dataset, before any temporary steady-state curve exclusions.
        if not self._fit_in_progress:
            self._refresh_seed_inputs()
        signals_steady_state = []
        for time, signal in zip(self.time_assoc_lst, self.assoc_lst, strict=True):
            _, observed = observed_pairs(time, signal)
            signals_steady_state.append(np.median(observed[-10:]) if observed.size else np.nan)

        # Create a new list, that will contain one element per Smax ID
        # each element will be a list of steady-state signals

        self.signal_ss            = [] # convert to list of lists, one list per unique smax id
        self.lig_conc_lst_per_id  = [] # convert to list of lists, one list per unique smax id

        # Obtain the smax guesses, the maximum signal
        smax_guesses_unq = []

        for i,smax_id in enumerate(np.unique(self.smax_id)):

            idx = np.where(self.smax_id == smax_id)[0]

            self.signal_ss.append([signals_steady_state[i] for i in idx])
            self.lig_conc_lst_per_id.append([self.lig_conc_lst[i] for i in idx])

            smax_guesses_unq.append(_group_smax_guess(self.signal_ss[i]))

        self.smax_guesses_unq    = smax_guesses_unq
        self.smax_guesses_shared = [smax_guesses_unq[group] for group in self.smax_id]

        return None

    def _steady_state_names(self, n_groups):
        """Return one result label per Smax group, falling back to the panel name."""
        if self.names is None or len(self.names) == 0:
            return [f"group_{i}" for i in range(n_groups)]
        if len(self.names) == n_groups:
            return self.names
        if len(self.names) == len(self.smax_id):
            labels = {}
            for group, name in zip(self.smax_id, self.names, strict=True):
                if labels.setdefault(group, name) != name:
                    break
            else:
                return [labels[group] for group in range(n_groups)]
        return [self.names[0]] * n_groups

    @staticmethod
    def _group_labels(names, n_groups):
        """
        Labels for parameters fitted once per group, numbered from 1.

        Parameters
        ----------
        names : str or tuple of str
            Parameter name, or several names fitted together for each group
            (for example ('Rmax_PL', 'Rmax_LPL')).
        n_groups : int
            Number of groups.

        Returns
        -------
        list of str
            For example ['Smax 1', 'Smax 2'], or
            ['Rmax_PL 1', 'Rmax_LPL 1', 'Rmax_PL 2', 'Rmax_LPL 2'].
        """
        # This function is AI generated and reviewed by a human (PR #19).
        names = (names,) if isinstance(names, str) else tuple(names)
        return [f"{name} {i + 1}" for i in range(n_groups) for name in names]

    def _trace_labels(self, names):
        """
        Labels for parameters fitted once per trace, named by the trace's
        analyte concentration.

        Parameters
        ----------
        names : str or tuple of str
            Parameter name, or several names fitted together for each trace.

        Returns
        -------
        list of str
            For example ['Smax (0.2 µM)', 'Smax (0.441 µM)']. Traces with the
            same concentration are numbered, for example 'Smax (1 µM, 2)'.
        """
        # This function is AI generated and reviewed by a human (PR #19).
        names = (names,) if isinstance(names, str) else tuple(names)
        concs = [f"{c:.3g} µM" for c in self.lig_conc_lst]
        totals = {c: concs.count(c) for c in concs}
        seen = {}
        tags = []
        for c in concs:
            seen[c] = seen.get(c, 0) + 1
            tags.append(f"{c}, {seen[c]}" if totals[c] > 1 else c)
        return [f"{name} ({tag})" for tag in tags for name in names]

    def _amplitude_labels(self, names, shared_smax):
        """
        Labels for the signal amplitudes of a kinetics fit: numbered per
        group when they are shared, otherwise named by trace concentration.
        """
        # This function is AI generated and reviewed by a human (PR #19).
        if shared_smax:
            return self._group_labels(names, len(np.unique(self.smax_id)))
        return self._trace_labels(names)

    def _add_concentrations(self, per_trace):
        """
        Add the analyte concentration of each trace as the first column of
        the kinetics tables, when the tables have one row per trace.

        Parameters
        ----------
        per_trace : bool
            Whether the rows of fit_params_kinetics are one per trace (for
            example when Smax is fitted for each trace).
        """
        # This function is AI generated and reviewed by a human (PR #19).
        if not per_trace:
            return None
        for name in ('fit_params_kinetics', 'fit_params_kinetics_error'):
            df = getattr(self, name)
            if df is not None and len(df) == len(self.lig_conc_lst) and 'Concentration [µM]' not in df:
                df.insert(0, 'Concentration [µM]', list(self.lig_conc_lst))
        return None

    def _store_correlation(self, cov, labels, kind='kinetics'):
        """
        Store the correlation matrix of the fitted parameters.

        Parameters
        ----------
        cov : np.ndarray
            Covariance matrix from the fit.
        labels : list of str
            Parameter names, in the order of the fitted parameter vector.
        kind : str, optional
            'kinetics' (default) or 'ss' for steady state.

        Returns
        -------
        None
            Sets fit_params_kinetics_correlation or fit_params_ss_correlation.
        """
        # This function is AI generated and reviewed by a human (PR #19).
        if kind == 'kinetics' and len(self.initial_state_traces) and len(labels) < len(cov):
            width = (len(cov) - len(labels)) // len(self.initial_state_traces)
            labels += [f'Initial state {state + 1} (curve {trace + 1})'
                       for trace in self.initial_state_traces for state in range(width)]
        corr = correlation_from_covariance(cov, labels)
        if kind == 'ss':
            self.fit_params_ss_correlation = corr
        else:
            self.fit_params_kinetics_correlation = corr
        return None

    @store_fit_result('steady_state_one_site')
    @without_excluded_curves
    def fit_steady_state_one_site(self):

        """Fit the steady state signal to a one-site binding model.

        This function fits the steady state signal to a one-site binding model
        to estimate the equilibrium dissociation constant (Kd) and maximum signal (Smax).
        At least one Smax group must retain two distinct positive doses.
        It also calculates the 95% confidence interval for Kd. An endpoint
        is NaN if the Kd bound or a persistent Smax bound prevents the crossing.

        Returns
        -------
        None
            Updates the following instance attributes:
            - params: The fitted parameters [Kd, Smax1, Smax2, ...]
            - signal_ss_fit: The fitted steady state signals
            - fit_params_ss: DataFrame with fitted parameters and the
          ``Kd_min95`` and ``Kd_max95`` columns.
            - Kd_ss: The equilibrium dissociation constant(s)
            - Smax_upper_bound_factor: Factor to determine the upper bound for Smax
        """
        # This function contains AI-generated changes (PR #19).

        self.clear_fittings()

        self.get_steady_state()

        Kd_init, kd_min, kd_max = _steady_state_kd_range(self.lig_conc_lst_per_id[0])
        p0      = [Kd_init] + [np.max(signal) for signal in self.signal_ss]


        low_bounds  = [kd_min]  
        high_bounds = [kd_max]  

        fit_fx = fit_steady_state_one_site

        # Find the upper bound for the Kd
        upper_bound = 1e3 if Kd_init >= 1 else 1e2

        low_bounds  = low_bounds  + [x*0.5          for x in p0[1:]]
        high_bounds = high_bounds + [x*upper_bound  for x in p0[1:]]

        fit, cov, fit_vals = fit_fx(
            self.signal_ss,self.lig_conc_lst_per_id,
            p0,low_bounds,high_bounds)

        # Prepare the arguments for re-fitting fit_steady_state_one_site
        kwargs = {
            "signal_lst": self.signal_ss,
            "ligand_lst": self.lig_conc_lst_per_id
        }

        fit, cov, fit_vals, low_bounds, high_bounds = re_fit(
            fit=fit,
            cov=cov,
            fit_vals=fit_vals,
            fit_fx=fit_fx,
            low_bounds=low_bounds,
            high_bounds= high_bounds,
            times=3,
            **kwargs)

        self._set_fitted_kd_ss(fit[0], low_bounds[0], high_bounds[0])
        Smax         = fit[1:]

        self.params      = fit
        self.p0          = p0
        self._store_correlation(cov, ['Kd [µM]'] + self._group_labels('Smax', len(fit) - 1), kind='ss')
        self.low_bounds  = low_bounds
        self.high_bounds = high_bounds

        self.signal_ss_fit = fit_vals

        diagnostics = {}
        minKd, maxKd = steady_state_one_site_asymmetric_ci95(
            self.Kd_ss, self.signal_ss, self.lig_conc_lst_per_id, fit[1:],
            low_bounds[1:], high_bounds[1:],
            kd_bounds=(low_bounds[0], high_bounds[0]), diagnostics=diagnostics)
        self.df_fit_ci95_details = _ci95_details(diagnostics, {'Kd_min95': minKd, 'Kd_max95': maxKd})

        # Create a dataframe with the fitted parameters
        df_fit = pd.DataFrame({'Kd [µM]': self.Kd_ss,
                               'Kd_min95': minKd,
                               'Kd_max95': maxKd,
                               'Smax': Smax,
                               'Name': self._steady_state_names(len(Smax))})

        self.fit_params_ss = df_fit

        self._record_steady_state_seed()

        self.fit_params_ss = df_fit

        # Fit the steady state signal
        return None

    def fit_steady_state(self, model='one_site', fit_sigma=False):

        """
        Backward-compatible steady-state fitting entry point.

        Parameters
        ----------
        model : str, optional
            Steady-state model to use. Options: 'one_site', 'two_site',
            'two_site_heterogeneous_ligand'.
            Default is 'one_site'.
        fit_sigma : bool, optional
            Only used for model='two_site'. If True, fit cooperativity.

        Returns
        -------
        None
        """
        if model == 'one_site':
            return self.fit_steady_state_one_site()

        if model == 'two_site':
            return self.fit_steady_state_two_site(fit_sigma=fit_sigma)

        if model == 'two_site_heterogeneous_ligand':
            return self.fit_steady_state_two_site_heterogeneous_ligand()

        raise ValueError("Unknown steady-state model: " + model)

    @store_fit_result('steady_state_two_site_heterogeneous_ligand')
    @without_excluded_curves
    def fit_steady_state_two_site_heterogeneous_ligand(self):
        """Fit the steady-state signal to a 2:1 heterogeneous ligand model.

        The model is the weighted sum of two independent 1:1 interactions.
        Kd1, Kd2, and fraction_site1 are shared across all Smax groups; each
        group has its own total Rmax. The fit and all RSS refits enforce
        Kd1 <= Kd2, so fraction_site1 refers to the higher-affinity site.
        The fit requires three independent within-group dose comparisons.
        Profile-RSS 95% confidence limits for Kd1, Kd2, and fraction_site1
        use their final fit bounds. Constrained refits keep the lowest RSS
        across starting points and each endpoint must reach the RSS threshold.

        Returns
        -------
        None
            Updates fitted signals and parameter bounds. The ``fit_params_ss``
            table gives each profiled parameter a ``_min95`` and ``_max95``
            column. Unresolved endpoints are NaN.
        """
        # This function contains AI-generated changes (PR #19).

        self.clear_fittings()

        self.get_steady_state()

        # Shared affinities need a dose scale independent of Smax group order.
        # Keep blanks in the fit, but do not use them to seed log parameters.
        _check_steady_state_doses(self.lig_conc_lst_per_id, amplitudes=1, shared=3)
        Kd_init, kd_min, kd_max = _steady_state_kd_range(self.lig_conc_lst)
        kd_mid = Kd_init

        Kd1_init = max(kd_min * 10, Kd_init / 10)
        Kd2_init = min(kd_max / 10, Kd_init * 10)

        p0 = [Kd1_init, Kd2_init, 0.5]
        low_bounds = [kd_min, kd_mid, 1e-6]
        high_bounds = [kd_mid, kd_max, 1.0]

        upper_bound = 1e3 if Kd_init >= 1 else 1e2
        for signal in self.signal_ss:
            ymax = np.max(signal)
            p0.append(ymax)
            low_bounds.append(max(ymax * 0.2, 1e-12))
            high_bounds.append(max(ymax * upper_bound, 1e-12))

        fit_model = partial(fit_steady_state_two_site_heterogeneous_ligand, order_kd=True)
        fit, cov, fit_vals = fit_model(
            self.signal_ss,
            self.lig_conc_lst_per_id,
            p0,
            low_bounds,
            high_bounds,
        )

        kwargs = {
            "signal_lst": self.signal_ss,
            "ligand_lst": self.lig_conc_lst_per_id,
        }

        fit, cov, fit_vals, low_bounds, high_bounds = re_fit(
            fit=fit,
            cov=cov,
            fit_vals=fit_vals,
            fit_fx=fit_model,
            low_bounds=low_bounds,
            high_bounds=high_bounds,
            times=3,
            high_limits=[np.inf, np.inf, 1.0] + [np.inf] * len(self.signal_ss),
            **kwargs,
        )

        self.Kd1_ss = fit[0]
        self.Kd2_ss = fit[1]
        self.fraction_site1_ss = fit[2]
        self.Kd_ss = np.sqrt(self.Kd1_ss * self.Kd2_ss)
        Rmax = fit[3:]

        self.params = fit
        self.p0 = p0
        self._store_correlation(
            cov, ['Kd1 [µM]', 'Kd2 [µM]', 'fraction_site1'] + self._group_labels('Rmax', len(fit) - 3), kind='ss')
        self.low_bounds = low_bounds
        self.high_bounds = high_bounds
        self.signal_ss_fit = fit_vals

        n_groups = len(Rmax)
        names = self._steady_state_names(n_groups)

        def profile_starts(name, value):
            """Seed both separated sites and a weak site beyond the measured doses."""
            yield p0
            if name == 'fraction_site1':
                # If site 2 barely binds, site 1 accounts for nearly all the
                # observed signal, so total capacity scales as 1 / fraction.
                yield [Kd_init, kd_max, value, *(np.asarray(p0[3:]) / value)]

        diagnostics = {}
        intervals = _steady_state_asymmetric_ci95(
            fit_model, self.signal_ss, self.lig_conc_lst_per_id,
            fit, low_bounds, high_bounds, ('Kd1', 'Kd2', 'fraction_site1'), amplitude_start=3,
            profile_starts=profile_starts,
            high_limits=[np.inf, np.inf, 1.0] + [np.inf] * n_groups, diagnostics=diagnostics,
        )
        self.df_fit_ci95_details = _ci95_details(diagnostics, intervals)
        self.fit_params_ss = pd.DataFrame(
            {
                'Kd1 [µM]': [self.Kd1_ss] * n_groups,
                'Kd2 [µM]': [self.Kd2_ss] * n_groups,
                'fraction_site1': [self.fraction_site1_ss] * n_groups,
                'Rmax': Rmax,
                'Name': names,
                **intervals,
            }
        )
        self._record_steady_state_seed()

        return None

    @store_fit_result('steady_state_two_site', fit_sigma='steady_state_two_site_cooperative')
    @without_excluded_curves
    def fit_steady_state_two_site(self, fit_sigma=False):

        """Fit the steady state signal to a two-site binding model.

        This function fits the steady state signal to a two-site binding model
        to estimate the intrinsic equilibrium dissociation constant (Kd), plus
        two response amplitudes per Smax group. ``Rmax_PL`` is the amplitude of
        the singly bound state and ``Rmax_LPL`` is that of the doubly bound state.

        Optionally, a shared cooperativity factor (sigma) can be fitted.
        Each group must retain at least two distinct positive doses, with at
        least one extra dose across groups for Kd and one more for fitted sigma.
        Profile-RSS 95% confidence limits are reported for Kd and fitted sigma.

        Parameters
        ----------
        fit_sigma : bool, optional
            If True, fit a shared cooperativity factor sigma. If False, use
            the non-cooperative two-site model.

        Returns
        -------
        None
            Stores the fitted parameters in ``params`` and the fitted signals in
            ``signal_ss_fit``. The ``fit_params_ss`` table includes ``Kd_min95``
            and ``Kd_max95``. With ``fit_sigma=True``, it also includes
            ``sigma_min95`` and ``sigma_max95``. Unresolved endpoints are NaN.
            For independent sites, if several distinct Kd regions meet the RSS
            threshold, the two reported limits span all detected regions. Values
            between regions may exceed the threshold. See ``95% CI regions``
            in ``df_fit_ci95_details`` for the supported ranges.

            The fitted Kd and sigma values are available in ``Kd_ss`` and
            ``sigma_ss``, respectively. ``Smax_upper_bound_factor`` records the
            factor used to determine the upper amplitude bounds.
        """
        # This function contains AI-generated changes (PR #19).

        self.clear_fittings()

        self.get_steady_state()

        Kd_init, kd_min, kd_max = _steady_state_kd_range(self.lig_conc_lst_per_id[0])

        # Per-group two-site amplitudes: [Rmax_PL_i, Rmax_LPL_i]
        p0_rmax = []
        for signal in self.signal_ss:
            ymax = np.max(signal)
            p0_rmax.extend([0.5 * ymax, 1.2 * ymax])

        p0 = [Kd_init]
        low_bounds = [kd_min]
        high_bounds = [kd_max]

        if fit_sigma:
            p0.append(1.0)
            low_bounds.append(1e-6)
            high_bounds.append(1e3)

        upper_bound = 1e3 if Kd_init >= 1 else 1e2
        for i, val in enumerate(p0_rmax):
            factor_low = 0.2 if i % 2 == 0 else 0.2
            low_bounds.append(val * factor_low)
            high_bounds.append(val * upper_bound)

        p0 += p0_rmax

        fit, cov, fit_vals = fit_steady_state_two_site(
            self.signal_ss,
            self.lig_conc_lst_per_id,
            p0,
            low_bounds,
            high_bounds,
            fit_sigma=fit_sigma,
        )

        kwargs = {
            "signal_lst": self.signal_ss,
            "ligand_lst": self.lig_conc_lst_per_id,
            "fit_sigma": fit_sigma,
        }

        fit, cov, fit_vals, low_bounds, high_bounds = re_fit(
            fit=fit,
            cov=cov,
            fit_vals=fit_vals,
            fit_fx=fit_steady_state_two_site,
            low_bounds=low_bounds,
            high_bounds=high_bounds,
            times=3,
            **kwargs,
        )

        self._set_fitted_kd_ss(fit[0], low_bounds[0], high_bounds[0])
        idx = 1
        if fit_sigma:
            self.sigma_ss = fit[1]
            idx = 2
        else:
            self.sigma_ss = None

        rmax_vals = fit[idx:]
        rmax_pl = rmax_vals[0::2]
        rmax_lpl = rmax_vals[1::2]

        self.params = fit
        self.p0 = p0
        self._store_correlation(
            cov, ['Kd [µM]'] + (['sigma'] if fit_sigma else []) + self._group_labels(('Rmax_PL', 'Rmax_LPL'), len(rmax_pl)),
            kind='ss')
        self.low_bounds = low_bounds
        self.high_bounds = high_bounds
        self.signal_ss_fit = fit_vals

        n_groups = len(rmax_pl)
        names = self._steady_state_names(n_groups)

        df_fit = pd.DataFrame(
            {
                'Kd [µM]': [self.Kd_ss] * n_groups,
                'Rmax_PL': rmax_pl,
                'Rmax_LPL': rmax_lpl,
                'Name': names,
            }
        )
        if fit_sigma:
            df_fit['sigma'] = [self.sigma_ss] * n_groups

        profile_names = ('Kd', 'sigma') if fit_sigma else ('Kd',)
        diagnostics = {}
        intervals = _steady_state_asymmetric_ci95(
            fit_steady_state_two_site, self.signal_ss, self.lig_conc_lst_per_id,
            fit, low_bounds, high_bounds, profile_names, amplitude_start=idx, fit_sigma=fit_sigma,
            diagnostics=diagnostics,
        )
        self.df_fit_ci95_details = _ci95_details(diagnostics, intervals)
        self.fit_params_ss = df_fit.assign(**intervals)
        self._record_steady_state_seed()

        return None

    def _steady_state_dose_error(self, excluded, amplitudes, shared):
        """Return the pre-fit block reason for the doses retained after exclusions."""
        doses = np.asarray(self.lig_conc_lst, dtype=float)
        groups = np.asarray(self.smax_id)
        retained = ~np.asarray(excluded, dtype=bool)
        concentrations = [doses[retained & (groups == group)] for group in np.unique(groups)]
        try:
            _check_steady_state_doses(concentrations, amplitudes, shared)
        except _UnidentifiableSteadyState as error:
            return str(error)
        return None

    def _seed_steady_state_kd(self):
        """Leave the kinetic initializer to use its dose median if Kd is undetermined."""
        try:
            self.fit_steady_state_one_site()
        except _UnidentifiableSteadyState:
            self.Kd_ss = None

    def estimate_steady_state_kd(self):
        """
        Estimate the starting Kd of the kinetic fits with a one-site steady-state fit.

        Use it for data that do not reach equilibrium. The estimate is not a result: the
        steady-state fit is neither kept as the active fit nor saved in fit_results.
        If the dose design cannot identify Kd, leave Kd_ss unset for the
        concentration-based kinetic initializer.

        Returns
        -------
        None
            Sets Kd_ss and Smax_upper_bound_factor. The active fit, if any, is saved and
            cleared.
        """
        self.clear_fittings()
        self._refresh_seed_inputs()
        self._fit_in_progress = True
        try:
            self._seed_steady_state_kd()
        finally:
            self._fit_in_progress = False
        self.clear_fittings()

    def get_k_off_initial_guess(self):
        """Return initial values and bounds for kinetic Kd and k_off.

        Changing the association signals, concentrations, Smax groups or
        cycle mode invalidates the previous data-derived starting values.
        For multi-cycle data, use a finite, positive Kd_ss unless the fitted
        Kd was within 1% of either final steady-state bound. A finite positive
        manual assignment always takes precedence over the bound check.
        Also skip fitted defaults if the steady-state window overlaps the kinetic trim.
        Otherwise the median finite, positive concentration is a kinetic
        starting guess. Estimate k_off from the usable retained dissociation
        points. Use 0.01 per second and broad bounds if no interior estimate
        improves on fitting a separate constant to each retained trace.

        Returns
        -------
        tuple
            Starting values, lower bounds and upper bounds for Kd and k_off.

        Raises
        ------
        ValueError
            If a concentration-based Kd guess is needed and no finite,
            positive concentration is available.
        """
        return self._kinetic_initial_values()[:3]

    def _kinetic_initial_values(self, *, late_wash_scales=None):
        """Return rate guesses, bounds and switch responses from one decay fit."""
        if not self._fit_in_progress:
            self._refresh_seed_inputs()
        positive = _positive_doses(self.lig_conc_lst)
        if self.is_single_cycle:
            if not positive.size:
                raise ValueError("Kinetic Kd initialization requires a finite, positive concentration.")
            self.Kd_ss = np.median(positive)
            seed = getattr(self, '_steady_state_seed', None)
            self._steady_state_seed = (self.Kd_ss, seed[1] if seed else None)

        kd_guess, _ = self._kinetic_steady_state_defaults()
        if self._kd_ss_at_bound:
            kd_guess = None
        if kd_guess is None or not (np.isfinite(kd_guess) and kd_guess > 0):
            if not positive.size:
                raise ValueError("Kinetic Kd initialization requires a finite, positive concentration.")
            kd_guess = float(np.median(positive))

        if self.smax_guesses_unq is None or self.smax_guesses_shared is None:
            self.get_steady_state()

        kd_lower, kd_upper = kd_guess / 7e2, kd_guess * 7e2
        koff_guess, starts = self._dissociation_seed(late_wash_scales=late_wash_scales)
        if koff_guess is None:
            koff_lower, koff_upper = _DISSOCIATION_RATE_BOUNDS
            koff_guess = 0.01
        else:
            koff_lower, koff_upper = koff_guess / 7e2, koff_guess * 7e2
        return [kd_guess, koff_guess], [kd_lower, koff_lower], [kd_upper, koff_upper], starts

    def _trimmed_seed_masks(self):
        """Return kinetic masks only when trimming affects a last-ten-point median."""
        masks = observation_masks(self.time_assoc_lst, self.assoc_lst, self.trim_time)
        if masks and any(not mask[-10:].all() for mask in masks):
            return masks
        return None

    def _kinetic_steady_state_defaults(self):
        """Keep manual settings but skip fitted defaults based on trimmed responses."""
        kd, factor = self.Kd_ss, self.Smax_upper_bound_factor
        seed = getattr(self, '_steady_state_seed', None)
        if seed is not None and self._trimmed_seed_masks() is not None:
            if kd == seed[0]:
                kd = None  # Use the dose median.
            if factor == seed[1] and not getattr(self, '_manual_smax_factor', False):
                factor = 1e2
        return kd, factor

    def _kinetic_smax_guesses(self, shared_smax, wash_starts=None):
        """Use retained association tails or, for wash-only groups, switch responses."""
        guesses = self.smax_guesses_unq if shared_smax else self.smax_guesses_shared
        masks = self._trimmed_seed_masks()
        if masks is None or getattr(self, 'signal_ss', None) is None:
            return guesses

        retained = [[] for _ in self.smax_guesses_unq]
        for group, signal, mask in zip(self.smax_id, self.assoc_lst, masks):
            if mask.any():
                retained[group].append(np.median(np.asarray(signal)[mask][-10:]))

        # Joint fits can retain dissociation data alone for an entire group.
        missing = {i for i, samples in enumerate(retained) if not samples}
        if missing and self.time_disso_lst is not None and self.disso_lst is not None:
            traces = zip(self.smax_id, self.time_disso_lst, self.disso_lst)
            for i, (group, time, signal) in enumerate(traces):
                if group not in missing or time is None or signal is None or len(time) != len(signal):
                    continue
                if wash_starts is not None and i in wash_starts:
                    retained[group].append(wash_starts[i])
                    continue
                mask = observed_mask(time, signal, self.trim_time)
                if mask.any():
                    retained[group].append(np.max(np.asarray(signal)[mask]))

        # A linked injection may carry state without any observations of its own.
        fallback = max((max(samples) for samples in retained if samples), default=None)
        if fallback is None:
            raise ValueError("No data points remain after trimming.")
        scales = [1.5 * max(samples, default=fallback) for samples in retained]

        # Only replace automatic guesses. Leave the raw steady-state data intact.
        defaults = [_group_smax_guess(group) for group in self.signal_ss]
        groups = range(len(scales)) if shared_smax else self.smax_id
        return [scales[g] if guess == defaults[g] or not np.isfinite(guess) else guess
                for g, guess in zip(groups, guesses)]

    def _dissociation_seed(self, *, late_wash_scales=None):
        """Estimate a shared off-rate and retained washes' responses at the switch.

        If supplied, collect capped scales for the upper bound separately
        from the starting values. Only reliable interior fits qualify.
        """
        if self.disso_lst is None or self.time_disso_lst is None:
            return None, {}

        times, signals, delays = [], [], []
        for i, (time, signal) in enumerate(zip(self.time_disso_lst, self.disso_lst)):
            try:
                time, signal = np.asarray(time, dtype=float), np.asarray(signal, dtype=float)
            except (TypeError, ValueError, OverflowError):
                continue
            if time.ndim != 1 or signal.shape != time.shape or time.size < 2:
                continue

            keep = observed_mask(time, signal, self.trim_time)
            if not keep.any():
                continue
            first = phase_origin(time)
            time, signal = time[keep], signal[keep]
            if time.size < 2 or np.ptp(time) == 0 or np.ptp(signal) == 0 or np.max(signal) <= 0:
                continue
            times.append(time)
            signals.append(signal)
            if self.trim_time:
                switch = self.phase_switches[i] if self.phase_switches is not None else None
                delay = time[0] - first + (switch[1] if switch is not None else 0.)
                delays.append((i, delay))

        if not signals:
            return None, {}

        p0, lower, upper = _dissociation_fit_start(signals)
        try:
            params, _, fitted = fit_one_site_dissociation(signals, times, p0, lower, upper)
            koff = params[0]
            if not np.isfinite(koff) or _kinetic_bound_touched(koff, lower[0], upper[0]):
                return None, {}

            # Noise can put a rising wash just inside the lower rate bound.
            # Only narrow the kinetic bounds if decay improves on a free level per wash.
            decay_rss = sum(get_rss(y, pred) for y, pred in zip(signals, fitted, strict=True))
            flat_rss = sum(get_rss(y, np.mean(y)) for y in signals)
        except (ArithmeticError, RuntimeError, ValueError):
            return None, {}

        if not np.isfinite(decay_rss) or not np.isfinite(flat_rss) or decay_rss >= flat_rss:
            return None, {}

        # The decay fit uses a separate amplitude at each first retained point.
        # Avoid amplifying late-wash noise beyond the default 100-fold Smax range.
        starts = {}
        for j, (i, delay) in enumerate(delays, start=1):
            amplitude = params[j]
            if not np.isfinite(amplitude) or _kinetic_bound_touched(amplitude, lower[j], upper[j]):
                continue
            exponent = koff * delay
            if 0 < exponent <= np.log(_MAX_WASH_GAIN):
                starts[i] = amplitude * np.exp(exponent)
            elif exponent > np.log(_MAX_WASH_GAIN) and late_wash_scales is not None:
                # Keep the retained signal as the start. Bound the scale at
                # the projection limit without ever evaluating a larger exp.
                late_wash_scales[i] = amplitude * _MAX_WASH_GAIN
        return koff, starts

    @store_fit_result('one_site_association')
    @_fit_observed_one_site
    def fit_one_site_association(self, shared_smax=True, calc_loo=False):
        """
        Fit the association curves using the one-site binding model.
        
        This function fits the association curves to a one-site binding model
        to estimate the equilibrium dissociation constant (Kd), dissociation
        rate constant (k_off), and maximum signal (Smax).
        
        Parameters
        ----------
        shared_smax : bool, optional
            Whether to share Smax across curves with the same Smax ID, default is True.
            If the fit cannot resolve a local Smax, its fitted value is retained
            and its standard error and correlations are reported as NaN.
        calc_loo : bool, optional
            Whether to calculate leave-one-out (LOO) estimates for Kd and k_off, default is False.
            
        Returns
        -------
        None
            Updates the following instance attributes:
            - params: The fitted parameters [Kd, k_off, Smax1, Smax2, ...]
            - signal_assoc_fit: The fitted association signals
            - Kd: The equilibrium dissociation constant
            - k_off: The dissociation rate constant
            - Smax: The maximum signal values

        Raises
        ------
        ValueError
            Independent association curves must cover at least two distinct
            positive concentrations after trimming. With local Smax, each
            qualifying dose needs a trace with at least two distinct positive
            elapsed times. For insufficient data, use
            ``fit_single_exponentials()`` for k_obs or fit both phases. A linked
            SCK transition across a nonzero dissociation can also constrain k_off
            if both injections provide enough observations for the fitted rates
            and Smax values.
        """
        # This function contains AI-generated changes (PR #19).

        self.clear_fittings()
        self.shared_smax = shared_smax

        p0, low_bounds, high_bounds, wash_starts = self._kinetic_initial_values()
        self.model = "one_site_association"

        smax_guesses = self._kinetic_smax_guesses(shared_smax, wash_starts)
        _, upper_factor = self._kinetic_steady_state_defaults()

        p0 += smax_guesses

        smax_lower_factor = 1 / 15 if shared_smax else np.finfo(float).eps
        low_bounds += [guess * smax_lower_factor for guess in smax_guesses]
        high_bounds += [guess * upper_factor for guess in smax_guesses]

        base_count = len(p0)
        fit, cov, fit_vals = fit_one_site_association(
            self.assoc_lst,self.time_assoc_lst,self.lig_conc_lst,
            p0,low_bounds,high_bounds,smax_idx=self.smax_id,shared_smax=shared_smax,
            **self._association_fit_options(self.time_assoc_lst, self.time_disso_lst)
        )

        self.params = fit
        self.p0, self.low_bounds, self.high_bounds = self._include_initial_state_bounds(
            fit, p0, low_bounds, high_bounds)

        self._store_correlation(cov, ['Kd [µM]', 'k_off [1/s]'] + self._amplitude_labels('Smax', shared_smax))
        self.signal_assoc_fit = fit_vals

        self.Kd = fit[0]
        self.k_off = fit[1]
        self.Smax = fit[2:base_count]

        # Create a dataframe with the fitted parameters
        df_fit = pd.DataFrame({'Kd [µM]':   self.Kd,
                               'k_off [1/s]': self.k_off,
                               'Smax': self.Smax})

        rel_error = _relative_standard_errors(fit, cov)

        df_error = pd.DataFrame({'Kd [µM]':   rel_error[0],
                                 'k_off [1/s]': rel_error[1],
                                 'Smax': rel_error[2:base_count]})

        self.fit_params_kinetics       = df_fit
        self.fit_params_kinetics_error = df_error
        self._add_concentrations(per_trace=not shared_smax)

        if calc_loo:

            self.calc_leave_one_out_errors()

        return  None

    def _loo_omissions(self):
        """Return original indices with fitted points, if two or more curves qualify.

        Keep masked SCK injections in the refit timeline for state propagation.
        An injection without observations supplies no omission of its own.
        """
        observed = set()
        phases = [self.time_assoc_lst]
        if getattr(self, 'model', None) != 'one_site_association' and self.time_disso_lst is not None:
            phases.append(self.time_disso_lst)
        for times in phases:
            masks = trim_masks(times, self.trim_time)
            if masks is None:
                observed.update(i for i, t in enumerate(times) if len(t))
            else:
                observed.update(i for i, mask in enumerate(masks) if mask.any())
        # Walk the complete timeline, including unobserved injections.
        # A zero dose cannot create binding. It can still measure a decay
        # after exposure or when the starting state is estimated.
        if 0 in self.lig_conc_lst:
            empty, chained = self._kinetic_state_flags(
                getattr(self, 'model', None) == 'one_site_association')
            bound_possible = False
            for i, dose in enumerate(self.lig_conc_lst):
                if not chained[i]:
                    bound_possible = not empty[i]
                if dose != 0:
                    bound_possible = True
                if not bound_possible:
                    observed.discard(i)
        return sorted(observed) if len(observed) > 1 else []

    def _loo_fit_inputs(self, i, *, n_global, association_only=False, fixed_t0=True,
                        fit_ktr=False, response_width=1, start=None):
        """Keep a linked exposure in the model but exclude its measured responses.

        The native solver updates the state at every trial, including both
        bound forms for multistate models. Remove independent and terminal
        traces so their private amplitudes and group parameters disappear.
        """
        empty, chained = self._kinetic_state_flags(association_only)
        linked = i + 1 < len(chained) and chained[i + 1]
        # A missing wash can make the full fit extrapolate the start from
        # this trace's own readings. A held-out trace cannot supply that guess.
        usable_start = empty[i] or chained[i] or i in self.initial_state_traces
        propagate = linked and usable_start
        omitted = None if propagate else i
        restart = linked and not usable_start
        if association_only and self._uses_association_timing() and not propagate:
            # Keep an untimed start unknown even if it becomes first in its cycle.
            restart = i + 1 < len(empty) and not empty[i + 1]

        def retained(values):
            return values if propagate or values is None else remove_at(values, i)

        p0, low, high, ids, groups = _leave_one_out_parameters(
            self.params if start is None else start, self.low_bounds, self.high_bounds,
            self.smax_id, omitted, self.shared_smax, n_global,
            group_blocks=(1,) * ((not fixed_t0) + fit_ktr), response_width=response_width,
        )
        ta, td = retained(self.time_assoc_lst), retained(self.time_disso_lst)
        options = dict(analyte_conc_lst=retained(self.lig_conc_lst), smax_idx=ids,
                       initial_parameters=p0, low_bounds=low, high_bounds=high,
                       shared_smax=self.shared_smax)
        if association_only:
            options.update(signal_lst=retained(self.assoc_lst), time_lst=ta)
            options.update(self._association_fit_options(ta, td, omitted=omitted, restart=restart))
            if propagate:
                options['signal_lst'], options['mask_lst'] = _held_out_phase(
                    self.assoc_lst, options['mask_lst'], i)
        else:
            options.update(assoc_signal_lst=retained(self.assoc_lst), assoc_time_lst=ta,
                           disso_signal_lst=retained(self.disso_lst), disso_time_lst=td, fixed_t0=fixed_t0)
            options.update(self._joint_fit_options(ta, td, omitted=omitted, restart=restart))
            if propagate:
                options['assoc_signal_lst'], options['assoc_mask_lst'] = _held_out_phase(
                    self.assoc_lst, options['assoc_mask_lst'], i)
                options['disso_signal_lst'], options['disso_mask_lst'] = _held_out_phase(
                    self.disso_lst, options['disso_mask_lst'], i)
        return options, groups

    def _store_loo_results(self, *, ktrs=None, informative=None, **estimates):
        """Keep individual refits and summarize each parameter independently."""
        row = {}
        for name, values in estimates.items():
            mean, std, summary = _loo_summary(values, informative)
            row[_LOO_COLUMNS[name]] = summary
            setattr(self, f'{name}_loo', values)
            setattr(self, f'{name}_loo_mean', mean)
            setattr(self, f'{name}_loo_std', std)

        if ktrs is not None:
            self.ktr_loo = ktrs
            self.ktr_loo_means = []
            self.ktr_loo_stds = []
            for group, values in enumerate(ktrs):
                mean, std, summary = _loo_summary(values)
                self.ktr_loo_means.append(mean)
                self.ktr_loo_stds.append(std)
                row[_ktr_column(group)] = summary

        self.df_fit_loo = pd.DataFrame([row])

    def _association_loo_support(self):
        """Identify independent omissions that can change a rate estimate."""
        groups = self.smax_id if self.shared_smax else range(len(self.assoc_lst))
        points = {}
        eligible = []
        coupled = set(self.initial_state_traces)
        if self.cycle_id is not None:
            for i, cycle in enumerate(self.cycle_id):
                if i and cycle is not None and cycle == self.cycle_id[i - 1]:
                    coupled.update((i - 1, i))
        elif self.is_single_cycle:
            coupled.update(range(len(self.assoc_lst)))

        for i, (time, dose, group) in enumerate(zip(self.time_assoc_lst, self.lig_conc_lst, groups)):
            if i in coupled:
                # An injection may supply or measure carryover even with one point.
                points[group] = None
                eligible.append(True)
                continue
            # Trim on the recorded clock, then count measured times from
            # the modeled onset. Missing responses never move the origin.
            keep = observed_mask(time, self.assoc_lst[i], self.trim_time)
            delay = self.association_delays[i] if self.association_delays is not None else 0.
            elapsed = np.asarray(time)[keep] - phase_origin(time) + delay
            positive = elapsed[elapsed > 0]
            dose = np.asarray(dose).item()
            usable = bool(positive.size and np.isfinite(dose) and dose > 0)
            eligible.append(usable)
            if usable:
                pairs = points.setdefault(group, set())
                if pairs is not None:
                    pairs.update(((dose, positive.min()), (dose, positive.max())))

        # A single independent dose-time pair can fit its free amplitude alone.
        supported = {g for g, p in points.items() if p is None or len(_distinct_dose_times(p)) > 1}
        return [ok and g in supported for ok, g in zip(eligible, groups)]

    @update_fit_result
    @_refit_observed_one_site
    def one_site_association_loo(self):
        """
        Calculate leave-one-out (LOO) estimates for Kd and k_off.
        
        This function calculates the LOO estimates for Kd and k_off by fitting
        the association curves while leaving out one curve at a time.
        Each refit must meet the same concentration or carryover requirement
        as the original fit. At least two informative omissions are required
        for the mean and standard deviation. Individual estimates are kept
        even if the omitted curve only determined a free amplitude.
        
        Returns
        -------
        None
        
        Notes
        -----
            Updates the following instance attributes:
            - Kd_loo: List of LOO estimates for Kd
            - k_off_loo: List of LOO estimates for k_off
            - Kd_loo_mean: Mean of LOO estimates for Kd
            - k_off_loo_mean: Mean of LOO estimates for k_off
            - Kd_loo_std: Standard deviation of LOO estimates for Kd
            - k_off_loo_std: Standard deviation of LOO estimates for k_off
            - df_fit_loo: DataFrame with mean ± SD for Kd and k_off
        """
        # This function contains AI-generated changes (PR #15).

        refits = _LOORefits(self, 'Kd', 'k_off')

        support = self._association_loo_support()

        for i in self._loo_omissions():
            try:
                options, _ = self._loo_fit_inputs(i, n_global=2, association_only=True)
                fit_loo, _, _ = fit_one_site_association(**options)
                reason = None if support[i] else 'The omitted independent association curve adds no rate information.'
                refits.record(i, fit_loo, uninformative_reason=reason)
            except Exception as error:
                refits.failed(i, error)

        refits.store()

    def _validate_fit_data(self, state, current_fingerprint=None):
        """Check detached dissociation arrays against the original fitted window."""
        super()._validate_fit_data(state, current_fingerprint)
        if state.get('fit_model') != 'one_site_dissociation':
            return

        signals = state.get('disso_lst_subset')
        times = state.get('time_disso_lst_subset')
        limit = state['fit_settings']['time_limit']
        # Use the same injection indices and empty pairs as the original fit.
        raw_signals, raw_times = self._dissociation_observations()
        if (signals is None or times is None or len(signals) != len(raw_signals)
                or len(times) != len(raw_times)):
            raise _StaleFitError('Incomplete dissociation window. Restore the result or refit.')

        for signal, time, saved_signal, saved_time in zip(
                raw_signals, raw_times, signals, times, strict=True):
            y, t = dissociation_window(signal, time, limit)
            if not (np.array_equal(t, saved_time, equal_nan=True)
                    and np.array_equal(y, saved_signal, equal_nan=True)):
                raise _StaleFitError('The dissociation window has changed. Restore the result or refit.')

    def _dissociation_fit_data(self):
        """Slice each trace so its fitted amplitude refers to its first retained sample."""
        times = self.time_disso_lst_subset
        masks = observation_masks(times, self.disso_lst_subset, self.trim_time)
        indices, keep, signals = [], [], []
        for i, time in enumerate(times):
            if not len(time):
                continue
            mask = slice(None) if masks is None else masks[i]
            signal = np.asarray(self.disso_lst_subset[i])[mask]
            # Empty and all-zero responses contain no decay information.
            # Fitting a zero amplitude would also give S0 identical bounds.
            if np.any(signal):
                indices.append(i)
                keep.append(mask)
                signals.append(signal)
        retained = [np.asarray(times[i])[m] for i, m in zip(indices, keep)]
        delays = np.array([t[0] - phase_origin(times[i]) for i, t in zip(indices, retained)])
        return indices, signals, retained, keep, delays

    def _dissociation_refit_parameters(self, delays):
        """Restore the retained-sample amplitudes and bounds before any refit."""
        if not np.any(delays):
            return self.params, self.low_bounds, self.high_bounds
        scale = np.r_[1., np.exp(self.params[0] * delays)]
        return self.params / scale, self.low_bounds / scale, self.high_bounds / scale

    @store_fit_result('one_site_dissociation')
    def fit_one_site_dissociation(self, time_limit=0, calc_loo=False):
        """
        Fit the dissociation curves using the one-site binding model.
        
        Only finite time-response pairs enter the fit and its refits. A wash
        with no retained pairs skips only that dissociation. The
        fitted outputs keep the original injection indices, including missing
        entries at the end of a shortened list.

        This function fits the dissociation curves to a one-site binding model
        to estimate the dissociation rate constant (k_off) and the initial signal (S0).
        The optimizer fits the response at each trace's first
        retained sample. S0 and its uncertainty refer to the original start
        of dissociation. A trace with no nonzero retained response has
        no fitted amplitude or omission and keeps its original row with NaN S0.
        Reported S0 bounds use the fitted k_off to convert
        the retained-response bounds to that same start time.
        
        Parameters
        ----------
        time_limit : float, optional
            Time limit for fitting (in seconds). If > 0, only fit data up to this time, 
            default is 0 (fit all data).
        calc_loo : bool, optional
            Whether to calculate leave-one-out (LOO) estimates for k_off, default is False.
            
        Returns
        -------
        None
            The fit updates these attributes in place.

            - ``params`` contains the shared off-rate followed by one S0 per fitted trace.
            - ``signal_disso_fit`` contains predictions in the original trace order,
              with NaN for traces without fitted observations.
            - ``k_off`` stores the dissociation rate constant.
            - ``fit_params_kinetics`` lists fitted parameters in trace order, with
              NaN S0 for traces without fitted observations.
            - ``fit_params_kinetics_error`` lists relative errors in trace order.

        Raises
        ------
        ValueError
            If no dissociation traces are available or none has at least two
            distinct time points in the fit window, or if extrapolating S0
            or its bounds to the phase start would overflow.
        """
        # This function contains AI-generated changes (PR #19).

        self.model = "one_site_dissociation"
        self.clear_fittings()

        if self.disso_lst is None or self.time_disso_lst is None:
            raise ValueError("Dissociation-only fitting requires dissociation signals and times.")

        self.disso_lst_subset, self.time_disso_lst_subset = self._dissociation_observations()
        if time_limit > 0:
            for i, time in enumerate(self.time_disso_lst_subset):
                y, t = dissociation_window(self.disso_lst_subset[i], time, time_limit)
                self.disso_lst_subset[i] = y
                self.time_disso_lst_subset[i] = t

        indices, signals, times, _, delays = self._dissociation_fit_data()
        if not _has_distinct_dissociation_times(times, signals):
            raise ValueError("Dissociation-only fitting requires two distinct retained times in at least one trace.")

        self.p0, self.low_bounds, self.high_bounds = _dissociation_fit_start(signals)
        fit, cov, predictions = _fit_dissociation_window(
            signals, times, self.p0, self.low_bounds, self.high_bounds,
        )

        if self.trim_time or any(len(t) != len(self.time_disso_lst_subset[i]) for i, t in zip(indices, times)):
            # S0 = A * exp(k_off * delay). Its uncertainty includes the
            # covariance between the retained response A and the shared rate.
            with np.errstate(over='ignore'):
                scale = np.r_[1., np.exp(fit[0] * delays)]
                self.high_bounds = self.high_bounds * scale
            if not np.all(np.isfinite(self.high_bounds)):
                raise ValueError("Cannot extrapolate finite S0 bounds to the start of dissociation.")
            fit = fit * scale
            self.p0 = self.p0 * scale
            self.low_bounds = self.low_bounds * scale
            if np.all(np.isfinite(cov)):
                jac = np.diag(scale)
                jac[1:, 0] = delays * fit[1:]
                cov = jac @ cov @ jac.T
            full_times = [np.asarray(self.time_disso_lst_subset[i]) for i in indices]
            predictions = [one_site_dissociation_analytical(t - phase_origin(t), s0, fit[0])
                           for t, s0 in zip(full_times, fit[1:])]

        self.dissociation_fit_indices = tuple(indices)
        predicted_by_trace = dict(zip(indices, predictions))
        self.signal_disso_fit = [
            predicted_by_trace[i] if i in predicted_by_trace else np.full(len(time), np.nan)
            for i, time in enumerate(self.time_disso_lst_subset)
        ]
        self.k_off = fit[0]
        self.params = fit

        s0 = np.full(len(self.disso_lst_subset), np.nan)
        s0[indices] = fit[1:]
        self.fit_params_kinetics = pd.DataFrame({'k_off [1/s]': self.k_off, 'S0': s0})

        rel_error = _relative_standard_errors(fit, cov)
        s0_error = np.full(len(s0), np.nan)
        s0_error[indices] = rel_error[1:]
        self.fit_params_kinetics_error = pd.DataFrame({'k_off [1/s]': rel_error[0], 'S0': s0_error})
        self._add_concentrations(per_trace=True)
        trace_labels = self._trace_labels('S0')
        self._store_correlation(cov, ['k_off [1/s]'] + [trace_labels[i] for i in indices])
        if calc_loo:

            self.calc_leave_one_out_errors()

        return  None

    @update_fit_result
    def one_site_dissociation_loo(self):
        """Estimate dissociation-rate uncertainty by doing n-fits and leaving out each curve at a time.

        Stores the leave-one-out rate estimates and their mean and standard
        deviation on the fitter. Only omissions of curves with at least
        two distinct retained times contribute to the summary.

        Notes
        -----
        Updates the following instance attributes:
        - k_off_loo: List of leave-one-out estimates for k_off
        - k_off_loo_mean: Mean of leave-one-out estimates for k_off
        - k_off_loo_std: Standard deviation of leave-one-out estimates for k_off
        - df_fit_loo: DataFrame with mean ± SD for k_off
        """

        indices, signals, times, _, delays = self._dissociation_fit_data()
        params, lower, upper = self._dissociation_refit_parameters(delays)
        refits = _LOORefits(self, 'k_off')
        for i, trace in enumerate(indices):
            fold_times = remove_at(times, i)
            if not fold_times:
                continue
            fold_signals = remove_at(signals, i)
            if not _has_distinct_dissociation_times(fold_times, fold_signals):
                refits.insufficient(trace, 'No retained curve has two distinct dissociation times.')
                continue

            # The shared rate is first, followed by one amplitude per fitted trace.
            s0_index = i + 1
            try:
                fit_loo, _, _ = _fit_dissociation_window(
                    fold_signals, fold_times, remove_at(params, s0_index),
                    low_bounds=remove_at(lower, s0_index), high_bounds=remove_at(upper, s0_index),
                )
                reason = None
                if not _has_distinct_dissociation_times([times[i]], [signals[i]]):
                    reason = 'The omitted curve has fewer than two distinct retained dissociation times.'
                refits.record(trace, fit_loo, uninformative_reason=reason)
            except Exception as error:
                refits.failed(trace, error)

        refits.store()

    @update_fit_result
    def fit_single_exponentials(self):
        """Estimate one observed rate per association trace using its retained points.

        Stores a list in ``k_obs`` in trace order. A trace has a NaN rate if
        its retained signal is constant, it has fewer than three distinct
        retained times, or its exponential fit fails.
        """
        k_obs = [np.nan] * len(self.assoc_lst)
        for i, (y, t) in enumerate(zip(self.assoc_lst, self.time_assoc_lst)):
            try:
                y, t = np.asarray(y, dtype=float), np.asarray(t, dtype=float)
                if t.ndim != 1 or y.shape != t.shape or t.size < 3:
                    continue
                mask = observed_mask(t, y, self.trim_time)
                y, t = y[mask], t[mask]
                if np.unique(t).size < 3:
                    continue
                # With zero exponential amplitude every rate fits equally well.
                if np.all(y == y[0]):
                    continue
                fit_params, _, _ = fit_single_exponential_fast(y, t)
            except (ArithmeticError, RuntimeError, TypeError, ValueError):
                continue
            if np.isfinite(fit_params).all():
                k_obs[i] = fit_params[2]

        self.k_obs = k_obs
        return None

    def _mtl_start_candidates(self, p0, fixed_t0,
                              kd_factors=(1/3, 1, 3),
                              koff_factors=(0.3, 1, 3, 10, 30, 100),
                              transport_factors=(0.01, 0.1, 1, 10, 100)):
        """Grid of starting points for the mass-transport fit.

        Rebinding slows the observed rates, so the 1:1 koff guess is usually too
        low, and the Kd guess from steady state can be off when binding is
        transport limited. The grid scales Kd and koff around their guesses and
        sets Ktr = kon * Smax * factor (factor > 1: binding-limited, factor < 1:
        transport-limited). The grid point whose curves are closest to the
        data is used as a second starting point.

        Parameters
        ----------
        p0 : list
            Starting point ordered [Kd, koff, (t0...), Ktr..., Smax...], with one
            t0 and one Ktr per Smax group.
        fixed_t0 : bool
            Whether t0 is fixed (and absent from p0).
        kd_factors, koff_factors, transport_factors : tuple, optional
            Grid values, as multiples of the guesses.

        Returns
        -------
        list of list
            One starting point per grid point.
        """
        # This function is AI generated and reviewed by a human (PR #18).
        n_groups = len(self.smax_guesses_unq)
        ktr_start = 2 + (0 if fixed_t0 else n_groups)
        candidates = []
        for kd_f, koff_f, tr_f in itertools.product(kd_factors, koff_factors, transport_factors):
            p = list(p0)
            p[0] = p0[0] * kd_f
            p[1] = p0[1] * koff_f
            # The original Ktr already includes the group's kinetic Smax guess.
            for index in range(ktr_start, ktr_start + n_groups):
                p[index] = p0[index] * (koff_f / kd_f) * tr_f
            candidates.append(p)
        return candidates

    @store_fit_result('one_site_association_and_dissociation', fit_ktr='one_site_mass_transport')
    @_fit_observed_one_site
    def fit_one_site_assoc_and_disso(self,shared_smax=True,fixed_t0=True,fit_ktr=False,calc_loo=False):

        """
        Fit association and dissociation curves simultaneously using a one-site binding model.

        Joint fits require both phases for each injection. When dissociation
        measurements are incomplete, use an association-only or dissociation-only fit.
        
        Parameters
        ----------
        shared_smax : bool, optional
            Whether to share Smax across curves with the same Smax ID, default is True.
            If the fit cannot resolve a local Smax, its fitted value is retained
            and its standard error and correlations are reported as NaN.
        fixed_t0 : bool, optional
            Fix t0 at zero by default. If False, fit an offset between
            -0.25 and +0.25 seconds per Smax group. Positive values delay
            association, holding the initial response until onset.
        fit_ktr : bool, optional
            Whether to fit the k_tr parameter (mass transfer rate) during fitting, default is False.
        calc_loo : bool, optional
            Whether to calculate leave-one-out cross-validation, default is False.

        Raises
        ------
        ValueError
            If the retained samples of a standard 1:1 fit cannot separate
            Kd and k_off from each other or from Smax.
        """
        # This function contains AI-generated changes (PR #19).
        # Edited with AI assistance and reviewed by a human in PR #18: grid of starting points for the mass-transport fit.

        self._dissociation_observations(require_complete=True)
        self.clear_fittings()

        self.shared_smax = shared_smax
        self.fit_ktr = fit_ktr
        self.fixed_t0 = fixed_t0

        late_wash_scales = {}
        p0, low_bounds, high_bounds, wash_starts = self._kinetic_initial_values(
            late_wash_scales=late_wash_scales)
        self.model = "one_site_association_and_dissociation"

        # Extend the lower bound using the Kd seed and the doses in this fit.
        low_bounds[0] = np.min([p0[0] / 1e3, *_positive_doses(self.lig_conc_lst)])

        smax_guesses = self._kinetic_smax_guesses(shared_smax, wash_starts)
        _, upper_factor = self._kinetic_steady_state_defaults()

        p0 += smax_guesses

        # A numerical floor lets local amplitudes approach zero on the log scale.
        smax_lower_factor = 1 / 4 if shared_smax else np.finfo(float).eps
        low_bounds += [guess * smax_lower_factor for guess in smax_guesses]
        upper_scales = smax_guesses
        if late_wash_scales and not getattr(self, '_manual_smax_factor', False):
            # The same group calculation keeps association tails and manual
            # guesses authoritative. Do not widen unrelated carryover groups.
            limits = self._kinetic_smax_guesses(shared_smax, {**wash_starts, **late_wash_scales})
            late_groups = {self.smax_id[i] for i in late_wash_scales}
            groups = range(len(smax_guesses)) if shared_smax else self.smax_id
            upper_scales = [max(start, limit) if group in late_groups else start
                            for group, start, limit in zip(groups, smax_guesses, limits, strict=True)]
        high_bounds += [scale * upper_factor for scale in upper_scales]

        smax_param_start = 2

        if fit_ktr:

            # Ktr is in signal per µM per second. Start where transport is as fast as binding
            # (Ktr = kon * Smax), so both Kd and koff shape the first fitted curves.
            kon_guess = p0[1] / p0[0]
            for smax_guess in reversed(self._kinetic_smax_guesses(True, wash_starts)):
                ktr_guess = kon_guess * smax_guess
                p0.insert(2, ktr_guess)
                low_bounds.insert(2, ktr_guess * 1e-4)
                high_bounds.insert(2, ktr_guess * 1e4)
                smax_param_start += 1

        if not fixed_t0:

            for _ in self.smax_guesses_unq:
                p0.insert(2,0)
                low_bounds.insert(2, -_ONSET_LIMIT_SECONDS)
                high_bounds.insert(2, _ONSET_LIMIT_SECONDS)
                smax_param_start += 1

        base_count = len(p0)
        if fit_ktr:

            fit, cov, fit_vals_assoc, fit_vals_disso = fit_one_site_assoc_and_disso_ktr(
                self.assoc_lst,self.time_assoc_lst,self.lig_conc_lst,
                self.disso_lst,self.time_disso_lst,
                p0,low_bounds,high_bounds,
                smax_idx=self.smax_id,
                shared_smax=shared_smax,
                fixed_t0=fixed_t0,
                start_candidates=self._mtl_start_candidates(p0, fixed_t0),
                **self._joint_fit_options(self.time_assoc_lst, self.time_disso_lst)
            )

            p0, low_bounds, high_bounds = self._include_initial_state_bounds(fit, p0, low_bounds, high_bounds)
            high_limits = [np.inf] * base_count + [1.0] * (len(fit) - base_count)

            kwargs = {
                'assoc_signal_lst' :self.assoc_lst,
                'assoc_time_lst' : self.time_assoc_lst,
                'analyte_conc_lst' : self.lig_conc_lst,
                'disso_signal_lst' :self.disso_lst,
                'disso_time_lst' : self.time_disso_lst,
                'shared_smax' : shared_smax,
                'smax_idx' : self.smax_id,
                'fixed_t0' : fixed_t0,
                **self._joint_fit_options(self.time_assoc_lst, self.time_disso_lst)
            }

            fit, cov, fit_vals_assoc, fit_vals_disso,low_bounds, high_bounds = re_fit_2(
                fit=fit,
                cov=cov,
                fit_vals_a=fit_vals_assoc,
                fit_vals_b=fit_vals_disso,
                fit_fx=fit_one_site_assoc_and_disso_ktr,
                low_bounds=low_bounds,
                high_bounds=high_bounds,
                times=2,
                high_limits=high_limits,
                preserve_bounds=None if fixed_t0 else slice(2, 2 + len(self.smax_guesses_unq)),
                **kwargs
            )

        else:

            fit, cov, fit_vals_assoc, fit_vals_disso = fit_one_site_assoc_and_disso(
                self.assoc_lst,self.time_assoc_lst,self.lig_conc_lst,
                self.disso_lst,self.time_disso_lst,
                p0,low_bounds,high_bounds,
                smax_idx=self.smax_id,
                shared_smax=shared_smax,
                fixed_t0=fixed_t0,
                _seed_only=self.fit_model != self.model,
                **self._joint_fit_options(self.time_assoc_lst, self.time_disso_lst))
            p0, low_bounds, high_bounds = self._include_initial_state_bounds(fit, p0, low_bounds, high_bounds)

        self.signal_assoc_fit = fit_vals_assoc
        self.signal_disso_fit = fit_vals_disso
        self.smax_param_start = smax_param_start

        self.Kd   = fit[0]
        self.k_off = fit[1]
        self.Smax = fit[smax_param_start:base_count]

        # Create a dataframe with the fitted parameters
        df_fit = pd.DataFrame({'Kd [µM]':     self.Kd,
                               'k_off [1/s]': self.k_off,
                               'Smax':        self.Smax})

        # Include the Kon, derived from the Kd and Koff
        df_fit['(Derived) k_on [1/µM/s]'] = df_fit['k_off [1/s]'] / df_fit['Kd [µM]']

        rel_error = _relative_standard_errors(fit, cov)

        df_error = pd.DataFrame({'Kd [µM]':   rel_error[0],
                                 'k_off [1/s]': rel_error[1],
                                 'Smax': rel_error[smax_param_start:base_count]})

        # Add the t0 parameter
        if not fixed_t0:

            t0       = fit[2:2+len(np.unique(self.smax_id))]
            t0_error = rel_error[2:2+len(np.unique(self.smax_id))]

            if not shared_smax:

                t0_all       = expand_parameter_list(t0,       self.smax_id)
                t0_error_all = expand_parameter_list(t0_error, self.smax_id)

                df_fit['t0']   = t0_all
                df_error['t0'] = t0_error_all

            else:

                df_fit['t0']   = t0
                df_error['t0'] = t0_error

        if fit_ktr:

            n_ktr      = len(np.unique(self.smax_id))
            idx_start  = 2+(not fixed_t0)*n_ktr
            ktrs       = fit[idx_start:smax_param_start]
            ktrs_error = rel_error[idx_start:smax_param_start]

            if not shared_smax:

                ktr_all       = expand_parameter_list(ktrs,       self.smax_id)
                ktr_error_all = expand_parameter_list(ktrs_error, self.smax_id)

                df_fit['Ktr']   = ktr_all
                df_error['Ktr'] = ktr_error_all

            else:

                df_fit['Ktr']   = ktrs
                df_error['Ktr'] = ktrs_error

        self.fit_params_kinetics       = df_fit
        self.fit_params_kinetics_error = df_error
        self._add_concentrations(per_trace=not shared_smax)

        self.params      = fit
        self.p0          = p0
        n_groups = len(np.unique(self.smax_id))
        labels = ['Kd [µM]', 'k_off [1/s]']
        labels += [] if fixed_t0 else self._group_labels('t0', n_groups)
        labels += self._group_labels('Ktr', n_groups) if fit_ktr else []
        self._store_correlation(cov, labels + self._amplitude_labels('Smax', shared_smax))
        self.low_bounds  = low_bounds
        self.high_bounds = high_bounds

        if calc_loo:

            self.calc_leave_one_out_errors()

        return  None

    @update_fit_result
    @_refit_observed_one_site
    def one_site_assoc_and_disso_loo(self):
        """Estimate one-site kinetic parameter uncertainty by leave-one-out fits.

        Repeats the global association/dissociation fit after omitting each
        curve and stores the resulting parameter distributions. For mass
        transport, ``ktr_loo`` stores the estimates for each Smax group.
        Each group needs two finite estimates for its own mean and SD.

        Notes
        -----
        Updates the following instance attributes:
        - Kd_loo: List of leave-one-out estimates for Kd
        - k_off_loo: List of leave-one-out estimates for k_off
        - Kd_loo_mean: Mean of leave-one-out estimates for Kd
        - k_off_loo_mean: Mean of leave-one-out estimates for k_off
        - Kd_loo_std: Standard deviation of leave-one-out estimates for Kd
        - k_off_loo_std: Standard deviation of leave-one-out estimates for k_off
        - df_fit_loo: DataFrame with mean ± SD for Kd and k_off
        """
        # This function contains AI-generated changes (PR #15).

        fit_ktr = self.fit_ktr
        fixed_t0 = self.fixed_t0
        refits = _LOORefits(self, 'Kd', 'k_off', fit_ktr=fit_ktr)
        fit_fx = fit_one_site_assoc_and_disso_ktr if fit_ktr else fit_one_site_assoc_and_disso
        omissions = self._loo_omissions()
        if fit_ktr:
            group_counts = Counter(self.smax_id[i] for i in omissions)
        for i in omissions:
            try:
                options, retained_groups = self._loo_fit_inputs(
                    i, n_global=2, fixed_t0=fixed_t0, fit_ktr=fit_ktr)
                fit_loo, _, _, _ = fit_fx(**options)
                ktrs = []
                if fit_ktr:
                    n_retained = len(retained_groups)
                    idx_start = 2 + (not fixed_t0) * n_retained
                    # Masked curves can leave a group in the parameter vector
                    # even though no observations remain for its transport rate.
                    ktrs = [(g, fit_loo[idx_start + j]) for j, g in enumerate(retained_groups)
                            if group_counts[g] > int(g == self.smax_id[i])]

                refits.record(i, fit_loo, ktrs=ktrs)
            except Exception as error:
                refits.failed(i, error)

        refits.store()

    @staticmethod
    def _two_site_amplitude_bounds(amplitudes, observed):
        """
        Bound the 2:1 amplitudes so that the observed response scale always fits.

        Each amplitude can fall 50-fold or grow 25-fold from its reference value.
        That value can be far from the true capacity. A 1:1 fit can overestimate
        Smax under positive cooperativity, and a fit without sigma can push
        Rmax_LPL towards zero. The limits are therefore widened, never narrowed,
        to span 1/100 to 25 times the capacity guessed from the measured responses.

        Parameters
        ----------
        amplitudes : list of float
            Reference values, alternating Rmax_PL and Rmax_LPL for each capacity.
        observed : list of float
            Capacity guessed from the measured responses, one per capacity.
            Guesses that are not positive and finite leave the limits unchanged.

        Returns
        -------
        tuple of list
            Lower and upper limits, in the order of ``amplitudes``.
        """
        # This function is AI generated.
        low, high = [], []
        for i, amplitude in enumerate(amplitudes):
            lower, upper = amplitude / 50, amplitude * 25
            guess = observed[i // 2]
            if np.isfinite(guess) and guess > 0:
                lower, upper = min(lower, guess / 100), max(upper, guess * 25)
            low.append(lower)
            high.append(upper)
        return low, high

    def _best_two_site_start(self, starts, low_bounds, high_bounds, **options):
        """
        Fit the 2:1 model from several starts and keep the lowest residual.

        All starts share the same bounds, so their residuals are comparable and
        the saved limits do not depend on which start wins. A start outside the
        bounds is moved to the nearest limit. Starts that fail are skipped.

        Parameters
        ----------
        starts : list of list of float
            Starting parameters, in the order that the 2:1 optimizer expects.
        low_bounds, high_bounds : list of float
            Limits of each parameter, used for every start.
        **options
            Data and model settings for the 2:1 optimizer.

        Returns
        -------
        tuple
            The winning start as a list, followed by the fitted parameters, their
            covariance, and the fitted association and dissociation signals.

        Raises
        ------
        RuntimeError or ValueError
            The error from the last start, if every start fails.
        """
        # This function is AI generated.
        best, last_error = None, None
        for start in starts:
            start = np.clip(start, low_bounds, high_bounds).tolist()
            try:
                result = fit_two_site_assoc_and_disso(
                    **options, initial_parameters=start, low_bounds=low_bounds, high_bounds=high_bounds)
            except (RuntimeError, ValueError) as error:
                last_error = error
                continue
            rss = self._grid_rss(self.assoc_lst, result[2], self.time_assoc_lst,
                                 self.disso_lst, result[3], self.time_disso_lst)
            rss = rss if np.isfinite(rss) else np.inf
            if best is None or rss < best[0]:
                best = (rss, start, *result)
        if best is None:
            raise last_error
        return best[1:]

    @store_fit_result('two_site_association_and_dissociation', fit_sigma='two_site_cooperative')
    def fit_two_site_assoc_and_disso(self, shared_smax=True, fixed_t0=True, fit_sigma=False, calc_loo=False):

        """
        Fit a two-to-one binding model, where the ligand (attached molecule) has two binding sites

        A 1:1 fit provides the starting scale. The model without cooperativity is
        fitted from two starts. One has a 10-fold higher Kd and equal amplitudes.
        The other reproduces the 1:1 curves exactly, with Rmax_LPL = 2 * Rmax_PL.
        With ``fit_sigma=True``, the better result then starts a cooperative fit
        at sigma = 1, next to the 1:1 solution at sigma = 0.1 and sigma = 10.
        Each stage keeps the fit with the lowest residual.

        The limits of both Rmax values always include 1/100 to 25 times the
        capacity guessed from the measured responses, even when the 1:1 fit
        overestimates Smax or the first stage pushes one amplitude towards zero.

        Parameters
        ----------
        shared_smax : bool, optional
            Whether to share Smax across curves with the same Smax ID, default is True.
            In this case, there are two Smax parameters, one for the single-bound state and one for the double-bound state, but they are shared across curves with the same Smax ID.
        fixed_t0 : bool, optional
            Fix the association time offset to zero by default. If False,
            fit one offset per Smax group between -0.25 and +0.25 seconds.
            Positive offsets delay association, holding the initial state
            until onset. Negative offsets advance association.
        fit_sigma : bool, optional
            Whether to fit a shared cooperativity factor (sigma) for the two binding sites, default is False. If False, the model assumes non-cooperative binding (sigma=1).
        
        calc_loo : bool, optional
            Whether to calculate leave-one-out (LOO) estimates for Kd and k_off,
            default is False. If True, the function will fit the model multiple times, each time leaving out one curve, to estimate the variability of the fitted parameters.
        """
        # This function contains AI-generated changes (PR #19).
        # Edited with AI assistance: several starting points and Rmax limits that include the observed scale.

        self.clear_fittings()


        # Obtain initial guesses and bounds for Kd and k_off
        self.fit_one_site_assoc_and_disso(shared_smax=shared_smax, fixed_t0=True, fit_ktr=False)
        self.model = "two_site_association_and_dissociation"

        k_off_init = self.k_off
        Kd_init  = self.Kd

        # Increase Kd initial guess by a factor of 10, to account for the higher apparent affinity of the two-site model
        Kd_init *= 10

        # Expand Smax, we need two Smax values per Smax ID, one for the single-bound state and one for the double-bound state
        Smax_init = []
        for smax in self.Smax:
            Smax_init.extend([0.5*smax, 0.5*smax])

        n_unq_smax = len(np.unique(self.smax_id))

        # With Rmax_LPL = 2 * Rmax_PL and sigma = 1, the 2:1 model is the 1:1 fit itself
        nested_smax = [factor * smax for smax in self.Smax for factor in (0.5, 1.0)]
        nested_rates = [self.Kd, self.k_off]
        observed_smax = self._kinetic_smax_guesses(shared_smax)

        kwargs = {
            'assoc_signal_lst' : self.assoc_lst,
            'assoc_time_lst' : self.time_assoc_lst,
            'analyte_conc_lst' : self.lig_conc_lst,
            'disso_signal_lst' :self.disso_lst,
            'disso_time_lst' : self.time_disso_lst,
            'shared_smax' : shared_smax,
            'smax_idx' : self.smax_id,
            **self._joint_fit_options(self.time_assoc_lst, self.time_disso_lst),
        }

        # Stage 1: fit without sigma and without t0.
        smax_low, smax_high = self._two_site_amplitude_bounds(Smax_init, observed_smax)
        p0_low  = [Kd_init/1e3, k_off_init/1e3] + smax_low
        p0_high = [Kd_init*1e3, k_off_init*1e3] + smax_high

        p0, global_fit_params, cov, fitted_values_assoc, fitted_values_disso = self._best_two_site_start(
            [[Kd_init, k_off_init] + Smax_init, nested_rates + nested_smax],
            p0_low, p0_high, **kwargs, fixed_t0=True, fit_sigma=False,
        )

        # Stage 2: optionally fit sigma (still without t0).
        if fit_sigma:
            # sigma goes after Kd and k_off, but before the Smax values
            start = np.insert(global_fit_params[:len(p0)], 2, 1.0).tolist()
            smax_low, smax_high = self._two_site_amplitude_bounds(start[3:], observed_smax)
            p0_low  = [start[0]/1e3, start[1]/1e3, 1e-3] + smax_low
            p0_high = [start[0]*1e3, start[1]*1e3, 1e3] + smax_high

            # Without sigma, the fit can settle on amplitudes that mimic cooperativity.
            # The starts on either side of sigma = 1 do not depend on them.
            p0, global_fit_params, cov, fitted_values_assoc, fitted_values_disso = self._best_two_site_start(
                [start] + [nested_rates + [sigma] + nested_smax for sigma in (0.1, 10.0)],
                p0_low, p0_high, **kwargs, fixed_t0=True, fit_sigma=True,
            )

        # Stage 3: optionally fit t0 with the selected sigma mode.
        if not fixed_t0:
            insert_idx = 3 if fit_sigma else 2
            p0 = np.array(global_fit_params[:len(p0)], dtype=float).tolist()
            p0 = p0[:insert_idx] + [0.0] * n_unq_smax + p0[insert_idx:]

            p0_low = [p0[0]/1e3, p0[1]/1e3]
            p0_high = [p0[0]*1e3, p0[1]*1e3]

            if fit_sigma:
                p0_low += [1e-3]
                p0_high += [1e3]

            p0_low += [-_ONSET_LIMIT_SECONDS] * n_unq_smax
            p0_high += [_ONSET_LIMIT_SECONDS] * n_unq_smax

            smax_low, smax_high = self._two_site_amplitude_bounds(p0[insert_idx + n_unq_smax:], observed_smax)
            p0_low += smax_low
            p0_high += smax_high

            global_fit_params, cov, fitted_values_assoc, fitted_values_disso = fit_two_site_assoc_and_disso(
                **kwargs,
                initial_parameters=p0,
                low_bounds=p0_low,
                high_bounds=p0_high,
                fixed_t0=False,
                fit_sigma=fit_sigma,
            )

        self.signal_assoc_fit = fitted_values_assoc
        self.signal_disso_fit = fitted_values_disso

        fit = np.array(global_fit_params, dtype=float)
        base_count = len(p0)
        p0, p0_low, p0_high = self._include_initial_state_bounds(fit, p0, p0_low, p0_high)
        self.Kd = fit[0]
        self.k_off = fit[1]

        idx = 2
        sigma_val = None
        if fit_sigma:
            sigma_val = fit[idx]
            idx += 1

        n_unq_smax = len(np.unique(self.smax_id))

        t0_vals = None
        if not fixed_t0:
            t0_vals = fit[idx:idx + n_unq_smax]
            idx += n_unq_smax

        rmax_vals = fit[idx:base_count]
        rmax_pl = rmax_vals[0::2]
        rmax_lpl = rmax_vals[1::2]

        self.Smax = rmax_vals

        # Create dataframe with fitted parameters
        df_fit = pd.DataFrame(
            {
                'Kd [µM]': self.Kd,
                'k_off [1/s]': self.k_off,
                'Rmax_PL': rmax_pl,
                'Rmax_LPL': rmax_lpl,
            }
        )

        if fit_sigma:
            df_fit['sigma'] = sigma_val

        df_fit['(Derived) k_on [1/µM/s]'] = df_fit['k_off [1/s]'] / df_fit['Kd [µM]']

        rel_error = _relative_standard_errors(fit, cov)

        idx_err = 2
        sigma_err = None

        if fit_sigma:
            sigma_err = rel_error[idx_err]
            idx_err += 1

        t0_err_vals = None
        if not fixed_t0:
            t0_err_vals = rel_error[idx_err:idx_err + n_unq_smax]
            idx_err += n_unq_smax

        rmax_err = rel_error[idx_err:base_count]
        rmax_pl_err = rmax_err[0::2]
        rmax_lpl_err = rmax_err[1::2]

        df_error = pd.DataFrame(
            {
                'Kd [µM]': rel_error[0],
                'k_off [1/s]': rel_error[1],
                'Rmax_PL': rmax_pl_err,
                'Rmax_LPL': rmax_lpl_err,
            }
        )

        if fit_sigma:
            df_error['sigma'] = sigma_err

        if not fixed_t0:
            if not shared_smax:
                t0_all = expand_parameter_list(t0_vals, self.smax_id)
                t0_err_all = expand_parameter_list(t0_err_vals, self.smax_id)
                df_fit['t0'] = t0_all
                df_error['t0'] = t0_err_all
            else:
                df_fit['t0'] = t0_vals
                df_error['t0'] = t0_err_vals

        self.fit_params_kinetics = df_fit
        self.fit_params_kinetics_error = df_error
        self._add_concentrations(per_trace=not shared_smax)

        self.params = fit
        self.p0 = p0
        labels = ['Kd [µM]', 'k_off [1/s]'] + (['sigma'] if fit_sigma else [])
        labels += [] if fixed_t0 else self._group_labels('t0', n_unq_smax)
        self._store_correlation(cov, labels + self._amplitude_labels(('Rmax_PL', 'Rmax_LPL'), shared_smax))
        self.low_bounds = p0_low
        self.high_bounds = p0_high

        # below and not on top because the first fitting with one site will overwrite fixed_t0 otherwise
        self.shared_smax = shared_smax
        self.fixed_t0 = fixed_t0
        self.fit_sigma = fit_sigma

        if calc_loo:

            self.calc_leave_one_out_errors()

        return None

    @update_fit_result
    def two_site_assoc_and_disso_loo(self):
        """Estimate two-site kinetic parameter uncertainty by leave-one-out fits.

        Repeats the global association/dissociation fit after omitting each
        curve and stores the resulting parameter distributions.

        Notes
        -----
        Updates the following instance attributes:
        - Kd_loo: List of leave-one-out estimates for Kd
        - k_off_loo: List of leave-one-out estimates for k_off
        - Kd_loo_mean: Mean of leave-one-out estimates for Kd
        - k_off_loo_mean: Mean of leave-one-out estimates for k_off
        - Kd_loo_std: Standard deviation of leave-one-out estimates for Kd
        - k_off_loo_std: Standard deviation of leave-one-out estimates for k_off
        - df_fit_loo: DataFrame with mean ± SD for Kd and k_off
        - sigma_loo: List of leave-one-out estimates for sigma (if fitted)
        - sigma_loo_mean: Mean of leave-one-out estimates for sigma (if fitted)
        - sigma_loo_std: Standard deviation of leave-one-out estimates for sigma (if fitted
        """
        # This function contains AI-generated changes (PR #15).

        names = ['Kd', 'k_off']
        if self.fit_sigma:
            names.append('sigma')
        refits = _LOORefits(self, *names)
        for i in self._loo_omissions():
            try:
                options, _ = self._loo_fit_inputs(
                    i, n_global=2 + self.fit_sigma, fixed_t0=self.fixed_t0, response_width=2)
                fit_loo, _, _, _ = fit_two_site_assoc_and_disso(fit_sigma=self.fit_sigma, **options)
                refits.record(i, fit_loo)
            except Exception as error:
                refits.failed(i, error)

        refits.store()

    def _heterogeneous_seed(self, shared_smax):
        """Initialize both validation and fitting from the same nested 1:1 fit."""
        self.clear_fittings()

        if self.Kd_ss is None and not self.is_single_cycle:
            self._seed_steady_state_kd()

        if self.smax_guesses_unq is None or self.smax_guesses_shared is None:
            self.get_steady_state()

        self.fit_one_site_assoc_and_disso(shared_smax=shared_smax, fixed_t0=True, fit_ktr=False)

    def _heterogeneous_grid(self, Kd1_values, Kd2_values, Kd_init):
        """Return exactly the ordered pairs inside the final fit bounds."""
        if Kd1_values is None:
            Kd1_values = Kd_init * np.array([1e-2, 5e-2, 1e-1, 5e-1, 1.0])
        if Kd2_values is None:
            Kd2_values = Kd_init * np.array([1e-1, 5e-1,1.0, 3.0, 1e1, 5e1, 1e2])

        Kd1_values = _kd_values("Kd1_values", Kd1_values)
        Kd2_values = _kd_values("Kd2_values", Kd2_values)

        candidate_pairs = [(Kd1, Kd2) for Kd1, Kd2 in itertools.product(Kd1_values, Kd2_values) if Kd1 > 0 and Kd2 > 0 and Kd1 < Kd2]

        if len(candidate_pairs) == 0:
            raise ValueError("Grid search requires at least one Kd pair with Kd1 < Kd2.")

        # Edited with AI assistance: keep only the pairs whose Kd2 is within the lower
        # bound of the final fit (10 * min_kd, computed below in the same way). Otherwise
        # the best pair could start the final fit outside its bounds, and the fit failed.
        positive = _positive_doses(self.lig_conc_lst)
        if not positive.size:
            raise ValueError("Kinetic Kd initialization requires a finite, positive concentration.")
        min_conc = np.min(positive)
        candidate_pairs = [(Kd1, Kd2) for Kd1, Kd2 in candidate_pairs
                           if Kd2 >= np.min([Kd1, Kd2, min_conc/10])*10]

        if len(candidate_pairs) == 0:
            raise ValueError("Grid search requires at least one Kd pair with Kd2 >= 10 * min(Kd1, lowest concentration / 10).")

        return candidate_pairs, positive

    def validate_heterogeneous_grid(self, Kd1_values=None, Kd2_values=None, *, shared_smax=True):
        """Check an explicit or mixed grid without activating or modifying a fit."""
        if Kd1_values is None and Kd2_values is None:
            return
        seed = None
        if Kd1_values is None or Kd2_values is None:
            probe = copy.deepcopy(self)
            probe._fit_in_progress = True
            probe._clear_active_fit_state()
            probe.fit_model = "two_site_heterogeneous_ligand_association_and_dissociation"
            probe._heterogeneous_seed(shared_smax)
            seed = float(probe.Kd)
        self._heterogeneous_grid(Kd1_values, Kd2_values, seed)

    @store_fit_result('two_site_heterogeneous_ligand_association_and_dissociation')
    def fit_two_site_heterogeneous_ligand_assoc_and_disso(
        self,
        shared_smax=True,
        fixed_t0=True,
        Kd1_values=None,
        Kd2_values=None,
        calc_loo=False
    ):
        """
        Fit a 2:1 heterogeneous ligand kinetic model.

        The model is a weighted sum of two independent 1:1 interactions. A grid
        search over fixed Kd1/Kd2 pairs is used to find initial parameters before
        the full model is fitted. Only pairs where Kd1 < Kd2 are evaluated, so
        Kd1 represents the higher-affinity site. The final ordered fit tries
        both assignments of the initial off-rates and their fractions.

        If either off-rate is within 1% of the common lower bound, repeat
        the ordered fit once from the same start with both off-rate floors
        lowered tenfold (minimum 1e-9 per second). Retain the retry and its
        bounds only if RSS on the fitted observations falls by more than 1%.

        Parameters
        ----------
        shared_smax : bool, optional
            Whether to share Rmax across curves with the same Smax ID.
        fixed_t0 : bool, optional
            Fix t0 at zero by default. Set False to fit one onset offset
            per Smax group between -0.25 and +0.25 seconds.
        Kd1_values : list, optional
            Candidate Kd1 values for the grid search.
        Kd2_values : list, optional
            Candidate Kd2 values for the grid search.
        calc_loo : bool, optional
            Whether to calculate leave-one-out cross-validation.

        Returns
        -------
        None
            Updates fitted signal, parameter, bounds, and grid-search attributes.
        """
        # This function contains AI-generated changes (PR #19).

        self._heterogeneous_seed(shared_smax)
        self.model = "two_site_heterogeneous_ligand_association_and_dissociation"

        Kd_init = float(self.Kd)
        koff_init = float(self.k_off)
        smax_init = np.array(self.Smax, dtype=float).tolist()

        candidate_pairs, positive = self._heterogeneous_grid(Kd1_values, Kd2_values, Kd_init)
        min_conc = np.min(positive)

        (time_assoc_lst_subsampled, time_disso_lst_subsampled,
         assoc_lst_subsampled, disso_lst_subsampled) = self._grid_search_data()

        kwargs_grid = {
            'assoc_signal_lst': assoc_lst_subsampled,
            'assoc_time_lst': time_assoc_lst_subsampled,
            'analyte_conc_lst': self.lig_conc_lst,
            'disso_signal_lst': disso_lst_subsampled,
            'disso_time_lst': time_disso_lst_subsampled,
            'shared_smax': shared_smax,
            'smax_idx': self.smax_id,
            'fixed_t0': True,
            **self._joint_fit_options(time_assoc_lst_subsampled, time_disso_lst_subsampled,
                                      signals=(assoc_lst_subsampled, disso_lst_subsampled)),
        }

        # Edited with AI assistance: the fraction of site 1 has the same lower bound
        # (0.01) as in the final fit. With 1e-6 the grid could return a fraction
        # below 0.01, and the final fit then failed because its start was outside
        # the bounds; a site with less than 1% of the signal is not meaningful.
        p0_grid_base = [koff_init, koff_init, 0.5] + smax_init
        low_grid_base = [max(koff_init / 1e3, 1e-8), max(koff_init / 1e3, 1e-8), 0.01] + [max(x / 50, 1e-12) for x in smax_init]
        high_grid_base = [min(koff_init * 1e3, 10.0), min(koff_init * 1e3, 10.0), 1.0] + [max(x * 25, 1e-12) for x in smax_init]

        best_rss = np.inf
        best_params = None
        best_Kd1 = None
        best_Kd2 = None
        grid_rows = []

        for Kd1_value, Kd2_value in candidate_pairs:
            try:
                params, _, fit_vals_assoc, fit_vals_disso = fit_two_site_heterogeneous_ligand_assoc_and_disso(
                    **kwargs_grid,
                    initial_parameters=p0_grid_base,
                    low_bounds=low_grid_base,
                    high_bounds=high_grid_base,
                    fixed_Kd1=True,
                    Kd1_value=Kd1_value,
                    fixed_Kd2=True,
                    Kd2_value=Kd2_value,
                )

                rss = self._grid_rss(assoc_lst_subsampled, fit_vals_assoc, time_assoc_lst_subsampled,
                                     disso_lst_subsampled, fit_vals_disso, time_disso_lst_subsampled)

                grid_rows.append({'Kd1_value': Kd1_value, 'Kd2_value': Kd2_value, 'rss': rss})

                if rss < best_rss:
                    best_rss = rss
                    best_params = np.array(params, dtype=float)
                    best_Kd1 = float(Kd1_value)
                    best_Kd2 = float(Kd2_value)

            except Exception:
                grid_rows.append({'Kd1_value': Kd1_value, 'Kd2_value': Kd2_value, 'rss': np.inf})
                continue

        if best_params is None:
            raise RuntimeError("Grid search failed for all Kd1/Kd2 candidate pairs.")

        self.heterogeneous_ligand_grid_search = pd.DataFrame(grid_rows)

        best_koff1 = best_params[0]
        best_koff2 = best_params[1]
        best_fraction = best_params[2]
        best_smax = best_params[3:3 + len(smax_init)].tolist()

        p0 = [best_Kd1, best_koff1, best_Kd2, best_koff2, best_fraction]
        min_kd = np.min([best_Kd1, best_Kd2, min_conc/10])
        max_kd = np.max([best_Kd1, best_Kd2, np.max(positive)*10])

        min_koff = np.min([best_koff1, best_koff2, 1e-3])
        max_koff = np.max([best_koff1, best_koff2, 10.0])

        min_koff = np.max([min_koff, _HETEROGENEOUS_KOFF_FLOOR])
        max_koff = np.min([max_koff, 10.0])

        low_bounds = [min_kd, min_koff, min_kd*10, min_koff, 0.01]
        high_bounds = [max_kd, max_koff, max_kd*10, max_koff, 1.0]

        n_unq_smax = len(np.unique(self.smax_id))
        if not fixed_t0:
            p0 += [0.0] * n_unq_smax
            low_bounds += [-_ONSET_LIMIT_SECONDS] * n_unq_smax
            high_bounds += [_ONSET_LIMIT_SECONDS] * n_unq_smax

        p0 += best_smax
        low_bounds += [max(x / 50, 1e-12) for x in best_smax]
        high_bounds += [max(x * 50, 1e-12) for x in best_smax]

        kwargs = {
            'assoc_signal_lst': self.assoc_lst,
            'assoc_time_lst': self.time_assoc_lst,
            'analyte_conc_lst': self.lig_conc_lst,
            'disso_signal_lst': self.disso_lst,
            'disso_time_lst': self.time_disso_lst,
            'shared_smax': shared_smax,
            'smax_idx': self.smax_id,
            'fixed_t0': fixed_t0,
            **self._joint_fit_options(self.time_assoc_lst, self.time_disso_lst)
        }

        fit_ordered = partial(
            fit_two_site_heterogeneous_ligand_assoc_and_disso,
            **kwargs, initial_parameters=p0, high_bounds=high_bounds, order_kd=True,
        )
        result = fit_ordered(low_bounds=low_bounds)

        # The grid can put its own off-rate estimate at the lower bound.
        # Affinity order does not say which site dissociates more slowly.
        params = result[0]
        if min_koff > _HETEROGENEOUS_KOFF_FLOOR and min(params[1], params[3]) <= 1.01 * min_koff:
            def rss(solution):
                return self._grid_rss(
                    self.assoc_lst, solution[2], self.time_assoc_lst,
                    self.disso_lst, solution[3], self.time_disso_lst,
                )

            retry_low = low_bounds.copy()
            retry_low[1] = retry_low[3] = max(min_koff / 10, _HETEROGENEOUS_KOFF_FLOOR)
            try:
                retry = fit_ordered(low_bounds=retry_low)
            except (RuntimeError, ValueError, FloatingPointError, np.linalg.LinAlgError):
                # A failed optional retry leaves the original fit and bounds intact.
                pass
            else:
                if rss(retry) < 0.99 * rss(result):
                    result, low_bounds = retry, retry_low

        fit, cov, fit_vals_assoc, fit_vals_disso = result

        self.signal_assoc_fit = fit_vals_assoc
        self.signal_disso_fit = fit_vals_disso

        fit = np.array(fit, dtype=float)
        base_count = len(p0)
        p0, low_bounds, high_bounds = self._include_initial_state_bounds(fit, p0, low_bounds, high_bounds)
        self.Kd1 = fit[0]
        self.k_off1 = fit[1]
        self.Kd2 = fit[2]
        self.k_off2 = fit[3]
        self.fraction_site1 = fit[4]

        idx = 5
        t0_vals = None
        if not fixed_t0:
            t0_vals = fit[idx:idx + n_unq_smax]
            idx += n_unq_smax

        self.Smax = fit[idx:base_count]

        rows = len(self.Smax)
        if self.names is None:
            names = [f"group_{i}" for i in range(rows)]
        elif len(self.names) == rows:
            names = self.names
        else:
            names = [self.names[0] for _ in range(rows)]

        df_fit = pd.DataFrame(
            {
                'Kd1 [µM]': [self.Kd1] * rows,
                'k_off1 [1/s]': [self.k_off1] * rows,
                'Kd2 [µM]': [self.Kd2] * rows,
                'k_off2 [1/s]': [self.k_off2] * rows,
                'fraction_site1': [self.fraction_site1] * rows,
                'Rmax': self.Smax,
                'Name': names,
            }
        )
        df_fit['(Derived) k_on1 [1/µM/s]'] = df_fit['k_off1 [1/s]'] / df_fit['Kd1 [µM]']
        df_fit['(Derived) k_on2 [1/µM/s]'] = df_fit['k_off2 [1/s]'] / df_fit['Kd2 [µM]']

        rel_error = _relative_standard_errors(fit, cov)

        idx_err = 5
        t0_err_vals = None
        if not fixed_t0:
            t0_err_vals = rel_error[idx_err:idx_err + n_unq_smax]
            idx_err += n_unq_smax

        smax_error = rel_error[idx_err:base_count]
        df_error = pd.DataFrame(
            {
                'Kd1 [µM]': [rel_error[0]] * rows,
                'k_off1 [1/s]': [rel_error[1]] * rows,
                'Kd2 [µM]': [rel_error[2]] * rows,
                'k_off2 [1/s]': [rel_error[3]] * rows,
                'fraction_site1': [rel_error[4]] * rows,
                'Rmax': smax_error,
                'Name': names,
            }
        )

        if not fixed_t0:
            if not shared_smax:
                t0_all = expand_parameter_list(t0_vals, self.smax_id)
                t0_err_all = expand_parameter_list(t0_err_vals, self.smax_id)
                df_fit['t0'] = t0_all
                df_error['t0'] = t0_err_all
            else:
                df_fit['t0'] = t0_vals
                df_error['t0'] = t0_err_vals

        self.fit_params_kinetics = df_fit
        self.fit_params_kinetics_error = df_error
        self._add_concentrations(per_trace=not shared_smax)

        self.params = fit
        self.p0 = p0
        labels = ['Kd1 [µM]', 'k_off1 [1/s]', 'Kd2 [µM]', 'k_off2 [1/s]', 'fraction_site1']
        labels += [] if fixed_t0 else self._group_labels('t0', n_unq_smax)
        self._store_correlation(cov, labels + self._amplitude_labels('Rmax', shared_smax))
        self.low_bounds = low_bounds
        self.high_bounds = high_bounds
        self.best_Kd1_grid = best_Kd1
        self.best_Kd2_grid = best_Kd2

        self.shared_smax = shared_smax
        self.fixed_t0 = fixed_t0

        if calc_loo:

            self.calc_leave_one_out_errors()

        return None

    @update_fit_result
    def two_site_heterogeneous_ligand_assoc_and_disso_loo(self):
        """Estimate heterogeneous-ligand fit uncertainty by doing n-fits leaving out one curve at a time.

        Repeats the global association/dissociation fit after omitting each
        curve and stores the resulting parameter distributions.

        Notes
        -----
        Updates the following instance attributes:
        - Kd1_loo: List of leave-one-out estimates for Kd1
        - k_off1_loo: List of leave-one-out estimates for k_off1
        - Kd2_loo: List of leave-one-out estimates for Kd2
        - k_off2_loo: List of leave-one-out estimates for k_off2
        - fraction_site1_loo: List of leave-one-out estimates for fraction_site1
        - Kd1_loo_mean: Mean of leave-one-out estimates for Kd1
        - k_off1_loo_mean: Mean of leave-one-out estimates for k_off1
        - Kd2_loo_mean: Mean of leave-one-out estimates for Kd2
        - k_off2_loo_mean: Mean of leave-one-out estimates for k_off2
        - fraction_site1_loo_mean: Mean of leave-one-out estimates for fraction_site1
        - Kd1_loo_std: Standard deviation of leave-one-out estimates for Kd1
        - k_off1_loo_std: Standard deviation of leave-one-out estimates for k_off1
        - Kd2_loo_std: Standard deviation of leave-one-out estimates for Kd2
        - k_off2_loo_std: Standard deviation of leave-one-out estimates for k_off2
        - fraction_site1_loo_std: Standard deviation of leave-one-out estimates for fraction_site1
        - df_fit_loo: DataFrame with mean ± SD for Kd1, k_off1, Kd2, k_off2, and fraction_site1
        """
        # This function contains AI-generated changes (PR #15).

        # The solver and its bounds use increasing Kd. A legacy full fit may
        # label the sites in reverse, so restore its labels before recording.
        reversed_sites = self.params[0] > self.params[2]
        start = _swap_heterogeneous_sites(self.params) if reversed_sites else self.params
        refits = _LOORefits(self, 'Kd1', 'k_off1', 'Kd2', 'k_off2', 'fraction_site1')
        for i in self._loo_omissions():
            try:
                options, _ = self._loo_fit_inputs(i, n_global=5, fixed_t0=self.fixed_t0, start=start)
                fit_loo, _, _, _ = fit_two_site_heterogeneous_ligand_assoc_and_disso(
                    order_kd=True, **options)
                if reversed_sites:
                    fit_loo = _swap_heterogeneous_sites(fit_loo)
                refits.record(i, fit_loo)
            except Exception as error:
                refits.failed(i, error)

        refits.store()

    @store_fit_result('bivalent_analyte_association_and_dissociation')
    def fit_bivalent_analyte_assoc_and_disso(self, shared_smax=True, fixed_t0=True,
                                             ka2_rmax_values=None, kd2_factors=None,
                                             koff1_factors=None, n_starts=3, calc_loo=False):
        """
        Fit the bivalent analyte model to the association and dissociation curves.

        The analyte binds the immobilised ligand with one arm (Kd1, k_off1) and
        the bound analyte binds a second ligand with its other arm (k_a2, k_d2).
        See ode_bivalent_analyte in utils.signal_surface for the rate equations.

        Both bound states give the same signal per analyte (signal = AL + AL2), and
        Rmax is the signal with one analyte on every ligand. Kd1 is in µM.
        The second arm binds a surface ligand, so k_a2 has units of
        1/(signal·s) and the reported ``Kd2 = k_d2 / k_a2`` has signal units
        (RU for SPR or nm for BLI). Both depend on the signal scale.
        Consider ligand density and calibration when comparing surfaces.

        The fit reports two equilibrium midpoints in µM.
        ``C50 = Kd1 / 2`` describes the first binding event without
        surface avidity. ``C50_surface = Kd1 / (2 + Rmax / Kd2)`` gives
        the free analyte concentration at half occupancy of the surface
        sites for each fitted Rmax.

        The model uses the per-arm dissociation rate k_d2. Either arm can
        detach from AL2, so the rate constant for AL2 to AL is ``2 * k_d2``.
        At equilibrium for this step, ``AL * free_ligand / AL2 = 2 * Kd2``,
        where ``free_ligand = Rmax - AL - 2 * AL2`` in signal units.

        Avidity slows the observed dissociation, so the one-to-one fit underestimates
        k_off1, but its association rate approximates 2 * k_on1. A grid search on
        subsampled curves tries k_off1 starts at multiples of the one-to-one k_off,
        with Kd1 from that association rate, and fixed k_a2 and k_d2 values. The grid
        fits share Rmax within each Smax group and use looser solver and optimizer
        tolerances, since they only rank starting points. All parameters are then
        fitted from the best grid points with distinct k_a2 and k_d2 values, and the
        fit with the lowest residual is kept.

        Parameters
        ----------
        shared_smax : bool, optional
            Whether to share Rmax across curves with the same Smax ID, default is True.
            If the fit cannot resolve a local Rmax, its fitted value is retained
            and its standard error and correlations are reported as NaN.
        fixed_t0 : bool, optional
            Fix t0 at zero by default. Set False to fit one onset offset
            per Smax group between -0.25 and +0.25 seconds.
        ka2_rmax_values : list, optional
            Grid values of k_a2 * Rmax, in 1/s: the initial rate at which a bound
            analyte binds its second ligand on an empty surface. Default is
            [1e-3, 1e-2, 1e-1, 1, 10].
        kd2_factors : list, optional
            Grid values of k_d2, as multiples of the one-to-one k_off. Default is
            [0.1, 1, 10, 100, 1000]: with a fast second arm, k_d2 can be orders of
            magnitude above the observed dissociation rate.
        koff1_factors : list, optional
            Starting values of k_off1 in the grid, as multiples of the one-to-one
            k_off. Default is [1, 10, 100, 1000].
        n_starts : int, optional
            Number of grid points the final fit starts from: the best grid point for
            each of the n_starts best (k_a2, k_d2) pairs. The fit with the lowest
            residual is kept. Default is 3.
        calc_loo : bool, optional
            Whether to calculate leave-one-out errors, default is False.

        Returns
        -------
        None
            Updates the fitted signals, parameters (Kd1, k_off1, k_a2, k_d2, Rmax),
            bounds and the grid search table (bivalent_analyte_grid_search).
        """
        # This function is AI generated.

        self.clear_fittings()

        if self.Kd_ss is None and not self.is_single_cycle:
            self._seed_steady_state_kd()

        if self.smax_guesses_unq is None or self.smax_guesses_shared is None:
            self.get_steady_state()

        self.fit_one_site_assoc_and_disso(shared_smax=shared_smax, fixed_t0=True, fit_ktr=False)
        self.model = "bivalent_analyte_association_and_dissociation"

        # Without the second arm, the model is one-to-one with kon = 2 * ka1
        koff_init = float(self.k_off)
        kon1_init = koff_init / float(self.Kd) / 2
        rmax_init = np.array(self.Smax, dtype=float).tolist()
        rmax_ref = float(np.max(rmax_init))

        # The grid fits one Rmax per Smax group, also when the final fit has one per
        # curve: fewer parameters make each grid fit cheaper
        smax_id = np.asarray(self.smax_id)
        n_unq_smax = len(np.unique(smax_id))
        if shared_smax:
            rmax_grid = rmax_init
        else:
            rmax_grid = [float(np.mean(np.asarray(rmax_init)[smax_id == g])) for g in range(n_unq_smax)]

        if ka2_rmax_values is None:
            ka2_rmax_values = [1e-3, 1e-2, 1e-1, 1.0, 10.0]
        if kd2_factors is None:
            kd2_factors = [0.1, 1.0, 10.0, 100.0, 1000.0]
        if koff1_factors is None:
            koff1_factors = [1.0, 10.0, 100.0, 1000.0]

        (time_assoc_lst_subsampled, time_disso_lst_subsampled,
         assoc_lst_subsampled, disso_lst_subsampled) = self._grid_search_data()

        kwargs_grid = {
            'assoc_signal_lst': assoc_lst_subsampled,
            'assoc_time_lst': time_assoc_lst_subsampled,
            'analyte_conc_lst': self.lig_conc_lst,
            'disso_signal_lst': disso_lst_subsampled,
            'disso_time_lst': time_disso_lst_subsampled,
            'shared_smax': True,
            'smax_idx': self.smax_id,
            'fixed_t0': True,
            # The grid only ranks starting points: a looser integration and
            # optimizer tolerance make it 2-4x faster
            'rtol': 1e-5,
            'coarse': True,
            **self._joint_fit_options(time_assoc_lst_subsampled, time_disso_lst_subsampled,
                                      signals=(assoc_lst_subsampled, disso_lst_subsampled)),
        }

        grid_rows = []
        grid_points = []
        for koff1_factor, ka2_rmax, kd2_factor in itertools.product(koff1_factors, ka2_rmax_values, kd2_factors):
            koff1 = koff1_factor * koff_init
            Kd1 = koff1 / kon1_init
            ka2 = ka2_rmax / rmax_ref
            kd2 = kd2_factor * koff_init
            p0_grid = [Kd1, koff1] + rmax_grid
            low_grid = [Kd1 / 1e3, koff1 / 1e3] + [x / 10 for x in rmax_grid]
            high_grid = [Kd1 * 1e3, koff1 * 1e3] + [x * 10 for x in rmax_grid]
            try:
                params, _, fit_vals_assoc, fit_vals_disso = fit_bivalent_analyte_assoc_and_disso(
                    **kwargs_grid,
                    initial_parameters=p0_grid, low_bounds=low_grid, high_bounds=high_grid,
                    fixed_ka2=True, ka2_value=ka2, fixed_kd2=True, kd2_value=kd2)
                rss = self._grid_rss(assoc_lst_subsampled, fit_vals_assoc, time_assoc_lst_subsampled,
                                     disso_lst_subsampled, fit_vals_disso, time_disso_lst_subsampled)
            except Exception:
                rss, params = np.inf, None
            grid_rows.append({'koff1_start': koff1, 'ka2_value': ka2, 'kd2_value': kd2, 'rss': rss})
            if params is not None and np.isfinite(rss):
                grid_points.append((rss, ka2, kd2, np.array(params, dtype=float)))

        if not grid_points:
            raise RuntimeError("Grid search failed for all k_a2/k_d2 candidates.")

        self.bivalent_analyte_grid_search = pd.DataFrame(grid_rows)

        # The coarse grid can rank a point of another basin first, so the final fit
        # starts from the best few grid points and keeps the lowest residual
        full_fit_kwargs = dict(smax_idx=self.smax_id, shared_smax=shared_smax, fixed_t0=fixed_t0,
                               **self._joint_fit_options(self.time_assoc_lst, self.time_disso_lst))
        # Grid fits that differ only in the k_off1 start often converge to the same
        # point, so keep the best one for each fixed (k_a2, k_d2) pair
        starts = {}
        for point in sorted(grid_points, key=lambda x: x[0]):
            starts.setdefault((point[1], point[2]), point)
        best, last_error = None, None
        for _, ka2_init, kd2_init, grid_params in list(starts.values())[:n_starts]:
            Kd1_0, koff1_0 = grid_params[:2]
            rmax_0 = grid_params[2:2 + n_unq_smax].tolist()
            if not shared_smax:
                rmax_0 = [rmax_0[g] for g in smax_id]

            p0 = [Kd1_0, koff1_0, ka2_init, kd2_init]
            low_bounds = [Kd1_0 / 1e3, koff1_0 / 1e3, ka2_init / 1e4, kd2_init / 1e4]
            high_bounds = [Kd1_0 * 1e3, koff1_0 * 1e3, ka2_init * 1e4, kd2_init * 1e4]

            if not fixed_t0:
                p0 += [0.0] * n_unq_smax
                low_bounds += [-_ONSET_LIMIT_SECONDS] * n_unq_smax
                high_bounds += [_ONSET_LIMIT_SECONDS] * n_unq_smax

            p0 += rmax_0
            if shared_smax:
                low_bounds += [x / 10 for x in rmax_0]
            else:
                # Local capacities can be far below the grid estimate. Keep a positive floor for log fitting.
                low_bounds += [x * np.finfo(float).eps for x in rmax_0]
            high_bounds += [x * 10 for x in rmax_0]

            try:
                result = fit_bivalent_analyte_assoc_and_disso(
                    self.assoc_lst, self.time_assoc_lst, self.lig_conc_lst,
                    self.disso_lst, self.time_disso_lst,
                    p0, low_bounds, high_bounds, **full_fit_kwargs)
            except (RuntimeError, ValueError) as error:
                last_error = error
                continue
            rss = self._grid_rss(self.assoc_lst, result[2], self.time_assoc_lst,
                                 self.disso_lst, result[3], self.time_disso_lst)
            if best is None or rss < best[0]:
                best = (rss, result, p0, low_bounds, high_bounds)

        if best is None:
            raise last_error
        _, (fit, cov, fit_vals_assoc, fit_vals_disso), p0, low_bounds, high_bounds = best

        self.signal_assoc_fit = fit_vals_assoc
        self.signal_disso_fit = fit_vals_disso

        fit = np.array(fit, dtype=float)
        base_count = len(p0)
        p0, low_bounds, high_bounds = self._include_initial_state_bounds(fit, p0, low_bounds, high_bounds)
        self.Kd1, self.k_off1, self.k_a2, self.k_d2 = fit[:4]
        idx = 4
        t0_vals = None
        if not fixed_t0:
            t0_vals = fit[idx:idx + n_unq_smax]
            idx += n_unq_smax
        self.Smax = fit[idx:base_count]

        # At half surface occupancy free ligand = AL + 2 AL2 = Rmax / 2.
        midpoints = self.Kd1 / (2 + self.Smax * self.k_a2 / self.k_d2)
        self.C50_surface = midpoints.item() if midpoints.size == 1 else midpoints

        rows = len(self.Smax)
        df_fit = pd.DataFrame({
            'Kd1 [µM]': [self.Kd1] * rows,
            'k_off1 [1/s]': [self.k_off1] * rows,
            'k_a2 [1/(signal·s)]': [self.k_a2] * rows,
            'k_d2 [1/s]': [self.k_d2] * rows,
            'Rmax': self.Smax,
        })
        df_fit['(Derived) k_on1 [1/µM/s]'] = df_fit['k_off1 [1/s]'] / df_fit['Kd1 [µM]']
        df_fit['(Derived) Kd2 [signal]'] = df_fit['k_d2 [1/s]'] / df_fit['k_a2 [1/(signal·s)]']

        rel_error = _relative_standard_errors(fit, cov)

        df_error = pd.DataFrame({
            'Kd1 [µM]': [rel_error[0]] * rows,
            'k_off1 [1/s]': [rel_error[1]] * rows,
            'k_a2 [1/(signal·s)]': [rel_error[2]] * rows,
            'k_d2 [1/s]': [rel_error[3]] * rows,
            'Rmax': rel_error[idx:base_count],
        })

        if not fixed_t0:
            t0_err = rel_error[4:4 + n_unq_smax]
            if shared_smax:
                df_fit['t0'], df_error['t0'] = t0_vals, t0_err
            else:
                df_fit['t0'] = expand_parameter_list(t0_vals, self.smax_id)
                df_error['t0'] = expand_parameter_list(t0_err, self.smax_id)

        self.fit_params_kinetics = df_fit
        self.fit_params_kinetics_error = df_error
        self._add_concentrations(per_trace=not shared_smax)

        self.params = fit
        self.p0 = p0
        self.low_bounds = low_bounds
        self.high_bounds = high_bounds
        labels = ['Kd1 [µM]', 'k_off1 [1/s]', 'k_a2 [1/(signal·s)]', 'k_d2 [1/s]']
        labels += [] if fixed_t0 else self._group_labels('t0', n_unq_smax)
        self._store_correlation(cov, labels + self._amplitude_labels('Rmax', shared_smax))

        self.shared_smax = shared_smax
        self.fixed_t0 = fixed_t0

        if calc_loo:
            self.calc_leave_one_out_errors()

        return None

    @update_fit_result
    def bivalent_analyte_assoc_and_disso_loo(self):
        """Estimate the bivalent analyte fit uncertainty by leaving out one curve at a time.

        If the omitted curve feeds into another injection in a single-cycle run,
        propagate both bound populations through the unscored injection.

        Notes
        -----
        Updates Kd1_loo, k_off1_loo, k_a2_loo and k_d2_loo (lists of estimates),
        their _mean and _std, and df_fit_loo (mean ± SD of each).
        """
        # This function is AI generated.
        refits = _LOORefits(self, 'Kd1', 'k_off1', 'k_a2', 'k_d2')
        for i in self._loo_omissions():
            try:
                options, _ = self._loo_fit_inputs(i, n_global=4, fixed_t0=self.fixed_t0)
                fit_loo, _, _, _ = fit_bivalent_analyte_assoc_and_disso(**options)
                refits.record(i, fit_loo)
            except Exception as error:
                refits.failed(i, error)

        refits.store()

    @update_fit_result
    @_refit_observed_one_site
    def calculate_ci95(self, shared_smax=None, fixed_t0=None, fit_ktr=None):
        """Calculate asymmetric 95% RSS-profile limits for the active kinetic fit.

        Parameters
        ----------
        shared_smax : bool, optional
            Whether the fit shares Smax across traces. Defaults to the active
            fit's setting.
        fixed_t0 : bool, optional
            Whether the fit fixes the start time. Defaults to the active fit's
            setting.
        fit_ktr : bool, optional
            Whether the fit includes a mass transport parameter. Defaults to
            the active fit's setting.

        Returns
        -------
        None
            Stores a table in ``fit_params_kinetics_ci95`` with the columns
            ``Parameter``, ``95% CI lower``, and ``95% CI upper``. Association-only
            and joint association/dissociation fits have rows for Kd (µM) and
            k_off (1/s). Dissociation-only fits have a row for k_off. Joint
            two-to-one fits also report sigma when cooperativity was fitted.
            Mass-transport fits report one Ktr interval per Smax group in group
            order. Induced fits report k_on, k_off, k_c, k_rev, and the signal ratio
            when fitted. Bivalent-analyte fits report the four fitted kinetic
            parameters and the derived per-arm ratio ``Kd2 = k_d2 / k_a2`` in
            signal units. Each trial fixes this ratio by enforcing
            ``k_d2 = Kd2 * k_a2`` within both rate bounds. Unresolved endpoints
            are NaN. Unsupported fits get an empty table. For each profiled parameter,
            ``df_fit_ci95_details`` reports the status and reason for each limit
            and the bound expansion factors attempted.

        Raises
        ------
        ValueError
            If a supplied setting differs from the corresponding setting of
            the active fit.

        Notes
        -----
        Refits use the original masks, cycle IDs, and recorded transition
        times. They carry binding state within a cycle and reset it for each
        independent replicate using its fitted starting-state setup when
        earlier injections were excluded. The RSS profile uses the original bounds
        for each profiled parameter.
        Empty initial populations are allowed, including either endpoint of
        a split between two bound forms. Other active bounds, including full
        occupancy, leave every endpoint NaN. A blocking bound during profiling
        invalidates both endpoints for that attempt. Retries expand nuisance
        bounds by factors of 5, 50, and 1000 within physical limits and refit
        the RSS reference. All fitted onset times retain their original
        bounds on retry. The induced-fit signal ratio also keeps its
        original bounds during rate profiles.
        Heterogeneous-ligand profiles use an affinity-ordered reference.
        The reported intervals follow the saved site labels, even when
        a legacy fit has Kd1 > Kd2.
        """
        model = getattr(self, 'model', None)
        fit_settings = {'shared_smax': getattr(self, 'shared_smax', None),
                        'fixed_t0': getattr(self, 'fixed_t0', None),
                        'fit_ktr': getattr(self, 'fit_ktr', None)}
        if model in ('one_site_association', 'one_site_dissociation'):
            fit_settings.update(fixed_t0=True, fit_ktr=False)

        given = {'shared_smax': shared_smax, 'fixed_t0': fixed_t0, 'fit_ktr': fit_ktr}
        for name, value in given.items():
            fitted_value = fit_settings[name]
            if value is not None and fitted_value is not None and value != fitted_value:
                raise ValueError(
                    f"{name}={value} differs from the fit, which used {fitted_value}. "
                    f"Leave it out to use the setting of the fit.")

        if model not in (
            'two_site_heterogeneous_ligand_association_and_dissociation',
            'one_site_association', 'one_site_dissociation', 'one_site_association_and_dissociation',
            'two_site_association_and_dissociation', 'one_site_if_assoc_and_disso',
            'bivalent_analyte_association_and_dissociation',
        ):
            self.fit_params_kinetics_ci95 = pd.DataFrame()
            return None

        profile_indices = {'Kd': 0, 'koff': 1}
        labels = {'Kd': 'Kd [µM]', 'koff': 'k_off [1/s]', 'sigma': 'sigma'}
        fixed_options = {}
        linear_profiles = ()
        reference_start = None
        high_limits = np.inf
        preserve_bounds = None
        profile_params = self.params
        reference_error = None
        profile_lower, profile_upper = self.low_bounds, self.high_bounds
        reversed_sites = False
        if model == 'one_site_dissociation':
            indices, signal, time, keep, delays = self._dissociation_fit_data()
            profile_params, profile_lower, profile_upper = self._dissociation_refit_parameters(delays)
            fit_model = partial(fit_one_site_dissociation, signal, time)
            signal_groups = (signal,)
            fitted_groups = ([self.signal_disso_fit[i][m] for i, m in zip(indices, keep)],)
            mask_groups = (None,)
            profile_indices = {'koff': 0}
        elif model == 'one_site_association':
            options = self._association_fit_options(self.time_assoc_lst, self.time_disso_lst)
            fit_model = partial(
                fit_one_site_association, self.assoc_lst, self.time_assoc_lst, self.lig_conc_lst,
                smax_idx=self.smax_id, shared_smax=fit_settings['shared_smax'], **options,
            )
            signal_groups = (self.assoc_lst,)
            fitted_groups = (self.signal_assoc_fit,)
            mask_groups = (options['mask_lst'],)
        else:
            options = self._joint_fit_options(self.time_assoc_lst, self.time_disso_lst)
            if model == 'two_site_association_and_dissociation':
                joint_fit = fit_two_site_assoc_and_disso
                fit_options = {'fit_sigma': self.fit_sigma}
                if self.fit_sigma:
                    profile_indices['sigma'] = 2
            elif model == 'two_site_heterogeneous_ligand_association_and_dissociation':
                joint_fit = fit_two_site_heterogeneous_ligand_assoc_and_disso
                fit_options = {'order_kd': True}
                reference_start = self.p0
                profile_indices = {'Kd1': 0, 'koff1': 1, 'Kd2': 2, 'koff2': 3, 'fraction_site1': 4}
                labels = {
                    'Kd1': 'Kd1 [µM]', 'koff1': 'k_off1 [1/s]',
                    'Kd2': 'Kd2 [µM]', 'koff2': 'k_off2 [1/s]',
                    'fraction_site1': 'fraction_site1',
                }
                linear_profiles = ('fraction_site1',)
                high_limits = np.full(len(self.params), np.inf)
                high_limits[4] = 1.0
            elif model == 'one_site_if_assoc_and_disso':
                joint_fit = fit_induced_fit_sites_assoc_and_disso
                fit_signal_ratio = getattr(self, 'fit_signal_ratio', False)
                fit_options = {'fit_signal_ratio': fit_signal_ratio, 'max_nfev': 400 * len(self.params)}
                reference_start = self.p0
                profile_indices = {'kon1': 0, 'koff1': 1, 'kon2': 2, 'koff2': 3}
                labels = {
                    'kon1': 'k_on [1/(s*µM)]', 'koff1': 'k_off [1/s]',
                    'kon2': 'k_c [1/s]', 'koff2': 'k_rev [1/s]',
                }
                if fit_signal_ratio:
                    profile_indices['signal_ratio'] = 4
                    labels['signal_ratio'] = 'Signal ratio (AL/ALint)'
                    fixed_options['signal_ratio'] = lambda value: {
                        'fit_signal_ratio': False, 'signal_ratio_value': value,
                    }
                    linear_profiles = ('signal_ratio',)
            elif model == 'bivalent_analyte_association_and_dissociation':
                joint_fit = fit_bivalent_analyte_assoc_and_disso
                # Small RSS changes near a profile crossing need stable numerical derivatives.
                fit_options = {'rtol': 1e-10}
                reference_start = self.p0
                profile_indices = {'Kd1': 0, 'koff1': 1, 'ka2': 2, 'kd2': 3}
                labels = {
                    'Kd1': 'Kd1 [µM]', 'koff1': 'k_off1 [1/s]',
                    'ka2': 'k_a2 [1/(signal·s)]', 'kd2': 'k_d2 [1/s]',
                    'Kd2': '(Derived) Kd2 [signal]',
                }
            elif fit_settings['fit_ktr']:
                joint_fit = fit_one_site_assoc_and_disso_ktr
                fit_options = {}
                n_groups = len(np.unique(self.smax_id))
                ktr_start = self.smax_param_start - n_groups
                for group, name in enumerate(self._group_labels('Ktr', n_groups)):
                    profile_indices[name] = ktr_start + group
                    labels[name] = f'{name} [signal/(µM·s)]'
                    fixed_options[name] = lambda value, group=group: {
                        'fixed_ktr_group': group, 'ktr_value': value,
                    }
            else:
                joint_fit = fit_one_site_assoc_and_disso
                s0_guesses = initial_signal_guesses_where_needed(
                    self.time_assoc_lst, self.assoc_lst, self.time_disso_lst,
                    assoc_mask_lst=options['assoc_mask_lst'], cycle_id=options.get('cycle_id'),
                    fit_initial_state_at=options.get('fit_initial_state_at'),
                    cycle_transitions=options.get('cycle_transitions'),
                )
                fit_options = {'s0_guesses': s0_guesses}

            if model != 'one_site_if_assoc_and_disso' and not fit_settings['fixed_t0']:
                # Onsets follow the global kinetic parameters. Group-specific
                # Ktr values come after the onsets in transport fits.
                t0_start = 2 if model == 'one_site_association_and_dissociation' else len(profile_indices)
                preserve_bounds = slice(t0_start, t0_start + len(np.unique(self.smax_id)))
            fit_model = partial(
                joint_fit, self.assoc_lst, self.time_assoc_lst, self.lig_conc_lst,
                self.disso_lst, self.time_disso_lst, smax_idx=self.smax_id,
                shared_smax=fit_settings['shared_smax'], fixed_t0=fit_settings['fixed_t0'],
                **fit_options, **options,
            )
            signal_groups = (self.assoc_lst, self.disso_lst)
            fitted_groups = (self.signal_assoc_fit, self.signal_disso_fit)
            mask_groups = (options['assoc_mask_lst'], options['disso_mask_lst'])

        initial_state_roles = ()
        if model != 'one_site_dissociation' and options.get('fit_initial_state_at'):
            # Model parameters such as fraction_site1 are distinct from
            # the initial population fractions appended for each restart.
            if model in ('one_site_association', 'one_site_association_and_dissociation'):
                roles = ('occupancy',)
            elif model == 'two_site_heterogeneous_ligand_association_and_dissociation':
                roles = ('occupancy', 'occupancy')
            else:
                roles = ('occupancy', 'partition')
            if 'partition' in roles:
                fit_model = partial(fit_model, _profile_populations=True)
            initial_state_roles = roles * len(options['fit_initial_state_at'])
            n_states = len(initial_state_roles)
            n_onsets = 0
            if model != 'one_site_if_assoc_and_disso' and not fit_settings['fixed_t0']:
                n_onsets = len(np.unique(self.smax_id))
            if len(self.params) != len(profile_indices) + n_onsets + len(self.Smax) + n_states:
                raise ValueError("Saved fit lacks fitted initial occupancies. Refit before calculating intervals.")
            high_limits = np.broadcast_to(high_limits, (len(self.params),)).copy()
            high_limits[-n_states:] = 1.0

        if (model == 'two_site_heterogeneous_ligand_association_and_dissociation'
                and self.params[0] > self.params[2]
                and not _kinetic_bound_touched(self.params, self.low_bounds, self.high_bounds,
                                               initial_state_roles=initial_state_roles)):
            # Keep each site's off-rate and initial occupancy with its affinity.
            reversed_sites = True
            ordered = _swap_heterogeneous_sites(self.params)
            if initial_state_roles:
                states = ordered[-len(initial_state_roles):].reshape(-1, 2)
                states[:] = states[:, ::-1]
            try:
                profile_params, _, assoc, disso = fit_model(ordered, self.low_bounds, self.high_bounds)
                fitted_groups = (assoc, disso)
            except (RuntimeError, ValueError) as error:
                profile_params = None
                reference_error = str(error)

        diagnostics = {}
        intervals = _kinetic_ci95(
            fit_model, signal_groups, fitted_groups, mask_groups,
            profile_params, profile_lower, profile_upper, profile_indices,
            fixed_options=fixed_options, linear_profiles=linear_profiles,
            reference_start=reference_start, high_limits=high_limits,
            preserve_bounds=preserve_bounds, initial_state_roles=initial_state_roles,
            diagnostics=diagnostics,
        )
        if model == 'bivalent_analyte_association_and_dissociation':
            intervals['Kd2'] = _bivalent_kd2_ci95(
                fit_model, signal_groups, fitted_groups, mask_groups,
                self.params, self.low_bounds, self.high_bounds,
                reference_start=reference_start, high_limits=high_limits,
                preserve_bounds=preserve_bounds, initial_state_roles=initial_state_roles,
                diagnostics=diagnostics,
            )
        if reversed_sites:
            intervals['Kd1'], intervals['Kd2'] = intervals['Kd2'], intervals['Kd1']
            intervals['koff1'], intervals['koff2'] = intervals['koff2'], intervals['koff1']
            # Complementing a fraction reverses the sides, including missing limits.
            lower, upper = intervals['fraction_site1']
            intervals['fraction_site1'] = (1 - upper, 1 - lower)
            for first, second in (('Kd1', 'Kd2'), ('koff1', 'koff2')):
                diagnostics[first], diagnostics[second] = diagnostics[second], diagnostics[first]
            fraction = diagnostics['fraction_site1']
            fraction.status.reverse()
            fraction.reason.reverse()
        if reference_error is not None:
            for diagnostic in diagnostics.values():
                diagnostic.both('optimization_failed', reference_error)
        self.df_fit_ci95_details = _ci95_details(diagnostics, intervals, labels)
        if reversed_sites:
            self.df_fit_ci95_details.attrs['site_order'] = 'saved'
        self.fit_params_kinetics_ci95 = pd.DataFrame(
            [(labels[name], lower, upper) for name, (lower, upper) in intervals.items()],
            columns=['Parameter', '95% CI lower', '95% CI upper'],
        )
        return None

    @store_fit_result('one_site_if_assoc_and_disso', fit_signal_ratio='one_site_if_variable_signal')
    def fit_one_site_if_assoc_and_disso(self, shared_smax=True, calc_loo=False,
                                        fit_signal_ratio=False,
                                        signal_ratio_bounds=(1e-1, 1e1)):
        """
        Fit the association and dissociation signals using the induced fit model.
        
        This method first fits a simple one-site model to get initial parameter estimates,
        then explores different values of the conformational change rate constants (kc and krev)
        to find good initial guesses for the induced fit model. Finally, it fits the full
        induced fit model from up to three starting points. By default it stops
        at the first successful fit. When the fitted signal ratio bounds exclude
        1, it keeps the successful fit with the lowest residual sum of squares.

        If the selected start has a relaxation time shorter than the median
        sampling interval or its fitted Jacobian is rank deficient, the fitter
        tries one more grid point, if available, with at least ten samples per
        initial relaxation time. The fit with lower full-data RSS is retained.

        Parameters
        ----------
        shared_smax : bool, optional
            Whether to share Smax across curves with the same Smax ID, default is True.
        calc_loo : bool, optional
            Whether to calculate leave-one-out cross-validation.
        fit_signal_ratio : bool, optional
            If True, the induced complex (AL) may produce a different signal
            than the intermediate complex (ALint). Their ratio is fitted as one
            global parameter, and Smax is the signal of the surface fully
            occupied by ALint. Default is False (both produce the same signal).
            A is the analyte (the molecule in solution) and L the ligand
            immobilised on the sensor: A + L <-> ALint <-> AL.
        signal_ratio_bounds : tuple of float, optional
            Lower and upper bounds for the signal ratio, default is (0.1, 10).

        Returns
        -------
        None

        Notes
        -----
            Updates the following instance attributes:
            - params: The fitted parameters [k_on, k_off, k_c, k_rev, (signal_ratio), Smax1, Smax2, ...]
            - signal_assoc_fit: The fitted association signals
            - signal_disso_fit: The fitted dissociation signals
            - k_on: The association rate constant
            - k_off: The dissociation rate constant
            - k_c: The forward conformational change rate constant
            - k_rev: The reverse conformational change rate constant
            - signal_ratio: Signal of AL relative to ALint (1 if not fitted)
            - Smax: The maximum signal values
            - fit_params_kinetics: DataFrame with the fitted parameters
        """
        # This function contains AI-generated changes (PR #19, PR #21).

        # Fit first a model without induced-fit

        self.fit_one_site_assoc_and_disso(shared_smax=shared_smax)
        self.model = "one_site_if_assoc_and_disso"

        # The induced model seeds its own two-state occupancy for each affected trace.
        base_count = 2 + len(self.Smax)
        p0 = self.p0[:base_count]
        low_bounds = self.low_bounds[:base_count]
        high_bounds = self.high_bounds[:base_count]

        # Find kon from Kd (1st fitted param) and koff (2nd fitted param)
        kon = p0[1] / p0[0]

        p0[0]          = kon
        low_bounds[0]  = kon / 1e3
        high_bounds[0] = kon * 1e3

        # We need to find good initial guesses for the kc and krev parameters
        kc_init    = np.logspace(-4, 1, 6)
        k_rev_init = kc_init

        # Build combinations as numpy array, filter kc >= krev/100
        combinations = np.array(list(itertools.product(kc_init, k_rev_init)))
        mask = combinations[:, 0] >= combinations[:, 1] / 100
        combinations = combinations[mask]

        grid_results = []  # (rss, kc, krev, params) of each grid point that could be fitted

        # We create a subsample of the time points to speed up the fitting for the initial guess
        (time_assoc_lst_subsampled, time_disso_lst_subsampled,
         assoc_lst_subsampled, disso_lst_subsampled) = self._grid_search_data()

        # Loop through each combination of kc and krev
        # Apply fit_induced_fit_sites_assoc_and_disso with fixed kon2 and koff2 (corresponding to kc and krev)
        for kc, krev in combinations:

            try:

                params, _, fit_vals_assoc, fit_vals_disso = fit_induced_fit_sites_assoc_and_disso(
                    assoc_lst_subsampled,time_assoc_lst_subsampled,self.lig_conc_lst,
                    disso_lst_subsampled,time_disso_lst_subsampled,
                    p0,low_bounds,high_bounds,
                    smax_idx=self.smax_id,
                    shared_smax=shared_smax,
                    fixed_t0=True,
                    fixed_kon2 = True, # k_on2 refers here to the forward rate constant of the induced fit
                    kon2_value=kc,
                    fixed_koff2 = True, # k_off2 refers here to the reverse rate constant of the induced fit
                    koff2_value=krev,
                    **self._joint_fit_options(time_assoc_lst_subsampled, time_disso_lst_subsampled,
                                              signals=(assoc_lst_subsampled, disso_lst_subsampled))
                )

                # Calculate the residuals for the signals - use the subsampled data
                rss = self._grid_rss(assoc_lst_subsampled, fit_vals_assoc, time_assoc_lst_subsampled,
                                     disso_lst_subsampled, fit_vals_disso, time_disso_lst_subsampled)

                grid_results.append((rss, kc, krev, params))

            except:

                # If the fit fails, just continue to the next combination
                continue

        # Edited with AI assistance and reviewed by a human in PR #21: when kc and krev
        # are fast, the curves only fix kon and an apparent koff, and the fit creeps
        # along a flat valley of equally good solutions. It gets four times the
        # default number of evaluations to stop, and if it still fails it starts
        # again from the next-best grid points.
        grid_results.sort(key=lambda result: result[0])

        factor        = 1e3  # Factor to scale the bounds for kc and krev
        n_starts      = 3
        best          = None
        last_error    = None
        # With unequal signals enforced, the first start can converge at
        # the ratio bound with poor rates even when another start fits well.
        compare_starts = fit_signal_ratio and not signal_ratio_bounds[0] <= 1 <= signal_ratio_bounds[1]
        best_rss = np.inf

        options = self._joint_fit_options(self.time_assoc_lst, self.time_disso_lst)

        def fit_start(candidate):
            """Use this candidate's own guesses and bounds for the full fit."""
            _, best_kc, best_krev, best_params = candidate
            # Insert the kc and krev parameters into the p0, low_bounds and high_bounds lists
            start      = list(p0)
            start_low  = list(low_bounds)
            start_high = list(high_bounds)

            start.insert(2, best_kc)
            start_low.insert(2, best_kc/factor)
            start_high.insert(2, best_kc*factor)
            start.insert(3, best_krev)
            start_low.insert(3, best_krev/factor)
            start_high.insert(3, best_krev*factor)

            if fit_signal_ratio:
                # Start from equal signals for ALint and AL
                start.insert(4, float(np.clip(1.0, *signal_ratio_bounds)))
                start_low.insert(4, signal_ratio_bounds[0])
                start_high.insert(4, signal_ratio_bounds[1])

                # The Smax bounds come from the one-to-one fit, which sees the total
                # plateau, about Smax * ratio. Smax is now the signal of a surface full
                # of ALint, so widen its bounds by the allowed ratios. Otherwise, for a
                # ratio above about 3.5 the true Smax is below the lower bound and the
                # fit stops on it with wrong rates.
                for j in range(5, len(start)):
                    start_low[j]  /= max(1.0, signal_ratio_bounds[1])
                    start_high[j] *= max(1.0, 1.0 / signal_ratio_bounds[0])

            # Replace the kon and koff with the best parameters
            start[0]  = best_params[0]  # kon
            start[1]  = best_params[1]  # koff

            start_low[0]  = best_params[0] / factor  # kon
            start_high[0] = best_params[0] * factor

            start_low[1]  = best_params[1] / factor  # koff
            start_high[1] = best_params[1] * factor

            result = fit_induced_fit_sites_assoc_and_disso(
                self.assoc_lst, self.time_assoc_lst, self.lig_conc_lst,
                self.disso_lst, self.time_disso_lst, start, start_low, start_high,
                smax_idx=self.smax_id, shared_smax=shared_smax, fixed_t0=True,
                max_nfev=400 * len(start), fit_signal_ratio=fit_signal_ratio,
                _return_rank=True, **options)
            rss = self._grid_rss(self.assoc_lst, result[2], self.time_assoc_lst,
                                 self.disso_lst, result[3], self.time_disso_lst)
            return rss, result, start, start_low, start_high

        for tried, candidate in enumerate(grid_results[:n_starts], start=1):
            try:
                trial = fit_start(candidate)
            except RuntimeError as error:
                last_error = error
                continue

            if trial[0] < best_rss:
                best_rss = trial[0]
                best = trial
            if not compare_starts:
                break

        if best is None:
            raise last_error if last_error is not None else RuntimeError(
                "The induced-fit model could not be fitted from any starting point.")

        _, (params, _, _, _, rank), start, _, _ = best
        dt = _if_sampling_interval(self.time_assoc_lst, self.time_disso_lst, options)
        retry = _if_retry_start(grid_results, tried, start, rank < len(params), dt)
        if retry is not None:
            try:
                trial = fit_start(retry)
            except (RuntimeError, ValueError):
                # An optional retry must not invalidate a converged fit.
                pass
            else:
                if trial[0] < best_rss:
                    best = trial

        _, (fit, cov, fit_vals_assoc, fit_vals_disso, _), p0, low_bounds, high_bounds = best

        self.signal_assoc_fit = fit_vals_assoc
        self.signal_disso_fit = fit_vals_disso

        n_global = 4 + bool(fit_signal_ratio)
        base_count = len(p0)
        p0, low_bounds, high_bounds = self._include_initial_state_bounds(fit, p0, low_bounds, high_bounds)

        self.k_on, self.k_off, self.k_c, self.k_rev = fit[:4]
        self.signal_ratio = fit[4] if fit_signal_ratio else 1.0
        self.Smax = list(fit[n_global:base_count])

        # Create a dataframe with the fitted parameters
        fit_columns = {'k_on [1/(s*µM)]':  self.k_on,
                       'k_off [1/s]':      self.k_off,
                       'k_c [1/s]':        self.k_c,
                       'k_rev [1/s]':      self.k_rev}

        # Relative errors (%) of this fit, replacing the table left by the
        # one-to-one fit used for the starting values (AI generated, PR #19).
        rel_error = _relative_standard_errors(fit, cov)

        error_columns = {'k_on [1/(s*µM)]': rel_error[0],
                         'k_off [1/s]':     rel_error[1],
                         'k_c [1/s]':       rel_error[2],
                         'k_rev [1/s]':     rel_error[3]}

        # A is the analyte and L the immobilised ligand: ALint is the
        # intermediate complex and AL the induced complex.
        if fit_signal_ratio:
            fit_columns['Signal ratio (AL/ALint)']   = self.signal_ratio
            error_columns['Signal ratio (AL/ALint)'] = rel_error[4]

        fit_columns['Smax']   = self.Smax
        error_columns['Smax'] = rel_error[n_global:base_count]

        df_fit   = pd.DataFrame(fit_columns)
        df_error = pd.DataFrame(error_columns)

        self.fit_params_kinetics       = df_fit
        self.fit_params_kinetics_error = df_error
        self._add_concentrations(per_trace=not shared_smax)

        self.params      = fit
        self.p0          = p0
        global_labels = ['k_on [1/(s*µM)]', 'k_off [1/s]', 'k_c [1/s]', 'k_rev [1/s]']
        if fit_signal_ratio:
            global_labels.append('Signal ratio (AL/ALint)')
        self._store_correlation(
            cov, global_labels + self._amplitude_labels('Smax', shared_smax))
        self.low_bounds  = low_bounds
        self.high_bounds = high_bounds

        self.shared_smax = shared_smax
        self.fit_signal_ratio = fit_signal_ratio

        if calc_loo:
            
            self.calc_leave_one_out_errors()

        return None

    @update_fit_result
    def one_site_if_assoc_and_disso_loo(self):
        """Estimate induced-fit parameter uncertainty by leave-one-out refitting.

        Repeats the global association/dissociation fit after omitting each
        replicate and stores the resulting parameter distributions.
        """
        # This function contains AI-generated changes (PR #15).

        fit_signal_ratio = getattr(self, 'fit_signal_ratio', False)
        n_global = 4 + bool(fit_signal_ratio)

        names = ['k_on', 'k_off', 'k_c', 'k_rev']
        if fit_signal_ratio:
            names.append('signal_ratio')
        refits = _LOORefits(self, *names)
        for i in self._loo_omissions():
            try:
                options, _ = self._loo_fit_inputs(i, n_global=n_global)
                fit_loo, _, _, _ = fit_induced_fit_sites_assoc_and_disso(
                    fit_signal_ratio=fit_signal_ratio, **options)
                refits.record(i, fit_loo)
            except Exception as error:
                refits.failed(i, error)

        refits.store()

    def _rss_sites_need_swap(self):
        """Older profiles used affinity order even for reversed saved fits."""
        if self.model != 'two_site_heterogeneous_ligand_association_and_dissociation':
            return False
        details = getattr(self, 'df_fit_ci95_details', None)
        return (self.params[0] > self.params[2]
                and (details is None or details.attrs.get('site_order') != 'saved'))

    def _posterror_parameters(self, *, rss=False):
        """Yield the eligible parameter labels, roles and full-fit estimates."""
        model = self.model
        params = self.params
        if model == 'steady_state_two_site_heterogeneous_ligand':
            primary, secondary = ('Kd1', 'Kd2'), ()
        elif model.startswith('steady_state'):
            primary = ('Kd',)
            secondary = ('sigma',) if model == 'steady_state_two_site_cooperative' else ()
        elif model == 'one_site_dissociation':
            primary, secondary = ('k_off',), ()
        elif model == 'one_site_if_assoc_and_disso':
            primary, secondary = ('k_on', 'k_off'), ('k_c', 'k_rev')
        elif model == 'bivalent_analyte_association_and_dissociation':
            primary, secondary = ('Kd1', 'k_off1'), ('k_a2', 'k_d2')
        elif model == 'two_site_heterogeneous_ligand_association_and_dissociation':
            primary, secondary = ('Kd1', 'k_off1', 'Kd2', 'k_off2'), ()
            if rss and self._rss_sites_need_swap():
                params = [params[2], params[3], params[0], params[1]]
        else:
            primary = ('Kd', 'k_off')
            secondary = ('sigma',) if model == 'two_site_association_and_dissociation' and self.fit_sigma else ()

        for index, name in enumerate(primary + secondary):
            role = 'primary' if name in primary else 'secondary'
            yield _LOO_COLUMNS[name], role, params[index]

        if model == 'one_site_association_and_dissociation' and self.fit_ktr:
            groups = len(set(self.smax_id))
            start = 2 if self.fixed_t0 else 2 + groups
            for group in range(groups):
                yield _ktr_column(group, rss=rss), 'secondary', params[start + group]
        if rss and model == 'bivalent_analyte_association_and_dissociation':
            # This ratio has its own constrained profile, unlike derived k_on.
            ratio = params[3] / params[2] if params[2] else np.nan
            yield '(Derived) Kd2 [signal]', 'secondary', ratio

    def _rss_summary_labels(self, *, has_loo):
        """Preserve saved site identities and match Ktr labels when both methods ran."""
        if has_loo and self.model == 'one_site_association_and_dissociation' and self.fit_ktr:
            return {_ktr_column(g, rss=True): _ktr_column(g) for g in set(self.smax_id)}
        if self._rss_sites_need_swap():
            return {_LOO_COLUMNS[f'{name}{site}']: _LOO_COLUMNS[f'{name}{3 - site}']
                    for name in ('Kd', 'k_off') for site in (1, 2)}
        return {}

    def _loo_parameter_refits(self):
        """Identify finite, informative refits separately for each parameter."""
        details = self.df_fit_loo_details
        # A non-finite result in a different parameter does not invalidate this one.
        informative = details['Status'].isin(['success', 'non_finite'])
        for label, role, value in self._posterror_parameters():
            yield label, role, value, informative & np.isfinite(details[label])

    def _loo_cv_inputs(self):
        """Yield the estimates and refit statistics for each LOO parameter."""
        for label, role, value, valid in self._loo_parameter_refits():
            yield label, role, value, _loo_statistics(self.df_fit_loo_details[label], valid)

    def _loo_coverage_inputs(self):
        """Yield eligible omission counts and the rows missing a valid estimate."""
        details = self.df_fit_loo_details
        # Only groups with retained observations contribute Ktr estimates.
        transport_groups = {}
        if self.model == 'one_site_association_and_dissociation' and self.fit_ktr:
            counts = Counter(self.smax_id[i] for i in self._loo_omissions())
            transport_groups = {_ktr_column(g): g for g in set(self.smax_id) if counts[g] < 2}
        for label, role, value, valid in self._loo_parameter_refits():
            if label in transport_groups:
                group = transport_groups[label]
                eligible = details['Smax_ID'].ne(group) & (counts[group] == 1)
                yield label, role, value, int(eligible.sum()), details.loc[eligible & ~valid]
            else:
                yield label, role, value, len(details), details.loc[~valid]

    def calc_leave_one_out_errors(self):
        """Calculate leave-one-out estimates for the currently fitted model.

        Linked injections retain their dose and timing. Each trial propagates
        the modeled state through the omitted association and wash without
        scoring their responses. Independent curves are removed entirely.

        Each parameter, including each fitted Ktr group, needs at least two
        finite refit estimates. Otherwise its mean, SD and table cell are NaN.
        The full fit and individual refit estimates remain available.
        ``df_fit_loo_details`` records each omission's one-based trace number,
        injected concentration, cycle, Smax group, status, reason and estimates.
        """
        loo_methods = {
            "one_site_association": self.one_site_association_loo,
            "one_site_dissociation": self.one_site_dissociation_loo,
            "one_site_association_and_dissociation": self.one_site_assoc_and_disso_loo,
            "two_site_association_and_dissociation": self.two_site_assoc_and_disso_loo,
            "two_site_heterogeneous_ligand_association_and_dissociation": (
                self.two_site_heterogeneous_ligand_assoc_and_disso_loo
            ),
            "one_site_if_assoc_and_disso": self.one_site_if_assoc_and_disso_loo,
            "bivalent_analyte_association_and_dissociation": self.bivalent_analyte_assoc_and_disso_loo,
        }

        model = getattr(self, "model", None)
        if model not in loo_methods:
            raise ValueError(f"No LOO calculation is available for model: {model!r}")

        return loo_methods[model]()


    def create_export_df(self, type='raw'):
        """Export surface traces in fitter order, association first within each trace.

        Parameters
        ----------
        type : {'raw', 'fit', 'fitted'}, optional
            Export all observations (default) or only phases with predictions.
            Fitted curves include predictions during the initial trim and
            respect the time limit of a dissociation-only fit.

        Returns
        -------
        pandas.DataFrame
            One row per time point with ``Time``, ``Signal`` and phase (``Type``).
            ``Analyte_concentration_micromolar`` is zero during dissociation.
            ``Injection_concentration_micromolar`` gives the injected dose in both
            phases. ``Trace`` is the one-based curve number within this fitter,
            matching post-fit QC. ``Cycle_ID`` is the fitter's cycle identifier
            when available. A composite ID stays intact at every time point.
            ``ID`` is the Smax group name or an explicit trace name.
            An unfitted series produces an empty fitted export.

        Raises
        ------
        ValueError
            If a fitted export would pair predictions with changed inputs.
            Restore the original inputs or refit before exporting predictions.
        """
        raw = type == 'raw'
        disso_times = self.time_disso_lst
        if not raw:
            if self.active_fit_result is not None and self.fit_params_kinetics is not None:
                self.validate_fit_result()
            disso_times = getattr(self, 'time_disso_lst_subset', disso_times)
        phases = (
            ('Association', self.time_assoc_lst, self.assoc_lst if raw else self.signal_assoc_fit),
            ('Dissociation', disso_times, self.disso_lst if raw else self.signal_disso_fit),
        )

        # Analyzer-generated names label groups. Direct callers can also
        # supply a name per trace or a single name for the entire series.
        names = self.names
        if names is None or len(names) == 0:
            names = [f'group_{group}' for group in self.smax_id]
        elif len(names) == 1:
            names = [names[0]] * len(self.smax_id)
        elif len(names) != len(self.smax_id):
            names = [names[group] for group in self.smax_id]

        frames = []
        for i, (name, dose) in enumerate(zip(names, self.lig_conc_lst, strict=True)):
            cycle = self.cycle_id[i] if self.cycle_id is not None else None
            for phase, times, signals in phases:
                if not _has_kinetic_phase(times, signals, i):
                    continue
                signal = signals[i]
                # Fully trimmed traces use all-NaN placeholders for missing predictions.
                if not raw and np.isnan(signal).all():
                    continue
                frames.append(pd.DataFrame({
                    'Time': times[i],
                    'Signal': signal,
                    'Analyte_concentration_micromolar': dose if phase == 'Association' else 0,
                    'Type': phase,
                    'ID': name,
                    'Trace': i + 1,
                    'Injection_concentration_micromolar': dose,
                    # A tuple is one cycle label, even when its length matches the phase.
                    'Cycle_ID': [cycle] * len(signal),
                }))

        if not frames:
            return pd.DataFrame(columns=[
                'Time', 'Signal', 'Analyte_concentration_micromolar', 'Type', 'ID',
                'Trace', 'Injection_concentration_micromolar', 'Cycle_ID',
            ])
        return pd.concat(frames, ignore_index=True)
