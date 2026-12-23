"""Shared base class for kinetics fitting result state and utilities."""

import copy
from functools import wraps
from inspect import signature

import numpy as np
import pandas as pd

from .utils.fit_results import (
    fitting_data_fingerprint, saved_fit_residuals, saved_fit_statistics,
)


class _StaleFitError(ValueError):
    """A fit no longer matches its observations and must not be auto-saved."""


def _same_fit_argument(left, right):
    """Compare scalar or array-valued fit arguments without ambiguous truth values."""
    try:
        return np.array_equal(left, right, equal_nan=True)
    except TypeError:
        return np.array_equal(left, right)


def _matching_fit_settings(settings, arguments):
    """Check that every requested argument matches the corresponding saved setting."""
    return all(name in settings and _same_fit_argument(settings[name], value)
               for name, value in arguments.items())


def store_fit_result(model, **variants):
    """Archive successful public fits, excluding internal fits for initial guesses.

    ``variants`` maps boolean option names to distinct model keys. Other fitting
    options are recorded in the snapshot's ``fit_settings`` dictionary.
    """
    def decorate(method):
        """Bind the fit method signature so snapshots include default argument values."""
        method_signature = signature(method)

        @wraps(method)
        def wrapped(self, *args, **kwargs):
            """Archive a successful top-level fit and restore the previous state on failure."""
            if self._fit_in_progress:
                return method(self, *args, **kwargs)

            arguments = method_signature.bind(self, *args, **kwargs)
            arguments.apply_defaults()
            settings = {k: v for k, v in arguments.arguments.items() if k != 'self'}
            key = next((name for option, name in variants.items() if settings[option]), model)

            self._save_active_fit_result()
            previous = self._capture_fit_state()
            previous_key = self.active_fit_result
            data_fingerprint = fitting_data_fingerprint(self)
            self._fit_in_progress = True
            try:
                self._clear_active_fit_state()
                # Let nested initializers distinguish their seed from the requested fit.
                self.fit_model = key
                value = method(self, *args, **kwargs)
                self.fit_settings = copy.deepcopy(settings)
                self.fit_data_fingerprint = data_fingerprint
                if self.params is not None:
                    self.fit_parameter_count = int(np.size(self.params))
                self._finalize_fit()
                if not hasattr(self, 'model'):
                    self.model = key
                self.active_fit_result = key
                self.save_fit_result()
                return value
            except Exception:
                self._restore_fit_state(previous)
                self.active_fit_result = previous_key
                raise
            finally:
                self._fit_in_progress = False

        return wrapped
    return decorate


def update_fit_result(method):
    """Keep the active snapshot current after optional diagnostics are added."""
    @wraps(method)
    def wrapped(self, *args, **kwargs):
        """Validate the active fit before computing diagnostics and save the updated result."""
        if not self._fit_in_progress and self.active_fit_result is not None:
            self.validate_fit_result()
        value = method(self, *args, **kwargs)
        if not self._fit_in_progress:
            self._save_active_fit_result()
        return value
    return wrapped


class KineticsFitterGeneral:

    """
    A class used to handle kinetics data both for solution-based and surface-based experiments.
    """

    # Preparation state is retained when starting a new fit and included when
    # restoring one. The archive contains fitting state, not copies of the fitter.
    _fit_context_attributes = (
        'Kd_ss', 'Kd1_ss', 'Kd2_ss', 'fraction_site1_ss', 'sigma_ss',
        'Smax_upper_bound_factor', 'signal_ss', 'lig_conc_lst_per_id',
        'smax_guesses_unq', 'smax_guesses_shared', 'params_guess',
        'unq_prot_conc', 'signal_ss_per_protein', 'lig_conc_per_protein',
        'steady_state_excluded',
    )
    _fit_output_attributes = (
        'model', 'fit_model', 'fit_settings', 'signal_ss_fit', 'signal_assoc_fit',
        'fit_data_fingerprint', 'fit_parameter_count', '_one_site_traces',
        'signal_disso_fit', 'fit_params_kinetics', 'fit_params_ss',
        'fit_params_kinetics_correlation', 'fit_params_ss_correlation',
        'fit_params_kinetics_bounds', 'fit_params_ss_bounds',
        'fit_params_kinetics_error', 'fit_params_kinetics_ci95', 'df_fit_ci95_details',
        'fitted_params_boundaries', 'params', 'p0', 'low_bounds', 'high_bounds',
        'Kd', 'Kd1', 'Kd2', 'k_off', 'k_off1', 'k_off2', 'k_on', 'k_c', 'k_rev', 'k_a2', 'k_d2',
        'Smax', 'fraction_site1', 'signal_ratio', 'shared_smax', 'fixed_t0',
        'fit_ktr', 'fit_sigma', 'fit_signal_ratio', 'smax_param_start',
        'disso_lst_subset', 'time_disso_lst_subset',
        'heterogeneous_ligand_grid_search', 'best_Kd1_grid', 'best_Kd2_grid',
        'k_obs', 'k_obs_per_prot', 'k_obs_1', 'k_obs_2',
        'k_obs_1_err', 'k_obs_2_err', 'k_obs_1_per_prot', 'k_obs_2_per_prot',
    )
    _loo_output_attributes = (
        'df_fit_loo', 'df_fit_loo_details', 'ktr_loo', 'ktr_loo_means', 'ktr_loo_stds',
    ) + tuple(
        f'{name}_loo{suffix}'
        for name in (
            'Kd', 'Kd1', 'Kd2', 'k_off', 'k_off1', 'k_off2', 'k_on', 'k_c',
            'k_rev', 'fraction_site1', 'sigma', 'signal_ratio', 'k_a2', 'k_d2',
        )
        for suffix in ('', '_mean', '_std')
    )

    _fit_output_attributes += _loo_output_attributes

    def __init__(self):
        """
        Initialize the KineticsFitterGeneral instance.

        Attributes
        ----------
        signal_ss_fit : list of numpy.ndarray or None
            Fitted steady state signals.
        signal_assoc_fit : list of numpy.ndarray or None
            Fitted association kinetics signals.
        signal_disso_fit : list of numpy.ndarray or None
            Fitted dissociation kinetics signals.
        fit_params_kinetics : pandas.DataFrame or None
            Fitted parameters for the association / dissociation kinetics.
        fit_params_ss : pandas.DataFrame or None
            Fitted parameters for the steady state.
        fit_params_kinetics_correlation : pandas.DataFrame or None
            Correlation matrix of the fitted kinetics parameters.
        fit_params_ss_correlation : pandas.DataFrame or None
            Correlation matrix of the fitted steady-state parameters.
        fit_params_kinetics_bounds : pandas.DataFrame or None
            Name, value and fitting bounds of each fitted kinetics parameter (surface fits only).
        fit_params_ss_bounds : pandas.DataFrame or None
            Name, value and fitting bounds of each fitted steady-state parameter.
        fitted_params_boundaries : pandas.DataFrame or None
            DataFrame with fitting boundaries and fitted parameters.
        params : numpy.ndarray or None
            Parameters used for fitting.
        low_bounds : numpy.ndarray or None
            Lower bounds for fitting parameters.
        high_bounds : numpy.ndarray or None
            Upper bounds for fitting parameters.
        fit_results : dict of str to dict
            Latest snapshots keyed by model, plus explicitly named snapshots.
        fit_result_history : dict of str to list of dict
            Successful snapshots for each model and argument combination.
            Refitting the same configuration replaces that configuration only.
        active_fit_result : str or None
            Key of the result currently exposed through the fitting attributes.
        """
        # This function contains AI-generated changes (PR #19).

        self.signal_ss_fit = None  # Steady state fitted signal
        self.signal_assoc_fit = None  # Association kinetics fitted signal
        self.signal_disso_fit = None  # Dissociation kinetics fitted signal
        self.fit_params_kinetics = None  # Fitted parameters for the association / dissociation kinetics
        self.fit_params_ss = None  # Values of the fitted parameters - steady state
        self.fit_params_kinetics_correlation = None  # Correlation of the fitted kinetics parameters
        self.fit_params_ss_correlation = None  # Correlation of the fitted steady-state parameters
        self.fit_params_kinetics_bounds = None  # Values and bounds of the fitted kinetics parameters
        self.fit_params_ss_bounds = None  # Values and bounds of the fitted steady-state parameters
        self.fitted_params_boundaries = None  # DataFrame with fitting boundaries and fitted parameters
        self.params = None  # Parameters used for fitting
        self.low_bounds = None  # Lower bounds for fitting parameters
        self.high_bounds = None  # Upper bounds for fitting parameters
        self.fit_results = {}
        self.fit_result_history = {}
        self.active_fit_result = None
        self._fit_in_progress = False

    def _capture_fit_state(self):
        """Copy the available fit outputs and their input context into an independent snapshot."""
        attributes = self._fit_output_attributes + self._fit_context_attributes
        return copy.deepcopy({name: getattr(self, name) for name in attributes
                              if hasattr(self, name)})

    def _restore_fit_state(self, state):
        """Replace current outputs and context with a private copy of the saved state."""
        for name in self._fit_output_attributes + self._fit_context_attributes:
            self.__dict__.pop(name, None)
        self.__dict__.update(copy.deepcopy(state))

    def _clear_active_fit_state(self):
        """Reset fit outputs before fitting a new model while retaining its input context."""
        for name in self._fit_output_attributes:
            self.__dict__.pop(name, None)
        self.clear_fittings()

    def _save_active_fit_result(self):
        """Refresh the active snapshot only if its inputs still match the fitted data."""
        if self.active_fit_result is None:
            return
        try:
            self.save_fit_result()
        except _StaleFitError:
            # Keep the original snapshot intact and allow a fresh fit or restore.
            return

    def save_fit_result(self, name=None, **fit_arguments):
        """Save an independent snapshot of the active fit and return its key.

        Parameters
        ----------
        name : str, optional
            Custom key, for example 'one_site_shared_smax'. Defaults to the
            active result's key. Existing entries at that key are replaced.
        **fit_arguments
            Arguments used for the active fit, for example shared_smax=True,
            fixed_t0=False or time_limit=100. Supplied values are checked
            against the fitted configuration. All actual arguments, including
            defaults, are saved even when none are supplied here. A mismatch
            raises ValueError; unknown argument names raise TypeError.

        Notes
        -----
        Snapshots contain fitted signals, tables, errors, correlations, bounds,
        initial guesses, settings and any calculated LOO/CI diagnostics. They
        live in memory on this fitter; this does not write a file.

        Each distinct argument combination is retained in fit_result_history.
        Use ``restore_fit_result(model, **fit_arguments)`` to select a configuration
        or ``restore_fit_result(name)`` to load an explicitly named version.
        """
        if self.active_fit_result is None:
            raise ValueError('No active fit result to save. Run a fit first.')
        key = self.active_fit_result if name is None else name
        if not isinstance(key, str) or not key:
            raise ValueError('The fit result name must be a non-empty string.')
        self.validate_fit_result()
        self._validate_fit_arguments(self.fit_settings, fit_arguments)
        snapshot = self._capture_fit_state()
        if self.fit_params_ss is not None and self.fit_params_kinetics is None:
            # Standalone association rates do not belong to the equilibrium model.
            snapshot.pop('k_obs', None)
        # The next fit may already have assigned its own exclusions. Only a
        # newly completed fit can change which curves produced these predictions.
        if not self._fit_in_progress and self.fit_params_ss is not None:
            active = self.fit_results.get(self.active_fit_result, {})
            if 'steady_state_excluded' in active:
                snapshot['steady_state_excluded'] = copy.deepcopy(active['steady_state_excluded'])
        history = self.fit_result_history.setdefault(self.fit_model, [])
        for i, saved in enumerate(history):
            if _matching_fit_settings(saved['fit_settings'], self.fit_settings):
                history[i] = copy.deepcopy(snapshot)
                break
        else:
            history.append(copy.deepcopy(snapshot))
        self.fit_results[key] = snapshot
        return key

    @staticmethod
    def _validate_fit_arguments(settings, arguments):
        """Reject unknown arguments and values that differ from the saved fit settings."""
        for name, value in arguments.items():
            if name not in settings:
                raise TypeError(f'Unknown fit argument: {name!r}')
            if not _same_fit_argument(settings[name], value):
                raise ValueError(
                    f'{name}={value!r} differs from the fitted value '
                    f'{settings[name]!r}. Run a new fit to change its arguments.')

    def _select_fit_result(self, name, fit_arguments):
        """Select a saved snapshot without changing the active result or archive."""
        if name not in self.fit_results and name not in self.fit_result_history:
            raise KeyError(f'Unknown fit result: {name!r}')

        if fit_arguments and name in self.fit_result_history:
            history = self.fit_result_history[name]
            for argument in fit_arguments:
                if argument not in history[-1]['fit_settings']:
                    raise TypeError(f'Unknown fit argument: {argument!r}')
            matches = [saved for saved in history
                       if _matching_fit_settings(saved['fit_settings'], fit_arguments)]
            if not matches:
                raise ValueError(f'No saved fit for {name!r} matches {fit_arguments!r}.')
            if len(matches) > 1:
                raise ValueError(
                    f'Multiple saved fits for {name!r} match {fit_arguments!r}. '
                    'Specify more fitting arguments or restore a named result.')
            return matches[0]
        state = self.fit_results[name]
        self._validate_fit_arguments(state['fit_settings'], fit_arguments)
        return state

    def _validate_fit_data(self, state, current_fingerprint=None):
        """Raise ValueError if the saved fingerprint is absent or differs from the current data."""
        fingerprint = state.get('fit_data_fingerprint')
        if fingerprint is None:
            raise _StaleFitError('Saved fit has no data fingerprint. Run the fit again before using it.')
        if fingerprint != (current_fingerprint or fitting_data_fingerprint(self)):
            raise _StaleFitError(
                'Fitting data have changed since this result was fitted. '
                'Restore the original traces, times, concentrations, grouping and trimming, or run a new fit.')

    def validate_fit_result(self, name=None, **fit_arguments):
        """Check that a saved or active fit belongs to this fitter's current data.

        Returns True for a matching dataset. Raises ValueError for changed data
        or missing validation metadata, without modifying the result or archive.
        Name and fitting arguments select results as in restore_fit_result().
        With no name, validates the active result.
        """
        if name is None:
            if self.active_fit_result is None:
                raise ValueError('No active fit result to validate. Run a fit first.')
            self._validate_fit_arguments(self.fit_settings, fit_arguments)
            state = vars(self)
        else:
            state = self._select_fit_result(name, fit_arguments)
        self._validate_fit_data(state)
        return True

    def restore_fit_result(self, name, **fit_arguments):
        """Restore a saved result for plotting, export or further diagnostics.

        Switching to another result saves changes to the current one first.
        Restoring the active result discards its unsaved edits. Restored arrays
        and tables are copied, so editing them cannot change the saved snapshot.
        Raises KeyError if ``name`` has not been saved on this fitter.
        Changed traces, times, concentrations, grouping or trimming raise ValueError
        before the active result or archive is changed.

        Parameters
        ----------
        name : str
            Model key or explicitly saved name.
        **fit_arguments
            Select a saved configuration of this model, for example
            shared_smax=True and fixed_t0=False. Unspecified arguments may be
            omitted if the selection is unique. Raises ValueError when no
            configuration matches or the selection is ambiguous. With no
            arguments, restores the latest snapshot at the given key.
        """
        state = self._select_fit_result(name, fit_arguments)
        self._activate_snapshot(name, state, replace=bool(fit_arguments))

    def _activate_snapshot(self, name, state, *, replace):
        """Validate and activate a particular saved result, even if a model key was reused."""
        self._validate_fit_data(state)
        if name != self.active_fit_result or replace:
            self._save_active_fit_result()
        self._restore_fit_state(state)
        self.active_fit_result = name
        if replace:
            self.fit_results[name] = copy.deepcopy(state)

    def compare_saved_fits(self, names=None, sort_by=None):
        """Compare saved fits of the same observations, optionally sorted by BIC.

        Parameters
        ----------
        names : sequence of str or str, optional
            Saved result keys/names to compare. With None, include each stored
            model/argument configuration once, without duplicating named aliases.
        sort_by : str or None, optional
            With None (default), preserve the selected result order. With 'BIC',
            sort by increasing BIC, preserving order for equal scores.

        Returns
        -------
        pandas.DataFrame
            Model, Fit settings, Parameter count, Reduced χ² and BIC columns,
            indexed by Result. Lower BIC is preferred. Surface fits also include
            ``C50`` in µM, with a missing value for dissociation alone.
            For bivalent analytes, ``C50`` is Kd1 / 2 and ``C50_surface``
            gives the half-occupancy concentration in µM for each fitted Rmax.
            Other surface models leave ``C50_surface`` empty.
            Empty archives return an empty table with the same columns.

        Notes
        -----
        Fits are unweighted: reduced chi squared is RSS/(n-k), assuming unit
        observation variance. BIC is n*log(RSS/n) + k*log(n). k counts all free
        parameters, including amplitudes, offsets and per-trace parameters. n is the actual
        fitted point count. Requires n > k, finite predictions, unchanged input
        data and identical fitted observations/time ranges across selected fits.
        This method does not refit or restore any result.
        """
        if sort_by not in (None, 'BIC'):
            raise ValueError("sort_by must be None or 'BIC'.")
        if names is None:
            selected = [(f'{model} [{i + 1}]', state)
                        for model, history in self.fit_result_history.items()
                        for i, state in enumerate(history)]
        else:
            if isinstance(names, str):
                names = [names]
            selected = [(name, self._select_fit_result(name, {})) for name in names]

        rows = []
        observation_fingerprint = None
        current_fingerprint = fitting_data_fingerprint(self)
        for name, state in selected:
            self._validate_fit_data(state, current_fingerprint)
            rss, n, fingerprint = saved_fit_residuals(self, state)
            if observation_fingerprint is not None and fingerprint != observation_fingerprint:
                raise ValueError(
                    'Saved fits use different observations or time ranges. '
                    'Select results fitted to the same observations using names.')
            observation_fingerprint = fingerprint
            k = state.get('fit_parameter_count')
            if k is None:
                raise ValueError(f'Saved fit {name!r} has no parameter count. Run the fit again.')
            redchi, bic = saved_fit_statistics(rss, n, k)
            rows.append({
                'Result': name, 'Model': state['fit_model'],
                'Fit settings': copy.deepcopy(state['fit_settings']),
                'Parameter count': k, 'Reduced χ²': redchi, 'BIC': bic,
            })
        columns = ['Result', 'Model', 'Fit settings', 'Parameter count', 'Reduced χ²', 'BIC']
        comparison = pd.DataFrame(rows, columns=columns).set_index('Result')
        for column in ('C50', 'C50_surface'):
            if column in self._fit_output_attributes:
                comparison[column] = [copy.deepcopy(state.get(column)) for _, state in selected]
        return comparison if sort_by is None else comparison.sort_values('BIC', kind='stable')

    def clear_fittings(self):
        """
        Clear active fitting results, retaining the saved model snapshots.

        Resets all fitted signal arrays and parameter dataframes to None.
        Outside a fit, saves the active result before clearing it.

        Returns
        -------
        None
        """
        # This function contains AI-generated changes (PR #19).
        if not self._fit_in_progress:
            self._save_active_fit_result()
            self.active_fit_result = None
            for name in self._fit_output_attributes:
                self.__dict__.pop(name, None)
        self.signal_ss_fit = None  # Steady state fitted signal
        self.signal_assoc_fit = None  # Association kinetics fitted signal
        self.signal_disso_fit = None  # Association kinetics fitted signal
        self.fit_params_kinetics = None  # Fitted parameters for the association / dissociation kinetics
        self.fit_params_ss = None  # Values of the fitted parameters - steady state
        self.fit_params_kinetics_correlation = None
        self.fit_params_ss_correlation = None
        self.fit_params_kinetics_bounds = None
        self.fit_params_ss_bounds = None
        self.fit_params_kinetics_error = None
        self.fit_params_kinetics_ci95 = None
        self.__dict__.pop('df_fit_ci95_details', None)
        self.fitted_params_boundaries = None
        self.params = None
        self.low_bounds = None
        self.high_bounds = None

        return None

    def _finalize_fit(self):
        """Record derived results before the public fit is saved."""
        self._store_parameter_bounds()

    def _store_parameter_bounds(self):
        """
        Store the name, value and bounds of each parameter of the fit just run.

        Names come from the correlation matrix, which follows the order of the
        parameter vector. Solution fits have none, so nothing is stored.

        Returns
        -------
        None
            Sets fit_params_ss_bounds after a steady-state fit, or
            fit_params_kinetics_bounds after a kinetics fit, to a DataFrame with one
            row per parameter and the columns Parameter, Value, Lower bound and
            Upper bound.
        """
        table = 'fit_params_ss' if self.fit_model.startswith('steady_state') else 'fit_params_kinetics'
        corr = getattr(self, table + '_correlation')
        if corr is not None:
            setattr(self, table + '_bounds', pd.DataFrame({
                'Parameter': corr.columns,
                'Value': self.params,
                'Lower bound': self.low_bounds,
                'Upper bound': self.high_bounds,
            }))

    @update_fit_result
    def create_fitting_bounds_table(self):
        """
        Create a dataframe with the fitting bounds and the fitted parameters.

        Uses the class attributes params, low_bounds and high_bounds to create
        a DataFrame with fitting boundaries.

        Returns
        -------
        None
            Updates the fitted_params_boundaries attribute with a DataFrame.
        """
        df = pd.DataFrame({
            'Fitted_parameter_value': self.params,
            'Lower_limit_for_fitting': self.low_bounds,
            'Upper_limit_for_fitting': self.high_bounds
        })

        self.fitted_params_boundaries = df

        return None
