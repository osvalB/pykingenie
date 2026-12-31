"""Manage experiments and kinetic analyses through the analyzer API."""

from collections import Counter
from copy import copy
from .surface_selection import (
    allocate_sample_ids, available_sample_id, combine_surface_selections, inferred_sample_ids,
    prepare_sample_rows, validate_trim_time, _TO_MICROMOLAR, _DOSE_COLUMN,
)
from dataclasses import replace
from fractions import Fraction
from functools import partial
from typing import Literal
import warnings

import pandas as pd
import numpy as np

from .fitter_surface import KineticsFitter, _kd_values
from .fitter_solution import KineticsFitterSolution
from .qc import (
    PreFitQCConfig, PostFitQCConfig, PostErrorQCConfig,
    _DEFAULT_PREFIT_QC, _DEFAULT_POSTFIT_QC, _DEFAULT_POSTERROR_QC,
)

from .utils.observations import phase_edges, phase_origin
from .utils.processing import get_plotting_df
from .utils.fit_results import _validate_active_result
from .utils.fitting_surface import _UnidentifiableAssociation
from .utils.quality_checks import (
    association_equilibria, dissociation_baseline_flags, dissociation_decays,
    dissociation_dose_order, flagged_curves, _rising_dissociation_flags, _weak_association_flags, _combined_flag,
    inter_step_jumps, kinetics_fit_errors, loo_coverage, loo_influence, loo_robustness,
    plateau_saturation, posterror_summary, rss_precision, steady_state_fit_errors,
)

from .solution_exp import SolutionBasedExp
from .surface_exp import SurfaceBasedExperiment
from .surface_results import SurfaceResults, _unavailable


# Per-group amplitudes and shared parameters, before optional cooperativity.
_STEADY_STATE_COUNTS = {
    'one_to_one': (1, 1),
    'two_to_one': (2, 1),
    'two_to_one_heterogeneous_ligand': (1, 3),
    'heterogeneous_ligand': (1, 3),
}


def _inferred_filename(name, fit):
    """Only an unedited filename used as the registration key may move."""
    if (isinstance(fit, KineticsFitter) and name is not None
            and name == fit.sample_id == fit._inferred_sample_id):
        return fit._sample_id_base or name
    return None


def _validate_explicit_cycles(data, cycles, assoc_times, disso_times):
    """Reject overlapping injection windows on different sensors in one explicit cycle."""
    selected = data["Select"] & (data["Concentration_micromolar"] > 0) & data["Cycle_ID"].notna()
    latest = {}
    for row in sorted(data.index[selected], key=lambda i: phase_origin(assoc_times[i])):
        sample = data.at[row, "SampleID"]
        sensor = data.at[row, "Sensor"]
        experiment, cycle = cycles[row]
        key = (sample, experiment, cycle)
        start, end = phase_edges(assoc_times[row])
        _, wash_end = phase_edges(disso_times[row])
        if wash_end is not None:
            end = max(end, wash_end)

        # Retain the furthest end so a shorter trace cannot hide an overlap.
        if key in latest:
            previous_end, previous_sensor = latest[key]
            if sensor != previous_sensor and start < previous_end:
                raise ValueError(
                    f"Cycle_ID {cycle} for sample {sample!r} in experiment {experiment!r} "
                    f"has overlapping injections on sensors {previous_sensor!r} and {sensor!r}. "
                    "Use a separate Cycle_ID for each independent sensor or omit Cycle_ID "
                    "to infer cycles from the acquisition steps."
                )
            if end <= previous_end:
                continue
        latest[key] = (end, sensor)


# Added with AI assistance.
def _updated_qc_config(current, config, default, changes):
    """Resolve a QC configuration and apply field overrides.

    Parameters
    ----------
    current : PreFitQCConfig, PostFitQCConfig, PostErrorQCConfig, or False
        Active configuration or the disabled flag.
    config : PreFitQCConfig, PostFitQCConfig, PostErrorQCConfig, bool, or None
        Replacement configuration, True for defaults, False to disable QC, or
        None to retain the active configuration.
    default : PreFitQCConfig, PostFitQCConfig or PostErrorQCConfig
        Default settings and expected configuration type.
    changes : dict
        Configuration field names and replacement values.

    Returns
    -------
    PreFitQCConfig, PostFitQCConfig, PostErrorQCConfig, or False
        Resolved configuration with the overrides applied, or False if disabled.
    """
    if config is False and changes:
        raise ValueError("Pass False alone to disable QC")
    if config is None:
        config = default if current is False and changes else current
    if config is False:
        return False
    if config is True:
        config = default
    if not isinstance(config, type(default)):
        raise TypeError(f"config must be a {type(default).__name__} or a boolean")
    return replace(config, **changes) if changes else config


# Added with AI assistance.
def _dissociation_fraction_flag(curves):
    """Score the highest dose in these curves, accepting any replicate above threshold."""
    top = curves[curves['Concentration [µM]'] == curves['Concentration [µM]'].max()]
    if top['Dissociated fraction'].isna().all():
        return 'not_evaluated'
    return 'pass' if top['Above threshold'].any() else 'warn'


def _bound_failures(fitter, near, *, upper_limit=False):
    """Identify near-bound parameters that fail QC for the active surface model.

    The primary interaction must be resolved in both bivalent and induced
    fits, even when dissociation is small. Their secondary rates still
    appear as binding parameters in the diagnostic table.
    """
    model = getattr(fitter, 'fit_model', None)
    if model == 'bivalent_analyte_association_and_dissociation':
        return near['Parameter'].str.split().str[0].isin(('Kd1', 'k_off1'))
    if model in ('one_site_if_assoc_and_disso', 'one_site_if_variable_signal'):
        return near['Parameter'].str.split().str[0].isin(('k_on', 'k_off'))

    is_limit = upper_limit & near['Parameter'].str.startswith(('Kd', 'k_off')) & (near['Near bound'] == 'lower')
    return near['Binding'] & ~is_limit


def _bound_reasons(fitter, table, *, upper_limit=False, diagnostics=False):
    """Keep individual bound decisions consistent with the model's verdict."""
    fail, warn = [], []
    near = table.dropna(subset='Near bound')
    fails = _bound_failures(fitter, near, upper_limit=upper_limit)
    for parameters, reasons in ((near[fails], fail), (near[~fails], warn)):
        if len(parameters):
            # 'Smax (0.1 µM, 1)' -> 'Smax', as there can be one per curve
            names = parameters['Parameter'].str.split().str[0].unique()
            reasons.append(f"at a fitting bound: {', '.join(names)}")
    if diagnostics:
        table['Flag'] = 'pass'
        table.loc[near.index, 'Flag'] = np.where(fails, 'fail', 'warn')
    return fail, warn


def _postfit_flag(fail, warn):
    return 'fail' if fail else 'warn' if warn else 'pass'


def _rmse_decision(config, scored, flagged, units):
    """Apply the same fraction rule to scored kinetic curves or steady-state groups."""
    if not scored:
        return 'not_evaluated', 'the fit error could not be evaluated'
    fraction = config.rmse_min_flagged_curve_fraction
    amount = 'half' if fraction == 0.5 else f'{fraction * 100:g}%'
    fail = config.rmse_fail_threshold_percent
    if fail is not None and flagged.count('fail') / scored >= fraction:
        return 'fail', f'fit error above {fail:g}% in at least {amount} of the {units}'
    if len(flagged) / scored >= fraction:
        warn = config.rmse_warn_threshold_percent
        return 'warn', f'fit error of at least {warn:g}% in at least {amount} of the {units}'
    return 'pass', None


_DEFAULT_TRIM = object()


class KineticsAnalyzer(SurfaceResults):
    """Coordinate experiment storage, fitting, and result access."""

    # Class defaults also cover analyzers saved before QC settings were introduced.
    _prefit_qc = _DEFAULT_PREFIT_QC
    _postfit_qc = _DEFAULT_POSTFIT_QC
    _posterror_qc = _DEFAULT_POSTERROR_QC

    def __init__(self, *, prefit_qc: PreFitQCConfig | bool | None = True,
                 postfit_qc: PostFitQCConfig | bool | None = True,
                 posterror_qc: PostErrorQCConfig | bool | None = True):
        """Initialize the KineticsAnalyzer instance.

        Parameters
        ----------
        prefit_qc : PreFitQCConfig, bool, or None, optional
            Surface pre-fit settings. Omit or pass True or None to use the default
            settings. Pass False to disable pre-fit QC.
        postfit_qc : PostFitQCConfig, bool, or None, optional
            Surface post-fit settings. Omit or pass True or None to run post-fit QC
            with the default settings. Pass False to disable post-fit QC.
        posterror_qc : PostErrorQCConfig, bool, or None, optional
            Settings for checks of calculated uncertainty. False disables these
            checks. Both reuse existing LOO estimates or RSS profiles.

        Attributes
        ----------
        experiments : dict
            Dictionary of experiment objects with experiment names as keys.
        experiment_names : list
            List of experiment names.
        fittings : dict
            Dictionary of fitting objects with fitting names as keys.
        fittings_names : list
            List of fitting names.

        Returns
        -------
        None
        """
        self.experiments      = {}
        self.experiment_names = []
        self.fittings         = {}
        self.fittings_names   = []
        self._postfit_qc_results = {}
        self.last_invalidation = {"removed": [], "warnings": []}
        self.set_prefit_qc(prefit_qc)
        self.set_postfit_qc(postfit_qc)
        self.set_posterror_qc(posterror_qc)

    @property
    def prefit_qc(self) -> PreFitQCConfig | Literal[False]:
        """Get the current surface pre-fit QC settings.

        Returns
        -------
        PreFitQCConfig or False
            The active settings, or False when pre-fit QC is disabled.
        """
        return self._prefit_qc

    @property
    def postfit_qc(self) -> PostFitQCConfig | Literal[False]:
        """Get the current surface post-fit QC settings.

        Returns
        -------
        PostFitQCConfig or False
            The active settings, or False when post-fit QC is disabled.
        """
        return self._postfit_qc

    @property
    def postfit_qc_results(self) -> dict:
        """Post-fit QC verdicts from the latest steady-state or kinetic submission.

        The dictionary is empty until a submission runs post-fit QC. Changing
        the post-fit settings clears previous verdicts. Use
        ``classify_steady_state_fits()`` or ``classify_kinetics_fits()`` to evaluate
        existing active fits without replacing these verdicts.

        Returns
        -------
        dict of str to dict
            Verdicts by fitting name. Each verdict contains a flag and its reasons.
        """
        return getattr(self, '_postfit_qc_results', {})

    # Added with AI assistance.
    def set_prefit_qc(self, config: PreFitQCConfig | bool | None = None,
                      **changes) -> PreFitQCConfig | Literal[False]:
        """Set the surface pre-fit QC configuration.

        Parameters
        ----------
        config : PreFitQCConfig, bool, or None, optional
            Replacement settings. True selects the defaults. False disables the
            check. None uses the current settings as the starting point.
        **changes : dict
            Pre-fit configuration fields and replacement values. Overrides apply
            to the supplied or current settings. When QC is disabled, overrides
            start from the defaults. Pass False by itself to disable QC.

        Returns
        -------
        PreFitQCConfig or False
            The settings installed on the analyzer, or False if disabled.
        """
        self._prefit_qc = _updated_qc_config(self.prefit_qc, config, _DEFAULT_PREFIT_QC, changes)
        return self._prefit_qc

    # Added with AI assistance.
    def set_postfit_qc(self, config: PostFitQCConfig | bool | None = None,
                       **changes) -> PostFitQCConfig | Literal[False]:
        """Set the surface post-fit QC configuration.

        Changing the settings clears the stored verdicts.

        Parameters
        ----------
        config : PostFitQCConfig, bool, or None, optional
            Replacement settings. True selects the defaults. False disables the
            check. None uses the current settings as the starting point.
        **changes : dict
            Post-fit configuration fields and replacement values. Overrides apply
            to the supplied or current settings. When QC is disabled, overrides
            start from the defaults. Pass False by itself to disable QC.

        Returns
        -------
        PostFitQCConfig or False
            The settings installed on the analyzer, or False if disabled.
        """
        updated = _updated_qc_config(self.postfit_qc, config, _DEFAULT_POSTFIT_QC, changes)
        if updated != self.postfit_qc:
            self._postfit_qc_results = {}
        self._postfit_qc = updated
        return self._postfit_qc

    @property
    def posterror_qc(self) -> PostErrorQCConfig | Literal[False]:
        """Settings for uncertainty checks, or False when disabled."""
        return self._posterror_qc

    def set_posterror_qc(self, config: PostErrorQCConfig | bool | None = None,
                         **changes) -> PostErrorQCConfig | Literal[False]:
        """Update uncertainty checks without changing any fit or post-fit verdict.

        Pass a PostErrorQCConfig, True for defaults, or False to disable checks.
        LOO coverage and CV use percentages. LOO influence and RSS interval
        widths use fold ratios.
        """
        self._posterror_qc = _updated_qc_config(self.posterror_qc, config, _DEFAULT_POSTERROR_QC, changes)
        return self._posterror_qc

    def __copy__(self):
        """Transient analysis views share experiments without owning them."""
        view = type(self).__new__(type(self))
        vars(view).update(vars(self))
        return view

    def __setstate__(self, state):
        """Reconnect source tracking when restoring an analyzer."""
        vars(self).update(state)
        for experiment in self.experiments.values():
            if isinstance(experiment, SurfaceBasedExperiment):
                experiment._register_analyzer(self)

    def _sensors_changed(self, experiment, sensors):
        names = {name for name, run in self.experiments.items() if run is experiment}
        if names:
            self._invalidate_surface_results(names, sensors)

    def _invalidate_surface_results(self, experiments, sensors=None):
        """Only generated fits depending on the modified inputs become obsolete."""
        removed = [
            name for name, fit in self.fittings.items()
            if any(run in experiments and (sensors is None or sensor in sensors)
                   for run, sensor in getattr(fit, "surface_sources", ()))
        ]
        self.last_invalidation = {"removed": removed, "warnings": []}
        if removed:
            for name in removed:
                del self.fittings[name]
                self.postfit_qc_results.pop(name, None)
            self.fittings_names = list(self.fittings)
            self.last_invalidation["warnings"] = self._refresh_after_batch(invalidated=True)

    def _refresh_after_batch(self, *, invalidated=False):
        """Report a stale neighbor without undoing completed operations."""
        try:
            self._refresh_kinetic_table()
        except ValueError as exc:
            if invalidated:
                self.fit_params_kinetics_all = self.fit_params_kinetics_all.iloc[:0].copy()
                outcome = "Cleared the combined kinetic table"
            else:
                outcome = "Previous combined kinetic table retained"
            message = f"{outcome} because refresh failed. {exc}"
            warnings.warn(message, stacklevel=3)
            return [message]
        return []

    def delete_experiment(self, experiment_names):
        """
        Delete experiment(s) from the analyzer.

        Parameters
        ----------
        experiment_names : str or list of str
            Name(s) of the experiment(s) to delete.
        """

        if not isinstance(experiment_names, list):
            experiment_names = [experiment_names]

        for experiment_name in experiment_names:

            if experiment_name in self.experiment_names:

                del self.experiments[experiment_name]
                self.experiment_names.remove(experiment_name)

        self._invalidate_surface_results(set(experiment_names))

        return None

    def add_experiment(self, experiment, experiment_name):
        """
        Add an experiment to the analyzer.

        Parameters
        ----------
        experiment : object
            Experiment instance to add.
        experiment_name : str
            Name of the experiment.
        """
        self.delete_experiment(experiment_name)
        self.experiments[experiment_name] = experiment
        self.experiment_names.append(experiment_name)
        if isinstance(experiment, SurfaceBasedExperiment):
            experiment._register_analyzer(self)

        return None

    def load(self, files, name=None, **options):
        """
        Read input files with the reader their format needs and add the experiment.

        The format of each file is found with ``detect_file_format``; the files
        must form one experiment of one format (for example all the ``.frd``
        files of an Octet run, or one SPR export). Keyword options go to that
        reader, such as ``association_end``, ``concentrations`` or ``info`` for
        SPR text and Carterra exports.

        Parameters
        ----------
        files : str, path-like or list
            Path or paths of one experiment.
        name : str, optional
            Experiment name. By default the Octet run name or the file name,
            numbered if another experiment already uses it. An explicit name
            replaces an experiment of the same name, as ``add_experiment`` does.
        **options
            Passed to the reader (``SprTextExperiment.read_file``,
            ``CarterraExperiment.read_csv`` or ``SurfaceCsvExperiment.read_files``).

        Returns
        -------
        object
            The experiment that was read and added.
        """
        from .loader import load_experiment

        experiment = load_experiment(files, name, taken=self.experiment_names, **options)
        self.add_experiment(experiment, experiment.name)
        return experiment

    def collapse_solution_experiments(self,new_name='Experiment'):

        """
        Useful when many csv files are imported, and each is assigned to a different experiment.
        """

        names = self.experiment_names.copy() # We must force a copy

        xs = self.get_experiment_properties('xs')
        ys = self.get_experiment_properties('ys')

        # Convert each xs, that is a

        xs_all = [item for sub in xs for item in sub]
        ys_all = [item for sub in ys for item in sub]

        no_traces = np.sum(self.get_experiment_properties('no_traces'))

        traces_names = self.get_experiment_properties('traces_names_unique')
        tr_names_all = [item for sub in traces_names for item in sub]

        traces_names_unique = tr_names_all

        conc_dfs = self.get_experiment_properties('conc_df')

        combined = pd.concat(conc_dfs, ignore_index=True,sort=False)

        combined['Trace']      = tr_names_all

        # Delete the experiment column
        combined = combined.drop(columns=['Experiment'])

        # Set the sampleID column values to 'Sample 1'
        combined['SampleID'] = 'Sample 1'

        # Now create a new experiment with the combined data
        solution_experiment = SolutionBasedExp('Experiment','kingenie_csv_solution')

        solution_experiment.xs = xs_all
        solution_experiment.ys = ys_all
        solution_experiment.no_traces = no_traces
        solution_experiment.traces_names = traces_names_unique
        solution_experiment.traces_names_unique = traces_names_unique
        solution_experiment.conc_df = combined
        solution_experiment.traces_loaded = True

        # Delete all previous data
        self.delete_experiment(names)

        # Add the new experiment
        self.add_experiment(solution_experiment, new_name)

        return None

    def init_fittings(self):
        """Reset the stored fittings, their names, and the post-fit QC verdicts.

        Returns
        -------
        None
        """
        self.fittings       = {}
        self.fittings_names = []
        self._postfit_qc_results = {}
        self._refresh_kinetic_table()

        return None

    def _refresh_kinetic_table(self):
        """Keep an already requested table aligned with active results."""
        if hasattr(self, 'fit_params_kinetics_all'):
            self.get_fitting_results()

    def add_fitting(self, fitting, fitting_name):
        """Add a fitting object to the analyzer.

        Parameters
        ----------
        fitting : object
            Fitting object to add.
        fitting_name : str
            Name of the fitting. Provides the sample ID for a surface fitter
            that does not already have one. Declared IDs take precedence over
            CSV filenames regardless of load order. On a collision, earlier
            filename-based fits and their results move to numbered names.

        Returns
        -------
        None
            Stores the fitting under the supplied name and clears any verdict for
            a fitting replaced under that name.

        Raises
        ------
        ValueError
            If an existing results table cannot be refreshed because a fit
            is stale. The registered fits, table and QC verdicts stay intact.
        """
        base = _inferred_filename(fitting_name, fitting)
        existing = self.fittings.get(fitting_name)
        renamed = {}
        if existing is not fitting and base is not None:
            fitting_name = available_sample_id(base, self.fittings)
        elif existing is not fitting and _inferred_filename(fitting_name, existing) is not None:
            # A late declaration can displace several numbered filenames.
            # Use the same allocation order as merge_ligand_conc_df.
            pending = {name: stem for name, fit in self.fittings.items()
                       if (stem := _inferred_filename(name, fit)) is not None}
            reserved = set(self.fittings).difference(pending) | {fitting_name}
            renamed = allocate_sample_ids(pending, reserved)

        # Resolve all keys together so moving A to A (2) cannot overwrite
        # another fit that is moving from A (2) to A (3).
        registry = {renamed.get(name, name): fit for name, fit in self.fittings.items()}
        registry.pop(fitting_name, None)
        registry[fitting_name] = fitting
        if hasattr(self, 'fit_params_kinetics_all'):
            # Validate before changing any IDs, verdicts or cached results.
            proposed = copy(self)
            proposed.fittings = registry
            proposed.fittings_names = list(registry)
            self.fit_params_kinetics_all = proposed.get_fitting_results()

        self._postfit_qc_results = {
            renamed.get(name, name): verdict for name, verdict in self.postfit_qc_results.items()
            if renamed.get(name, name) != fitting_name
        }
        for old, new in renamed.items():
            moved = self.fittings[old]
            moved._sample_id_base = moved._sample_id_base or old
            moved.sample_id = moved._inferred_sample_id = new
        if base is not None:
            fitting._sample_id_base = base
            fitting.sample_id = fitting._inferred_sample_id = fitting_name
        elif isinstance(fitting, KineticsFitter) and fitting.sample_id is None:
            fitting.sample_id = fitting_name
        self.fittings = registry
        self.fittings_names = list(registry)
        return None

    def get_experiment_properties(self, variable, fittings=False):
        """
        Get a list of properties from experiments or fittings.

        Parameters
        ----------
        variable : str
            Name of the property to retrieve.
        fittings : bool, optional
            If True, get from fittings; else from experiments. Default is False.

        Returns
        -------
        list
            List of property values.
        """
        if fittings:
            return [getattr(self.fittings[fitting_name], variable) for fitting_name in self.fittings_names]
        else:
            return [getattr(self.experiments[exp_name], variable) for exp_name in self.experiment_names]

    def merge_ligand_conc_df(self):
        """
        Merge surface concentration tables using the registered experiment names.

        The combined table keeps an Experiment column when multiple runs
        are registered, even if only one contributes rows. The source
        tables retain their original names. Unnamed CSVs get distinct
        filename-based IDs after reserving declared IDs. Keep the injection identifiers
        needed to find the same steps after filtering a source table.

        Returns
        -------
        None
        """
        # Imported names can repeat. Use the same keys as generate_fittings.
        defaults = inferred_sample_ids(self.experiments)
        dfs = []
        for name, exp in self.experiments.items():
            table = exp.ligand_conc_df.assign(Experiment=name)
            if name in defaults:
                table["SampleID"] = defaults[name][0]
            dfs.append(table)
        df = pd.concat(dfs, ignore_index=True)

        # Select every curve, unless an import already marked some (for
        # example from an info sheet's included concentrations).
        if 'Select' in df.columns:
            df['Select'] = df['Select'].astype('boolean').fillna(True).astype(bool)
        else:
            df['Select'] = True

        columns_to_convert     = ["Analyte_location", "Loading_location", "Replicate"]
        df[columns_to_convert] = df[columns_to_convert].apply(lambda col: col.astype(int))

        # Single-cycle sensors have distinct capacities even when they share a sample ID.
        sck_sensor = pd.Series('', index=df.index)
        for name, experiment in self.experiments.items():
            steps = getattr(experiment, 'df_steps', None)
            if steps is not None and 'Type' in steps:
                types = steps['Type'].tolist()
                # A final wash is optional. The preceding wash links the injections.
                if any(types[i:i + 3] == ['ASSOC', 'DISASSOC', 'ASSOC']
                       for i in range(len(types) - 2)):
                    rows = df['Experiment'] == name
                    sck_sensor.loc[rows] = df.loc[rows, 'Sensor']
        keys = [df['SampleID'], df['Experiment'], df['Replicate'], sck_sensor]
        # Multi-cycle simulations can have independent curves at several densities.
        if 'Smax' in df:
            keys.append(df['Smax'])
        groups = pd.MultiIndex.from_arrays(keys)
        df['Smax_ID'] = groups.factorize()[0]

        # Move specified columns to the end
        columns_to_move = ['Analyte_location', 'Loading_location', 'Replicate', 'Experiment']
        for col in columns_to_move:
            if col in df.columns:
                df = df[[c for c in df.columns if c != col] + [col]]

        # Rename the column 'Concentration_micromolar' to '[Analyte] (μM)'
        df = df.rename(columns={'Concentration_micromolar': '[Analyte] (μM)'})

        # A constant column in a filtered table may still select a later
        # injection. Only omit locations that cannot distinguish steps.
        if len(self.experiments) == 1:
            df = df.drop(columns=['Experiment'])
        if (df['Replicate'] == 1).all():
            df = df.drop(columns=['Replicate'])
        for col, field in [('Analyte_location', 'Column_location'),
                           ('Loading_location', 'Loading_location')]:
            if df[col].nunique() != 1:
                continue
            for exp in self.experiments.values():
                steps = getattr(exp, 'df_steps', None)
                if steps is None or 'Type' not in steps or field not in steps:
                    break
                if steps.loc[steps['Type'] == 'ASSOC', field].nunique(dropna=False) > 1:
                    break
            else:
                df = df.drop(columns=[col])

        self.combined_ligand_conc_df = df.copy()

        return None

    def merge_conc_df_solution(self):
        """
        Merge concentration DataFrames from all solution-based experiments.
        
        Parameters
        ----------
        None
        
        Returns
        -------
        None
            Creates a combined_conc_df attribute containing the merged concentration data.
            
        Notes
        -----
        This method combines the concentration DataFrames from all solution-based 
        experiments in the analyzer. It adds a 'Select' column with all values set to True,
        which can be used for filtering data in subsequent analyses.
        """
        # Combine concentration data frames from solution-based experiments
        dfs = [exp.conc_df for exp in self.experiments.values()]
        df  = pd.concat(dfs, ignore_index=True)

        # Add a 'Select' column with all values set to True
        df['Select'] = True

        # Move specified columns to the end
        columns_to_move = ['Experiment']
        for col in columns_to_move:
            if col in df.columns:
                df = df[[c for c in df.columns if c != col] + [col]]

        # Rename the column 'Protein_concentration_micromolar' to '[Protein] (μM)'
        df = df.rename(columns={'Protein_concentration_micromolar': '[Protein] (μM)'})
        # Rename the column 'Ligand_concentration_micromolar' to '[Ligand] (μM)'
        df = df.rename(columns={'Ligand_concentration_micromolar': '[Ligand] (μM)'})

        self.combined_conc_df = df.copy()

        return None

    def _set_surface_fittings(self, generated, *, append):
        """Publish a complete selection and retain QC only for unchanged fittings."""
        retained = {
            name: fit for name, fit in self.fittings.items()
            if name not in generated and (append or not isinstance(fit, KineticsFitter))
        }
        # The table refresh validates retained results only when a table exists.
        if not hasattr(self, 'fit_params_kinetics_all'):
            for name in retained:
                self._validate_surface_result(name)
        previous = self.fittings, self.fittings_names
        self.fittings = {**retained, **generated}
        self.fittings_names = list(self.fittings)
        try:
            self._refresh_kinetic_table()
        except Exception:
            # A retained fit may have changed since its last submission.
            self.fittings, self.fittings_names = previous
            raise
        self._postfit_qc_results = {
            name: verdict for name, verdict in self.postfit_qc_results.items()
            if name in retained
        }

    def generate_fittings(self, df, trim_time=_DEFAULT_TRIM, *, append=False):
        """
        Generate fitting objects for surface-based experiments from a DataFrame.

        Parameters
        ----------
        df : pandas.DataFrame
            Experiment data with one row per injection. An optional
            ``Cycle_ID`` groups injections within an experiment independently
            of ``Smax_ID``. For a given sample and experiment, use distinct
            cycle IDs for sensors whose selected positive-dose injections
            overlap from association start through dissociation end. The
            sensors may share a capacity. When ``Cycle_ID`` is omitted, the
            sensor and acquisition steps identify known single-cycle sequences.
            Keep excluded rows with ``Select=False`` to identify omitted
            leading injections in each explicit cycle.
        trim_time : float, optional
            Seconds, from the start of each association and each dissociation,
            left out of the kinetic fits. For example, 1 leaves out the first
            second of each step, where SPR curves show the bulk refractive index
            spike. The points are kept and plotted, and the models still start
            at the beginning of each step, so the fitted rates are not shifted.
            Defaults to the saved trim for PyKinGenie exports and 0 otherwise.
            Pass 0 explicitly to fit every point. If exports of the same
            sample have different trims, supply one common value to join them.
        append : bool, optional
            By default, replace all stored surface fittings with this selection.
            An empty selection clears them. Pass True to keep fittings for other
            samples. Each newly generated name replaces any fitting with that
            name. Solution fittings with distinct names are retained in both modes.
            Retained active results are checked before replacing any fittings,
            even when no combined results table has been requested.

        Returns
        -------
        list
            List of messages about fitting creation.

        Raises
        ------
        ValueError
            If trim_time is invalid, injection metadata is ambiguous or a cycle combines
            overlapping injections from different sensors.
        """
        if trim_time is not _DEFAULT_TRIM:
            validate_trim_time(trim_time)
        rows = prepare_sample_rows(self, df, allow_empty=True)
        generated, messages = self._build_surface_fittings(rows, trim_time)
        self._set_surface_fittings(generated, append=append)
        return messages

    def prepare_surface_fittings(self, samples, trim_time=_DEFAULT_TRIM, *, datasets=None, preview=True,
                                 steady_state_model="one_to_one", fit_sigma=False,
                                 require_both_phases=False):
        """Validate records or a DataFrame and publish the new fitters atomically.

        Supply exact sample names in datasets to replace only those samples.
        A failed validation or requested preview leaves all old results intact.
        Excluded rows in linked acquisitions are needed to determine restarts.
        The optional paired-phase check is stricter than association-only fitting.
        The returned mapping includes generated and retained names, eligibility
        and per-sample unit conversions. Input rows are never modified.
        """
        if trim_time is not _DEFAULT_TRIM:
            validate_trim_time(trim_time)
        conversions = Counter()
        rows = prepare_sample_rows(self, samples, datasets, conversions=conversions,
                                   require_both_phases=require_both_phases)
        generated, messages = self._build_surface_fittings(rows, trim_time)
        staged = copy(self)
        staged.fittings = generated
        staged.fittings_names = list(generated)
        eligibility = {}
        if preview and self.prefit_qc is not False:
            eligibility = staged._preview_surface(steady_state_model, fit_sigma)
        self._set_surface_fittings(generated, append=datasets is not None)
        return {
            "generated": list(generated),
            "retained": [name for name in self.fittings_names if name not in generated],
            "messages": messages, "prefit": eligibility, "prefit_enabled": self.prefit_qc is not False,
            "conversions": [
                {"sample": sample, "unit": unit, "factor": float(_TO_MICROMOLAR[unit]), "rows": count}
                for (sample, unit), count in conversions.items() if sample in generated
            ],
        }

    def _build_surface_fittings(self, rows, trim_time):
        """Build all requested datasets without publishing a partial batch."""
        if not rows:
            return {}, []
        df = pd.DataFrame(rows).rename(columns={_DOSE_COLUMN: "Concentration_micromolar"})
        # List of messages to be shown in the console
        messages = []

        time_diss_all  =  []
        diss_all       =  []
        time_assoc_all =  []
        assoc_all      =  []
        baseline_all   =  []
        cycle_baselines = {}
        cycles_all     =  []
        acquisitions   = []
        phase_switch_all = []
        association_delays_all = []

        for row in range(len(df)):
            exp = df.at[row, 'Experiment']
            replicate = df.at[row, 'Replicate']
            analyte_loc = df.at[row, 'Analyte_location']
            loading_loc = df.at[row, 'Loading_location']
            sensor = df.loc[row, 'Sensor']

            experiment = self.experiments[exp]
            diss_all.append(experiment.get_step_xy(sensor, loading_loc, analyte_loc, 'DISASSOC', replicate, 'y'))
            assoc_all.append(experiment.get_step_xy(sensor, loading_loc, analyte_loc, 'ASSOC', replicate, 'y'))

            time_diss  = experiment.get_step_xy(sensor, loading_loc, analyte_loc, 'DISASSOC', replicate, 'x')
            time_assoc = experiment.get_step_xy(sensor, loading_loc, analyte_loc, 'ASSOC', replicate, 'x')

            if phase_edges(time_assoc)[0] is None and df.at[row, 'Select'] and df.at[row, 'Concentration_micromolar'] > 0:
                raise ValueError(
                    f"Selected injection on sensor {sensor!r} at analyte location {analyte_loc} "
                    "has no association readings. Exclude it before fitting.")

            get_baseline = getattr(experiment, 'get_dissociation_baseline', None)
            baseline_all.append(get_baseline(sensor, loading_loc, analyte_loc, replicate)
                                if get_baseline is not None else None)

            get_delay = getattr(experiment, '_association_start_delay', None)
            association_delays_all.append(get_delay(sensor, loading_loc, analyte_loc, replicate)
                                          if get_delay is not None else 0.0)
            get_switch = getattr(experiment, '_association_dissociation_switch', None)
            phase_switch_all.append(get_switch(sensor, loading_loc, analyte_loc, replicate)
                                    if get_switch is not None else None)

            cycle = df.loc[row, 'Cycle_ID'] if 'Cycle_ID' in df.columns else None
            cycle_start = getattr(experiment, '_association_cycle_start', None)
            start = cycle_start(loading_loc, analyte_loc, replicate) if cycle_start is not None else None
            acquisition = (exp, sensor, start) if start is not None else None
            # Keep the pre-injection reference independently of the final wash
            # used for the pre-fit below-baseline check.
            if acquisition is not None and acquisition not in cycle_baselines:
                get_origin = getattr(experiment, '_cycle_baseline', None)
                if get_origin is not None:
                    cycle_baselines[acquisition] = get_origin(sensor, start)
            cycles_all.append((exp, cycle) if pd.notna(cycle) else acquisition)
            step = None
            if acquisition is not None:
                step = experiment._association_step_index(loading_loc, analyte_loc, replicate)
            acquisitions.append((acquisition, step))

            time_diss_all.append(time_diss)
            time_assoc_all.append(time_assoc)

        if 'Cycle_ID' in df.columns:
            _validate_explicit_cycles(df, cycles_all, time_assoc_all, time_diss_all)

        # Build the whole selection before changing the active fittings.
        generated = {}
        defaults = inferred_sample_ids(self.experiments)

        def store_fitter(unq, sample_rows, ids, **options):
            """Build from the current observations, either with saved or inferred timing."""
            if trim_time is not _DEFAULT_TRIM:
                options["trim_time"] = trim_time
            fit = KineticsFitter(
                time_assoc_lst=[time_assoc_all[i] for i in ids],
                association_signal_lst=[assoc_all[i] for i in ids],
                lig_conc_lst=sample_rows.loc[ids, 'Concentration_micromolar'].tolist(),
                time_diss_lst=[time_diss_all[i] for i in ids],
                dissociation_signal_lst=[diss_all[i] for i in ids],
                smax_id=sample_rows.loc[ids, 'Smax_ID'].tolist(),
                name_lst=[f"{unq}_id_{smax}" for smax in sample_rows.loc[ids, 'Smax_ID'].unique()],
                **options,
            )

            fit.sample_id = unq
            sources = sample_rows.Experiment.unique()
            if len(sources) == 1 and sources[0] in defaults:
                assigned, base = defaults[sources[0]]
                if assigned == unq:
                    fit._inferred_sample_id = assigned
                    fit._sample_id_base = base
            fit.get_steady_state()
            # Validated rows include omitted injections that determine restarts.
            fit.surface_sources = frozenset(zip(sample_rows.Experiment, sample_rows.Sensor))
            generated[unq] = fit

        def infer_selection(sample_rows, selected):
            """Infer timing from acquisition steps for sources without saved linkage."""
            unq_smax_id = selected["Smax_ID"].unique()
            ids = [row for smax in unq_smax_id
                   for row in selected.index[selected['Smax_ID'] == smax]]
            cycle_indices = {}
            for row in ids:
                cycle = cycles_all[row]
                if cycle is not None:
                    cycle_indices.setdefault(cycle, len(cycle_indices))

            # An excluded injection can lack a first association timestamp.
            # Use step numbers only within a single recorded acquisition.
            cycle_rows = {cycle: [] for cycle in cycle_indices}
            for row in sample_rows.index:
                cycle = cycles_all[row]
                if cycle in cycle_rows:
                    cycle_rows[cycle].append(row)

            step_order = set()
            for cycle, rows in cycle_rows.items():
                if any(phase_edges(time_assoc_all[row])[0] is None for row in rows):
                    sources = {acquisitions[row][0] for row in rows}
                    if len(sources) == 1 and None not in sources:
                        step_order.add(cycle)

            def sort_key(row):
                """Order traces by cycle and then by the first association time within each cycle."""
                cycle = cycles_all[row]
                if cycle in step_order:
                    return cycle_indices[cycle], acquisitions[row][1]
                start, _ = phase_edges(time_assoc_all[row])
                if start is None:
                    start, _ = phase_edges(time_diss_all[row])
                if start is None:
                    raise ValueError("Cannot order an injection without timestamps or acquisition order.")
                return cycle_indices.get(cycle, len(cycle_indices)), start

            ids.sort(key=sort_key)
            time_assoc_lst = [time_assoc_all[i] for i in ids]
            cycle_id = [cycle_indices.get(cycles_all[i]) for i in ids] if cycle_indices else None

            initial_state_traces = []
            cycle_transitions = [None] * len(ids)
            if cycle_indices:
                previous_positive = {}
                acquisition_starts = set()
                for cycle, rows in cycle_rows.items():
                    last_positive = None
                    for row in sorted(rows, key=sort_key):
                        acquisition, step = acquisitions[row]
                        if cycle == acquisition and step == acquisition[-1]:
                            acquisition_starts.add(cycle)
                        if sample_rows.at[row, 'Concentration_micromolar'] > 0:
                            previous_positive[row] = last_positive
                            last_positive = row

                for index, row in enumerate(ids):
                    cycle = cycles_all[row]
                    if cycle is None:
                        continue
                    acquisition, step = acquisitions[row]
                    if not index or cycle_id[index] != cycle_id[index - 1]:
                        missing_prefix = (cycle == acquisition and cycle not in acquisition_starts
                                          and step > acquisition[-1])
                        if missing_prefix or previous_positive[row] is not None:
                            initial_state_traces.append(index)
                        continue

                    previous_row = ids[index - 1]
                    previous_acquisition, previous_step = acquisitions[previous_row]
                    if acquisition is not None and acquisition == previous_acquisition:
                        if step == previous_step + 2:
                            experiment_name, sensor, _ = acquisition
                            get_transition = getattr(self.experiments[experiment_name], '_sck_transition', None)
                            if get_transition is not None:
                                cycle_transitions[index] = get_transition(sensor, step)
                        elif step > previous_step + 2:
                            initial_state_traces.append(index)
                    elif previous_positive[row] != previous_row:
                        initial_state_traces.append(index)

            # Linked injections already have an association head in cycle_transitions.
            # A restart after an omitted injection fits its state at the first reading.
            association_delays = []
            for index, row in enumerate(ids):
                starts_cycle = (cycle_id is None or cycle_id[index] is None or index == 0
                                or cycle_id[index] != cycle_id[index - 1])
                empty = starts_cycle and index not in initial_state_traces
                association_delays.append(association_delays_all[row] if empty else 0.0)
            phase_switches = [phase_switch_all[i] for i in ids]
            origins = [cycle_baselines.get(acquisitions[i][0]) for i in ids]
            return ids, dict(
                is_single_cycle=(cycle_id is not None or any(phase_origin(t) > 1 for t in time_assoc_lst)
                                 or len(time_assoc_lst) == 1),
                dissociation_baselines=[baseline_all[i] for i in ids],
                cycle_baselines=origins if any(origins) else None,
                cycle_id=cycle_id,
                initial_state_traces=initial_state_traces,
                cycle_transitions=cycle_transitions if any(cycle_transitions) else None,
                phase_switches=phase_switches if any(phase_switches) else None,
                association_delays=association_delays if any(association_delays) else None,
            )

        # Preparation retains only positive selections and their linked history.
        for unq, sample_rows in df.groupby("SampleID", sort=False):
            selected = sample_rows[sample_rows["Select"]]
            messages.append("Creating a new fitting object for sample: " + unq)
            names = selected.Experiment.unique()
            if not any(getattr(self.experiments[name], "_export_indices", None) is not None for name in names):
                ids, options = infer_selection(sample_rows, selected)
            else:
                # Keep each file's acquisition order and independent clock.
                # Native runs in a mixed selection still use their own steps.
                parts = []
                for name, source in self.experiments.items():
                    if name not in names:
                        continue
                    block = selected[selected.Experiment == name]
                    restore = getattr(source, "_export_selection", None)
                    if restore is None:
                        parts.append(infer_selection(sample_rows, block))
                    else:
                        parts.append(restore(block, joint=len(names) > 1,
                                             infer=partial(infer_selection, sample_rows, block)))
                if len(parts) == 1:
                    ids, options = parts[0]
                else:
                    ids, options = combine_surface_selections(
                        unq, parts, use_saved_trim=trim_time is _DEFAULT_TRIM)
            store_fitter(unq, sample_rows, ids, **options)

        return generated, messages

    def generate_fittings_solution(self, df):
        """
        Generate fitting objects for solution-based experiments from a DataFrame.

        Parameters
        ----------
        df : pandas.DataFrame
            DataFrame containing experiment data.

        Returns
        -------
        list
            List of messages about fitting creation.
        """

        # List of messages to be shown in the console
        messages          = []

        time_assoc_all =  []
        assoc_all      =  []

        # Reset dataframe index
        df = df.reset_index(drop=True)

        # Find if 'Experiment' is in the data frame column names
        df_colnames     = df.columns
        have_exp_column = 'Experiment'        in df_colnames

        if not have_exp_column:
            exp = self.experiment_names[0]

        # Find which column has the Protein concentration, with the word '[Protein]' and rename it to 'Protein_concentration_micromolar'
        # Find which column has the ligand concentration, with the word '[Ligand]' and rename it to 'Ligand_concentration_micromolar'
        for column in df.columns:
            if '[Protein]' in column:
                df = df.rename(columns={column: 'Protein_concentration_micromolar'})
            if '[Ligand]' in column:
                df = df.rename(columns={column: 'Ligand_concentration_micromolar'})

        for row in range(len(df)):
            if have_exp_column:
                exp = df.loc[row, 'Experiment']

            trace = df.loc[row, 'Trace']

            x = self.experiments[exp].get_trace_xy(trace, 'x')
            y = self.experiments[exp].get_trace_xy(trace, 'y')

            time_assoc_all.append(x)
            assoc_all.append(y)

        # Find same samples with different experiment IDs
        unique_sample = df['SampleID'].unique()

        # Group by sample
        for unq in unique_sample:

            assoc_lst = []

            time_assoc_lst = []

            lig_conc_vec  = []
            prot_conc_vec = []

            ids = df.index[df['SampleID'] == unq].tolist()

            # Choose only the ones that have Select == True
            ids = [i for i in ids if df.loc[i, 'Select']]

            if len(ids) == 0:
                continue

            messages.append("Creating a new fitting object for sample: " + unq)

            assoc_sel = [assoc_all[i] for i in ids]
            time_assoc_sel = [time_assoc_all[i] for i in ids]
            lig_conc       = df.loc[ids, 'Ligand_concentration_micromolar'].tolist()
            prot_conc      = df.loc[ids, 'Protein_concentration_micromolar'].tolist()

            # Append to the lists
            assoc_lst.extend(assoc_sel)
            time_assoc_lst.extend(time_assoc_sel)
            lig_conc_vec.extend(lig_conc)
            prot_conc_vec.extend(prot_conc)

            fit = KineticsFitterSolution(
                name=unq,
                assoc=assoc_lst,
                lig_conc=lig_conc_vec,
                protein_conc=prot_conc_vec,
                time_assoc=time_assoc_lst

            )

            fit.get_steady_state()

            self.add_fitting(fit, unq)

        return messages

    def check_dissociation_fraction(self, threshold=None, *, _fitting_names=None):
        """Check that the highest concentration of each surface fitting dissociates measurably.

        If the signal barely decays during dissociation, k_off (and the Kd derived
        from it) is only an upper limit. Only the highest concentration sets the flag,
        because noise can look like dissociation in curves with a low signal. No fit is
        needed, only generate_fittings. When a dissociation-only fit is active,
        the check also respects its time limit.

        Parameters
        ----------
        threshold : float, optional
            Fraction of the start signal that the highest concentration must lose.
            Omit to use ``postfit_qc.dissociation_fraction_threshold`` (0.05
            by default).
        _fitting_names : iterable of str, optional
            Limit the check to these fitting names. When omitted, check all
            fittings that provide the required data.

        Returns
        -------
        dict of str to dict
            One entry per surface fitting, keyed by fitting name, with:

            - 'flag': 'pass' if the curve with the highest concentration loses more than
              threshold, 'warn' if it does not, 'not_evaluated' if it has no dissociated
              fraction. With replicates of that concentration, one above threshold is
              enough to pass.
            - 'curves': DataFrame with one row per curve and the columns Curve (from 1),
              Concentration [µM], Start signal, End signal, Dissociated fraction (NaN if
              the step is too short or its start signal is not positive) and Above
              threshold (bool). The start and end signals are the medians of up to
              5 measured points at each end, using only finite time-response
              pairs after trim_time.

        Raises
        ------
        ValueError
            If threshold is not between 0 and 1.
        """
        if threshold is None:
            config = self.postfit_qc or _DEFAULT_POSTFIT_QC
            threshold = config.dissociation_fraction_threshold
        if not 0 < threshold < 1:
            raise ValueError("threshold must be a fraction between 0 and 1, got " + repr(threshold))

        results = {}
        names = self.fittings_names if _fitting_names is None else _fitting_names
        for name in names:
            if not isinstance(self.fittings[name], KineticsFitter):
                continue
            try:
                df = self.fittings[name].get_dissociated_fractions()
            except ValueError as error:
                raise ValueError(f"{name}: {error}") from error
            df['Above threshold'] = df['Dissociated fraction'] > threshold
            results[name] = {'flag': _dissociation_fraction_flag(df), 'curves': df}

        return results

    def check_fast_decay(self, min_points=None, min_signal_to_noise=None):
        """
        Check that the highest concentration of each surface fitting does not decay too fast.

        If the signal is lost within a few dissociation points, there is too little data
        to determine k_off. The signal lost is measured from the end of the association,
        so a signal that is gone before the first dissociation point is also detected.
        Only the highest concentration sets the flag. No fit is needed, only
        generate_fittings.

        Use aligned and reference-subtracted data. Correcting the jump between association
        and dissociation hides a very fast decay, because the decay itself is removed as if
        it were a jump. With the default pre-fit QC settings, an uncorrected jump can
        warn if the trace loses at least half its association end. A remaining slow
        phase clears the check when the trace still loses at least 10% of its
        association end after 4 * min_points dissociation points.

        Parameters
        ----------
        min_points : int, optional
            Dissociation points the highest concentration must keep before losing half of
            the signal. Omit to use ``prefit_qc.fast_dissociation_min_points``
            (5 by default).
        min_signal_to_noise : float, optional
            Curves that lose less than this multiple of the noise are not evaluated.
            Omit to use ``prefit_qc.fast_dissociation_min_signal_to_noise``
            (30 by default).

        Returns
        -------
        dict of str to dict
            One entry per surface fitting, keyed by fitting name, with:

            - 'flag': 'warn' if the curve with the highest concentration decays too fast,
              'pass' if it does not, 'not_evaluated' if it loses too little signal or has
              fewer than 10 dissociation points. With replicates of that concentration,
              one that decays too fast is enough to warn.
            - 'curves': DataFrame with one row per curve and the columns Curve (from 1),
              Concentration [µM], Association end and Dissociation end (medians of the last
              5 points of each step), Noise (of the dissociation), Points above half
              (dissociation points before half of the signal is lost, including those left
              out by trim_time; NaN if not evaluated) and Flag (of each curve).

        Raises
        ------
        ValueError
            If min_points is less than 1 or min_signal_to_noise is not positive.
        """
        config = self.prefit_qc or _DEFAULT_PREFIT_QC
        if min_points is None:
            min_points = config.fast_dissociation_min_points
        if min_signal_to_noise is None:
            min_signal_to_noise = config.fast_dissociation_min_signal_to_noise
        if not min_points >= 1:
            raise ValueError("min_points must be at least 1, got " + repr(min_points))
        if not min_signal_to_noise > 0:
            raise ValueError("min_signal_to_noise must be positive, got " + repr(min_signal_to_noise))

        results = {}
        for name in self.fittings_names:
            if not isinstance(self.fittings[name], KineticsFitter):
                continue
            df = dissociation_decays(self.fittings[name], min_points, min_signal_to_noise, config)
            top = set(df.loc[df['Concentration [µM]'] == df['Concentration [µM]'].max(), 'Flag'])
            flag = next((f for f in ('warn', 'pass') if f in top), 'not_evaluated')
            results[name] = {'flag': flag, 'curves': df}

        return results

    # Added with AI assistance.
    def check_dose_order_inversion(self):
        """
        Check for a reversal in dose order between the end of association and early dissociation.

        For multi-cycle data, check each Smax group independently. Start
        with the highest concentration in that group and consider lower
        concentrations in descending order. Use the first that meets the
        concentration ratio and has a strictly lower response at the end
        of association. For each curve, take the median of the last five
        association responses with finite times and values. Then take the
        median across replicates of that dose within the group. No fit is
        needed, only generate_fittings.

        By default, the comparison dose is at most half the highest dose.
        Stop before the highest dose first loses 70% of its observed
        dissociation drop. Use the median of its first five and last five
        dissociation points for the two endpoints, or fewer for short
        traces to keep the windows separate. With replicates, use the
        median response at each time. If there is no positive drop, use
        the first half of the shared time. Change the drop fraction with
        ``set_prefit_qc(dose_order_loss_fraction=0.7)``.

        For each threshold, add that fraction of the absolute lower-dose
        response to the high-minus-low difference at each time, then take
        the median. A nonnegative median at ``dose_order_response_tolerance``
        (12% by default) passes. Otherwise, a nonpositive median at
        ``dose_order_fail_threshold`` (30% by default) fails. Intermediate
        deficits warn and allow fitting. Only a failure in a group blocks
        kinetics under this rule. Use ``set_prefit_qc`` to change the thresholds.

        Returns
        -------
        dict of str to dict
            One entry per surface fitting, keyed by fitting name, with:

            - 'flag': worst evaluated group flag ('fail', 'warn', 'pass' in
              descending order), or 'not_evaluated' if no group can be
              checked. Single-cycle data always return 'not_evaluated'.
            - 'groups': individual results in fitter group order, each with
              the same fields as the summary except 'groups'.
            - 'smax_id': zero-based ID of the first group with the overall flag.
              The remaining fields describe that group's comparison.
            - 'highest_concentration_micromolar': highest analyte concentration in the group, in µM.
            - 'comparison_concentration_micromolar': concentration it is compared with, in µM.
            - 'window_end_seconds': last included time in seconds from the first
              dissociation point. The point reaching the loss threshold is excluded.
            - 'median_response_difference': median over that time of the signal of the highest
              concentration minus the signal of the other one, before applying the tolerance.

            Values that were not calculated are None.
        """
        config = self.prefit_qc or _DEFAULT_PREFIT_QC
        return {name: dissociation_dose_order(fit, config)
                for name, fit in self.fittings.items() if isinstance(fit, KineticsFitter)}

    def classify_fittings(self, *, steady_state_model='one_to_one', fit_sigma=False):
        """
        Classify each surface fitting by the fits that its data allow.

        Run after generate_fittings or after adding surface fitters directly.
        Standard fitting submissions use this classification to decide which
        datasets they can fit. The minimum association point count applies
        before trimming for steady state and after trimming for kinetics.
        Use set_prefit_qc to change the thresholds.
        See :ref:`surface-prefit-qc` for the default MCK and SCK rules,
        their precedence, and single-curve cases. Returns an empty dictionary
        when pre-fit QC is disabled.

        Parameters
        ----------
        steady_state_model : str, optional
            Model to check for sufficient distinct doses after exclusions.
            Accepts the model names of ``submit_steady_state_fitting()``.
            Defaults to ``one_to_one``. Does not affect the kinetic decision.
        fit_sigma : bool, optional
            Count a free cooperativity parameter for ``two_to_one``.

        Returns
        -------
        dict of str to dict
            One entry per surface fitting, keyed by fitting name, with:

            - 'flags': one steady-state flag ('steady_state_possible' or
              'steady_state_blocked') followed by one kinetic flag
              ('kinetics_possible' or 'kinetics_blocked').
            - 'checks': dataset flags for the individual checks reached by
              the classifier. Eligibility still follows the rules for each fit type.
            - 'excluded_curves': one-based curve numbers with equilibrium flag
              'warn' or 'not_evaluated'. Only steady-state fitting excludes
              these curves based on equilibrium.
            - 'reasons': the first reason for each blocked fit type, keyed by
              'steady_state' or 'kinetics'.
            - 'saturation': the low-to-high association-end ratio and flag
              for each Smax group.
            - 'dose_order_inversion': results from check_dose_order_inversion
              for the fitting and each Smax group. A failure in any group
              blocks kinetics. A warning alone allows fitting.
            - 'curves': one row per curve, with the one-based curve number,
              concentration, valid association points, association end and noise, normalised slope
              and slope error, points to half, and the equilibrium, decay,
              and below-baseline flags.
        """
        config = self.prefit_qc
        if config is False:
            return {}
        if steady_state_model not in _STEADY_STATE_COUNTS:
            raise ValueError("Unknown steady-state fitting model: " + steady_state_model)
        amplitudes, shared = _STEADY_STATE_COUNTS[steady_state_model]
        if steady_state_model == 'two_to_one' and fit_sigma:
            shared += 1
        decays = self.check_fast_decay()
        dose_orders = self.check_dose_order_inversion()

        results = {}
        for name, decay in decays.items():
            fit = self.fittings[name]
            df = association_equilibria(fit, config.association_min_signal_to_noise, config.equilibrium_max_slope)
            df['Decay flag'] = decay['curves']['Flag'] if len(decay['curves']) else 'not_evaluated'
            df['Below-baseline flag'] = dissociation_baseline_flags(fit, config)
            top = df[df['Concentration [µM]'] == df['Concentration [µM]'].max()]
            excluded = df['Equilibrium flag'] != 'pass'
            levelled = df.loc[~excluded, 'Concentration [µM]'].nunique()
            smax_id = np.asarray(fit.smax_id)
            saturation = plateau_saturation(df, smax_id, limit=config.steady_state_saturation_ratio)

            evaluable = (top['Equilibrium flag'] != 'not_evaluated').any()
            scored_groups = set(saturation['Flag']) - {'not_evaluated'}
            checks = {
                'association_signal': 'pass' if evaluable else 'fail',
                'equilibrium': 'warn' if excluded.any() else 'pass',
                'saturation': ('pass' if 'pass' in scored_groups else
                               'saturated' if scored_groups else 'not_evaluated'),
                'fast_decay': decay['flag'],
                'dose_order_inversion': dose_orders[name]['flag'],
                'below_baseline': _combined_flag(df['Below-baseline flag']),
            }
            if not levelled:
                checks['equilibrium'] = _combined_flag(df['Equilibrium flag'])
            reasons = {}
            if not evaluable:
                reason = 'the highest concentration has too little association signal'
                reasons = {'steady_state': reason, 'kinetics': reason}
            else:
                checks['steady_state_cycle'] = 'fail' if fit.is_single_cycle else 'pass'
                if fit.is_single_cycle:
                    reasons['steady_state'] = 'the data are single-cycle or have a single curve'
                elif excluded.any():
                    enough = levelled >= config.steady_state_min_concentrations
                    checks['steady_state_concentrations'] = 'pass' if enough else 'fail'
                    if not enough:
                        reasons['steady_state'] = 'too few distinct concentrations passed the equilibrium check'
                    else:
                        retained = set(smax_id) == set(smax_id[~excluded])
                        checks['steady_state_groups'] = 'pass' if retained else 'fail'
                        if not retained:
                            reasons['steady_state'] = 'an Smax group has no curves that passed the equilibrium check'
                if 'steady_state' not in reasons and checks['saturation'] == 'saturated':
                    reasons['steady_state'] = ('all the curves are close to saturation, '
                                               'so the Kd can only be an upper limit')
                if 'steady_state' not in reasons:
                    reason = fit._steady_state_dose_error(excluded, amplitudes, shared)
                    checks['steady_state_doses'] = 'fail' if reason else 'pass'
                    if reason:
                        reasons['steady_state'] = reason
                timed = df['Points to half'].dropna()
                ends = decay['curves'].loc[decay['curves']['Curve'].isin(top['Curve'])]
                ends = ends.loc[ends['Flag'] == 'pass']
                end_limit = ends['Association end'] * (1 - config.fast_association_exception_loss_fraction)
                has_decay_exception = (ends['Dissociation end'] <= end_limit).any()
                too_fast = (timed < config.fast_association_min_points).all() and not has_decay_exception
                checks['fast_association'] = ('not_evaluated' if timed.empty else 'fail' if too_fast else 'pass')
                df['Fast association flag'] = [
                    'not_evaluated' if pd.isna(n) else 'warn' if n < config.fast_association_min_points else 'pass'
                    for n in df['Points to half']
                ]
                if decay['flag'] == 'warn':
                    reasons['kinetics'] = 'the dissociation is too fast'
                elif checks['fast_association'] == 'fail':
                    reasons['kinetics'] = 'the association is too fast'
                elif dose_orders[name]['flag'] == 'fail':
                    order = dose_orders[name]
                    group = f" in Smax group {order['smax_id']}" if len(order['groups']) > 1 else ''
                    reasons['kinetics'] = f'the highest concentration{group} has a lower early dissociation response'

            # Only kinetic fitting discards the start of each association.
            for kind, column, window in (
                ('steady_state', 'Untrimmed association points', 'before trimming'),
                ('kinetics', 'Valid association points', 'after trimming'),
            ):
                too_short = df[column] < config.association_min_points
                df[kind + ' points flag'] = np.where(too_short, 'fail', 'pass')
                short = df[too_short]
                checks[kind + '_points'] = 'pass' if short.empty else 'fail'
                if not short.empty:
                    curve = short.iloc[0]
                    reasons[kind] = (
                        f"curve {curve['Curve']} has fewer than {config.association_min_points} finite "
                        f"association points {window} (found {curve[column]})"
                    )

            if 'kinetics' not in reasons:
                df['Rising dissociation flag'] = _rising_dissociation_flags(fit, df, config)
                checks['rising_dissociation'] = _combined_flag(df['Rising dissociation flag'])
                if checks['rising_dissociation'] == 'fail':
                    reasons['kinetics'] = 'the signal rises during dissociation'

            if checks['below_baseline'] == 'fail':
                reasons.setdefault('kinetics', 'the signal falls below the recorded baseline during dissociation')

            if 'kinetics' not in reasons:
                checks['weak_association'], df['Weak association flag'] = _weak_association_flags(fit, config)
                if checks['weak_association'] == 'fail':
                    reasons['kinetics'] = (
                        f'the highest concentration has an association rise below '
                        f'{config.weak_association_min_signal_to_noise:g} times the noise'
                    )

            flags = [kind + ('_blocked' if kind in reasons else '_possible')
                     for kind in ('steady_state', 'kinetics')]
            results[name] = {'flags': flags, 'checks': checks, 'excluded_curves': df.loc[excluded, 'Curve'].tolist(),
                             'reasons': reasons, 'saturation': saturation, 'curves': df,
                             'dose_order_inversion': dose_orders[name]}

        return results

    @staticmethod
    def _fittings_not_allowed(classification, kind):
        """
        Get the surface fittings whose data do not allow a fit, with a warning for each one.

        Parameters
        ----------
        classification : dict of str to dict
            Result of classify_fittings.
        kind : str
            Fit to check: 'steady_state' or 'kinetics'.

        Returns
        -------
        set of str
            Names of the surface fittings that do not allow the fit.
        """
        not_allowed = {name for name, result in classification.items() if kind in result['reasons']}
        for name in classification:
            if name in not_allowed:
                warnings.warn(f"{name}: {kind.replace('_', '-')} fit skipped, "
                              f"{classification[name]['reasons'][kind]}.", stacklevel=3)
        return not_allowed

    def _record_postfit_qc(self, name, *, steady_state=False):
        """Record QC for one converged surface fit, preserving it if QC is unavailable."""
        if self.postfit_qc is False or not isinstance(self.fittings[name], KineticsFitter):
            return
        classify = self.classify_steady_state_fits if steady_state else self.classify_kinetics_fits
        try:
            verdict = classify(fitting_names=(name,)).get(name)
        except Exception as error:
            reason = str(error) or type(error).__name__
            assessment = _unavailable(True, f"Post-fit QC could not be evaluated ({reason}).")
            verdict = {'flag': 'warn', 'reasons': [f'post-fit QC could not be evaluated: {error}']}
        else:
            assessment = verdict
        if verdict is None:
            kind = 'steady-state' if steady_state else 'kinetic'
            assessment = _unavailable(True, f"Post-fit QC could not be evaluated (missing {kind} bounds).")
            verdict = {'flag': 'warn', 'reasons': [f'post-fit QC could not be evaluated without {kind} bounds']}
        self._postfit_qc_results[name] = verdict
        return assessment

    def submit_steady_state_fitting(self, fitting_model='one_to_one', fit_sigma=False, force=False,
                                    *, datasets=None, return_report=False):
        """
        Submit steady-state fitting for all fitting objects whose data allow it.

        Fittings that classify_fittings flags as 'steady_state_blocked' are skipped with a
        warning. If they allow kinetics, the starting Kd of the kinetic fit is still
        estimated, but no steady-state results are kept. In eligible datasets, a warning lists
        curves excluded because equilibrium failed or could not be assessed.

        A skipped or failed submission deactivates the previous steady-state
        result for that sample. Saved fits remain available through
        ``restore_fit_result()``. If a fit fails, a warning names the sample
        and the other samples are still fitted.

        By default, each successful fit receives a bounds and nRMSE verdict
        in ``postfit_qc_results``. A warning or failure leaves the fit active.
        Passing ``force=True`` still runs post-fit QC.

        Parameters
        ----------
        fitting_model : str, optional
            Steady-state model to fit for surface data. Options:
            'one_to_one', 'two_to_one', 'two_to_one_heterogeneous_ligand',
            'heterogeneous_ligand'. Default is 'one_to_one'.
        fit_sigma : bool, optional
            Only used when fitting_model='two_to_one'. If True, fit a shared
            cooperativity factor (sigma). Default is False.
        force : bool, optional
            Bypass pre-fit QC and curve exclusions for multi-cycle fittings.
            The model still requires enough distinct doses to separate its
            shared parameters from each group's response amplitudes.
            Single-cycle fittings are always skipped. Default is False.

        datasets : sequence of str, optional
            Submit only the named fitting datasets.
        return_report : bool, optional
            Return a dictionary with per-dataset outcomes and table warnings
            instead of the default return value.

        Returns
        -------
        None
        """
        if fitting_model not in _STEADY_STATE_COUNTS:
            raise ValueError("Unknown steady-state fitting model: " + fitting_model)

        view = self._surface_selection(datasets)
        preview = {} if self.prefit_qc is False else view._preview_surface(
            fitting_model, fit_sigma, strict=not force)
        classification = {} if force else preview
        self._postfit_qc_results = {n: v for n, v in self.postfit_qc_results.items() if n not in view.fittings}
        failures, notes, assessments = {}, {}, {}
        not_allowed = self._fittings_not_allowed(classification, 'steady_state')
        blocked = {name: classification[name]["reasons"]["steady_state"] for name in not_allowed}
        for name, kf in view.fittings.items():
            # Archive the previous steady-state result before this batch can
            # skip the sample or restore stale predictions on solver failure.
            if isinstance(kf, KineticsFitter) and kf.fit_params_ss is not None:
                kf.clear_fittings()
            if not kf.is_single_cycle:
                kf.steady_state_excluded = []
                try:
                    if name in not_allowed:
                        if 'kinetics_possible' in classification[name]['flags']:
                            kf.estimate_steady_state_kd()
                        continue
                    excluded = classification[name]['excluded_curves'] if name in classification else []
                    if excluded:
                        kf.steady_state_excluded = excluded
                        warning = ("curves left out of the steady-state fit because equilibrium "
                                   f"was not confirmed: {', '.join(map(str, excluded))}.")
                        notes[name] = [warning]
                        warnings.warn(f"{name}: {warning}", stacklevel=2)
                    if fitting_model == 'one_to_one':
                        kf.fit_steady_state_one_site()
                    elif fitting_model == 'two_to_one':
                        kf.fit_steady_state_two_site(fit_sigma=fit_sigma)
                    else:
                        kf.fit_steady_state_two_site_heterogeneous_ligand()

                    kf.create_fitting_bounds_table()
                except Exception as error:
                    failures[name] = str(error) or type(error).__name__
                    # The fit may have completed before bounds reporting failed.
                    if isinstance(kf, KineticsFitter) and kf.fit_params_ss is not None:
                        kf.clear_fittings()
                    warnings.warn(f"{name}: steady-state fit failed, {error}", stacklevel=2)
                else:
                    assessments[name] = self._record_postfit_qc(name, steady_state=True)
            else:
                blocked[name] = "Single-cycle data support kinetics only."
                kf._set_default_smax_factor()
        settings = {"fit_sigma": fit_sigma} if fitting_model == "two_to_one" else {}
        report = self._record_batch(view, "steady_state", fitting_model, settings, force,
                                    preview, blocked, failures, notes, assessments)
        return report if return_report else None

    def submit_fitting_solution(self, fitting_model='single', **kwargs):
        """
        Fit models to solution-based kinetics data.

        Parameters
        ----------
        fitting_model : str, optional
            Model to fit.
            Options: 'single', 'double', 'one_binding_site', 'one_binding_site_if', 'one_binding_site_cs'
            Default is 'single'.
        **kwargs : dict
            Additional keyword arguments for fitting methods.

        Returns
        -------
        None
        """
        if fitting_model not in ['single', 'double', 'one_binding_site', 'one_binding_site_if','one_binding_site_cs']:
            raise ValueError("Unknown fitting model: " + fitting_model)

        for kf in self.fittings.values():

            if fitting_model == 'single':
                kf.fit_single_exponentials()

            elif fitting_model == 'double':
                kf.fit_double_exponentials()

            elif fitting_model == 'one_binding_site':
                kf.fit_one_binding_site(**kwargs)

            elif fitting_model == 'one_binding_site_if':
                kf.find_initial_params_if(**kwargs)
                kf.fit_induced_fit(**kwargs)

            elif fitting_model == 'one_binding_site_cs':
                kf.find_initial_params_cs(**kwargs)
                kf.fit_conformational_selection(**kwargs)

        return None

    def submit_kinetics_fitting(self, fitting_model='one_to_one',
                                fitting_region='association_dissociation',
                                shared_smax=False,
                                fit_sigma=False,
                                fixed_t0=True,
                                Kd1_values=None,
                                Kd2_values=None,
                                fit_signal_ratio=False,
                                compute_k_obs=True,
                                force=False, *, datasets=None, return_report=False):
        """
        Fit models to surface-based kinetics data.

        Fittings that pre-fit QC flags as 'kinetics_blocked' are skipped and
        returned as failed, with a warning. A dose-order warning alone allows
        fitting. The submission report keeps the original dose-order result
        under ``prefit['dose_order_inversion']`` when available.
        After each successful surface fit,
        post-fit QC records a verdict in ``postfit_qc_results``. The successful
        and failed lists describe fitting outcomes regardless of post-fit verdicts.
        Each QC stage can be disabled independently on the analyzer. Failed
        dissociation-only fits also warn with the reason for the failure.
        A skipped or failed submission deactivates the previous kinetic fit
        for that sample. Its saved results remain available through
        ``restore_fit_result()``. A converged fit stays active even if its
        post-fit QC verdict is ``fail``.

        Independent 1:1 association-only fits require at least two distinct
        positive concentrations after trimming, even with ``force=True``.
        With local Smax, each qualifying dose needs at least one trace
        retaining two distinct times after the modeled association start.
        A sufficiently sampled SCK pair can use carryover across a dissociation.
        With separate Smax values, one retained point after the wash cannot
        distinguish the new amplitude from the remaining response.
        The same rules apply to joint ``one_to_one`` fits when no retained
        dissociation observation measures decay after the modeled switch.
        With decay data, the fit must also distinguish Kd from Smax.
        A separate Smax per curve can absorb every endpoint when all
        association samples are trimmed. A failed check returns the fitter
        in the failed list with a warning. It still gets per-trace
        ``k_obs`` when requested.

        Parameters
        ----------
        fitting_model : str, optional
            Model to fit. Options: 'one_to_one', 'one_to_one_mtl',
            'one_to_one_if', 'two_to_one', 'two_to_one_heterogeneous_ligand',
            'heterogeneous_ligand', 'bivalent_analyte'. Default is 'one_to_one'.
        fitting_region : str, optional
            Region to fit. 'association_dissociation' fits both phases and
            is supported by all models. Only 'one_to_one' also supports
            'association' and 'dissociation' on their own. Default is
            'association_dissociation'.
        shared_smax : bool, optional
            Whether to share Smax values across curves. Default is False.
        fit_sigma : bool, optional
            Whether to fit sigma (cooperativity) for the two_to_one model.
            Ignored for one_to_one and one_to_one_if models. Default is False.
        fixed_t0 : bool, optional
            Fix the association time offset at zero by default. Set False
            to fit one offset per Smax group in joint 1:1, mass transport,
            2:1, heterogeneous ligand and bivalent analyte fits. Each
            fitted offset is limited to ±0.25 seconds.
            Induced-fit and single-phase models keep their fixed timing.
        Kd1_values : list, optional
            Candidate Kd1 values for the heterogeneous ligand grid search.
        Kd2_values : list, optional
            Candidate Kd2 values for the heterogeneous ligand grid search.
        fit_signal_ratio : bool, optional
            For the one_to_one_if model, let the induced complex (AL) produce a
            different signal than the intermediate complex (ALint) by fitting their
            ratio. A is the analyte and L the immobilised ligand. Ignored by
            the other models. Default is False.
        compute_k_obs : bool, optional
            For the one_to_one model fitted to the association, or to the
            association and dissociation, also fit a single exponential to each
            association trace and store the observed rates in ``k_obs``. Traces
            whose rates cannot be estimated get NaN. This diagnostic runs
            independently of the kinetic fit and its post-fit QC. Set False to
            compute the rates later with ``fit_single_exponentials()``. Ignored by
            the other models. Default is True.
        force : bool, optional
            Bypass pre-fit QC for this submission. Post-fit QC still runs when
            enabled. Default is False.

        datasets : sequence of str, optional
            Submit only the named fitting datasets.
        return_report : bool, optional
            Return a dictionary with per-dataset outcomes and table warnings
            instead of the default return value.

        Returns
        -------
        tuple of list
            The fitting objects that were fitted, and those that failed or were skipped.

        Raises
        ------
        ValueError
            If the model is unknown or does not support the region. The
            request is validated before either QC stage runs.
        """
        heterogeneous_ligand_models = [
            'two_to_one_heterogeneous_ligand',
            'heterogeneous_ligand',
        ]
        if fitting_model not in ['one_to_one', 'one_to_one_mtl', 'one_to_one_if', 'two_to_one',
                                 'bivalent_analyte'] + heterogeneous_ligand_models:
            raise ValueError(f"Unknown fitting model: {fitting_model}")

        valid_regions = ('association_dissociation',)
        if fitting_model == 'one_to_one':
            valid_regions += ('association', 'dissociation')
        if fitting_region not in valid_regions:
            raise ValueError(
                f"Unsupported fitting region {fitting_region!r} for model {fitting_model!r}. "
                f"Choose from {', '.join(valid_regions)}."
            )

        successful_fits = []
        failed_fits = []
        view = self._surface_selection(datasets)
        preview = {} if self.prefit_qc is False else view._preview_surface(strict=not force)
        classification = {} if force else preview
        if fitting_model in heterogeneous_ligand_models:
            for key, grid in (("Kd1_values", Kd1_values), ("Kd2_values", Kd2_values)):
                if grid is not None:
                    _kd_values(key, grid)
            if Kd1_values is not None and Kd2_values is not None and min(Kd1_values) >= max(Kd2_values):
                raise ValueError("Grid search requires at least one Kd pair with Kd1 < Kd2.")
            if Kd1_values is not None or Kd2_values is not None:
                for name, fit in view.fittings.items():
                    if "kinetics" in classification.get(name, {}).get("reasons", {}):
                        continue
                    try:
                        fit.validate_heterogeneous_grid(Kd1_values, Kd2_values, shared_smax=shared_smax)
                    except Exception as exc:
                        raise ValueError(f"{name}: cannot initialize Kd grid ({exc}).") from exc
        self._postfit_qc_results = {n: v for n, v in self.postfit_qc_results.items() if n not in view.fittings}
        failures, notes, assessments = {}, {}, {}
        not_allowed = self._fittings_not_allowed(classification, 'kinetics')
        blocked = {name: classification[name]["reasons"]["kinetics"] for name in not_allowed}
        for name, kf in view.fittings.items():

            # Standalone rates can coexist with an active steady-state result.
            if isinstance(kf, KineticsFitter) and kf.fit_params_kinetics is None and hasattr(kf, 'k_obs'):
                del kf.k_obs

            if name in not_allowed:
                failed_fits.append(kf)
                continue

            try:

                if fitting_model == 'one_to_one' and fitting_region == 'association_dissociation':
                    kf.fit_one_site_assoc_and_disso(shared_smax=shared_smax, fixed_t0=fixed_t0)

                if fitting_model == 'one_to_one_mtl' and fitting_region == 'association_dissociation':
                    kf.fit_one_site_assoc_and_disso(shared_smax=shared_smax, fixed_t0=fixed_t0, fit_ktr=True)

                if fitting_model == 'one_to_one' and fitting_region == 'association':
                    kf.fit_one_site_association(shared_smax=shared_smax)

                if fitting_model == 'one_to_one' and fitting_region == 'dissociation':
                    kf.fit_one_site_dissociation()

                if fitting_model == 'one_to_one_if' and fitting_region == 'association_dissociation':
                    kf.fit_one_site_if_assoc_and_disso(shared_smax=shared_smax,
                                                       fit_signal_ratio=fit_signal_ratio)

                if fitting_model == 'two_to_one' and fitting_region == 'association_dissociation':
                    kf.fit_two_site_assoc_and_disso(shared_smax=shared_smax, fixed_t0=fixed_t0, fit_sigma=fit_sigma)

                if fitting_model in heterogeneous_ligand_models and fitting_region == 'association_dissociation':
                    kf.fit_two_site_heterogeneous_ligand_assoc_and_disso(
                        shared_smax=shared_smax,
                        fixed_t0=fixed_t0,
                        Kd1_values=Kd1_values,
                        Kd2_values=Kd2_values,
                    )

                # Edited with AI assistance: bivalent analyte model
                if fitting_model == 'bivalent_analyte' and fitting_region == 'association_dissociation':
                    kf.fit_bivalent_analyte_assoc_and_disso(shared_smax=shared_smax, fixed_t0=fixed_t0)

                kf.create_fitting_bounds_table()
            except _UnidentifiableAssociation as error:
                failures[name] = str(error) or type(error).__name__
                # The failed fit restored the previous model. Keep a valid
                # steady-state result while reporting standalone observed rates.
                if kf.fit_params_ss is None:
                    kf.clear_fittings()
                else:
                    try:
                        kf.validate_fit_result()
                    except ValueError:
                        kf.clear_fittings()
                failed_fits.append(kf)
                warnings.warn(f"{name}: {error}", stacklevel=2)
            except Exception as error:
                failures[name] = str(error) or type(error).__name__
                failed_fits.append(kf)
                kind = 'dissociation-only' if fitting_region == 'dissociation' else 'kinetics'
                warnings.warn(f"{name}: {kind} fit failed, {error}", stacklevel=2)
                continue
            else:
                successful_fits.append(kf)
                assessments[name] = self._record_postfit_qc(name)

            if compute_k_obs and fitting_model == 'one_to_one' and fitting_region != 'dissociation':
                try:
                    kf.fit_single_exponentials()
                except Exception as error:
                    notes[name] = [f"k_obs could not be evaluated, {error}"]
                    warnings.warn(f"{name}: k_obs could not be evaluated, {error}", stacklevel=2)

        # A skipped fit leaves the old result active, and a failed optimizer
        # restores it. Keep its history, but exclude it from this batch.
        for kf in failed_fits:
            if isinstance(kf, KineticsFitter) and (
                kf.fit_params_kinetics is not None or
                kf.signal_assoc_fit is not None or kf.signal_disso_fit is not None
            ):
                kf.clear_fittings()

        settings = {"fit_sigma": fit_sigma} if fitting_model == "two_to_one" else {}
        settings["fitting_region"] = fitting_region
        if fitting_region != "dissociation":
            settings["shared_smax"] = shared_smax
            if fitting_region == "association_dissociation" and fitting_model != "one_to_one_if":
                settings["fixed_t0"] = fixed_t0
            if fitting_model == "one_to_one":
                settings["compute_k_obs"] = compute_k_obs
        if fitting_model == "one_to_one_if":
            settings["fit_signal_ratio"] = fit_signal_ratio
        if fitting_model in heterogeneous_ligand_models:
            settings.update(Kd1_values=Kd1_values, Kd2_values=Kd2_values)
        report = self._record_batch(view, "kinetics", fitting_model, settings, force,
                                    preview, blocked, failures, notes, assessments)
        return report if return_report else (successful_fits, failed_fits)

    def calculate_leave_one_out_errors(self):
        """Estimate uncertainty after fitting by leaving out one curve at a time.

        Each parameter needs two finite refit estimates to report a mean and
        standard deviation in ``df_fit_loo``. Missing summaries are NaN.
        Each fitter's ``df_fit_loo_details`` keeps the omitted curve and
        the estimates or failure reason for each refit.

        Returns
        -------
        successful_fits, failed_fits : tuple of lists
            A fitter succeeds if at least one parameter has a summary. A
            failed uncertainty calculation leaves the original fit and its
            post-fit QC result intact.
        """

        successful_fits = []
        failed_fits = []
        
        for name, kf in self.fittings.items():
            try:
                if isinstance(kf, KineticsFitter) and kf.active_fit_result is not None:
                    result = self._surface_attempt(name, kf, "loo", legacy=True)
                    success = result["status"] == "completed"
                else:
                    kf.calc_leave_one_out_errors()
                    success = not kf.df_fit_loo.isna().all(axis=None)
            except Exception:
                success = False
            (successful_fits if success else failed_fits).append(kf)
        self._refresh_after_batch()

        return successful_fits, failed_fits

    def check_loo_coverage(self, *, loo_coverage_pass=None, loo_coverage_fail=None):
        """Check how often each parameter has an informative, finite LOO estimate.

        Parameters
        ----------
        loo_coverage_pass, loo_coverage_fail : float, optional
            Pass strictly above 75% and fail strictly below 40% by default.
            Either boundary warns. A parameter with eligible omissions
            needs at least two valid refits to avoid failure.

        Returns
        -------
        dict of str to dict
            Each active surface kinetic fit has a flag, reasons, a
            ``parameters`` table of valid and eligible counts and percentages,
            and an ``omissions`` table identifying each missing estimate by
            parameter, trace, dose, cycle, group, status and reason.
            A single fitted curve gives ``not_evaluated``. Otherwise, unavailable
            LOO results warn. Secondary failures contribute at most a warning.
            Disabled post-error QC returns an empty dictionary.
            This check never runs refits.
        """
        return self._check_surface_errors(
            loo_coverage, kinetics_only=True, loo_coverage_pass=loo_coverage_pass,
            loo_coverage_fail=loo_coverage_fail)

    def check_loo_robustness(self, *, loo_cv_warn=None, loo_cv_fail=None):
        """Evaluate existing surface kinetic LOO estimates without refitting.

        Parameters
        ----------
        loo_cv_warn, loo_cv_fail : float, optional
            Per-call overrides for the inclusive warning and failure thresholds
            in percent. Defaults are 30 and 60. The failure threshold must be
            greater than the positive warning threshold.

        Returns
        -------
        dict of str to dict
            Each active surface kinetic fit has a flag, reasons and a
            ``parameters`` table. The table shows each parameter's role, full-fit
            value, informative count, LOO mean, population SD, CV and flag.
            A secondary failure contributes only a warning to the fit. Without
            an evaluable primary parameter or with only one fitted curve,
            the flag is ``not_evaluated``.
            Disabled post-error QC returns an empty dictionary.
        """
        return self._check_surface_errors(
            loo_robustness, kinetics_only=True, loo_cv_warn=loo_cv_warn, loo_cv_fail=loo_cv_fail)

    def check_loo_influence(self, *, loo_influence_warn=None, loo_influence_fail=None):
        """Find the omitted curve that changes each kinetic parameter the most.

        Compare each positive, finite, informative LOO estimate with the full
        fit by dividing the larger value by the smaller. Use the largest
        ratio for each parameter. This check reads saved results without refitting.

        Parameters
        ----------
        loo_influence_warn, loo_influence_fail : float, optional
            Per-call fold thresholds. By default, changes below 3-fold pass,
            3-fold through 6-fold warn, and larger changes fail for primary
            parameters or warn for secondary parameters.

        Returns
        -------
        dict of str to dict
            Each active surface kinetic fit has a flag, reasons, a
            ``parameters`` table with the most influential omission for each
            parameter, and an ``omissions`` table with all usable comparisons.
            A single fitted curve gives ``not_evaluated``. Otherwise, missing
            comparisons warn. Disabled post-error QC returns an empty dictionary.
        """
        return self._check_surface_errors(
            loo_influence, kinetics_only=True, loo_influence_warn=loo_influence_warn,
            loo_influence_fail=loo_influence_fail)

    def calculate_asymmetric_error(self, shared_smax=None, fixed_t0=None, fit_ktr=None):
        """
        Calculate asymmetric error (confidence intervals) for all fitting objects.

        Each fitting object uses the settings of its own fit. The arguments are
        kept for backward compatibility: if given, they must match those settings.

        Parameters
        ----------
        shared_smax : bool, optional
            Whether Smax is shared across different curves. Default is None (use the fit's setting).
        fixed_t0 : bool, optional
            Whether t0 (start time) is fixed during fitting. Default is None (use the fit's setting).
        fit_ktr : bool, optional
            Whether the mass transport parameter ktr was fitted. Default is None (use the fit's setting).

        Returns
        -------
        None
            Updates the fitting objects with confidence intervals for the fitted parameters.
            
        Notes
        -----
        One-site association-only and joint association/dissociation fits report
        Kd and k_off intervals. Dissociation-only fits report k_off. Joint
        two-to-one fits also report sigma when cooperativity was fitted.
        Heterogeneous-ligand fits report both Kd and k_off pairs and the site-1 fraction.
        Mass-transport fits report one Ktr interval per Smax group. Induced
        fits report k_on, k_off, k_c, k_rev, and the signal ratio when fitted.
        Bivalent-analyte fits report Kd1, k_off1, k_a2, k_d2, and derived Kd2.
        If any fitted parameter touches a bound, every RSS interval endpoint
        in that fit's fit_params_kinetics_ci95 table is NaN. Inspect
        ``df_fit_ci95_details`` on the fitter for per-endpoint status,
        reasons and the bound factors attempted during profiling.
        """
        options = dict(shared_smax=shared_smax, fixed_t0=fixed_t0, fit_ktr=fit_ktr)
        try:
            for name, kf in self.fittings.items():
                if isinstance(kf, KineticsFitter) and kf.active_fit_result is not None:
                    self._surface_attempt(name, kf, "rss", legacy=True, **options)
                else:
                    kf.calculate_ci95(**options)
        finally:
            self._refresh_after_batch()
        return None

    def check_rss_precision(self, *, rss_width_warn=None, rss_width_fail=None):
        """Assess recorded RSS profile intervals for active surface fits.

        Steady-state fits already include profiles. For kinetics, first call
        ``calculate_asymmetric_error()``. This check never launches refits.

        Parameters
        ----------
        rss_width_warn, rss_width_fail : float, optional
            Per-call overrides for the inclusive warning and failure thresholds
            on the upper/lower 95% confidence limit ratio across models.
            Plain 1:1 fits default to 5 and 20. All other models, including
            mass transport and induced fit, default to 2.5 and 12.5.

        Returns
        -------
        dict of str to dict
            Each active surface fit has a flag, reasons and a ``parameters``
            table with the fitted value, role, limits, endpoint statuses, width
            and verdict. An unreached target on either side fails the parameter.
            A usable interval must contain the positive, finite fitted value
            within a relative tolerance of 1e-6, otherwise the parameter fails.
            Numerical failures, unusable limits and missing profiles give a
            warning. A secondary failure contributes only a warning to the fit.
            Disabled post-error QC returns an empty dictionary.
        """
        return self._check_surface_errors(
            rss_precision, rss_width_warn=rss_width_warn, rss_width_fail=rss_width_fail)

    def classify_posterror_qc(self):
        """Combine recorded uncertainty checks for active surface fits.

        Existing LOO results activate robustness, coverage and influence
        for fits with at least two curves. With a single fitted curve,
        only RSS precision contributes, just as for steady-state fits.
        This method never refits or changes pre-fit or post-fit QC.

        Returns
        -------
        dict of str to dict
            Each fit has a ``flag``, ``reasons``, a ``parameters`` table and the
            individual results in ``checks``. Only a primary failure can fail
            the combined verdict. Secondary failures count as warnings.
            Uncalculated methods are skipped. Without any uncertainty results,
            the verdict is ``not_evaluated``. Disabled post-error QC returns
            an empty dictionary.
        """
        return self._check_surface_errors(posterror_summary)

    def _check_surface_errors(self, check, *, kinetics_only=False, **overrides):
        """Validate each active surface fit once before reading saved diagnostics."""
        config = self.posterror_qc
        if config is False:
            return {}
        changes = {key: value for key, value in overrides.items() if value is not None}
        if changes:
            config = replace(config, **changes)
        results = {}
        for name, fit in self.fittings.items():
            if not isinstance(fit, KineticsFitter):
                continue
            if fit.fit_params_kinetics is None and (kinetics_only or fit.fit_params_ss is None):
                continue
            self._validate_surface_result(name)
            results[name] = check(fit, config)
        return results

    def _validate_surface_result(self, name):
        """Check a recorded surface result and identify the sample if its inputs changed."""
        fit = self.fittings[name]
        if isinstance(fit, KineticsFitter):
            _validate_active_result(name, fit)

    def get_fitting_results(self):
        """Combine active kinetic parameters and update ``fit_params_kinetics_all``.

        Returns
        -------
        pandas.DataFrame
            Fitted parameters with the fitting name in ``Name``. If no kinetic
            results are active, the table is empty with a ``Name`` column.

        Raises
        ------
        ValueError
            If a surface fit no longer matches its inputs. The previous
            combined table is left unchanged.
        """
        dfs = []

        for name in self.fittings_names:
            fit_params = self.fittings[name].fit_params_kinetics
            if fit_params is not None:
                self._validate_surface_result(name)
                df = fit_params.copy()
                # Older dissociation snapshots stored the rate without units.
                if (isinstance(self.fittings[name], KineticsFitter)
                        and 'k_off' in df and 'k_off [1/s]' not in df):
                    df = df.rename(columns={'k_off': 'k_off [1/s]'})
                df['Name'] = name
                dfs.append(df)

        df = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame(columns=['Name'])
        self.fit_params_kinetics_all = df.copy()
        return df

    def get_correlation_matrices(self, kind='kinetics'):
        """
        Get the correlation matrices of the fitted parameters.

        Correlations near ±1 mean two parameters trade off against each other:
        the data determine a combination of them, not each one separately, and
        their individual values should not be trusted.

        Parameters
        ----------
        kind : str, optional
            'kinetics' (default) for the latest kinetics fit, or 'steady_state'
            for the latest steady-state fit.

        Returns
        -------
        dict of str to pandas.DataFrame
            One correlation matrix per fitting, keyed by fitting name. Fittings
            without a matrix of that kind are left out.
        """
        # This function is AI generated and reviewed by a human (PR #19).
        attributes = {'kinetics': 'fit_params_kinetics_correlation',
                      'steady_state': 'fit_params_ss_correlation'}
        if kind not in attributes:
            raise ValueError("kind must be 'kinetics' or 'steady_state', got " + repr(kind))

        matrices = {}
        for name in self.fittings_names:
            corr = getattr(self.fittings[name], attributes[kind], None)
            if corr is not None:
                self._validate_surface_result(name)
                matrices[name] = corr.copy()

        return matrices

    def check_parameter_bounds(self, kind='kinetics', threshold=None, *, _fitting_names=None):
        """Flag surface fits whose parameters ended up at a fitting bound.

        A parameter is near a bound when ``|value - bound| <= threshold * |bound|``,
        so a bound of 0 is only reached by a value of exactly 0.

        Parameters
        ----------
        kind : str, optional
            'kinetics' (default) for the latest kinetics fit, or 'steady_state'
            for the latest steady-state fit.
        threshold : float, optional
            Relative distance to a bound counted as near it. Omit to use
            ``postfit_qc.bounds_relative_tolerance`` (0.01 by default).
        _fitting_names : iterable of str, optional
            Limit the check to these fitting names. When omitted, check all
            fittings that provide the required data.

        Returns
        -------
        dict of str to dict
            One entry per fitting, keyed by fitting name. Fittings whose active
            fit is not of that kind are left out. Each entry has:

            - 'flag': 'fail' for a binding parameter near either bound, with
              two model-specific rules. Only Kd1 and k_off1 trigger failures
              for bivalent analyte, and only k_on and k_off for induced fit.
              Other parameters in these models warn, including k_a2, k_d2,
              k_c and k_rev. The flag is 'warn' for warnings alone and
              'pass' when all parameters are clear of their bounds.
            - 'parameters': DataFrame with the columns Parameter, Value,
              Lower bound, Upper bound, Binding (bool, True for binding parameters)
              and Near bound ('lower', 'upper' or None).

        Raises
        ------
        ValueError
            If kind is not 'kinetics' or 'steady_state', or if threshold is not a
            positive, finite number.
        """
        attributes = {'kinetics': 'fit_params_kinetics_bounds',
                      'steady_state': 'fit_params_ss_bounds'}
        if kind not in attributes:
            raise ValueError("kind must be 'kinetics' or 'steady_state', got " + repr(kind))
        if threshold is None:
            config = self.postfit_qc or _DEFAULT_POSTFIT_QC
            threshold = config.bounds_relative_tolerance
        if not 0 < threshold < np.inf:
            raise ValueError("threshold must be a positive number, got " + repr(threshold))

        results = {}
        names = self.fittings_names if _fitting_names is None else _fitting_names
        for name in names:
            bounds = getattr(self.fittings[name], attributes[kind], None)
            if bounds is None:
                continue
            self._validate_surface_result(name)
            df = bounds.copy()
            at_low = np.isclose(df['Value'], df['Lower bound'], rtol=threshold, atol=0)
            at_high = np.isclose(df['Value'], df['Upper bound'], rtol=threshold, atol=0)
            # Kd, Kd1, k_on, k_off1, k_c, k_a2, sigma, ...
            df['Binding'] = df['Parameter'].str.startswith(('Kd', 'k_', 'sigma'))
            # dtype=object keeps None, which pandas would otherwise turn into NaN
            df['Near bound'] = pd.Series(
                np.where(at_low, 'lower', np.where(at_high, 'upper', None)), dtype=object)

            near = df[at_low | at_high]
            fails = _bound_failures(self.fittings[name], near)
            flag = 'fail' if fails.any() else 'warn' if not near.empty else 'pass'
            results[name] = {'flag': flag, 'parameters': df}

        return results

    def get_legends_table(self):
        """
        Get the legends table for plotting the kinetics data.

        Returns
        -------
        pandas.DataFrame
            DataFrame containing legend information for plotting.
        """
        
        labels = self.get_experiment_properties('sensor_names')

        # Flatten the lists
        labels = [item for sublist in labels for item in sublist]

        return get_plotting_df(labels)

    def check_inter_step_correction(self, threshold=0.05, noise_multiplier=3.0,
                                    noise_window_seconds=20.0, *, correction_npoints=None):
        """
        Check for signal jumps between association and dissociation in surface fittings.

        Compares the last association point with the first dissociation point,
        including points left out of the fits by trim_time. A trace warns when the
        jump exceeds both the relative cutoff and the noise cutoff. No fit is needed,
        only generate_fittings, preferably on data with the association aligned.

        Parameters
        ----------
        threshold : float, optional
            Relative cutoff, as a fraction of the last association point. Default is 0.05 (5%).
        noise_multiplier : float or None, optional
            Noise cutoff, as a multiple of the estimated noise of the jump. Default is 3.
            With None, only the relative cutoff is used.
        noise_window_seconds : float, optional
            Seconds on each side of the transition used to estimate the noise. Default is 20.
        correction_npoints : int or None, optional
            For traces corrected by assoc_inter_step_correction, pass the
            number of points used on each side. Leave None for uncorrected
            or association-aligned traces. One point cancels the endpoint gap.

        Returns
        -------
        dict of str to dict
            One entry per surface fitting, keyed by fitting name, with:

            - 'flag': 'warn' if any trace warns, 'pass' if all pass, 'not_evaluated' otherwise.
            - 'traces': DataFrame with one row per trace and the columns Trace (from 1),
              Association end, Dissociation start, Jump, Relative jump, Local noise,
              Jump / noise and Flag. A trace is 'not_evaluated' if an endpoint is missing,
              or if the jump exceeds the relative cutoff and there are too few points to
              estimate the noise.

        Raises
        ------
        ValueError
            If threshold is negative, if noise_multiplier or noise_window_seconds is not
            positive, or if any of them is not finite.
        """
        if correction_npoints is not None and (
            isinstance(correction_npoints, (bool, np.bool_))
            or not isinstance(correction_npoints, (int, np.integer))
            or correction_npoints < 1
        ):
            raise ValueError("correction_npoints must be a positive integer or None.")
        if not 0 <= threshold < np.inf:
            raise ValueError("threshold must be a finite, nonnegative fraction, got " + repr(threshold))
        if noise_multiplier is not None and not 0 < noise_multiplier < np.inf:
            raise ValueError("noise_multiplier must be a positive number or None, got " + repr(noise_multiplier))
        if not 0 < noise_window_seconds < np.inf:
            raise ValueError("noise_window_seconds must be a positive number, got " +
                             repr(noise_window_seconds))

        results = {}
        for name in self.fittings_names:
            if not isinstance(self.fittings[name], KineticsFitter):
                continue
            traces = inter_step_jumps(
                self.fittings[name], threshold, noise_multiplier, noise_window_seconds, correction_npoints)
            flags = set(traces['Flag'])
            flag = 'warn' if 'warn' in flags else 'pass' if flags == {'pass'} else 'not_evaluated'
            results[name] = {'flag': flag, 'traces': traces}

        return results

    def _rmse_config(self, threshold_percent, min_response, fail_threshold_percent, min_signal_to_noise=None):
        """Apply one-call overrides using the same validation as the analyzer settings."""
        config = self.postfit_qc or _DEFAULT_POSTFIT_QC
        changes = {}
        if threshold_percent is not None:
            changes['rmse_warn_threshold_percent'] = threshold_percent
        if fail_threshold_percent is not ...:
            changes['rmse_fail_threshold_percent'] = fail_threshold_percent
        if min_response is not None:
            changes['rmse_min_response'] = min_response
        if min_signal_to_noise is not None:
            changes['rmse_min_signal_to_noise'] = min_signal_to_noise
        return replace(config, **changes) if changes else config

    # AI-assisted documentation of SCK phase references.
    def check_kinetics_fit_rmse(self, threshold_percent=None, min_response=None,
                                fail_threshold_percent=..., min_signal_to_noise=None, *, _fitting_names=None):
        """Check the residual error of the active kinetics fit, per trace and fitted step.

        Report RMSE as a percentage of the observed reference response for each phase.
        SCK uses the original cycle baseline for both phases. Association uses the
        95th percentile of absolute differences from baseline. Dissociation uses the
        absolute difference between the median of the first three fitted wash readings
        and baseline. Each phase includes carryover.

        The incremental association span uses the preceding wash tail for linked
        injections when available, or the median of the first three association
        readings. Independent injections use this span for both phases. In SCK
        the incremental percentage is diagnostic only and never affects flags.

        Steps with a low signal are not scored. Their noise is the scaled median
        absolute deviation of successive residual differences, divided by sqrt(2).

        Parameters
        ----------
        threshold_percent : float, optional
            Normalised RMSE from which a step warns. Omit to use
            ``postfit_qc.rmse_warn_threshold_percent`` (5 by default).
        min_response : float, optional
            Steps whose reference response is at or below this value, in signal units, are
            not scored. Omit to use ``postfit_qc.rmse_min_response`` (0 by default).
        fail_threshold_percent : float or None, optional
            Normalised RMSE above which a step fails. Omit to use
            ``postfit_qc.rmse_fail_threshold_percent`` (10 by default). Pass
            ``None`` to allow warnings only for this check.
        min_signal_to_noise : float, optional
            Steps whose reference response divided by the noise is below this value are not
            scored. Omit to use ``postfit_qc.rmse_min_signal_to_noise``
            (20 by default). Use 0 to disable the noise cutoff.
        _fitting_names : iterable of str, optional
            Limit the check to these fitting names. When omitted, check all
            fittings that provide the required data.

        Returns
        -------
        dict of str to dict
            One entry per surface fitting, keyed by fitting name, with:

            - 'flag': 'fail' if any step fails, else 'warn' if any warns, else 'pass' if
              at least one passes and the others have a low signal, else 'not_evaluated'.
            - 'traces': DataFrame with one row per trace and fitted step, and the columns
              Trace (from 1), Phase, Analyte_concentration_micromolar, Fitted points, RMSE,
              Association response span, Estimated noise, Signal / noise, Normalised RMSE (%),
              Flag, Reason (why a step was not scored), Normalisation response (denominator
              for nRMSE and signal to noise), Normalisation source, Incremental nRMSE (%)
              and Incremental reference. The last two columns apply only to SCK
              associations. The incremental score uses its own signal eligibility check.
            - 'flagged_curves': list with one dict per curve that warns or fails, with its
              Trace, Analyte_concentration_micromolar, Flag and Phases (the Phase, Flag and
              Normalised RMSE (%) of each step that warns or fails).

        Raises
        ------
        ValueError
            If threshold_percent is not positive, if min_response or min_signal_to_noise is
            negative, if fail_threshold_percent is below threshold_percent, or if any of
            them is not finite.
        """
        config = self._rmse_config(threshold_percent, min_response, fail_threshold_percent, min_signal_to_noise)
        results = {}
        names = self.fittings_names if _fitting_names is None else _fitting_names
        for name in names:
            if not isinstance(self.fittings[name], KineticsFitter):
                continue
            if self.fittings[name].fit_params_kinetics is not None:
                self._validate_surface_result(name)
            traces = kinetics_fit_errors(
                self.fittings[name], config.rmse_warn_threshold_percent, config.rmse_min_response,
                config.rmse_fail_threshold_percent, config.rmse_min_signal_to_noise)
            flags = set(traces['Flag'])
            if 'fail' in flags:
                flag = 'fail'
            elif 'warn' in flags:
                flag = 'warn'
            else:
                flag = 'pass' if flags - {'low_signal'} == {'pass'} else 'not_evaluated'
            results[name] = {'flag': flag, 'traces': traces, 'flagged_curves': flagged_curves(traces)}

        return results

    def check_steady_state_fit_rmse(self, threshold_percent=None, min_response=None,
                                    fail_threshold_percent=..., *, fitting_names=None):
        """Score steady-state residuals per Smax group without refitting.

        Divide RMSE by the maximum observed response among retained points in
        the group. Each replicate contributes one residual. A group needs three
        distinct positive concentrations and the whole fit needs positive
        residual degrees of freedom. See :ref:`surface-ss-postfit-qc`.

        Parameters
        ----------
        threshold_percent : float, optional
            Warn at or above this percentage (default 5).
        min_response : float, optional
            Skip groups whose maximum response is at or below this value (default 0).
        fail_threshold_percent : float or None, optional
            Fail strictly above this percentage (default 10). None allows warnings only.
        fitting_names : iterable of str, optional
            Limit the check to these names. Omit to check all active steady-state fits.

        Returns
        -------
        dict of str to dict
            Each entry contains the dataset nRMSE ``flag``, ``reasons`` and a
            ``groups`` table. Unscored groups do not vote. With no scored
            groups the flag is ``not_evaluated``. Overrides apply to this call
            only. Disabled post-fit QC uses the defaults for this diagnostic.
        """
        config = self._rmse_config(threshold_percent, min_response, fail_threshold_percent)
        results = {}
        names = self.fittings_names if fitting_names is None else fitting_names
        for name in names:
            fit = self.fittings[name]
            if not isinstance(fit, KineticsFitter) or fit.fit_params_ss is None:
                continue
            self._validate_surface_result(name)
            groups = steady_state_fit_errors(fit, config)
            flags = groups['Flag']
            scored = flags.isin(['pass', 'warn', 'fail']).sum()
            high = flags[flags.isin(['warn', 'fail'])].tolist()
            flag, reason = _rmse_decision(config, scored, high, 'Smax groups')
            results[name] = {'flag': flag, 'reasons': [reason] if reason else [], 'groups': groups}
        return results

    def classify_steady_state_fits(self, *, fitting_names=None, diagnostics=False):
        """Evaluate parameter bounds and nRMSE for active steady-state surface fits.

        A Kd or fitted sigma near a bound fails the fit. Other parameters
        near a bound contribute warnings. The group nRMSE verdict can also
        warn or fail the fit. No scorable groups give a warning.
        See :ref:`surface-ss-postfit-qc`.

        Parameters
        ----------
        fitting_names : iterable of str, optional
            Names to classify. Omit to evaluate all active steady-state fits.
        diagnostics : bool, optional
            Include dataset checks, individual parameter and Smax group flags.

        Returns
        -------
        dict of str to dict
            Each fit with a steady-state bounds table has a ``flag`` ('pass',
            'warn' or 'fail') and ``reasons``, failures first. Returns an empty
            dictionary when post-fit QC is disabled.
        """
        if self.postfit_qc is False:
            return {}
        bounds = self.check_parameter_bounds(kind='steady_state', _fitting_names=fitting_names)
        errors = self.check_steady_state_fit_rmse(fitting_names=bounds)
        results = {}
        for name, check in bounds.items():
            fail, warn = _bound_reasons(self.fittings[name], check['parameters'], diagnostics=diagnostics)
            checks = {'bounds': _postfit_flag(fail, warn)}
            if name in errors:
                error = errors[name]
                checks['nrmse'] = error['flag']
                (fail if error['flag'] == 'fail' else warn).extend(error['reasons'])
            results[name] = {'flag': _postfit_flag(fail, warn), 'reasons': fail + warn}
            if diagnostics:
                results[name].update(checks=checks, bounds=check)
                if name in errors:
                    results[name]['nrmse'] = errors[name]
        return results

    def classify_kinetics_fits(self, *, fitting_names=None, diagnostics=False):
        """
        Classify the active kinetic fit of each surface fitting by how far to trust it.

        Combines check_parameter_bounds, check_kinetics_fit_rmse,
        check_dissociation_fraction and the induced-fit signal ratio warning
        using the analyzer's postfit_qc configuration.
        Kinetic submissions call this method for successful surface fits. Call
        it directly to evaluate active fits. Returns an empty dictionary when
        post-fit QC is disabled. See :ref:`surface-postfit-qc` for the default
        decision rules, including how scored curves are counted in MCK and SCK.

        If a dissociation-only fit omits the entire highest dose, weak decay
        at the highest fitted dose adds a warning without changing how
        parameter bounds are scored.

        Parameters
        ----------
        fitting_names : iterable of str, optional
            Names to classify. Omit to classify all active kinetic fits.
        diagnostics : bool, optional
            Include the effective dataset checks as well as the underlying
            bounds, nRMSE and dissociation diagnostics.

        Returns
        -------
        dict of str to dict
            One entry per surface fitting with a stored kinetic bounds table,
            keyed by fitting name. 'flag' is 'fail' if any check contributes a
            failure, 'warn' if any check contributes a warning in the absence
            of a failure, and 'pass' otherwise. 'reasons' lists failures before
            warnings and is empty for 'pass'.
        """
        config = self.postfit_qc
        if config is False:
            return {}
        bounds = self.check_parameter_bounds(_fitting_names=fitting_names)
        fractions = self.check_dissociation_fraction(_fitting_names=bounds)

        results = {}
        for name, errors in self.check_kinetics_fit_rmse(_fitting_names=bounds).items():
            fit = self.fittings[name]
            fraction = fractions[name]
            upper_limit = fit.signal_disso_fit is not None and fraction['flag'] == 'warn'

            fitted = bounds[name]['parameters']
            fail, warn = _bound_reasons(fit, fitted, upper_limit=upper_limit, diagnostics=diagnostics)
            checks = {'bounds': _postfit_flag(fail, warn)}

            # Only curves with at least one scored phase contribute to the fraction.
            traces = errors['traces']
            scored = traces.loc[traces['Flag'].isin(['pass', 'warn', 'fail']), 'Trace'].nunique()
            high = [curve['Flag'] for curve in errors['flagged_curves']]
            # A measurable SCK wash can have small residuals even when the
            # remaining observations cannot separate Kd from Smax.
            if getattr(fit, 'fit_model', None) == 'one_site_association_and_dissociation':
                retained = traces.loc[traces['Fitted points'] > 0]
                wash_only = retained['Phase'].eq('Dissociation').all()
                if wash_only or not scored:
                    doses = retained['Analyte_concentration_micromolar']
                    single_dose = wash_only and doses.nunique() == 1 and doses.gt(0).all()
                    checks['single_dose_wash'] = 'warn' if single_dose else 'pass'
                    if single_dose:
                        warn.append('Kd and Smax may be poorly determined from washes at only one dose')
            flag, reason = _rmse_decision(config, scored, high, 'curves')
            checks['nrmse'] = flag
            if reason:
                (fail if flag == 'fail' else warn).append(reason)

            if fit.signal_disso_fit is not None:
                checks['dissociation_fraction'] = fraction['flag']
            if upper_limit:
                warn.append('the signal barely dissociates: k_off and Kd may only be upper limits')
            elif (fraction['flag'] == 'not_evaluated' and
                  getattr(fit, 'fit_model', None) == 'one_site_dissociation'):
                # A skipped dose must not hide weak decay or relax a bound failure.
                indices = fit._dissociation_fit_data()[0]
                checks['dissociation_fraction'] = _dissociation_fraction_flag(fraction['curves'].iloc[indices])
                if checks['dissociation_fraction'] == 'warn':
                    warn.append('k_off may only be an upper limit because the highest fitted '
                                'concentration barely dissociates')

            # Only variable-signal induced fits have this row in the active fit.
            ratios = fitted.loc[fitted['Parameter'] == 'Signal ratio (AL/ALint)', 'Value']
            if not ratios.empty:
                ratio = ratios.iloc[0]
                threshold = config.signal_ratio_warn_threshold_percent
                # Form both endpoints exactly from the entered percentage
                # before rounding to float, so e.g. 0.829 passes at 17.1%.
                delta = Fraction(str(threshold)) / 100
                outside = ratio < float(1 - delta) or ratio > float(1 + delta)
                checks['signal_ratio'] = 'warn' if outside else 'pass'
                if outside:
                    warn.append(f'the fitted signal ratio (AL/ALint = {ratio:g}) implies a signal amplitude '
                                f'difference of more than {threshold:g}% between the induced and intermediate complexes')

            results[name] = {'flag': _postfit_flag(fail, warn), 'reasons': fail + warn}
            if diagnostics:
                results[name].update(checks=checks, bounds=bounds[name], nrmse=errors, dissociation=fraction)

        return results

    def create_export_df(self, type='raw'):
        """Combine the kinetics exports in fitting order.

        Parameters
        ----------
        type : {'raw', 'fit', 'fitted'}, optional
            Export observations (default) or kinetic predictions. Surface
            fits contribute only phases with predictions to fitted exports.

        Returns
        -------
        pandas.DataFrame
            Surface exports include the analyzer's fitting name in ``Fitting``.
            Use ``Fitting`` and ``Trace`` together to identify a curve because trace
            numbers restart within each fitting. ``ID`` keeps the group or trace
            name. Solution exports retain their original columns.
        """
        frames = []
        for name in self.fittings_names:
            fit = self.fittings[name]
            try:
                frame = fit.create_export_df(type=type)
            except ValueError as error:
                raise ValueError(f"{name}: {error}") from error
            if isinstance(fit, KineticsFitter):
                frame['Fitting'] = name
            frames.append(frame)

        # Empty exports from skipped fits can coerce numerical columns to object.
        populated = [frame for frame in frames if not frame.empty]
        if not populated:
            return frames[0] if frames else pd.DataFrame()
        return pd.concat(populated, ignore_index=True)
