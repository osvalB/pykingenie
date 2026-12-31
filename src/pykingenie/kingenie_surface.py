"""Read and write surface sensorgrams in the KinGenie CSV format."""
# AI-assisted changes for SCK cycle baseline metadata.

import json
from os import PathLike
from pathlib import Path

import pandas as pd
import numpy  as np

from .surface_exp import SurfaceBasedExperiment
from .fitter_surface import KineticsFitter
from .utils.fitting_surface import _sck_sampling_gaps
from .utils.text_io import read_delimited_table
from .utils.processing import association_state_flags


_CONCENTRATION = 'Analyte_concentration_micromolar_constant'


def _cycle_references(cycles, washes):
    """Expand final-wash references before a later selection can drop those washes."""
    if cycles is None or washes is None:
        return None
    final = {c: ref for c, ref in zip(cycles, washes, strict=True) if c is not None}
    return [final.get(c) for c in cycles] if any(final.values()) else None


def _export_read_options(columns):
    """Read literal IDs and keep exact decimal parsing specific to fitter exports."""
    types = {}
    if {"Trace", "Smax_ID"} <= set(columns):
        types.update({"Time": str, "Signal": str, _CONCENTRATION: str})
    if "SampleID" in columns:
        # Both "0007" and "NA" can be identifiers. Blank cells still mark
        # missing observations, independent cycles and optional metadata.
        types["SampleID"] = str
        return dict(dtype=types, keep_default_na=False, na_values=[""], skipinitialspace=False)
    return dict(dtype=types)


def _export_sample_id(frame):
    """Return only a declared identity. Never promote a filename to a saved ID."""
    if "SampleID" in frame:
        ids = [s for s in frame["SampleID"].dropna().unique() if s.strip()]
        if len(ids) > 1:
            raise ValueError("A surface export must contain only one SampleID.")
        if ids:
            return ids[0]
    return None


def _filename_id(file):
    path = file if isinstance(file, (str, PathLike)) else getattr(file, "name", None)
    if isinstance(path, (str, PathLike)):
        return Path(path).stem
    return None


def _injections(series, single_cycle):
    """Yield each injection with the wash that follows it at this density."""
    if single_cycle:
        yield from series.groupby('Cycle', sort=True)
    else:
        # Without cycle numbers, a positive concentration starts an injection.
        dose = series[_CONCENTRATION]
        starts = (dose > 0) & dose.ne(dose.shift())
        for number, injection in series.groupby(starts.cumsum(), sort=False):
            if number:
                yield number, injection


class KinGenieCsv(SurfaceBasedExperiment):
    """
    A class used to represent a KinGenie surface-based simulation.
    
    This class handles data from KinGenie simulation CSV files that can be exported 
    from the Simulation panel.

    Parameters
    ----------
    name : str, optional
        Name of the experiment. Default is 'kingenie_csv'.

    Attributes
    ----------
    name : str
        Name of the experiment.
    fn : str
        File name.
    xs : list of list of numpy.ndarray
        List of time values for each sensor and phase. Structure is:
        [sensor_1[assoc_phase, disso_phase], sensor_2[assoc_phase, disso_phase], ...].
    ys : list of list of numpy.ndarray
        List of signal values for each sensor and phase. Structure is:
        [sensor_1[assoc_phase, disso_phase], sensor_2[assoc_phase, disso_phase], ...].
    no_sensors : int
        Number of sensors.
    sensor_names : list of str
        List of sensor names, one per sensor.
    sensor_names_unique : list of str
        List of unique sensor names.
    ligand_conc_df : pandas.DataFrame
        DataFrame with the ligand concentration information.
    df_steps : pandas.DataFrame
        DataFrame with step information (association, dissociation).
    traces_loaded : bool
        Whether traces have been loaded.
        
    Notes
    -----
    The CSV file should contain columns for Time, Signal, Smax, and 
    Analyte_concentration_micromolar_constant. For single cycle kinetics,
    it should also include a Cycle column.
    """

    def _recorded_phase_start(self, sensor, step):
        """Return None because this CSV format records samples without phase start times."""
        # The CSV contains measured time points and phase labels only.
        return None

    _export_indices = None
    # Inferred labels for (standalone, combined) use. Explicit IDs have neither.
    _implicit_sample = None

    def __init__(self, name='kingenie_csv'):
        """Initialize a surface-based KinGenie CSV experiment named ``name``."""

        super().__init__(name, 'kingenie_csv')

    def read_csv(self, file):
        """
        Read the KinGenie CSV file containing surface-based simulation data.
        
        Parameters
        ----------
        file : str
            Path to the CSV file.
            
        Returns
        -------
        None
            The method populates class attributes with data from the CSV file.
            
        Notes
        -----
        The CSV file should have the following columns:
        - Time: time points of the simulation
        - Signal: signal values at each time point
        - Smax: maximum signal value
        - Analyte_concentration_micromolar_constant: analyte concentration
        - Cycle: (optional) cycle number for single cycle kinetics
        
        This method creates the following attributes:
        - self.xs: list of time values for each sensor and phase
        - self.ys: list of signal values for each sensor and phase
        - self.no_sensors: number of sensors
        - self.sensor_names: list of sensor names
        - self.ligand_conc_df: DataFrame with concentration information
        - self.df_steps: DataFrame with step information
        
        Multi-cycle exports can contain a single curve. Single-cycle
        exports retain one row per injection in cycle order, including
        repeated concentrations. Each Smax value identifies one density
        with its own capacity. Independent injections after a wash stay
        separate even when they use the same concentration.
        Comma, semicolon and tab separators are detected automatically, with
        standard CSV quoting and decimal-point numeric values.
        PyKinGenie exports carry explicit trace and capacity IDs. Restore
        their acquisition settings by default when generating fitters.
        """

        df = read_delimited_table(file, options_from_header=_export_read_options)
        if "KineticsFitter_options" in df or {"Trace", "Smax_ID"} <= set(df):
            self._load_export(_parse_export(df, file, restore_options=True))
            return

        if df.empty or df['Smax'].isna().any():
            raise ValueError("Each simulated trace needs an Smax value.")

        sample_id = _export_sample_id(df)
        n_cycles = 0
        if 'Cycle' in df and df['Cycle'].notna().any():
            cycles = pd.to_numeric(df['Cycle'], errors='coerce')
            if not np.isfinite(cycles).all() or not (cycles % 1 == 0).all():
                raise ValueError("Each injection needs a finite integer cycle number.")
            df['Cycle'] = cycles
            n_cycles = cycles.nunique()
        single_cycle = n_cycles > 1
        loading = '1' if single_cycle else '2'
        xs, ys, sensors, rows = [], [], [], []
        starts, locations = [], []

        # KinGenie interleaves densities within each cycle.
        densities = df.groupby('Smax', sort=False)
        for smax, series in densities:
            if not (series[_CONCENTRATION] > 0).any():
                raise ValueError(f"Smax {smax} has no association data.")
            if single_cycle and series['Cycle'].nunique() != n_cycles:
                raise ValueError(f"Smax {smax} must include every cycle in the simulation.")

            for i, (number, injection) in enumerate(_injections(series, single_cycle)):
                if not single_cycle or i == 0:
                    sensors.append(f'sim. sensor {len(sensors) + 1}')
                    xs.append([])
                    ys.append([])

                dose = injection[_CONCENTRATION]
                assoc = injection[dose > 0]
                diss = injection[dose == 0]
                if assoc[_CONCENTRATION].nunique() != 1:
                    raise ValueError(
                        f"Cycle {number} must contain one positive analyte concentration for Smax {smax}.")
                if densities.ngroups > 1 and diss.empty:
                    raise ValueError(f"Missing wash for Smax {smax}, cycle {number}.")

                location = str(int(number) + 1) if single_cycle else '1'
                for phase in (assoc, diss):
                    xs[-1].append(phase['Time'].to_numpy())
                    ys[-1].append(phase['Signal'].to_numpy())

                # Sensors share the step table but retain their own time arrays.
                if len(sensors) == 1:
                    starts.extend([assoc['Time'].iloc[0], assoc['Time'].iloc[-1]])
                    locations.extend([location, '999' if single_cycle else '3'])

                rows.append({
                    'Sensor': sensors[-1],
                    'Analyte_location': location,
                    'Concentration_micromolar': assoc[_CONCENTRATION].iloc[0],
                    'SampleID': sample_id or 'simulation',
                    'Replicate': 1,
                    'Loading_location': loading,
                    'Experiment': self.name,
                })
                if densities.ngroups > 1:
                    rows[-1]['Smax'] = smax

        self._sensor_metadata = ()
        self._export_indices = None
        # Keep the legacy single-run lookup, but use the filename when more
        # runs are loaded and never write the placeholder as a declared ID.
        self._implicit_sample = None if sample_id else ("simulation", _filename_id(file) or self.name)
        self.xs, self.ys = xs, ys
        self.sensor_names = sensors
        self.no_sensors = len(sensors)
        self.ligand_conc_df = pd.DataFrame(rows)
        self.no_steps = len(starts)
        pairs = self.no_steps // 2
        self.df_steps = pd.DataFrame({
            '#Step': np.arange(1, self.no_steps + 1),
            'Name': ['Association', 'Dissociation'] * pairs,
            'Type': ['ASSOC', 'DISASSOC'] * pairs,
            'Start': starts,
            'Column_location': locations,
            'Loading_location': [loading, 'NA'] * pairs,
        })
        self.create_unique_sensor_names()
        self.traces_loaded = True

    def _load_export(self, fit):
        """Expose each exported trace as an editable sensor on its original clock."""
        sample_id = fit.sample_id or self.name
        self._implicit_sample = ((sample_id, sample_id)
                                 if fit.sample_id == fit._inferred_sample_id else None)
        self.no_sensors = len(fit.lig_conc_lst)
        self._sensor_metadata = ("_export_indices",)
        self._export_indices = list(range(self.no_sensors))
        # Keep the original linkage even after a user deselects a sensor.
        self._chained = np.zeros(self.no_sensors, dtype=bool)
        if fit.is_single_cycle and fit.cycle_id is None:
            empty, self._chained = association_state_flags(fit.time_assoc_lst, fit.time_disso_lst)
            self._clock_cycles = np.cumsum(empty)
        self._export_options = {
            key: getattr(fit, key) for key in (
                "trim_time", "is_single_cycle", "cycle_id", "initial_state_traces",
                "cycle_transitions", "association_delays", "phase_switches", "dissociation_baselines",
                "cycle_baselines",
            )
        }
        self.sensor_names = [f"sim. sensor {i + 1}" for i in self._export_indices]
        self.xs = [list(pair) for pair in zip(fit.time_assoc_lst, fit.time_disso_lst)]
        self.ys = [list(pair) for pair in zip(fit.assoc_lst, fit.disso_lst)]
        self.no_steps = 2
        self.df_steps = pd.DataFrame({
            "#Step": [1, 2], "Name": ["Association", "Dissociation"], "Type": ["ASSOC", "DISASSOC"],
            "Start": [self.xs[0][0][0], self.xs[0][1][0]],
            "Column_location": ["1", "3"], "Loading_location": ["2", "NA"],
        })
        self.ligand_conc_df = pd.DataFrame({
            "Sensor": self.sensor_names, "SampleID": sample_id, "Experiment": self.name,
            "Replicate": 1, "Analyte_location": 1, "Loading_location": 2,
            "Concentration_micromolar": fit.lig_conc_lst, "Smax": fit.smax_id,
        })
        if fit.cycle_id is not None:
            self.ligand_conc_df["Cycle_ID"] = fit.cycle_id
        self.create_unique_sensor_names()
        self.traces_loaded = True

    def get_step_xy(self, sensor_name, location_loading, location_sample,
                    step_type="ASSOC", replicate=1, type="y"):
        """Exported clocks already use the fitter's time origin, including carryover."""
        data = super().get_step_xy(sensor_name, location_loading, location_sample, step_type, replicate, type)
        if type == "x" and self._export_indices is not None:
            return self.xs[self.sensor_names.index(sensor_name)][int(step_type == "DISASSOC")]
        return data

    def _export_selection(self, selected, *, joint, infer):
        """Map saved settings to live sensors without reusing any saved response."""
        if self._export_indices is None:
            return infer()  # Ordinary simulation, with acquisition steps inferred from the file.
        indices = {row: self._export_indices[self.sensor_names.index(sensor)]
                   for row, sensor in selected.Sensor.items()}
        order = sorted(indices, key=indices.get)
        source = [indices[row] for row in order]
        saved = self._export_options
        cycles = saved["cycle_id"]
        # Infer the new order after explicit regrouping, while retaining
        # trace metadata and transitions that still connect the same pair.
        current = selected.loc[order, "Cycle_ID"] if "Cycle_ID" in selected else [None] * len(order)
        options = {"is_single_cycle": saved["is_single_cycle"]}
        if any((None if pd.isna(c) else c) != (cycles[i] if cycles is not None else None)
               for i, c in zip(source, current)):
            order, options = infer()
            source = [indices[row] for row in order]
        elif cycles is not None:
            options["cycle_id"] = [cycles[i] for i in source]
        elif joint and saved["is_single_cycle"]:
            # Resolve implicit linkage on the original clock before joining
            # another file whose first injection starts a separate series.
            options["cycle_id"] = [self._clock_cycles[i] for i in source]
        options["trim_time"] = saved["trim_time"]
        for key in ("phase_switches", "association_delays", "dissociation_baselines", "cycle_baselines"):
            if saved[key] is not None:
                options[key] = [saved[key][i] for i in source]
        # A new omission breaks the incoming transition, just like a restart
        # recorded before export. Keep following adjacent transitions intact.
        starts = set(options.get("initial_state_traces", ()))
        groups = options.get("cycle_id")
        transitions = []
        recorded = saved["cycle_transitions"]
        for j, i in enumerate(source):
            adjacent = j > 0 and source[j - 1] == i - 1
            linked = self._chained[i] if cycles is None else (
                i > 0 and cycles[i] is not None and cycles[i] == cycles[i - 1])
            if i in saved["initial_state_traces"] or (linked and not adjacent):
                starts.add(j)
            same_cycle = (groups is not None and j > 0 and groups[j] is not None
                          and groups[j] == groups[j - 1])
            if options.get("association_delays") is not None and (same_cycle or j in starts):
                options["association_delays"][j] = 0.
            keep = adjacent and same_cycle and j not in starts
            transitions.append(recorded[i] if recorded is not None and keep else None)
        options["initial_state_traces"] = sorted(starts)
        if any(transitions):
            options["cycle_transitions"] = transitions
        return order, options


def _series(fit):
    """Group independent traces together and split linked traces at restarts."""
    independent = []
    linked = []
    previous = None
    for i in range(len(fit.lig_conc_lst)):
        cycle = fit.cycle_id[i] if fit.cycle_id is not None else None
        if cycle is None:
            independent.append(i + 1)
        else:
            if cycle != previous or i in fit.initial_state_traces:
                linked.append([])
            linked[-1].append(i + 1)
        previous = cycle
    if independent:
        yield independent, False
    for traces in linked:
        yield traces, True


def _timing_options(fit, traces):
    """Keep recorded phase boundaries that the standard CSV reader cannot infer."""
    indices = [trace - 1 for trace in traces]
    options = {}
    if fit.trim_time:
        options["trim_time"] = fit.trim_time
    # Preserve the acquisition mode when no linked IDs imply it. An explicit
    # list of None IDs also disables automatic linkage based on the clock.
    if fit.is_single_cycle and (fit.cycle_id is None or all(c is None for c in fit.cycle_id)):
        options["is_single_cycle"] = True
    if fit.cycle_id is not None and all(fit.cycle_id[i] is None for i in indices):
        options["cycle_id"] = [None] * len(indices)
    starts = [local for local, source in enumerate(indices) if source in fit.initial_state_traces]
    if starts:
        options["initial_state_traces"] = starts
    if fit.association_delays is not None:
        delays = [fit.association_delays[i] for i in indices]
        if any(delays):
            options["association_delays"] = delays
    if fit.phase_switches is not None:
        switches = [fit.phase_switches[i] for i in indices]
        if any(switches):
            options["phase_switches"] = switches
    if fit.cycle_transitions is not None:
        transitions = [None] + [fit.cycle_transitions[i] for i in indices[1:]]
        if any(transitions):
            options["cycle_transitions"] = transitions
    return options


def surface_csv_tables(fit, export_type="raw", *, split_series=False):
    """Build KinGenie CSV tables for the selected traces of one surface fitter.

    Return a list of dictionaries with a DataFrame under "table", one-based
    "traces" in the source fitter and a list of "warnings". Keep the whole
    dataset together by default, including independent and restarted traces.
    Each table includes a declared SampleID when available. Inferred
    filenames and the default legacy simulation label stay local to the reader.
    Use split_series=True for separate uninterrupted series for other readers.
    Choose "raw" for observations or "fit"/"fitted" for predictions
    of both phases. For an archived fit, use the analyzer's surface_results
    view first. No files are created here.
    """
    if export_type not in ("raw", "fit", "fitted"):
        raise ValueError("export_type must be raw, fit or fitted.")
    if not len(fit.lig_conc_lst) or any(not np.isfinite(c) or c <= 0 for c in fit.lig_conc_lst):
        raise ValueError("Surface CSV requires a positive finite dose for each injection.")
    records = []
    frame = fit.create_export_df(type=export_type)
    phases = frame.groupby("Trace")["Type"].nunique()
    if len(phases) != len(fit.lig_conc_lst) or (phases != 2).any():
        raise ValueError(
            "Surface CSV needs both association and dissociation for every trace."
        )
    frame = frame.rename(columns={"Analyte_concentration_micromolar": _CONCENTRATION})
    frame["Smax_ID"] = frame["Trace"].map(dict(enumerate(fit.smax_id, 1)))
    # Legacy readers group by Smax. A categorical label avoids inventing a
    # measured capacity for raw traces or changing groups after a fit.
    frame["Smax"] = "group_" + frame["Smax_ID"].astype(str)
    columns = ["Time", "Signal", "Smax", _CONCENTRATION, "Injection_concentration_micromolar", "Trace", "Smax_ID"]
    if isinstance(fit.sample_id, str) and fit.sample_id.strip() and fit.sample_id != fit._inferred_sample_id:
        frame["SampleID"] = fit.sample_id
        columns.append("SampleID")
    series = list(_series(fit))
    if not split_series and len(series) > 1:
        # Cycle numbers in older files denote injection order within ONE series.
        # A separate ID column preserves joint fitting across multiple series.
        series = [(list(range(1, len(fit.lig_conc_lst) + 1)), False)]
        distinct = dict.fromkeys(c for c in fit.cycle_id if c is not None)
        codes = {key: i for i, key in enumerate(distinct)}
        labels = {i: codes.get(key) for i, key in enumerate(fit.cycle_id, 1)}
        frame["Cycle_ID"] = frame["Trace"].map(labels).astype("Int64")
        columns.append("Cycle_ID")
    for traces, linked in series:
        table = frame.loc[frame["Trace"].isin(traces), columns].copy()
        warnings = []
        if linked:
            # Cycle in KinGenieCsv numbers injections within one series.
            table["Cycle"] = table["Trace"] - traces[0] + 1
            if table["Smax"].nunique() > 1:
                table["Smax"] = "linked"
                warnings.append("Legacy readers share one sensor for this series. Smax_ID preserves the original capacity groups.")
        timing = _timing_options(fit, traces)
        for key in ("dissociation_baselines", "cycle_baselines"):
            baselines = getattr(fit, key)
            if baselines is None:
                continue
            references = [baselines[i - 1] for i in traces]
            timing[key] = [
                [float(b[0]), bool(b[1])] if b is not None and np.isfinite(b[0]) else None
                for b in references
            ]
        # Keep the existing CSV schema for complete cycles.
        if "cycle_baselines" in timing and fit.cycle_id is not None:
            cycles = [fit.cycle_id[i - 1] for i in traces]
            if timing["cycle_baselines"] == _cycle_references(cycles, timing.get("dissociation_baselines")):
                del timing["cycle_baselines"]
        if "initial_state_traces" in timing:
            warnings.append(
                "A restart requires estimating the starting occupancy again. "
                "The CSV does not contain earlier omitted injections."
            )
        if timing:
            # Store validated constructor inputs once, never fitted parameters.
            table["KineticsFitter_options"] = ""
            table.at[table.index[0], "KineticsFitter_options"] = json.dumps(timing, allow_nan=False, default=float)
        records.append({"table": table.reset_index(drop=True), "traces": traces, "warnings": warnings})
    return records


def write_surface_csv(table, destination):
    """Write a fitter's full raw dataset or a surface_csv_tables DataFrame."""
    if isinstance(table, KineticsFitter):
        table = surface_csv_tables(table)[0]["table"]
    table.to_csv(destination, index=False, float_format="%.17g")


def _read_timing_options(frame, count, cycles):
    """Only the writer's supported timing settings can enter the fitter constructor."""
    key = "KineticsFitter_options"
    if key not in frame or frame[key].isna().all():
        return {}
    if frame[key].iloc[1:].notna().any():
        raise ValueError(f"{key} must appear only in the first row.")
    try:
        options = json.loads(frame[key].iloc[0])
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Invalid {key} JSON.") from exc
    allowed = {"trim_time", "initial_state_traces", "association_delays", "phase_switches",
               "cycle_transitions", "is_single_cycle", "cycle_id", "dissociation_baselines", "cycle_baselines"}
    if not isinstance(options, dict) or set(options).difference(allowed):
        raise ValueError(f"Unsupported {key}.")
    for field in ("dissociation_baselines", "cycle_baselines"):
        if field not in options:
            continue
        baseline = options[field]
        if not isinstance(baseline, list) or len(baseline) != count or any(
            b is not None and (not isinstance(b, list) or len(b) != 2
                               or type(b[0]) not in (int, float) or not np.isfinite(b[0])
                               or type(b[1]) is not bool) for b in baseline
        ):
            raise ValueError(f"Invalid {field}.")
        options[field] = [None if b is None else tuple(b) for b in baseline]
    if "is_single_cycle" in options and (cycles is not None or options["is_single_cycle"] is not True):
        raise ValueError("Invalid timing mode for this series.")
    if "cycle_id" in options and (cycles is not None or options["cycle_id"] != [None] * count):
        raise ValueError("Only independent cycle IDs are allowed outside a linked series.")
    if "initial_state_traces" in options:
        starts = options["initial_state_traces"]
        if (not isinstance(starts, list) or any(type(i) is not int or not 0 <= i < count for i in starts)
                or len(set(starts)) != len(starts) or ("Cycle" in frame and starts != [0])):
            raise ValueError("Invalid restart indices for this series.")

    for field in ("association_delays", "phase_switches", "cycle_transitions"):
        if field not in options:
            continue
        entries = options[field]
        if not isinstance(entries, list) or len(entries) != count:
            raise ValueError(f"{field} needs one entry per trace.")
        if field == "association_delays":
            if any(type(x) not in (int, float) for x in entries) or (
                cycles is not None and any(entries[i] and cycles[i] is not None and cycles[i] == cycles[i - 1]
                                           for i in range(1, count))
            ):
                raise ValueError("Invalid association_delays for this series.")
        else:
            for i, pair in enumerate(entries):
                if pair is None:
                    continue
                if (not isinstance(pair, list) or len(pair) != 2
                        or any(type(x) not in (int, float) for x in pair)):
                    raise ValueError(f"{field} requires time pairs or null.")
                entries[i] = tuple(pair)
    transitions = options.get("cycle_transitions")
    if transitions is not None and (cycles is None or transitions[0] is not None):
        raise ValueError("cycle_transitions require a preceding linked injection.")
    _sck_sampling_gaps(transitions, count, options.get("association_delays"))
    return options


def read_surface_fitter(file, *, restore_options=True):
    """Read one exported surface CSV as a new, unfitted KineticsFitter.

    Use the explicit Trace and Smax_ID columns to preserve trace order and
    group membership, even for interleaved densities or a one-trace restart.
    Keep the file's SampleID in ``fit.sample_id``, falling back to the filename
    without its extension, or None for an unnamed stream without an ID.
    By default restore and validate timing, restart and baseline metadata.
    Set restore_options=False to ignore that optional metadata. Refit using
    the same model and settings. Use KinGenieCsv.read_csv for older simulation
    files without trace identifiers.
    """
    frame = read_delimited_table(file, options_from_header=_export_read_options)
    fit = _parse_export(frame, file, restore_options)
    fit.get_steady_state()
    return fit


def _parse_export(frame, file, restore_options):
    """Share one lossless, validated decoder across both public CSV readers."""
    required = {"Time", "Signal", "Trace", "Smax_ID", _CONCENTRATION}
    if frame.empty or required.difference(frame) or frame[["Trace", "Smax_ID"]].isna().any().any():
        raise ValueError("Expected a surface export with Trace, Smax_ID, time, signal and dose.")
    linked = "Cycle" in frame
    if linked and "Cycle_ID" in frame:
        raise ValueError("Specify either Cycle or Cycle_ID.")
    cycles = [] if linked or "Cycle_ID" in frame else None
    times, signals, washes, responses, doses, groups = [], [], [], [], [], []
    for number, (trace, rows) in enumerate(frame.groupby("Trace", sort=False), 1):
        dose = rows[_CONCENTRATION].astype(float)
        assoc, diss = rows[dose > 0], rows[dose == 0]
        if (assoc.empty or diss.empty or not np.isfinite(dose).all()
                or (dose < 0).any() or dose[dose > 0].nunique() != 1
                or (dose.iloc[:len(assoc)] == 0).any() or rows["Smax_ID"].nunique() != 1):
            raise ValueError(f"Trace {trace} needs one injection followed by its wash and one Smax_ID.")
        if linked:
            if not rows["Cycle"].eq(number).all():
                raise ValueError(f"Unexpected cycle order at trace {trace}.")
            cycles.append(0)
        elif cycles is not None:
            cycle = rows["Cycle_ID"].iloc[0]
            if rows["Cycle_ID"].nunique(dropna=False) != 1:
                raise ValueError(f"Expected one Cycle_ID for trace {trace}.")
            cycles.append(None if pd.isna(cycle) else cycle)
        times.append(assoc["Time"].to_numpy(dtype=float))
        signals.append(assoc["Signal"].to_numpy(dtype=float))
        washes.append(diss["Time"].to_numpy(dtype=float))
        responses.append(diss["Signal"].to_numpy(dtype=float))
        doses.append(float(dose.iloc[0]))
        groups.append(rows["Smax_ID"].iloc[0])

    count = len(doses)
    options = _read_timing_options(frame, count, cycles) if restore_options else {}
    if cycles is not None:
        association_state_flags(times, washes, cycles, cycle_transitions=options.get("cycle_transitions"))
        options["cycle_id"] = cycles
        if "cycle_baselines" not in options:
            options["cycle_baselines"] = _cycle_references(cycles, options.get("dissociation_baselines"))
    fit = KineticsFitter(
        times, signals, doses, washes, responses, smax_id=groups,
        name_lst=[f"group_{group}" for group in dict.fromkeys(groups)],
        **options,
    )
    fit.sample_id = _export_sample_id(frame)
    if fit.sample_id is None:
        fit.sample_id = fit._inferred_sample_id = _filename_id(file)
    return fit
