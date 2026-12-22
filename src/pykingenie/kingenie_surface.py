"""Read and write surface sensorgrams in the KinGenie CSV format."""

import json


import pandas as pd
import numpy  as np

from .surface_exp import SurfaceBasedExperiment
from .fitter_surface import KineticsFitter
from .utils.fitting_surface import _sck_sampling_gaps
from .utils.text_io import read_delimited_table


_CONCENTRATION = 'Analyte_concentration_micromolar_constant'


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
        """

        df = read_delimited_table(file)

        if df.empty or df['Smax'].isna().any():
            raise ValueError("Each simulated trace needs an Smax value.")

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
                    'SampleID': 'simulation',
                    'Replicate': 1,
                    'Loading_location': loading,
                    'Experiment': self.name,
                })
                if densities.ngroups > 1:
                    rows[-1]['Smax'] = smax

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
    if fit.cycle_id is not None and fit.cycle_id[indices[0]] is None:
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


def surface_csv_tables(fit, export_type="raw"):
    """Build KinGenie CSV tables for the selected traces of one surface fitter.

    Return a list of dictionaries with a DataFrame under "table", one-based
    "traces" in the source fitter and a list of "warnings". Independent
    injections share a table. Each uninterrupted linked series has its own
    table. Choose "raw" for observations or "fit"/"fitted" for predictions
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
    # The reader groups by Smax. A categorical label avoids inventing a
    # measured capacity for raw traces or changing groups after a fit.
    frame["Smax"] = "group_" + frame["Smax_ID"].astype(str)
    columns = ["Time", "Signal", "Smax", _CONCENTRATION, "Injection_concentration_micromolar", "Trace", "Smax_ID"]
    for traces, linked in _series(fit):
        table = frame.loc[frame["Trace"].isin(traces), columns].copy()
        warnings = []
        if linked:
            # Cycle in KinGenieCsv numbers injections within one series.
            table["Cycle"] = table["Trace"] - traces[0] + 1
            if table["Smax"].nunique() > 1:
                table["Smax"] = "linked"
                warnings.append("This series shares one CSV sensor. Original capacity groups are in Smax_ID.")
        timing = _timing_options(fit, traces)
        if "initial_state_traces" in timing:
            warnings.append(
                "A restart requires estimating the starting occupancy again. "
                "The CSV does not contain earlier omitted injections."
            )
        if timing:
            # One optional JSON cell per file, readable with standard PyKinGenie
            # constructor arguments. KinGenieCsv ignores unrecognized columns.
            table["KineticsFitter_options"] = ""
            table.at[table.index[0], "KineticsFitter_options"] = json.dumps(timing, allow_nan=False, default=float)
            warnings.append(
                "The standard reader ignores KineticsFitter_options in the first row. "
                "Use read_surface_fitter(..., restore_options=True) to restore timing and restart settings."
            )
        records.append({"table": table.reset_index(drop=True), "traces": traces, "warnings": warnings})
    return records


def write_surface_csv(table, destination):
    """Write one surface_csv_tables DataFrame to a path or open text stream."""
    table.to_csv(destination, index=False, float_format="%.17g")


def _read_timing_options(frame, count, linked):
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
               "cycle_transitions", "is_single_cycle", "cycle_id"}
    if not isinstance(options, dict) or set(options).difference(allowed):
        raise ValueError(f"Unsupported {key}.")
    if "is_single_cycle" in options and (linked or options["is_single_cycle"] is not True):
        raise ValueError("Invalid timing mode for this series.")
    if "cycle_id" in options and (linked or options["cycle_id"] != [None] * count):
        raise ValueError("Only independent cycle IDs are allowed outside a linked series.")
    if "initial_state_traces" in options:
        starts = options["initial_state_traces"]
        if (not isinstance(starts, list) or any(type(i) is not int or not 0 <= i < count for i in starts)
                or len(set(starts)) != len(starts) or (linked and starts != [0])):
            raise ValueError("Invalid restart indices for this series.")

    for field in ("association_delays", "phase_switches", "cycle_transitions"):
        if field not in options:
            continue
        entries = options[field]
        if not isinstance(entries, list) or len(entries) != count:
            raise ValueError(f"{field} needs one entry per trace.")
        if field == "association_delays":
            if any(type(x) not in (int, float) for x in entries) or (linked and any(entries[1:])):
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
    if transitions is not None and (not linked or transitions[0] is not None):
        raise ValueError("cycle_transitions require a preceding linked injection.")
    _sck_sampling_gaps(transitions, count, options.get("association_delays"))
    return options


def read_surface_fitter(file, *, restore_options=False):
    """Read one exported surface CSV as a new, unfitted KineticsFitter.

    Use the explicit Trace and Smax_ID columns to preserve trace order and
    group membership, even for interleaved densities or a one-trace restart.
    Pass restore_options=True to validate and apply the optional timing and
    restart metadata. Estimated occupancy values and omitted observations
    cannot be recovered. Use KinGenieCsv.read_csv for older simulation files
    without trace identifiers.
    """
    # Parse the 17-digit fields from decimal strings to retain the exact
    # value of both float32 instrument clocks and float64 predictions.
    frame = read_delimited_table(file, dtype={"Time": str, "Signal": str, _CONCENTRATION: str})
    required = {"Time", "Signal", "Trace", "Smax_ID", _CONCENTRATION}
    if frame.empty or required.difference(frame) or frame[["Trace", "Smax_ID"]].isna().any().any():
        raise ValueError("Expected a surface export with Trace, Smax_ID, time, signal and dose.")
    linked = "Cycle" in frame
    times, signals, washes, responses, doses, groups = [], [], [], [], [], []
    for number, (trace, rows) in enumerate(frame.groupby("Trace", sort=False), 1):
        dose = rows[_CONCENTRATION].astype(float)
        assoc, diss = rows[dose > 0], rows[dose == 0]
        if (assoc.empty or diss.empty or not np.isfinite(dose).all()
                or (dose < 0).any() or dose[dose > 0].nunique() != 1
                or (dose.iloc[:len(assoc)] == 0).any() or rows["Smax_ID"].nunique() != 1):
            raise ValueError(f"Trace {trace} needs one injection followed by its wash and one Smax_ID.")
        if linked and not rows["Cycle"].eq(number).all():
            raise ValueError(f"Unexpected cycle order at trace {trace}.")
        times.append(assoc["Time"].to_numpy(dtype=float))
        signals.append(assoc["Signal"].to_numpy(dtype=float))
        washes.append(diss["Time"].to_numpy(dtype=float))
        responses.append(diss["Signal"].to_numpy(dtype=float))
        doses.append(float(dose.iloc[0]))
        groups.append(rows["Smax_ID"].iloc[0])

    count = len(doses)
    options = _read_timing_options(frame, count, linked) if restore_options else {}
    if linked:
        options["cycle_id"] = [0] * count
    return KineticsFitter(
        times, signals, doses, washes, responses, smax_id=groups,
        name_lst=[f"group_{group}" for group in dict.fromkeys(groups)],
        **options,
    )
