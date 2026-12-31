"""Base abstractions for surface-based kinetic experiments."""

import re
from functools import wraps
from weakref import WeakSet

import pandas as pd
import numpy  as np

import copy
import warnings

from .utils.observations import phase_edges
from .utils.processing import if_string_to_list, find_index_of_previous_step_type


def _sensor_edit(method):
    """Publish real changes once, including changes made before an exception."""
    @wraps(method)
    def edit(self, *args, **kwargs):
        changed = self._edited_sensors = set()
        try:
            return method(self, *args, **kwargs)
        finally:
            self.last_edited_sensors = frozenset(changed)
            del self._edited_sensors
            for analyzer in list(getattr(self, "_analyzers", ())):
                analyzer._sensors_changed(self, changed)
    return edit


class SurfaceBasedExperiment:
    """A class representing surface-based kinetics experiments.
    
    This class handles operations related to surface-based experiments,
    such as biolayer interferometry (BLI) or surface plasmon resonance (SPR).
    It provides functionality for data processing, analysis, and visualization.
    
    Parameters
    ----------
    name : str
        The name of the experiment.
    type : str
        The type of the experiment (e.g., 'Octet', 'SPR').
        
    Attributes
    ----------
    name : str
        The name of the experiment.
    type : str
        The type of the experiment.
    xs : list of list
        Time values for each sensor and step.
    ys : list of list
        Signal values for each sensor and step.
    sensor_names : list
        Names of the sensors.
    ligand_conc_df : pandas.DataFrame
        DataFrame containing ligand concentration information.
    df_steps : pandas.DataFrame
        DataFrame containing step information.
    steps_performed : list
        List of steps performed in the experiment.
    traces_loaded : bool
        Whether traces have been loaded.
    last_edited_sensors : frozenset
        Original names changed or removed by the most recent sensor edit.
    sample_plate_loaded : bool
        Whether the sample plate information has been loaded.
    """

    # Only readers with per-sensor metadata should move it with the traces.
    # A run-level file list can coincidentally have the same length.
    _sensor_metadata = ()

    def __init__(self, name, type):
        """Initialize the SurfaceBasedExperiment instance.
        
        Parameters
        ----------
        name : str
            The name of the experiment.
        type : str
            The type of the experiment (e.g., 'Octet', 'SPR').
        """

        self.name                = name
        self.type                = type

        self.xs                  = None
        self.ys                  = None
        self.last_edited_sensors = frozenset()
        self.sensor_names        = None
        self.ligand_conc_df      = None
        self.df_steps            = None
        self.steps_performed     = None
        self.traces_loaded       = False
        self.sample_plate_loaded = False

        self.fns                 = None
        self.exp_info            = None
        self.step_info           = None
        self.no_steps            = None
        self.no_sensors          = None
        self.sample_column       = None
        self.sample_row          = None
        self.sample_type         = None
        self.sample_id           = None
        self.sensor_names_unique = None
        self.sample_conc         = None
        self.sample_conc_labeled = None

    def _register_analyzer(self, analyzer):
        if not hasattr(self, "_analyzers"):
            self._analyzers = WeakSet()
        self._analyzers.add(analyzer)

    def __getstate__(self):
        """A copied or serialized experiment has no owners until registered."""
        return {k: v for k, v in vars(self).items() if k not in ("_analyzers", "_edited_sensors")}

    @_sensor_edit
    def delete_sensors(self, sensor_names):
        """Delete the requested sensors and associated clocks and metadata."""
        names = set(if_string_to_list(sensor_names))
        unknown = names.difference(self.sensor_names)
        if unknown:
            raise ValueError(f"Unknown sensors: {sorted(unknown)}")
        keep = [i for i, name in enumerate(self.sensor_names) if name not in names]
        for key in ("xs", "ys", "sensor_names", *self._sensor_metadata):
            values = getattr(self, key)
            setattr(self, key, [values[i] for i in keep])
        self._edited_sensors.update(names)
        self.no_sensors = len(keep)
        self.create_unique_sensor_names()
        if self.ligand_conc_df is not None:
            frame = self.ligand_conc_df
            self.ligand_conc_df = frame.loc[~frame["Sensor"].isin(names)].copy()

    def _append_sensor_clock(self, sensor):
        """Copy a sensor's time arrays so later edits cannot affect other traces."""
        self.xs.append(copy.deepcopy(self.xs[sensor]))
        for key in self._sensor_metadata:
            values = getattr(self, key)
            values.append(copy.deepcopy(values[sensor]))
        self.no_sensors = len(self.xs)

    def create_unique_sensor_names(self):
        """Create unique sensor names by adding the experiment name to each sensor name.
        
        This method updates the `sensor_names_unique` attribute by prefixing
        each sensor name with the experiment name.
        
        Returns
        -------
        None
            The method modifies the `sensor_names_unique` attribute in-place.
        """

        self.sensor_names_unique = [self.name + ' ' + sensor_name for sensor_name in self.sensor_names]

        return None

    def check_sensor_name(self, new_sensor_name):
        """Check if a sensor name already exists and modify it if necessary.
        
        Parameters
        ----------
        new_sensor_name : str
            The proposed name for a new sensor.
            
        Returns
        -------
        str
            The proposed name if available, otherwise the first available
            name with a suffix of ' rep', ' rep 2', ' rep 3', and so on.
        """
        used = set(self.sensor_names)
        if new_sensor_name not in used:
            return new_sensor_name

        candidate = f"{new_sensor_name} rep"
        number = 2
        while candidate in used:
            candidate = f"{new_sensor_name} rep {number}"
            number += 1
        return candidate

    def subtraction_one_to_one(self, sensor_name1, sensor_name2, inplace=True):
        """Subtract the signal of one sensor from another.

        The target keeps its time grid. Times matching within 1e-8 seconds
        use direct subtraction. Otherwise the reference is linearly interpolated
        within each step, using finite, strictly increasing clocks and at least
        two samples per sensor. No interpolation crosses a phase boundary.

        At most one target point per end may use the nearest reference segment
        extended by up to half the smaller median sampling interval. For unequal
        counts, a staggered endpoint may extend by less than one such interval.
        Reference gaps longer than two median intervals prevent interpolation.
        Incompatible sensors are left unchanged.
        
        Parameters
        ----------
        sensor_name1 : str
            Name of the sensor to subtract from.
        sensor_name2 : str
            Name of the sensor to subtract.
        inplace : bool, optional
            If True, the subtraction is done in place, otherwise a new sensor
            is created, by default True.
            
        Returns
        -------
        None
            The method modifies the instance attributes in-place.
            
        Notes
        -----
        This method modifies the following attributes:
        - self.xs
        - self.ys
        - self.sensor_names
        - self.ligand_conc_df
        
        Raises
        ------
        ValueError
            If a sensor is unknown or an in-place target is its own reference.
        RuntimeError
            If no traces are loaded or if sensors are incompatible.
        """

        self._subtract_sensor_pairs([(sensor_name1, sensor_name2)], inplace)

    @classmethod
    def _interpolate_reference(cls, x, ref_x, ref_y, location):
        """Evaluate one reference phase at the target times with bounded edge extension."""
        weights = cls._reference_weights(x, ref_x, location)
        return cls._apply_reference_weights(ref_y, weights, location)

    @staticmethod
    def _reference_weights(x, ref_x, location):
        """Validate bounded interpolation and return reference segments and weights."""
        error = f"Incompatible sampling times for {location}"
        if min(len(x), len(ref_x)) < 2:
            raise RuntimeError(error + " (insufficient samples for interpolation)")
        dt, ref_dt = np.diff(x), np.diff(ref_x)
        if np.any(dt <= 0) or np.any(ref_dt <= 0):
            raise RuntimeError(error + " (interpolation requires increasing times)")

        ref_interval = np.median(ref_dt)
        interval = min(np.median(dt), ref_interval)
        overhang = max(ref_x[0] - x[0], x[-1] - ref_x[-1])
        # Account for roundoff in timestamp differences at the scale of the clock.
        # The full-interval limit is exclusive. Half a step and a double gap are allowed.
        clock = max(abs(x[0]), abs(x[-1]), abs(ref_x[0]), abs(ref_x[-1]))
        tol = min(1e-8, 8 * np.spacing(max(clock, interval)))
        if (overhang >= interval - tol
                or (len(x) == len(ref_x) and overhang > interval / 2 + tol)
                or x[1] < ref_x[0] - tol or x[-2] > ref_x[-1] + tol):
            raise RuntimeError(error + " (insufficient overlap)")
        if np.any(ref_dt > 2 * ref_interval + tol):
            raise RuntimeError(error + " (gap in reference data)")

        # Clipping the segment index extends only the first or last segment.
        left = np.clip(np.searchsorted(ref_x, x) - 1, 0, len(ref_x) - 2)
        weight = (x - ref_x[left]) / ref_dt[left]
        return left, weight

    @staticmethod
    def _apply_reference_weights(ref_y, weights, location):
        """Evaluate a reference phase using its validated interpolation weights."""
        ref_y = np.asarray(ref_y, dtype=float)
        if not np.isfinite(ref_y).all():
            raise RuntimeError(f"Incompatible sampling times for {location} (nonfinite reference data)")
        left, weight = weights
        return ref_y[left] + weight * (ref_y[left + 1] - ref_y[left])

    def _sensor_on_grid(self, target, reference):
        """Validate each phase and return the reference signal on the target time grid."""
        name = self.sensor_names[target]
        ref_name = self.sensor_names[reference]
        times, ref_times = self.xs[target], self.xs[reference]
        signals, ref_signals = self.ys[target], self.ys[reference]
        if not (len(times) == len(ref_times) == len(signals) == len(ref_signals) == len(self.df_steps)):
            raise RuntimeError(f"Sensors have different number of steps ({name} and {ref_name})")

        aligned = []
        for step, (x, ref_x, y, ref_y) in enumerate(zip(times, ref_times, signals, ref_signals), 1):
            location = f"{name} and {ref_name} at step {step}"
            x, ref_x = np.asarray(x, dtype=float), np.asarray(ref_x, dtype=float)
            if x.ndim != 1 or ref_x.ndim != 1 or x.shape != np.shape(y) or ref_x.shape != np.shape(ref_y):
                raise RuntimeError(f"Sensors have different number of points or invalid shapes for {location}")
            if not (np.isfinite(x).all() and np.isfinite(ref_x).all()):
                raise RuntimeError(f"Incompatible sampling times for {location}")
            # Relative tolerance would permit larger shifts late in a long run.
            if x.shape != ref_x.shape or not np.allclose(x, ref_x, rtol=0, atol=1e-8):
                ref_y = self._interpolate_reference(x, ref_x, np.asarray(ref_y, dtype=float), location)
            aligned.append(ref_y)
        return aligned

    def _subtraction_sensor_index(self, name):
        """Identify a missing sensor by name on every supported Python version."""
        try:
            return self.sensor_names.index(name)
        except ValueError:
            raise ValueError(f"Unknown sensor {name!r} for subtraction") from None

    @_sensor_edit
    def _subtract_sensor_pairs(self, pairs, inplace):
        """Prepare every pair from the original traces before publishing any results."""
        if not self.traces_loaded:
            raise RuntimeError("No traces loaded. Cannot perform subtraction.")

        pending = []
        seen = set()
        for name, ref_name in pairs:
            target = self._subtraction_sensor_index(name)
            reference = self._subtraction_sensor_index(ref_name)
            if inplace and target == reference:
                raise ValueError(f"Cannot subtract {name!r} from itself in place.")
            if inplace and target in seen:
                raise ValueError(f"Repeated in-place subtraction target {name!r}.")
            seen.add(target)
            aligned = self._sensor_on_grid(target, reference)
            signals = [np.subtract(y, ref_y) for y, ref_y in zip(self.ys[target], aligned, strict=True)]
            pending.append((target, name, ref_name, signals))

        for target, name, ref_name, signals in pending:
            new_name = self.check_sensor_name(name + " - " + ref_name)
            if inplace:
                self._edited_sensors.add(name)
                self.ys[target] = signals
                self.sensor_names[target] = new_name
                self.ligand_conc_df["Sensor"] = self.ligand_conc_df["Sensor"].replace(name, new_name)
            else:
                self._append_sensor_clock(target)
                self.ys.append(signals)
                self.sensor_names.append(new_name)
                rows = self.ligand_conc_df[self.ligand_conc_df["Sensor"] == name].copy()
                rows["Sensor"] = new_name
                rows["SampleID"] = rows["SampleID"] + " bl subtracted"
                self.ligand_conc_df = pd.concat([self.ligand_conc_df, rows])

        self.create_unique_sensor_names()

    def subtraction(self, list_of_sensor_names, reference_sensor, inplace=True):
        """Subtract a reference from a list of sensors.

        All pairs must meet the sampling requirements of
        :meth:`subtraction_one_to_one`. If any pair is incompatible, all
        selected sensors are left unchanged. In-place subtraction requires
        distinct targets and excludes the reference from the target list.
        
        Parameters
        ----------
        list_of_sensor_names : list or str
            List of sensor names to subtract from. If a string is provided,
            it will be converted to a list.
        reference_sensor : str
            Name of the sensor to subtract.
        inplace : bool, optional
            If True, the subtraction is done in place, otherwise new sensors
            are created, by default True.
            
        Returns
        -------
        None
            The method modifies the instance attributes in-place.
            
        Notes
        -----
        This method modifies the following attributes:
        - self.xs
        - self.ys
        - self.sensor_names
        - self.ligand_conc_df
        """

        names = if_string_to_list(list_of_sensor_names)
        self._subtract_sensor_pairs([(name, reference_sensor) for name in names], inplace)

    def _average_metadata(self, sensors):
        """Match samples and doses per association, preserving shared missing doses."""
        locations = ["Loading_location", "Analyte_location"]
        steps = self.df_steps.loc[self.df_steps["Type"] == "ASSOC", ["Loading_location", "Column_location"]]
        steps = steps.rename(columns={"Column_location": "Analyte_location"})
        steps["Replicate"] = steps.groupby(locations).cumcount() + 1
        # Gator stores numeric locations in the sensor table and strings in the step table.
        location_types = {key: str for key in locations}
        injections = pd.MultiIndex.from_frame(steps.astype(location_types))
        df = self.ligand_conc_df
        first = None
        for sensor in sensors:
            name = self.sensor_names[sensor]
            rows = df.loc[df["Sensor"] == name]
            rows.index = pd.MultiIndex.from_frame(rows[steps.columns].astype(location_types))
            if (steps.empty or not rows.index.is_unique or len(rows) != len(steps)
                    or not injections.isin(rows.index).all()):
                raise ValueError(f"Expected one metadata row per association for sensor {name!r}")
            rows = rows.reindex(injections)
            raw_doses = rows["Concentration_micromolar"]
            doses = pd.to_numeric(raw_doses, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
            # Only an originally missing value may be NaN after conversion.
            valid = raw_doses.isna().to_numpy() | (np.isfinite(doses) & (doses >= 0))
            if not valid.all():
                raise ValueError(f"Invalid concentration for sensor {name!r}")
            if rows["SampleID"].isna().any():
                raise ValueError(f"Missing SampleID for sensor {name!r}")
            if first is None:
                first = rows
                first_doses = doses
                first_name = name
            else:
                if not rows["SampleID"].equals(first["SampleID"]):
                    raise ValueError(f"Different sample IDs for sensors {first_name!r} and {name!r}")
                if "Smax" in rows and not rows["Smax"].equals(first["Smax"]):
                    raise ValueError(
                        f"Different ligand densities for sensors {first_name!r} and {name!r}"
                    )
                # Only allow rounding error, even for very low concentrations.
                mismatch = ~np.isclose(doses, first_doses, rtol=1e-9, atol=0, equal_nan=True)
                if mismatch.any():
                    i = mismatch.argmax()
                    raise ValueError(
                        f"Different concentrations at injection {i + 1} for sensors {first_name!r} "
                        f"and {name!r} ({first_doses[i]} and {doses[i]} µM)"
                    )
        return first.reset_index(drop=True)

    @_sensor_edit
    def average(self, list_of_sensor_names, new_sensor_name='Average'):
        """Average sensor responses for matching samples at each injection.

        For each association, all selected sensors must have the same sample
        ID and, when present, the same ligand density (Smax). Concentrations
        must either agree on a finite, nonnegative value or be missing on
        every selected sensor for that association. A missing concentration
        stays missing in the average and cannot match an explicit zero.
        This allows buffer references to be averaged for subtraction.
        Fitting still requires known concentrations.

        The first selected sensor in experiment order supplies the time grid,
        independent of the order of the input names. Small clock offsets are
        interpolated separately within each step, as for subtraction.

        Parameters
        ----------
        list_of_sensor_names : list of str
            Distinct sensor names to average.
        new_sensor_name : str, optional
            Name of the new sensor, by default 'Average'.

        Raises
        ------
        ValueError
            If the selection is invalid or injection metadata is incompatible.
        RuntimeError
            If no traces are loaded or the steps or sampling times are incompatible.
        """
        if not self.traces_loaded:
            raise RuntimeError("No traces loaded. Cannot perform averaging.")

        names = list_of_sensor_names
        names = [names] if isinstance(names, str) else list(names)
        if not names or len(set(names)) != len(names):
            raise ValueError("Select distinct sensors for averaging")
        if not isinstance(new_sensor_name, str):
            raise ValueError("The new sensor name must be a string")
        sensors = sorted(self.sensor_names.index(name) for name in names)
        target = sensors[0]
        metadata = self._average_metadata(sensors)
        aligned = [self._sensor_on_grid(target, sensor) for sensor in sensors]
        ys = [np.mean(step, axis=0, dtype=float) for step in zip(*aligned, strict=True)]

        new_sensor_name = self.check_sensor_name(new_sensor_name)
        metadata["Sensor"] = new_sensor_name
        metadata["SampleID"] = metadata["SampleID"] + " averaged"
        combined = pd.concat([self.ligand_conc_df, metadata])

        self._append_sensor_clock(target)
        self.ys.append(ys)
        self.sensor_names.append(new_sensor_name)
        self.ligand_conc_df = combined
        self.create_unique_sensor_names()

        return None

    @_sensor_edit
    def align_association(self, sensor_names=None, inplace=True, new_names=False, npoints=10):
        """Align surface traces to the signal before association.
        
        Parameters
        ----------
        sensor_names : str or list
            Name of the sensor(s) to align. If a string is provided,
            it will be converted to a list.
            If None, all sensors will be aligned.
        inplace : bool, optional
            If True, the alignment is done in place, otherwise new sensors
            are created, by default True.
        new_names : bool, optional
            If True, new sensor names are generated, otherwise the original
            names are kept, by default False.
        npoints : int, optional
            Number of points to use for averaging at alignment positions,
            by default 10.
            
        Returns
        -------
        None
            The method modifies the instance attributes in-place.
            
        Notes
        -----
        This method modifies the following attributes:
        - self.xs
        - self.ys
        - self.sensor_names
        - self.ligand_conc_df
        
        The reference is the mean of the finite responses among the last
        ``npoints`` samples of the baseline immediately before each cycle.
        A cycle starting at the first step has no offset to subtract.
        If a preceding step is not a baseline or its reference window has
        no finite samples, a warning identifies the sensor and step.
        That sensor is left unchanged and no aligned copy is added.
        Other selected sensors are still processed.
        """
        if sensor_names is None:
            sensor_names = self.sensor_names
        
        else:
            sensor_names = if_string_to_list(sensor_names)

        # Later injections in a single cycle share the first baseline.
        types = self.df_steps["Type"].tolist()
        associations = [i for i, phase in enumerate(types)
                        if phase == "ASSOC" and (i == 0 or types[i - 1] != "DISASSOC")]
        sensor_indices = [self.sensor_names.index(name) for name in sensor_names]
        use_new_names = not inplace or new_names

        for sensor in sensor_indices:
            # Check every cycle before changing this sensor or its metadata.
            offsets = []
            for i, step in enumerate(associations):
                if step == 0:
                    continue
                if types[step - 1] != 'BASELINE':
                    warnings.warn(
                        f"Skipping association alignment for {self.sensor_names[sensor]} "
                        f"because the phase before step {step + 1} is not a baseline "
                        f"({types[step - 1]}).",
                        stacklevel=2,
                    )
                    offsets = None
                    break
                window = np.asarray(self.ys[sensor][step - 1][-npoints:])
                finite = window[np.isfinite(window)]
                if not finite.size:
                    warnings.warn(
                        f"Skipping association alignment for {self.sensor_names[sensor]} "
                        f"because the baseline before step {step + 1} has no finite samples.",
                        stacklevel=2,
                    )
                    offsets = None
                    break
                start = 0 if i == 0 else step - 1
                offsets.append((start, np.mean(finite)))
            if offsets is None:
                continue

            # Start - Determine the new sensor name
            new_sensor_name = self.sensor_names[sensor]
            if use_new_names:
                new_sensor_name = self.check_sensor_name(new_sensor_name + ' aligned')
            # End of - Determine the new sensor name

            # Each offset applies up to the next cycle's baseline.
            if inplace and (offsets or use_new_names):
                self._edited_sensors.add(self.sensor_names[sensor])
            ys = self.ys[sensor] if inplace else copy.deepcopy(self.ys[sensor])
            stop = len(ys)
            for start, offset in reversed(offsets):
                for step in range(start, stop):
                    ys[step] = ys[step] - offset
                stop = start

            if inplace:

                #Replace in the ligand conc df the sensor name
                if use_new_names:

                    self.ligand_conc_df['Sensor'] = self.ligand_conc_df['Sensor'].replace(self.sensor_names[sensor],new_sensor_name)
                    self.sensor_names[sensor]     = new_sensor_name

            else:

                self._append_sensor_clock(sensor)
                self.ys.append(ys)
                self.sensor_names.append(new_sensor_name)

                # Add the new sensor name to the ligand conc df
                previous_row        = self.ligand_conc_df[self.ligand_conc_df['Sensor'] == self.sensor_names[sensor]]
                new_row             = previous_row.copy()
                new_row['Sensor']   = new_sensor_name
                new_row['SampleID'] = new_row['SampleID'] + ' aligned'

                self.ligand_conc_df = pd.concat([self.ligand_conc_df,new_row])

        self.create_unique_sensor_names()

        return None

    def _interaction_indices(self):
        """Include each cycle's alignment baseline and each interaction step once."""
        types = self.df_steps["Type"].tolist()
        return [
            i for i, phase in enumerate(types)
            if phase in ("ASSOC", "DISASSOC")
            or (phase == "BASELINE" and i + 1 < len(types) and types[i + 1] == "ASSOC")
        ]

    @classmethod
    def _experiment_phase_weights(cls, x, ref_x, phase, relative, location, interpolate_baselines):
        """Validate one pair of phase clocks and return weights or None for direct subtraction."""
        x, ref_x = np.asarray(x, dtype=float), np.asarray(ref_x, dtype=float)
        error = f"Experiments have incompatible sampling times for {location}"
        if x.ndim != 1 or ref_x.ndim != 1 or not (np.isfinite(x).all() and np.isfinite(ref_x).all()):
            raise ValueError(error)
        if not len(x) or not len(ref_x):
            if not len(x) and not len(ref_x) and phase not in ("ASSOC", "DISASSOC"):
                return None
            raise ValueError(error)
        if relative:
            # Different preparation protocols can shift the origin of each phase.
            x, ref_x = x - x[0], ref_x - ref_x[0]
        time_tol = 1e-8
        if x.shape == ref_x.shape and np.allclose(x, ref_x, rtol=0, atol=time_tol):
            return None

        if phase == "BASELINE":
            if not interpolate_baselines or x.shape != ref_x.shape or len(x) < 2:
                raise ValueError(error)
            # Allow timing jitter between corresponding readings. A constant
            # start offset is handled separately by the overlap checks below.
            interval = min(np.median(np.diff(x)), np.median(np.diff(ref_x)))
            jitter = (x - x[0]) - (ref_x - ref_x[0])
            if np.any(np.abs(jitter) > 0.1 * interval + time_tol):
                raise ValueError(error)
        # Do not treat a truncated target as a complete phase of a longer run.
        if len(ref_x) > 1 and (x[0] >= ref_x[1] or x[-1] <= ref_x[-2]):
            raise ValueError(error)
        try:
            return cls._reference_weights(x, ref_x, location)
        except RuntimeError as exc:
            raise ValueError(error) from exc

    def _experiment_subtraction_plan(self, other, only_interaction, interpolate_baselines):
        """Pair sensors and prepare phase-local interpolation before any mutation."""
        targets = sorted(range(len(self.sensor_names)), key=self.sensor_names.__getitem__)
        references = sorted(range(len(other.sensor_names)), key=other.sensor_names.__getitem__)
        if len(references) == 1:
            references *= len(targets)
        if not targets or len(targets) != len(references):
            raise ValueError("Experiments have incompatible sensors")

        types = self.df_steps["Type"].tolist()
        ref_types = other.df_steps["Type"].tolist()
        steps = self._interaction_indices() if only_interaction else range(len(types))
        ref_steps = other._interaction_indices() if only_interaction else range(len(ref_types))
        if [types[i] for i in steps] != [ref_types[i] for i in ref_steps]:
            raise ValueError("Experiments have incompatible steps")

        plan = []
        for target, reference in zip(targets, references):
            xs, ref_xs = self.xs[target], other.xs[reference]
            if len(xs) != len(types) or len(ref_xs) != len(ref_types):
                raise ValueError("Experiments have incompatible time and step counts")
            phases = []
            for i, j in zip(steps, ref_steps):
                location = f"{self.sensor_names[target]} and {other.sensor_names[reference]} at step {i + 1}"
                weights = self._experiment_phase_weights(
                    xs[i], ref_xs[j], types[i], only_interaction, location, interpolate_baselines
                )
                phases.append((i, j, weights))
            plan.append((target, reference, phases))
        return plan

    def find_experiments_compatibility(self, other_experiment, *, interpolate_baselines=True):
        """Check whether the other experiment can be subtracted from this one.

        Parameters
        ----------
        other_experiment : SurfaceBasedExperiment
            The experiment to check compatibility with.
        interpolate_baselines : bool, optional
            Allow linear interpolation of paired baselines with small timing
            differences. Defaults to True. Use the same setting for
            :meth:`subtract_experiment`, which describes the timing limits.
            False requires baseline times to match within 1e-8 seconds on
            the clock used for each mode.

        Returns
        -------
        bool_status : bool
            Whether the experiments are compatible.
        compatibility_type : str
            'all' for compatible absolute clocks and steps, 'interaction' for matching
            association, dissociation and immediately preceding cycle baselines
            on relative clocks, or 'none' for incompatible experiments.
        """
        for mode in ("all", "interaction"):
            try:
                self._experiment_subtraction_plan(
                    other_experiment, only_interaction=mode == "interaction",
                    interpolate_baselines=interpolate_baselines,
                )
            except ValueError:
                continue
            return True, mode
        return False, "none"

    @_sensor_edit
    def subtract_experiment(self, other_experiment, inplace=True, only_interaction=False,
                            *, interpolate_baselines=True):
        """Subtract another SurfaceBasedExperiment from this one on a sensor-by-sensor basis.

        Reference responses are interpolated separately within each step on
        the target sensor's clock. Full subtraction uses absolute times.
        Interaction-only subtraction uses elapsed time from the first reading
        of each paired step. Unsafe gaps or inadequate overlap prevent subtraction
        before any sensor is modified. To subtract an experiment from
        itself as a zero control, use ``inplace=False``.

        Parameters
        ----------
        other_experiment : SurfaceBasedExperiment
            The experiment to subtract from this one.
        inplace : bool, optional
            If True, the subtraction is done in place, otherwise new sensors
            are created, by default True.
        only_interaction : bool, optional
            If True, subtract each association and dissociation once, as well
            as the paired baseline immediately before each association cycle.
            This keeps the signal used by :meth:`align_association` on the same
            scale as the interaction. Other preparation steps are unchanged.
            A missing or incompatible baseline pair prevents subtraction.
            Defaults to False.
        interpolate_baselines : bool, optional
            Paired baselines must have the same number of readings. Times
            matching within 1e-8 seconds always use direct subtraction.
            Otherwise, True (default) allows linear interpolation of the
            reference baseline at the target times when corresponding elapsed
            times differ by at most 10% of the smaller median sampling interval.
            The gap and overlap checks still apply. False requires matching
            absolute times for full subtraction or matching elapsed times for
            interaction-only subtraction. Other steps are unaffected.
        """
        if inplace and other_experiment is self:
            raise ValueError("Cannot subtract an experiment from itself in place.")
        if len(other_experiment.sensor_names) not in (1, len(self.sensor_names)):
            raise RuntimeError("Experiments have different number of sensors")

        plan = self._experiment_subtraction_plan(other_experiment, only_interaction, interpolate_baselines)
        pending = []
        for sensor, reference, phases in plan:
            signals, ref_signals = self.ys[sensor], other_experiment.ys[reference]
            if len(signals) != len(self.df_steps) or len(ref_signals) != len(other_experiment.df_steps):
                raise ValueError("Signal and step counts are incompatible for subtraction")
            ys = list(signals) if inplace else [signal.copy() for signal in signals]
            for i, j, weights in phases:
                ref_y = ref_signals[j]
                if (np.shape(signals[i]) != np.shape(self.xs[sensor][i])
                        or np.shape(ref_y) != np.shape(other_experiment.xs[reference][j])):
                    raise ValueError("Signal and time lengths are incompatible for subtraction")
                if weights is not None:
                    location = f"{other_experiment.sensor_names[reference]} at step {j + 1}"
                    try:
                        ref_y = self._apply_reference_weights(ref_y, weights, location)
                    except RuntimeError as exc:
                        raise ValueError(f"Reference data are incompatible for {location}") from exc
                ys[i] = np.subtract(signals[i], ref_y)
            pending.append((sensor, reference, ys))

        for sensor, reference, ys in pending:
            name = self.sensor_names[sensor]
            ref_name = other_experiment.sensor_names[reference]
            new_name = self.check_sensor_name(name + " - " + ref_name)

            if inplace:
                self._edited_sensors.add(name)
                self.ys[sensor] = ys
                self.sensor_names[sensor] = new_name
                self.ligand_conc_df["Sensor"] = self.ligand_conc_df["Sensor"].replace(name, new_name)
            else:
                self._append_sensor_clock(sensor)
                self.ys.append(ys)
                self.sensor_names.append(new_name)

                new_rows = self.ligand_conc_df[self.ligand_conc_df["Sensor"] == name].copy()
                new_rows["Sensor"] = new_name
                new_rows["SampleID"] = new_rows["SampleID"] + " bl subtracted"
                self.ligand_conc_df = pd.concat([self.ligand_conc_df, new_rows])

        self.create_unique_sensor_names()

    def subtraction_by_column(self, sensors_column_one, sensors_column_two, inplace=True):
        """Subtract the matching reference well in each row of a plate column.

        Only complete well names with one or two row letters and a numeric
        column are matched. Column 1 includes A1 and B01, and skips A10 and
        derived names such as "A1 aligned". All pairs must meet the sampling
        requirements of :meth:`subtraction_one_to_one` before any data change.

        Parameters
        ----------
        sensors_column_one : int
            Column number of the sensors to subtract from.
        sensors_column_two : int
            Column number of the reference sensors.
        inplace : bool, optional
            If True, update the target sensors in place. Otherwise create copies.

        Returns
        -------
        list of str
            Subtraction messages in alphabetical order of target sensor name.

        Raises
        ------
        ValueError
            If a reference is missing or ambiguous, or if an in-place
            request would subtract a column from itself.
        RuntimeError
            If no traces are loaded or if a pair has incompatible sampling.
        """
        # Accept numeric strings without truncating fractional column numbers.
        target_column, reference_column = (
            int(value) if isinstance(value, str) else value
            for value in (sensors_column_one, sensors_column_two)
        )
        targets = []
        references = {}
        for name in self.sensor_names:
            well = re.fullmatch(r"([A-Za-z]{1,2})([0-9]+)", name)
            if well is None:
                continue
            row, column = well[1], int(well[2])
            if column == target_column:
                targets.append((name, row))
            if column == reference_column:
                references.setdefault(row, []).append(name)

        pairs = []
        for name, row in sorted(targets):
            matches = references.get(row, [])
            if not matches:
                raise ValueError(f"Unknown sensor '{row}{reference_column}' for subtraction")
            if len(matches) > 1:
                raise ValueError(f"Ambiguous reference for {name}: {matches}")
            pairs.append((name, matches[0]))

        self._subtract_sensor_pairs(pairs, inplace)
        return [f"Subtracted {reference} from {name}" for name, reference in pairs]

    @_sensor_edit
    def assoc_inter_step_correction(self, sensor_names, inplace=True, new_names=False, npoints=4):
        """
        First, find the difference between the end of the association step and the beginning of the dissociation step.
        Then, subtract the difference from the association step.
        Note: This correction requires that the dissociation step and baseline where done in the exact same well!
        
        Parameters
        ----------
        sensor_names : str or list
            Name of the sensor(s) to align. If a string is provided,
            it will be converted to a list.
        inplace : bool, optional
            If True, the alignment is done in place, otherwise new sensors
            are created, by default True.
        new_names : bool, optional
            If True, new sensor names are generated, otherwise the original
            names are kept, by default False.
        npoints : int, optional
            Number of points to use for averaging at alignment positions,
            by default 4.
            
        Returns
        -------
        None
            The method modifies the instance attributes in-place.
            
        Notes
        -----
        This method modifies the following attributes:
        - self.xs
        - self.ys
        - self.sensor_names
        - self.ligand_conc_df
        
        Each offset uses finite time-response pairs among the last ``npoints``
        association samples and the first ``npoints`` dissociation samples.
        If a wash has no preceding association, samples have mismatched
        clocks, or either window has no finite pairs, a warning
        identifies the sensor and step. The sensor is left unchanged and no
        copy is added. Other selected sensors are still processed.
        """
        sensor_names = if_string_to_list(sensor_names)

        # Find the index of the dissociation steps
        dissociation_steps_indices = self.df_steps.index[self.df_steps['Type'] == 'DISASSOC'].to_numpy()
        sensor_indices = [self.sensor_names.index(sensor_name) for sensor_name in sensor_names]

        use_new_names = not inplace or (inplace and new_names)

        for sensor in sensor_indices:

            offsets = self._transition_offsets(sensor, dissociation_steps_indices, npoints)
            if offsets is None:
                continue
            if inplace and (offsets or use_new_names):
                self._edited_sensors.add(self.sensor_names[sensor])
            ys = self.ys[sensor] if inplace else copy.deepcopy(self.ys[sensor])

            # Determine the new sensor name
            new_sensor_name = self.sensor_names[sensor]
            if use_new_names:
                new_sensor_name = self.check_sensor_name(new_sensor_name + ' inter-step corr.')

            for diss_step_index in dissociation_steps_indices:

                association = diss_step_index - 1
                ys[association] = ys[association] + offsets[diss_step_index]

            if inplace:

                #Replace in the ligand conc df the sensor name
                self.ligand_conc_df['Sensor'] = self.ligand_conc_df['Sensor'].replace(self.sensor_names[sensor],new_sensor_name)

                self.sensor_names[sensor] = new_sensor_name

            else:

                self._append_sensor_clock(sensor)
                self.ys.append(ys)
                self.sensor_names.append(new_sensor_name)

                # Add the new sensor name to the ligand conc df
                previous_row        = self.ligand_conc_df[self.ligand_conc_df['Sensor'] == self.sensor_names[sensor]]
                new_row             = previous_row.copy()
                new_row['Sensor']   = new_sensor_name
                new_row['SampleID'] = new_row['SampleID'] + ' inter-step corr.'

                self.ligand_conc_df = pd.concat([self.ligand_conc_df,new_row])

        self.create_unique_sensor_names()

        return None

    @_sensor_edit
    def align_dissociation(self, sensor_names, inplace=True, new_names=False, npoints=10):
        """Align BLI traces based on the signal before the dissociation step(s).
        
        Parameters
        ----------
        sensor_names : str or list
            Name of the sensor(s) to align. If a string is provided,
            it will be converted to a list.
        inplace : bool, optional
            If True, the alignment is done in place, otherwise new sensors
            are created, by default True.
        new_names : bool, optional
            If True, new sensor names are generated, otherwise the original
            names are kept, by default False.
        npoints : int, optional
            Number of points to use for averaging at alignment positions,
            by default 10.
            
        Returns
        -------
        None
            The method modifies the instance attributes in-place.
            
        Notes
        -----
        This method modifies the following attributes:
        - self.xs
        - self.ys
        - self.sensor_names
        - self.ligand_conc_df
        
        Each offset uses finite time-response pairs among the last ``npoints``
        association samples and the first ``npoints`` dissociation samples.
        If a wash has no preceding association, samples have mismatched
        clocks, or either window has no finite pairs, a warning
        identifies the sensor and step. The sensor is left unchanged and no
        copy is added. Other selected sensors are still processed.
        """
        sensor_names = if_string_to_list(sensor_names)

        # Find the index of the dissociation steps
        dissociation_steps_indices = self.df_steps.index[self.df_steps['Type'] == 'DISASSOC'].to_numpy()

        sensor_indices = [self.sensor_names.index(sensor_name) for sensor_name in sensor_names]

        use_new_names = not inplace or (inplace and new_names)

        for sensor in sensor_indices:

            offsets = self._transition_offsets(sensor, dissociation_steps_indices, npoints)
            if offsets is None:
                continue
            if inplace and (offsets or use_new_names):
                self._edited_sensors.add(self.sensor_names[sensor])
            ys = self.ys[sensor] if inplace else copy.deepcopy(self.ys[sensor])

            # Determine the new sensor name
            new_sensor_name = self.sensor_names[sensor]
            if use_new_names:
                new_sensor_name = self.check_sensor_name(new_sensor_name + ' diss. aligned')

            for diss_step_index in dissociation_steps_indices:

                ys[diss_step_index] = ys[diss_step_index] - offsets[diss_step_index]

            if inplace:

                #Replace in the ligand conc df the sensor name
                self.ligand_conc_df['Sensor'] = self.ligand_conc_df['Sensor'].replace(self.sensor_names[sensor],new_sensor_name)

                self.sensor_names[sensor] = new_sensor_name

            else:

                self._append_sensor_clock(sensor)
                self.ys.append(ys)
                self.sensor_names.append(new_sensor_name)

                # Add the new sensor name to the ligand conc df
                previous_row        = self.ligand_conc_df[self.ligand_conc_df['Sensor'] == self.sensor_names[sensor]]
                new_row             = previous_row.copy()
                new_row['Sensor']   = new_sensor_name
                new_row['SampleID'] = new_row['SampleID'] + ' diss. aligned'

                self.ligand_conc_df = pd.concat([self.ligand_conc_df,new_row])

        self.create_unique_sensor_names()

        return None

    def _transition_offsets(self, sensor, dissociation_steps, npoints):
        """Compute every dissociation-minus-association offset before changing a sensor."""
        signals, times = self.ys[sensor], self.xs[sensor]
        offsets = {}
        for step in dissociation_steps:
            if step == 0 or self.df_steps["Type"].iloc[step - 1] != "ASSOC":
                warnings.warn(
                    f"Skipping alignment for {self.sensor_names[sensor]} at dissociation step {step + 1} "
                    "because it has no preceding association.",
                    stacklevel=3,
                )
                return None
            if any(np.shape(times[i]) != np.shape(signals[i]) for i in (step - 1, step)):
                warnings.warn(
                    f"Skipping alignment for {self.sensor_names[sensor]} at dissociation step {step + 1} "
                    "because timestamps and responses have different lengths.",
                    stacklevel=3,
                )
                return None
            end = np.asarray(signals[step - 1][-npoints:])
            start = np.asarray(signals[step][:npoints])
            end = end[np.isfinite(times[step - 1][-npoints:]) & np.isfinite(end)]
            start = start[np.isfinite(times[step][:npoints]) & np.isfinite(start)]
            if not end.size or not start.size:
                warnings.warn(
                    f"Skipping alignment for {self.sensor_names[sensor]} at dissociation step {step + 1} "
                    "because a transition window has no finite samples.",
                    stacklevel=3,
                )
                return None
            offsets[step] = np.mean(start) - np.mean(end)
        return offsets

    @_sensor_edit
    def discard_steps(self, sensor_names, step_types=['KREGENERATION', 'LOADING']):
        """Discard specific step types from the sensors in the list.
        
        Parameters
        ----------
        sensor_names : str or list
            Name of the sensor(s) to process. If a string is provided,
            it will be converted to a list.
        step_types : str or list, optional
            Type(s) of steps to discard, by default ['KREGENERATION', 'LOADING'].
            If a string is provided, it will be converted to a list.
            
        Returns
        -------
        None
            The method modifies the instance attributes in-place.
            
        Notes
        -----
        This method modifies the following attributes:
        - self.ys
        
        The discarded steps are replaced with NaN values.
        """
        sensor_names = if_string_to_list(sensor_names)
        step_types   = if_string_to_list(step_types)

        sensor_indices = [self.sensor_names.index(sensor_name) for sensor_name in sensor_names]

        for step_type in step_types:

            step_indices = self.df_steps.index[self.df_steps['Type'] == step_type].to_numpy()

            for step_index in step_indices:

                for sensor in sensor_indices:

                    self._edited_sensors.add(self.sensor_names[sensor])
                    self.ys[sensor][step_index] = np.repeat(np.nan,len(self.ys[sensor][step_index]))

        return None

    def _association_step_index(self, location_loading, location_sample, replicate):
        """Find the step index for a one-based replicate at the selected sample and loading locations."""
        selected = self.df_steps['Type'] == 'ASSOC'
        if location_sample:
            selected &= self.df_steps['Column_location'] == str(location_sample)
        if location_loading:
            selected &= self.df_steps['Loading_location'] == str(location_loading)
        return self.df_steps.index[selected][replicate - 1]

    def _association_cycle_start(self, location_loading, location_sample, replicate):
        """Return the first step index of a series of consecutive injections.

        A wash between adjacent injections links them even when the final
        injection has no recorded wash. Isolated injections have no cycle ID.
        """
        types = self.df_steps['Type'].to_numpy()
        step = self._association_step_index(location_loading, location_sample, replicate)
        start = step
        while start >= 2 and list(types[start - 2:start]) == ['ASSOC', 'DISASSOC']:
            start -= 2
        if start != step or list(types[step + 1:step + 3]) == ['DISASSOC', 'ASSOC']:
            return start
        return None

    def _phase_start_time(self, sensor, step):
        """Return the recorded phase boundary on the sensor's acquisition clock."""
        if 'Start' in self.df_steps:
            return self.df_steps.at[step, 'Start']
        return None

    def _recorded_phase_start(self, sensor, step):
        """Read the physical phase boundary on the experiment clock."""
        return self._phase_start_time(sensor, step)

    def _association_start_delay(self, sensor_name, loading, sample, replicate):
        """Elapsed binding time before the first reading on the acquisition clock."""
        step = self._association_step_index(loading, sample, replicate)
        sensor = self.sensor_names.index(sensor_name)
        times = self.xs[sensor]
        boundary = self._recorded_phase_start(sensor, step)
        start, _ = phase_edges(times[step])
        if start is None or pd.isna(boundary) or not np.isfinite(boundary):
            return 0.0
        previous = phase_edges(times[step - 1])[1] if step else None
        if previous is not None and previous > boundary:
            return 0.0
        return max(0.0, float(start - boundary))

    def _has_dissociation(self, association_step):
        """Check whether the immediately following step is a recorded dissociation."""
        next_step = association_step + 1
        return next_step < len(self.df_steps) and self.df_steps["Type"].iloc[next_step] == "DISASSOC"

    def _association_dissociation_switch(self, sensor_name, loading, sample, replicate):
        """Return the recorded association duration and delay to the first dissociation sample."""
        step = self._association_step_index(loading, sample, replicate)
        sensor = self.sensor_names.index(sensor_name)
        if not self._has_dissociation(step):
            return None
        assoc, disso = self.xs[sensor][step:step + 2]
        boundary = self._recorded_phase_start(sensor, step + 1)
        start, end = phase_edges(assoc)
        wash, _ = phase_edges(disso)
        if start is not None and wash is not None and pd.notna(boundary) and end <= boundary <= wash:
            return float(boundary - start), float(wash - boundary)
        return None

    def _sck_transition(self, sensor_name, step):
        """Return the SCK sampling gaps in seconds, or None when either phase is empty."""
        sensor = self.sensor_names.index(sensor_name)
        disso, assoc = self.xs[sensor][step - 1:step + 1]
        _, before = phase_edges(disso)
        after, _ = phase_edges(assoc)
        if before is None or after is None:
            return None
        boundary = self._phase_start_time(sensor, step)
        if before > after:
            # The injection order is known, but these timestamps cannot time the gap.
            return 0.0, 0.0
        if pd.isna(boundary) or not before <= boundary <= after:
            boundary = after
        return float(boundary - before), float(after - boundary)

    def get_dissociation_baseline(self, sensor_name, location_loading, location_sample, replicate):
        """Return (reference response, recorded) for the final dissociation of a cycle.

        A cycle comprises consecutive association and dissociation pairs. Use the
        recorded baseline immediately before its first injection. The first
        association sample is a provisional reference for warning-level checks.
        Return None for an intermediate dissociation or unavailable reference.
        """
        types = self.df_steps['Type'].to_numpy()
        first = self._association_step_index(location_loading, location_sample, replicate)
        following = list(types[first + 1:first + 3])
        if not following or following[0] != 'DISASSOC' or following[1:] == ['ASSOC']:
            return None

        while first >= 2 and list(types[first - 2:first]) == ['ASSOC', 'DISASSOC']:
            first -= 2

        return self._cycle_baseline(sensor_name, first)

    # AI-assisted extraction for SCK post-fit QC.
    def _cycle_baseline(self, sensor_name, first):
        """Read the original cycle reference even if the final wash is excluded."""
        signals = self.ys[self.sensor_names.index(sensor_name)]
        if first > 0 and self.df_steps['Type'].iloc[first - 1] == 'BASELINE':
            baseline = np.asarray(signals[first - 1], dtype=float)
            baseline = baseline[np.isfinite(baseline)]
            if len(baseline) >= 3:
                return float(np.median(baseline)), True

        association = signals[first]
        if len(association) and np.isfinite(association[0]):
            return float(association[0]), False
        return None

    def get_step_xy(self, sensor_name, location_loading, 
                 location_sample, step_type='ASSOC',
                 replicate=1, type='y'):
        """Return the x or y values of a specific step.
        
        Parameters
        ----------
        sensor_name : str
            Name of the sensor.
        location_loading : int
            Column location of the loading. If zero, assumes only one location.
        location_sample : int
            Column location of the sample. If zero, assumes only one location.
        step_type : str, optional
            Type of step, only 'ASSOC' or 'DISASSOC' are valid, by default 'ASSOC'.
        replicate : int, optional
            Replicate number, by default 1.
        type : str, optional
            Data type to return, either 'x' or 'y', by default 'y'.
            
        Returns
        -------
        numpy.ndarray
            The x (time) or y (signal) values of the specified step.
            A dissociation request returns an empty array if the association
            is not immediately followed by a dissociation step.
            
        Raises
        ------
        ValueError
            If location_sample, location_loading, or replicate are not valid integers.
        TypeError
            If any parameter has an incorrect type.
            
        Notes
        -----
        Association and dissociation times share the first association
        reading of each cycle as their origin.
        If the first association is empty, use its recorded start or the
        first available measurement in that cycle.
        """

        # Try to convert to integer, the variables location_sample, location_loading and Replicate
        # If it fails, raise an error
        try:
            location_sample  = int(location_sample)
            location_loading = int(location_loading)
            replicate        = int(replicate)
        except ValueError:
            raise ValueError("location_sample, location_loading and replicate must be integers")

        # Verify we have the correct data types
        for var, expected_type, name in [
            (sensor_name, str, "sensor_name"),
            (location_sample, int, "location_sample"),
            (location_loading, int, "location_loading"),
            (step_type, str, "step_type"),
            (replicate, int, "replicate"),
            (type, str, "type"),
        ]:
            if not isinstance(var, expected_type):
                raise TypeError(f"{name} must be a {expected_type.__name__}")

        sensor = self.sensor_names.index(sensor_name)

        step_index = self._association_step_index(location_loading, location_sample, replicate)
        if step_type == 'DISASSOC':
            if not self._has_dissociation(step_index):
                return np.empty(0)
            step_index += 1

        if type == 'y':
            return self.ys[sensor][step_index]

        clock = self.xs[sensor]
        time = clock[step_index]
        if not len(time):
            return time

        first = step_index
        if step_index >= 2 and self.df_steps['Type'][step_index - 2] == step_type:
            previous = find_index_of_previous_step_type(self.df_steps, step_index, step_type)
            first = (previous + 2 if previous is not None
                     else np.flatnonzero(self.df_steps['Type'] == step_type)[0])
        if step_type == 'DISASSOC':
            first -= 1

        origin, _ = phase_edges(clock[first])
        if origin is None:
            # An excluded first injection can have no association readings.
            # Use the same reference for all subsequent phases in the cycle.
            origin = self._phase_start_time(sensor, first)
            if pd.isna(origin) or not np.isfinite(origin):
                origin = next((start for start, _ in map(phase_edges, clock[first:step_index + 1])
                               if start is not None), None)
                if origin is None:
                    return time
        return time - origin
