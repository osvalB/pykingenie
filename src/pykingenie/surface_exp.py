"""Base abstractions for surface-based kinetic experiments."""

import pandas as pd
import numpy  as np

import copy

from .utils.processing import if_string_to_list, find_index_of_previous_step_type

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
    sample_plate_loaded : bool
        Whether the sample plate information has been loaded.
    """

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
            A unique sensor name, either the original if it doesn't exist 
            or a modified version with ' rep' appended.
        """
        if new_sensor_name in self.sensor_names:
            new_sensor_name += ' rep'

        return new_sensor_name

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

    def _sensor_difference(self, target, reference):
        """Validate each phase and subtract the reference on the target time grid."""
        name = self.sensor_names[target]
        ref_name = self.sensor_names[reference]
        times, ref_times = self.xs[target], self.xs[reference]
        signals, ref_signals = self.ys[target], self.ys[reference]
        if not (len(times) == len(ref_times) == len(signals) == len(ref_signals) == len(self.df_steps)):
            raise RuntimeError(f"Sensors have different number of steps ({name} and {ref_name})")

        differences = []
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
            differences.append(np.subtract(y, ref_y))
        return differences

    def _subtraction_sensor_index(self, name):
        """Identify a missing sensor by name on every supported Python version."""
        try:
            return self.sensor_names.index(name)
        except ValueError:
            raise ValueError(f"Unknown sensor {name!r} for subtraction") from None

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
            signals = self._sensor_difference(target, reference)
            pending.append((target, name, ref_name, signals))

        for target, name, ref_name, signals in pending:
            new_name = self.check_sensor_name(name + " - " + ref_name)
            if inplace:
                self.ys[target] = signals
                self.sensor_names[target] = new_name
                self.ligand_conc_df["Sensor"] = self.ligand_conc_df["Sensor"].replace(name, new_name)
            else:
                self.xs.append(copy.deepcopy(self.xs[target]))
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

    def average(self, list_of_sensor_names, new_sensor_name='Average'):
        """Average the signals of the sensors in the list.
        
        Parameters
        ----------
        list_of_sensor_names : list
            List of sensor names to average.
        new_sensor_name : str, optional
            Name of the new sensor, by default 'Average'.
            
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
        RuntimeError
            If no traces are loaded.
        """

        # Check if sensors are loaded
        if not self.traces_loaded:
            raise RuntimeError("No traces loaded. Cannot perform averaging.")

        new_sensor_name = self.check_sensor_name(new_sensor_name)

        ys = []

        num_sensors = len(list_of_sensor_names)
        sensor1 = self.sensor_names.index(list_of_sensor_names[0])

        for i in range(len(self.xs[sensor1])):

            sensors = [self.sensor_names.index(sensor_name) for sensor_name in list_of_sensor_names]

            sum_ys = sum(self.ys[sensor][i] for sensor in sensors)
            ys.append(sum_ys / num_sensors)

        # Fill instance
        self.xs.append(self.xs[sensor1])
        self.ys.append(ys)
        self.sensor_names.append(new_sensor_name)

        # Add new sensor name to the ligand conc df
        previous_row        = self.ligand_conc_df[self.ligand_conc_df['Sensor'] == list_of_sensor_names[0]]
        new_row             = previous_row.copy()
        new_row['Sensor']   = new_sensor_name
        new_row['SampleID'] = new_row['SampleID'] + ' averaged'

        self.ligand_conc_df = pd.concat([self.ligand_conc_df,new_row])

        self.create_unique_sensor_names()

        return None

    def align_association(self, sensor_names=None, inplace=True, new_names=False, npoints=10):
        """Align BLI traces based on the signal before the association step(s).
        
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
        
        The alignment is performed by subtracting the average signal of the
        last `npoints` points before each association step.
        """
        if sensor_names is None:
            sensor_names = self.sensor_names
        
        else:
            sensor_names = if_string_to_list(sensor_names)

        # Find the index of the association steps
        association_steps_indices = self.df_steps.index[self.df_steps['Type'] == 'ASSOC'].to_numpy()

        # Find the dissociation steps indexes
        dissociation_steps_indices = self.df_steps.index[self.df_steps['Type'] == 'DISASSOC'].to_numpy()

        # Remove all association steps that come directly after a dissociation step (useful for single cycle kinetics)
        for idx in association_steps_indices:
            if idx-1 in dissociation_steps_indices:
                association_steps_indices = np.delete(association_steps_indices, np.where(association_steps_indices == idx)[0])

        sensor_indices = [self.sensor_names.index(sensor_name) for sensor_name in sensor_names]

        # Determine the usage of new sensor names
        use_new_names = not inplace or (inplace and new_names)

        for sensor in sensor_indices:

            # Start - Determine the new sensor name
            new_sensor_name = self.sensor_names[sensor] + ' aligned' if use_new_names else self.sensor_names[sensor]

            if new_sensor_name in self.sensor_names and not inplace:
                new_sensor_name += ' rep'
            # End of - Determine the new sensor name

            # Create a copy of the list
            ys = copy.deepcopy(self.ys[sensor])

            for i, association_step_index in enumerate(association_steps_indices):

                # Skip if the association step is the first one - in other words, there is no previous baseline step
                # Because there will be no last point to subtract...
                if association_step_index == 0:
                    continue

                #  Subtract the first point of the previous baseline step
                last_point = np.mean(self.ys[sensor][association_step_index-1][-npoints:])

                if i == 0:

                    for step in range(association_step_index-1):

                        value = self.ys[sensor][step] - last_point

                        if inplace:

                            self.ys[sensor][step] = value

                        else:

                            ys[step]    = value

                for step in range(association_step_index-1,self.no_steps):

                    value = self.ys[sensor][step] - last_point

                    if inplace:

                        self.ys[sensor][step] = value

                    else:

                        ys[step] = value

            if inplace:

                #Replace in the ligand conc df the sensor name
                if use_new_names:

                    self.ligand_conc_df['Sensor'] = self.ligand_conc_df['Sensor'].replace(self.sensor_names[sensor],new_sensor_name)
                    self.sensor_names[sensor]     = new_sensor_name

            else:

                self.xs.append(self.xs[sensor])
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
    def _experiment_phase_weights(cls, x, ref_x, phase, relative, location):
        """Match one pair of phase clocks, returning None for direct subtraction."""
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
        if x.shape == ref_x.shape and np.allclose(x, ref_x, rtol=0, atol=1e-8):
            return None

        # An alignment baseline must still cover the same relative samples.
        if phase == "BASELINE" and (x.shape != ref_x.shape or not np.allclose(
                x - x[0], ref_x - ref_x[0], rtol=0, atol=1e-8)):
            raise ValueError(error)
        # Do not treat a truncated target as a complete phase of a longer run.
        if len(ref_x) > 1 and (x[0] >= ref_x[1] or x[-1] <= ref_x[-2]):
            raise ValueError(error)
        try:
            return cls._reference_weights(x, ref_x, location)
        except RuntimeError as exc:
            raise ValueError(error) from exc

    def _experiment_subtraction_plan(self, other, only_interaction):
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
                weights = self._experiment_phase_weights(xs[i], ref_xs[j], types[i], only_interaction, location)
                phases.append((i, j, weights))
            plan.append((target, reference, phases))
        return plan

    def find_experiments_compatibility(self, other_experiment):
        """Check whether the other experiment can be subtracted from this one.

        Parameters
        ----------
        other_experiment : SurfaceBasedExperiment
            The experiment to check compatibility with.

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
                self._experiment_subtraction_plan(other_experiment, only_interaction=mode == "interaction")
            except ValueError:
                continue
            return True, mode
        return False, "none"

    def subtract_experiment(self, other_experiment, inplace=True, only_interaction=False):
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
        """
        if inplace and other_experiment is self:
            raise ValueError("Cannot subtract an experiment from itself in place.")
        if len(other_experiment.sensor_names) not in (1, len(self.sensor_names)):
            raise RuntimeError("Experiments have different number of sensors")

        plan = self._experiment_subtraction_plan(other_experiment, only_interaction)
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
                self.ys[sensor] = ys
                self.sensor_names[sensor] = new_name
                self.ligand_conc_df["Sensor"] = self.ligand_conc_df["Sensor"].replace(name, new_name)
            else:
                self.xs.append(copy.deepcopy(self.xs[sensor]))
                self.ys.append(ys)
                self.sensor_names.append(new_name)

                new_rows = self.ligand_conc_df[self.ligand_conc_df["Sensor"] == name].copy()
                new_rows["Sensor"] = new_name
                new_rows["SampleID"] = new_rows["SampleID"] + " bl subtracted"
                self.ligand_conc_df = pd.concat([self.ligand_conc_df, new_rows])

        self.create_unique_sensor_names()

    def subtraction_by_column(self,sensors_column_one,sensors_column_two,inplace=True):
        
        """Subtract a whole column of sensors from another column of sensors.
        All pairs must meet the sampling requirements of
        :meth:`subtraction_one_to_one`. If any pair is incompatible, both
        columns are left unchanged.

        Parameters
        ----------
        sensors_column_one : int
            Column number of the sensors to subtract from.
        sensors_column_two : int
            Column number of the sensors to subtract.
        inplace : bool, optional
            If True, the subtraction is done in place, otherwise new sensors
            are created, by default True.
        Returns
        -------
        A list of strings mentioning which sensors were subtracted from which.
        """

        # Find all sensor names that contain the column number one 
        sensors_one = [sensor_name for sensor_name in self.sensor_names if str(sensors_column_one) in sensor_name]

        # Sort them in alphabetical order
        sensors_one.sort()

        pairs = [(name, name.replace(str(sensors_column_one), str(sensors_column_two)))
                 for name in sensors_one]
        self._subtract_sensor_pairs(pairs, inplace)
        return [f"Subtracted {reference} from {name}" for name, reference in pairs]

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
        
        The alignment is performed by smoothing the transition between association
        and dissociation steps.
        """
        sensor_names = if_string_to_list(sensor_names)

        # Find the index of the dissociation steps
        dissociation_steps_indices = self.df_steps.index[self.df_steps['Type'] == 'DISASSOC'].to_numpy()
        sensor_indices = [self.sensor_names.index(sensor_name) for sensor_name in sensor_names]

        use_new_names = not inplace or (inplace and new_names)

        for sensor in sensor_indices:

            # Create a copy of the list
            ys = copy.deepcopy(self.ys[sensor])

            # Determine the new sensor name
            new_sensor_name = self.sensor_names[sensor] + ' inter-step corr.' if use_new_names else self.sensor_names[sensor]

            new_sensor_name = new_sensor_name + ' rep' if new_sensor_name in self.sensor_names and not inplace else new_sensor_name

            for diss_step_index in dissociation_steps_indices:

                #  Subtract the difference between the steps
                last_point = np.mean(self.ys[sensor][diss_step_index-1][-npoints:])
                next_point = np.mean(self.ys[sensor][diss_step_index][:npoints])

                diff = last_point - next_point

                value = self.ys[sensor][diss_step_index-1] - diff

                if inplace:

                    self.ys[sensor][diss_step_index-1] = value

                else:

                    ys[diss_step_index-1] = value

            if inplace:

                #Replace in the ligand conc df the sensor name
                self.ligand_conc_df['Sensor'] = self.ligand_conc_df['Sensor'].replace(self.sensor_names[sensor],new_sensor_name)

                self.sensor_names[sensor] = new_sensor_name

            else:

                self.xs.append(self.xs[sensor])
                self.ys.append(ys)
                self.sensor_names.append(self.sensor_names[sensor] + ' inter-step corr.')

                # Add the new sensor name to the ligand conc df
                previous_row        = self.ligand_conc_df[self.ligand_conc_df['Sensor'] == self.sensor_names[sensor]]
                new_row             = previous_row.copy()
                new_row['Sensor']   = new_sensor_name
                new_row['SampleID'] = new_row['SampleID'] + ' inter-step corr.'

                self.ligand_conc_df = pd.concat([self.ligand_conc_df,new_row])

        self.create_unique_sensor_names()

        return None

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
        
        The alignment is performed by smoothing the transition between association
        and dissociation steps.
        """
        sensor_names = if_string_to_list(sensor_names)

        # Find the index of the dissociation steps
        dissociation_steps_indices = self.df_steps.index[self.df_steps['Type'] == 'DISASSOC'].to_numpy()

        sensor_indices = [self.sensor_names.index(sensor_name) for sensor_name in sensor_names]

        use_new_names = not inplace or (inplace and new_names)

        for sensor in sensor_indices:

            ys = copy.deepcopy(self.ys[sensor])

            # Determine the new sensor name
            new_sensor_name = self.sensor_names[sensor] + ' diss. aligned' if use_new_names else self.sensor_names[sensor]

            if new_sensor_name in self.sensor_names and not inplace:
                new_sensor_name += ' rep'

            for diss_step_index in dissociation_steps_indices:

                #  Subtract the difference between the steps
                last_point = np.mean(self.ys[sensor][diss_step_index-1][-npoints:])
                next_point = np.mean(self.ys[sensor][diss_step_index][:npoints])

                diff = next_point - last_point

                value = self.ys[sensor][diss_step_index] - diff

                if inplace:

                    self.ys[sensor][diss_step_index] = value

                else:

                    ys[diss_step_index] = value

            if inplace:

                #Replace in the ligand conc df the sensor name
                self.ligand_conc_df['Sensor'] = self.ligand_conc_df['Sensor'].replace(self.sensor_names[sensor],new_sensor_name)

                self.sensor_names[sensor] = new_sensor_name

            else:

                self.xs.append(self.xs[sensor])
                self.ys.append(ys)
                self.sensor_names.append(self.sensor_names[sensor] + ' diss. aligned')

                # Add the new sensor name to the ligand conc df
                previous_row        = self.ligand_conc_df[self.ligand_conc_df['Sensor'] == self.sensor_names[sensor]]
                new_row             = previous_row.copy()
                new_row['Sensor']   = new_sensor_name
                new_row['SampleID'] = new_row['SampleID'] + ' diss. aligned'

                self.ligand_conc_df = pd.concat([self.ligand_conc_df,new_row])

        self.create_unique_sensor_names()

        return None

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

                    self.ys[sensor][step_index] = np.repeat(np.nan,len(self.ys[sensor][step_index]))

        return None

    def _association_step_index(self, location_loading, location_sample, replicate):
        selected = self.df_steps['Type'] == 'ASSOC'
        if location_sample:
            selected &= self.df_steps['Column_location'] == str(location_sample)
        if location_loading:
            selected &= self.df_steps['Loading_location'] == str(location_loading)
        return self.df_steps.index[selected][replicate - 1]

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

        signals = self.ys[self.sensor_names.index(sensor_name)]
        if first > 0 and types[first - 1] == 'BASELINE':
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
            
        Raises
        ------
        ValueError
            If location_sample, location_loading, or replicate are not valid integers.
        TypeError
            If any parameter has an incorrect type.
            
        Notes
        -----
        For 'x' type data, time values are processed to start from zero for each step.
        For association steps, time starts at the beginning of the step.
        For dissociation steps, time continues from the association step.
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
        step_index += step_type == 'DISASSOC'

        if type == 'x':

            time = self.xs[sensor][step_index]

            try:

                # Find if we have single-cycle kinetics or multi-cycle kinetics
                previous_type = self.df_steps['Type'][step_index - 2]
                single_cycle  = previous_type == step_type

            except:

                single_cycle = False

            if not single_cycle:

                # If the step_type is an association step, subtract the first data point
                if step_type == 'ASSOC':

                    time = time - time[0]

                # If the step_type is a dissociation step, subtract the first data point of the previous step
                else:

                    time = time - self.xs[sensor][step_index-1][0]

            else:

                # Find the index of the first step_type, from the single cycle
                # Iterate over the previous steps, two at a time, until we find a step that is not a step of the same type
                i = find_index_of_previous_step_type(self.df_steps, step_index, step_type)
                
                # If we did not find a previous step of a different type
                # Assign i to the first step index of the same type
                # This is useful for single-cycle kinetics where we do not have a previous step (e.g., baseline) of a different type
                if i is None:

                    # Find the index where the step_type matches
                    i = np.where(self.df_steps['Type'] == step_type)[0][0] - 2

                # If the step_type is an association step, subtract the first data point
                if step_type == 'ASSOC':

                    time = time - self.xs[sensor][i+2][0]

                # If the step_type is a dissociation step, subtract the first data point of the previous step
                else:

                    time = time - self.xs[sensor][i+1][0]

            return time

        else:

            return self.ys[sensor][step_index]
