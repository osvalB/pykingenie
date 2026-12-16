"""Load surface-based simulation data exported by KinGenie."""

import pandas as pd
import numpy  as np

from .surface_exp import SurfaceBasedExperiment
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

    def _recorded_dissociation_start(self, sensor, step):
        """Return None because this CSV format records samples without a phase switch time."""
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
