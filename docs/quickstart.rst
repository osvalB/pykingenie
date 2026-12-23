Quickstart
============

.. code-block:: python

   from pykingenie import *

   bli = OctetExperiment('test')
   # Replace with your own folder containing .frd files !!! The .frd files can be exported from the Octet software
   folder = '/home/os/spc_shiny_servers/kineticsApp/appFiles/KinGenie/www/test_bli_folder/'
   files = os.listdir(folder)
   files = [folder + file for file in files]

   files.sort()

   bli.read_sensor_data(files)

   bli.align_association(bli.sensor_names)
   bli.align_dissociation(bli.sensor_names)

   # We use the sensor #8 as the reference sensor for baseline correction. Remember than python indexing starts at 0.
   bli.subtraction(bli.sensor_names[:7], bli.sensor_names[7])

   pyKinetics = KineticsAnalyzer()
   pyKinetics.add_experiment(bli, 'test')

   labels = pyKinetics.get_experiment_properties('sensor_names')
   ids    = pyKinetics.get_experiment_properties('sensor_names_unique')

   # Flatten the lists
   labels = [item for sublist in labels for item in sublist]
   ids    = [item for sublist in ids for item in sublist]

   df = get_plotting_df(ids, labels)

   figure = plot_traces_all(pyKinetics,df)
   figure.write_image('test_bli_traces.png')

   pyKinetics.merge_ligand_conc_df()

   # Each call replaces the surface selection. Use append=True to keep other samples.
   pyKinetics.generate_fittings(pyKinetics.combined_ligand_conc_df)

   fig = plot_association_dissociation(pyKinetics,split_by_smax_id=True)
   fig.write_image('test_bli.png')

   pyKinetics.submit_steady_state_fitting()
   pyKinetics.submit_kinetics_fitting()

   fig = plot_association_dissociation(pyKinetics)
   fig.write_image('test_bli_fitted.png')

Interpreting bivalent analyte fits
----------------------------------

For a bivalent analyte, fit both binding steps and read the two affinities
from each successful fit.

.. code-block:: python

   fitted, failed = pyKinetics.submit_kinetics_fitting(fitting_model="bivalent_analyte")
   for fit in fitted:
       print(fit.Kd_app)          # First binding event, µM
       print(fit.Kd_app_surface)  # Half surface-site occupancy, µM

Either of the two equivalent arms can bind first, so the first association
rate constant is ``2 * k_on1``. Both ``fit.Kd_app`` and ``fit.get_apparent_Kd()``
return ``Kd1 / 2`` for the intact analyte. This estimate excludes surface
avidity. Extrapolating it to solution assumes that the first-arm rates
also apply in solution.

For the previous bivalent ``Kd_app`` calculation, use ``fit.Kd_app_surface``.
It counts two occupied surface sites for each doubly bound analyte and
equals ``Kd1 / (2 + Rmax / Kd2)``. It returns a float for a single fitted
Rmax or an array in fit table order for multiple Rmax values.

For example, with ``Kd1 = 2 µM``, ``Kd2 = 5 RU`` and ``Rmax = 40 RU``,
the first binding event has ``Kd_app = 1 µM`` and half the surface sites
are occupied at ``Kd_app_surface = 0.2 µM``.
