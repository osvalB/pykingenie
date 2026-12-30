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

Reading the half-occupancy concentration
----------------------------------------

After a successful surface fit, ``C50`` gives the equilibrium analyte
concentration in µM for half site occupancy. It assumes negligible
analyte depletion and excludes surface avidity. For bivalent analytes,
``C50_surface`` includes the effect of both arms binding to the surface.

.. code-block:: python

   for fit in pyKinetics.fittings.values():
       if fit.C50 is not None:
           print(fit.C50)
       if fit.C50_surface is not None:
           print(fit.C50_surface)

See :doc:`c50` for model assumptions, examples of analyte depletion in
solution and how to compare saved fits.

Subtract an Octet control and average blank sensors
-----------------------------------------------------

This example assumes 16 numbered FRD files in one folder. In filename
order, the first eight are the sample and the next eight are the matching
control. Within each set, sensors A–F measure the analyte and G–H are
blanks. Check the order against your run before using these slices.

.. code-block:: python

   from pathlib import Path
   from pykingenie import KineticsAnalyzer, OctetExperiment

   folder = Path("octet_run")
   files = sorted(str(path) for path in folder.glob("*.frd"))
   if len(files) != 16:
       raise ValueError("Expected eight sample and eight control files")

   sample = OctetExperiment("sample")
   control = OctetExperiment("control")
   sample.read_sensor_data(files[:8])
   control.read_sensor_data(files[8:])

   compatible, mode = sample.find_experiments_compatibility(control)
   if not compatible:
       raise ValueError("Check sensor pairing, step order and timing")
   sample.subtract_experiment(control, only_interaction=(mode == "interaction"))
   sample.average(sample.sensor_names[6:8], "blank_avg")
   sample.subtraction(sample.sensor_names[:6], "blank_avg")
   sample.align_association(sample.sensor_names[:6])
   sample.assoc_inter_step_correction(sample.sensor_names[:6], npoints=2)

   analysis = KineticsAnalyzer()
   analysis.add_experiment(sample, "sample")
   analysis.merge_ligand_conc_df()
   rows = analysis.combined_ligand_conc_df
   analysis.generate_fittings(rows.loc[rows["Sensor"].isin(sample.sensor_names[:6])].copy())
   print(analysis.check_dose_order_inversion())

Interaction-only subtraction compares elapsed time within each paired
association, dissociation and preceding baseline. Full subtraction uses
absolute times. Both methods default to ``interpolate_baselines=True``.
For equal-length baselines, the elapsed times may differ by up to 10% of
the smaller median sampling interval, subject to overlap and gap checks.
Pass ``interpolate_baselines=False`` to both the compatibility check and
subtraction to require matching baseline times within 1e-8 seconds.

For each injection the blanks must agree on sample ID and, when supplied,
ligand density. Their concentrations must match or all be missing. An
explicit zero differs from a missing dose. The averaged blank preserves a
missing dose and can be used for subtraction. Only the six analyte sensors
enter fitting. See :ref:`surface-prefit-config` for configurable QC limits.
