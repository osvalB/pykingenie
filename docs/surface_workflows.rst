Surface datasets, results and CSV
=================================

Start with a loaded ``KineticsAnalyzer``. Keep the complete sample table,
including rows marked ``Select=False``, so the analyzer can identify
interruptions in a linked series.

.. code-block:: python

   analysis.merge_ligand_conc_df()
   rows = analysis.combined_ligand_conc_df.copy()
   prepared = analysis.prepare_surface_fittings(rows)
   print(prepared["conversions"], prepared["prefit"])
   name = prepared["generated"][0]

Preparation accepts a DataFrame or a sequence of records. Use one analyte
concentration column per row, in M, mM, µM, μM, uM, nM or pM. The analyzer
reports conversions to micromolar and rejects duplicate measurements in the
same dataset. Set ``require_both_phases=True`` for paired traces. Pass
``datasets=[name]`` to regenerate only that sample. A validation or preview
error leaves the existing results in place. Eligibility warnings and blocked
fits are valid previews.

A change to a source sensor invalidates its dependent datasets. Check
``analysis.last_invalidation["removed"]`` after editing or deleting a sensor.
After a change to the experiment's sensor list, merge the sample table again
before preparing replacement datasets.

Submission and current QC
-------------------------

.. code-block:: python

   batch = analysis.submit_kinetics_fitting(datasets=[name], return_report=True)
   row = batch["datasets"][name]
   print(row["fit_status"], row["excluded_curves"], row["postfit"])
   original = analysis.get_surface_submissions("kinetics")[name]
   current = analysis.get_surface_qc("kinetics", datasets=[name], diagnostics=True)[name]

For :ref:`one row per SampleID <surface-qc-flags>`, use
``analysis.get_surface_qc_flags()``. Pass ``return_details=True`` to get
the summary and a second table of individual flags.

Both submission methods accept ``datasets`` and ``return_report``. Omitting
``return_report`` preserves the original return type. Pre-fit proposals
are under ``prefit``. When pre-fit QC runs successfully, the submission
keeps the dose-order flag and group comparisons in
``row["prefit"]["dose_order_inversion"]``, including warnings that allowed
the fit to proceed. With ``force=True``, a failed pre-fit classifier is
reported as ``not_evaluated`` and the fit proceeds in both return formats.
The top-level exclusions describe the completed fit.
The original threshold settings and native verdict are available under
``qc_config`` and ``native_postfit``. Changing thresholds and reading current
:doc:`QC <surface_qc>` leaves the original record intact. An unavailable
classifier reports ``not_evaluated`` with its reason.

For heterogeneous ligand fits, a supplied Kd grid is checked for every
eligible dataset before the batch starts. If one grid is automatic, the
analyzer resolves it on a copy to protect existing results.

Use ``analysis.surface_results("kinetics")`` or
``analysis.surface_results("steady_state")`` for plots, residuals and
parameter tables. These views contain detached fitters and leave the
active model unchanged. They have an empty experiment registry. Restoring
an earlier configuration on the source fitter leaves the submission intact.
A failed or skipped submission removes the previous fit from that family's
current view. Pass ``fitted_only=False`` to include unfitted traces.

Uncertainty history
-------------------

Run the desired calculations separately after reviewing a converged fit.

.. code-block:: python

   for method in ("loo", "rss"):
       attempt = analysis.calculate_surface_uncertainty(method, datasets=[name])
       print(method, attempt["datasets"][name]["status"])
   history = analysis.get_surface_uncertainty("rss", datasets=[name])
   if name in history:
       print(history[name]["snapshots"])

These calculations activate the submitted kinetic model. Each attempted
calculation saves its assessment and settings. Skipped and inapplicable
requests have no snapshot. Failed retries can keep earlier evidence for
QC. In that case ``retained_snapshot_id`` identifies the source. Use
``kind="steady_state"`` to read the RSS assessment recorded during a
steady-state fit. A new submission starts a new history for that family.

For a separate jump diagnostic after inter-step correction, pass the
same averaging width to
``analysis.check_inter_step_correction(correction_npoints=4)``.
Omit the argument for uncorrected traces.

Export and reimport
-------------------

Write one raw CSV per fitting dataset. Use the same fitting call on the
reloaded observations to reproduce a default analysis.

.. code-block:: python

   from pykingenie import KineticsAnalyzer, write_surface_csv, read_surface_fitter

   write_surface_csv(analysis.fittings[name], "sample.csv")
   repeat = KineticsAnalyzer()
   restored = read_surface_fitter("sample.csv")
   repeat.add_fitting(restored, restored.sample_id)
   repeat.submit_kinetics_fitting()

To inspect or edit the sample table or reload several datasets together,
load each file before merging the table.

.. code-block:: python

   repeat = KineticsAnalyzer()
   repeat.load("sample.csv")
   repeat.load("another_sample.csv")
   repeat.merge_ligand_conc_df()
   repeat.generate_fittings(repeat.combined_ligand_conc_df)
   repeat.submit_kinetics_fitting()

Each file describes one sample. The CSV stores a declared ``SampleID`` as
text, including leading zeros. Renaming the file leaves that ID unchanged.
For a new fitter without an ID, ``add_fitting`` supplies its first registered
name. An ID edited in the sample table is saved with the next export.

When a file has no ID, the readers use the filename without its extension.
The analyzer reserves declared IDs first, then numbers duplicate filenames
in load order. For example, two unnamed files called ``sample.csv`` become
``sample`` and ``sample (2)``. These temporary names stay local to the import.
The same rule applies to ``add_fitting(restored, restored.sample_id)``.
If a later file declares ``sample``, the two earlier fits move to
``sample (2)`` and ``sample (3)`` with their QC and uncertainty history.
Check ``repeat.fittings_names`` for the final names. Registering a second
explicit fit under an already declared name still replaces the earlier fit.

A single legacy KinGenie simulation keeps its ``simulation`` lookup for
compatibility. The analyzer uses filenames when loading several runs.
Only an explicitly assigned ``simulation`` ID is written to a new export.

Use the standard loader above for a joint fit. Matching declared IDs
combine the runs, with separate clocks and cycles for each file. Each run
keeps its occupancy restarts, switch times, delays and baseline references.
The fit uses one trim time. If saved values differ, preparation reports the
conflict and retains the previous fit. Supply a shared value with
``generate_fittings(rows, trim_time=0.25)`` or give the runs distinct
``SampleID`` values in ``combined_ligand_conc_df`` to fit them separately.

Both paths keep the original trace order, capacity groups, dose units (µM),
phase clocks, trimming, restart positions and dissociation references for QC.
The observations already include any preprocessing applied before export.
Do not repeat alignment or reference subtraction. A restart tells the fitter
to estimate the starting occupancy again. No omitted readings, fitted
parameters or QC history are required to repeat a default fit. If the
original analysis used a different model, solver options or QC thresholds,
supply those settings again.

A single CSV can contain independent traces and several linked series that
share kinetic parameters. ``Trace`` numbers the curves and ``Smax_ID`` identifies
capacity groups. For one uninterrupted linked series, ``Cycle`` numbers its
injections. In joint exports, ``Cycle_ID`` identifies each series and is blank
for independent traces. Keep the first-row ``KineticsFitter_options`` cell
when transferring the file. The readers validate it automatically.

To ignore optional fit metadata explicitly, use
``read_surface_fitter(path, restore_options=False)``. With the analyzer,
``generate_fittings(rows, trim_time=0)`` overrides the saved trim.
For readers that need one series per file, use
``surface_csv_tables(fit, split_series=True)`` and write each record's
``table`` separately. Fitting these pieces independently can change the shared
parameter estimates. For plots of predictions, use
``surface_csv_tables(fit, "fitted")``. Both export modes require association
and dissociation data for every trace.
