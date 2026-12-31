.. _surface-qc:

Surface fitting quality control
===============================

.. figure:: figures/surface_qc.svg
   :align: center
   :class: surface-qc-workflow
   :width: 460px
   :alt: Pre-fit QC selects eligible fits. Automatic post-fit QC checks
         bounds and nRMSE for both fit types. Pass and warn lead to
         uncertainty review. Post-error QC reports pass, warn, fail or
         not evaluated.

   Select the diagram to enlarge it.

**Configure QC** · :ref:`Pre-fit <surface-prefit-config>` ·
:ref:`Post-fit <surface-postfit-config>` · :ref:`Post-error <surface-posterror-config>`

For surface SPR and BLI data, review the results in three stages.

1. **Can I fit the data?** :ref:`Pre-fit QC <surface-prefit-qc>` checks
   kinetics and steady state independently. Multi-cycle kinetics (MCK)
   can support either, both or neither. Single-cycle kinetics (SCK)
   supports kinetic fitting only.
2. **Does the model fit?** :ref:`Post-fit QC <surface-postfit-qc>` runs
   automatically on converged fits. Review the reasons for each
   ``pass``, ``warn`` or ``fail``. Investigate failures before
   continuing. You can still inspect the fitted curves.
3. **How reliable are the parameters?** After a pass or warning, review
   the uncertainty. :ref:`Post-error QC <surface-posterror-qc>` reads
   saved estimates when you call ``classify_posterror_qc()``.

**All stages are enabled by default.** On an existing analyzer, each
setter updates just the values you supply. Pass ``False`` alone to disable
that stage or ``True`` to restore its defaults. A disabled classifier
returns ``{}``. Inspect the current settings with ``analysis.prefit_qc``,
``analysis.postfit_qc`` and ``analysis.posterror_qc``.

For a new analyzer, pass a reusable configuration object for each stage you want
to customise. To disable a stage, pass ``False`` (for example,
``prefit_qc=False``).

.. code-block:: python

   from pykingenie import (
       KineticsAnalyzer, PreFitQCConfig, PostFitQCConfig, PostErrorQCConfig,
   )

   analysis = KineticsAnalyzer(
       prefit_qc=PreFitQCConfig(association_min_points=12),
       postfit_qc=PostFitQCConfig(rmse_warn_threshold_percent=4),
       posterror_qc=PostErrorQCConfig(loo_cv_warn=25, loo_cv_fail=50),
   )

**Reading the tables.** The tables and detailed rules show the defaults.
Use finite numbers. Enter 5% as ``5`` for a percentage or ``0.05`` for a
fraction. **x** stands for the value you supply.

.. _surface-qc-flags:

Review QC by SampleID
---------------------

Use ``get_surface_qc_flags()`` after preparing the samples. Each row
represents one surface fitting dataset. All selected concentrations,
replicates and Smax groups with the same ``SampleID`` share that row.
For a manually added fitter, the row uses its registered name.

.. code-block:: python

   summary = analysis.get_surface_qc_flags()
   print(summary[["SampleID", "fit_status", "overall_qc"]])

   # Inspect the individual flags behind the first sample's summary.
   name = summary["SampleID"].iloc[0]
   sample, details = analysis.get_surface_qc_flags(
       kind="kinetics", datasets=[name], return_details=True
   )
   print(details[details["flag"].isin(["warn", "fail", "saturated"])])

The summary uses the current thresholds and the latest submission for the
requested fit type. It leaves saved verdicts and the active fit unchanged.
If a fitter was fitted directly and has no submission for that fit type,
the summary reads its active result. The call never fits data or computes
new uncertainty estimates.

* **Pre-fit** shows ``prefit_kinetics`` and ``prefit_steady_state`` separately.
  Steady-state eligibility uses each sample's submitted model and sigma
  setting, defaulting to a 1:1 model before fitting. Check columns include
  ``prefit_fast_decay`` and ``prefit_equilibrium``. A curve exclusion can
  warn on equilibrium while enough doses remain for steady-state fitting.
  ``prefit_dose_order_inversion`` shows the worst evaluated Smax group.
  A warning alone leaves kinetics eligible. The details table shows each
  group's flag under ``dose_order_inversion``.
* **Post-fit** adds ``postfit_qc`` and the checks for the requested fit,
  including ``postfit_bounds`` and ``postfit_nrmse``. Pass
  ``kind="steady_state"`` to inspect steady-state fits.
* **Post-error** adds ``posterror_qc`` when uncertainty results or an
  attempt are recorded. Only the available checks appear. LOO contributes
  ``posterror_loo_robustness``, ``posterror_loo_coverage`` and
  ``posterror_loo_influence``. RSS contributes ``posterror_rss_precision``,
  including intervals calculated during steady-state fitting.

Columns appear when at least one selected sample reaches the check.
``pd.NA`` means the check was skipped or did not apply to that row.
``not_evaluated`` means there was no usable verdict for a requested check.
``disabled`` identifies a stage turned off in the current configuration.

How overall_qc works
~~~~~~~~~~~~~~~~~~~~

``overall_qc`` combines the **stage verdicts** for the requested fit type.
Only its own pre-fit decision counts. For example, single-cycle data can
pass kinetic QC even though steady state is blocked. A pre-fit block counts
as a failure even when a forced fit converges. The first matching rule wins.

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - overall_qc
     - Condition
   * - ``fail``
     - Pre-fit blocks this fit type or a later stage fails.
   * - ``warn``
     - A stage warns.
   * - ``not_evaluated``
     - An applicable, enabled stage has no verdict, for example after the
       fitted data changed.
   * - ``pass``
     - All enabled stages reached so far pass. Pre-fit ``possible`` counts as a pass.
   * - ``disabled``
     - All stages reached so far are disabled.

Read ``fit_status`` alongside ``overall_qc``. A sample with no successful fit
has pre-fit QC only. A pass then means *eligible to fit*. Filter on
``fit_status == "converged"`` when selecting fitted samples.

With ``return_details=True``, the second DataFrame identifies the stage,
check, level, item and original flag. It also gives the trace, phase and
parameter role where relevant. For example, one failed curve and three
passing curves yield a passing dataset nRMSE at the default 50% threshold.
A secondary parameter can fail an uncertainty check and contribute only a
warning to the combined verdict. These individual failures remain visible
in the details. Use ``get_surface_qc(diagnostics=True)`` for the underlying
measurements and reasons.

.. _surface-prefit-config:

Configure pre-fit QC
--------------------

After loading your surface fitters, call ``set_prefit_qc()`` before
submitting fits. For example, require 12 valid association points per
curve and inspect the decision for each dataset.

.. code-block:: python

   analysis.set_prefit_qc(association_min_points=12)
   for name, result in analysis.classify_fittings().items():
       print(name, result["flags"], result["reasons"])

**Time windows** are inclusive fractions of the elapsed phase time.
Supply a pair ``(start, end)`` with 0 ≤ start < end ≤ 1. For example,
``(0.75, 0.95)`` selects 75–95% of the phase. The early window for
rising dissociation must end by the start of the late window.

.. list-table::
   :class: surface-qc-settings
   :header-rows: 1
   :widths: 60 18 22

   * - Criterion and setting
     - Default
     - Allowed range
   * - **Both fit types.** Minimum points per association, counted before
       trimming for steady state and after trimming for kinetics.

       ``association_min_points``
     - ``10``
     - Integer ≥ 1
   * - Minimum signal-to-noise ratio for equilibrium and timing the rise

       ``association_min_signal_to_noise``
     - ``30``
     - > 0
   * - Maximum normalised slope after allowing for noise

       ``equilibrium_max_slope``
     - ``0.5``
     - ≥ 0
   * - **Steady state.** Minimum distinct passing doses after any
       equilibrium exclusions.

       ``steady_state_min_concentrations``
     - ``3``
     - Integer ≥ 1
   * - Saturation ratio (lowest-dose plateau divided by highest-dose plateau)

       ``steady_state_saturation_ratio``
     - ``0.95``
     - 0 < x ≤ 1
   * - **Fast association.** Minimum points to half the rise.

       ``fast_association_min_points``
     - ``5``
     - Integer ≥ 1
   * - Minimum fraction of the association end lost during a passing
       highest-dose wash to allow fast association

       ``fast_association_exception_loss_fraction``
     - ``0.50``
     - 0 ≤ x ≤ 1
   * - **Fast dissociation.** Minimum points to half the loss.

       ``fast_dissociation_min_points``
     - ``5``
     - Integer ≥ 1
   * - Minimum loss divided by noise to evaluate fast dissociation

       ``fast_dissociation_min_signal_to_noise``
     - ``30``
     - > 0
   * - Minimum fraction of the association end lost to flag a fast decay

       ``fast_dissociation_min_loss_fraction``
     - ``0.50``
     - 0 ≤ x ≤ 1
   * - Minimum late loss for a slow phase, as a fraction of the association end

       ``fast_dissociation_slow_phase_loss_fraction``
     - ``0.10``
     - 0 ≤ x ≤ 1
   * - **Dose order (MCK only).** Minimum ratio of highest to comparison dose within each Smax group.

       ``dose_order_min_concentration_ratio``
     - ``2``
     - > 1
   * - Stop before the highest dose first loses this fraction of its observed
       dissociation drop (MCK)

       ``dose_order_loss_fraction``
     - ``0.70``
     - 0 < x ≤ 1
   * - Fallback fraction of the shortest wash when the highest dose has
       no net drop (MCK)

       ``dose_order_window_fraction``
     - ``0.50``
     - 0 < x ≤ 1
   * - Largest passing deficit relative to the absolute lower-dose signal (MCK)

       ``dose_order_response_tolerance``
     - ``0.12``
     - 0 ≤ x < failure threshold
   * - Minimum deficit that fails dose order and blocks kinetics (MCK)

       ``dose_order_fail_threshold``
     - ``0.30``
     - Passing tolerance < x ≤ 1
   * - **Rising dissociation.** Early window for measuring the rise.

       ``rising_dissociation_early_window``
     - ``(0.05, 0.20)``
     - Time window
   * - Late window for a rise during dissociation

       ``rising_dissociation_late_window``
     - ``(0.75, 0.95)``
     - Time window
   * - Minimum rise in multiples of dissociation noise

       ``rising_dissociation_noise_multiplier``
     - ``5``
     - ≥ 0
   * - Minimum rise relative to the association end

       ``rising_dissociation_response_fraction``
     - ``0.10``
     - 0 < x ≤ 1
   * - **Below baseline.** Window for measuring the drop.

       ``below_baseline_window``
     - ``(0.75, 0.95)``
     - Time window
   * - Minimum drop in multiples of dissociation noise

       ``below_baseline_noise_multiplier``
     - ``10``
     - ≥ 0
   * - Minimum drop relative to the association end above baseline

       ``below_baseline_response_fraction``
     - ``0.10``
     - 0 ≤ x ≤ 1
   * - **Weak association.** Minimum rise divided by noise at the
       highest positive dose.

       ``weak_association_min_signal_to_noise``
     - ``25``
     - > 0
   * - Late window for measuring the association rise

       ``weak_association_rise_window``
     - ``(0.75, 0.95)``
     - Time window
   * - Window for selecting pairs to estimate noise

       ``weak_association_noise_window``
     - ``(0.05, 0.95)``
     - Time window
   * - Target lag between paired measurements (seconds)

       ``weak_association_noise_lag_seconds``
     - ``1``
     - > 0
   * - Allowed difference from the target lag (seconds)

       ``weak_association_noise_lag_tolerance_seconds``
     - ``0.25``
     - ≥ 0

See :ref:`how curves are counted <surface-curve-count>` and the
:ref:`pre-fit rules <surface-prefit-qc>` for the order of checks,
exceptions and model-specific sampling requirements.

.. _surface-postfit-config:
.. _surface-rmse-config:
.. _configure-fit-error-thresholds:

Configure post-fit QC
---------------------

Read ``analysis.postfit_qc_results`` after each submission. Each new
submission replaces the previous verdicts. Both fit
types check parameter bounds and normalised root mean square error
(nRMSE). The reference response depends on the fit.

* **Steady state** uses the maximum observed response in each Smax group.
* **Independent injections** use each injection's association span for both phases.
* **SCK** measures both phases relative to the original baseline of each cycle.
  An additional incremental association score helps identify poorly fitted
  injections when carryover accounts for most of the measured signal.

By default, a phase or group **passes below 5%**, **warns from 5%
through 10%** and **fails above 10%**. With three scored curves or groups,
two must fail for nRMSE to fail the fit. One failure and one warning
give a warning.

.. list-table::
   :class: surface-qc-settings
   :header-rows: 1
   :widths: 60 18 22

   * - Criterion and setting
     - Default
     - Allowed range
   * - Distance to a bound, as a fraction of its absolute value

       ``bounds_relative_tolerance``
     - ``0.01``
     - > 0
   * - Warn at or above this nRMSE (%)

       ``rmse_warn_threshold_percent``
     - ``5``
     - > 0
   * - Fail strictly above this nRMSE (%)

       ``rmse_fail_threshold_percent``
     - ``10``
     - ≥ warning or ``None``
   * - Skip a phase or group if its reference response is at or below this value (response units)

       ``rmse_min_response``
     - ``0``
     - ≥ 0
   * - Fraction of scored curves or groups needed for a dataset warning or failure

       ``rmse_min_flagged_curve_fraction``
     - ``0.50``
     - 0 < x ≤ 1
   * - **Kinetics only.** Minimum reference response divided by phase noise. Set to 0 to skip this check.

       ``rmse_min_signal_to_noise``
     - ``20``
     - ≥ 0
   * - **Kinetics only.** Highest-dose loss must exceed this fraction to clear the upper-limit warning.

       ``dissociation_fraction_threshold``
     - ``0.05``
     - 0 < x < 1
   * - **Induced fit only.** Warn above this difference in signal amplitudes (%).

       ``signal_ratio_warn_threshold_percent``
     - ``20``
     - ≥ 0

Set ``rmse_fail_threshold_percent=None`` to limit nRMSE to warnings.
Other checks can still fail the fit. To warn from 4% through 8% and fail
above 8%, use the following settings.

.. code-block:: python

   analysis.set_postfit_qc(
       rmse_warn_threshold_percent=4,
       rmse_fail_threshold_percent=8,
       rmse_min_flagged_curve_fraction=0.5,
   )
   verdicts = analysis.classify_kinetics_fits()

Changing settings clears ``postfit_qc_results``. To review active fits
without refitting, use the returned ``verdicts`` for kinetics or call
``analysis.classify_steady_state_fits()`` for steady state. The next
submission stores its own results. See the detailed examples for
:ref:`steady state <surface-ss-postfit-qc>` and
:ref:`kinetics <post-fit-qc-for-kinetics>`.

.. _surface-posterror-config:
.. _post-error-thresholds-and-units:

Configure post-error QC
-----------------------

Use ``set_posterror_qc()`` to change how the analyzer scores saved
uncertainty estimates. For example, warn when the coefficient of
variation (CV) across leave-one-out (LOO) refits reaches 25% and fail
the parameter at 50%. A CV of 28% now warns.

.. code-block:: python

   analysis.set_posterror_qc(loo_cv_warn=25, loo_cv_fail=50)
   results = analysis.classify_posterror_qc()
   for name, result in results.items():
       print(name, result["flag"], result["reasons"])
       print(result["parameters"])

The table gives parameter-level cutoffs. Only a primary parameter can
fail the :ref:`combined verdict <surface-posterror-qc>`. For residual
sum of squares (RSS) profiles, width is the upper 95% confidence limit
divided by the lower limit.

.. list-table::
   :class: surface-qc-settings
   :header-rows: 1
   :widths: 60 18 22

   * - Criterion and setting
     - Default
     - Allowed range
   * - LOO variability. Warn at or above this CV (%).

       ``loo_cv_warn``
     - ``30``
     - > 0
   * - LOO variability. Fail at or above this CV (%).

       ``loo_cv_fail``
     - ``60``
     - > warning
   * - LOO coverage. Fail below this percentage of eligible omissions
       with usable estimates.

       ``loo_coverage_fail``
     - ``40``
     - 0 ≤ x < pass
   * - LOO coverage. Pass above this percentage.

       ``loo_coverage_pass``
     - ``75``
     - fail < x < 100
   * - LOO influence. Warn at or above this fold change.

       ``loo_influence_warn``
     - ``3``
     - ≥ 1
   * - LOO influence. Fail primary parameters strictly above this fold change.

       ``loo_influence_fail``
     - ``6``
     - > warning
   * - RSS width. Warn at or above 5-fold for plain 1:1 or 2.5-fold for other models.

       ``rss_width_warn``
     - ``None``
     - ≥ 1 or ``None``
   * - RSS width. Fail at or above 20-fold for plain 1:1 or 12.5-fold for other models.

       ``rss_width_fail``
     - ``None``
     - > warning or ``None``

* :ref:`LOO variability <surface-loo-robustness>` measures how much the
  estimates vary across refits. Both CV thresholds are inclusive.
* :ref:`LOO coverage <surface-loo-coverage>` counts eligible omissions
  with usable estimates. Exactly 40% and 75% both warn by default.
  With eligible omissions, fewer than two valid estimates fail coverage.
* :ref:`LOO influence <surface-loo-influence>` measures the largest fold
  change from the full fit. Exactly 6-fold warns by default.
* :ref:`RSS precision <surface-rss-precision>` uses model-specific
  thresholds when set to ``None``. An explicit cutoff applies to every
  model. The warning cutoff must stay below the failure cutoff for both
  model groups.

What to do if the result is ``not_evaluated``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Check which estimates are available for the active fit. Reclassifying
reads saved estimates without refitting or changing ``postfit_qc_results``.
It skips methods that have never run.

* **Steady state** computes RSS intervals during fitting.
* **One kinetic curve** supports RSS alone.
* **Multiple kinetic curves** support either or both calculations.
  Run the methods you need, then classify again.

.. code-block:: python

   analysis.calculate_leave_one_out_errors()  # Multiple curves only
   analysis.calculate_asymmetric_error()      # RSS profiles
   results = analysis.classify_posterror_qc()

Try a threshold or restore defaults
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To try a threshold **for one call**, pass it to the individual check.
Here the trial warns at 20% CV. The combined verdict still uses the
analyzer's 25% setting from the example above.

.. code-block:: python

   trial = analysis.check_loo_robustness(loo_cv_warn=20)
   results = analysis.classify_posterror_qc()

To apply the stricter RSS thresholds to plain 1:1 fits as well, call
``analysis.set_posterror_qc(rss_width_warn=2.5, rss_width_fail=12.5)``.

* To restore only the model-specific RSS limits, call
  ``analysis.set_posterror_qc(rss_width_warn=None, rss_width_fail=None)``.
  Passing ``None`` to ``check_rss_precision()`` uses the current settings.
* To disable uncertainty checks, call ``analysis.set_posterror_qc(False)``.
  All four standalone checks and the combined classifier return ``{}``.
* To re-enable all uncertainty checks with their default thresholds,
  call ``analysis.set_posterror_qc(True)``.

.. _surface-curve-count:

What counts as a curve
----------------------

**In both MCK and SCK, one association and its paired dissociation count as
one curve.** An association without a dissociation also counts as one curve.
Injections or replicates at the same concentration count separately. A phase
is the association or dissociation of one curve. Curve and trace numbers in QC
tables start at 1 and follow the order stored on the fitter.

``generate_fittings()`` groups the selected rows by sample and keeps only positive
concentrations. It groups curves by supplied or inferred cycle ID and orders
injections within each cycle by association start time. Without cycle IDs,
it sorts all curves by association start time. It creates no fitter for a
sample with zero qualifying curves.

Each successful call replaces the analyzer's surface fittings. If you deselect
every row for a sample, its old fit, results and QC verdict disappear. If no
curves qualify, the surface selection becomes empty. Save any results you
want to keep before regenerating.

To build a batch incrementally, call ``generate_fittings(df, append=True)``.
This preserves other samples and replaces each newly generated sample by
name. It does not combine curves from separate calls for the same sample.
Solution fittings with distinct names remain available in either mode.

How the fitter selects MCK or SCK rules
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The fitter's ``is_single_cycle`` flag selects which rules apply to the existing
set of curves. A generated fitter sets the flag using cycle IDs, curve
selection, and association start times.

.. list-table::
   :class: surface-qc-rules
   :header-rows: 1
   :widths: 48 52

   * - Input
     - Mode used by QC
   * - Generated fitter with at least one supplied or inferred cycle ID
     - SCK.
   * - Generated fitter with exactly one qualifying curve in the selection
     - SCK rules for that curve, including a curve from an MCK experiment.
   * - Generated fitter without cycle IDs, two or more selected curves, and any
       association start time strictly greater than 1 second
     - SCK.
   * - Generated fitter without cycle IDs, two or more selected curves, and all
       association start times at or below 1 second
     - MCK.
   * - Fitter constructed directly with ``KineticsFitter(...)``
     - SCK if ``is_single_cycle=True`` or at least one curve has a cycle ID.
       Otherwise MCK, including for one curve.

The start times in this table are the times passed to the fitter after import.
Grouping by ``Smax_ID`` affects the steady-state rules and the MCK dissociation
dose-order check. It does not change how post-fit QC counts curves.

Excluded injections and starting occupancy
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

When a leading SCK injection containing analyte is excluded, the starting
binding state of the first retained association is unknown. For 1:1 joint
and association-only fits, each affected cycle adds one fitted occupancy
fraction between 0 and 1. Its starting response is this fraction times
the first retained curve's ``Smax``. A known empty start stays at zero,
including when only leading blanks are excluded.

The fit and RSS profiles use only retained observations. Each fitted
occupancy counts as one parameter in the residual degrees of freedom and
is re-optimized at every profile point. Refit older results with fixed
starting estimates before calculating intervals. When supplying
explicit ``Cycle_ID`` values, keep excluded injections in the input table with
``Select=False`` so their cycle membership is available.

Exclude an injection with no association readings before fitting. If an
excluded injection lacks association timestamps, the recorded acquisition
order determines its position within that cycle. If the first association
is empty, the cycle clock uses its recorded start or, when unavailable,
the first measured time in the cycle. No observations are added.

Phase switches and measurement delays
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In joint MCK and SCK fits, a recorded association-to-dissociation switch
is used when it lies between the last association sample and the first
dissociation sample, inclusive. The association model advances the bound
state to that time. Dissociation starts from that state and runs for the
elapsed time before the first dissociation observation. The fit, RSS profiles
and leave-one-out refits score only measured points. If the switch time is
unavailable or outside that interval, the last association prediction starts
the dissociation at its first sample.

For independent injections and the first injection of each SCK cycle,
an empty surface has zero response at the recorded injection start. The
first measurement may already show binding. When the start is available
on the sensor clock and lies between the preceding phase's last reading
(if present) and the first association reading, the model advances over
that delay. Otherwise the first reading sets the time origin. Trimming
still counts from the first measured point in each phase.

For example, if injection starts at 20 s and the first reading is at
20.5 s, the fit predicts 0.5 s of association at that reading. If the
wash starts at 50 s, the association has lasted 30 s in total. Only
measured, untrimmed points contribute to the residuals. The time offset
is fixed by the acquisition clock and adds no fitted parameter.

For direct calls to ``KineticsFitter``, supply ``association_delays`` in
seconds, one value per trace. Set it to zero for linked injections and
for states estimated at the first retained reading. The ``phase_switches``
entry for each trace is either ``None`` for sample timing or a pair of
seconds measured from the first association reading to the switch and
from the switch to the first dissociation reading. In the example above,
a first wash reading at 58 s gives ``(29.5, 8.0)`` and an independent
association delay of 0.5 s. Invalid explicit pairs raise ``ValueError``
when either time is nonfinite or negative or when the switch precedes
the final association reading.

Carryover between SCK injections
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For consecutive injections in a recorded SCK cycle, the model carries binding
state through a sampling gap using the recorded switch time. It evaluates the
dissociation up to the switch and the next association from that switch. Only
measured points enter the residuals. If an injection is missing from the
input sequence, the next retained injection may need a fitted starting
state. An injection held out during leave-one-out analysis still has a
known dose and clock, so its modeled state can propagate. If the order is
recorded but the switch time is unavailable, the first measured association
time is used as the switch. Without recorded injection order, the fitter
uses its existing timing heuristic.

In a 1:1 association-only SCK fit without cycle IDs, the fitter uses the
same timing rules as the joint fit when dissociation times are available.
The washes determine how much response carries over to each following
injection. Only association responses enter the fit, its RSS profiles and
leave-one-out refits. If one wash has no timestamps, the next starting
signal is estimated from its association. Without any dissociation
timeline each independent association starts from zero by default.
The fitter estimates the starting signal from the retained association
for traces marked by ``initial_state_traces`` and for later injections
in the same explicit cycle. The fit, RSS profiles and leave-one-out refits
use the same rule.

.. _surface-prefit-qc:

Pre-fit QC
----------

After generating or adding surface fitters, call ``classify_fittings()``.
Each dataset has two decisions, always in this order.

* ``flags[0]`` gives ``steady_state_possible`` or ``steady_state_blocked``.
* ``flags[1]`` gives ``kinetics_possible`` or ``kinetics_blocked``.

Look in ``reasons`` for the first reason each fit type was blocked.
Inspect ``curves``, ``saturation`` and ``dose_order_inversion`` for
the underlying measurements. See :ref:`surface-prefit-config` to change
the thresholds.

Kinetic fitting counts association points after trimming. Steady-state
fitting and other pre-fit checks use the measured arrays before trimming.
Reference subtraction and alignment can change the flags. For example, aligning
dissociation to the association endpoint can remove a loss that occurred before
the first dissociation sample.

Starting values after trimming
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Kinetic fitting sets the initial Smax for each group to 1.5 times the
largest association median in that group. Each median uses the last ten
retained samples, or all retained samples if fewer remain.

When a group has only dissociation data left, the fitter estimates the
response at the switch from the fitted off-rate and the fitted amplitude
at the first retained wash sample. It uses the elapsed time from the switch,
including any recorded delay before the first measurement. If the decay
fit is unavailable, a parameter hits a bound or extrapolation would amplify
the signal more than 100-fold, the fitter uses the largest retained wash
response for that trace. The group starts at 1.5 times the largest of
these responses.

For a wash-only group with a reliable decay but more than 100-fold
extrapolation, the automatic upper bound uses a separate scale. It can
use up to 100 times the fitted wash amplitude before applying the usual
1.5 multiplier and upper-bound factor. The starting value and lower
bound still use the observed scale. An explicit
``Smax_upper_bound_factor`` always applies to the starting value directly.
This change does not supply missing information about Kd. With only late
washes at one repeated dose, different Kd and Smax combinations may
produce nearly indistinguishable predictions. For a joint one-site fit
retaining only washes at one positive dose, post-fit QC warns about this
limitation even when the washes pass nRMSE. If no phase can be scored,
the fit error warning also applies. Parameter bound checks still apply.

If trimming overlaps the window used for steady-state fitting, the kinetic
fit uses the median positive concentration for its initial Kd and the
default Smax upper-bound factor. Explicit overrides still apply.
Steady-state fitting keeps its original measurements, and kinetic models
keep the original start time of each phase.

How to read the pre-fit rules
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The thresholds below are the defaults used by ``classify_fittings()``. Unless
otherwise stated, a check uses the highest stored concentration, including every
replicate tied at that concentration. For a time window such as 75–95%, use the
observed samples for which ``(t - t_first) / (t_last - t_first)`` is in the
closed interval ``[0.75, 0.95]``. Sample-count rules count points regardless of
sampling interval.

Missing observations
~~~~~~~~~~~~~~~~~~~~

A reading contributes to a fit only when both the timestamp and response
are finite. A blank response leaves the original phase clock intact.
For example, if the first dissociation response is missing, the second
response still occurs at its recorded elapsed time. The fitter does not
interpolate missing responses. Raw exports retain the original readings.

A missing timestamp at a phase boundary moves the measured endpoint to
the first or last finite timestamp in acquisition order. Both the SCK
sampling gaps and the timing check for carryover use these endpoints.
A recorded switch still determines how much of the gap belongs to each
phase. A wash without any finite timestamp cannot establish carryover.

A curve without any finite association pairs contributes neither a
steady-state response nor a starting estimate of the group's Smax. Its
position remains missing in the steady-state output. The remaining curves
must still identify the model, with data in every Smax group. Joint
kinetic fits still require measured points in each fitted phase.

Pre-fit checks use the remaining finite pairs. The highest concentration
needs at least ten such association readings for the equilibrium check.
Kinetic fitting, leave-one-out refits, RSS profiles and residual statistics
exclude missing pairs as well as any points excluded by time trimming.
A dissociation-only fit needs at least one curve with finite responses at
two distinct retained times. A leave-one-out estimate contributes to the
rate summary only if the omitted curve and at least one remaining curve
each meet that requirement.
If fitting fails, the analyzer warns with the sample name and reason.

Noise, association end, and points to half
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* **Point-to-point noise** is the median absolute deviation (MAD) of successive
  signal differences, divided by ``0.6744897501960817 * sqrt(2)``. It is
  unavailable with fewer than four samples. For pre-fit checks, calculate it on
  the measured phase named in the rule.
* **Association end** is the median of the last five association samples. A
  curve's equilibrium check is evaluable if it has at least 10 association
  samples, its association end is strictly positive, and that end is at least
  30 times its association noise. Otherwise its ``Equilibrium flag`` is
  ``not_evaluated`` and its ``Points to half`` is unavailable.
* **Equilibrium flag** for an evaluable curve uses a straight-line fit to the
  last ``n = max(floor(N / 5), 3)`` samples, where ``N`` is the number of
  association samples. Let ``scale = (t_last - t_first) / association_end``.
  The normalised slope is ``abs(line_slope) * scale`` and its noise error is
  ``association_noise * scale / (population_std(t_last_n) * sqrt(n))``. The
  flag is ``warn`` if ``normalised_slope - noise_error > 0.5`` and ``pass``
  otherwise. Positive and negative slopes are treated alike.
* **Points to half** uses a start level of zero in MCK and the first measured
  association sample of that injection in SCK. For an evaluable association,
  time the rise only if ``association_end - start_level >= 30 * noise``.
  Find the first two consecutive samples strictly above the midpoint of the
  start level and association end. The number of samples before that pair
  is ``Points to half``. A qualifying pair at the first sample gives 0.
  An insufficient rise or a missing pair leaves the count unavailable.

Rules shared by both fit types
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Every curve needs **at least 10 valid association points** by default.
Count distinct positive elapsed times using only finite timestamps and
responses. Steady-state QC uses ``Untrimmed association points``. Kinetic
QC uses ``Valid association points`` after trimming. With 12 points before
trimming and 9 afterward, the curve passes this check for steady state
and blocks kinetic fitting for the dataset. A curve with only 9 points
before trimming blocks both fit types. Change the minimum with
``analysis.set_prefit_qc(association_min_points=10)``.

Next, if every curve at the highest concentration has ``Equilibrium flag =
not_evaluated``, both fit types are blocked for insufficient association
signal. A lower concentration cannot clear this check.

Steady-state fit decision
~~~~~~~~~~~~~~~~~~~~~~~~~

After the shared association gate, apply these rules in order.

1. For SCK, block steady-state fitting. A single curve generated by the
   analyzer enters this rule.
2. Retain only curves with ``Equilibrium flag = pass``. Exclude both ``warn``
   (the slope exceeds the limit) and ``not_evaluated`` (equilibrium could
   not be assessed). After any exclusion, the default requires **three
   distinct passing concentrations** and at least one passing curve in
   every original ``Smax_ID`` group. The three-concentration requirement
   is inactive when all curves pass.
3. Check saturation within each ``Smax_ID`` group using only passing curves
   with positive concentrations. At each concentration, take the
   median association end across replicate curves. At least two distinct
   concentrations and a positive median end at the highest are required to
   calculate the ratio. Divide the median end at the lowest included
   concentration by the median end at the highest. A ratio **at or above
   0.95** gives ``saturated``. When the highest median is positive and the
   lowest median is unavailable, the comparison returns ``pass``. A group
   flagged ``not_evaluated`` is ignored by the dataset saturation rule.
   Block if at least one group is ``saturated`` and every other group is
   ``saturated`` or ``not_evaluated``.
4. Check that the retained doses can distinguish the model's shared parameters
   from its group amplitudes using the rules below. Block if they cannot.
5. Otherwise, report ``steady_state_possible`` and use ``excluded_curves`` to
   leave the marked curves out of the steady-state fit only. The plot
   marks excluded measurements separately. They contribute to neither
   the fit nor its residuals or RSS intervals. The submission records
   each reason in ``exclusion_details``. These exclusions do not remove
   curves from kinetic fitting.

``classify_fittings()`` checks the 1:1 steady-state model by default.
Choose ``steady_state_model`` and ``fit_sigma`` to evaluate another model.
``submit_steady_state_fitting()`` checks the model requested for that fit.
Only distinct, finite, positive concentrations count within each ``Smax_ID``
group. Replicates at a dose add no new concentration. The design check
counts concentrations that differ only by floating-point roundoff as one
dose, including across groups. It uses the same relative tolerance as the
association check (eight times machine epsilon). The solver still uses
every observation and its original concentration. Zero-dose controls
remain in the fit. Only finite positive doses set concentration-based
starting values and bounds for Kd in steady-state and kinetic fits.

* **1:1.** Each group needs one concentration to determine its amplitude.
  At least one group needs two distinct concentrations to determine the
  shared Kd. A single MCK curve therefore cannot yield a steady-state Kd.
  Neither can several groups with only one concentration per group.
* **2:1.** Each group needs at least two concentrations for its two response
  amplitudes. Sum the remaining concentration counts across groups. Require
  at least one extra concentration for Kd, or two for Kd and fitted sigma.
  For example, two groups with three concentrations each supply two extras.
* **Heterogeneous ligand.** Each group needs at least one concentration.
  Groups that share a dose measure the same relative response curve. Merge
  overlapping dose sets until the sets are disjoint. Each set with N doses
  supplies N − 1 independent comparisons. Require at least three comparisons
  in total for Kd1, Kd2 and the site-1 fraction. Two groups measured at the
  same three doses supply only two comparisons.

The steady-state solvers enforce this minimum even with ``force=True`` or
pre-fit QC disabled. A parameter held fixed during a profile refit needs no
comparison. These are minimum sampling requirements. They do not ensure
precision or a unique solution. For example, with two independent sites
and two free response amplitudes, two different Kd values can reproduce
the same three dose responses exactly. Measurements at additional doses
can distinguish such solutions.

Kinetic fitting remains available when the steady-state Kd is blocked.
When a starting Kd cannot be estimated, kinetic initialization uses the
median positive concentration.

Kinetic fit decision
~~~~~~~~~~~~~~~~~~~~

After the shared association gate, run the following blocking rules in this
order. The first applicable rule supplies ``reasons['kinetics']``. If all clear
or are skipped, the result is ``kinetics_possible``.

1. **Fast dissociation.** At each curve, let ``A`` be its association end,
   ``D`` the median of its last five dissociation samples, and ``L = A - D``.
   The check requires at least 10 dissociation samples, ``L > 0``, and
   ``L >= 30 * dissociation_noise``. It is ``not_evaluated`` otherwise.
   Within the evaluated curves, flag ``warn`` if all of the following hold.

   * The first two consecutive dissociation samples strictly below
     ``D + L / 2`` occur after fewer than five samples have elapsed. A
     missing pair does not meet this condition.
   * The total loss satisfies ``L >= A / 2``.
   * There is no qualifying slow phase. A slow phase qualifies when at least
     one sample remains after the first 20 dissociation samples and the
     median of the next up to five samples minus ``D`` is at least ``A / 10``.

   An evaluated curve that does not warn is ``pass``. In **both MCK and SCK**,
   any ``warn`` at the highest concentration blocks kinetics. If no highest-dose
   curve warns and at least one is ``pass``, the dataset decay flag is ``pass``.
   Otherwise it is ``not_evaluated``. That flag alone leaves kinetics eligible.
   In SCK this check uses the highest concentration even when a different
   concentration was injected last.

2. **Fast association.** Block when there is at least one available ``Points
   to half`` count and **all** available counts across all doses and
   replicates are strictly below five. An available count of exactly five
   clears this rule, as does having zero available counts. There is one
   exception to the block. At least one curve at the highest concentration
   must have a per-curve decay flag of ``pass`` **and** finish dissociation
   at or below half its association end, ``D <= A / 2``. Both requirements
   must hold on the **same curve**. A fast dissociation warning from rule 1
   takes precedence over this exception.

3. **Inverted dissociation dose order (MCK only).** Check each ``Smax_ID``
   group independently. Keep the group's highest finite positive concentration
   fixed. Divide that dose by ``dose_order_min_concentration_ratio``
   (default 2) and consider finite positive doses at or below the result
   in descending order. Select the first dose whose
   association end is strictly lower than that of the highest dose. Take
   the median of the last five association responses with finite times
   and values per curve, then the median across replicates. Skip lower
   doses without a measurable association end. For example, consider
   ``5, 2.5, 2, 1 µM``. If 2.5 µM finishes at or above 5 µM and 2 µM
   finishes below it, compare 5 with 2 µM.

   A group is ``not_evaluated`` if its highest dose lacks an association
   end, no lower dose qualifies, or either selected dose has no usable
   dissociation. Once selected, the pair stays fixed. A usable dissociation
   has at least two finite time and response samples, matching array
   shapes, and strictly increasing 1-D times.

   Rebase each usable dissociation to its first sample. Determine the
   cutoff from the highest dose's full dissociation. For one trace, use
   its observed times and responses. For replicates, linearly interpolate
   onto a uniform grid spanning their common duration and take the median
   response at each time. Use the smallest sample count in that duration
   across replicates, with a minimum of two grid points.

   Let ``start`` and ``end`` be the medians of the first and last five
   high-dose dissociation points. With fewer than ten points, use
   ``floor(n / 2)`` at each end to keep them separate. When ``start > end``,
   stop **before** the first point at or below
   ``start - 0.70 * (start - end)``. Exclude that point and all later
   points, even if the signal rebounds. For example, a drop from 100 to
   20 sets the cutoff at 44. Change the fraction with
   ``analysis.set_prefit_qc(dose_order_loss_fraction=0.7)``.

   If fewer than two points precede the cutoff, the group is
   ``not_evaluated``. Otherwise, compare through the last point before
   the cutoff, limited to the duration shared by both doses. If
   ``start <= end``, use ``dose_order_window_fraction`` of the shared duration
   instead (50% by default). ``window_end_seconds`` gives the last included
   time. The cutoff affects this QC check only. Fitting uses the original
   dissociation traces.

   Linearly interpolate both doses onto a uniform grid including both ends
   of the comparison window, using the smallest in-window sample count
   across all usable curves with a minimum of two points. Take the median
   across replicates at each grid time for each dose. For each threshold
   ``r``, calculate the median adjusted difference over the same window,
   ``M(r) = median(high(t) - (low(t) - r * abs(low(t))))``.
   Apply the following rules in order.

   * **Pass** if ``M(0.12) >= 0``. Exactly 12% below the lower dose passes.
   * **Fail** if ``M(0.30) <= 0`` after the pass check. Exactly 30% below
     the lower dose fails and blocks kinetics.
   * **Warn** otherwise. The warning remains visible during classification
     and allows kinetic fitting if the other checks clear.

   For example, a constant lower-dose signal of 100 and a higher-dose signal
   of 88, 80 or 70 give ``pass``, ``warn`` or ``fail``, respectively.
   ``median_response_difference`` reports the unadjusted
   ``median(high(t) - low(t))``. The following example sets all five
   dose-order options to their defaults. Keep the failure threshold
   strictly above the passing tolerance.

   .. code-block:: python

      analysis.set_prefit_qc(
          dose_order_min_concentration_ratio=2.0,
          dose_order_loss_fraction=0.70,
          dose_order_window_fraction=0.50,  # Fallback for no net drop
          dose_order_response_tolerance=0.12,
          dose_order_fail_threshold=0.30,
      )
      prefit = analysis.surface_qc_config()["prefit"]
      print(prefit["settings"], prefit["defaults"])

   The overall flag is the worst evaluated group flag, with ``fail`` taking
   precedence over ``warn`` and ``warn`` over ``pass``. Only a failure in
   at least one group blocks kinetics under this rule. If no group can be
   checked, the flag is ``not_evaluated``. SCK always returns ``not_evaluated``. Inspect
   ``dose_order_inversion['groups']`` for every group's flag and comparison.
   The summary gives the first group with the overall flag, including its
   zero-based fitter ``smax_id``. For example, if one group contains 5 and
   2 µM and a second contains only 2.5 µM, the first can compare 5 with
   2 µM. The second has no pair and is skipped.

4. **Rising dissociation.** In MCK, select all highest-dose curves. In SCK
   with cycle IDs, select the final injection of each cycle. Without cycle
   IDs, select all curves tied for the latest finite association start time.
   A selected curve must have an evaluable equilibrium
   flag (``pass`` or ``warn``), finite dissociation responses, and a finite,
   strictly increasing 1-D dissociation time array matching its response array. Require at least
   six dissociation samples overall and at least three samples in each of
   the 5–20% and 75–95% time windows. Subtract the early median from the
   late median. Any selected, evaluable curve blocks kinetics if the rise
   is at least **5 times** its dissociation noise and at least **10%** of
   its association end. Both equalities count. With no evaluable candidate
   there is no block from this rule.

5. **Dissociation below baseline.** In MCK, check the highest-dose curves
   with a baseline reference. In SCK, check every curve with a baseline
   reference. For generated fitters this selects the final dissociation
   of each recorded cycle. The experiment supplies no reference for an
   intermediate dissociation. For a direct fitter, the supplied
   ``dissociation_baselines`` list determines which references are available.

   A recorded reference is the median of at least three finite samples
   from the ``BASELINE`` step immediately before the first association of
   that cycle. The first sample of that first association supplies a
   provisional reference if the recorded reference is unavailable and
   the sample is finite. A cycle here is a consecutive set of association
   and dissociation pairs in the imported steps.

   Require a finite reference ``B`` and at least four finite dissociation
   samples with strictly increasing 1-D times and matching response shape.
   At least three samples must fall in the 75–95% time window. Let ``M`` be
   that window's median. Flag a drop when ``B - M > 0``,
   ``B - M >= 10 * dissociation_noise``, and ``B - M >= 0.10 * (A - B)``,
   where ``A`` is the median of up to the last five association samples of the
   same curve. For a recorded reference that drop is ``fail`` and blocks
   kinetics. For a provisional reference the drop is ``warn`` and leaves
   kinetics eligible. A checked recorded reference with no qualifying drop
   is ``pass``. An unavailable check or a provisional reference with no
   qualifying drop is ``not_evaluated``.

6. **Weak association rise.** In both modes, check only the highest **finite,
   positive** concentration, even if the last SCK injection has a different
   dose. For each replicate there, require at least 10 finite association
   samples, strictly increasing 1-D times matching the response array, and
   at least three samples in the 75–95% time window. Rise is the median in
   that window minus the median of the first five association samples.
   Noise is the larger of point-to-point noise from the entire association
   and the following one-second noise estimate, when available.

   Within the 5–95% time window, for each start sample, find the first
   observed sample at or after ``t_start + 1 s``. If there is none, omit
   that start. Choose the immediately preceding sample instead if it is
   later than the start and strictly closer to the target. Keep pairs within
   0.25 seconds of the target lag. With at least 10 pairs, use the scaled
   MAD of their response differences with the same divisor as for
   point-to-point noise. With fewer pairs, use point-to-point noise alone.

   A replicate clears this rule when rise is strictly positive and
   ``rise >= 25 * noise``. Block only when there is a highest positive
   dose, **every** replicate at that dose is usable, and **none** clears
   the rule. A lower-dose rise cannot clear it. A missing positive dose
   or an unusable highest-dose replicate leaves this rule without a block.

One-curve and missing-phase cases
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* **Exactly one curve selected for a generated fitter.** The fitter applies
  SCK rules and blocks steady-state fitting. Kinetic QC checks the selected
  curve as both the highest dose and the latest selected injection. Points to
  half are measured from the first association sample. Dose order is skipped.
  Each applicable highest-dose or final-injection rule can block on that curve
  alone.
* **One directly constructed MCK curve.** The steady-state cases are given
  above. Kinetic QC uses zero as the association timing start level. The
  only curve is the highest dose. Dose order is skipped because there is
  no comparison dose. A sole concentration with multiple replicates also
  skips dose order, even though the replicates count as separate curves.
* **Association only.** Without dissociation data, fast decay and dose
  order are ``not_evaluated``, and rising dissociation and the below-baseline
  rule do not block. The fast-association exception requires a resolved
  dissociation loss, so it is unavailable. The association gates can still
  block. ``kinetics_possible`` can describe an association-only dataset.
  Choose a fit region supported by the available phases. Empty dissociation
  lists and missing time or response entries count as absent phases. QC
  keeps the original curve numbers, and raw export includes each available
  phase with its original trace number.
* **Unpaired dissociation samples.** The time and response arrays must be
  one-dimensional and have the same length. If both contain samples but
  cannot be paired, a warning identifies the trace. QC leaves that wash
  unevaluated, and plots and exports skip it. The association remains
  available for association-only fitting. Correct the input before fitting
  both phases together.
* **Dissociation that cannot be evaluated.** A short or small-loss
  dissociation can leave fast decay ``not_evaluated``. No rule blocks
  kinetics solely because all dissociations are unevaluable for fast decay.

Association start time
~~~~~~~~~~~~~~~~~~~~~~

Joint 1:1, mass transport, 2:1, heterogeneous-ligand and bivalent-analyte
fits start at the recorded association origin by default. With
``fixed_t0=False``, each Smax group has a fitted
offset between −0.25 and +0.25 seconds, even when individual curves have
their own amplitudes. A positive value delays binding. The response stays
at its initial value until onset, including any signal carried over from
a previous injection. For heterogeneous ligands, both site populations
stay at their own starting values until onset. A negative value advances
binding.

The timing limits stay fixed during transport refits and confidence
interval retries. Inspect offsets at a limit before interpreting the
rates. Changing t0 does not add a vertical baseline correction.

Submitting fits
~~~~~~~~~~~~~~~

``submit_kinetics_fitting()`` skips a blocked dataset, emits a warning, and
puts it on the failed list. It uses the same classification for every fit
region. ``force=True`` bypasses that gate. ``submit_steady_state_fitting()``
skips blocked datasets and excludes listed curves from allowed fits, with a
warning in each case. For a blocked MCK steady-state fit with
``kinetics_possible``, it still attempts a starting KD for kinetics without
reporting a steady-state fit. ``force=True`` bypasses the steady-state gates
and curve exclusions for MCK. The steady-state submission method skips SCK
fitters even with ``force=True``.

Sampling requirements for 1:1 association fits
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For a **1:1 association-only fit** with free Smax, independent curves must
cover at least two distinct positive concentrations. For the full fit and
each leave-one-out refit, count only retained samples with a finite timestamp
and response strictly after the modeled association start. A zero-dose blank,
a fully trimmed curve and repeated observations at the same dose and elapsed
time add no new dose or time information.

* **Local Smax.** At least two doses must each have a curve with two
  distinct positive elapsed times. One sample can be matched by adjusting
  that curve's Smax alone. Two one-point replicates with separate Smax
  values cannot be pooled. These model requirements still apply when
  pre-fit QC is bypassed.
* **Shared Smax.** Within each Smax group, count distinct pairs of dose and
  positive elapsed time. Each group uses one pair to determine its scale.
  Groups with at least two pairs must together cover two positive doses
  and supply at least two pairs beyond those used for scale. For example,
  a complete curve and one point at another dose can qualify when they
  share Smax. Separate Smax groups cannot make that comparison.
  At a given elapsed time, concentrations that differ only by roundoff
  count as one dose in that group. For example, with a single shared
  Smax, samples at 60 s for doses of 0.3, 0.1 + 0.2 and 1.0 µM supply
  only two distinct pairs. The same rule applies to each refit.

Sampling requirements for joint 1:1 fits
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A single curve can support a **joint 1:1 fit** if the fit retains enough
association data and a dissociation sample strictly after the modeled
switch. The elapsed time
includes any recorded delay to the first dissociation sample. A sample at
the switch itself measures only the association endpoint. A blank starting
empty contributes no decay information. If no curve supplies a post-switch
measurement of a potentially bound state, the joint fit and each
leave-one-out refit must meet the association-only requirements. This
applies when Kd and k_off are both free.

The check treats concentrations such as ``0.3`` and ``0.1 + 0.2`` as the
same dose. The tolerance is eight times double-precision machine epsilon
times the largest retained positive dose. This comparison leaves the
concentrations used in the model unchanged.

Even with a measurable decay, each dissociation series supplies only one
association endpoint. If trimming leaves only these endpoints, a separate
Smax for every curve can match them at many different Kd values. The fit
and each leave-one-out refit must retain a response comparison within an
Smax group. Examples include two distinct positive exposure times, distinct
positive doses with shared Smax, or a change in starting occupancy across
linked injections. Repeated independent curves at the same dose and exposure
time give the same endpoint. Use a dissociation-only fit to estimate k_off
when the data cannot separate Kd from Smax.

Each fit and refit also checks that the retained samples constrain both
rates after accounting for Smax and any fitted start times. For example,
one retained wash sample at each of two doses cannot determine three
unknowns (Kd, k_off and shared Smax). With a fitted start time, even
two complete washes can leave Kd undetermined when neither association
is retained. This design check uses the model derivatives at representative
rates. For free t0, an earlier onset can make the first observation
informative. Each fit and leave-one-out refit repeats the check at the
fitted start times before saving the result. Samples at or before onset
remain at the initial response. A delayed start can therefore leave too
few informative observations even if a check at zero would pass.
If an earlier start restores the missing information, the fit still
fails when the rank-deficient alternative is within the 95% RSS cutoff.
This prevents a small fluctuation at the first sample from resolving
an otherwise ambiguous design. With no residual degrees of freedom,
the earlier start must strictly improve RSS.
Precision of the fitted estimates is assessed separately.

When linked injections supply enough information
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

At one dose the association plateau and observed rate can be measured, but
multiple combinations of KD, off-rate and Smax give the same curve. SCK
can also constrain the off-rate when the model carries the response across
a nonzero dissociation between observed injections. Starting a new cycle
or estimating a new initial response breaks that link.

For SCK with observations on each injection, check each linked pair after trimming. Both
injections must retain a sample at a positive elapsed time and the first
must have a positive dose. Count distinct elapsed times within each
injection. The first contributes at most two positive times because it
can determine a plateau and an observed rate. The second can also count
a retained sample at time zero because it directly measures carryover.

* With **separate Smax values**, the pair needs four observations under
  this counting rule. A well-sampled first injection and only one point
  after the wash cannot qualify. Adjusting the second Smax alone can
  reproduce that point for different off-rates.
* With **the same fitted Smax**, three observations suffice for this check.
  One point after the wash can qualify if the first injection contributes
  two. Sharing within different Smax groups still gives separate values.

The fit can proceed if another pair qualifies or the independent dose
requirement is met. This sampling check does not guarantee a precise fit.

This requirement applies even with ``force=True`` or pre-fit QC disabled.
If the requirement fails, the analyzer warns, places the fitter on the
failed list and skips post-fit QC. With the default ``compute_k_obs=True``,
per-curve observed rates remain available in ``fitter.k_obs``. A valid
steady-state result stays active. Its saved snapshot excludes these
standalone rates. Direct calls
to ``fit_one_site_association()`` or ``fit_one_site_assoc_and_disso()``
raise ``ValueError``. Use
``fit_single_exponentials()`` to estimate the observed rates separately.

.. _surface-postfit-qc:

Post-fit QC
-----------

By default, ``submit_steady_state_fitting()`` and ``submit_kinetics_fitting()``
run post-fit QC for each converged fit, even with ``force=True``. Each
submission replaces ``postfit_qc_results`` with its own verdicts. Skipped
samples and unsuccessful fits have no entry. A QC failure leaves the
converged fit available. If the analyzer cannot evaluate QC for a
converged fit, it records ``warn`` with the reason.

To keep both sets of verdicts, save the first before submitting the
second. For example, after generating your surface fitters, run

.. code-block:: python

   analysis.submit_kinetics_fitting()
   kinetic_qc = analysis.postfit_qc_results.copy()

   analysis.submit_steady_state_fitting()
   steady_state_qc = analysis.postfit_qc_results.copy()
   for name, result in steady_state_qc.items():
       print(name, result["flag"], result["reasons"])

Call ``classify_steady_state_fits()`` or ``classify_kinetics_fits()`` to
reassess active fits after restoring a result or changing thresholds.
Each method returns verdicts for the requested fit type with failures
listed before warnings. Neither method refits the data or replaces the
submission snapshot. Use ``fitting_names=["sample"]`` to select a subset.
Changing the post-fit settings clears the snapshot. With
``postfit_qc=False``, both classifiers return ``{}``.

.. _surface-ss-postfit-qc:

Steady-state post-fit QC
~~~~~~~~~~~~~~~~~~~~~~~~

The steady-state verdict combines **parameter bounds** and **nRMSE**.
The more severe result wins. To inspect both checks on active fits,
use the following example. It sets the default nRMSE thresholds explicitly
and changes the bounds tolerance to 2%. These settings also apply to
kinetic fits.

.. code-block:: python

   analysis.set_postfit_qc(
       rmse_warn_threshold_percent=5,
       rmse_fail_threshold_percent=10,
       bounds_relative_tolerance=0.02,
   )
   verdicts = analysis.classify_steady_state_fits()
   errors = analysis.check_steady_state_fit_rmse()
   bounds = analysis.check_parameter_bounds(kind="steady_state")
   for name, result in verdicts.items():
       print(name, result["flag"], result["reasons"])
       print(errors[name]["groups"])
       print(bounds[name]["parameters"])

**Parameter bounds.** By default, a value within 1% of the absolute bound
counts as near that bound, including exactly 1%. A zero bound requires
an exact zero. A Kd or fitted ``sigma`` near either bound fails the fit.
Response amplitudes and the site fraction near a bound give warnings.

**nRMSE per Smax group.** Use only observations retained in the fit.
Each curve supplies one steady-state response, the median of its last
ten finite association readings or all available readings if fewer.
Excluded curves and curves without usable readings contribute neither
residuals nor a response maximum. Each retained replicate counts separately.

1. Subtract each fitted response from its observed response. Calculate
   ``RMSE = sqrt(mean(residual**2))`` across the group.
2. Find the **maximum observed response** in that group. This is the
   largest retained measurement, even if it occurs below the highest
   concentration. The fitted Smax and the response range play no part
   in the denominator.
3. Calculate ``nRMSE (%) = 100 * RMSE / maximum_observed_response``.
   By default, a group passes below 5%, warns from **5% through 10%
   inclusive**, and fails strictly above 10%. For example, an RMSE of
   0.03 nm with a maximum of 0.40 nm gives 7.5% and a warning.

**Scoring eligibility.** A group needs at least three distinct positive
concentrations. The whole fit needs more retained observations than
fitted parameters. If either requirement fails, the group is
``not_evaluated``. A maximum at or below ``rmse_min_response`` (default 0)
gives ``low_signal``. The kinetic ``rmse_min_signal_to_noise`` cutoff does
not apply to steady-state measurements.

**Dataset decision.** Each scored group gets one vote. By default,
nRMSE fails the fit if at least half of the scored groups fail.
Otherwise it warns if at least half warn or fail. For example, one
failure and two passes contribute no nRMSE warning. Change the fraction with
``rmse_min_flagged_curve_fraction``. With no scored groups the standalone
check returns ``not_evaluated`` and the combined classifier adds a warning.
A bound failure still takes precedence.

To try different cutoffs for one call, use
``analysis.check_steady_state_fit_rmse(threshold_percent=4, fail_threshold_percent=8)``.
Passing ``fail_threshold_percent=None`` allows warnings only for that
diagnostic. The analyzer settings and stored verdicts stay unchanged.

A small residual can coexist with an uncertain Kd, particularly when
one concentration strongly influences the fitted curve. Steady-state
fits already include RSS confidence intervals. Call
``classify_posterror_qc()`` while the steady-state fit is active to
assess their precision separately.

.. _post-fit-qc-for-kinetics:

Kinetic post-fit QC
~~~~~~~~~~~~~~~~~~~

Kinetic submissions keep converged fits on the successful list even if
the verdict is ``fail``.

When a new kinetic submission skips a sample at pre-fit QC or fails to
fit it, the analyzer deactivates that sample's previous kinetic result.
It disappears from the combined parameter table, fitted curve exports and
active-fit diagnostics. Raw observations and saved fits remain available.
Use ``fitter.restore_fit_result(model)`` to reactivate an earlier result.
Restoring a fit does not change the latest submission's ``postfit_qc_results``.
Call ``analysis.get_fitting_results()`` to rebuild the table after a restore.
It returns an empty table when there are no active kinetic fits.

Checking edited inputs and restored fits
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Before exporting fitted curves, combining parameters or running post-fit QC,
the analyzer checks the inputs against those used for the active fit. For
example, editing a concentration from 0.05 to 0.005 µM raises a
``ValueError`` when exporting predictions. The error identifies the affected
sample. Restore the original inputs or refit the edited data. This check
also covers signals, time points, trimming, Smax groups, cycle assignments,
recorded phase transitions and the traces with an estimated initial state.
Trace index zero identifies the first curve. Equivalent NumPy arrays of
trace indices or cycle labels are accepted. Display names can change freely.

For a dissociation-only fit, the stored signals and times must match the
original observations within the fitted time limit. If those stored arrays
are edited, restore the intact saved fit or refit before reporting results.
Switching models leaves the original snapshot available for recovery.

The same check applies to fitted lines and residuals in surface plots.
Steady-state plots also use the saved fit to identify excluded observations,
even when the fitted line is hidden. To inspect edited kinetic signals
without drawing predictions, use the XY kinetics plot with
``TraceConfig(show_fit=False)``.

Raw exports and pre-fit QC use the current data. Previously computed
``postfit_qc_results`` and ``fit_params_kinetics_all`` are snapshots.
An input edit alone does not recompute them.

Reading a kinetic verdict
~~~~~~~~~~~~~~~~~~~~~~~~~

``KineticsAnalyzer.classify_kinetics_fits()`` evaluates the active kinetic
fit with a stored kinetic parameter-bounds table. Fitters without such a
kinetic fit are omitted. The result contains ``flag`` (``pass``, ``warn``,
or ``fail``) and ``reasons``. Failure reasons come before warning reasons.
The calculation is identical for MCK and SCK, including how each injection
or replicate is counted. A pass means these checks found no reason to warn
or fail. Model choice and parameter identifiability require separate review.

Normalised RMSE per phase
~~~~~~~~~~~~~~~~~~~~~~~~~

These rules use the :ref:`default post-fit thresholds <surface-postfit-config>`.

1. **Independent injections.** Use the median of the first three finite
   association observations before trimming as the starting level. The
   association span is the 95th percentile of absolute distances from that
   level over at least three retained association observations. Use that
   span for both phases of each independent injection, including isolated curves.
2. **SCK and multiple SCK series.** Each cycle has its own baseline even
   when cycles share a SampleID or Smax. Without cycle IDs the fitter's
   timing rules identify adjacent injections. Both phases include binding
   carried over from earlier injections.

   * **Association** uses the 95th percentile of the absolute distances from
     the cycle baseline over at least three finite, fitted association readings.
   * **Dissociation** uses the absolute difference between the median of the
     first three finite readings in the fitted wash window and the cycle
     baseline. This also applies to a dissociation-only fit.

   Use the recorded pre-injection baseline or, provisionally, the first
   sample of the original cycle's first association. The analyzer retains
   this reference when injections are excluded. For older files or direct
   fitters, the final wash can supply the stored reference. If earlier
   injections were omitted and no original reference is available, both
   phase scores are ``not_evaluated``.
3. **Residuals.** For each fitted phase, subtract the predicted response
   from the measured response. Restrict the observations to the length of
   the prediction and keep only samples with ``t - t_first >= trim_time``.
   A time-limited dissociation fit therefore only contributes its predicted
   interval. Phases with no prediction have no QC row. Compute
   ``RMSE = sqrt(mean(residual**2))``. Estimate phase noise from the successive
   differences of those residuals with the point-to-point formula above.
4. **Scoring eligibility.** An empty residual window, nonfinite RMSE or
   unavailable reference response gives ``not_evaluated``. A reference at or
   below zero gives ``low_signal``. With the default noise check, a missing noise estimate
   (including fewer than four residuals) gives ``not_evaluated``. With
   positive noise, ``reference / noise < 20`` gives ``low_signal``. Exactly 20
   is eligible. Zero noise with a positive reference is also eligible.
5. **Phase flag.** An eligible phase uses ``nRMSE (%) = 100 * RMSE / reference``.
   The default flags are ``pass`` below 5%, ``warn`` from **5% through
   10% inclusive**, and ``fail`` strictly above 10%.

The ``traces`` table reports the denominator in ``Normalisation response``
and its origin in ``Normalisation source``. Changing the fitted Smax cannot
change these observed scales.

**Incremental SCK diagnostic.** On association rows, ``Incremental nRMSE (%)``
divides the same RMSE by the injection's ``Association response span`` and
multiplies by 100. This span uses the 95th percentile of absolute distances
from the injection's starting level. For adjacent injections, use the median
of the last three finite observations in the preceding wash after trimming.
For the first injection, after a broken link or with fewer than three usable
wash readings, use the median of the first three finite association readings
before trimming. ``Incremental reference`` identifies the source.

The incremental score uses the same signal cutoffs applied separately to
the incremental span. It is missing for ineligible increments, washes and
independent injections. It never contributes to phase, curve or dataset flags.

For example, suppose a wash ends 40 response units above baseline. The
next injection adds 10, bringing the association reference and wash start
to 50. An RMSE of 1 gives 2% for each phase. The incremental association
diagnostic is 10%, so the error accounts for a larger share of the new binding.

The standalone ``check_kinetics_fit_rmse()`` result is ``fail`` if any phase
fails and ``warn`` if any phase warns in the absence of a failure. It is
``pass`` when at least one phase passes and all other phases pass or have
``low_signal``. Otherwise it is ``not_evaluated``. Read its ``traces`` table
for phase scores. Its ``flagged_curves`` list contains one record per curve with
at least one warning or failed phase. That standalone summary and the
final dataset verdict use different aggregation rules.

Dataset RMSE decision
~~~~~~~~~~~~~~~~~~~~~

Count a curve once if at least one phase is scored. Its worst scored phase
sets the curve's flag. ``low_signal`` and ``not_evaluated`` phases do not vote.
If both phases are unscored, the curve is excluded from the denominator.
Let ``N`` be the number of scored curves and
``T = ceil(N * rmse_min_flagged_curve_fraction)``. By default,
``T = ceil(N / 2)``.

.. list-table::
   :class: surface-qc-rules
   :header-rows: 1
   :widths: 65 35

   * - Condition, in order
     - Dataset RMSE contribution
   * - ``N = 0``
     - ``warn``. The fit error could not be evaluated.
   * - At least ``T`` curves fail
     - ``fail``.
   * - At least ``T`` curves warn or fail in total
     - ``warn``.
   * - None of the above
     - No RMSE reason.

For **one scored curve**, either scored phase above 10% makes the dataset
fail on RMSE. If its worst scored phase is from 5% through 10%, it warns.
If only one phase is scored, that phase decides. For **two scored curves**,
one failing curve is enough to fail. For **three scored curves**, two failures
are needed to fail. One failure and one warning produce a warning. One
failure with two passes contributes no RMSE reason. Three selected curves
with only one scored curve use the one-scored-curve rule.

Dissociation fraction, parameter bounds and signal ratio
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* **Dissociation fraction.** After applying ``trim_time``, keep only samples
  with both a finite timestamp and a finite response. Let
  ``m = min(5, floor(number_of_remaining_samples / 2))``. Take the medians
  ``start`` and ``end`` of the first and last ``m`` samples. The fraction
  ``(start - end) / start`` is available only when ``m >= 1`` and
  ``start > 0``. For an active dissociation-only fit, the calculation also
  excludes samples at or beyond its time limit. At the highest concentration
  in either mode, one replicate strictly above **5%** makes the diagnostic
  ``pass``. If at least one fraction is available and none exceeds 5%,
  it is ``warn``. If all are unavailable, it is ``not_evaluated``. The
  classifier adds an upper-limit warning for ``k_off`` and KD only when
  the fraction diagnostic warns **and** the active fit includes a
  dissociation prediction. A missing fraction adds no reason by itself.
* **Skipped highest dose.** When every replicate at the highest concentration
  falls outside the dissociation-only fit window, the fraction diagnostic
  stays ``not_evaluated``. Post-fit QC also checks the highest concentration
  with fitted points. If at least one fraction there is available and none
  exceeds the configured threshold, QC warns that ``k_off`` may only be an
  upper limit. This additional warning leaves bound failures intact.
* **Parameter bounds.** For each fitted parameter and each bound, the
  parameter is near that bound when ``abs(value - bound) <= 0.01 *
  abs(bound)``. A zero bound requires an exact zero. The lower bound is
  used if both match. Apply the following rules for the active model.

  * **Bivalent analyte.** Only ``Kd1`` and ``k_off1`` fail at either bound.
    The second-arm rates ``k_a2`` and ``k_d2``, Rmax and fitted t0 warn.
  * **Induced fit.** Only ``k_on`` and ``k_off`` fail at either bound.
    The conformational rates ``k_c`` and ``k_rev``, Smax and the fitted
    signal ratio warn. This rule also applies when the ratio is fixed.
  * **Other kinetic models.** Parameters whose names begin with ``Kd``,
    ``k_`` or ``sigma`` fail at a bound. Other parameters warn. With the
    upper-limit warning above, a parameter beginning with ``Kd`` or
    ``k_off`` near its **lower** bound only warns.

  For bivalent analyte and induced fit, the upper-limit warning never
  reduces a primary interaction failure. For example, when the highest
  dose loses 5% and both ``k_off1`` and ``k_d2`` reach their lower bounds,
  the bivalent fit fails on ``k_off1`` and warns on ``k_d2`` and low decay.
  The ``Binding`` column in ``check_parameter_bounds()`` still identifies
  all four secondary rates as binding parameters.
* **Induced-fit signal ratio.** With ``fit_signal_ratio=True``, the fitted
  ratio is the signal amplitude of the induced complex (AL) divided by
  that of the intermediate complex (ALint). A difference greater than
  **20%** of the intermediate amplitude adds a warning. Ratios below
  0.8 or above 1.2 warn by default. Both endpoints are allowed. To change
  the threshold, use ``analysis.set_postfit_qc(signal_ratio_warn_threshold_percent=15)``
  for a 15% threshold. This setting leaves the fit and RSS bounds unchanged.

The final verdict is ``fail`` if any check contributes a failure. Otherwise
it is ``warn`` if any check contributes a warning. With neither it is
``pass``. A passing RMSE cannot clear a bound failure. A warning or failure
verdict describes the active fit and leaves its results available for
inspection. The submission method returns optimizer outcomes and pre-fit
skips separately from these post-fit verdicts.

.. _surface-posterror-qc:

Combined post-error QC
----------------------

Use ``classify_posterror_qc()`` to review the uncertainty calculations
already recorded for each active surface fit. It runs no refits and
leaves the pre-fit and post-fit verdicts unchanged.

.. code-block:: python

   results = analysis.classify_posterror_qc()
   for name, result in results.items():
       print(name, result["flag"], result["reasons"])
       print(result["parameters"])
       if "loo_influence" in result["checks"]:
           print(result["checks"]["loo_influence"]["omissions"])

LOO results enable ``loo_robustness``, ``loo_coverage`` and ``loo_influence``.
RSS profiles enable ``rss_precision``. Steady-state fits include RSS
profiles automatically. The ``checks`` dictionary contains the full results
from each applicable check, including its original parameter flags.

Reading the parameter table
~~~~~~~~~~~~~~~~~~~~~~~~~~~

The ``parameters`` table shows the parameter, role, full-fit estimate,
individual flags and combined ``Flag``. Each Ktr group appears once. When
both methods are present, the summary uses LOO group labels. The bivalent
second-arm Kd2 has an RSS profile only. Site fraction and signal ratio
remain excluded.

For kinetic heterogeneous-ligand fits, the combined table and its reasons
use the site numbers from the saved fit, even when only RSS is available.
Each off-rate stays paired with its Kd. The raw RSS table in
``checks["rss_precision"]`` keeps increasing Kd order, so its site numbers
can differ from those of an older fit.

How the checks combine
~~~~~~~~~~~~~~~~~~~~~~

* A primary failure gives ``fail``.
* Otherwise, any warning or secondary failure gives ``warn``. For example,
  if Ktr fails the CV check, its ``LOO CV`` cell still reads ``fail`` and
  its combined ``Flag`` reads ``warn``.
* If every evaluated check passes, the verdict is ``pass``.
* With no recorded uncertainty calculations, the fit is ``not_evaluated``.

A method that has never run contributes no warning and its cells read
``not_evaluated``. For example, an LOO-only fit can pass without RSS
profiles. An attempted calculation with no usable results retains the
warnings from the individual checks. Older fits with summary tables but
no detailed diagnostics also warn.

**With only one fitted curve**, the classifier skips LOO entirely, even
when the uncertainty calculation appears in ``failed_fits`` because it
could produce no summary. The result is independent of whether LOO ran.

.. rst-class:: surface-qc-rules

====================  =========================
RSS precision         Combined post-error QC
====================  =========================
No RSS calculation    ``not_evaluated``
``pass``              ``pass``
``warn``              ``warn``
``fail``              ``fail``
====================  =========================

After :ref:`changing uncertainty thresholds <surface-posterror-config>`
or restoring a saved fit, call ``classify_posterror_qc()`` again.

Leave-one-out uncertainty for surface kinetics
----------------------------------------------

For both MCK and SCK, each refit excludes the observations of one curve.
With a single curve, there is no refit. Each reported parameter needs at
least two finite estimates from successful refits. Otherwise its mean, SD
and cell in ``df_fit_loo`` are NaN. Individual refit estimates are retained.

**Single-cycle carryover.** When a later injection continues the cycle,
the omitted dose was still delivered. At each trial the model predicts
binding through its association and wash using the trial rates, dose,
capacity and phase times. Recorded delays, switches, wash tails and any
fitted onset offset still apply. Neither phase supplies residuals or
starting-signal observations. The next injection inherits the predicted
state, including both bound populations in multistate models.

For example, in a 1:1 fit with fixed onset, let ``B`` be the incoming
response, ``C`` the omitted dose and ``ta`` and ``td`` its association and
wash durations. The predicted response at the next switch is

.. code-block:: python

   from math import exp

   equilibrium = Smax * C / (C + Kd)
   end = equilibrium + (B - equilibrium) * exp(-koff * (1 + C / Kd) * ta)
   next_start = end * exp(-koff * td)

This checks sensitivity to a curve's **readings** assuming its dose and
timing are valid. It cannot simulate a failed injection. A genuinely
unknown start, for example after a missing wash, still needs an estimate.
Explicit restarts and separate cycles break propagation. Local capacities
remain local. The LOO standard deviation measures sensitivity to omission.
It does not define a 95% confidence interval.

The 1:1 association fit checks the sensitivity of the retained predictions
to each fitted parameter whenever it fits an initial occupancy or a fully
masked injection supplies the next starting response. Kd and the off-rate must contribute two
independent directions after accounting for the fitted capacities and
any free starting states or onset time. The same check applies to a joint
1:1 fit with no retained wash readings.

* With **fitted initial occupancy**, two readings in the first injection
  and one in the second may leave four unknowns for three observations.
  The two rates, shared Smax and starting fraction cannot all be determined.
  This check applies to the original fit and each omission, including
  removal of the last injection. Duplicate timestamps add no new constraint.
* With **local Smax**, an omitted injection's capacity can still affect
  the next response. Four distinct readings cannot determine two rates
  and three independently contributing capacities. Such a refit is marked
  ``insufficient_information``.
* With **shared Smax**, the second of two identical doses can be enough.
  Its starting response relative to its plateau constrains the decay
  during the first wash, even if the first injection's readings are omitted.
  Omitting the second dose leaves only the first association, which cannot
  separate the two rates. One successful refit cannot supply an SD.

Inspect ``fitter.df_fit_loo_details`` after running LOO to match each refit
to the omitted curve. Each row identifies the original one-based ``Trace``,
``Injection_concentration_micromolar``, ``Cycle_ID`` (when available) and
the fitter's zero-based ``Smax_ID``. The parameter columns match
``df_fit_loo`` and hold numeric estimates. A Ktr group absent from a
refit has a missing value. A single fitted curve gives an empty table.

Which curves count as omissions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A curve has an omission row only if it retains observations in a fitted
phase. For joint fits, either phase counts. For association-only fits,
dissociation samples alone do not count. Fully trimmed SCK injections
remain in the timeline to carry binding state into later observations.
For association and joint fits, a zero-dose control starting empty
cannot constrain the rates and has no omission of its own. This applies
to every consecutive blank while the model is known to start empty.
A zero-dose injection after exposure or with an estimated starting state
can still measure decay. Eligibility follows the modeled state, even
when measured blanks contain noise.

In ordinary 1:1 association-only and joint fits, an independent injection
with no retained measurements contributes no amplitude or timing bound.
Its unavailable predictions and local parameters appear as missing values.
Parameter counts, RSS profiles and LOO refits use the retained design.
Raw observations and original trace numbers are preserved.

**Single-curve fits.** Leaving out the only curve would leave nothing to
fit. All three standalone LOO checks return ``not_evaluated``, whether or
not LOO was requested. This also applies when trimming leaves only one
observed curve. Multiple observed injections in one cycle still count
as separate curves. With two or more fitted curves the usual
checks apply, even if all refits fail.

Interpreting the omission table
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``Status`` describes the omission and ``Reason`` explains any exception
or limitation.

* ``success`` means the refit returned finite estimates.
* ``insufficient_information`` means the retained data cannot determine
  the requested parameters.
* ``uninformative`` means the omitted association or dissociation curve
  supplied no rate information. The estimate is shown but excluded from
  the summary.
* ``non_finite`` means at least one returned estimate was non-finite.
  Other finite estimates still contribute to their parameter summaries.
* ``failed`` records a refit exception, including its type and message.

For example, to inspect omissions that need attention, run
``fitter.df_fit_loo_details.query("Status != 'success'")``.
The table is saved and restored with its fit.

How omissions affect the summary
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* Association-only refits must still meet the sampling and dose requirements
  above. With two independent curves at different doses, neither refit qualifies.
  A successful omission contributes to the summary only if the omitted
  curve can inform the rates. For an independent curve starting empty,
  count only finite time-response pairs after trimming. Measure elapsed
  time from injection onset, including any recorded delay to the first
  reading. A missing response leaves the clock origin unchanged. Skip
  blanks and curves with no positive elapsed time.
  A single retained dose-time pair can determine its own free Smax alone.
  It can contribute when its Smax is shared with another informative
  observation. Repeated readings of the same pair count once. Linked
  injections can also provide information through carryover.

  For example, consider two well-sampled doses and two additional curves
  with one retained point and separate Smax values. Omitting either
  well-sampled curve leaves too few doses. The other two refits can
  succeed, but neither omission removes rate information. Their estimates
  are kept and the reported mean and SD are NaN.
* For dissociation-only fits, both the omitted curve and at least one retained
  curve must have two distinct retained times to contribute to the rate
  summary. A single time point only constrains a curve's own amplitude.
* Heterogeneous-ligand refits start with the lower Kd first, as in RSS
  profiling. For older fits with reversed sites, the LOO estimates use the
  original site labels. Each off-rate stays with its Kd and the site-1
  fraction follows the same assignment.
* Each mass-transport Ktr is evaluated separately. With two curves in
  different Smax groups, each Ktr has only one refit. Both Ktr summaries
  are NaN even if both refits estimate Kd and k_off successfully. The
  individual Ktr estimates are grouped by Smax ID in ``fitter.ktr_loo``.

``calculate_leave_one_out_errors()`` lists the fitter as successful if any
parameter has a summary. If none does, it lists the uncertainty calculation
as failed. The full fit and its post-fit QC verdict are preserved in both cases.

.. _surface-loo-coverage:

Checking LOO coverage
~~~~~~~~~~~~~~~~~~~~~

Call ``check_loo_coverage()`` to see how often each rate or affinity has a
usable estimate. For example, two similar estimates out of ten omissions
can give a low CV while coverage is only 20%. The check reads the active
surface kinetic fit's saved LOO results without running any refits.

.. code-block:: python

   analysis.calculate_leave_one_out_errors()
   for name, result in analysis.check_loo_coverage().items():
       print(name, result["flag"], result["reasons"])
       print(result["parameters"])
       print(result["omissions"])

Coverage is 100 times the number of finite, informative estimates divided
by the number of eligible omissions for that parameter. The default rules
apply in this order.

* A single fitted curve gives ``not_evaluated``.
* Otherwise, absent or empty LOO details give ``warn``. A parameter
  with no eligible omissions also receives ``warn``.
* With eligible omissions, fewer than two valid estimates always gives
  ``fail``, even for one valid estimate out of one.
* Below 40% gives ``fail``. From 40% through 75%, including both boundaries,
  the result is ``warn``. Above 75% gives ``pass``.

Failed, insufficient and uninformative omissions count against coverage.
A non-finite estimate affects only its own parameter. If an omission
removes the last observed curve in an Smax group, exclude it only from
that group's Ktr denominator. A group with no observations has no eligible
Ktr omissions.

The ``parameters`` table reports the role, full-fit value, valid and eligible
counts, percentage, flag and reason. The ``omissions`` table has one row
for each missing or uninformative estimate from an eligible omission,
with parameter, trace, concentration, cycle, group, status and reason.
Coverage uses the same roles and exclusions as LOO robustness below.
A primary failure fails the fit. Secondary failures contribute at most a
warning. Neither check changes the post-fit verdict.

For a single call, pass percentages to ``check_loo_coverage()`` satisfying
``0 <= loo_coverage_fail < loo_coverage_pass < 100``. To change the
combined verdict, see :ref:`surface-posterror-config`.

.. _surface-loo-robustness:

Checking LOO robustness
~~~~~~~~~~~~~~~~~~~~~~~

After calculating LOO estimates, call ``check_loo_robustness()`` to see
how much each fitted rate or affinity varies across omissions. The check
reads the active surface kinetic fit's LOO details. It performs no refits
and leaves the existing post-fit verdict unchanged.

.. code-block:: python

   analysis.calculate_leave_one_out_errors()
   results = analysis.check_loo_robustness()
   for name, result in results.items():
       print(name, result["flag"], result["reasons"])
       print(result["parameters"])

The parameters table gives the full-fit value, role, number of informative
refits, LOO mean, population standard deviation, coefficient of variation
(CV), flag and reason. CV is 100 times the population standard deviation
divided by the absolute mean. The default thresholds are inclusive.

* Below 30% the parameter passes.
* From 30% up to 60% the parameter warns.
* At 60% or above the parameter fails.

A primary failure fails the overall check. A primary warning or a secondary
warning or failure gives an overall warning unless a primary parameter fails.
For example, a 70% CV for the induced-fit conformational rate k_c gives
that rate a failure and the overall fit a warning if k_on and k_off pass.

.. list-table::
   :class: surface-qc-rules
   :header-rows: 1

   * - Model
     - Primary
     - Secondary
   * - 1:1 joint or association only
     - Kd, k_off
     - None
   * - Dissociation only
     - k_off
     - None
   * - Mass transport
     - Kd, k_off
     - Each Ktr group separately
   * - 2:1
     - Kd, k_off
     - Fitted sigma
   * - Heterogeneous ligand
     - Kd1, k_off1, Kd2, k_off2
     - None
   * - Induced fit
     - k_on, k_off
     - k_c, k_rev
   * - Bivalent analyte
     - Kd1, k_off1
     - k_a2, k_d2

The check excludes site fraction, signal ratio, derived quantities and
response or timing parameters. It uses only finite, informative estimates
for each parameter. A missing Ktr group or a non-finite estimate for another
parameter does not invalidate the remaining values. A parameter with fewer
than two estimates, zero mean or non-finite statistics is ``not_evaluated``.
The overall verdict is ``not_evaluated`` if LOO details are unavailable
or no primary parameter can be scored. Otherwise unscored parameters do
not contribute to the verdict.

For a single call, pass percentages to ``check_loo_robustness()`` satisfying
``0 < loo_cv_warn < loo_cv_fail``. To change the combined verdict, see
:ref:`surface-posterror-config`.

.. _surface-loo-influence:

Checking LOO influence
~~~~~~~~~~~~~~~~~~~~~~

Use ``check_loo_influence()`` to find the curve whose omission changes each
fitted parameter the most. The check reads saved LOO results for the
active surface kinetic fit. It leaves the fit and its QC verdict unchanged.

.. code-block:: python

   analysis.calculate_leave_one_out_errors()
   for name, result in analysis.check_loo_influence().items():
       print(name, result["flag"], result["reasons"])
       print(result["parameters"])
       print(result["omissions"])

For each comparison, divide the larger of the full-fit and LOO estimates
by the smaller. For example, if the full-fit Kd is 10 nM, omitting a curve
that changes Kd to 40 nM or 2.5 nM gives the same 4-fold change.

The largest fold change determines the parameter verdict.

* Below 3-fold, the parameter passes.
* From 3-fold through 6-fold, including both endpoints, it warns.
* Above 6-fold, a primary parameter fails and a secondary parameter warns.

The overall verdict follows the most severe parameter verdict. The roles
and exclusions follow the LOO robustness table above. Each Ktr group is
evaluated independently. Only positive, finite estimates from informative
refits can be compared with a positive, finite full-fit estimate. One
usable comparison is enough to assess influence. Use ``check_loo_coverage()``
to assess the number of refits. A single fitted curve gives
``not_evaluated``. For multiple fitted curves, a parameter with no usable
comparisons warns, as does a fit with no recorded LOO omissions.

The ``parameters`` table shows the full-fit and LOO estimates, usable refit
count, maximum fold change, omitted trace, concentration, cycle, Smax
group and verdict. In a tie, the first recorded maximum appears in the
summary. The ``omissions`` table lists every usable comparison and its flag.

For a single call, pass fold ratios to ``check_loo_influence()`` satisfying
``1 <= loo_influence_warn < loo_influence_fail``. To change the combined
verdict, see :ref:`surface-posterror-config`.

RSS profile diagnostics
-----------------------

Steady-state fits calculate their intervals during fitting. For kinetic
fits, call ``fitter.calculate_ci95()`` or the analyzer's
``calculate_asymmetric_error()``. Then inspect ``fitter.df_fit_ci95_details``.
The table has one row per profiled parameter, including each fitted Ktr
group and the derived second-arm Kd2 for a bivalent analyte. Shared
steady-state parameters appear once across response groups.

The columns ``95% CI lower`` and ``95% CI upper`` repeat the reported limits.
Check ``Lower status``, ``Upper status`` and the corresponding reason columns
to interpret a missing limit.

For independent two-site equilibrium fits, the two amplitudes in each
group are solved by bounded linear least squares at each trial Kd.
When both outer endpoints resolve, inspect ``95% CI regions`` for the
individual supported ranges. Values in a gap exceed the RSS cutoff.
Multiple disconnected ranges give a precision warning even when the
overall width is small. An existing failure still takes precedence.
A failed search for an inner crossing is recorded in ``Region error``.

* ``resolved`` means the profile crossed the RSS threshold.
* ``target_not_reached`` means the search reached the allowed range without
  a usable threshold crossing.
* ``fit_at_bound`` means the saved kinetic fit or a widened reference fit
  touched a bound that prevents profiling.
* ``nuisance_bound`` means a parameter being refitted reached a blocking bound.
* ``optimization_failed`` describes a failed refit or root search.
* ``invalid_reference`` indicates an unusable reference or threshold,
  including too few observations for residual degrees of freedom.
* ``discarded`` marks an earlier kinetic crossing invalidated by a bound
  on the other side. ``not_evaluated`` means the search stopped before
  reaching that side.

For example, a steady-state Kd can have a resolved lower limit and an
upper limit marked ``target_not_reached``. A bound that stops a kinetic
profile invalidates both limits for that attempt. A coarse trial can reach
a nuisance bound beyond an interior RSS crossing. In that case the search
subdivides the step and requires an unblocked refit on each side of the
crossing. A blocked trial can neither seed another refit nor serve as an
endpoint. A saved fit at an onset bound still blocks both limits.

A fitted starting occupancy of zero is allowed in the saved fit and every
profile refit. For heterogeneous ligands this applies independently to
both site populations. For 2:1, induced-fit and bivalent-analyte models,
the fraction dividing the occupied population between two bound forms
can reach either endpoint. One form is then empty. If total occupancy is
zero, the split has no physical interpretation.

Multistate profile refits vary the first population and the fraction of
the remaining capacity occupied by the second. This allows either form to
increase from zero without relying on an arbitrary starting split. The
two populations cannot exceed the total capacity. The original fit and
leave-one-out refits retain their existing parameterization.

The optimizer still constrains these fractions to [0, 1] and refits them at
each trial. Full initial occupancy, kinetic rates, affinities, onset times,
amplitudes and the heterogeneous ligand's overall site fraction retain
their bound checks. Post-fit QC still reports proximity to bounds.

``Bound factors`` lists the factors tried in order. Kinetic profiles start
with the fitted bounds (1) and can retry at 5, 50 and 1000 for nuisance
parameters. Every fitted onset keeps its original limits during reference
refits and profile searches, including the derived bivalent Kd2 profile
and the exported 1:1 Kd and off-rate interval helpers. New fits use ±0.25 s.
Previously saved fits retain the timing bounds used for those fits. The induced-fit signal ratio keeps its original lower and upper
bounds throughout all retries, including reference refits and rate profiles.
The ratio can still vary within those bounds when profiling a rate.
Steady-state profiles start at 5 and can expand response
amplitude bounds to 50 and 1000. Physical limits still apply. An empty
tuple means no attempt started. Status and reason describe the reported
endpoints after retries. The diagnostics are saved with the fit and do
not change its QC verdict.

.. _surface-rss-precision:

Checking RSS precision
~~~~~~~~~~~~~~~~~~~~~~

Call ``analysis.check_rss_precision()`` after fitting steady-state data or
after calculating kinetic intervals. This reads the existing profiles of
each active surface fit. It performs no refits and leaves both the fit
and its post-fit verdict unchanged.

.. code-block:: python

   results = analysis.check_rss_precision()
   for name, result in results.items():
       print(name, result["flag"], result["reasons"])
       print(result["parameters"])

When both limits are resolved and usable, the saved estimate must be
positive, finite and inside the interval. The check allows a relative
tolerance of 1e-6 at either endpoint. A parameter that fails this check
retains its reported width, even when the interval is narrow.

For estimates that meet these conditions, the width is the upper 95%
limit divided by the lower 95% limit. The default warning and failure
thresholds are inclusive.

.. rst-class:: surface-qc-rules

================  ==============  ======================  =================
Model             Pass            Warn                    Fail
================  ==============  ======================  =================
Plain 1:1         Below 5-fold    5 to below 20-fold      20-fold or more
All other models  Below 2.5-fold  2.5 to below 12.5-fold  12.5-fold or more
================  ==============  ======================  =================

Plain ``one_to_one`` includes joint, association-only, dissociation-only
and steady-state fits. Mass transport (``one_to_one_mtl``) and induced fit
(``one_to_one_if``) use the stricter limits along with all other models.
For example, an estimate of 4 nM with limits of 2 and 8 nM has a 4-fold
width. It passes for plain 1:1 and warns for mass transport. The interval
itself is unchanged.

**A single ``target_not_reached`` endpoint fails the parameter.** This
applies even when the other limit is resolved, discarded or unevaluated.
A ``nuisance_bound`` gives a warning unless an endpoint missed the target.
Numerical failures, invalid references, skipped profiles and unusable
limits also give ``warn``. If the fit has no recorded profiles, the check
returns ``warn`` with an empty parameter table. Width is missing when the
two limits cannot be used together.

For one-site steady-state fits, a small signal can cause the optimizer
to stop near its starting values. When the largest absolute retained
response across all groups is above zero and strictly below 0.0005
signal units, the solver scales all groups by the same factor to give
a peak magnitude of one. This preserves their relative weights and
leaves Kd in concentration units. The fitter restores amplitudes,
predictions and covariance to the original units. Checking a saved
profile never reruns the fit.

The primary and secondary roles follow the LOO check. Each steady-state
Kd is primary and fitted sigma is secondary. The bivalent second-arm
Kd2 is secondary because it has its own profile. Each Ktr group receives
a separate verdict. Site fraction and signal ratio are excluded.

A primary failure fails the overall check. Secondary failures contribute
at most a warning. The parameter table includes the fitted value, role,
limits, endpoint statuses, fold width, flag and reason.

For a single call, pass fold ratios to ``check_rss_precision()`` satisfying
``1 <= rss_width_warn < rss_width_fail`` for both model groups. These
cutoffs leave the missing-endpoint rules unchanged. To change the combined
verdict, see :ref:`surface-posterror-config`.

Other QC diagnostics
--------------------

* ``check_parameter_bounds()`` returns a parameter table and a ``pass``,
  ``warn`` or ``fail`` flag for kinetic fits by default. Use
  ``kind="steady_state"`` for steady-state fits. Code that previously
  tested for ``"error"`` should now test for ``"fail"`` for both fit types.
  This diagnostic remains available when post-fit QC is disabled.
* ``check_inter_step_correction()`` is a standalone diagnostic for a jump
  between the last association sample and first dissociation sample. Its
  default warning requires the absolute jump to exceed both 5% of the
  absolute association endpoint and three times the estimated local jump
  noise. Missing endpoints or missing noise for a jump above the relative
  cutoff give ``not_evaluated``. A jump within the relative cutoff passes.
  This diagnostic does not feed either classifier.
* Each classifier uses its current analyzer settings. Passing thresholds
  to a standalone check changes only that call's diagnostic.
