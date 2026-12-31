"""Surface batch outcomes are separate from the archive of successful models."""

from copy import copy, deepcopy
from dataclasses import asdict, dataclass, field
from uuid import uuid4

from .fitter_surface import KineticsFitter
from .qc import PreFitQCConfig, PostFitQCConfig, PostErrorQCConfig
from .utils.observations import observed_mask
from .surface_uncertainty import assess_uncertainty, calculate_attempt, loo_applicable, record_attempt
from .surface_qc_flags import qc_flag_tables


@dataclass
class Submission:
    key: str | None
    report: dict
    # Native archives replace their entries on save. Pin the exact entry so
    # restoring an older configuration at the same model key cannot change it.
    state: dict | None
    calculations: dict = field(default_factory=dict)
    snapshots: list = field(default_factory=list)

    def is_active(self, fit):
        """A restored model key alone does not identify a submission."""
        return (self.state is not None and self.key == fit.active_fit_result
                and self.state["_submission_id"] == getattr(fit, "_submission_id", None))


def _exclusions(fit, region, eligibility):
    """Report which traces supplied observations, independently of QC flags."""
    for i, (time, signal) in enumerate(zip(fit.time_assoc_lst, fit.assoc_lst, strict=True)):
        if region == "steady_state":
            if i + 1 in fit.steady_state_excluded:
                flag = eligibility["curves"]["Equilibrium flag"].iloc[i]
                reason = ("Equilibrium could not be evaluated" if flag == "not_evaluated"
                          else "Association did not reach equilibrium")
                yield i + 1, reason
            elif not observed_mask(time, signal).any():
                yield i + 1, "No finite association observations"
        elif region == "dissociation":
            if i in fit.dissociation_fit_indices:
                continue
            time, signal = fit.time_disso_lst_subset[i], fit.disso_lst_subset[i]
            if observed_mask(time, signal, fit.trim_time).any():
                yield i + 1, "All retained dissociation responses are zero"
            elif observed_mask(time, signal).any():
                yield i + 1, "No finite dissociation observations remain after trimming"
            else:
                yield i + 1, "No finite dissociation observations in the fit window"
        elif not observed_mask(time, signal, fit.trim_time).any():
            if region == "association":
                if observed_mask(time, signal).any():
                    yield i + 1, "No finite association observations remain after trimming"
                else:
                    yield i + 1, "No finite association observations in the fit window"
            elif not observed_mask(fit.time_disso_lst[i], fit.disso_lst[i], fit.trim_time).any():
                yield i + 1, "No finite observations in either phase of the fit window"


def _unavailable(config, reason=None):
    if config is False:
        return {"flag": "disabled", "reasons": []}
    return {"flag": "not_evaluated", "reasons": [reason or "No assessment available."]}


def _assess(name, label, check, *, missing=None, **options):
    """One failed diagnostic must not prevent other assessments."""
    try:
        result = check(**options).get(name)
    except Exception as exc:
        return _unavailable(True, f"{label} could not be evaluated ({str(exc) or type(exc).__name__}).")
    return result if result is not None else _unavailable(True, missing or f"{label} is unavailable.")


def _settings(analysis, stage):
    config = getattr(analysis, f"{stage}_qc")
    if config is False:
        return {"enabled": False, "settings": None}
    result = {"enabled": True, "settings": asdict(config)}
    if stage == "posterror":
        result["rss_width_limits"] = {
            model: dict(zip(("warn", "fail"), config.rss_width_limits(one_to_one=plain)))
            for model, plain in (("plain_one_to_one", True), ("other", False))
        }
    return result


class SurfaceResults:
    """Access to the latest submission of each family on each generated fitter."""

    def _surface_selection(self, datasets):
        if datasets is None:
            names = list(self.fittings_names)
        else:
            if isinstance(datasets, str):
                datasets = [datasets]
            names = list(dict.fromkeys(datasets))
            if not names:
                raise ValueError("Select at least one dataset.")
            unknown = set(names).difference(self.fittings)
            if unknown:
                raise ValueError(f"Unknown datasets: {', '.join(sorted(unknown))}")
        # Internal views do not register as additional owners of experiments.
        view = copy(self)
        view.fittings_names = names
        view.fittings = {name: self.fittings[name] for name in names}
        return view

    def _record_batch(self, view, kind, model, options, force, preview, blocked, failures, notes, assessments):
        reports = {}
        config = {stage: _settings(self, stage) for stage in ("prefit", "postfit", "posterror")}
        for name, fit in view.fittings.items():
            if not isinstance(fit, KineticsFitter):
                continue
            if name in failures:
                status, reasons = "failed", [failures[name]]
            elif name in blocked:
                status, reasons = "blocked", [blocked[name]]
            else:
                status, reasons = "converged", []
            # Custom fitting backends may complete without creating a native archive.
            key = fit.active_fit_result if status == "converged" else None
            if key is not None:
                fit._submission_id = uuid4().hex
                fit.save_fit_result()
            settings = deepcopy(options)
            if kind == "kinetics":
                settings["trim_time"] = fit.trim_time
            eligibility = preview.get(name, {})
            excluded = list(_exclusions(fit, options.get("fitting_region", kind), eligibility)) if key else []
            selected = len(fit.lig_conc_lst)
            unavailable = _unavailable(self.postfit_qc, reasons[0] if reasons else "No current fit.")
            report = {
                "kind": kind, "model": model, "settings": settings, "force": force,
                "fit_key": key, "fit_status": status, "reasons": reasons + notes.get(name, []),
                "warnings": list(notes.get(name, [])),
                "prefit": {k: deepcopy(v) for k, v in eligibility.items() if k in
                           ("flag", "flags", "reasons", "excluded_curves", "dose_order_inversion")},
                "selected_curves": selected, "fitted_curves": selected - len(excluded) if key else None,
                "excluded_curves": [i for i, reason in excluded],
                "exclusion_details": [{"trace": i, "reason": reason} for i, reason in excluded],
                "qc_config": config,
                "native_postfit": deepcopy(self.postfit_qc_results.get(name)),
                "postfit": deepcopy(assessments.get(name) or unavailable),
            }
            submission = Submission(key, report, fit.fit_results.get(key))
            vars(fit).setdefault("_surface_submissions", {})[kind] = submission
            reports[name] = deepcopy(report)
            if kind == "steady_state" and key and getattr(fit, "df_fit_ci95_details", None) is not None:
                quality = assess_uncertainty(self._surface_selection([name]), name)
                record_attempt(submission, "rss", {"status": "recorded_during_fit"}, quality, config["posterror"])
                reports[name]["posterror"] = quality
        return {"datasets": reports, "warnings": self._refresh_after_batch()}

    def get_surface_submissions(self, kind="kinetics", *, datasets=None):
        """Return detached latest submission records, including failures and skips."""
        if kind not in ("kinetics", "steady_state"):
            raise ValueError("Expected kinetics or steady_state.")
        results = {}
        for name, fit in self._surface_selection(datasets).fittings.items():
            saved = getattr(fit, "_surface_submissions", {}).get(kind)
            if saved is not None:
                results[name] = deepcopy(saved.report)
        return results

    def surface_results(self, kind="kinetics", *, datasets=None, fitted_only=True):
        """Return a detached fitter view without switching the active family.

        Use the returned analyzer for plots, parameters, correlations or exports.
        Set fitted_only=False to include raw traces without obsolete predictions.
        """
        if kind not in ("kinetics", "steady_state"):
            raise ValueError("Expected kinetics or steady_state.")
        # Return a results-only analyzer. An experiment registry or combined
        # sample table shared with the parent would let edits leak back.
        view = type(self)(prefit_qc=self.prefit_qc, postfit_qc=self.postfit_qc,
                          posterror_qc=self.posterror_qc)
        for name in self._surface_selection(datasets).fittings_names:
            original = self.fittings[name]
            if not isinstance(original, KineticsFitter):
                continue
            saved = getattr(original, "_surface_submissions", {}).get(kind)
            if (saved is None or saved.key is None) and fitted_only:
                continue
            fit = deepcopy(original)
            fit.active_fit_result = None
            if saved is not None and saved.key is not None:
                try:
                    fit._activate_snapshot(saved.key, saved.state, replace=True)
                except (ValueError, KeyError) as exc:
                    raise ValueError(f"{name}: {exc}") from exc
                if saved.report["native_postfit"]:
                    view._postfit_qc_results[name] = deepcopy(saved.report["native_postfit"])
            else:
                fit.clear_fittings()
            view.fittings[name] = fit
        view.fittings_names = list(view.fittings)
        return view

    def surface_qc_config(self):
        """Read current settings, defaults and resolved model-specific RSS limits."""
        return {
            stage: dict(_settings(self, stage), defaults=asdict(cls()))
            for stage, cls in (("prefit", PreFitQCConfig), ("postfit", PostFitQCConfig),
                               ("posterror", PostErrorQCConfig))
        }

    def _preview_surface(self, steady_state_model="one_to_one", fit_sigma=False, *, strict=True):
        results = {}
        for name in self.fittings_names:
            single = self._surface_selection([name])
            if self.prefit_qc is False:
                results[name] = _unavailable(False)
                continue
            try:
                results.update(single.classify_fittings(steady_state_model=steady_state_model, fit_sigma=fit_sigma))
            except Exception as exc:
                reason = f"Pre-fit QC could not be evaluated ({str(exc) or type(exc).__name__})."
                if strict:
                    raise ValueError(f"{name}: {reason}") from exc
                results[name] = _unavailable(True, reason)
        return results

    def _current_postfit(self, name, kind, diagnostics):
        if self.postfit_qc is False:
            return _unavailable(False)
        kinetic = kind == "kinetics"
        classify = self.classify_kinetics_fits if kinetic else self.classify_steady_state_fits
        label = "kinetic" if kinetic else "steady-state"
        options = {"diagnostics": True} if diagnostics else {}
        verdict = _assess(name, "Post-fit QC", classify, fitting_names=[name],
                          missing=f"Post-fit QC could not be evaluated (missing {label} bounds).", **options)
        # Preserve independent diagnostics if combining them failed.
        if diagnostics and "checks" not in verdict:
            rmse = self.check_kinetics_fit_rmse if kinetic else self.check_steady_state_fit_rmse
            verdict["bounds"] = _assess(name, "Parameter bounds", self.check_parameter_bounds, kind=kind)
            verdict["nrmse"] = _assess(name, "nRMSE", rmse)
            if kinetic:
                verdict["dissociation"] = _assess(name, "Dissociation fraction", self.check_dissociation_fraction)
        return verdict

    def get_surface_qc(self, kind="kinetics", *, datasets=None, stage="all", diagnostics=False,
                       steady_state_model="one_to_one", fit_sigma=False):
        """Reassess existing data by dataset without altering saved submission verdicts.

        Stages are prefit, postfit, posterror and all. An unavailable check
        carries a reason. Request diagnostics for the individual post-fit checks.
        """
        if stage not in ("all", "prefit", "postfit", "posterror"):
            raise ValueError(f"Unknown QC stage {stage!r}.")
        selected = self._surface_selection(datasets)
        submissions = selected.get_surface_submissions(kind)
        prefit = {}
        if stage in ("prefit", "all"):
            prefit = selected._preview_surface(steady_state_model, fit_sigma, strict=False)
        reports = {}
        for name in selected.fittings_names:
            submission = submissions.get(name)
            row = {"submission": submission, "fit_status": submission["fit_status"] if submission else "not_submitted"}
            reports[name] = row
            if name in prefit:
                row["prefit"] = prefit[name]
            if stage == "prefit":
                continue
            available = submission and submission["fit_key"]
            reason = (submission["reasons"][0] if submission and submission["reasons"]
                      else f"No current {kind} fit.")
            if available:
                try:
                    single = self.surface_results(kind, datasets=[name])
                except ValueError as exc:
                    available, reason = False, str(exc)
            if stage in ("postfit", "all"):
                row["postfit"] = (single._current_postfit(name, kind, diagnostics)
                                  if available else _unavailable(self.postfit_qc, reason))
            if stage in ("posterror", "all"):
                quality = assess_uncertainty(single, name) if available else _unavailable(self.posterror_qc, reason)
                if available:
                    saved = single.fittings[name]._surface_submissions[kind]
                    quality.update(calculations=saved.calculations, snapshots=saved.snapshots)
                row["posterror"] = quality
        return reports

    def get_surface_qc_flags(self, kind="kinetics", *, datasets=None, return_details=False):
        """Summarize current surface QC in one row per SampleID.

        Parameters
        ----------
        kind : {"kinetics", "steady_state"}, optional
            Fit family for post-fit, post-error and overall QC. Both pre-fit
            decisions are shown. Steady-state eligibility uses each sample's
            submitted model, defaulting to one-to-one before submission.
        datasets : str or sequence of str, optional
            Fitting names in the desired order. Defaults to all surface samples.
        return_details : bool, optional
            Also return individual curve, phase, group and parameter flags.

        Returns
        -------
        pandas.DataFrame or tuple of pandas.DataFrame
            Summary, or (summary, details). Unreached checks are missing.
            Only applicable stage verdicts contribute to overall_qc. Blocked
            counts as fail and possible as pass for the requested family.
            Priority is fail, warn, not_evaluated, pass, then disabled.
            This read never runs a fit or calculates uncertainty.
        """
        if kind not in ("kinetics", "steady_state"):
            raise ValueError("Expected kinetics or steady_state.")
        selected = self._surface_selection(datasets)
        return qc_flag_tables(selected._surface_flag_reports(kind), kind, return_details)

    def _surface_flag_reports(self, kind):
        """Read one sample at a time so each can use its own steady-state model."""
        for name, fit in self.fittings.items():
            if not isinstance(fit, KineticsFitter):
                continue
            single = self._surface_selection([name])
            saved = getattr(fit, "_surface_submissions", {}).get("steady_state")
            model, sigma = "one_to_one", False
            if saved is not None:
                model = saved.report["model"]
                sigma = saved.report["settings"].get("fit_sigma", False)
            elif fit.fit_params_ss is not None:
                active = getattr(fit, "fit_model", None)
                if active == "steady_state_two_site_heterogeneous_ligand":
                    model = "heterogeneous_ligand"
                elif active in ("steady_state_two_site", "steady_state_two_site_cooperative"):
                    model, sigma = "two_to_one", active == "steady_state_two_site_cooperative"
            report = single.get_surface_qc(kind, diagnostics=True, steady_state_model=model, fit_sigma=sigma)[name]
            # A fitter may already have been fitted before add_fitting(). Never
            # fall back to an older fit after a failed or blocked submission.
            params = fit.fit_params_kinetics if kind == "kinetics" else fit.fit_params_ss
            if report["submission"] is None and params is not None:
                report["fit_status"] = "converged"
                try:
                    single._validate_surface_result(name)
                except ValueError as exc:
                    report["postfit"] = _unavailable(self.postfit_qc, str(exc))
                else:
                    report["postfit"] = single._current_postfit(name, kind, diagnostics=True)
                    report["posterror"] = assess_uncertainty(single, name)
            yield name, report

    def _surface_attempt(self, name, fit, method, *, legacy=False, **options):
        submission = getattr(fit, "_surface_submissions", {}).get("kinetics")
        if not legacy:
            if not submission or not submission.key:
                return {"status": "skipped", "reason": "No current kinetic fit."}
            if not submission.is_active(fit):
                fit._activate_snapshot(submission.key, submission.state, replace=True)
        fit.validate_fit_result()
        outcome = None
        if method == "loo" and not legacy:
            try:
                if not loo_applicable(fit):
                    outcome = {"status": "not_applicable", "reason": "LOO needs two fitted curves. Use RSS."}
            except Exception as exc:
                reason = str(exc) or type(exc).__name__
                outcome = {"status": "skipped", "reason": f"LOO eligibility could not be evaluated ({reason})."}
        if outcome is None:
            outcome = calculate_attempt(fit, method, propagate=legacy and method == "rss", **options)
            fit.save_fit_result()
        error = outcome.pop("_exception", None)
        quality = assess_uncertainty(self._surface_selection([name]), name)
        if submission and submission.is_active(fit):
            submission.state = fit.fit_results[submission.key]
            record_attempt(submission, method, outcome, quality, _settings(self, "posterror"))
        if error is not None:
            raise error
        return {**outcome, "posterror": quality}

    def calculate_surface_uncertainty(self, method, *, datasets=None):
        """Calculate LOO or RSS on the latest submitted kinetic fit of each dataset.

        Return independent per-dataset outcomes and combined QC. Only this
        explicit calculation activates a saved kinetic fit. Call separately
        for each method, including after a failed or inapplicable LOO attempt.
        """
        if method not in ("loo", "rss"):
            raise ValueError("Expected loo or rss.")
        view = self._surface_selection(datasets)
        if not view.fittings:
            raise ValueError("No fitting datasets are available.")
        results = {}
        for name, fit in view.fittings.items():
            try:
                result = self._surface_attempt(name, fit, method)
            except Exception as exc:
                result = {"status": "failed", "reason": str(exc) or type(exc).__name__}
            result.setdefault("posterror", _unavailable(self.posterror_qc, result.get("reason")))
            results[name] = result
        return {"datasets": results, "warnings": self._refresh_after_batch()}

    def get_surface_uncertainty(self, method, *, kind="kinetics", datasets=None):
        """Read saved evidence and ordered method snapshots without running a solver."""
        if method not in ("loo", "rss") or (method == "loo" and kind != "kinetics"):
            raise ValueError("Expected kinetic loo, kinetic rss or steady_state rss.")
        records = {}
        for name, fit in self.surface_results(kind, datasets=datasets).fittings.items():
            submission = fit._surface_submissions[kind]
            attempt = submission.calculations.get(method)
            details = getattr(fit, "df_fit_loo_details" if method == "loo" else "df_fit_ci95_details", None)
            if not attempt and details is None:
                continue
            record = {"calculation": attempt, "snapshots": [s for s in submission.snapshots if s["method"] == method]}
            if method == "loo":
                record.update(summary=getattr(fit, "df_fit_loo", None), omissions=details)
            else:
                record["intervals"] = details
            records[name] = record
        return records
