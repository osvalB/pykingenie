"""Keep uncertainty attempts separate from the evidence still used by QC."""

from copy import deepcopy

from .utils.quality_checks import _loo_applicable, _recorded_uncertainty


def loo_applicable(fit):
    """Return whether a leave-one-out refit can retain another observed curve."""
    return bool(fit.fit_params_kinetics is not None and _loo_applicable(fit))


def _usable(table):
    return table is not None and bool(table.notna().any(axis=None))


def _records(table):
    return table is not None and not table.empty


def calculate_attempt(fit, method, *, propagate=False, **options):
    """Keep prior estimates after failure, including the native model-specific outputs."""
    previous = fit._capture_fit_state()
    loo = method == "loo"
    if loo:
        for field in fit._loo_output_attributes:
            setattr(fit, field, None)
    else:
        fit.df_fit_ci95_details = fit.fit_params_kinetics_ci95 = None
    failure = {"status": "failed", "previous_evidence_retained": False}
    try:
        if loo:
            fit.calc_leave_one_out_errors()
            if _usable(fit.df_fit_loo):
                return {"status": "completed"}
            records = fit.df_fit_loo_details
            failure["reason"] = "No leave-one-out estimates or omission records were returned."
            if _records(records):
                counts = records["Status"].value_counts().to_dict()
                failure["omission_counts"] = counts
                failure["reason"] = (f"{counts.get('failed', 0)} of {len(records)} refits failed. "
                                     "No parameter has two usable leave-one-out estimates.")
                if not _usable(previous.get("df_fit_loo")):
                    # Coverage is evidence even when no parameter has enough refits.
                    return failure
                failure["retry_omissions"] = records
            elif not _usable(previous.get("df_fit_loo")) and not _records(previous.get("df_fit_loo_details")):
                # A single-curve legacy calculation produces empty diagnostic tables.
                return failure
        else:
            fit.calculate_ci95(**options)
            table = fit.df_fit_ci95_details
            if _records(table):
                if table[["Lower status", "Upper status"]].eq("resolved").all(axis=None):
                    return {"status": "completed"}
                return {"status": "incomplete", "reason": "Inspect individual RSS endpoint statuses."}
            failure["reason"] = "No RSS profile endpoints were returned."
    except Exception as exc:
        failure["reason"] = str(exc) or type(exc).__name__
        if propagate:
            # The legacy analyzer raises this after recording the attempt.
            failure["_exception"] = exc

    # A diagnostic may have saved a partial result before failing. Restore both
    # the live state and the matching configuration in the native archive.
    fit._restore_fit_state(previous)
    fit.save_fit_result()
    if loo:
        if _usable(previous.get("df_fit_loo")):
            failure["previous_evidence_retained"] = True
        elif _records(previous.get("df_fit_loo_details")):
            failure.update(previous_evidence_retained=True, retained_omissions_only=True)
    else:
        failure["previous_evidence_retained"] = _records(previous.get("df_fit_ci95_details"))
    return failure


def assess_uncertainty(single, name):
    """Evaluate one dataset. Failure of the classifier never discards evidence."""
    result = {"flag": "not_evaluated" if single.posterror_qc else "disabled", "reasons": [], "checks": {}}
    fit = single.fittings[name]
    try:
        if fit.fit_params_kinetics is not None:
            result["loo_applicable"] = loo_applicable(fit)
        result["has_results"] = any(_recorded_uncertainty(fit, result.get("loo_applicable", False)))
        if single.posterror_qc:
            verdict = single.classify_posterror_qc().get(name)
            if verdict:
                result.update(verdict)
            else:
                result["reasons"] = ["Uncertainty QC returned no assessment."]
    except Exception as exc:
        if single.posterror_qc:
            reason = str(exc) or type(exc).__name__
            result["reasons"] = [f"Uncertainty QC could not be evaluated ({reason})."]
    checks = result["checks"]
    result["methods"] = (["loo"] if any(k.startswith("loo_") for k in checks) else [])
    if "rss_precision" in checks:
        result["methods"].append("rss")
    return result


def record_attempt(submission, method, outcome, quality, config):
    """Save compact historical assessments, retaining detailed tables only for current evidence."""
    previous = submission.calculations.get(method, {})
    if outcome["status"] in ("skipped", "not_applicable"):
        return
    outcome["snapshot_id"] = len(submission.snapshots) + 1
    if outcome.get("previous_evidence_retained"):
        source = previous.get("retained_snapshot_id", previous.get("snapshot_id"))
        if source is not None:
            outcome["retained_snapshot_id"] = source
    assessment = {key: quality[key] for key in ("flag", "reasons", "methods")}
    assessment["checks"] = {key: check["flag"] for key, check in quality["checks"].items()}
    compact = {key: value for key, value in outcome.items() if key != "retry_omissions"}
    snapshot = {"method": method, **compact, "posterror": assessment, "qc_config": config}
    submission.snapshots.append(deepcopy(snapshot))
    submission.calculations[method] = deepcopy(outcome)
