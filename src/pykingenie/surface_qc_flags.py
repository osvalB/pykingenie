"""Tabular views of the current surface QC decisions."""

import pandas as pd

from .utils.quality_checks import _combined_flag


_CURVE_CHECKS = {
    "kinetics_points": "kinetics points flag",
    "steady_state_points": "steady_state points flag",
    "equilibrium": "Equilibrium flag",
    "fast_association": "Fast association flag",
    "fast_decay": "Decay flag",
    "rising_dissociation": "Rising dissociation flag",
    "below_baseline": "Below-baseline flag",
    "weak_association": "Weak association flag",
}
_DETAIL_COLUMNS = ["SampleID", "stage", "check", "level", "item", "flag", "phase", "trace", "role"]
_STAGES = ["prefit_kinetics", "prefit_steady_state", "postfit_qc", "posterror_qc"]


def _summary(name, report, kind):
    pre = report.get("prefit", {})
    row = {"SampleID": name, "fit_status": report["fit_status"]}
    for family in ("kinetics", "steady_state"):
        decision = pre.get("flag", "not_evaluated")
        if "flags" in pre:
            decision = "possible" if family + "_possible" in pre["flags"] else "blocked"
        row["prefit_" + family] = decision
    row.update(("prefit_" + key, flag) for key, flag in pre.get("checks", {}).items())

    if report["fit_status"] == "converged":
        post = report["postfit"]
        row["postfit_qc"] = post["flag"]
        row.update(("postfit_" + key, flag) for key, flag in post.get("checks", {}).items())
        error = report["posterror"]
        if error.get("has_results") or error.get("calculations"):
            row["posterror_qc"] = error["flag"]
            for key, check in error["checks"].items():
                row["posterror_" + key] = check["flag"]

    # Only stage verdicts vote. An individual failure may have been discounted
    # by a curve fraction threshold, a model exception or a parameter's role.
    eligibility = row["prefit_" + kind]
    prefit = {"possible": "pass", "blocked": "fail"}.get(eligibility, eligibility)
    votes = {prefit, row.get("postfit_qc"), row.get("posterror_qc")}
    row["overall_qc"] = next(f for f in ("fail", "warn", "not_evaluated", "pass", "disabled") if f in votes)
    return row


def _individual_flags(name, report):
    def detail(stage, check, level, item, flag, *, phase=None, trace=None, role=None):
        if level in ("curve", "phase"):
            trace = item
        return name, stage, check, level, item, flag, phase, trace, role

    pre = report.get("prefit", {})
    if "curves" in pre:
        curves = pre["curves"]
        for check, column in _CURVE_CHECKS.items():
            if column in curves:
                for curve, flag in zip(curves["Curve"], curves[column]):
                    yield detail("prefit", check, "curve", curve, flag)
        groups = pre["saturation"]
        for group, flag in zip(groups["Smax group"], groups["Flag"]):
            yield detail("prefit", "saturation", "smax_group", group, flag)
        for group in pre["dose_order_inversion"]["groups"]:
            yield detail("prefit", "dose_order_inversion", "smax_group", group["smax_id"], group["flag"])

    if report["fit_status"] != "converged":
        return
    post = report["postfit"]
    bounds = post.get("bounds", {}).get("parameters")
    if bounds is not None and "Flag" in bounds:
        for parameter, flag in zip(bounds["Parameter"], bounds["Flag"]):
            yield detail("postfit", "bounds", "parameter", parameter, flag)
    checks = post.get("checks", {})
    if "signal_ratio" in checks:
        yield detail("postfit", "signal_ratio", "parameter", "Signal ratio (AL/ALint)", checks["signal_ratio"])
    if "dissociation_fraction" in checks:
        curves = post["dissociation"]["curves"]
        fields = curves[["Curve", "Dissociated fraction", "Above threshold"]]
        for curve, fraction, above in fields.itertuples(index=False):
            flag = "not_evaluated" if pd.isna(fraction) else "pass" if above else "warn"
            yield detail("postfit", "dissociation_fraction", "curve", curve, flag)

    errors = post.get("nrmse", {})
    if "traces" in errors:
        for curve, phases in errors["traces"].groupby("Trace", sort=False):
            flag = _combined_flag(phases["Flag"])
            yield detail("postfit", "nrmse", "curve", curve, flag)
            for phase, flag in zip(phases["Phase"], phases["Flag"]):
                yield detail("postfit", "nrmse", "phase", curve, flag, phase=phase)
    if "groups" in errors:
        groups = errors["groups"]
        for group, flag in zip(groups["Smax_ID"], groups["Flag"]):
            yield detail("postfit", "nrmse", "smax_group", group, flag)

    error = report["posterror"]
    for check, result in error.get("checks", {}).items():
        for param in result["parameters"].itertuples(index=False):
            yield detail("posterror", check, "parameter", param.Parameter, param.Flag, role=param.Role)
        if check == "loo_influence":
            for omission in result["omissions"].itertuples(index=False):
                yield detail("posterror", check, "omission", omission.Parameter, omission.Flag,
                             trace=omission.Trace, role=omission.Role)
    if "parameters" in error:
        for param in error["parameters"].itertuples(index=False):
            yield detail("posterror", "combined", "parameter", param.Parameter, param.Flag, role=param.Role)


def qc_flag_tables(reports, kind, return_details):
    """Leave unrun checks missing and keep columns stable across sample order."""
    rows, details = [], []
    for name, report in reports:
        rows.append(_summary(name, report, kind))
        if return_details:
            details.extend(_individual_flags(name, report))
    columns = ["SampleID", "fit_status", "overall_qc"]
    present = {key for row in rows for key in row}
    columns.extend(key for key in _STAGES if key in present)
    checks = present.difference(columns)
    for stage in ("prefit", "postfit", "posterror"):
        columns.extend(sorted(key for key in checks if key.startswith(stage + "_")))
    summary = pd.DataFrame(rows, columns=columns, dtype="string")
    if not return_details:
        return summary
    individual = pd.DataFrame(details, columns=_DETAIL_COLUMNS)
    individual = individual.astype({key: "string" for key in _DETAIL_COLUMNS if key not in ("trace", "item")})
    individual["trace"] = individual["trace"].astype("Int64")
    return summary, individual
