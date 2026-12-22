"""Surface batch outcomes are separate from the archive of successful models."""

from copy import copy, deepcopy
from dataclasses import dataclass
from uuid import uuid4

from .fitter_surface import KineticsFitter
from .utils.observations import observed_mask


@dataclass
class Submission:
    key: str | None
    report: dict
    # Native archives replace their entries on save. Pin the exact entry so
    # restoring an older configuration at the same model key cannot change it.
    state: dict | None


def _exclusions(fit, region):
    """Report which traces supplied observations, independently of QC flags."""
    for i, (time, signal) in enumerate(zip(fit.time_assoc_lst, fit.assoc_lst, strict=True)):
        if region == "steady_state":
            if i + 1 in fit.steady_state_excluded:
                yield i + 1, "Association did not reach equilibrium"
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


class SurfaceResults:
    """Access to the latest submission of each family on each generated fitter."""

    def _surface_selection(self, datasets):
        names = list(self.fittings_names)
        if datasets is not None:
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

    def _record_batch(self, view, kind, model, options, force, preview, blocked, failures, notes):
        reports = {}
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
            excluded = list(_exclusions(fit, options.get("fitting_region", kind))) if key else []
            selected = len(fit.lig_conc_lst)
            eligibility = preview.get(name, {})
            report = {
                "kind": kind, "model": model, "settings": settings, "force": force,
                "fit_key": key, "fit_status": status, "reasons": reasons + notes.get(name, []),
                "warnings": list(notes.get(name, [])),
                "prefit": {k: deepcopy(v) for k, v in eligibility.items() if k in
                           ("flags", "reasons", "excluded_curves")},
                "selected_curves": selected, "fitted_curves": selected - len(excluded) if key else None,
                "excluded_curves": [i for i, reason in excluded],
                "exclusion_details": [{"trace": i, "reason": reason} for i, reason in excluded],
                "postfit": deepcopy(self.postfit_qc_results.get(name)),
            }
            vars(fit).setdefault("_surface_submissions", {})[kind] = Submission(key, report, fit.fit_results.get(key))
            reports[name] = deepcopy(report)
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
                if saved.report["postfit"]:
                    view._postfit_qc_results[name] = deepcopy(saved.report["postfit"])
            else:
                fit.clear_fittings()
            view.fittings[name] = fit
        view.fittings_names = list(view.fittings)
        return view
