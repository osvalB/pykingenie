"""Current QC may change independently of the original submission."""

import pytest
from pykingenie import KineticsAnalyzer
from .test_surface_submissions import panel


@pytest.mark.parametrize("missing", [False, True])
def test_classifier_failure_is_not_a_quality_warning(panel, monkeypatch, missing):
    classify = KineticsAnalyzer.classify_kinetics_fits

    def unavailable(self, *, fitting_names=None):
        if "A" in fitting_names:
            if missing:
                return {}
            raise RuntimeError("missing details")
        return classify(self, fitting_names=fitting_names)

    with monkeypatch.context() as patch:
        patch.setattr(KineticsAnalyzer, "classify_kinetics_fits", unavailable)
        outcome = panel.submit_kinetics_fitting(return_report=True, force=True)["datasets"]
        saved = outcome["A"]
        assert saved["fit_status"] == "converged"
        assert saved["native_postfit"]["flag"] == "warn"
        assert saved["postfit"]["flag"] == "not_evaluated"
        assert ("bounds" if missing else "missing details") in saved["postfit"]["reasons"][0]
        assert outcome["A: control"]["postfit"]["flag"] != "not_evaluated"
        assert panel.get_surface_qc(stage="postfit")["A"]["postfit"] == saved["postfit"]
    panel.set_postfit_qc(False)
    row = panel.get_surface_qc()["A"]
    assert row["postfit"]["flag"] == "disabled" and row["submission"] == saved
    assert row["submission"]["qc_config"]["postfit"]["enabled"]


def test_prefit_errors_are_strict_on_submit_and_local_on_read(panel, monkeypatch):
    panel.submit_kinetics_fitting(force=True)
    previous = panel.get_surface_submissions()
    native = KineticsAnalyzer.classify_fittings

    def check(self, **kwargs):
        if "A" in self.fittings:
            raise RuntimeError("eligibility unavailable")
        return native(self, **kwargs)

    monkeypatch.setattr(KineticsAnalyzer, "classify_fittings", check)
    with pytest.raises(ValueError, match="A:.*eligibility unavailable"):
        panel.submit_kinetics_fitting()
    reports = panel.get_surface_qc()
    assert reports["A"]["prefit"]["flag"] == "not_evaluated"
    assert "flags" in reports["A: control"]["prefit"]
    assert previous == panel.get_surface_submissions()


def test_defaults_thresholds_and_submission_are_detached(panel):
    before = panel.surface_qc_config()
    panel.submit_kinetics_fitting(force=True)
    panel.set_posterror_qc(rss_width_warn=1.1, rss_width_fail=2)
    report = panel.get_surface_qc(diagnostics=True)["A"]
    previous = report["submission"]["qc_config"]["posterror"]
    assert previous["rss_width_limits"] == before["posterror"]["rss_width_limits"]
    assert previous["rss_width_limits"] != panel.surface_qc_config()["posterror"]["rss_width_limits"]
    assert "nrmse" in report["postfit"] and "bounds" in report["postfit"]
    previous.clear()
    assert panel.get_surface_submissions()["A"]["qc_config"]["posterror"]


def test_missing_and_blocked_fits_explain_unavailable_assessments(panel):
    before = panel.get_surface_qc()["A"]
    for stage in ("postfit", "posterror"):
        assert before[stage]["flag"] == "not_evaluated"
        assert before[stage]["reasons"] == ["No current kinetics fit."]
    panel.set_prefit_qc(association_min_points=10000)
    with pytest.warns(UserWarning, match="skipped"):
        blocked = panel.submit_kinetics_fitting(return_report=True)["datasets"]["A"]
    assert blocked["fit_status"] == "blocked"
    assert blocked["postfit"]["reasons"] == blocked["reasons"]
    assert panel.get_surface_qc()["A"]["posterror"]["reasons"] == blocked["reasons"]


@pytest.mark.parametrize("kind", ["steady_state", "kinetics"])
def test_force_preserves_unavailable_preview_and_successful_fit(panel, monkeypatch, kind):
    def unavailable(*args, **kwargs):
        raise ValueError("invalid diagnostic")

    monkeypatch.setattr(KineticsAnalyzer, "classify_fittings", unavailable)
    submit = panel.submit_kinetics_fitting if kind == "kinetics" else panel.submit_steady_state_fitting
    for report in (False, True):
        submit(force=True, return_report=report)
        row = panel.get_surface_submissions(kind)["A"]
        assert row["fit_status"] == "converged"
        assert row["prefit"]["flag"] == "not_evaluated"
        assert "invalid diagnostic" in row["prefit"]["reasons"][0]


def test_prefit_only_and_disabled_queries(panel):
    panel.set_prefit_qc(False)
    panel.set_postfit_qc(False)
    panel.submit_kinetics_fitting()
    row = panel.get_surface_qc(stage="prefit")["A"]
    assert "postfit" not in row and row["prefit"]["flag"] == "disabled"
    assert panel.get_surface_qc(stage="postfit")["A"]["postfit"]["flag"] == "disabled"
    with pytest.raises(ValueError, match="Unknown QC stage"):
        panel.get_surface_qc(stage="other")


def test_stale_fit_only_prevents_its_own_assessments(panel):
    panel.submit_kinetics_fitting(force=True)
    panel.fittings["A"].assoc_lst[0][0] += 1
    rows = panel.get_surface_qc()
    for stage in ("postfit", "posterror"):
        assert rows["A"][stage]["flag"] == "not_evaluated"
        assert "changed" in rows["A"][stage]["reasons"][0]
    assert rows["A: control"]["postfit"]["flag"] == "pass"
    assert rows["A"]["submission"]["postfit"]["flag"] == "pass"
