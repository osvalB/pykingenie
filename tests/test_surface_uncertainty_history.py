"""Retries retain evidence and identify the exact assessment which produced it."""

from unittest.mock import patch

import pandas as pd
import pytest

import pykingenie.fitter_surface as surface
from pykingenie import KineticsAnalyzer, loo_applicable
from .test_active_kinetic_table import sample
from .test_steady_state_identifiability import series


@pytest.fixture
def fitted():
    analyzer = KineticsAnalyzer()
    analyzer.add_fitting(sample(), "A")
    analyzer.submit_kinetics_fitting(fitting_region="association", shared_smax=True, force=True)
    assert loo_applicable(analyzer.fittings["A"])
    return analyzer


@pytest.mark.parametrize("method", ["loo", "rss"])
@pytest.mark.parametrize("raises", [False, True])
def test_failed_retry_retains_model_and_first_snapshot(fitted, method, raises):
    fit = fitted.fittings["A"]
    first = fitted.calculate_surface_uncertainty(method)["datasets"]["A"]
    assert first["snapshot_id"] == 1 and first["status"] in ("completed", "incomplete")
    original = fitted.get_surface_uncertainty(method)["A"]
    table = "omissions" if method == "loo" else "intervals"
    function = "calc_leave_one_out_errors" if method == "loo" else "calculate_ci95"
    fitted.set_posterror_qc(loo_cv_warn=1, loo_cv_fail=2)

    def broken(**kwargs):
        fit.save_fit_result()
        if raises:
            raise RuntimeError("calculation stopped")

    with patch.object(fit, function, broken):
        for number in (2, 3):
            row = fitted.calculate_surface_uncertainty(method)["datasets"]["A"]
            assert row["status"] == "failed" and row["previous_evidence_retained"]
            assert row["retained_snapshot_id"] == 1 and row["snapshot_id"] == number
            assert method in row["posterror"]["methods"]
    fit.restore_fit_result(fit.active_fit_result, shared_smax=True)
    saved = fitted.get_surface_uncertainty(method)["A"]
    pd.testing.assert_frame_equal(saved[table], original[table])
    assert saved["snapshots"][0] == original["snapshots"][0]
    assert saved["snapshots"][-1]["qc_config"]["settings"]["loo_cv_fail"] == 2
    assert len(fitted.get_surface_qc()["A"]["posterror"]["snapshots"]) == 3


def test_coverage_only_and_retry_diagnostics(fitted):
    fit = fitted.fittings["A"]
    with patch.object(surface, "fit_one_site_association", side_effect=RuntimeError("refit failed")):
        row = fitted.calculate_surface_uncertainty("loo")["datasets"]["A"]
    assert row["status"] == "failed" and row["omission_counts"]["failed"] == 4
    for error in (None, ValueError("no solver")):
        with patch.object(fit, "calc_leave_one_out_errors", return_value=None, side_effect=error):
            row = fitted.calculate_surface_uncertainty("loo")["datasets"]["A"]
        assert row["retained_omissions_only"] and row["retained_snapshot_id"] == 1
        assert row["posterror"]["flag"] == "fail"
    assert fitted.calculate_surface_uncertainty("loo")["datasets"]["A"]["status"] == "completed"
    with patch.object(surface, "fit_one_site_association", side_effect=RuntimeError("refit failed")):
        assert fitted.calculate_leave_one_out_errors() == ([], [fit])
    saved = fitted.get_surface_uncertainty("loo")["A"]
    assert saved["calculation"]["retained_snapshot_id"] == 4
    assert saved["calculation"]["retry_omissions"].Status.eq("failed").all()
    assert saved["omissions"].Status.eq("success").all()
    assert "retry_omissions" not in saved["snapshots"][-1]


def test_methods_and_families_have_separate_history(fitted):
    fitted.calculate_surface_uncertainty("loo")
    fitted.submit_steady_state_fitting(force=True)
    steady = fitted.get_surface_uncertainty("rss", kind="steady_state")["A"]
    assert steady["calculation"] == {"status": "recorded_during_fit", "snapshot_id": 1}
    assert fitted.calculate_surface_uncertainty("rss")["datasets"]["A"]["snapshot_id"] == 2
    assert fitted.get_surface_qc()["A"]["posterror"]["methods"] == ["loo", "rss"]
    fitted.submit_kinetics_fitting(force=True)
    assert not fitted.get_surface_uncertainty("loo")
    assert fitted.get_surface_uncertainty("rss", kind="steady_state")["A"]["snapshots"] == steady["snapshots"]


def test_classifier_error_is_local_and_does_not_discard_estimates(fitted, monkeypatch):
    fitted.add_fitting(sample(), "B")
    fitted.submit_kinetics_fitting(datasets=["B"], force=True)
    original = KineticsAnalyzer.classify_posterror_qc

    def partial(view):
        if "A" in view.fittings:
            raise ValueError("missing classifier data")
        return original(view)
    monkeypatch.setattr(KineticsAnalyzer, "classify_posterror_qc", partial)
    results = fitted.calculate_surface_uncertainty("loo")["datasets"]
    assert results["A"]["status"] == results["B"]["status"] == "completed"
    assert results["A"]["posterror"]["flag"] == "not_evaluated"
    assert "missing classifier data" in results["A"]["posterror"]["reasons"][0]
    assert results["B"]["posterror"]["methods"] == ["loo"]
    assert len(fitted.get_surface_uncertainty("loo")) == 2


def test_single_curve_and_skips_have_no_snapshot():
    analyzer, fit = series([.1])
    assert analyzer.calculate_surface_uncertainty("loo")["datasets"]["sample"]["status"] == "skipped"
    analyzer.submit_kinetics_fitting(force=True)
    assert not loo_applicable(fit)
    assert analyzer.calculate_surface_uncertainty("loo")["datasets"]["sample"]["status"] == "not_applicable"
    assert not analyzer.get_surface_uncertainty("loo")
    assert analyzer.calculate_surface_uncertainty("rss")["datasets"]["sample"]["snapshot_id"] == 1


def test_legacy_rss_exception_records_retry_and_refreshes_table(fitted):
    fitted.calculate_surface_uncertainty("rss")
    fitted.get_fitting_results()
    fit = fitted.fittings["A"]
    with patch.object(fit, "calculate_ci95", side_effect=ValueError("profile failed")):
        with patch.object(fitted, "_refresh_kinetic_table", wraps=fitted._refresh_kinetic_table) as refresh:
            with pytest.raises(ValueError, match="profile failed"):
                fitted.calculate_asymmetric_error()
        refresh.assert_called_once()
    row = fitted.get_surface_uncertainty("rss")["A"]
    failed = row["snapshots"][-1]
    assert failed["status"] == "failed" and failed["retained_snapshot_id"] == 1
    assert failed["reason"] == "profile failed" and "_exception" not in failed
    assert not row["intervals"].empty


def test_absent_uncertainty_assessment_is_explained(fitted, monkeypatch):
    monkeypatch.setattr(KineticsAnalyzer, "classify_posterror_qc", lambda self: {})
    record = fitted.calculate_surface_uncertainty("loo")["datasets"]["A"]
    assert record["status"] == "completed"
    assert record["posterror"]["flag"] == "not_evaluated"
    assert record["posterror"]["reasons"] == ["Uncertainty QC returned no assessment."]
