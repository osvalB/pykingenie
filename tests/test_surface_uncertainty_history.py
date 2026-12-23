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


def test_native_restore_cannot_relabel_submitted_evidence(fitted):
    fit = fitted.fittings["A"]
    for shared in (False, True):
        fitted.submit_kinetics_fitting(fitting_region="association", shared_smax=shared, force=True)
    fitted.calculate_surface_uncertainty("loo")
    initial = fitted.get_surface_uncertainty("loo")["A"]
    fit.restore_fit_result(fit.active_fit_result, shared_smax=False)
    # A legacy calculation operates on the chosen historical configuration.
    fitted.calculate_leave_one_out_errors()
    saved = fitted.get_surface_uncertainty("loo")["A"]
    assert saved["snapshots"] == initial["snapshots"]
    pd.testing.assert_frame_equal(saved["summary"], initial["summary"])
    assert not fit.fit_settings["shared_smax"]
    # Explicit surface calculations must activate the submitted configuration.
    rss = fitted.calculate_surface_uncertainty("rss")["datasets"]["A"]
    assert fit.fit_settings["shared_smax"]
    assert rss["snapshot_id"] == 2 and rss["posterror"]["methods"] == ["loo", "rss"]
    pd.testing.assert_frame_equal(fitted.get_surface_uncertainty("loo")["A"]["summary"], initial["summary"])


def test_same_settings_direct_refit_cannot_replace_submitted_loo(fitted):
    fitted.calculate_surface_uncertainty("loo")
    original = fitted.get_surface_uncertainty("loo")["A"]
    fit = fitted.fittings["A"]
    fit.fit_one_site_association(shared_smax=True)
    assert getattr(fit, "df_fit_loo", None) is None
    second = fitted.calculate_surface_uncertainty("rss")["datasets"]["A"]
    assert second["posterror"]["methods"] == ["loo", "rss"]
    pd.testing.assert_frame_equal(fit.df_fit_loo, original["summary"])


def test_invalid_uncertainty_queries_and_empty_batch():
    analyzer = KineticsAnalyzer()
    with pytest.raises(ValueError, match="No fitting datasets"):
        analyzer.calculate_surface_uncertainty("rss")
    with pytest.raises(ValueError, match="loo or rss"):
        analyzer.calculate_surface_uncertainty("bad")
    with pytest.raises(ValueError, match="steady_state rss"):
        analyzer.get_surface_uncertainty("loo", kind="steady_state")


def test_stale_fit_and_eligibility_error_do_not_block_other_attempts(fitted, monkeypatch):
    fitted.add_fitting(sample(), "B")
    fitted.submit_kinetics_fitting(datasets=["B"], force=True)
    fit = fitted.fittings["A"]

    def unavailable():
        raise ValueError("missing eligibility data")

    monkeypatch.setattr(fit, "_loo_omissions", unavailable)
    results = fitted.calculate_surface_uncertainty("loo")["datasets"]
    assert results["A"]["status"] == "skipped" and "eligibility" in results["A"]["reason"]
    assert results["B"]["status"] == "completed"
    assert "A" not in fitted.get_surface_uncertainty("loo")
    fit.assoc_lst[0][0] += 1
    results = fitted.calculate_surface_uncertainty("loo")["datasets"]
    assert results["A"]["status"] == "failed" and "changed" in results["A"]["reason"]
    assert results["B"]["snapshot_id"] == 2


def test_legacy_calculations_without_native_archive():
    from unittest.mock import Mock

    panel = KineticsAnalyzer()
    external = Mock(df_fit_loo=pd.DataFrame({"Kd": [.1]}))
    panel.add_fitting(external, "external")
    assert panel.calculate_leave_one_out_errors() == ([external], [])
    panel.calculate_asymmetric_error()
    external.calculate_ci95.assert_called_once_with(shared_smax=None, fixed_t0=None, fit_ktr=None)


def test_unresolved_endpoint_replaces_previous_evidence(fitted, monkeypatch):
    fit = fitted.fittings["A"]
    fitted.calculate_surface_uncertainty("rss")
    original = fit.df_fit_ci95_details.copy()
    incomplete = original.copy()
    incomplete["Upper status"] = "optimization_failed"

    def unresolved():
        fit.df_fit_ci95_details = incomplete

    monkeypatch.setattr(fit, "calculate_ci95", unresolved)
    outcome = fitted.calculate_surface_uncertainty("rss")["datasets"]["A"]
    assert outcome["status"] == "incomplete"
    saved = fitted.get_surface_uncertainty("rss")["A"]
    pd.testing.assert_frame_equal(saved["intervals"], incomplete)
    assert saved["snapshots"][-1]["status"] == "incomplete"
    assert "retained_snapshot_id" not in saved["calculation"]
