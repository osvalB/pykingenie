"""Sample-level decisions stay separate from individual surface diagnostics."""

import numpy as np
import pandas as pd
import pytest

from pykingenie import KineticsAnalyzer, KineticsFitterSolution
from .test_active_kinetic_table import sample
from .test_loo_robustness import analyzer_with_details
from .test_qc_config import ASSOCIATION, TIME, fitted_example, surface_fit, with_fit
from .test_steady_state_identifiability import series
from .test_surface_selection import fitted_panel
from .test_surface_submissions import panel


def test_generated_sample_ids_combine_concentrations_and_sensors(fitted_panel):
    analyzer, samples = fitted_panel
    summary, raw = analyzer.get_surface_qc_flags(return_details=True)
    assert summary.SampleID.tolist() == samples.SampleID.unique().tolist()
    assert summary.SampleID.is_unique
    assert len(summary) < len(samples)
    for name, fit in analyzer.fittings.items():
        phases = raw[(raw.SampleID == name) & (raw.level == "phase")]
        assert phases.trace.nunique() == len(fit.assoc_lst)


def test_selection_and_empty_results(panel):
    panel.add_fitting(KineticsFitterSolution("solution", [], [], [], []), "solution")
    names = ["A: control", "A", "solution", "A"]
    summary, details = panel.get_surface_qc_flags(datasets=names, return_details=True)
    assert summary.SampleID.tolist() == names[:2]
    assert details.SampleID.unique().tolist() == names[:2]
    assert set(details.stage) == {"prefit"}
    assert summary.fit_status.eq("not_submitted").all()
    assert summary.overall_qc.eq("pass").all()
    assert not summary.filter(regex="^post").columns.size
    assert summary.prefit_below_baseline.eq("not_evaluated").all()
    for analyzer, subset in [(panel, "solution"), (KineticsAnalyzer(), None)]:
        empty, raw = analyzer.get_surface_qc_flags(datasets=subset, return_details=True)
        assert empty.empty and raw.empty
        assert list(empty) == ["SampleID", "fit_status", "overall_qc"]
        assert list(raw) == list(details)
    with pytest.raises(ValueError, match="Expected"):
        panel.get_surface_qc_flags("solution")
    with pytest.raises(ValueError, match="Unknown"):
        panel.get_surface_qc_flags(datasets="unknown")
    with pytest.raises(ValueError, match="Select"):
        panel.get_surface_qc_flags(datasets=[])


@pytest.mark.parametrize("high, flag, eligibility", [(60, "warn", "possible"), (40, "fail", "blocked")])
def test_dose_order_reports_each_smax_group_and_preserves_eligibility(high, flag, eligibility):
    fit = sample()
    fit.smax_id = [0, 1, 0, 1]
    for wash, response in zip(fit.disso_lst, (80, 60, 64, high)):
        wash[:] = response
    summary, details = with_fit(fit).get_surface_qc_flags(return_details=True)
    groups = details[details.check == "dose_order_inversion"]
    assert groups.level.eq("smax_group").all()
    assert groups.set_index("item").flag.to_dict() == {0: "warn", 1: "pass" if high == 60 else "fail"}
    assert summary.prefit_dose_order_inversion.item() == flag
    assert summary.prefit_kinetics.item() == eligibility
    assert summary.overall_qc.item() == ("pass" if eligibility == "possible" else "fail")


def test_prefit_only_votes_for_selected_family_and_model():
    analyzer, fit = series([.1, .3, 1])
    fit.is_single_cycle = True
    row = analyzer.get_surface_qc_flags().iloc[0]
    assert row.prefit_steady_state == "blocked"
    assert row.prefit_kinetics == "possible" and row.overall_qc == "pass"
    assert analyzer.get_surface_qc_flags("steady_state").overall_qc.item() == "fail"
    fit.is_single_cycle = False
    analyzer.add_fitting(sample(), "other")
    with pytest.warns(UserWarning, match="skipped"):
        analyzer.submit_steady_state_fitting("heterogeneous_ligand", datasets="sample")
    summary = analyzer.get_surface_qc_flags("steady_state").set_index("SampleID")
    assert summary.loc["sample", "fit_status"] == "blocked"
    assert summary.loc["sample", "prefit_steady_state_doses"] == "fail"
    assert summary.loc["sample", "overall_qc"] == "fail"
    assert summary.loc["other", "overall_qc"] == "pass"
    assert "postfit_qc" not in summary


def test_mixed_stages_are_cumulative_and_do_not_change_active_fit(panel):
    panel.add_fitting(sample(), "pending")
    panel.add_fitting(sample(), "rss")
    panel.submit_kinetics_fitting(datasets=["A", "A: control", "rss"], force=True)
    assert "posterror_qc" not in panel.get_surface_qc_flags()
    panel.calculate_surface_uncertainty("loo", datasets="A")
    panel.calculate_surface_uncertainty("rss", datasets="rss")
    panel.submit_steady_state_fitting(datasets="A")
    active = panel.fittings["A"].active_fit_result
    saved = panel.get_surface_submissions()
    summary, details = panel.get_surface_qc_flags(return_details=True)
    pd.testing.assert_frame_equal(summary, panel.get_surface_qc_flags())
    by_id = summary.set_index("SampleID")
    assert by_id.loc["pending", "postfit_qc"] is pd.NA
    assert by_id.loc["A: control", "postfit_qc"] == "pass"
    assert by_id.loc["A: control", "posterror_qc"] is pd.NA
    assert by_id.loc["A", "posterror_rss_precision"] is pd.NA
    assert by_id.loc["rss", "posterror_loo_robustness"] is pd.NA
    assert by_id.loc["rss", "posterror_rss_precision"] == "pass"
    for key in ("loo_robustness", "loo_coverage", "loo_influence"):
        assert by_id.loc["A", "posterror_" + key] == "pass"
    assert set(details[details.level == "omission"].trace) == {1, 2, 3, 4}
    assert set(details[details.SampleID == "pending"].stage) == {"prefit"}
    ss, raw = panel.get_surface_qc_flags("steady_state", datasets="A", return_details=True)
    assert ss.posterror_rss_precision.item() == "pass"
    assert "postfit_dissociation_fraction" not in ss and "posterror_loo_coverage" not in ss
    assert raw.loc[raw.check == "nrmse", "level"].tolist() == ["smax_group"]
    assert panel.fittings["A"].active_fit_result == active == "steady_state_one_site"
    assert panel.get_surface_submissions() == saved


def test_individual_phase_failure_and_effective_bounds_use_dataset_rules():
    fit = fitted_example([12, 0, 0], kd=1.02, signal_ratio=1.0)
    fit.fit_params_kinetics = pd.DataFrame({"Kd": [1.02]})
    analyzer = with_fit(fit)
    summary, raw = analyzer.get_surface_qc_flags(return_details=True)
    assert summary.postfit_nrmse.item() == summary.postfit_qc.item() == "pass"
    assert summary.postfit_signal_ratio.item() == "pass"
    failed = raw[(raw.check == "nrmse") & (raw.flag == "fail")]
    assert failed.level.tolist() == ["curve", "phase"]
    assert failed.trace.tolist() == [1, 1] and failed.phase.iloc[1] == "Association"
    analyzer.set_postfit_qc(rmse_min_flagged_curve_fraction=1/3)
    assert analyzer.get_surface_qc_flags().overall_qc.item() == "fail"
    analyzer.set_postfit_qc(rmse_min_flagged_curve_fraction=0.5, bounds_relative_tolerance=.03,
                            dissociation_fraction_threshold=.2)
    summary, raw = analyzer.get_surface_qc_flags(return_details=True)
    assert summary.postfit_bounds.item() == summary.postfit_dissociation_fraction.item() == "warn"
    assert raw.loc[(raw.check == "bounds") & (raw.item == "Kd"), "flag"].item() == "warn"
    assert summary.overall_qc.item() == "warn"


def test_secondary_parameter_failure_is_capped_and_primary_failure_wins():
    analyzer = analyzer_with_details("two_site_association_and_dissociation", [1, 2, 10],
                                     {"Kd [µM]": [1, 1], "k_off [1/s]": [2, 2], "sigma": [1, 19]})
    analyzer.set_prefit_qc(False)
    analyzer.set_postfit_qc(False)
    summary, raw = analyzer.get_surface_qc_flags(return_details=True)
    assert summary.posterror_loo_robustness.item() == summary.overall_qc.item() == "warn"
    secondary = raw[(raw.role == "secondary") & (raw.level == "parameter")].set_index("check")
    assert secondary.loc["loo_robustness", "flag"] == "fail"
    assert secondary.loc["combined", "flag"] == "warn"
    analyzer.fittings["sample"].df_fit_loo_details["Kd [µM]"] = [1, 19]
    assert analyzer.get_surface_qc_flags().overall_qc.item() == "fail"


def test_forced_fit_keeps_block_and_current_qc_does_not_change_history(panel):
    panel.set_prefit_qc(association_min_points=10000)
    panel.submit_kinetics_fitting(force=True)
    panel.calculate_surface_uncertainty("loo")
    saved = panel.get_surface_submissions()
    summary, details = panel.get_surface_qc_flags(return_details=True)
    assert summary.prefit_kinetics.eq("blocked").all() and summary.overall_qc.eq("fail").all()
    assert details.loc[details.check == "kinetics_points", "flag"].eq("fail").all()
    assert summary.postfit_qc.eq("pass").all() and summary.posterror_qc.eq("pass").all()
    panel.set_prefit_qc(True)
    assert panel.get_surface_qc_flags().overall_qc.eq("pass").all()
    panel.set_postfit_qc(bounds_relative_tolerance=1)
    summary = panel.get_surface_qc_flags()
    assert summary.postfit_qc.eq("fail").all() and summary.overall_qc.eq("fail").all()
    panel.set_prefit_qc(False)
    panel.set_postfit_qc(False)
    panel.set_posterror_qc(False)
    summary, details = panel.get_surface_qc_flags(return_details=True)
    assert summary.overall_qc.eq("disabled").all() and details.empty
    assert summary.posterror_qc.eq("disabled").all()
    assert panel.get_surface_submissions() == saved


def test_stale_and_failed_fits_do_not_reuse_previous_scores(panel, monkeypatch):
    panel.submit_kinetics_fitting(force=True)
    panel.calculate_surface_uncertainty("loo")
    panel.fittings["A"].assoc_lst[0][0] += 1
    summary = panel.get_surface_qc_flags().set_index("SampleID")
    assert summary.loc["A", "postfit_qc"] == summary.loc["A", "overall_qc"] == "not_evaluated"
    assert summary.loc["A", "posterror_qc"] is pd.NA
    assert summary.loc["A: control", "overall_qc"] == "pass"

    def failed(**kwargs):
        raise ValueError("test failure")

    monkeypatch.setattr(panel.fittings["A: control"], "fit_one_site_assoc_and_disso", failed)
    with pytest.warns(UserWarning, match="test failure"):
        panel.submit_kinetics_fitting(datasets="A: control", force=True)
    summary = panel.get_surface_qc_flags(datasets="A: control")
    assert summary.fit_status.item() == "failed" and "postfit_qc" not in summary
    assert "posterror_qc" not in summary


def test_prefit_checks_preserve_unreached_and_individual_results():
    analyzer = with_fit(surface_fit([ASSOCIATION], [100 + .2 * TIME]))
    analyzer.add_fitting(sample(), "other")
    summary, details = analyzer.get_surface_qc_flags(return_details=True)
    assert summary.prefit_rising_dissociation.tolist() == ["fail", "pass"]
    assert summary.prefit_weak_association.iloc[0] is pd.NA
    first = details[details.SampleID == "sample"]
    assert "weak_association" not in set(first.check)
    assert first.loc[first.check == "rising_dissociation", "flag"].item() == "fail"


def test_direct_fit_uses_only_active_family_and_recorded_uncertainty():
    fit = sample()
    fit.fit_steady_state_one_site()
    analyzer = with_fit(fit)
    assert "postfit_qc" not in analyzer.get_surface_qc_flags()
    assert analyzer.get_surface_qc_flags("steady_state").posterror_rss_precision.item() == "pass"
    analyzer.set_posterror_qc(False)
    assert analyzer.get_surface_qc_flags("steady_state").posterror_qc.item() == "disabled"
    fit.fit_one_site_association()
    assert "postfit_qc" not in analyzer.get_surface_qc_flags("steady_state")
    row = analyzer.get_surface_qc_flags().iloc[0]
    assert row.postfit_qc == "pass" and "postfit_dissociation_fraction" not in row
    assert "posterror_qc" not in row


@pytest.mark.parametrize("model, fit_sigma, eligible", [
    ("two_site", False, True),
    ("two_site", True, False),
    ("two_site_heterogeneous_ligand", False, False),
])
def test_direct_steady_state_fit_rechecks_doses_for_its_actual_model(model, fit_sigma, eligible):
    analyzer, fit = series([.1, .3, .6, 1.2, 1.2])
    # Direct fitting uses all four doses. QC excludes the rising first trace,
    # leaving three distinct doses, enough only for the fixed-sigma model.
    fit.assoc_lst[0] = np.linspace(0, fit.assoc_lst[0][-1], len(fit.assoc_lst[0]))
    fit.fit_steady_state(model=model, fit_sigma=fit_sigma)
    summary, details = analyzer.get_surface_qc_flags("steady_state", return_details=True)
    row = summary.iloc[0]
    assert row.fit_status == "converged"
    assert row.prefit_steady_state_doses == ("pass" if eligible else "fail")
    assert row.prefit_steady_state == ("possible" if eligible else "blocked")
    assert details.loc[(details.check == "equilibrium") & (details.flag == "warn"), "trace"].tolist() == [1]
    if not eligible:
        assert row.overall_qc == "fail"


def test_stale_direct_fit_drops_postfit_and_uncertainty_details(panel):
    for fit in panel.fittings.values():
        fit.fit_steady_state_one_site()
    panel.fittings["A"].assoc_lst[0][0] += 1
    summary, details = panel.get_surface_qc_flags("steady_state", return_details=True)
    rows = summary.set_index("SampleID")
    assert rows.loc["A", "postfit_qc"] == rows.loc["A", "overall_qc"] == "not_evaluated"
    assert rows.loc["A", "posterror_qc"] is pd.NA
    assert set(details.loc[details.SampleID == "A", "stage"]) == {"prefit"}
    assert rows.loc["A: control", "postfit_qc"] == rows.loc["A: control", "posterror_qc"] == "pass"


def test_steady_state_diagnostics_keep_bounds_without_rmse(monkeypatch):
    fit = sample()
    fit.fit_steady_state_one_site()
    monkeypatch.setattr(KineticsAnalyzer, "check_steady_state_fit_rmse", lambda self, **kwargs: {})
    summary, details = with_fit(fit).get_surface_qc_flags("steady_state", return_details=True)
    assert summary.postfit_bounds.item() == "pass"
    assert "postfit_nrmse" not in summary
    assert set(details.loc[details.stage == "postfit", "check"]) == {"bounds"}


@pytest.mark.parametrize("kind", ["kinetics", "steady_state"])
def test_independent_diagnostics_survive_missing_combined_verdict(panel, monkeypatch, kind):
    submit = panel.submit_kinetics_fitting if kind == "kinetics" else panel.submit_steady_state_fitting
    submit(datasets="A")
    monkeypatch.setattr(KineticsAnalyzer, f"classify_{kind}_fits", lambda self, **kwargs: {})
    post = panel.get_surface_qc(kind, datasets="A", diagnostics=True)["A"]["postfit"]
    assert post["flag"] == "not_evaluated"
    assert post["bounds"]["flag"] == post["nrmse"]["flag"] == "pass"
    if kind == "kinetics":
        assert post["dissociation"]["flag"] == "pass"
    summary, details = panel.get_surface_qc_flags(kind, datasets="A", return_details=True)
    assert summary.overall_qc.item() == "not_evaluated"
    assert "nrmse" in set(details.check)


def test_unavailable_qc_does_not_mask_other_samples_or_warn(panel, monkeypatch):
    panel.submit_kinetics_fitting(force=True)
    panel.calculate_surface_uncertainty("loo")
    classify = KineticsAnalyzer.classify_posterror_qc

    def unavailable(view):
        if "A" in view.fittings:
            raise ValueError("missing diagnostic")
        return classify(view)

    monkeypatch.setattr(KineticsAnalyzer, "classify_posterror_qc", unavailable)
    summary = panel.get_surface_qc_flags().set_index("SampleID")
    assert summary.loc["A", "overall_qc"] == summary.loc["A", "posterror_qc"] == "not_evaluated"
    assert summary.loc["A", "posterror_loo_coverage"] is pd.NA
    assert summary.loc["A: control", "overall_qc"] == "pass"
