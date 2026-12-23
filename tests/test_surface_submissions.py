"""Batch status, solver observations and family reads are independent."""

import numpy as np
import pytest

from pykingenie import KineticsAnalyzer
from .test_active_kinetic_table import sample


@pytest.fixture
def panel():
    analyzer = KineticsAnalyzer()
    for name in ("A", "A: control"):
        analyzer.add_fitting(sample(), name)
    return analyzer


def test_read_families_without_switching_or_leaking_mutations(panel):
    result = panel.submit_kinetics_fitting(return_report=True, force=True)
    assert result["datasets"]["A"]["fit_status"] == "converged"
    before = panel.get_fitting_results()
    panel.submit_steady_state_fitting(force=True, datasets=["A"])
    active = panel.fittings["A"].active_fit_result
    assert list(panel.surface_results("steady_state").fittings) == ["A"]
    view = panel.surface_results("kinetics")
    assert view.get_fitting_results().equals(before)
    view.fittings["A"].assoc_lst[0][0] += 10
    assert panel.surface_results().get_fitting_results().equals(before)
    assert active == panel.fittings["A"].active_fit_result == "steady_state_one_site"


def test_failure_and_block_do_not_resurrect_prior_predictions(panel, monkeypatch):
    panel.submit_kinetics_fitting(force=True)
    original = panel.fittings["A: control"]
    def failed(**kwargs):
        raise RuntimeError("failed deliberately")
    monkeypatch.setattr(original, "fit_one_site_assoc_and_disso", failed)
    with pytest.warns(UserWarning, match="failed deliberately"):
        result = panel.submit_kinetics_fitting(force=True, datasets=["A: control"], return_report=True)
    record = result["datasets"]["A: control"]
    assert record["fit_status"] == "failed" and record["reasons"] == ["failed deliberately"]
    assert panel.surface_results().fittings_names == ["A"]
    assert panel.surface_results(fitted_only=False).fittings["A: control"].signal_assoc_fit is None
    panel.set_prefit_qc(association_min_points=10000)
    with pytest.warns(UserWarning, match="skipped"):
        panel.submit_kinetics_fitting(datasets=["A"])
    assert panel.get_surface_submissions()["A"]["fit_status"] == "blocked"
    assert panel.surface_results().fittings == {}


@pytest.mark.parametrize("value", [0., np.nan])
def test_actual_exclusions_are_distinct_from_qc(panel, value):
    panel.fittings["A"].disso_lst[1][:] = value
    result = panel.submit_kinetics_fitting(fitting_region="dissociation", force=True, return_report=True)
    record = result["datasets"]["A"]
    assert record["excluded_curves"] == [2] and record["fitted_curves"] == 3
    assert record["selected_curves"] == 4 and record["fit_status"] == "converged"
    assert record["postfit"] == panel.postfit_qc_results["A"]
    record["excluded_curves"].clear()
    assert panel.get_surface_submissions()["A"]["excluded_curves"] == [2]


def test_selective_refresh_retains_table_when_neighbor_stale(panel):
    panel.submit_kinetics_fitting(force=True)
    previous = panel.get_fitting_results()
    panel.fittings["A"].assoc_lst[0][0] += 1
    with pytest.warns(UserWarning, match="combined kinetic table"):
        result = panel.submit_kinetics_fitting(force=True, datasets=["A: control"], return_report=True)
    assert result["datasets"]["A: control"]["fit_status"] == "converged"
    assert result["warnings"] and previous.equals(panel.fit_params_kinetics_all)
    with pytest.raises(ValueError, match="A:"):
        panel.surface_results()


def test_region_settings_and_dataset_warnings(panel, monkeypatch):
    fit = panel.fittings["A: control"]

    def failed_rates():
        raise RuntimeError("rate estimate unavailable")

    monkeypatch.setattr(fit, "fit_single_exponentials", failed_rates)
    with pytest.warns(UserWarning, match="rate estimate unavailable"):
        result = panel.submit_kinetics_fitting(fitting_region="association", compute_k_obs=True,
                                               return_report=True, force=True)
    rows = result["datasets"]
    assert "fixed_t0" not in rows["A: control"]["settings"]
    assert rows["A: control"]["warnings"] == ["k_obs could not be evaluated, rate estimate unavailable"]
    assert not rows["A"]["warnings"]


def test_configuration_restore_and_direct_refit_cannot_replace_submission(panel):
    fit = panel.fittings["A"]
    for shared in (False, True):
        panel.submit_kinetics_fitting(datasets=["A"], force=True, shared_smax=shared,
                                     fitting_region="association")
    expected = fit.params.copy()
    fit.restore_fit_result(fit.active_fit_result, shared_smax=False)
    for _ in range(2):
        current = panel.surface_results(datasets="A").fittings["A"]
        np.testing.assert_array_equal(current.params, expected)
        assert current.fit_settings["shared_smax"] and not fit.fit_settings["shared_smax"]
        fit.fit_one_site_association(shared_smax=False)


def test_result_view_has_no_mutable_source_registry():
    from .test_surface_csv import load, concs

    parent = KineticsAnalyzer()
    parent.add_experiment(load(concentrations=concs), "run")
    parent.merge_ligand_conc_df()
    parent.prepare_surface_fittings(parent.combined_ligand_conc_df)
    view = parent.surface_results(fitted_only=False)
    view.delete_experiment("run")
    assert parent.experiment_names == ["run"] and "run" in parent.experiments
    assert "sample" in parent.fittings and not view.experiments


@pytest.mark.parametrize("method", ["submit_kinetics_fitting", "submit_steady_state_fitting"])
def test_force_does_not_depend_on_report_format(panel, monkeypatch, method):
    def unavailable(*args, **kwargs):
        raise RuntimeError("no classification")
    monkeypatch.setattr(KineticsAnalyzer, "classify_fittings", unavailable)
    submit = getattr(panel, method)
    submit(force=True)
    legacy = panel.get_surface_submissions("steady_state" if "steady" in method else "kinetics")
    reports = submit(force=True, return_report=True)["datasets"]
    assert all(legacy[name]["fit_status"] == row["fit_status"] == "converged"
               for name, row in reports.items())


@pytest.mark.parametrize("region", ["association", "association_dissociation", "steady_state"])
@pytest.mark.parametrize("trim", [False, True])
def test_observations_excluded_even_when_forced(panel, region, trim):
    fit = panel.fittings["A"]
    if region != "steady_state":
        fit.trim_time = 2.
        for values in (fit.time_assoc_lst, fit.assoc_lst, fit.time_disso_lst, fit.disso_lst):
            values[0] = values[0][:2].copy()
    if not trim or region == "steady_state":
        fit.assoc_lst[0][:] = np.nan
    if region == "steady_state":
        result = panel.submit_steady_state_fitting(force=True, datasets="A", return_report=True)
    else:
        result = panel.submit_kinetics_fitting(force=True, fitting_region=region, datasets="A",
                                               compute_k_obs=False, return_report=True)
    row = result["datasets"]["A"]
    assert row["fit_status"] == "converged"
    assert row["excluded_curves"] == [1] and row["fitted_curves"] == 3
    assert row["exclusion_details"][0]["reason"].startswith("No finite")


def test_unknown_families_and_invalid_subsets(panel):
    for method in (panel.surface_results, panel.get_surface_submissions):
        with pytest.raises(ValueError, match="Expected"):
            method("unknown")
        with pytest.raises(ValueError, match="Select"):
            method(datasets=[])
        with pytest.raises(ValueError, match="Unknown"):
            method(datasets=["not here"])


def test_mixed_registry_returns_only_surface_submissions(panel):
    from pykingenie import KineticsFitterSolution

    panel.add_fitting(KineticsFitterSolution("solution", [], [], [], []), "solution")
    assert set(panel.surface_results(fitted_only=False).fittings) == {"A", "A: control"}
    assert panel.get_surface_submissions() == {}
    with pytest.warns(UserWarning, match="solution"):
        batch = panel.submit_kinetics_fitting(force=True, return_report=True)
    assert set(batch["datasets"]) == {"A", "A: control"}


def test_single_cycle_steady_state_reports_block(panel):
    panel.fittings["A"].is_single_cycle = True
    result = panel.submit_steady_state_fitting(datasets="A", force=True, return_report=True)
    assert result["datasets"]["A"]["fit_status"] == "blocked"
