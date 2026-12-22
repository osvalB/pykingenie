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
