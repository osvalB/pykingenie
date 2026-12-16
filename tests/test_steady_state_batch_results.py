"""A batch should only expose the current submission's steady-state results."""

import pytest

from .test_steady_state_identifiability import series


def test_failed_batch_drops_old_steady_state_result_but_keeps_history():
    analyzer, fit = series([0.1, 0.3, 1.0])
    analyzer.submit_steady_state_fitting()
    saved = fit.fit_params_ss.copy()
    with pytest.warns(UserWarning, match="sample: steady-state fit failed"):
        analyzer.submit_steady_state_fitting("heterogeneous_ligand", force=True)
    assert fit.active_fit_result is None
    assert fit.fit_params_ss is fit.signal_ss_fit is fit.fit_params_ss_bounds is None
    assert fit.fit_params_ss_correlation is None
    fit.restore_fit_result("steady_state_one_site")
    assert fit.fit_params_ss.equals(saved)


def test_skipped_steady_state_batch_without_kinetic_seed():
    analyzer, fit = series([0.1, 0.3, 1.0])
    analyzer.submit_steady_state_fitting()
    fit.assoc_lst[-1][:] = 0
    flags = analyzer.classify_fittings(steady_state_model="heterogeneous_ligand")["sample"]["flags"]
    assert "kinetics_blocked" in flags
    with pytest.warns(UserWarning, match="steady-state fit skipped"):
        analyzer.submit_steady_state_fitting("heterogeneous_ligand")
    assert fit.active_fit_result is fit.fit_params_ss is None
    assert "steady_state_one_site" in fit.fit_results


def test_bounds_failure_does_not_expose_an_incomplete_batch_result(monkeypatch):
    analyzer, fit = series([0.1, 0.3, 1.0])
    _, other = series([0.2, 0.5, 2.0])
    analyzer.add_fitting(other, "other")

    def fail():
        raise RuntimeError("bounds unavailable")

    monkeypatch.setattr(fit, "create_fitting_bounds_table", fail)
    with pytest.warns(UserWarning, match="sample: steady-state fit failed, bounds unavailable"):
        analyzer.submit_steady_state_fitting()
    assert fit.active_fit_result is fit.fit_params_ss is None
    assert other.active_fit_result == "steady_state_one_site"


def test_failed_steady_state_submission_preserves_an_active_kinetic_fit():
    analyzer, fit = series([0.1, 0.3, 1.0])
    fit.fit_one_site_assoc_and_disso()
    previous = fit.fit_params_kinetics.copy()
    with pytest.warns(UserWarning, match="steady-state fit failed"):
        analyzer.submit_steady_state_fitting("heterogeneous_ligand", force=True)
    assert fit.fit_params_kinetics.equals(previous)
