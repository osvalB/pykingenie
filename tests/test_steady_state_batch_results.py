"""A batch should only expose the current submission's steady-state results."""

import pytest

from .test_steady_state_identifiability import series


def test_failed_batch_drops_old_steady_state_result_but_keeps_history():
    analyzer, fit = series([0.1, 0.3, 1.0])
    analyzer.submit_steady_state_fitting()
    saved = fit.fit_params_ss.copy()
    with pytest.warns(UserWarning, match="sample: steady-state fit failed"):
        analyzer.submit_steady_state_fitting("heterogeneous_ligand", force=True)
    assert analyzer.postfit_qc_results == {}
    assert fit.active_fit_result is None
    assert fit.fit_params_ss is fit.signal_ss_fit is fit.fit_params_ss_bounds is None
    assert fit.fit_params_ss_correlation is None
    fit.restore_fit_result("steady_state_one_site")
    assert fit.fit_params_ss.equals(saved)
    assert analyzer.classify_steady_state_fits()["sample"]["flag"] == "pass"
    assert analyzer.postfit_qc_results == {}


def test_skipped_steady_state_batch_without_kinetic_seed():
    analyzer, fit = series([0.1, 0.3, 1.0])
    analyzer.submit_steady_state_fitting()
    fit.assoc_lst[-1][:] = 0
    flags = analyzer.classify_fittings(steady_state_model="heterogeneous_ligand")["sample"]["flags"]
    assert "kinetics_blocked" in flags
    with pytest.warns(UserWarning, match="steady-state fit skipped"):
        analyzer.submit_steady_state_fitting("heterogeneous_ligand")
    assert analyzer.postfit_qc_results == {}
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
    assert set(analyzer.postfit_qc_results) == {"other"}


def test_failed_steady_state_submission_preserves_an_active_kinetic_fit():
    analyzer, fit = series([0.1, 0.3, 1.0])
    analyzer.submit_kinetics_fitting(compute_k_obs=False)
    assert "sample" in analyzer.postfit_qc_results
    previous = fit.fit_params_kinetics.copy()
    with pytest.warns(UserWarning, match="steady-state fit failed"):
        analyzer.submit_steady_state_fitting("heterogeneous_ligand", force=True)
    assert fit.fit_params_kinetics.equals(previous)
    assert analyzer.postfit_qc_results == {}
    assert "sample" in analyzer.classify_kinetics_fits()


def test_automatic_postfit_qc_uses_shared_settings_and_keeps_converged_fits():
    analyzer, fit = series([0.1, 0.3, 1.0])
    analyzer.submit_steady_state_fitting()
    passed = {"sample": {"flag": "pass", "reasons": []}}
    assert analyzer.postfit_qc_results == analyzer.classify_steady_state_fits() == passed
    assert analyzer.classify_kinetics_fits() == {}

    # With a tolerance of 100%, both positive estimates are near their upper bounds.
    analyzer.set_postfit_qc(bounds_relative_tolerance=1)
    assert analyzer.postfit_qc_results == {}
    analyzer.submit_steady_state_fitting(force=True)
    assert analyzer.postfit_qc_results == analyzer.classify_steady_state_fits() == {
        "sample": {"flag": "fail", "reasons": ["at a fitting bound: Kd", "at a fitting bound: Smax"]}
    }
    assert fit.active_fit_result == "steady_state_one_site"
    assert analyzer.check_parameter_bounds(kind="steady_state")["sample"]["flag"] == "fail"
    assert analyzer.check_parameter_bounds(kind="steady_state", threshold=0.01)["sample"]["flag"] == "pass"
    assert analyzer.postfit_qc_results["sample"]["flag"] == "fail"

    analyzer.set_postfit_qc(False)
    analyzer.submit_steady_state_fitting()
    assert fit.fit_params_ss is not None
    assert analyzer.postfit_qc_results == analyzer.classify_steady_state_fits() == {}
    assert analyzer.check_parameter_bounds(kind="steady_state")["sample"]["flag"] == "pass"
    analyzer.set_postfit_qc(True)
    assert analyzer.classify_steady_state_fits() == passed
    assert analyzer.postfit_qc_results == {}


def test_steady_state_qc_handles_warnings_and_validates_only_selected_fits(monkeypatch):
    analyzer, fit = series([0.1, 0.3, 1.0])
    _, other = series([0.2, 0.5, 2.0])
    analyzer.add_fitting(other, "other")
    create_bounds = fit.create_fitting_bounds_table

    def at_amplitude_bound():
        create_bounds()
        bounds = fit.fit_params_ss_bounds
        bounds.loc[1, "Upper bound"] = bounds.loc[1, "Value"]

    monkeypatch.setattr(fit, "create_fitting_bounds_table", at_amplitude_bound)
    analyzer.submit_steady_state_fitting()
    assert analyzer.postfit_qc_results == {
        "sample": {"flag": "warn", "reasons": ["at a fitting bound: Smax"]},
        "other": {"flag": "pass", "reasons": []},
    }
    other.lig_conc_lst[0] = 0.25
    assert analyzer.classify_steady_state_fits(fitting_names=["sample"]) == {
        "sample": analyzer.postfit_qc_results["sample"]
    }
    with pytest.raises(ValueError, match="other.*changed"):
        analyzer.classify_steady_state_fits()


def test_unavailable_postfit_qc_warns_without_losing_steady_state_fits(monkeypatch):
    analyzer, fit = series([0.1, 0.3, 1.0])
    _, other = series([0.2, 0.5, 2.0])
    analyzer.add_fitting(other, "other")

    def classify(*, fitting_names):
        if fitting_names == ("sample",):
            raise ValueError("bad table")
        return {}

    monkeypatch.setattr(analyzer, "classify_steady_state_fits", classify)
    analyzer.submit_steady_state_fitting()
    assert fit.fit_params_ss is not None and other.fit_params_ss is not None
    assert analyzer.postfit_qc_results == {
        "sample": {"flag": "warn", "reasons": ["post-fit QC could not be evaluated: bad table"]},
        "other": {"flag": "warn", "reasons": ["post-fit QC could not be evaluated without steady-state bounds"]},
    }
