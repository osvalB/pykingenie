"""Post-fit steady-state error uses the largest retained observation in each group."""

import numpy as np
import pytest

from pykingenie import KineticsAnalyzer
from .test_steady_state_asymmetric_ci95 import fit_titration
from .test_steady_state_identifiability import series


@pytest.mark.parametrize("shift, expected", [(0, "pass"), (2, "warn"), (4, "fail")])
def test_automatic_steady_state_rmse_with_interior_parameters(shift, expected):
    analyzer, fit = series([0.05, 0.1, 0.25, 0.5, 1, 2, 5])
    fit.assoc_lst[3] += shift
    analyzer.submit_steady_state_fitting()
    assert analyzer.check_parameter_bounds(kind="steady_state")["sample"]["flag"] == "pass"
    assert analyzer.postfit_qc_results == analyzer.classify_steady_state_fits()
    result = analyzer.check_steady_state_fit_rmse()["sample"]
    assert result["flag"] == expected
    assert analyzer.postfit_qc_results["sample"] == {"flag": expected, "reasons": result["reasons"]}
    y = np.asarray(fit.signal_ss[0])
    rmse = np.sqrt(np.mean((y - fit.signal_ss_fit[0]) ** 2))
    row = result["groups"].iloc[0]
    assert row["RMSE"] == pytest.approx(rmse)
    assert row["Normalised RMSE (%)"] == pytest.approx(100 * rmse / y.max())
    assert fit.fit_params_ss is not None


def controlled_errors(*percentages):
    """Set exact residuals on groups of different scales for threshold tests."""
    doses = [0.1, 0.5, 1.0] * len(percentages)
    analyzer, fit = series(doses, np.repeat(np.arange(len(percentages)), 3).tolist())
    fit.fit_steady_state_one_site()
    for i, error in enumerate(percentages):
        fit.signal_ss[i] = np.array([25., 100., 90.]) * (i + 1)
        fit.signal_ss_fit[i] = fit.signal_ss[i] - error * (i + 1)
    return analyzer, fit


def test_group_cutoffs_and_fraction_use_analyzer_settings():
    analyzer, _ = controlled_errors(4, 5, 10, 11)
    result = analyzer.check_steady_state_fit_rmse()["sample"]
    groups = result["groups"]
    assert groups["Smax_ID"].tolist() == [0, 1, 2, 3]
    assert groups["Maximum observed response"].tolist() == [100, 200, 300, 400]
    assert groups["Flag"].tolist() == ["pass", "warn", "warn", "fail"]
    assert result["flag"] == analyzer.classify_steady_state_fits()["sample"]["flag"] == "warn"
    analyzer.set_postfit_qc(rmse_min_flagged_curve_fraction=0.25)
    assert analyzer.classify_steady_state_fits()["sample"]["flag"] == "fail"
    analyzer.set_postfit_qc(rmse_warn_threshold_percent=11, rmse_fail_threshold_percent=15)
    assert analyzer.classify_steady_state_fits()["sample"]["flag"] == "warn"
    trial = analyzer.check_steady_state_fit_rmse(threshold_percent=12)
    assert trial["sample"]["flag"] == "pass"
    assert analyzer.postfit_qc.rmse_warn_threshold_percent == 11


def test_unscored_groups_do_not_dilute_votes_or_clear_bound_failures():
    analyzer, fit = controlled_errors(0, 0, 15)
    assert analyzer.classify_steady_state_fits()["sample"]["flag"] == "pass"
    analyzer.set_postfit_qc(rmse_min_response=200)
    result = analyzer.check_steady_state_fit_rmse()["sample"]
    assert result["groups"]["Flag"].tolist() == ["low_signal", "low_signal", "fail"]
    assert analyzer.classify_steady_state_fits()["sample"]["flag"] == "fail"
    assert analyzer.check_steady_state_fit_rmse(fail_threshold_percent=None)["sample"]["flag"] == "warn"
    analyzer.set_postfit_qc(rmse_min_response=300)
    assert analyzer.check_steady_state_fit_rmse()["sample"]["flag"] == "not_evaluated"
    assert analyzer.classify_steady_state_fits()["sample"]["flag"] == "warn"
    bounds = fit.fit_params_ss_bounds
    bounds.loc[0, "Lower bound"] = bounds.loc[0, "Value"]
    assert analyzer.classify_steady_state_fits()["sample"] == {
        "flag": "fail", "reasons": ["at a fitting bound: Kd", "the fit error could not be evaluated"]
    }


def test_nonpositive_maximum_is_unscored_and_does_not_use_absolute_values():
    analyzer, fit = controlled_errors(0, 0)
    fit.signal_ss = [np.array([-3., -2., 0.]), np.array([-4., -3., -1.])]
    result = analyzer.check_steady_state_fit_rmse()["sample"]
    assert result["flag"] == "not_evaluated"
    assert result["groups"]["Maximum observed response"].tolist() == [0., -1.]
    assert result["groups"]["Flag"].tolist() == ["low_signal", "low_signal"]
    assert result["groups"]["Normalised RMSE (%)"].isna().all()


def test_exclusions_and_replicates_use_only_retained_observations():
    doses = np.array([0.1, 0.5, 0.5, 1.0, 2.0, 3.0])
    responses = np.array([2.0, 6.0, 8.0, 7.0, 100.0, np.nan])
    fit = fit_titration(doses, responses, excluded=[5])
    analyzer = KineticsAnalyzer()
    analyzer.add_fitting(fit, "sample")
    fit.steady_state_excluded = []  # A change for the next fit must not reintroduce point 5.
    row = analyzer.check_steady_state_fit_rmse()["sample"]["groups"].iloc[0]
    assert row["Fitted points"] == 4
    assert row["Distinct positive concentrations"] == 3
    assert row["Maximum observed response"] == 8.0
    expected = np.sqrt(np.mean((responses[:4] - fit.signal_ss_fit[0][:4]) ** 2))
    assert row["Normalised RMSE (%)"] == pytest.approx(100 * expected / 8)


@pytest.mark.parametrize("doses, model, reason", [
    ([0.1, 0.3, 0.1 + 0.2, 0.3], "one_to_one", "three distinct"),
    ([0.1, 0.5, 1.0], "two_to_one", "more observations"),
])
@pytest.mark.filterwarnings("ignore:Covariance of the parameters could not be estimated")
def test_insufficient_information_does_not_pass(doses, model, reason):
    analyzer, _ = series(doses)
    analyzer.submit_steady_state_fitting(fitting_model=model)
    result = analyzer.check_steady_state_fit_rmse()["sample"]
    assert result["flag"] == "not_evaluated"
    assert reason in result["groups"]["Reason"].item()
    assert "the fit error could not be evaluated" in analyzer.postfit_qc_results["sample"]["reasons"]


def test_standalone_check_respects_active_fit_and_does_not_replace_verdict():
    analyzer, fit = series([0.1, 0.3, 1.0])
    assert analyzer.check_steady_state_fit_rmse() == {}
    analyzer.submit_steady_state_fitting()
    saved = analyzer.postfit_qc_results["sample"]
    assert analyzer.check_steady_state_fit_rmse(min_response=100)["sample"]["flag"] == "not_evaluated"
    assert analyzer.postfit_qc_results["sample"] is saved
    analyzer.set_postfit_qc(False)
    assert analyzer.classify_steady_state_fits() == {}
    assert analyzer.check_steady_state_fit_rmse()["sample"]["flag"] == "pass"
    fit.fit_one_site_assoc_and_disso()
    assert analyzer.check_steady_state_fit_rmse() == {}
    fit.restore_fit_result("steady_state_one_site")
    fit.lig_conc_lst[0] = 0.25
    with pytest.raises(ValueError, match="sample.*changed"):
        analyzer.check_steady_state_fit_rmse()


@pytest.mark.parametrize("overrides", [
    {"threshold_percent": 0}, {"fail_threshold_percent": 4}, {"min_response": -1},
    {"threshold_percent": np.nan}, {"fail_threshold_percent": np.inf},
])
def test_invalid_one_call_thresholds(overrides):
    with pytest.raises(ValueError):
        KineticsAnalyzer().check_steady_state_fit_rmse(**overrides)
