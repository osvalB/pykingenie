"""Missing surface readings should affect only the paired observations."""

from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from pykingenie import KineticsAnalyzer, KineticsFitter, SurfaceCsvExperiment
from pykingenie.utils.fit_results import saved_fit_residuals

from .test_dissociation_fraction import decay, fitter as dissociation_fitter
from .test_surface_csv import concs, read_traces_file, steps_file, traces_file


def analyzer(tmp_path, blank=None, trim=0):
    """Import the single-cycle example with one optional blank in the last injection."""
    traces = read_traces_file(traces_file)
    if blank is not None:
        traces.loc[traces.iloc[:, 0] == blank, "A1"] = np.nan
    path = tmp_path / "readings.csv"
    traces.to_csv(path, index=False)
    exp = SurfaceCsvExperiment("example")
    exp.read_files(steps_file, path, concentrations=concs)
    exp.subtraction("A1", "B1")
    exp.align_association()
    ka = KineticsAnalyzer()
    ka.add_experiment(exp, exp.name)
    ka.merge_ligand_conc_df()
    ka.generate_fittings(ka.combined_ligand_conc_df.query("Sensor == 'A1 - B1'"), trim_time=trim)
    return ka, ka.fittings["sample"]


@pytest.mark.parametrize("blank", [1010., 1079.5, 1080., 1200.])
def test_one_missing_csv_response_keeps_clocks_and_raw_export(tmp_path, blank):
    ka, fit = analyzer(tmp_path, blank)
    raw = fit.create_export_df()
    assert raw.Signal.isna().sum() == 1
    assert ka.submit_kinetics_fitting() == ([fit], [])
    assert fit.Kd == pytest.approx(0.04873, rel=0.005)
    assert np.isfinite(fit.k_obs).all()
    pd.testing.assert_frame_equal(raw, fit.create_export_df())
    assert len(fit.signal_assoc_fit[-1]) == 240
    assert len(fit.signal_disso_fit[-1]) == 600
    rss, n, _ = saved_fit_residuals(fit, fit.fit_results[fit.active_fit_result])
    assert n == len(raw) - 1
    assert np.isfinite(rss)
    errors = ka.check_kinetics_fit_rmse()["sample"]["traces"]
    assert np.isfinite(errors["RMSE"]).all()


@pytest.mark.parametrize("phase", ["assoc", "disso"])
@pytest.mark.parametrize("missing", ["time", "response"])
def test_trim_loo_and_profiles_match_removing_only_the_interior_pair(tmp_path, phase, missing):
    _, fit = analyzer(tmp_path, trim=2)
    control = deepcopy(fit)
    times, responses = "time_" + phase + "_lst", phase + "_lst"
    for attr in [times, responses]:
        traces = getattr(control, attr)
        traces[2] = np.delete(traces[2], 30)
    bad = getattr(fit, times if missing == "time" else responses)[2]
    bad[30] = np.inf
    for current in (control, fit):
        current.fit_one_site_assoc_and_disso(calc_loo=True)
        current.calculate_ci95()
    assert np.isinf(bad[30])
    np.testing.assert_allclose(fit.params, control.params, rtol=1e-6)
    assert len(fit.Kd_loo) == 5
    np.testing.assert_allclose(fit.Kd_loo, control.Kd_loo, rtol=1e-6)
    np.testing.assert_allclose(fit.k_off_loo, control.k_off_loo, rtol=1e-6)
    limits = ["95% CI lower", "95% CI upper"]
    assert np.isfinite(fit.fit_params_kinetics_ci95[limits]).all().all()
    np.testing.assert_allclose(fit.fit_params_kinetics_ci95[limits],
                               control.fit_params_kinetics_ci95[limits], rtol=1e-5)
    np.testing.assert_allclose(fit.compare_saved_fits()["Reduced χ²"],
                               control.compare_saved_fits()["Reduced χ²"], rtol=1e-6)


@pytest.mark.parametrize("region", ["association", "dissociation"])
def test_missing_first_response_does_not_reset_clock(tmp_path, region):
    _, fit = analyzer(tmp_path)
    phase = "assoc" if region == "association" else "disso"
    data = getattr(fit, phase + "_lst")
    data[-1][0] = np.nan
    getattr(fit, "fit_one_site_" + region)(calc_loo=True)
    predicted = getattr(fit, "signal_" + phase + "_fit")[-1]
    assert len(predicted) == len(data[-1])
    assert np.isnan(data[-1][0])
    assert np.isfinite(predicted).all()
    if region == "dissociation":
        assert predicted[0] == pytest.approx(fit.params[-1])
    assert len(fit.k_off_loo) == 5
    fit.calculate_ci95()
    assert np.isfinite(fit.fit_params_kinetics_ci95["95% CI lower"]).all()


def test_no_finite_observations_warns_instead_of_silent_failure(tmp_path):
    ka, fit = analyzer(tmp_path)
    fit.disso_lst[-1][:] = np.nan
    with pytest.warns(UserWarning, match="sample.*finite"):
        assert ka.submit_kinetics_fitting(force=True) == ([], [fit])


def test_batch_reports_solver_failure(tmp_path, monkeypatch):
    ka, fit = analyzer(tmp_path)

    def fail(**kwargs):
        raise RuntimeError("failed to converge")

    monkeypatch.setattr(fit, "fit_one_site_assoc_and_disso", fail)
    with pytest.warns(UserWarning, match="sample.*failed to converge"):
        assert ka.submit_kinetics_fitting() == ([], [fit])


def test_missing_first_wash_time_keeps_observed_origin(tmp_path):
    ka, fit = analyzer(tmp_path)
    fit.time_disso_lst[-1][0] = np.nan
    assert ka.submit_kinetics_fitting(fitting_region="dissociation") == ([fit], [])
    assert fit.signal_disso_fit[-1][1] == pytest.approx(fit.params[-1])
    assert np.isnan(fit.time_disso_lst[-1][0])
    assert np.isfinite(fit.compare_saved_fits()["Reduced χ²"]).all()


def test_too_few_finite_pairs_gives_specific_warning(tmp_path):
    ka, fit = analyzer(tmp_path)
    fit.assoc_lst[-1][9:] = np.nan
    with pytest.warns(UserWarning, match="sample.*fewer than 10 finite"):
        assert ka.submit_kinetics_fitting() == ([], [fit])


def test_masked_readings_remain_excluded_in_postfit_qc(tmp_path):
    ka, fit = analyzer(tmp_path, trim=2)
    fit.assoc_lst[0][1] = np.inf  # Already trimmed, so do not count it twice.
    fit.disso_lst[0][30] = np.nan
    assert ka.submit_kinetics_fitting() == ([fit], [])
    checks = ka.check_kinetics_fit_rmse()["sample"]["traces"]
    _, count, _ = saved_fit_residuals(fit, fit.fit_results[fit.active_fit_result])
    assert count == len(fit.create_export_df()) - 4 * 10 - 1
    assert checks["Fitted points"].sum() == count


@pytest.mark.parametrize("attribute", ["time_disso_lst", "disso_lst"])
def test_limited_wash_keeps_other_readings_and_saved_counts(tmp_path, attribute):
    ka, fit = analyzer(tmp_path)
    getattr(fit, attribute)[-1][25] = np.nan
    fit.fit_one_site_dissociation(time_limit=50, calc_loo=True)
    assert np.isfinite(fit.params).all() and len(fit.params) == 6
    assert len(fit.k_off_loo) == 5
    _, count, _ = saved_fit_residuals(fit, fit.fit_results[fit.active_fit_result])
    assert count == 499
    assert ka.check_kinetics_fit_rmse()["sample"]["traces"]["Fitted points"].sum() == count
    assert np.isnan(getattr(fit, attribute)[-1][25])


@pytest.mark.parametrize("missing", [np.nan, np.inf, -np.inf])
def test_dissociation_rate_needs_two_observed_times_in_one_trace(missing):
    fit = dissociation_fitter(np.array([1., missing]), np.array([missing, 2.]))
    with pytest.raises(ValueError, match="two distinct retained times"):
        fit.fit_one_site_dissociation()


@pytest.mark.parametrize("trim, limit", [(0, 0), (1, 5)])
def test_missing_response_cannot_make_a_dissociation_fold_informative(trim, limit):
    short = np.array([1., np.nan]) if not trim else np.array([2., 1., np.nan, np.nan, np.nan, 0.5])
    fit = dissociation_fitter(decay(0.5), short, trim_time=trim)
    fit.fit_one_site_dissociation(time_limit=limit, calc_loo=True)
    # Only dropping the one-point curve leaves a measurable decay. That
    # omission removes no rate information, so it cannot enter the summary.
    assert fit.k_off_loo == pytest.approx([fit.k_off])
    assert np.isnan(fit.k_off_loo_mean)
    assert np.isnan(fit.k_off_loo_std)
    assert fit.df_fit_loo.isna().all(axis=None)


def test_missing_response_omission_excluded_from_multiple_rate_refits():
    fit = dissociation_fitter(np.array([1., np.nan]), decay(0.3), decay(0.6))
    fit.fit_one_site_dissociation(calc_loo=True)
    assert len(fit.k_off_loo) == 3
    assert fit.k_off_loo_mean == pytest.approx(np.mean(fit.k_off_loo[1:]))
    assert fit.k_off_loo_std == pytest.approx(np.std(fit.k_off_loo[1:]))


@pytest.mark.parametrize("missing", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("trim", [0, 1])
def test_dissociation_fraction_ignores_unpaired_endpoints(missing, trim):
    time = np.arange(50.)
    signal = np.exp(-0.00115 * time)
    clock = time + 50
    clock[-1] = missing
    fit = KineticsFitter([time], [1 - np.exp(-0.1 * time)], [1.], [clock], [signal], trim_time=trim)
    ka = KineticsAnalyzer()
    ka.add_fitting(fit, "sample")

    # At zero trim counting the unmatched endpoint would move the loss above 5%.
    expected = 1 - signal[-4] / signal[trim + 2]
    for fitted in (False, True):
        if fitted:
            fit.fit_one_site_dissociation()
        result = ka.check_dissociation_fraction()["sample"]
        assert result["curves"].at[0, "Dissociated fraction"] == pytest.approx(expected)
        assert result["flag"] == "warn"
    assert ka.classify_kinetics_fits()["sample"]["flag"] == "warn"
    assert ka.check_kinetics_fit_rmse()["sample"]["traces"]["Fitted points"].item() == 49 - trim


def test_dissociation_fraction_needs_two_finite_pairs_at_highest_dose():
    fit = dissociation_fitter(decay(0.3), np.array([1., 0.5]))
    fit.time_disso_lst[1] = np.array([0., np.nan])
    ka = KineticsAnalyzer()
    ka.add_fitting(fit, "sample")
    result = ka.check_dissociation_fraction()["sample"]
    assert result["flag"] == "not_evaluated"
    assert np.isnan(result["curves"].at[1, "Dissociated fraction"])
