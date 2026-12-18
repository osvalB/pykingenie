# This file contains AI-generated changes (PR #15).
"""Leave-one-out fits skip real invalid-data failures and retain valid results."""

import numpy as np
import pytest

from pykingenie.fitter_surface import KineticsFitter
from pykingenie.main import KineticsAnalyzer
from pykingenie.utils.signal_surface import (
    one_site_association_analytical,
    one_site_dissociation_analytical,
    one_site_mass_transport_association_analytical,
    one_site_mass_transport_dissociation_analytical,
    solve_bivalent_analyte_association,
    solve_bivalent_analyte_dissociation,
    solve_induced_fit_association,
    solve_induced_fit_dissociation,
    solve_two_site_association,
    solve_two_site_dissociation,
    solve_two_site_heterogeneous_ligand_association,
    solve_two_site_heterogeneous_ligand_dissociation,
)


def _create_loo_fitter(model="one_site"):
    # This function contains AI-generated changes (PR #15).
    t = np.linspace(0, 60, 41)
    concs = [0.2, 1.0, 3.0]
    assoc, disso = [], []
    for i, conc in enumerate(concs):
        if model in ("two_site", "cooperative"):
            states = solve_two_site_association(t, conc, 0.06, 0.03, 5.0, 10.0)
            a = states[:, 0]
            d = solve_two_site_dissociation(
                t, 0.03, 5.0, 10.0, states[-1, 1]/5.0, states[-1, 2]/10.0)[:, 0]
        elif model == "heterogeneous":
            states = solve_two_site_heterogeneous_ligand_association(
                t, conc, 0.1, 0.03, 2.0, 0.1, Rmax=5.0, fraction_site1=0.4)
            a = states[:, 0]
            d = solve_two_site_heterogeneous_ligand_dissociation(
                t, 0.03, 0.1, fraction_site1=0.4,
                s1_0=states[-1, 1], s2_0=states[-1, 2])[:, 0]
        elif model == "bivalent":
            states = solve_bivalent_analyte_association(t, conc, 0.5, 0.03, 0.02, 0.01, 5.0)
            a = states[:, 0]
            d = solve_bivalent_analyte_dissociation(t, 0.03, 0.02, 0.01, 5.0, *states[-1, 1:])[:, 0]
        elif model in ("induced", "induced_ratio"):
            states = solve_induced_fit_association(t, conc, 0.06, 0.03, 0.1, 0.02, smax=5.0)
            a = states[:, 0]
            d = solve_induced_fit_dissociation(
                t, 0.03, 0.1, 0.02, a[-1], states[-1, 2], 5.0)[:, 0]
        else:
            a = one_site_association_analytical(t, 0, 5.0, 0.03, 0.5, conc)
            s0 = 3.0+i if model == "dissociation" else a[-1]
            d = one_site_dissociation_analytical(t, s0, 0.03)
        assoc.append(a)
        disso.append(d)

    # Only the fold omitting this trace has entirely finite fitting data.
    assoc[-1] = np.full_like(t, np.nan)
    disso[-1] = np.full_like(t, np.nan)
    fitter = KineticsFitter([t]*3, assoc, concs, [t+60]*3, disso, smax_id=[0, 0, 0])
    fitter.disso_lst_subset = disso
    fitter.time_disso_lst_subset = [t+60]*3
    fitter.shared_smax = True
    fitter.fixed_t0 = True
    fitter.fit_ktr = False
    fitter.fit_sigma = model == "cooperative"
    fitter.fit_signal_ratio = model == "induced_ratio"
    fitter.params = {
        "association": [0.5, 0.03, 5.0],
        "one_site": [0.5, 0.03, 5.0],
        "dissociation": [0.03, 3.0, 4.0, 5.0],
        "two_site": [0.5, 0.03, 5.0, 10.0],
        "cooperative": [0.5, 0.03, 1.0, 5.0, 10.0],
        "bivalent": [0.5, 0.03, 0.02, 0.01, 5.0],
        "heterogeneous": [0.1, 0.03, 2.0, 0.1, 0.4, 5.0],
        "induced": [0.06, 0.03, 0.1, 0.02, 5.0],
        "induced_ratio": [0.06, 0.03, 0.1, 0.02, 1.0, 5.0],
    }[model]
    fitter.low_bounds = [p-0.001 for p in fitter.params]
    fitter.high_bounds = [p+0.001 for p in fitter.params]
    return fitter


@pytest.mark.parametrize("model", [None, "unsupported_model"])
def test_calc_leave_one_out_errors_rejects_unavailable_model(model):
    fitter = _create_loo_fitter()
    if model is not None:
        fitter.model = model

    with pytest.raises(ValueError) as exc_info:
        fitter.calc_leave_one_out_errors()

    assert str(exc_info.value) == f"No LOO calculation is available for model: {model!r}"


@pytest.mark.parametrize("model, method_name, expected", [
    ("association", "one_site_association_loo", {"Kd_loo": 0.5, "k_off_loo": 0.03}),
    ("one_site", "one_site_assoc_and_disso_loo", {"Kd_loo": 0.5, "k_off_loo": 0.03}),
    ("two_site", "two_site_assoc_and_disso_loo", {"Kd_loo": 0.5, "k_off_loo": 0.03}),
    ("cooperative", "two_site_assoc_and_disso_loo", {
        "Kd_loo": 0.5, "k_off_loo": 0.03, "sigma_loo": 1.0,
    }),
    ("bivalent", "bivalent_analyte_assoc_and_disso_loo", {
        "Kd1_loo": 0.5, "k_off1_loo": 0.03, "k_a2_loo": 0.02, "k_d2_loo": 0.01,
    }),
    ("heterogeneous", "two_site_heterogeneous_ligand_assoc_and_disso_loo", {
        "Kd1_loo": 0.1, "k_off1_loo": 0.03, "Kd2_loo": 2.0,
        "k_off2_loo": 0.1, "fraction_site1_loo": 0.4,
    }),
    ("induced", "one_site_if_assoc_and_disso_loo", {
        "k_on_loo": 0.06, "k_off_loo": 0.03, "k_c_loo": 0.1, "k_rev_loo": 0.02,
    }),
    ("induced_ratio", "one_site_if_assoc_and_disso_loo", {
        "k_on_loo": 0.06, "k_off_loo": 0.03, "k_c_loo": 0.1, "k_rev_loo": 0.02,
        "signal_ratio_loo": 1.0,
    }),
])
def test_loo_skips_invalid_data_and_keeps_successful_fit(model, method_name, expected):
    # This function is AI generated (PR #15).
    fitter = _create_loo_fitter(model)
    getattr(fitter, method_name)()

    for attribute, value in expected.items():
        estimates = getattr(fitter, attribute)
        assert len(estimates) == 1
        np.testing.assert_allclose(estimates, [value], rtol=1e-5)
        assert np.isnan(getattr(fitter, attribute + "_mean"))
        assert np.isnan(getattr(fitter, attribute + "_std"))
    details = fitter.df_fit_loo_details
    assert details["Trace"].tolist() == [1, 2, 3]
    assert details["Injection_concentration_micromolar"].tolist() == fitter.lig_conc_lst
    assert details["Cycle_ID"].isna().all()
    assert details["Smax_ID"].tolist() == [0, 0, 0]
    # Omitting the all-missing association permits a finite refit, but
    # that omission removes no observations that could constrain the rates.
    association = model == "association"
    assert details["Status"].tolist() == ["failed", "failed", "uninformative" if association else "success"]
    assert details["Reason"].notna().tolist() == [True, True, association]
    if association:
        assert "association" in details.at[2, "Reason"]
    values = details[fitter.df_fit_loo.columns]
    assert values.iloc[:2].isna().all(axis=None)
    np.testing.assert_allclose(values.iloc[2], list(expected.values()), rtol=1e-5)
    assert fitter.df_fit_loo.shape == (1, len(expected))
    assert fitter.df_fit_loo.isna().all(axis=None)


def test_loo_omitting_an_all_missing_wash_gives_no_rate_information():
    """Skip the unmeasured wash and refit the two actual decays independently."""
    fitter = _create_loo_fitter("dissociation")
    fitter.fit_one_site_dissociation(calc_loo=True)
    assert fitter.k_off == pytest.approx(0.03)
    assert np.isnan(fitter.fit_params_kinetics.S0.iloc[2])
    assert fitter.df_fit_loo_details.Trace.tolist() == [1, 2]
    assert fitter.k_off_loo == pytest.approx([0.03, 0.03])
    assert fitter.k_off_loo_mean == pytest.approx(0.03)
    assert len(fitter.compare_saved_fits()) == 1


def test_only_finite_estimates_count_per_parameter():
    fitter = _create_loo_fitter()
    fitter._store_loo_results(Kd=[0.4, np.nan, 0.6], k_off=[np.inf, 0.03, -np.inf])

    assert fitter.Kd_loo_mean == pytest.approx(0.5)
    assert fitter.Kd_loo_std == pytest.approx(0.1)
    assert fitter.df_fit_loo.at[0, "Kd [µM]"] == "5.00e-01 ± 1.00e-01"
    assert np.isnan(fitter.k_off_loo_mean)
    assert np.isnan(fitter.k_off_loo_std)
    assert np.isnan(fitter.df_fit_loo.at[0, "k_off [1/s]"])


@pytest.mark.parametrize("region, lengths, n_refits", [
    ("association_dissociation", [120], 0),
    ("dissociation", [120], 0),
    ("dissociation", [1, 120], 1),
    ("dissociation", [1, 1, 120], 2),
    ("dissociation", [1, 120, 120], 3),
])
def test_loo_needs_two_informative_omissions_and_preserves_fit_and_qc(region, lengths, n_refits):
    t = np.arange(121.0)
    doses = [0.5, 1.5, 3.0][:len(lengths)]
    rng = np.random.default_rng(222)
    assoc = [one_site_association_analytical(t, 0, 100, 0.05, 0.5, dose)
             + rng.normal(0, 0.12, t.size) for dose in doses]
    times = [np.arange(n, dtype=float) for n in lengths]
    disso = [a[-1] * np.exp(-0.05 * dt) + rng.normal(0, 0.12, dt.size)
             for a, dt in zip(assoc, times)]
    fitter = KineticsFitter([t] * len(doses), assoc, doses, [t[-1] + dt for dt in times],
                            disso, cycle_id=(None,) * len(doses), name_lst=["sample"])
    analyzer = KineticsAnalyzer()
    analyzer.add_fitting(fitter, "sample")
    assert analyzer.submit_kinetics_fitting(fitting_region=region) == ([fitter], [])
    verdict = analyzer.postfit_qc_results["sample"]
    params = fitter.params.copy()

    successful, failed = analyzer.calculate_leave_one_out_errors()
    np.testing.assert_array_equal(fitter.params, params)
    assert analyzer.postfit_qc_results["sample"] is verdict
    assert len(fitter.k_off_loo) == n_refits
    details = fitter.df_fit_loo_details
    coverage = analyzer.check_loo_coverage()["sample"]
    if len(lengths) == 1:
        assert coverage["flag"] == "not_evaluated" and coverage["parameters"].empty
        assert details.empty and "k_off [1/s]" in details
    else:
        assert details["Trace"].tolist() == list(range(1, len(lengths) + 1))
        assert coverage["flag"] == ("fail" if lengths.count(120) < 2 else "warn")
        assert coverage["parameters"].at[0, "Eligible refits"] == len(lengths)
        assert coverage["omissions"].at[0, "Status"] == "uninformative"
        assert details.at[0, "Status"] == "uninformative"
        assert details.at[0, "k_off [1/s]"] == fitter.k_off_loo[0]
        if lengths.count(120) == 1:
            assert details.iloc[-1]["Status"] == "insufficient_information"
            assert np.isnan(details.iloc[-1]["k_off [1/s]"])
    if lengths.count(120) < 2:
        assert (successful, failed) == ([], [fitter])
        assert np.isnan(fitter.k_off_loo_mean) and np.isnan(fitter.k_off_loo_std)
        assert fitter.df_fit_loo.isna().all(axis=None)
    else:
        assert (successful, failed) == ([fitter], [])
        # Dropping the first, one-point trace cannot change the shared rate.
        assert fitter.k_off_loo_mean == pytest.approx(np.mean(fitter.k_off_loo[1:]))
        assert fitter.k_off_loo_std == pytest.approx(np.std(fitter.k_off_loo[1:]))


@pytest.mark.parametrize("region", ["association_dissociation", "dissociation"])
def test_single_curve_posterror_qc_ignores_loo_and_keeps_rss_verdict(region):
    t = np.arange(121.)
    rng = np.random.default_rng(222)
    association = one_site_association_analytical(t, 0, 100, 0.05, 0.5, 0.5) + rng.normal(0, 0.12, t.size)
    dissociation = association[-1] * np.exp(-0.05 * t) + rng.normal(0, 0.12, t.size)
    fit = KineticsFitter([t], [association], [0.5], [t[-1] + t], [dissociation], name_lst=["sample"])
    analyzer = KineticsAnalyzer()
    analyzer.add_fitting(fit, "sample")
    assert analyzer.submit_kinetics_fitting(fitting_region=region) == ([fit], [])
    verdict = analyzer.postfit_qc_results["sample"]

    for attempted in (False, True):
        if attempted:
            assert analyzer.calculate_leave_one_out_errors() == ([], [fit])
            assert fit.df_fit_loo_details.empty
        for check in (analyzer.check_loo_robustness, analyzer.check_loo_coverage, analyzer.check_loo_influence):
            result = check()["sample"]
            assert result["flag"] == "not_evaluated"
            assert "two fitted curves" in result["reasons"][0]
        combined = analyzer.classify_posterror_qc()["sample"]
        assert combined["flag"] == "not_evaluated" and not combined["checks"]

    fit.calculate_ci95()
    for settings, expected in [({}, "pass"), ({"rss_width_warn": 1}, "warn"),
                               ({"rss_width_warn": 1, "rss_width_fail": 1.0001}, "fail")]:
        analyzer.set_posterror_qc(**settings)
        combined = analyzer.classify_posterror_qc()["sample"]
        assert list(combined["checks"]) == ["rss_precision"]
        assert combined["flag"] == combined["checks"]["rss_precision"]["flag"] == expected
        assert all("LOO" not in reason for reason in combined["reasons"])
    assert analyzer.postfit_qc_results["sample"] is verdict


def test_dissociation_loo_with_one_trace_after_trimming_is_inapplicable():
    t = np.arange(21.)
    times = [t + 25, t[:2] + 50]
    signals = [np.exp(-0.03 * (dt - dt[0])) for dt in times]
    fit = KineticsFitter([t, t], [t, t], [0.1, 0.2], times, signals, trim_time=2)
    fit.fit_one_site_dissociation(time_limit=9, calc_loo=True)
    analyzer = KineticsAnalyzer()
    analyzer.add_fitting(fit, "sample")
    assert fit.df_fit_loo_details.empty
    assert analyzer.check_loo_coverage()["sample"]["flag"] == "not_evaluated"
    assert analyzer.check_loo_influence()["sample"]["flag"] == "not_evaluated"
    assert analyzer.classify_posterror_qc()["sample"]["flag"] == "not_evaluated"


def test_mass_transport_keeps_shared_estimates_with_one_refit_per_group():
    t = np.arange(0, 180.01, 0.5)
    doses = [0.3, 1.5]
    rng = np.random.default_rng(100)
    assoc, disso = [], []
    for dose, ktr, smax in zip(doses, [0.3, 0.6], [4.0, 6.0]):
        a = one_site_mass_transport_association_analytical(t, 0, dose, 0.5, 0.04, ktr, smax)
        d = one_site_mass_transport_dissociation_analytical(t, a[-1], 0.5, 0.04, ktr, smax)
        assoc.append(a + rng.normal(0, 0.002, t.size))
        disso.append(d + rng.normal(0, 0.002, t.size))
    fitter = KineticsFitter([t, t], assoc, doses, [t + 180, t + 180], disso,
                            smax_id=[0, 1], cycle_id=(None, None), name_lst=["a", "b"])
    analyzer = KineticsAnalyzer()
    analyzer.add_fitting(fitter, "sample")
    assert analyzer.submit_kinetics_fitting(fitting_model="one_to_one_mtl", shared_smax=True) == ([fitter], [])

    assert analyzer.calculate_leave_one_out_errors() == ([fitter], [])
    assert len(fitter.Kd_loo) == len(fitter.k_off_loo) == 2
    assert fitter.Kd_loo_std == pytest.approx(np.std(fitter.Kd_loo))
    assert fitter.k_off_loo_std == pytest.approx(np.std(fitter.k_off_loo))
    np.testing.assert_allclose(fitter.ktr_loo, [[0.3], [0.6]], rtol=0.05)
    assert np.isnan(fitter.ktr_loo_means).all()
    assert np.isnan(fitter.ktr_loo_stds).all()
    assert fitter.df_fit_loo.isna().iloc[0].tolist() == [False, False, True, True]
    saved = fitter.fit_results[fitter.active_fit_result]
    assert saved["df_fit_loo"].equals(fitter.df_fit_loo)
    details = fitter.df_fit_loo_details
    assert details["Status"].tolist() == ["success", "success"]
    assert details["Smax_ID"].tolist() == [0, 1]
    np.testing.assert_allclose(details[fitter.df_fit_loo.columns[-2:]],
                               [[np.nan, 0.6], [0.3, np.nan]], rtol=0.05)
    assert saved["df_fit_loo_details"].equals(details)
    coverage = analyzer.check_loo_coverage()["sample"]
    assert coverage["flag"] == "warn" and coverage["omissions"].empty
    assert coverage["parameters"]["Eligible refits"].tolist() == [2, 2, 1, 1]
    assert coverage["parameters"]["Flag"].tolist() == ["pass", "pass", "fail", "fail"]
    assert saved["ktr_loo"] == fitter.ktr_loo
    assert np.isnan(saved["ktr_loo_stds"]).all()


def test_mixed_loo_outcomes_keep_returned_values_without_extra_refits(monkeypatch):
    fitter = _create_loo_fitter()
    calls = []

    def refit(**kwargs):
        doses = kwargs["analyte_conc_lst"]
        calls.append(doses)
        if 1.0 not in doses:
            raise RuntimeError("optimizer did not converge")
        kd = np.nan if 0.2 not in doses else 0.6
        return [kd, 0.03, 5.0], None, None, None

    monkeypatch.setattr("pykingenie.fitter_surface.fit_one_site_assoc_and_disso", refit)
    fitter.one_site_assoc_and_disso_loo()
    assert calls == [[1.0, 3.0], [0.2, 3.0], [0.2, 1.0]]
    details = fitter.df_fit_loo_details
    assert details["Status"].tolist() == ["non_finite", "failed", "success"]
    assert details.at[1, "Reason"] == "RuntimeError: optimizer did not converge"
    np.testing.assert_allclose(details["Kd [µM]"], [np.nan, np.nan, 0.6])
    np.testing.assert_allclose(details["k_off [1/s]"], [0.03, np.nan, 0.03])
    np.testing.assert_allclose(fitter.Kd_loo, [np.nan, 0.6])
    assert np.isnan(fitter.Kd_loo_mean)
    assert fitter.k_off_loo_mean == pytest.approx(0.03)


def test_dissociation_loo_keeps_original_trace_numbers_after_trimming():
    t = np.arange(21.)
    times = [t + 25, t[:2] + 50, t + 75]
    signals = [(i + 1) * np.exp(-0.03 * (dt - dt[0])) for i, dt in enumerate(times)]
    fit = KineticsFitter([t] * 3, [t] * 3, [0.1, 0.2, 0.3], times, signals,
                         trim_time=2, cycle_id=("A", "A", "B"), smax_id=[4, 4, 9])
    fit.fit_one_site_dissociation(time_limit=9, calc_loo=True)
    details = fit.df_fit_loo_details
    assert details["Trace"].tolist() == [1, 3]
    assert details["Cycle_ID"].tolist() == ["A", "B"]
    assert details["Smax_ID"].tolist() == [0, 1]
    assert details["Injection_concentration_micromolar"].tolist() == [0.1, 0.3]
    np.testing.assert_allclose(details["k_off [1/s]"], [0.03, 0.03], rtol=1e-5)


@pytest.mark.parametrize("trim", [0, 2])
def test_wash_refits_preserve_trace_numbers_and_original_amplitudes(trim):
    t = np.arange(61.)
    doses = [0.1, 0.3, 0.5, 1., 2.]
    wash = [s0 * np.exp(-0.04 * t) for s0 in range(1, 6)]
    wash[1][:] = np.nan
    wash[2][:4] = np.nan
    times = [t + 60 for _ in doses]
    times[3][14] = np.inf
    fit = KineticsFitter([t] * 5, [t / 10] * 5, doses, times, wash)
    fit.trim_time = trim
    fit.fit_one_site_dissociation(calc_loo=True)

    np.testing.assert_allclose(fit.fit_params_kinetics.S0, [1, np.nan, 3, 4, 5])
    assert np.isnan(fit.signal_disso_fit[1]).all()
    assert fit.signal_disso_fit[2][0] == pytest.approx(3.)
    assert fit.k_off == pytest.approx(0.04)
    assert fit.df_fit_loo_details.Trace.tolist() == [1, 3, 4, 5]
    assert fit.k_off_loo == pytest.approx([0.04] * 4)
    assert len(fit.compare_saved_fits()) == 1
