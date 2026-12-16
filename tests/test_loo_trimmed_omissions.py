"""LOO omissions must remove observations from a fitted phase."""

import numpy as np
import pandas as pd
import pytest

from pykingenie import KineticsAnalyzer, KineticsFitter
from pykingenie.utils.signal_surface import one_site_association_analytical

from .test_association_identifiability import KD, KOFF, SMAX, series


@pytest.mark.parametrize("count", [2, 5])
def test_joint_only_one_observed_curve_skips_all_loo_checks(count):
    fit = series([.1, .3, .6, 1.2, 2.4][:count], trim_time=2.)
    for traces in (fit.time_assoc_lst, fit.assoc_lst, fit.time_disso_lst, fit.disso_lst):
        traces[1:] = [trace[:2] for trace in traces[1:]]
    fit.fit_one_site_assoc_and_disso()
    analyzer = KineticsAnalyzer()
    analyzer.add_fitting(fit, "sample")
    assert analyzer.check_loo_coverage()["sample"]["flag"] == "not_evaluated"
    assert analyzer.calculate_leave_one_out_errors() == ([], [fit])
    assert fit.df_fit_loo_details.empty and fit.df_fit_loo.isna().all(axis=None)
    for check in (analyzer.check_loo_robustness, analyzer.check_loo_coverage, analyzer.check_loo_influence):
        assert check()["sample"]["flag"] == "not_evaluated"
    assert analyzer.classify_posterror_qc()["sample"]["flag"] == "not_evaluated"
    fit.calculate_ci95()
    assert list(analyzer.classify_posterror_qc()["sample"]["checks"]) == ["rss_precision"]


def test_only_observations_in_the_fitted_phases_count():
    fit = series([.1, .3, .6, 1.2, 2.4], trim_time=2.)
    for traces in (fit.time_assoc_lst, fit.assoc_lst):
        traces[1] = traces[1][:2]
        traces[3] = traces[3][:2]
    for traces in (fit.time_disso_lst, fit.disso_lst):
        traces[1] = traces[1][:2]
        traces[2] = traces[2][:2]
    fit.fit_one_site_association(calc_loo=True)
    assert fit.df_fit_loo_details["Trace"].tolist() == [1, 3, 5]
    fit.fit_one_site_assoc_and_disso(calc_loo=True)
    assert fit.df_fit_loo_details["Trace"].tolist() == [1, 3, 4, 5]
    analyzer = KineticsAnalyzer()
    analyzer.add_fitting(fit, "sample")
    coverage = analyzer.check_loo_coverage()["sample"]["parameters"]
    assert coverage["Eligible refits"].tolist() == [4, 4]


@pytest.mark.parametrize("method", ["fit_one_site_assoc_and_disso", "fit_one_site_association"])
def test_masked_single_cycle_injection_transmits_state_without_an_extra_omission(method):
    doses = [.15, .3, .6, 1.2]
    ta, td, assoc, disso = [], [], [], []
    start = initial = 0.
    for dose, duration in zip(doses, [60, 1, 60, 60]):
        time = np.arange(0., duration + .25, .5)
        y = one_site_association_analytical(time, initial, SMAX, KOFF, KD, dose)
        decay = y[-1] * np.exp(-KOFF * time)
        ta.append(time + start)
        td.append(time + start + duration)
        assoc.append(y)
        disso.append(decay)
        start += 2 * duration
        initial = decay[-1]
    fit = KineticsFitter(ta, assoc, doses, td, disso, cycle_id=[1] * 4, trim_time=2.)
    getattr(fit, method)(calc_loo=True)
    assert fit.df_fit_loo_details["Trace"].tolist() == [1, 3, 4]
    assert fit.df_fit_loo_details["Status"].tolist() == ["success"] * 3
    np.testing.assert_allclose(fit.Kd_loo, [KD] * 3)
    np.testing.assert_allclose(fit.k_off_loo, [KOFF] * 3)


def test_masked_group_members_cannot_supply_transport_rate_estimates(monkeypatch):
    fit = series([.1, .3, .6, 1.2], trim_time=2., smax_id=[0, 0, 1, 2])
    for traces in (fit.time_assoc_lst, fit.assoc_lst, fit.time_disso_lst, fit.disso_lst):
        traces[1] = traces[1][:2]
        traces[3] = traces[3][:2]
    fit.model = "one_site_association_and_dissociation"
    fit.shared_smax = fit.fit_ktr = fit.fixed_t0 = True
    fit.params = np.array([KD, KOFF, 10., 20., 30., SMAX, SMAX, SMAX])
    fit.low_bounds, fit.high_bounds = fit.params / 2, fit.params * 2
    fit.fit_params_kinetics = pd.DataFrame([fit.params])

    def refit(**kwargs):
        return kwargs["initial_parameters"], None, None, None

    monkeypatch.setattr("pykingenie.fitter_surface.fit_one_site_assoc_and_disso_ktr", refit)
    fit.calc_leave_one_out_errors()
    assert fit.ktr_loo == [[10.], [20.], []]
    analyzer = KineticsAnalyzer()
    analyzer.add_fitting(fit, "sample")
    table = analyzer.check_loo_coverage()["sample"]["parameters"]
    assert table["Eligible refits"].tolist() == [2, 2, 1, 1, 0]
