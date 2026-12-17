"""Blank controls cannot replicate information about kinetic rates."""

import pytest

from pykingenie import KineticsAnalyzer
from .test_association_identifiability import series


@pytest.mark.parametrize("count", [1, 4])
@pytest.mark.parametrize("explicit", [False, True])
def test_independent_blanks_leave_only_one_informative_curve(count, explicit):
    fit = series([0.] * count + [1.])
    if not explicit:
        fit.cycle_id = None
    analyzer = KineticsAnalyzer()
    analyzer.add_fitting(fit, "sample")
    fit.fit_one_site_assoc_and_disso(shared_smax=True, calc_loo=True)
    assert fit.df_fit_loo_details.empty
    assert analyzer.classify_posterror_qc()["sample"]["flag"] == "not_evaluated"


@pytest.mark.parametrize("method", ["fit_one_site_association", "fit_one_site_assoc_and_disso"])
def test_blank_filter_preserves_original_trace_numbers(method):
    fit = series([.1, 0., .3, .6])
    getattr(fit, method)(shared_smax=True, calc_loo=True)
    assert fit.df_fit_loo_details.Trace.tolist() == [1, 3, 4]


def test_zero_concentration_can_measure_carryover():
    fit = series([0., .3, 0., .6], linked=True)
    assert fit._loo_omissions() == [1, 2, 3]
    fit.initial_state_traces = (0,)
    assert fit._loo_omissions() == [0, 1, 2, 3]


@pytest.mark.parametrize("explicit", [False, True])
def test_leading_linked_blanks_cannot_make_one_positive_pass_loo(explicit):
    fit = series([0.] * 5 + [.15], linked=True, trim_time=2.)
    if not explicit:
        fit.cycle_id = None
    fit.assoc_lst[2] += 1.e-5  # measurement noise cannot create modeled binding
    analyzer = KineticsAnalyzer()
    analyzer.add_fitting(fit, "sample")
    fit.fit_one_site_assoc_and_disso(calc_loo=True)
    assert fit.df_fit_loo_details.empty
    assert analyzer.classify_posterror_qc()["sample"]["flag"] == "not_evaluated"


def test_association_blanks_do_not_hide_failed_positive_omissions():
    fit = series([0.] * 9 + [.15, .6], linked=True, trim_time=2.)
    analyzer = KineticsAnalyzer()
    analyzer.add_fitting(fit, "sample")
    fit.fit_one_site_association(calc_loo=True)
    assert fit.df_fit_loo_details.Trace.tolist() == [10, 11]
    # The first positive exposure leaves a predictable response on the
    # last injection. The leading blanks supply no additional refits.
    assert fit.df_fit_loo_details.Status.tolist() == ["success", "insufficient_information"]
    assert fit.Kd_loo == pytest.approx([0.6])
    assert analyzer.check_loo_coverage()["sample"]["flag"] == "fail"


def test_zero_dose_eligibility_resets_per_cycle_and_respects_restarts():
    fit = series([.1, 0., 0., 0., 0., 0., .6], linked=True)
    fit.cycle_id = (1, 1, 1, 2, 2, 2, 2)
    assert fit._loo_omissions() == [0, 1, 2, 6]
    fit.initial_state_traces = (4,)
    assert fit._loo_omissions() == [0, 1, 2, 4, 5, 6]


def test_temporal_gap_creates_an_unknown_start_and_a_recorded_link_restores_continuity():
    fit = series([0., 0., 0., .15, .6], linked=True)
    for times in (fit.time_assoc_lst, fit.time_disso_lst):
        for t in times[1:]:
            t += 10.
    assert fit._loo_omissions() == [1, 2, 3, 4]
    fit.cycle_transitions = (None, (10., 0.), None, None, None)
    assert fit._loo_omissions() == [3, 4]


def test_masked_exposure_can_supply_a_zero_dose_start():
    fit = series([0., .15, 0., .6], linked=True, trim_time=2.)
    for values in (fit.time_assoc_lst, fit.assoc_lst, fit.time_disso_lst, fit.disso_lst):
        values[1] = values[1][:2]
    fit.cycle_transitions = (None, None, (11.6, 0.), None)
    assert fit._loo_omissions() == [2, 3]
