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
