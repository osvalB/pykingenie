"""Regression tests for competing minima in the two-site steady-state fit."""

import numpy as np
import pytest

from pykingenie import KineticsAnalyzer, KineticsFitter
from pykingenie.utils.fitting_surface import fit_steady_state_two_site


@pytest.mark.parametrize("kd, pl, exclude", [(.3, 25., ()), (.6, 38., (4,)), (1., 75., (5,))])
def test_two_site_recovers_exact_solution_on_either_side_of_initial_kd(kd, pl, exclude):
    """An exact feasible fit must beat a second local minimum with nonzero RSS."""
    c = np.array([.01, .03, .1, .3, 1., 3., 10., 30.])
    theta = c / (c + kd)
    signal = 2 * pl * theta * (1 - theta) + 100 * theta**2
    time = np.arange(51.)
    fit = KineticsFitter([time] * len(c), [np.full_like(time, y) for y in signal], c.tolist())
    fit.steady_state_excluded = exclude
    fit.fit_steady_state_two_site()

    np.testing.assert_allclose(fit.params, [kd, pl, 100.], rtol=1e-6)
    assert np.nansum((signal - fit.signal_ss_fit[0])**2) < 1e-10


def test_shared_kd_uses_each_groups_bounded_response_and_handles_blanks():
    """The two amplitude terms of each group have independent bounds."""
    doses = [np.array([0., .01, .03, .1, .3, 1., 3., 10., 30.]), np.array([.1, 1., 10.])]
    params = [.3, 25., 100., 50., 200.]
    signals = []
    for c, pl, lpl in zip(doses, params[1::2], params[2::2]):
        theta = c / (c + params[0])
        signals.append(2 * pl * theta * (1 - theta) + lpl * theta**2)
    signals[0][1] += .005
    for seed in [.05, 2.]:
        fit, cov, predicted = fit_steady_state_two_site(
            signals, doses, [seed, 60., 100., 60., 200.],
            [0., 5., 10., 40., 150.], [1000., 90., 120., 180., 230.])
        assert sum(np.sum((y - pred)**2) for y, pred in zip(signals, predicted)) <= .005**2
        np.testing.assert_allclose(fit, params, rtol=.01)
        assert cov.shape == (5, 5)


@pytest.mark.parametrize("scale", [1., .01, 1e-4, 1e-6])
def test_kd_interval_encloses_both_supported_regions(scale):
    """Two narrow supported Kd regions are separated by an unsupported gap."""
    c = np.array([.01, .03, .1, .3, 1., 3., 10., 30.])
    theta = c / (c + 10.)
    y = 76 * theta * (1 - theta) + 100 * theta**2
    y += np.random.default_rng(482).normal(0, .01, len(c))
    time = np.arange(51.)
    fit = KineticsFitter([time] * len(c), [np.full_like(time, value * scale) for value in y], c.tolist())
    fit.steady_state_excluded = [6]
    fit.fit_steady_state_two_site()

    # Independent least squares gives a cutoff of 0.00037734, RSS 0.000204
    # at Kd=10, 0.01710 at Kd=13 and 0.000129 at Kd=17.895.
    assert fit.Kd_ss == pytest.approx(17.895264, rel=1e-5)
    np.testing.assert_allclose(fit.fit_params_ss[['Kd_min95', 'Kd_max95']].iloc[0],
                               [9.923181, 18.286621], rtol=1e-5)

    regions = fit.df_fit_ci95_details.at[0, '95% CI regions']
    np.testing.assert_allclose(regions, [[9.923181, 10.185051], [17.496034, 18.286621]], rtol=1e-6)
    analyzer = KineticsAnalyzer()
    analyzer.add_fitting(fit, 'sample')
    result = analyzer.check_rss_precision()['sample']
    assert result['flag'] == 'warn'
    assert 'disconnected' in result['reasons'][0]
    assert analyzer.check_rss_precision(rss_width_warn=1.1, rss_width_fail=1.5)['sample']['flag'] == 'fail'


def test_competing_minima_below_a_shared_cutoff_need_no_gap_warning():
    from pykingenie.utils.fitting_surface import _ProfileDiagnostic, _steady_state_profile_limits

    diagnostic = _ProfileDiagnostic()
    limits, blocked = _steady_state_profile_limits(
        lambda kd: ((kd - 1)**2 * (kd - 2)**2, False), 1., (.1, 5.), .1,
        diagnostic=diagnostic, minima=[(0., 1.), (0., 2.)])
    assert not blocked
    assert diagnostic.regions == (tuple(limits),)
    assert limits[0] < 1. < 2. < limits[1]
