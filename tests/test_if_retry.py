"""The optional induced-fit retry is a start comparison, independent of QC."""
import numpy as np
import pytest

from pykingenie import KineticsFitter
from pykingenie import fitter_surface as surface
from pykingenie.utils.signal_surface import (
    solve_induced_fit_association, solve_induced_fit_dissociation,
)


def _slow_reverse_fit():
    """Five MCK curves whose preliminary grid favours unresolvably fast transitions."""
    concentrations = [0.01, 0.03, 0.1, 0.3, 1.0]
    ta = np.arange(0., 150., 2.)
    td = np.arange(0., 1800., 2.)
    rng = np.random.default_rng([158, 43404, 1])
    tail = np.random.default_rng([158, 43404, 1, 27])
    assoc, disso = [], []
    for dose in concentrations:
        a = solve_induced_fit_association(
            np.append(ta, 150.), dose, 0.2, 0.002, 0.05, 0.0005, smax=0.6)
        d = solve_induced_fit_dissociation(
            td, 0.002, 0.05, 0.0005, s0=a[-1, 0], sP2L=a[-1, 2], smax=0.6)
        assoc.append(a[:-1, 0] + rng.normal(0, 0.003, len(ta)))
        disso.append(d[:, 0] + np.r_[rng.normal(0, 0.003, 300), tail.normal(0, 0.003, 600)])
    return KineticsFitter(
        [ta] * 5, assoc, concentrations, [150 + td] * 5, disso,
        smax_id=[0] * 5, cycle_id=(None,) * 5, phase_switches=((150., 0.),) * 5)


def test_if_retry_recovers_slow_reverse_rate_and_saves_the_winning_fit(monkeypatch):
    f = _slow_reverse_fit()
    original = surface.fit_induced_fit_sites_assoc_and_disso
    attempts = []

    def record(*args, **kwargs):
        result = original(*args, **kwargs)
        if kwargs.get('max_nfev'):
            attempts.append((args[5:8], result))
        return result

    monkeypatch.setattr(surface, 'fit_induced_fit_sites_assoc_and_disso', record)
    f.fit_one_site_if_assoc_and_disso()
    assert len(attempts) == 2
    (first, first_low, _), initial = attempts[0]
    (start, low, high), (fit, cov, assoc, disso, _) = attempts[1]
    assert 2 * sum(first[2:4]) > 1
    assert 2 * sum(start[2:4]) <= 0.1
    assert low[3] < 0.0005 < first_low[3]
    assert f.k_rev == pytest.approx(0.0005, rel=0.1)
    assert f.k_rev < initial[0][3]
    assert (f.p0, f.low_bounds, f.high_bounds) == (start, low, high)
    np.testing.assert_allclose(f.params, fit)
    np.testing.assert_allclose(f.signal_assoc_fit, assoc)
    np.testing.assert_allclose(f.signal_disso_fit, disso)
    np.testing.assert_allclose(f.fit_params_kinetics_error.iloc[0, :4],
                               100 * np.sqrt(np.diag(cov))[:4] / fit[:4])


def test_if_sampling_uses_only_adjacent_measured_points_within_each_phase():
    assoc = [np.array([0., 2., 4., 100., 200.]), np.array([12.])]
    disso = [np.array([300., 302., 302., 303., np.nan])]
    options = {'assoc_mask_lst': [np.array([True, True, True, False, True]), np.array([True])],
               'disso_mask_lst': None}
    assert surface._if_sampling_interval(assoc, disso, options) == 2
    assert surface._if_sampling_interval([np.array([1., 1.])], [],
                                         dict.fromkeys(options)) is None


@pytest.mark.parametrize('rank_deficient, fast', [(True, False), (False, True), (True, True)])
def test_if_retry_uses_first_eligible_untried_grid_point(rank_deficient, fast):
    grid = [(0, .001, .01, None), (1, .1, .1, None), (2, .01, .04, None), (3, .001, .02, None)]
    start = [.1, .02, .1, 1. if fast else .4]
    assert surface._if_retry_start(grid, 1, start, rank_deficient, 2.) == grid[2]
    assert surface._if_retry_start(grid, 1, start, rank_deficient, None) is None
    assert surface._if_retry_start(grid, 4, start, rank_deficient, 2.) is None
    assert surface._if_retry_start(grid, 1, [.1, .02, .1, .4], False, 2.) is None


@pytest.mark.parametrize('retry_outcome', ['failure', 'tie', 'worse'])
def test_if_optional_retry_preserves_first_fit(monkeypatch, retry_outcome):
    f = _slow_reverse_fit()
    original = surface.fit_induced_fit_sites_assoc_and_disso
    attempts = []

    def intercept(*args, **kwargs):
        if not kwargs.get('max_nfev'):
            return original(*args, **kwargs)
        attempts.append(args[5])
        if len(attempts) == 1:
            return original(*args, **kwargs)
        if retry_outcome == 'failure':
            raise RuntimeError('Optional start could not converge')
        return original(*args, **kwargs)

    # Control only the final comparison. The grid still ranks real fits.
    score = f._grid_rss

    def rss(*args):
        if len(args[-1][0]) == len(f.time_disso_lst[0]):
            return 2. if len(attempts) == 2 and retry_outcome == 'worse' else 1.
        return score(*args)

    monkeypatch.setattr(surface, 'fit_induced_fit_sites_assoc_and_disso', intercept)
    monkeypatch.setattr(f, '_grid_rss', rss)
    f.fit_one_site_if_assoc_and_disso()
    assert len(attempts) == 2
    assert f.p0 == attempts[0]


@pytest.mark.parametrize('lost_rank', [False, True])
def test_if_rank_can_trigger_retry_even_with_a_resolved_start(monkeypatch, lost_rank):
    f = _slow_reverse_fit()
    original = surface.fit_induced_fit_sites_assoc_and_disso
    attempts = []

    def control_rank(*args, **kwargs):
        result = original(*args, **kwargs)
        if not kwargs.get('max_nfev'):
            return result
        attempts.append(args[5])
        assert kwargs['_return_rank']
        return *result[:4], len(result[0]) - int(lost_rank)

    # At this sampling interval even the fastest grid pair has (kc + krev) * dt <= 1.
    monkeypatch.setattr(surface, '_if_sampling_interval', lambda *args: 0.05)
    monkeypatch.setattr(surface, 'fit_induced_fit_sites_assoc_and_disso', control_rank)
    f.fit_one_site_if_assoc_and_disso()
    assert len(attempts) == (2 if lost_rank else 1)
