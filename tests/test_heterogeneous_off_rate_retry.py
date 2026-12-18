"""Regression cases for the final ordered heterogeneous-ligand fit."""
import numpy as np
import pytest

from pykingenie import KineticsAnalyzer, KineticsFitter, fitter_surface as surface


def _two_populations(single_cycle):
    """Generate independent analytical traces for the slow-site and short-wash cases."""
    doses = [.01, .03, .1, .3, 1.]
    koff = np.array([.001 if single_cycle else .0005, .02])
    kd = np.array([.01, .1])
    capacities = np.array([.36, .24])
    rng = np.random.default_rng([158, 8 if single_cycle else 1, 1])
    ta = np.arange(0., 150., 2.)
    td = np.arange(0., 60. if single_cycle else 600., 2.)
    assoc, disso, times_a, times_d = [], [], [], []
    start = np.zeros(2)
    for i, dose in enumerate(doses):
        clock = 210. * i if single_cycle else 0.
        times_a.append(clock + ta)
        times_d.append(clock + 150. + td)
        plateau = capacities * dose / (dose + kd)
        kobs = koff * (1 + dose / kd)
        a = plateau + (start - plateau) * np.exp(-ta[:, None] * kobs)
        end = plateau + (start - plateau) * np.exp(-150. * kobs)
        d = end * np.exp(-td[:, None] * koff)
        assoc.append(a.sum(axis=1) + rng.normal(0., .003, len(ta)))
        disso.append(d.sum(axis=1) + rng.normal(0., .003, len(td)))
        if single_cycle:
            start = end * np.exp(-60. * koff)
    return KineticsFitter(
        times_a, assoc, doses, times_d, disso, smax_id=[0] * 5,
        cycle_id=(0,) * 5 if single_cycle else (None,) * 5,
        cycle_transitions=(None,) + ((2., 0.),) * 4 if single_cycle else None,
        phase_switches=((150., 0.),) * 5,
    )


@pytest.mark.parametrize('single_cycle', [False, True], ids=['slow-site', 'short-wash'])
def test_heterogeneous_retry_keeps_the_selected_fit_and_its_bounds(monkeypatch, single_cycle):
    f = _two_populations(single_cycle)
    analyzer = KineticsAnalyzer()
    analyzer.add_fitting(f, 'sample')
    solve = surface.fit_two_site_heterogeneous_ligand_assoc_and_disso
    attempts = []

    def record(**kwargs):
        result = solve(**kwargs)
        if kwargs.get('order_kd'):
            attempts.append((kwargs, result))
        return result

    monkeypatch.setattr(surface, 'fit_two_site_heterogeneous_ligand_assoc_and_disso', record)
    f.fit_two_site_heterogeneous_ligand_assoc_and_disso()
    assert len(attempts) == 2
    first, retry = (kw for kw, _ in attempts)
    assert first['initial_parameters'] == retry['initial_parameters']
    assert first['high_bounds'] == retry['high_bounds']
    low = np.array(first['low_bounds'])
    low[[1, 3]] /= 10
    np.testing.assert_array_equal(retry['low_bounds'], low)

    # A short wash gives a marginal RSS improvement and must keep the old bound.
    chosen, (fit, cov, assoc, disso) = attempts[0 if single_cycle else 1]
    assert f.low_bounds == chosen['low_bounds']
    np.testing.assert_array_equal(f.params, fit)
    np.testing.assert_array_equal(f.signal_assoc_fit, assoc)
    np.testing.assert_array_equal(f.signal_disso_fit, disso)
    np.testing.assert_allclose(f.fit_params_kinetics_error.iloc[0, :5],
                               100 * np.sqrt(np.diag(cov))[:5] / fit[:5])
    qc = analyzer.classify_kinetics_fits()['sample']
    if single_cycle:
        assert f.k_off1 == pytest.approx(first['low_bounds'][1])
        assert qc['flag'] == 'fail'
        assert any('k_off1' in reason for reason in qc['reasons'])
    else:
        assert first['low_bounds'][1] > .0005
        np.testing.assert_allclose(f.params[:5], [.01, .0005, .1, .02, .6], rtol=.03)
        assert qc['flag'] == 'pass'


@pytest.mark.parametrize('relative_to_floor, residuals, accepted', [
    (1.011, [7, 7], False),  # Outside the trigger range.
    (1.01, [7, 7], True),    # RSS falls from 100 to 98.
    (1., [7, 7, 1], False),  # Exactly 1% improvement.
    (1., [10, 1], False),    # Worse result.
    (1., None, False),       # Failed retry.
])
def test_second_off_rate_trigger_and_strict_rss_cutoff(
        monkeypatch, relative_to_floor, residuals, accepted):
    f = _two_populations(False)
    f.trim_time = 2.
    solve = surface.fit_two_site_heterogeneous_ligand_assoc_and_disso
    bounds = []

    def controlled_fit(**kwargs):
        if not kwargs.get('order_kd'):
            return solve(**kwargs)
        bounds.append(kwargs['low_bounds'])
        retry = len(bounds) == 2
        if retry and residuals is None:
            raise RuntimeError('No convergence on retry')
        params = np.array(kwargs['initial_parameters'])
        params[1] = .01
        params[3] = relative_to_floor * bounds[0][3]
        # Control the RSS on included points. A large residual in the
        # trimmed part of the retry must not affect the decision.
        assoc = [y.copy() for y in f.assoc_lst]
        if retry:
            assoc[0][0] += 1000
            assoc[0][1:1 + len(residuals)] += residuals
        else:
            assoc[0][1] += 10
        return params, np.eye(len(params)), assoc, f.disso_lst

    monkeypatch.setattr(surface, 'fit_two_site_heterogeneous_ligand_assoc_and_disso', controlled_fit)
    f.fit_two_site_heterogeneous_ligand_assoc_and_disso(Kd1_values=[.01], Kd2_values=[.1])
    assert len(bounds) == (2 if relative_to_floor <= 1.01 else 1)
    assert f.low_bounds == bounds[int(accepted)]
