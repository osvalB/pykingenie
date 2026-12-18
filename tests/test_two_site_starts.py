# This file contains AI-generated tests.
"""Starting points and amplitude limits of the joint 2:1 kinetic fit."""

import numpy as np
import pytest
from scipy.integrate import solve_ivp

import pykingenie.fitter_surface as surface_module
from pykingenie import KineticsFitter

# Each design has one optimum far from the first start. With that start alone, the
# fitted Kd was about 2.5 to 10 times the simulated value, or sigma was 1.8 times too high.
INDEPENDENT = {
    'mck': dict(Kd=0.0917, k_off=3.39e-4, Rmax_PL=105., Rmax_LPL=205., single_cycle=False,
                doses=[0.0101, 0.0356, 0.126, 0.446, 1.58, 5.59], times=(120, 120, 0)),
    'sck': dict(Kd=0.00151, k_off=1.54e-4, Rmax_PL=101., Rmax_LPL=202., single_cycle=True,
                doses=[0.00218, 0.006, 0.0165, 0.0454], times=(180, 600, 120)),
}
COOPERATIVE = {
    # Without sigma, the first stage pushes Rmax_LPL to its lower limit.
    'vanishing_amplitude': dict(
        Kd=4.33, k_off=0.161, sigma=5.43, Rmax_PL=5.62, Rmax_LPL=11.5, single_cycle=False,
        doses=[0.177, 0.534, 1.62, 4.89], times=(180, 120, 0)),
    # The 1:1 fit overestimates Smax more than 50-fold.
    'inflated_smax_mck': dict(
        Kd=3.0, k_off=0.0464, sigma=17.9, Rmax_PL=58.8, Rmax_LPL=147., single_cycle=False,
        doses=[0.0419, 0.119, 0.339, 0.967], times=(120, 300, 0)),
    'inflated_smax_sck': dict(
        Kd=0.178, k_off=0.11, sigma=14.7, Rmax_PL=16.5, Rmax_LPL=27.5, single_cycle=True,
        doses=[0.0014, 0.00427, 0.013, 0.0397], times=(120, 300, 30)),
    'negative_cooperativity': dict(
        Kd=0.0138, k_off=0.00127, sigma=0.317, Rmax_PL=167., Rmax_LPL=282., single_cycle=False,
        doses=[0.0016, 0.00398, 0.00992, 0.0247, 0.0615, 0.153], times=(120, 900, 0)),
}


def two_site_fitter(design, noise=1e-3):
    """
    Simulate a 2:1 dataset from its rate equations, without the package's solvers.

    Parameters
    ----------
    design : dict
        Kd in µM, k_off in 1/s, optional sigma, Rmax_PL, Rmax_LPL, doses in µM,
        ``single_cycle``, and ``times`` with the association, final dissociation
        and intermediate dissociation durations in seconds.
    noise : float, optional
        Noise standard deviation as a fraction of Rmax_LPL. Default is 0.001.

    Returns
    -------
    KineticsFitter
        Fitter holding the simulated traces, sampled every second.
    """
    k_off, root = design['k_off'], np.sqrt(design.get('sigma', 1.))
    k_on = k_off / design['Kd']
    single_cycle, doses = design['single_cycle'], design['doses']
    association, final, gap = design['times']
    amplitudes = np.array([design['Rmax_PL'], design['Rmax_LPL']])
    rng = np.random.default_rng(0)

    def rates(_, y, dose):
        """Return the rates of the singly and doubly bound fractions."""
        first = 2 * k_on * dose * (1 - y[0] - y[1]) - k_off * y[0]
        second = root * k_on * dose * y[0] - 2 * k_off / root * y[1]
        return [first - second, second]

    traces = {'time_assoc': [], 'assoc': [], 'time_disso': [], 'disso': []}
    start, state = 0., np.zeros(2)
    for i, dose in enumerate(doses):
        if not single_cycle:
            start, state = 0., np.zeros(2)
        wash = gap if single_cycle and i + 1 < len(doses) else final
        for phase, duration, concentration in (('assoc', association, dose), ('disso', wash, 0.)):
            time = start + np.arange(duration + 1.)
            states = solve_ivp(rates, time[[0, -1]], state, t_eval=time, args=(concentration,),
                               method='LSODA', rtol=1e-9, atol=1e-11).y
            traces[f'time_{phase}'].append(time)
            traces[phase].append(amplitudes @ states + rng.normal(0, noise * amplitudes[1], time.size))
            start, state = time[-1], states[:, -1]

    fitter = KineticsFitter(
        traces['time_assoc'], traces['assoc'], doses, traces['time_disso'], traces['disso'],
        smax_id=[0] * len(doses), name_lst=['sample'], is_single_cycle=single_cycle,
        cycle_id=[0] * len(doses) if single_cycle else None)
    fitter.get_steady_state()
    return fitter


def residual(fitter):
    """Return the residual sum of squares of the active joint fit."""
    return sum(np.sum((y - fit) ** 2)
               for signals, fits in ((fitter.assoc_lst, fitter.signal_assoc_fit),
                                     (fitter.disso_lst, fitter.signal_disso_fit))
               for y, fit in zip(signals, fits, strict=True))


@pytest.mark.parametrize('name', INDEPENDENT)
def test_independent_sites_recover_rates_and_improve_on_the_one_site_fit(name):
    design = INDEPENDENT[name]
    fitter = two_site_fitter(design)
    fitter.fit_one_site_assoc_and_disso(shared_smax=True)
    one_site = residual(fitter)
    fitter.fit_two_site_assoc_and_disso(shared_smax=True)

    # The 2:1 model contains the 1:1 fit, so it can never describe the data worse.
    assert residual(fitter) <= one_site * (1 + 1e-9)
    assert fitter.Kd == pytest.approx(design['Kd'], rel=0.1)
    assert fitter.k_off == pytest.approx(design['k_off'], rel=0.1)


@pytest.mark.parametrize('fixed_t0', [True, False])
@pytest.mark.parametrize('name', COOPERATIVE)
def test_cooperative_fit_recovers_sigma_and_keeps_rmax_off_its_limits(name, fixed_t0):
    design = COOPERATIVE[name]
    fitter = two_site_fitter(design)
    fitter.fit_two_site_assoc_and_disso(shared_smax=True, fit_sigma=True, fixed_t0=fixed_t0)

    row = fitter.fit_params_kinetics.iloc[0]
    for column, parameter in (('Kd [µM]', 'Kd'), ('k_off [1/s]', 'k_off'), ('sigma', 'sigma'),
                              ('Rmax_PL', 'Rmax_PL'), ('Rmax_LPL', 'Rmax_LPL')):
        assert row[column] == pytest.approx(design[parameter], rel=0.1), column
    low, high, fit = (np.asarray(v)[-2:] for v in (fitter.low_bounds, fitter.high_bounds, fitter.params))
    assert (fit > 1.05 * low).all() and (fit < 0.95 * high).all()


@pytest.mark.parametrize('name', ['vanishing_amplitude', 'inflated_smax_sck'])
def test_local_rmax_recovers_the_shared_parameters(name):
    design = COOPERATIVE[name]
    fitter = two_site_fitter(design)
    fitter.fit_two_site_assoc_and_disso(shared_smax=False, fit_sigma=True)
    assert len(fitter.fit_params_kinetics) == len(design['doses'])
    for value, parameter in ((fitter.Kd, 'Kd'), (fitter.k_off, 'k_off'), (fitter.params[2], 'sigma')):
        assert value == pytest.approx(design[parameter], rel=0.25), parameter


@pytest.mark.parametrize('failing', [0, 1, 2])
def test_one_failed_start_does_not_fail_the_cooperative_fit(monkeypatch, failing):
    design = COOPERATIVE['vanishing_amplitude']
    fitter = two_site_fitter(design)
    optimize, starts = surface_module.fit_two_site_assoc_and_disso, []

    def sometimes_fail(*args, **kwargs):
        """Fail one of the three cooperative starts."""
        if kwargs['fit_sigma']:
            starts.append(kwargs['initial_parameters'])
            if len(starts) == failing + 1:
                raise RuntimeError('no convergence')
        return optimize(*args, **kwargs)

    monkeypatch.setattr(surface_module, 'fit_two_site_assoc_and_disso', sometimes_fail)
    fitter.fit_two_site_assoc_and_disso(shared_smax=True, fit_sigma=True)
    assert [start[2] for start in starts] == [1., 0.1, 10.]
    # The saved start belongs to the fit that was kept.
    assert list(fitter.p0) in [start for i, start in enumerate(starts) if i != failing]
    assert fitter.Kd == pytest.approx(design['Kd'], rel=0.1)


def test_amplitude_limits_only_widen_around_the_observed_scale():
    bounds = KineticsFitter._two_site_amplitude_bounds
    # A reference near the observed capacity keeps its own lower limit.
    low, high = bounds([50., 100.], [100.])
    assert low == pytest.approx([1., 1.]) and high == pytest.approx([2500., 2500.])
    # An inflated reference lowers the floor, and a vanishing one raises the ceiling.
    low, high = bounds([5000., 1e-6], [100.])
    assert low == pytest.approx([1., 2e-8]) and high == pytest.approx([125000., 2500.])
    # Each capacity uses its own guess. An unusable guess keeps the relative limits.
    low, high = bounds([1., 1., 1., 1.], [np.nan, 10.])
    assert low == pytest.approx([.02, .02, .02, .02]) and high == pytest.approx([25., 25., 250., 250.])
