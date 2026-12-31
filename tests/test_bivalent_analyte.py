# This file is AI generated.
import numpy as np
import pandas as pd
import pytest
from scipy.integrate import solve_ivp

from pykingenie.fitter_surface import KineticsFitter
from pykingenie.main import KineticsAnalyzer
from pykingenie.utils.fitting_surface import _bivalent_kd2_ci95, fit_bivalent_analyte_assoc_and_disso
from pykingenie.utils.math import get_desired_rss, get_rss
from pykingenie.utils.signal_surface import (
    ode_bivalent_analyte,
    solve_bivalent_analyte_association,
    solve_bivalent_analyte_dissociation,
    one_site_association_analytical,
)

TRUTH = dict(Kd1=2.0, koff1=0.05, ka2=0.002, kd2=0.01, Rmax=40.0)
CONCS = [0.5, 2.0, 8.0, 16.0]
TIME_ASSOC = np.arange(0, 180.1, 2.0)
TIME_DISSO = np.arange(182, 500.1, 2.0)
# Small grid that contains a start near the truth, to keep the tests fast
COARSE_GRID = dict(ka2_rmax_values=[0.01, 0.1, 1.0], kd2_factors=[1.0], koff1_factors=[1.0, 10.0])


def _simulate(p=TRUTH, noise=0.0, seed=0, rmax_values=None, single_cycle=False,
              concentrations=CONCS, time_assoc=TIME_ASSOC, time_disso=TIME_DISSO, t0=0.):
    rng = np.random.default_rng(seed)
    t_assoc_lst, t_disso_lst, assoc_lst, disso_lst = [], [], [], []
    x0, offset = (0.0, 0.0), 0.0
    for i, conc in enumerate(concentrations):
        rmax = p['Rmax'] if rmax_values is None else rmax_values[i]
        if not single_cycle:
            x0 = (0.0, 0.0)
        assoc = solve_bivalent_analyte_association(time_assoc, conc, p['Kd1'], p['koff1'],
                                                   p['ka2'], p['kd2'], rmax, *x0, t0=t0)
        disso = solve_bivalent_analyte_dissociation(time_disso, p['koff1'], p['ka2'], p['kd2'],
                                                    rmax, *assoc[-1, 1:])
        x0 = tuple(disso[-1, 1:])
        assoc_lst.append(assoc[:, 0] + rng.normal(0, noise, time_assoc.size))
        disso_lst.append(disso[:, 0] + rng.normal(0, noise, time_disso.size))
        t_assoc_lst.append(time_assoc + offset)
        t_disso_lst.append(time_disso + offset)
        if single_cycle:
            offset += time_disso[-1] + 2.0
    return t_assoc_lst, assoc_lst, t_disso_lst, disso_lst


def _fitter(smax_id=None, single_cycle=False, trim_time=0, steady_state=True,
            concentrations=CONCS, **sim_kwargs):
    t_assoc_lst, assoc_lst, t_disso_lst, disso_lst = _simulate(
        single_cycle=single_cycle, concentrations=concentrations, **sim_kwargs)
    fitter = KineticsFitter(
        time_assoc_lst=t_assoc_lst,
        association_signal_lst=assoc_lst,
        lig_conc_lst=concentrations,
        time_diss_lst=t_disso_lst,
        dissociation_signal_lst=disso_lst,
        smax_id=smax_id,
        name_lst=['bivalent'],
        is_single_cycle=single_cycle,
        trim_time=trim_time,
    )
    if steady_state:
        fitter.get_steady_state()
    return fitter


def _assert_recovered(fitter, p=TRUTH, rtol=0.02):
    for value, key in zip(fitter.params[:4], ['Kd1', 'koff1', 'ka2', 'kd2']):
        assert np.isclose(value, p[key], rtol=rtol), (key, value, p[key])


# Solver

def test_without_second_arm_is_one_to_one_with_half_kd():
    # ka2 = 0: two equivalent arms give kon = 2 * ka1 and Kd = Kd1 / 2
    t = np.linspace(0, 200, 101)
    sol = solve_bivalent_analyte_association(t, 3.0, 2.0, 0.05, 0.0, 0.01, 40.0)
    expected = one_site_association_analytical(t, 0, 40.0, 0.05, 1.0, 3.0)
    np.testing.assert_allclose(sol[:, 0], expected, atol=1e-5)
    assert np.allclose(sol[:, 2], 0)


def test_matches_reference_integration_and_conserves_ligand():
    t = np.linspace(0, 300, 61)
    Kd1, koff1, ka2, kd2, rmax, conc = 2.0, 0.05, 0.01, 0.01, 40.0, 4.0
    sol = solve_bivalent_analyte_association(t, conc, Kd1, koff1, ka2, kd2, rmax)

    ref = solve_ivp(ode_bivalent_analyte, (0, 300), [0.0, 0.0], t_eval=t, method='Radau',
                    args=(koff1 / Kd1, koff1, ka2, kd2, conc, rmax), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(sol[:, 1], ref.y[0], atol=1e-5)
    np.testing.assert_allclose(sol[:, 2], ref.y[1], atol=1e-5)
    np.testing.assert_allclose(sol[:, 0], sol[:, 1] + sol[:, 2])

    free_ligand = rmax - sol[:, 1] - 2 * sol[:, 2]
    assert np.all(free_ligand >= -1e-8)


def test_t0_shift_and_dissociation_decay():
    t = np.linspace(0, 100, 51)
    shifted = solve_bivalent_analyte_association(t, 4.0, 2.0, 0.05, 0.01, 0.01, 40.0, t0=10)
    assert np.allclose(shifted[t < 10], 0)
    unshifted = solve_bivalent_analyte_association(t[t >= 10] - 10, 4.0, 2.0, 0.05, 0.01, 0.01, 40.0)
    np.testing.assert_allclose(shifted[t >= 10], unshifted, atol=1e-6)

    disso = solve_bivalent_analyte_dissociation(t, 0.05, 0.01, 0.01, 40.0, *shifted[-1, 1:])
    assert np.isclose(disso[0, 0], shifted[-1, 0])
    assert np.all(np.diff(disso[:, 0]) < 0)


def test_solver_failure_raises(monkeypatch):
    import pykingenie.utils.signal_surface as ss

    def failed_odeint(fun, y0, t, **kwargs):
        return np.zeros((len(t), 2)), {'message': 'Excess work done on this call.'}

    monkeypatch.setattr(ss, 'odeint', failed_odeint)
    with pytest.raises(RuntimeError):
        solve_bivalent_analyte_association(np.linspace(0, 10, 5), 1.0, 1.0, 0.1, 0.01, 0.01, 10.0)


# Fitting

def test_fit_recovers_parameters():
    fitter = _fitter(noise=0.05)
    fitter.fit_bivalent_analyte_assoc_and_disso(**COARSE_GRID)

    assert fitter.model == 'bivalent_analyte_association_and_dissociation'
    _assert_recovered(fitter)
    assert np.isclose(fitter.Smax[0], TRUTH['Rmax'], rtol=0.02)
    assert fitter.low_bounds[4] == pytest.approx(fitter.p0[4] / 10)
    assert fitter.C50 == fitter.get_C50() == fitter.Kd1 / 2
    assert fitter.C50 == pytest.approx(1.0, rel=0.02)
    # Without second-arm binding, C50 gives half occupancy at any capacity.
    for rmax in (10.0, 40.0):
        response = solve_bivalent_analyte_association(
            [0, 1000], fitter.C50, fitter.Kd1, fitter.k_off1, 0, fitter.k_d2, rmax)
        assert response[-1, 1] == pytest.approx(rmax / 2)
    assert isinstance(fitter.C50_surface, float)
    assert fitter.C50_surface == pytest.approx(0.2, rel=0.05)

    df = fitter.fit_params_kinetics
    for col in ['Kd1 [µM]', 'k_off1 [1/s]', 'k_a2 [1/(signal·s)]', 'k_d2 [1/s]', 'Rmax',
                '(Derived) k_on1 [1/µM/s]', '(Derived) Kd2 [signal]']:
        assert col in df.columns
    assert np.isclose(df['(Derived) k_on1 [1/µM/s]'].iloc[0], fitter.k_off1 / fitter.Kd1)
    assert np.isclose(df['(Derived) Kd2 [signal]'].iloc[0], fitter.k_d2 / fitter.k_a2)

    grid = fitter.bivalent_analyte_grid_search
    assert isinstance(grid, pd.DataFrame)
    assert len(grid) == 6
    assert list(grid.columns) == ['koff1_start', 'ka2_value', 'kd2_value', 'rss']

    assert 'bivalent_analyte_association_and_dissociation' in fitter.fit_results


def test_restore_and_clear_bivalent_outputs_across_models():
    fitter = _fitter(noise=0.05, rmax_values=[32.0, 38.0, 42.0, 48.0])
    fitter.fit_bivalent_analyte_assoc_and_disso(shared_smax=True, **COARSE_GRID)
    model = fitter.active_fit_result
    shared = fitter.params[2:4].copy()
    shared_c50 = fitter.Kd1 / 2
    shared_surface = fitter.C50_surface
    fitter.save_fit_result('shared')
    fitter.fit_bivalent_analyte_assoc_and_disso(shared_smax=False, **COARSE_GRID)
    local = fitter.params[2:4].copy()
    assert not np.allclose(shared, local)
    assert fitter.get_C50('shared') == shared_c50
    assert fitter.get_C50(model) == fitter.Kd1 / 2
    assert fitter.compare_saved_fits('shared').iloc[0]['C50_surface'] == shared_surface

    def check_restored_rates(shared_smax, expected):
        fitter.restore_fit_result(model, shared_smax=shared_smax)
        np.testing.assert_array_equal(fitter.params[2:4], expected)
        np.testing.assert_array_equal([fitter.k_a2, fitter.k_d2], expected)
        assert (fitter.fit_params_kinetics['k_a2 [1/(signal·s)]'] == fitter.k_a2).all()
        assert (fitter.fit_params_kinetics['k_d2 [1/s]'] == fitter.k_d2).all()

    check_restored_rates(True, shared)
    assert fitter.C50 == shared_c50
    assert fitter.C50_surface == shared_surface
    fitter.fit_one_site_assoc_and_disso()
    assert not hasattr(fitter, 'k_a2') and not hasattr(fitter, 'k_d2')
    assert fitter.C50 == fitter.Kd
    assert fitter.C50_surface is None
    comparison = fitter.compare_saved_fits(['shared', fitter.active_fit_result], sort_by='BIC')
    assert comparison.loc['shared', 'C50'] == shared_c50
    assert comparison.loc['shared', 'C50_surface'] == shared_surface
    assert pd.isna(comparison.loc[fitter.active_fit_result, 'C50_surface'])
    check_restored_rates(False, local)
    np.testing.assert_allclose(fitter.C50_surface, fitter.Kd1 / (2 + fitter.Smax * local[0] / local[1]))
    fitter.clear_fittings()
    assert not hasattr(fitter, 'k_a2') and not hasattr(fitter, 'k_d2')
    assert fitter.C50 is fitter.C50_surface is None


def test_fit_strong_avidity():
    p = {**TRUTH, 'ka2': 0.05, 'kd2': 0.005}
    fitter = _fitter(p=p, noise=0.05)
    fitter.fit_bivalent_analyte_assoc_and_disso(
        ka2_rmax_values=[0.1, 1.0, 10.0], kd2_factors=[1.0], koff1_factors=[1.0, 10.0, 100.0])
    _assert_recovered(fitter, p, rtol=0.05)


def test_fit_rmax_per_curve_and_t0():
    rmax_values = [38.0, 40.0, 42.0, 39.0]
    fitter = _fitter(rmax_values=rmax_values)
    fitter.fit_bivalent_analyte_assoc_and_disso(shared_smax=False, fixed_t0=False, **COARSE_GRID)
    _assert_recovered(fitter)
    np.testing.assert_allclose(fitter.Smax, rmax_values, rtol=0.02)
    assert isinstance(fitter.C50, float)
    assert fitter.C50 == fitter.get_C50(midpoint='proteins') == fitter.Kd1 / 2
    # At each midpoint AL + 2 AL2 occupies half the surface at equilibrium.
    for conc, rmax in zip(fitter.C50_surface, fitter.Smax, strict=True):
        al = conc * rmax / fitter.Kd1
        al2 = (rmax / 2 - al) / 2
        rates = ode_bivalent_analyte(0, [al, al2], fitter.k_off1 / fitter.Kd1,
                                     fitter.k_off1, fitter.k_a2, fitter.k_d2, conc, rmax)
        np.testing.assert_allclose(rates, 0, atol=1e-12)
    saved = fitter.C50_surface.copy()
    comparison = fitter.compare_saved_fits()
    assert comparison['C50'].iloc[0] == fitter.C50
    compared = comparison['C50_surface'].iloc[0]
    np.testing.assert_array_equal(compared, saved)
    compared[0] = -1
    np.testing.assert_array_equal(fitter.compare_saved_fits()['C50_surface'].iloc[0], saved)
    fitter.C50_surface[0] = -1
    fitter.restore_fit_result(fitter.active_fit_result)
    np.testing.assert_array_equal(fitter.C50_surface, saved)
    assert any(col.startswith('t0') for col in fitter.fit_params_kinetics.columns)


def test_small_local_rmax_recovers_bivalent_rates_and_profile_intervals():
    # The shared grid estimate is much larger than the capacity of the first trace.
    rmax_values = [1.0, 40.0, 40.0, 40.0]
    fitter = _fitter(concentrations=[0.5, 1.0, 2.0, 4.0], rmax_values=rmax_values, noise=0.01,
                     time_assoc=np.arange(0.0, 61.0, 2.0), time_disso=np.arange(62.0, 121.0, 4.0))
    fitter.fit_bivalent_analyte_assoc_and_disso(shared_smax=False, **COARSE_GRID)

    _assert_recovered(fitter)
    np.testing.assert_allclose(fitter.Smax, rmax_values, rtol=0.02)
    assert np.isfinite(fitter.fit_params_kinetics_error['Rmax']).all()
    assert np.isfinite(fitter.fit_params_kinetics_correlation.to_numpy()).all()
    rmax_start = np.asarray(fitter.p0[4:])
    np.testing.assert_allclose(fitter.low_bounds[4:], np.finfo(float).eps * rmax_start)
    np.testing.assert_allclose(fitter.high_bounds[4:], 10 * rmax_start)

    fitter.calculate_ci95()
    ci = fitter.fit_params_kinetics_ci95
    estimates = [*fitter.params[:4], fitter.k_d2 / fitter.k_a2]
    assert np.isfinite(ci[['95% CI lower', '95% CI upper']]).all().all()
    assert (ci['95% CI lower'] < estimates).all()
    assert (ci['95% CI upper'] > estimates).all()


# Added with AI assistance.
@pytest.mark.parametrize('profile', [False, True])
def test_unresolved_local_rmax_masks_only_its_own_covariance(profile, monkeypatch):
    import pykingenie.utils.fitting_surface as surface

    capacities = [1e-14, 40., 40., 40.]
    ta, assoc, td, disso = _simulate(rmax_values=capacities)
    # Opposite errors at the same time give nonzero RSS without favoring a t0 shift.
    ta[1] = np.r_[ta[1][0], ta[1]]
    assoc[1] = np.r_[-0.001, 0.001, assoc[1][1:]]
    rates = [TRUTH['Kd1'], TRUTH['koff1'], TRUTH['ka2'], TRUTH['kd2']]
    options = {}
    if profile:
        # Holding the second-arm ratio removes kd2. Two fitted t0s precede
        # Rmax and the unobservable initial state of trace 0 follows it.
        options = dict(Kd2_value=rates[3] / rates[2], fixed_t0=False, fit_initial_state_at=0)
        rates = rates[:3] + [0., 0.]
    p0 = rates + capacities
    lower = [1e-16 if x else -0.1 for x in p0]

    def fit():
        return fit_bivalent_analyte_assoc_and_disso(
            assoc, ta, CONCS, disso, td, p0, lower, [100.] * len(p0),
            smax_idx=[0, 0, 1, 1], shared_smax=False, **options,
        )

    # Compare against the same fit using the original SciPy covariance.
    original = surface.curve_fit_log_scale

    def without_mask(*args, local_smax=None, **kwargs):
        return original(*args, **kwargs)

    params, cov, *_ = fit()
    monkeypatch.setattr(surface, 'curve_fit_log_scale', without_mask)
    reference, expected, *_ = fit()
    np.testing.assert_array_equal(params, reference)
    assert len(params) == len(p0) + (2 if profile else 0)
    unresolved = len(rates)
    assert 0 < params[unresolved] < 1e-12
    assert np.isfinite(expected).all()
    assert (np.diag(expected)[unresolved + 1:unresolved + 4] > 0).all()
    expected[unresolved, :] = expected[:, unresolved] = np.nan
    np.testing.assert_array_equal(cov, expected)


@pytest.mark.parametrize("shift", [-0.2, 0.2])
def test_bivalent_fit_recovers_onset_in_standard_range(shift):
    fit = _fitter(t0=shift)
    fit.fit_bivalent_analyte_assoc_and_disso(fixed_t0=False, **COARSE_GRID)
    assert (fit.low_bounds[4], fit.high_bounds[4]) == (-0.25, 0.25)
    assert fit.params[4] == pytest.approx(shift, abs=1e-5)
    _assert_recovered(fit)


def test_bivalent_ci_preserves_saved_timing_including_derived_kd2(monkeypatch):
    from pykingenie.utils import fitting_surface
    from .test_asymmetric_ci95 import capture_resolved_profiles

    # Keep enough association data for the steady-state search to expand its
    # bounds, but shorten both phases to speed up the five profile refits.
    fit = _fitter(t0=0.06, noise=0.01, trim_time=1.,
                  time_assoc=np.arange(0., 61., 2.), time_disso=np.arange(62., 91., 2.))
    fit.fit_bivalent_analyte_assoc_and_disso(fixed_t0=False, **COARSE_GRID)
    fit.low_bounds[4], fit.high_bounds[4] = -0.01, 0.1
    monkeypatch.setattr(fitting_surface, "_KINETIC_BOUND_FACTORS", (5,))
    resolved = capture_resolved_profiles(monkeypatch)
    fit.calculate_ci95()
    assert len(resolved) == 5  # Four native rates/affinities and derived Kd2.
    for (lower, upper), _, _ in resolved:
        assert (lower[4], upper[4]) == (-0.01, 0.1)
        assert upper[-1] == pytest.approx(5 * fit.high_bounds[-1])

    kd2 = fit.fit_params_kinetics_ci95.set_index("Parameter").loc["(Derived) Kd2 [signal]"]
    assert kd2["95% CI lower"] < fit.k_d2 / fit.k_a2 < kd2["95% CI upper"]


def test_fit_shared_t0_without_steady_state():
    fitter = _fitter(steady_state=False)
    fitter.fit_bivalent_analyte_assoc_and_disso(fixed_t0=False, **COARSE_GRID)
    _assert_recovered(fitter)
    assert abs(fitter.fit_params_kinetics['t0'].iloc[0]) < 0.01


def test_fit_with_known_kd_ss_and_no_smax_guesses():
    # A preset steady-state Kd skips the steady-state fit, so the Smax guesses
    # still have to be computed
    fitter = _fitter(steady_state=False)
    fitter.Kd_ss = 1.0
    fitter.fit_bivalent_analyte_assoc_and_disso(**COARSE_GRID)
    assert fitter.smax_guesses_unq is not None
    _assert_recovered(fitter)


def test_fit_function_default_smax_index():
    from pykingenie.utils.fitting_surface import fit_bivalent_analyte_assoc_and_disso

    t_assoc_lst, assoc_lst, t_disso_lst, disso_lst = _simulate()
    p = TRUTH
    # Without smax_idx, each curve gets its own Rmax
    p0 = [p['Kd1'], p['koff1'], p['ka2'], p['kd2']] + [p['Rmax']] * len(CONCS)
    params, _, fit_assoc, _ = fit_bivalent_analyte_assoc_and_disso(
        assoc_lst, t_assoc_lst, CONCS, disso_lst, t_disso_lst,
        p0, [x / 10 for x in p0], [x * 10 for x in p0])
    assert len(params) == 4 + len(CONCS)
    np.testing.assert_allclose(fit_assoc[-1], assoc_lst[-1], atol=1e-4)


@pytest.mark.parametrize(("traces", "state_values", "error"), [
    (len(CONCS), [], "fit_initial_state_at"),
    ((0, 0), [], "distinct association traces"),
    ((0, 1), [0.3, 0.5], "complete initial-state block"),
])
def test_fit_rejects_invalid_initial_state_setup(traces, state_values, error):
    from pykingenie.utils.fitting_surface import fit_bivalent_analyte_assoc_and_disso

    t_assoc_lst, assoc_lst, t_disso_lst, disso_lst = _simulate()
    p0 = [TRUTH['Kd1'], TRUTH['koff1'], TRUTH['ka2'], TRUTH['kd2'], TRUTH['Rmax'], *state_values]
    with pytest.raises(ValueError, match=error):
        fit_bivalent_analyte_assoc_and_disso(
            assoc_lst, t_assoc_lst, CONCS, disso_lst, t_disso_lst,
            p0, [x / 10 for x in p0], [x * 10 for x in p0],
            smax_idx=[0] * len(CONCS), fit_initial_state_at=traces)


def test_initial_occupancy_guess():
    from pykingenie.utils.fitting_surface import _initial_occupancy_guess

    signals = [np.array([0.0, 1.0]), np.array([20.0, 30.0])]
    # The first retained point of the trace, as a fraction of the capacity
    assert _initial_occupancy_guess(signals, None, 1, 40.0) == 0.5
    assert _initial_occupancy_guess(signals, [None, [False, True]], 1, 40.0) == 0.75
    # Clipped to (0.01, 0.99)
    assert _initial_occupancy_guess(signals, None, 1, 10.0) == 0.99
    # Half occupied when there is no point to read or no capacity
    assert _initial_occupancy_guess(signals, [None, [False, False]], 1, 40.0) == 0.5
    assert _initial_occupancy_guess(signals, None, 1, 0.0) == 0.5


def test_fit_single_cycle_and_trim():
    fitter = _fitter(single_cycle=True)
    fitter.fit_bivalent_analyte_assoc_and_disso(**COARSE_GRID)
    _assert_recovered(fitter)

    fitter = _fitter(trim_time=4)
    fitter.fit_bivalent_analyte_assoc_and_disso(**COARSE_GRID)
    _assert_recovered(fitter)


def test_final_fits_start_from_distinct_ka2_kd2_pairs(monkeypatch):
    import pykingenie.fitter_surface as fs

    original = fs.fit_bivalent_analyte_assoc_and_disso
    final_starts = []

    def record(*args, **kwargs):
        if not kwargs.get('fixed_ka2', False):
            final_starts.append(tuple(args[5][2:4]))
        return original(*args, **kwargs)

    monkeypatch.setattr(fs, 'fit_bivalent_analyte_assoc_and_disso', record)
    fitter = _fitter(noise=0.05)
    # Two k_off1 starts per (k_a2, k_d2) pair often converge to the same grid point
    fitter.fit_bivalent_analyte_assoc_and_disso(n_starts=3, **COARSE_GRID)
    assert len(final_starts) == 3
    assert len(set(final_starts)) == 3


def test_fit_fast_kd1_slow_kd2():
    # Fast first arm held by a slow second arm: the observed dissociation is
    # hundreds of times slower than k_off1 (the Duke CH31/CH505 well 7 regime)
    p = dict(Kd1=28.0, koff1=0.08, ka2=1.3e-4, kd2=7.6e-5, Rmax=550.0)
    fitter = _fitter(p=p, noise=0.5)
    fitter.fit_bivalent_analyte_assoc_and_disso(
        ka2_rmax_values=[0.01, 0.1], kd2_factors=[0.1, 1.0], koff1_factors=[1.0, 1000.0])
    _assert_recovered(fitter, p, rtol=0.05)


def test_fit_leave_one_out():
    fitter = _fitter(noise=0.05)
    fitter.fit_bivalent_analyte_assoc_and_disso(calc_loo=True, **COARSE_GRID)
    for name in ['Kd1', 'k_off1', 'k_a2', 'k_d2']:
        assert len(getattr(fitter, f'{name}_loo')) == len(CONCS)
        assert np.isclose(getattr(fitter, f'{name}_loo_mean'), getattr(fitter, name), rtol=0.05)
    assert isinstance(fitter.df_fit_loo, pd.DataFrame)

    # The generic dispatch runs the same calculation
    fitter.calc_leave_one_out_errors()
    assert np.isclose(fitter.Kd1_loo_mean, fitter.Kd1, rtol=0.05)


@pytest.mark.parametrize(('shared_smax', 'fixed_t0', 'trim_time'), [(True, True, 0), (False, False, 4)])
def test_single_cycle_leave_one_out_recovers_rates_after_missing_injection(shared_smax, fixed_t0, trim_time):
    p = {**TRUTH, 'ka2': 0.01}
    concentrations = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0]
    fitter = _fitter(p=p, single_cycle=True, trim_time=trim_time, concentrations=concentrations,
                     time_assoc=np.arange(0., 91., 2), time_disso=np.arange(92., 111., 2))
    assert fitter.assoc_lst[1][0] > 10.0

    fitter.fit_bivalent_analyte_assoc_and_disso(
        shared_smax=shared_smax, fixed_t0=fixed_t0, calc_loo=True, **COARSE_GRID)

    for name, key in [('Kd1', 'Kd1'), ('k_off1', 'koff1'), ('k_a2', 'ka2'), ('k_d2', 'kd2')]:
        values = getattr(fitter, f'{name}_loo')
        assert len(values) == len(concentrations)
        np.testing.assert_allclose(values, p[key], rtol=0.01)


def test_grid_failure_raises(monkeypatch):
    import pykingenie.fitter_surface as fs

    def fail(*args, **kwargs):
        raise RuntimeError('solver failed')

    fitter = _fitter()
    monkeypatch.setattr(fs, 'fit_bivalent_analyte_assoc_and_disso', fail)
    with pytest.raises(RuntimeError):
        fitter.fit_bivalent_analyte_assoc_and_disso(**COARSE_GRID)


def test_final_fit_failure_raises_and_loo_skips_failed_fits(monkeypatch):
    import pykingenie.fitter_surface as fs

    original = fs.fit_bivalent_analyte_assoc_and_disso

    def fail_without_fixed_ka2(*args, **kwargs):
        if not kwargs.get('fixed_ka2', False):
            raise RuntimeError('solver failed')
        return original(*args, **kwargs)

    fitter = _fitter()
    monkeypatch.setattr(fs, 'fit_bivalent_analyte_assoc_and_disso', fail_without_fixed_ka2)
    with pytest.raises(RuntimeError, match='solver failed'):
        fitter.fit_bivalent_analyte_assoc_and_disso(**COARSE_GRID)

    # A fitted model whose leave-one-out refits all fail gives empty estimates
    monkeypatch.setattr(fs, 'fit_bivalent_analyte_assoc_and_disso', original)
    fitter.fit_bivalent_analyte_assoc_and_disso(**COARSE_GRID)
    monkeypatch.setattr(fs, 'fit_bivalent_analyte_assoc_and_disso', fail_without_fixed_ka2)
    fitter.bivalent_analyte_assoc_and_disso_loo()
    assert len(fitter.Kd1_loo) == 0
    assert fitter.df_fit_loo.isna().all(axis=None)
    saved = fitter.fit_results[fitter.active_fit_result]
    for name in ['Kd1', 'k_off1', 'k_a2', 'k_d2']:
        assert saved[f'{name}_loo'] == []
        assert np.isnan(saved[f'{name}_loo_mean'])
        assert np.isnan(saved[f'{name}_loo_std'])


def test_bivalent_crossover_only_exceeds_tolerance_after_the_loss_cutoff():
    """A genuine crossover during dissociation need not block kinetic fitting."""
    fit = _fitter(p=dict(Kd1=0.2, koff1=0.1, ka2=0.3, kd2=0.002, Rmax=0.15),
                  concentrations=[5.0, 0.5556], time_assoc=np.linspace(0, 90, 451),
                  time_disso=np.linspace(90, 270, 901), smax_id=[0, 0])
    analyzer = KineticsAnalyzer()
    analyzer.add_fitting(fit, 'bivalent')
    high, low = fit.disso_lst
    assert high[0] > low[0] and high[50] < low[50]
    assert np.median(high[:451] - 0.88 * low[:451]) < 0  # Previous half-duration window.
    result = analyzer.check_dose_order_inversion()['bivalent']
    assert result['flag'] == 'pass'
    assert result['window_end_seconds'] == pytest.approx(12.2)


def test_bivalent_highest_dose_rise_can_be_missed_at_coarse_cadence():
    fitter = _fitter()
    ka = KineticsAnalyzer()
    ka.add_fitting(fitter, 'bivalent')

    result = ka.classify_fittings()['bivalent']
    assert 'kinetics_blocked' in result['flags']
    assert result['reasons']['kinetics'] == 'the highest concentration has an association rise below 25 times the noise'


def test_submit_kinetics_fitting_bivalent_analyte_routing():
    # Sample the initial rise at the highest dose to exercise the default fit grid.
    fitter = _fitter(time_assoc=np.arange(0, 180.1, 1.0))
    ka = KineticsAnalyzer()
    ka.add_fitting(fitter, 'bivalent')
    # The simulated dissociation curves cross within the dose-order tolerance.
    fitted, skipped = ka.submit_kinetics_fitting(fitting_model='bivalent_analyte', shared_smax=True)
    assert (fitted, skipped) == ([fitter], [])
    assert fitter.model == 'bivalent_analyte_association_and_dissociation'
    _assert_recovered(fitter)

    # A submitted result keeps both midpoints after the active fit is cleared.
    fitter.clear_fittings()
    saved = ka.surface_results('kinetics').fittings['bivalent']
    assert saved.C50 == saved.get_C50() == saved.Kd1 / 2
    assert saved.C50_surface == pytest.approx(0.2, rel=0.05)
    assert fitter.C50 is fitter.C50_surface is None


def test_bivalent_ci95_refits_each_parameter_and_the_second_arm_ratio():
    # Short phases keep the ten independent endpoint refits affordable after trimming.
    fitter = _fitter(noise=0.05, trim_time=8,
                     time_assoc=np.arange(0.0, 81.0, 4.0), time_disso=np.arange(84.0, 141.0, 6.0))
    fitter.fit_bivalent_analyte_assoc_and_disso(**COARSE_GRID)
    analyzer = KineticsAnalyzer()
    analyzer.fittings['bivalent'] = fitter

    analyzer.calculate_asymmetric_error()

    ci = fitter.fit_params_kinetics_ci95
    assert ci['Parameter'].tolist() == [
        'Kd1 [µM]', 'k_off1 [1/s]', 'k_a2 [1/(signal·s)]', 'k_d2 [1/s]', '(Derived) Kd2 [signal]',
    ]
    assert fitter.fit_results['bivalent_analyte_association_and_dissociation']['fit_params_kinetics_ci95'].equals(ci)
    masks = fitter._fit_masks(fitter.time_assoc_lst, fitter.time_disso_lst)

    def retained(assoc, disso):
        return np.concatenate(
            [trace[mask] for trace, mask in zip(assoc, masks['assoc_mask_lst'])]
            + [trace[mask] for trace, mask in zip(disso, masks['disso_mask_lst'])]
        )

    data = (fitter.assoc_lst, fitter.time_assoc_lst, fitter.lig_conc_lst,
            fitter.disso_lst, fitter.time_disso_lst)
    observed = retained(fitter.assoc_lst, fitter.disso_lst)
    fitted = retained(fitter.signal_assoc_fit, fitter.signal_disso_fit)
    target = get_desired_rss(observed, fitted, observed.size, len(fitter.params))
    # Measure endpoint accuracy against the RSS increase used to define the interval.
    rss_tolerance = 0.005 * (target - get_rss(observed, fitted))
    refit_options = dict(shared_smax=True, smax_idx=fitter.smax_id, rtol=1e-11, **masks)
    lower, upper = np.asarray(fitter.low_bounds), np.asarray(fitter.high_bounds)
    for index, name in enumerate(('Kd1', 'koff1', 'ka2', 'kd2')):
        endpoints = ci.loc[index, ['95% CI lower', '95% CI upper']]
        assert lower[index] <= endpoints.iloc[0] < fitter.params[index] < endpoints.iloc[1] <= upper[index]
        free = np.arange(len(fitter.params)) != index
        for side, value in endpoints.items():
            _, _, assoc, disso = fit_bivalent_analyte_assoc_and_disso(
                *data, fitter.params[free], lower[free], upper[free],
                **refit_options, **{f'fixed_{name}': True, f'{name}_value': value},
            )
            assert get_rss(observed, retained(assoc, disso)) == pytest.approx(target, abs=rss_tolerance), (name, side)

    kd2_limits = ci.loc[4, ['95% CI lower', '95% CI upper']]
    assert kd2_limits.iloc[0] < fitter.k_d2 / fitter.k_a2 < kd2_limits.iloc[1]
    free = np.arange(len(fitter.params)) != 3
    for ratio in kd2_limits:
        trial_lower, trial_upper = lower[free].copy(), upper[free].copy()
        trial_lower[2] = max(trial_lower[2], lower[3] / ratio)
        trial_upper[2] = min(trial_upper[2], upper[3] / ratio)
        refitted, _, assoc, disso = fit_bivalent_analyte_assoc_and_disso(
            *data, np.clip(fitter.params[free], trial_lower, trial_upper),
            trial_lower, trial_upper, Kd2_value=ratio, **refit_options,
        )
        assert lower[2] <= refitted[2] <= upper[2]
        assert lower[3] <= refitted[2] * ratio <= upper[3]
        assert get_rss(observed, retained(assoc, disso)) == pytest.approx(target, abs=rss_tolerance), ratio

    fitter.low_bounds[3] = fitter.params[3]
    analyzer.calculate_asymmetric_error()
    blocked = fitter.fit_params_kinetics_ci95
    assert blocked["Parameter"].tolist() == ci["Parameter"].tolist()
    details = fitter.df_fit_ci95_details
    assert details[blocked.columns].equals(blocked)
    assert details[["Lower status", "Upper status"]].eq("fit_at_bound").all(axis=None)
    assert details["Bound factors"].tolist() == [()] * 5
    assert blocked[["95% CI lower", "95% CI upper"]].isna().all().all()


@pytest.mark.parametrize("rate_at_bound", [False, True], ids=["trial", "saved-fit"])
def test_bivalent_ratio_profile_checks_the_native_second_arm_rate_bound(rate_at_bound):
    observed = np.zeros(80)
    fitted = np.full_like(observed, np.sqrt(1.0 / observed.size))
    params = [2.0, 0.05, 0.002, 0.008 if rate_at_bound else 0.009, 1.0]
    lower = [0.2, 0.005, 0.001, 0.008, 0.1]
    upper = [20.0, 0.5, 0.004, 0.016, 10.0]
    original_ratio_bounds = (lower[3] / upper[2], upper[3] / lower[2])
    center_ratio = 4.5
    tested_rates, attempts = [], []

    def fit_model(start, lo, hi, *, Kd2_value=None):
        assert not rate_at_bound, "The saved fit hit the native rate bound"
        result = start.copy()
        if Kd2_value is None:
            factor = hi[3] / upper[3]
            attempts.append(factor)
            assert lo[3] == pytest.approx(lower[3] / factor)
            result[3] = center_ratio * result[2]
            rss = 1.0
        else:
            factor = attempts[-1] if attempts else 1.0
            if factor == 1.0:
                result[2] = lower[3] / Kd2_value
            tested_rates.append(Kd2_value * result[2])
            assert original_ratio_bounds[0] < Kd2_value < original_ratio_bounds[1]
            assert lo[2] == pytest.approx(max(lower[2] / factor, lower[3] / (factor * Kd2_value)))
            assert hi[2] == pytest.approx(min(upper[2] * factor, upper[3] * factor / Kd2_value))
            rss = 1.0 + np.log(Kd2_value / center_ratio) ** 2
        return result, None, [np.full_like(observed, np.sqrt(rss / observed.size))]

    limits = _bivalent_kd2_ci95(fit_model, ([observed],), ([fitted],), (None,), params, lower, upper)

    if rate_at_bound:
        assert np.isnan(limits).all()
        return
    assert tested_rates[0] == pytest.approx(lower[3])
    assert attempts == [5.0]
    target = get_desired_rss(observed, fitted, observed.size, len(params))
    ratio = np.exp(np.sqrt(target - 1.0))
    assert limits == pytest.approx((center_ratio / ratio, center_ratio * ratio))
