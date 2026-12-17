import pytest

from .test_asymmetric_ci95 import capture_resolved_profiles
import numpy as np

from pykingenie.fitter_surface import KineticsFitter
from pykingenie.main import KineticsAnalyzer
from pykingenie.utils.fitting_surface import (
    _fit_ordered_heterogeneous_kds,
    fit_two_site_heterogeneous_ligand_assoc_and_disso,
)
from pykingenie.utils.math import get_rss
from pykingenie.utils.signal_surface import (
    steady_state_two_site_heterogeneous_ligand,
    solve_two_site_heterogeneous_ligand_association,
    solve_two_site_heterogeneous_ligand_dissociation,
)


def _create_heterogeneous_ligand_kinetic_fitter(
    smax_id=None,
    name_lst=None,
    set_kd_ss=True,
    rmax_values=None,
    t0_values=None,
    fraction_true=0.35,
):
    Kd1_true = 0.1
    koff1_true = 0.03
    Kd2_true = 5.0
    koff2_true = 0.2

    smax_id = np.array([0, 0, 0]) if smax_id is None else np.array(smax_id)
    lig_conc_lst = np.array([0.05, 0.5, 10.0, 25.0])[:len(smax_id)]
    time_assoc_lst = [np.linspace(0, 160, 80) for _ in range(len(smax_id))]
    time_disso_lst = [np.linspace(0, 160, 80) for _ in range(len(smax_id))]

    if rmax_values is None:
        rmax_values = [10.0 for _ in range(len(smax_id))]
    if t0_values is None:
        t0_values = [0.0 for _ in range(len(np.unique(smax_id)))]

    assoc_lst = []
    disso_lst = []
    for i, (t_assoc, t_disso, conc) in enumerate(zip(time_assoc_lst, time_disso_lst, lig_conc_lst)):
        assoc = solve_two_site_heterogeneous_ligand_association(
            t_assoc,
            conc,
            Kd1_true,
            koff1_true,
            Kd2_true,
            koff2_true,
            Rmax=rmax_values[i],
            fraction_site1=fraction_true,
            t0=t0_values[smax_id[i]],
        )
        disso = solve_two_site_heterogeneous_ligand_dissociation(
            t_disso,
            koff1_true,
            koff2_true,
            fraction_site1=fraction_true,
            s1_0=assoc[-1, 1],
            s2_0=assoc[-1, 2],
        )
        assoc_lst.append(assoc[:, 0])
        disso_lst.append(disso[:, 0])

    fitter_surface = KineticsFitter(
        time_assoc_lst=time_assoc_lst,
        association_signal_lst=assoc_lst,
        lig_conc_lst=lig_conc_lst,
        time_diss_lst=time_disso_lst,
        dissociation_signal_lst=disso_lst,
        smax_id=smax_id,
        name_lst=name_lst,
    )
    if set_kd_ss:
        fitter_surface.Kd_ss = 1.0
    fitter_surface.Smax_upper_bound_factor = 100

    truth = {
        "Kd1": Kd1_true,
        "koff1": koff1_true,
        "Kd2": Kd2_true,
        "koff2": koff2_true,
        "fraction_site1": fraction_true,
        "Rmax": rmax_values,
        "t0": t0_values,
    }

    return fitter_surface, truth


def test_save_and_restore_array_valued_grid_arguments():
    fitter, _ = _create_heterogeneous_ligand_kinetic_fitter()
    kd1_grid = np.array([0.1])
    kd2_grid = np.array([5.0])
    fitter.fit_two_site_heterogeneous_ligand_assoc_and_disso(
        Kd1_values=kd1_grid, Kd2_values=kd2_grid,
    )
    fitter.save_fit_result('grid_search', Kd1_values=[0.1], Kd2_values=[5.0])
    expected = fitter.params.copy()

    # Changing the caller's arrays must not change the recorded arguments.
    kd1_grid[0] = 1.0
    kd2_grid[0] = 50.0
    fitter.fit_one_site_dissociation()
    fitter.restore_fit_result(
        'two_site_heterogeneous_ligand_association_and_dissociation',
        Kd1_values=np.array([0.1]), Kd2_values=[5.0],
    )
    np.testing.assert_array_equal(fitter.params, expected)
    np.testing.assert_array_equal(fitter.fit_settings['Kd1_values'], [0.1])
    np.testing.assert_array_equal(fitter.fit_settings['Kd2_values'], [5.0])


class _PreseededInvalidSignalFitter(KineticsFitter):
    def fit_steady_state_one_site(self):
        self.Kd_ss = 1.0

    def get_steady_state(self):
        self.smax_guesses_unq = [10.0]
        self.smax_guesses_shared = [10.0 for _ in self.smax_id]

    def fit_one_site_assoc_and_disso(self, shared_smax=True, fixed_t0=True, fit_ktr=False):
        self.Kd = 1.0
        self.k_off = 0.1
        self.Smax = [10.0]


def _create_invalid_signal_fitter_for_grid_failure():
    time_assoc_lst = [np.linspace(0.0, 1.0, 6)]
    time_disso_lst = [np.linspace(0.0, 1.0, 6)]
    assoc_lst = [np.full(6, np.nan)]
    disso_lst = [np.full(6, np.nan)]

    return _PreseededInvalidSignalFitter(
        time_assoc_lst=time_assoc_lst,
        association_signal_lst=assoc_lst,
        lig_conc_lst=[0.1],
        time_diss_lst=time_disso_lst,
        dissociation_signal_lst=disso_lst,
        smax_id=np.array([0]),
    )


def test_fit_two_site_heterogeneous_ligand_assoc_and_disso_grid_search():
    fitter_surface, truth = _create_heterogeneous_ligand_kinetic_fitter(name_lst=["synthetic"])

    fitter_surface.fit_two_site_heterogeneous_ligand_assoc_and_disso(
        shared_smax=True,
        fixed_t0=True,
        Kd1_values=[0.1, 0.5, 10.0],
        Kd2_values=[0.05, 1.0, 5.0],
        calc_loo = True
    )

    assert fitter_surface.best_Kd1_grid < fitter_surface.best_Kd2_grid
    assert np.all(
        fitter_surface.heterogeneous_ligand_grid_search["Kd1_value"]
        < fitter_surface.heterogeneous_ligand_grid_search["Kd2_value"]
    )

    assert np.isclose(fitter_surface.Kd1, truth["Kd1"], rtol=0.1)
    assert np.isclose(fitter_surface.k_off1, truth["koff1"], rtol=0.1)
    assert np.isclose(fitter_surface.Kd2, truth["Kd2"], rtol=0.1)
    assert np.isclose(fitter_surface.k_off2, truth["koff2"], rtol=0.1)
    assert np.isclose(fitter_surface.fraction_site1, truth["fraction_site1"], rtol=0.1)
    assert steady_state_two_site_heterogeneous_ligand(
        fitter_surface.Kd_app, 1, fitter_surface.Kd1, fitter_surface.Kd2,
        fitter_surface.fraction_site1) == pytest.approx(0.5)
    assert np.isclose(fitter_surface.Smax[0], truth["Rmax"][0], rtol=0.1)

    df_fit = fitter_surface.fit_params_kinetics
    for column in [
        "Kd1 [µM]",
        "k_off1 [1/s]",
        "Kd2 [µM]",
        "k_off2 [1/s]",
        "fraction_site1",
        "Rmax",
        "(Derived) k_on1 [1/µM/s]",
        "(Derived) k_on2 [1/µM/s]",
    ]:
        assert column in df_fit.columns

    df = fitter_surface.create_export_df(type="fit")
    assert set(df["Type"]) == {"Association", "Dissociation"}

    fs = fitter_surface

    assert fs.Kd1_loo_mean - fs.Kd1_loo_std * 2 <  truth["Kd1"] * 1.01
    assert fs.Kd1_loo_mean + fs.Kd1_loo_std * 2 >  truth["Kd1"] * 0.99

    assert fs.Kd2_loo_mean - fs.Kd2_loo_std * 2 <  truth["Kd2"] * 1.01
    assert fs.Kd2_loo_mean + fs.Kd2_loo_std * 2 >  truth["Kd2"] * 0.99

    assert fs.k_off1_loo_mean - fs.k_off1_loo_std * 2 <  truth["koff1"] * 1.01
    assert fs.k_off1_loo_mean + fs.k_off1_loo_std * 2 >  truth["koff1"] * 0.99

    assert fs.k_off2_loo_mean - fs.k_off2_loo_std * 2 <  truth["koff2"] * 1.01
    assert fs.k_off2_loo_mean + fs.k_off2_loo_std * 2 >  truth["koff2"] * 0.99

def test_fit_steady_state_two_site_heterogeneous_ligand_wrapper():
    C = np.logspace(-3, 2, 80)
    Kd1_true = 0.1
    Kd2_true = 5.0
    fraction_true = 0.35
    Rmax_true = 10.0
    ss_signal = (
        Rmax_true
        * (
            fraction_true * C / (Kd1_true + C)
            + (1 - fraction_true) * C / (Kd2_true + C)
        )
    )

    time_assoc_lst = [np.linspace(0, 20, 20) for _ in C]
    assoc_lst = [np.full(20, signal) for signal in ss_signal]
    fitter_surface = KineticsFitter(
        time_assoc_lst=time_assoc_lst,
        association_signal_lst=assoc_lst,
        lig_conc_lst=C,
        smax_id=[0 for _ in C],
        name_lst=None,
    )

    fitter_surface.fit_steady_state_two_site_heterogeneous_ligand()

    assert np.isclose(fitter_surface.Kd1_ss, Kd1_true, rtol=0.05)
    assert np.isclose(fitter_surface.Kd2_ss, Kd2_true, rtol=0.05)
    assert np.isclose(fitter_surface.fraction_site1_ss, fraction_true, rtol=0.05)
    assert steady_state_two_site_heterogeneous_ligand(
        fitter_surface.Kd_app, 1, fitter_surface.Kd1_ss, fitter_surface.Kd2_ss,
        fitter_surface.fraction_site1_ss) == pytest.approx(0.5)
    assert np.isclose(fitter_surface.fit_params_ss["Rmax"].iloc[0], Rmax_true, rtol=0.05)
    assert fitter_surface.fit_params_ss["Name"].tolist() == ["group_0"]


def test_fit_steady_state_dispatch_heterogeneous_ligand_name_fallback():
    C = np.logspace(-3, 2, 60)
    Kd1_true = 0.1
    Kd2_true = 5.0
    fraction_true = 0.35
    Rmax_values = [8.0, 12.0]

    signal_groups = [
        steady_state_two_site_heterogeneous_ligand(
            C, Rmax, Kd1_true, Kd2_true, fraction_true
        )
        for Rmax in Rmax_values
    ]

    time_assoc_lst = []
    assoc_lst = []
    lig_conc_lst = []
    smax_id = []
    t = np.linspace(0, 20, 20)
    for group_idx, signals in enumerate(signal_groups):
        for conc, signal in zip(C, signals):
            time_assoc_lst.append(t.copy())
            assoc_lst.append(np.full_like(t, signal, dtype=float))
            lig_conc_lst.append(conc)
            smax_id.append(group_idx)

    fitter_surface = KineticsFitter(
        time_assoc_lst=time_assoc_lst,
        association_signal_lst=assoc_lst,
        lig_conc_lst=lig_conc_lst,
        smax_id=smax_id,
        name_lst=["fallback"],
    )

    fitter_surface.fit_steady_state(model="two_site_heterogeneous_ligand")

    assert fitter_surface.fit_params_ss["Name"].tolist() == ["fallback", "fallback"]
    assert np.allclose(fitter_surface.fit_params_ss["Rmax"], Rmax_values, rtol=0.05)


def test_fit_two_site_heterogeneous_ligand_grid_requires_kd1_lower_than_kd2():
    fitter_surface, _ = _create_heterogeneous_ligand_kinetic_fitter()

    with pytest.raises(ValueError, match="Kd1 < Kd2"):
        fitter_surface.fit_two_site_heterogeneous_ligand_assoc_and_disso(
            Kd1_values=[5.0, 10.0],
            Kd2_values=[0.1, 1.0],
        )


@pytest.mark.parametrize("starts", [(0., 0.), (1.2, 0.7)])
def test_heterogeneous_ligand_keeps_both_populations_until_onset(starts):
    time = np.array([0., 0.05, 0.2, 0.3, 5.])
    options = dict(a_conc=10., Kd1=0.1, koff1=0.03, Kd2=5., koff2=0.2,
                   Rmax=10., fraction_site1=0.35, s1_0=starts[0], s2_0=starts[1])
    actual = solve_two_site_heterogeneous_ligand_association(time, t0=0.2, **options)
    np.testing.assert_allclose(actual[:3, 1:], np.tile(starts, (3, 1)), atol=1e-14)
    np.testing.assert_allclose(actual[:3, 0], sum(starts), atol=1e-14)
    expected = solve_two_site_heterogeneous_ligand_association(time[3:] - 0.2, **options)
    np.testing.assert_allclose(actual[3:], expected)


@pytest.mark.parametrize("shift", [-0.2, 0.06, 0.2])
def test_heterogeneous_ligand_recovers_untrimmed_onset(shift):
    # Generate the time course independently of the solver's t0 handling.
    fit, _ = _create_heterogeneous_ligand_kinetic_fitter(smax_id=[0] * 4)
    for i, c in enumerate(fit.lig_conc_lst):
        t = np.maximum(fit.time_assoc_lst[i] - shift, 0.)
        wash = fit.time_disso_lst[i]
        first = 3.5 * c / (c + 0.1) * (-np.expm1(-0.03 * (1 + c / 0.1) * t))
        second = 6.5 * c / (c + 5.) * (-np.expm1(-0.2 * (1 + c / 5.) * t))
        fit.assoc_lst[i] = first + second
        fit.disso_lst[i] = first[-1] * np.exp(-0.03 * wash) + second[-1] * np.exp(-0.2 * wash)
    fit.fit_two_site_heterogeneous_ligand_assoc_and_disso(
        Kd1_values=[0.1], Kd2_values=[5.], fixed_t0=False)
    assert (fit.low_bounds[5], fit.high_bounds[5]) == (-0.25, 0.25)
    np.testing.assert_allclose(fit.params, [0.1, 0.03, 5., 0.2, 0.35, shift, 10.], atol=1e-6)


def test_fit_two_site_heterogeneous_ligand_uses_defaults_and_shared_t0():
    fitter_surface, truth = _create_heterogeneous_ligand_kinetic_fitter(
        name_lst=None,
        set_kd_ss=False,
        t0_values=[0.01],
    )

    fitter_surface.fit_two_site_heterogeneous_ligand_assoc_and_disso(
        shared_smax=True,
        fixed_t0=False,
    )

    assert fitter_surface.Kd_ss is not None
    assert len(fitter_surface.heterogeneous_ligand_grid_search) > 1
    assert fitter_surface.fit_params_kinetics["Name"].tolist() == ["group_0"]
    assert "t0" in fitter_surface.fit_params_kinetics.columns
    assert np.isclose(fitter_surface.fit_params_kinetics["t0"].iloc[0], truth["t0"][0], atol=0.02)
    assert len(fitter_surface.p0) == 7


def test_fit_two_site_heterogeneous_ligand_unshared_t0_expands_single_name():
    fitter_surface, truth = _create_heterogeneous_ligand_kinetic_fitter(
        smax_id=[0,0, 1,1],
        name_lst=["sample"],
        rmax_values=[8.0,8.0, 12.0,12.0],
        t0_values=[0.01,0.02],
    )

    fitter_surface.fit_two_site_heterogeneous_ligand_assoc_and_disso(
        shared_smax=False,
        fixed_t0=False,
        Kd1_values=[0.1],
        Kd2_values=[5.0],
        calc_loo = True
    )

    fit_params = fitter_surface.fit_params_kinetics

    assert fit_params["Name"].tolist() == ["sample", "sample","sample", "sample"]
    assert "t0" in fit_params.columns
    assert np.allclose(fit_params["t0"].iloc[0], truth["t0"][0], rtol=0.03)
    assert np.allclose(fit_params["t0"].iloc[-1], truth["t0"][1], rtol=0.03)
    assert fit_params["t0"].notna().all()
    assert np.allclose(fitter_surface.Smax, truth["Rmax"], rtol=0.1)

    assert fitter_surface.Kd1_loo_mean - fitter_surface.Kd1_loo_std * 2 <  truth["Kd1"] * 1.01
    assert fitter_surface.Kd1_loo_mean + fitter_surface.Kd1_loo_std * 2 >  truth["Kd1"] * 0.99

    assert fitter_surface.Kd2_loo_mean - fitter_surface.Kd2_loo_std * 2 <  truth["Kd2"] * 1.01
    assert fitter_surface.Kd2_loo_mean + fitter_surface.Kd2_loo_std * 2 >  truth["Kd2"] * 0.99

    assert fitter_surface.k_off1_loo_mean - fitter_surface.k_off1_loo_std * 2 <  truth["koff1"] * 1.01
    assert fitter_surface.k_off1_loo_mean + fitter_surface.k_off1_loo_std * 2 >  truth["koff1"] * 0.99

    assert fitter_surface.k_off2_loo_mean - fitter_surface.k_off2_loo_std * 2 <  truth["koff2"] * 1.01
    assert fitter_surface.k_off2_loo_mean + fitter_surface.k_off2_loo_std * 2 >  truth["koff2"] * 0.99

def test_fit_two_site_heterogeneous_ligand_raises_when_grid_fits_all_fail():
    fitter_surface = _create_invalid_signal_fitter_for_grid_failure()

    with pytest.raises(RuntimeError, match="Grid search failed"):
        fitter_surface.fit_two_site_heterogeneous_ligand_assoc_and_disso(
            Kd1_values=[0.1],
            Kd2_values=[5.0],
        )


# Grid search consistent with the bounds of the final fit. This test code is AI generated.

def _one_to_one_fitter(Kd, koff, concs, seed):
    """Noisy one-to-one data, fitted with the heterogeneous ligand model."""
    from pykingenie.utils.signal_surface import (
        one_site_association_analytical,
        one_site_dissociation_analytical,
    )
    rng = np.random.default_rng(seed)
    t_assoc = np.arange(0, 120.05, 0.5)
    t_disso = np.arange(120.5, 360.05, 0.5)
    assoc_lst, disso_lst = [], []
    for conc in concs:
        assoc = one_site_association_analytical(t_assoc, 0, 10, koff, Kd, conc, 0)
        disso = one_site_dissociation_analytical(t_disso - t_disso[0], assoc[-1], koff, 0)
        assoc_lst.append(assoc + rng.normal(0, 0.05, assoc.size))
        disso_lst.append(disso + rng.normal(0, 0.05, disso.size))
    n = len(concs)
    fitter_surface = KineticsFitter([t_assoc] * n, assoc_lst, concs, [t_disso] * n, disso_lst,
                                    smax_id=[0] * n, name_lst=['one_to_one'])
    fitter_surface.get_steady_state()
    fitter_surface.fit_steady_state()
    return fitter_surface


@pytest.mark.parametrize("Kd, koff, concs, seed", [
    # The grid used to return a fraction of site 1 below 0.01, the final fit's lower bound
    (15.0, 0.15, [1.56, 6.25, 25.0, 50.0], 0),
    # Every concentration far above Kd: the grid used to return a Kd2 below the final
    # fit's lower bound (10 * min(Kd1, lowest concentration / 10))
    (1.0, 0.05, [10.0, 20.0, 40.0, 80.0], 1),
])
def test_heterogeneous_ligand_on_one_to_one_data(Kd, koff, concs, seed):
    """The best grid point is always a valid start of the final fit."""
    fitter_surface = _one_to_one_fitter(Kd, koff, concs, seed)
    fitter_surface.fit_two_site_heterogeneous_ligand_assoc_and_disso()

    # Site 1 is the one-to-one site and carries nearly all the signal
    assert fitter_surface.Kd1 == pytest.approx(Kd, rel=0.02)
    assert fitter_surface.k_off1 == pytest.approx(koff, rel=0.02)
    assert 0.9 < fitter_surface.fraction_site1 <= 1.0

    grid = fitter_surface.heterogeneous_ligand_grid_search
    kd2_low = 10 * np.minimum(grid['Kd1_value'], np.min(concs) / 10)
    assert np.all(grid['Kd2_value'] >= kd2_low)


def test_heterogeneous_ligand_grid_requires_kd2_above_the_final_bound():
    fitter_surface, _ = _create_heterogeneous_ligand_kinetic_fitter()
    # Lowest concentration 0.05 µM: Kd2 must be at least 10 * min(Kd1, 0.005)
    with pytest.raises(ValueError, match="Kd2 >= 10"):
        fitter_surface.fit_two_site_heterogeneous_ligand_assoc_and_disso(
            Kd1_values=[0.001, 0.002],
            Kd2_values=[0.004, 0.005],
        )


# With one site, the fraction of site 1 ends at 1 and the fit is repeated with wider bounds
@pytest.mark.parametrize("kd", [0.02, 0.05])
def test_heterogeneous_ligand_steady_state_fit_of_one_site(kd):
    concs = np.logspace(-2, 1, 8)
    signals = [np.full(50, 100 * conc / (conc + kd)) for conc in concs]
    fitter = KineticsFitter([np.arange(50.0)] * 8, signals, list(concs), name_lst=["x"])
    fitter.fit_steady_state_two_site_heterogeneous_ligand()
    assert fitter.Kd1_ss == pytest.approx(kd, rel=1e-3)
    assert fitter.fraction_site1_ss == pytest.approx(1)
    assert fitter.high_bounds[2] == 1
    assert np.isnan(fitter.fit_params_ss["fraction_site1_max95"].iloc[0])


@pytest.mark.parametrize('kd2, fraction', [(0.48, 0.3), (0.48, 0.7), (0.6, 0.3), (0.6, 0.7)])
def test_ordered_fit_recovers_close_affinities_with_slow_first_site(kd2, fraction):
    """The default grid can assign the faster off-rate to the higher-affinity site."""
    rng = np.random.default_rng(93)
    time = np.arange(0., 161, 2)
    doses = [0.03, 0.12, 0.45, 1.6, 5., 12.]
    assoc, disso = [], []

    def response(dose, kd, koff, capacity):
        return capacity * dose / (dose + kd) * (1 - np.exp(-koff * (1 + dose / kd) * time))

    for dose in doses:
        slow = response(dose, 0.4, 0.009, 8 * fraction)
        fast = response(dose, kd2, 0.14, 8 * (1 - fraction))
        decay = slow[-1] * np.exp(-0.009 * time) + fast[-1] * np.exp(-0.14 * time)
        assoc.append(slow + fast + rng.normal(0, 0.012, time.size))
        disso.append(decay + rng.normal(0, 0.012, time.size))

    fitter = KineticsFitter([time] * len(doses), assoc, doses, [time + 162] * len(doses), disso)
    fitter.get_steady_state()
    fitter.fit_two_site_heterogeneous_ligand_assoc_and_disso()

    np.testing.assert_allclose(fitter.params, [0.4, 0.009, kd2, 0.14, fraction, 8.], rtol=0.01)
    residuals = np.concatenate(assoc + disso) - np.concatenate(fitter.signal_assoc_fit + fitter.signal_disso_fit)
    assert residuals @ residuals < 0.15


@pytest.mark.parametrize('failed_attempt', [None, 1, 2, 'both', 'nonfinite'])
def test_ordered_fit_selects_parameters_and_covariance_on_retained_points(monkeypatch, failed_attempt):
    """Discarded observations favor the first start, retained ones favor the second."""
    time = np.arange(0., 100., 2.)
    keep = time >= 80
    starts = [np.array([0.4, 0.14, 0.6, 0.009, 0.7, 8.]),
              np.array([0.4, 0.009, 0.6, 0.14, 0.3, 8.])]

    def predict(p):
        a = solve_two_site_heterogeneous_ligand_association(
            time, 0.45, *p[:4], Rmax=p[5], fraction_site1=p[4])
        d = solve_two_site_heterogeneous_ligand_dissociation(
            time, p[1], p[3], fraction_site1=p[4], s1_0=a[-1, 1], s2_0=a[-1, 2])
        return a[:, 0], d[:, 0]

    curves = [predict(p) for p in starts]
    assoc, disso = [np.where(keep, second, first) for first, second in zip(*curves)]
    attempts = []

    def solve(model, signal, start, *args):
        attempts.append(start)
        index = len(attempts)
        np.testing.assert_allclose(start, starts[index - 1])
        if failed_attempt in (index, 'both'):
            raise RuntimeError('failed start')
        if failed_attempt == 'nonfinite':
            return np.full(6, np.nan), None
        return start, np.eye(6) * index

    monkeypatch.setattr('pykingenie.utils.fitting_surface._fit_ordered_heterogeneous_kds', solve)

    def fit():
        return fit_two_site_heterogeneous_ligand_assoc_and_disso(
            [assoc], [time], [0.45], [disso], [time + 100], starts[0].copy(),
            [1e-5] * 6, [10.] * 6, assoc_mask_lst=[keep], disso_mask_lst=[keep], order_kd=True)

    if failed_attempt in ('both', 'nonfinite'):
        with pytest.raises(RuntimeError):
            fit()
    else:
        params, cov, a, d = fit()
        winner = 0 if failed_attempt == 2 else 1
        np.testing.assert_allclose(params, starts[winner])
        np.testing.assert_array_equal(cov, np.eye(6) * (winner + 1))
        np.testing.assert_allclose((a[0], d[0]), curves[winner])
    assert len(attempts) == 2


def _noisy_heterogeneous_profile_fitter(fraction=0.35, noise_sd=0.003, *, fixed_t0=False, seed=61):
    fitter, _ = _create_heterogeneous_ligand_kinetic_fitter(
        smax_id=[0, 1, 0, 1], rmax_values=[8, 11, 7, 14],
        t0_values=None if fixed_t0 else [0.02, 0.04], fraction_true=fraction,
    )
    rng = np.random.default_rng(seed)
    for trace in fitter.assoc_lst + fitter.disso_lst:
        trace += rng.normal(0, noise_sd, trace.size)
    fitter.trim_time = 5
    fitter.fit_two_site_heterogeneous_ligand_assoc_and_disso(
        Kd1_values=[0.1], Kd2_values=[5.0], shared_smax=False, fixed_t0=fixed_t0,
    )
    return fitter


@pytest.mark.parametrize("noise,expected", [(0.001, 5), (0.003, 4)])
def test_heterogeneous_ci_retries_preserve_each_saved_onset_range(monkeypatch, noise, expected):
    from pykingenie.utils import fitting_surface

    fit = _noisy_heterogeneous_profile_fitter(noise_sd=noise)
    np.testing.assert_array_equal(fit.low_bounds[5:7], [-0.25, -0.25])
    np.testing.assert_array_equal(fit.high_bounds[5:7], [0.25, 0.25])
    # Saved fits can have older or group-specific limits.
    fit.low_bounds[5:7] = [-0.01, -0.2]
    fit.high_bounds[5:7] = [0.1, 0.15]
    monkeypatch.setattr(fitting_surface, "_KINETIC_BOUND_FACTORS", (5,))
    resolved = capture_resolved_profiles(monkeypatch)
    fit.calculate_ci95()
    assert len(resolved) == expected
    if expected == 4:
        # At higher noise the upper Kd1 search needs an onset outside the saved range.
        assert fit.df_fit_ci95_details["Upper status"].iloc[0] == "nuisance_bound"
    for (lower, upper), _, _ in resolved:
        np.testing.assert_array_equal(lower[5:7], [-0.01, -0.2])
        np.testing.assert_array_equal(upper[5:7], [0.1, 0.15])
        assert upper[-1] == pytest.approx(5 * fit.high_bounds[-1])


def test_heterogeneous_ci95_refits_to_the_masked_rss_threshold_in_site_order(monkeypatch):
    fitter = _noisy_heterogeneous_profile_fitter()
    analyzer = KineticsAnalyzer()
    analyzer.fittings['heterogeneous ligand'] = fitter

    resolved = capture_resolved_profiles(monkeypatch)
    analyzer.calculate_asymmetric_error()

    ci = fitter.fit_params_kinetics_ci95
    assert ci['Parameter'].tolist() == [
        'Kd1 [µM]', 'k_off1 [1/s]', 'Kd2 [µM]', 'k_off2 [1/s]', 'fraction_site1',
    ]
    key = 'two_site_heterogeneous_ligand_association_and_dissociation'
    assert fitter.fit_results[key]['fit_params_kinetics_ci95'].equals(ci)
    masks = fitter._fit_masks(fitter.time_assoc_lst, fitter.time_disso_lst)

    def retained(assoc, disso):
        return np.concatenate(
            [trace[mask] for trace, mask in zip(assoc, masks['assoc_mask_lst'])]
            + [trace[mask] for trace, mask in zip(disso, masks['disso_mask_lst'])]
        )

    data = (fitter.assoc_lst, fitter.time_assoc_lst, fitter.lig_conc_lst,
            fitter.disso_lst, fitter.time_disso_lst)
    observed = retained(fitter.assoc_lst, fitter.disso_lst)
    lower, upper = np.asarray(fitter.low_bounds), np.asarray(fitter.high_bounds)
    assert len(resolved) == 5
    for index, name in enumerate(('Kd1', 'koff1', 'Kd2', 'koff2', 'fraction_site1')):
        endpoints = ci.loc[index, ['95% CI lower', '95% CI upper']]
        assert lower[index] <= endpoints.iloc[0] < fitter.params[index] < endpoints.iloc[1] <= upper[index]
        free = np.arange(len(fitter.params)) != index
        refit_bounds, start, threshold = resolved[index]
        for value in endpoints:
            params, _, assoc, disso = fit_two_site_heterogeneous_ligand_assoc_and_disso(
                *data, start, refit_bounds[0][free], refit_bounds[1][free],
                shared_smax=False, smax_idx=fitter.smax_id, fixed_t0=False,
                order_kd=True, **masks, **{f'fixed_{name}': True, f'{name}_value': value},
            )
            ordered = np.insert(params, index, value)
            assert ordered[0] <= ordered[2]
            assert get_rss(observed, retained(assoc, disso)) == pytest.approx(threshold, rel=1e-6)

    fitter.high_bounds[2] = (fitter.Kd2 + ci.loc[2, '95% CI upper']) / 2
    fitter.calculate_ci95()
    restricted = fitter.fit_params_kinetics_ci95
    assert restricted.loc[2, ["95% CI lower", "95% CI upper"]].isna().all()


@pytest.mark.parametrize('fixed_t0', [False, True])
def test_legacy_site_order_preserves_loo_estimates_and_combined_qc(fixed_t0):
    fitter = _noisy_heterogeneous_profile_fitter(fixed_t0=fixed_t0)
    analyzer = KineticsAnalyzer()
    analyzer.add_fitting(fitter, 'sample')
    fitter.calc_leave_one_out_errors()
    fitter.calculate_ci95()
    original = analyzer.classify_posterror_qc()['sample']
    assert original['flag'] == 'pass'
    expected = fitter.df_fit_loo_details.copy()
    bounds = np.array([fitter.low_bounds, fitter.high_bounds])

    # The same fit can have the opposite site labels in older saved results.
    swapped = fitter.params.copy()
    swapped[:4] = swapped[[2, 3, 0, 1]]
    swapped[4] = 1 - swapped[4]
    fitter.params = swapped.copy()
    fitter.calculate_ci95()
    fitter.calc_leave_one_out_errors()
    actual = fitter.df_fit_loo_details
    assert actual['Status'].eq('success').all()
    assert actual['Trace'].equals(expected['Trace'])
    labels = ['Kd1 [µM]', 'k_off1 [1/s]', 'Kd2 [µM]', 'k_off2 [1/s]']
    for label, other in zip(labels, labels[2:] + labels[:2]):
        np.testing.assert_allclose(actual[label], expected[other], rtol=1e-5)
    np.testing.assert_allclose(actual['fraction_site1'], 1 - expected['fraction_site1'], rtol=1e-5)
    np.testing.assert_allclose(fitter.Kd1_loo, expected['Kd2 [µM]'], rtol=1e-5)
    np.testing.assert_allclose(fitter.k_off2_loo, expected['k_off1 [1/s]'], rtol=1e-5)
    np.testing.assert_array_equal(fitter.params, swapped)
    np.testing.assert_array_equal([fitter.low_bounds, fitter.high_bounds], bounds)

    fitter.save_fit_result('reprofiled')
    fitter.restore_fit_result('reprofiled')
    result = analyzer.classify_posterror_qc()['sample']
    assert result['flag'] == 'pass'
    estimates = result['checks']['rss_precision']['parameters']['Full fit']
    np.testing.assert_allclose(estimates, swapped[:4])
    for key, check in original['checks'].items():
        assert result['checks'][key]['flag'] == check['flag']
    peak = result['checks']['loo_influence']['parameters']['Max fold change']
    original_peak = original['checks']['loo_influence']['parameters']['Max fold change']
    np.testing.assert_allclose(peak, original_peak.iloc[[2, 3, 0, 1]], rtol=1e-5)
    assert fitter.fit_results[fitter.active_fit_result]['df_fit_loo_details'].equals(actual)


@pytest.mark.parametrize('scenario', ['interior', 'failed-refit', 'saved-fit-at-bound'])
def test_heterogeneous_ci95_handles_a_legacy_swapped_fit(scenario, monkeypatch):
    fitter = _noisy_heterogeneous_profile_fitter()
    fitter.calculate_ci95()
    expected = fitter.fit_params_kinetics_ci95.iloc[:, 1:].to_numpy()
    swapped = fitter.params.copy()
    swapped[:4] = swapped[[2, 3, 0, 1]]
    swapped[4] = 1 - swapped[4]
    fitter.params = swapped.copy()
    fitter.Kd1, fitter.k_off1, fitter.Kd2, fitter.k_off2, fitter.fraction_site1 = swapped[:5]
    columns = ['Kd1 [µM]', 'k_off1 [1/s]', 'Kd2 [µM]', 'k_off2 [1/s]', 'fraction_site1']
    fitter.fit_params_kinetics[columns] = swapped[:5]
    fitter.save_fit_result('legacy')
    fitter.restore_fit_result('legacy')

    if scenario == 'saved-fit-at-bound':
        fitter.high_bounds[-1] = swapped[-1]
    if scenario != 'interior':
        def failed_refit(*args, **kwargs):
            if scenario == 'saved-fit-at-bound':
                pytest.fail('A saved fit at a bound must skip the ordered reference refit')
            raise RuntimeError('The ordered reference could not be fitted')

        monkeypatch.setattr(
            'pykingenie.fitter_surface.fit_two_site_heterogeneous_ligand_assoc_and_disso',
            failed_refit,
        )

    fitter.calculate_ci95()

    actual = fitter.fit_params_kinetics_ci95.iloc[:, 1:].to_numpy()
    if scenario != 'interior':
        assert np.isnan(actual).all()
        details = fitter.df_fit_ci95_details
        status = 'fit_at_bound' if scenario == 'saved-fit-at-bound' else 'optimization_failed'
        assert details[['Lower status', 'Upper status']].eq(status).all(axis=None)
        if scenario == 'failed-refit':
            assert details['Lower reason'].eq('The ordered reference could not be fitted').all()
    else:
        np.testing.assert_allclose(actual[:4], expected[[2, 3, 0, 1]], rtol=1e-5)
        np.testing.assert_allclose(actual[4], 1 - expected[4, ::-1], rtol=1e-5)
        assert fitter.fit_params_kinetics_ci95['Parameter'].tolist() == columns
        estimates = fitter.fit_params_kinetics.loc[0, columns].to_numpy(dtype=float)
        assert np.all((actual[:, 0] < estimates) & (estimates < actual[:, 1]))
        fitter.calc_leave_one_out_errors()
        for name, value in zip(('Kd1', 'k_off1', 'Kd2', 'k_off2', 'fraction_site1'), swapped[:5]):
            refits = getattr(fitter, name + '_loo')
            assert len(refits) == 4
            np.testing.assert_allclose(refits, value, rtol=0.1)
    np.testing.assert_equal(fitter.params, swapped)
    np.testing.assert_equal(fitter.fit_results['legacy']['params'], swapped)


def test_ordered_profile_accepts_a_tied_affinity_at_the_bound():
    positions = np.arange(3.0)

    def model(_, kd2, amplitude):
        return kd2 + amplitude * positions

    values, cov = _fit_ordered_heterogeneous_kds(
        model, 1 + 2 * positions, [0.5, 1.0], [0.1, 0.1], [1.0, 4.0],
        (None, 0), (1.0, None),
    )

    np.testing.assert_allclose(values, [1.0, 2.0])
    np.testing.assert_equal(cov[0], [0.0, 0.0])


@pytest.mark.parametrize(('indices', 'values', 'message'), [
    ((None, None), (2.0, 1.0), 'Fixed affinities'),
    ((None, 0), (2.0, None), 'saved bounds'),
])
def test_ordered_profile_rejects_infeasible_affinity_constraints(indices, values, message):
    with pytest.raises(ValueError, match=message):
        _fit_ordered_heterogeneous_kds(
            None, [], [0.5], [0.1], [1.0], indices, values,
        )


def test_heterogeneous_ci95_leaves_weak_second_site_limits_unresolved():
    # Isolate weak site identification from uncertainty in the fitted clock offset.
    fitter = _noisy_heterogeneous_profile_fitter(fraction=0.993, noise_sd=0.015, fixed_t0=True, seed=82)

    fitter.calculate_ci95()

    ci = fitter.fit_params_kinetics_ci95
    assert np.isfinite(ci.loc[:1, ['95% CI lower', '95% CI upper']]).all().all()
    assert ci.loc[2:3, '95% CI upper'].isna().all()
