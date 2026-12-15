import pytest
import numpy as np

from pykingenie.fitter_surface import KineticsFitter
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
):
    Kd1_true = 0.1
    koff1_true = 0.03
    Kd2_true = 5.0
    koff2_true = 0.2
    fraction_true = 0.35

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
