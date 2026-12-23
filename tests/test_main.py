import numpy as np
import pandas as pd
import pytest
import os

from pykingenie.main  import KineticsAnalyzer
from pykingenie.octet import OctetExperiment
from pykingenie.kingenie_surface import KinGenieCsv
from pykingenie.fitter_surface import KineticsFitter
from pykingenie.utils.signal_surface import (
    steady_state_two_site_cooperative,
    steady_state_two_site_heterogeneous_ligand,
    solve_two_site_heterogeneous_ligand_association,
    solve_two_site_heterogeneous_ligand_dissociation,
)

pyKinetics = KineticsAnalyzer()

folder = "./test_files/"
frd_files = os.listdir(folder)
two_site_sim_file = "./test_files/simulation_KinGenie_kon-2_koff-0.1_sigma-2_plRmax-3.5_pl2_Rmax-7.csv"

frd_files = [os.path.join(folder, file) for file in frd_files if file.endswith('.frd') and file.startswith('230309')]
frd_files.sort()

bli = OctetExperiment('test')
bli.read_sensor_data(frd_files)

def test_instance_creation():
    assert isinstance(pyKinetics, KineticsAnalyzer)

def test_add_experiment():

    pyKinetics.add_experiment(bli, 'test_octet')

    assert len(pyKinetics.experiments) == 1

def test_get_experiment_properties():

    sensor_names = pyKinetics.get_experiment_properties('sensor_names',fittings=False)[0]

    assert sensor_names == ['A1','B1','C1','D1','E1','F1','G1','H1']

def test_init_fittings():

    pyKinetics.init_fittings()

    assert pyKinetics.fittings == {}

def test_add_existing_fitting():

    pyKinetics.add_fitting('x','x')
    pyKinetics.add_fitting('x','x')  # Adding the same fitting again

    assert len(pyKinetics.fittings) == 1, "Adding an existing fitting should not increase the count."

    pyKinetics.init_fittings()

def test_merge_ligand_conc_df():

    pyKinetics.merge_ligand_conc_df()

    assert len(pyKinetics.combined_ligand_conc_df) > 0, "The ligand concentration DataFrame should not be empty after merging."

def test_remove_experiment():

    pyKinetics.delete_experiment('test_octet')

    assert len(pyKinetics.experiments) == 0

def test_generate_fittings_a():

    pyKinetics.add_experiment(bli, 'test_octet')

    pyKinetics.merge_ligand_conc_df()

    # Set the Select column to False for all sensors
    df = pyKinetics.combined_ligand_conc_df.copy()
    df['Select'] = False

    # generate fittings
    pyKinetics.generate_fittings(df)

    # generate fittings again with one less column
    # Remove the 'Experiment' column to trigger code execution
    df = df.drop(columns=["Experiment"], errors="ignore")

    pyKinetics.init_fittings()
    pyKinetics.generate_fittings(df)

    # check that no fittings were generated
    assert len(pyKinetics.fittings) == 0, "No fittings should be generated when all sensors are deselected."


def test_generate_fittings_and_submit_steady_state_fitting():

    bli.align_association(bli.sensor_names)
    bli.align_dissociation(bli.sensor_names)
    bli.subtraction(['A1', 'B1', 'C1', 'D1', 'E1', 'F1', 'G1'],'H1')

    pyKinetics.add_experiment(bli, 'test_octet')

    pyKinetics.merge_ligand_conc_df()

    df = pyKinetics.combined_ligand_conc_df

    # Select only the first 8 rows for testing
    df = df.iloc[:8, :].copy()

    pyKinetics.generate_fittings(df)

    assert len(pyKinetics.fittings_names) > 0

    # Only the four highest Octet concentrations pass the equilibrium check.
    with pytest.warns(UserWarning, match="equilibrium was not confirmed: 5, 6, 7"):
        result = pyKinetics.submit_steady_state_fitting(return_report=True)
    row = result["datasets"]["wt - imd"]
    assert row["excluded_curves"] == [5, 6, 7]
    assert row["fitted_curves"] == 4 and row["selected_curves"] == 7
    fit = pyKinetics.fittings["wt - imd"]
    assert fit.Kd_ss == pytest.approx(0.01902910, rel=1e-5)
    np.testing.assert_allclose(fit.fit_params_ss[["Kd_min95", "Kd_max95"]].iloc[0],
                               [0.01272484, 0.02774446], rtol=1e-4)


def test_steady_state_fitting_continues_after_a_failed_fit(monkeypatch):
    concs = [0.1, 0.3, 1.0, 3.0, 10.0]

    def fitter():
        signals = [np.full(50, 100 * conc / (conc + 1)) for conc in concs]
        return KineticsFitter([np.arange(50.0)] * 5, signals, concs, name_lst=["x"])

    def fail():
        raise RuntimeError("no convergence")

    ka = KineticsAnalyzer()
    for name in ("first", "bad", "last"):
        ka.add_fitting(fitter(), name)
    monkeypatch.setattr(ka.fittings["bad"], "fit_steady_state_one_site", fail)

    with pytest.warns(UserWarning, match="^bad: steady-state fit failed, no convergence$"):
        ka.submit_steady_state_fitting()
    assert [name for name, kf in ka.fittings.items() if kf.fit_params_ss is None] == ["bad"]


def test_submit_steady_state_fitting_model_routing():

    # Build a real surface fitter from simulated two-site cooperative steady-state data.
    C = np.logspace(-3, 2, 12)
    Kd_true = 0.2
    sigma_true = 3.0
    Rmax_PL_true = 6.0
    Rmax_LPL_true = 12.0

    ss_signal = steady_state_two_site_cooperative(
        C, Rmax_PL_true, Rmax_LPL_true, Kd_true, sigma_true
    )

    t = np.linspace(0, 100, 40)
    assoc_lst = [np.full_like(t, s, dtype=float) for s in ss_signal]
    time_assoc_lst = [t.copy() for _ in ss_signal]

    fitter = KineticsFitter(
        time_assoc_lst=time_assoc_lst,
        association_signal_lst=assoc_lst,
        lig_conc_lst=list(C),
        smax_id=[0 for _ in ss_signal],
        name_lst=["simulated"],
        is_single_cycle=False,
    )

    ka = KineticsAnalyzer()
    ka.add_fitting(fitter, "simulated")

    # one-site route
    ka.submit_steady_state_fitting(fitting_model='one_to_one')
    assert fitter.fit_params_ss is not None
    assert 'Smax' in fitter.fit_params_ss.columns

    # two-site non-cooperative route
    ka.submit_steady_state_fitting(fitting_model='two_to_one', fit_sigma=False)
    assert fitter.fit_params_ss is not None
    assert 'Rmax_PL' in fitter.fit_params_ss.columns
    assert 'Rmax_LPL' in fitter.fit_params_ss.columns
    assert 'sigma' not in fitter.fit_params_ss.columns

    # two-site cooperative route
    ka.submit_steady_state_fitting(fitting_model='two_to_one', fit_sigma=True)
    assert fitter.fit_params_ss is not None
    assert 'sigma' in fitter.fit_params_ss.columns
    assert np.isclose(fitter.sigma_ss, sigma_true, rtol=0.25)


def test_submit_steady_state_fitting_heterogeneous_ligand_model_routing():
    C = np.logspace(-3, 2, 80)
    Kd1_true = 0.1
    Kd2_true = 5.0
    fraction_true = 0.35
    Rmax_true = 10.0
    ss_signal = steady_state_two_site_heterogeneous_ligand(
        C, Rmax_true, Kd1_true, Kd2_true, fraction_true
    )

    t = np.linspace(0, 100, 30)
    assoc_lst = [np.full_like(t, s, dtype=float) for s in ss_signal]
    time_assoc_lst = [t.copy() for _ in ss_signal]

    fitter = KineticsFitter(
        time_assoc_lst=time_assoc_lst,
        association_signal_lst=assoc_lst,
        lig_conc_lst=list(C),
        smax_id=[0 for _ in ss_signal],
        name_lst=["heterogeneous"],
        is_single_cycle=False,
    )

    ka = KineticsAnalyzer()
    ka.add_fitting(fitter, "heterogeneous")

    ka.submit_steady_state_fitting(fitting_model='two_to_one_heterogeneous_ligand')

    assert fitter.fit_params_ss is not None
    for col in ["Kd1 [µM]", "Kd2 [µM]", "fraction_site1", "Rmax"]:
        assert col in fitter.fit_params_ss.columns
    assert np.isclose(fitter.fit_params_ss["Kd1 [µM]"].iloc[0], Kd1_true, rtol=0.05)
    assert np.isclose(fitter.fit_params_ss["Kd2 [µM]"].iloc[0], Kd2_true, rtol=0.05)
    assert np.isclose(fitter.fit_params_ss["fraction_site1"].iloc[0], fraction_true, rtol=0.05)


def test_submit_steady_state_fitting_invalid_model_raises():
    ka = KineticsAnalyzer()

    with pytest.raises(ValueError):
        ka.submit_steady_state_fitting(fitting_model='invalid_model')

def test_submit_kinetic_fitting():

    # Raise value error if the fitting model is not available
    with pytest.raises(ValueError):
        pyKinetics.submit_kinetics_fitting(fitting_model='invalid_model')

    pyKinetics.submit_kinetics_fitting(fitting_model='one_to_one',
                                       fitting_region='dissociation',
                                       shared_smax=False)

    k_off = pyKinetics.get_experiment_properties('k_off', fittings=True)[0]

    assert np.round(k_off, decimals=3) == 0.002

    pyKinetics.submit_kinetics_fitting(fitting_model='one_to_one',
                                       fitting_region='association_dissociation',
                                       shared_smax=False)

    Kd = pyKinetics.get_experiment_properties('Kd', fittings=True)[0]

    assert np.round(Kd,decimals=3) == 0.006

    pyKinetics.submit_kinetics_fitting(fitting_model='one_to_one',
                                       fitting_region='association_dissociation',
                                       shared_smax=True)

    Kd = pyKinetics.get_experiment_properties('Kd', fittings=True)[0]

    assert np.round(Kd,decimals=3) == 0.01

def test_export_data():

    for type in ['raw','fit']:

        export_df = pyKinetics.create_export_df(type)

        assert isinstance(export_df, pd.DataFrame), "Exporting results should be a dataframe."

        for word in ["Time","Signal","Analyte_concentration_micromolar"]:

            assert word in export_df.columns, "Exported dataframe should contain {} column.".format(word)
            assert  len(export_df) > 0, "Exported dataframe should not be empty."

def test_calculate_asymmetric_error():

    pyKinetics.calculate_asymmetric_error(shared_smax=True, fixed_t0=True, fit_ktr=False)

    asymmetric_error_df = pyKinetics.get_experiment_properties('fit_params_kinetics_ci95', fittings=True)[0]

    assert np.round(float(asymmetric_error_df.iloc[0,1]),3) == 0.01

def test_get_fitting_results():

    pyKinetics.get_fitting_results()

    df = pyKinetics.fit_params_kinetics_all

    assert isinstance(df, pd.DataFrame), "Fitting results should be a dataframe."
    assert not df.empty, "Fitting results dataframe should not be empty."

def test_submit_kinetics_fitting():

    df = pyKinetics.combined_ligand_conc_df

    # Select only one concentration for faster testing
    df = df.iloc[:1, :].copy()

    pyKinetics.generate_fittings(df)

    pyKinetics.submit_steady_state_fitting()

    # We want to run fitting_model == 'one_to_one_mtl' and fitting_region == 'association_dissociation'
    pyKinetics.submit_kinetics_fitting(fitting_model='one_to_one_mtl',
                                       fitting_region='association_dissociation',
                                       shared_smax=True)

    pyKinetics.get_fitting_results()

    df = pyKinetics.fit_params_kinetics_all

    assert isinstance(df, pd.DataFrame), "Fitting results should be a dataframe."
    assert not df.empty, "Fitting results dataframe should not be empty."

    # This single Octet trace can give k_obs, but cannot separate Kd and k_off.
    with pytest.warns(UserWarning, match="two distinct positive concentrations"):
        successful, failed = pyKinetics.submit_kinetics_fitting(
            fitting_model='one_to_one', fitting_region='association', shared_smax=True)
    assert not successful and len(failed) == 1
    assert np.isfinite(failed[0].k_obs[0])
    assert pyKinetics.get_fitting_results().empty

    # Now we trigger kf.fit_one_site_if_assoc_and_disso(shared_smax=shared_smax)
    pyKinetics.submit_kinetics_fitting(fitting_model='one_to_one_if',
                                       fitting_region='association_dissociation',
                                       shared_smax=True)

    pyKinetics.get_fitting_results()
    df = pyKinetics.fit_params_kinetics_all
    assert isinstance(df, pd.DataFrame), "Fitting results should be a dataframe."
    assert not df.empty, "Fitting results dataframe should not be empty."

    # Induced fit where the induced complex has its own signal amplitude (AI generated)
    successful, _ = pyKinetics.submit_kinetics_fitting(fitting_model='one_to_one_if',
                                                       fitting_region='association_dissociation',
                                                       shared_smax=True,
                                                       fit_signal_ratio=True)
    assert successful, "The induced-fit model with a signal ratio should be fitted."
    assert all(kf.fit_signal_ratio for kf in successful)
    assert all('Signal ratio (AL/ALint)' in kf.fit_params_kinetics.columns for kf in successful)


def test_submit_kinetics_fitting_two_to_one_parameter_recovery_from_kingenie_csv():
    """
    Exercise the main submit_kinetics_fitting branch:
    kf.fit_two_site_assoc_and_disso(shared_smax=shared_smax)
    using simulation_KinGenie_kon-2_koff-0.1_sigma-2_plRmax-3.5_pl2_Rmax-5.csv.
    """
    kon_true = 2.0
    koff_true = 0.1
    sigma_true = 2.0
    kd_true = koff_true / kon_true
    rmax_pl_true = 3.5
    rmax_lpl_true = 5.0

    kingenie = KinGenieCsv("two_site_sim")
    kingenie.read_csv(two_site_sim_file)

    ka = KineticsAnalyzer()
    ka.add_experiment(kingenie, "two_site_sim")
    ka.merge_ligand_conc_df()
    ka.generate_fittings(ka.combined_ligand_conc_df.copy())

    fitter = list(ka.fittings.values())[0]

    # Required precondition for kinetic fitting in this path.
    fitter.fit_steady_state()

    ka.submit_kinetics_fitting(
        fitting_model="two_to_one",
        fitting_region="association_dissociation",
        shared_smax=True,
        fit_sigma=True,
    )

    df_fit = fitter.fit_params_kinetics
    assert isinstance(df_fit, pd.DataFrame)
    assert len(df_fit) == 1

    for col in ["Kd [µM]", "k_off [1/s]", "Rmax_PL", "Rmax_LPL", "sigma", "(Derived) k_on [1/µM/s]"]:
        assert col in df_fit.columns

    kd_fit = float(df_fit["Kd [µM]"].iloc[0])
    koff_fit = float(df_fit["k_off [1/s]"].iloc[0])
    kon_fit = float(df_fit["(Derived) k_on [1/µM/s]"].iloc[0])
    sigma_fit = float(df_fit["sigma"].iloc[0])
    rmax_pl_fit = float(df_fit["Rmax_PL"].iloc[0])
    rmax_lpl_fit = float(df_fit["Rmax_LPL"].iloc[0])

    # Tolerances are moderate for this nonlinear global two-site fit.
    assert np.isclose(kd_fit, kd_true, rtol=0.1)
    assert np.isclose(koff_fit, koff_true, rtol=0.1)
    assert np.isclose(kon_fit, kon_true, rtol=0.1)
    assert np.isclose(sigma_fit, sigma_true, rtol=0.1)
    assert np.isclose(rmax_pl_fit, rmax_pl_true, rtol=0.1)
    assert np.isclose(rmax_lpl_fit, rmax_lpl_true, rtol=0.1)


def test_calculate_leave_one_out_errors():
    kingenie = KinGenieCsv("two_site_sim")
    kingenie.read_csv(two_site_sim_file)

    ka = KineticsAnalyzer()
    ka.add_experiment(kingenie, "two_site_sim")
    ka.merge_ligand_conc_df()
    ka.generate_fittings(ka.combined_ligand_conc_df.copy())

    fitted_fitter = list(ka.fittings.values())[0]

    # Add gaussian error...
    rng = np.random.default_rng(42)
    fitted_fitter.assoc_lst = [
        ys + rng.normal(0, 0.1, size=ys.shape) for ys in fitted_fitter.assoc_lst
    ]
    fitted_fitter.disso_lst = [
        ys + rng.normal(0, 0.1, size=ys.shape) for ys in fitted_fitter.disso_lst
    ]

    fitted_fitter.fit_steady_state()
    fitted_fitter.fit_two_site_assoc_and_disso(
        shared_smax=True,
        fit_sigma=True,
    )

    unfitted_fitter = KineticsFitter(
        time_assoc_lst=[],
        association_signal_lst=[],
        lig_conc_lst=[],
    )
    ka.add_fitting(unfitted_fitter, "unfitted")

    successful_fits, failed_fits = ka.calculate_leave_one_out_errors()

    assert successful_fits == [fitted_fitter]
    assert failed_fits == [unfitted_fitter]
    assert fitted_fitter.Kd_loo
    assert fitted_fitter.k_off_loo
    assert hasattr(fitted_fitter, "df_fit_loo")

    df_fit_loo = fitted_fitter.df_fit_loo
    assert list(df_fit_loo.columns) == ["Kd [µM]", "k_off [1/s]", "sigma"]
    assert len(df_fit_loo) == 1

    loo_parameters = {
        "Kd [µM]": (fitted_fitter.Kd_loo_mean, fitted_fitter.Kd_loo_std, 0.05),
        "k_off [1/s]": (fitted_fitter.k_off_loo_mean, fitted_fitter.k_off_loo_std, 0.1),
        "sigma": (fitted_fitter.sigma_loo_mean, fitted_fitter.sigma_loo_std, 2.0),
    }
    for parameter, (mean, std, expected) in loo_parameters.items():
        assert df_fit_loo[parameter].iloc[0] == f"{mean:.2e} ± {std:.2e}"
        assert np.isclose(mean, expected, rtol=0.1)


def test_submit_kinetics_fitting_heterogeneous_ligand_model_routing():
    Kd1_true = 0.1
    koff1_true = 0.03
    Kd2_true = 5.0
    koff2_true = 0.2
    fraction_true = 0.35
    Rmax_true = 10.0

    time_assoc_lst = [np.linspace(0, 160, 80) for _ in range(3)]
    time_disso_lst = [np.linspace(0, 160, 80) for _ in range(3)]
    lig_conc_lst = [0.05, 0.5, 10.0]

    assoc_lst = []
    disso_lst = []
    for t_assoc, t_disso, conc in zip(time_assoc_lst, time_disso_lst, lig_conc_lst):
        assoc = solve_two_site_heterogeneous_ligand_association(
            t_assoc,
            conc,
            Kd1_true,
            koff1_true,
            Kd2_true,
            koff2_true,
            Rmax=Rmax_true,
            fraction_site1=fraction_true,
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

    fitter = KineticsFitter(
        time_assoc_lst=time_assoc_lst,
        association_signal_lst=assoc_lst,
        lig_conc_lst=lig_conc_lst,
        time_diss_lst=time_disso_lst,
        dissociation_signal_lst=disso_lst,
        smax_id=[0, 0, 0],
        name_lst=["heterogeneous"],
    )
    fitter.Kd_ss = 1.0

    ka = KineticsAnalyzer()
    ka.add_fitting(fitter, "heterogeneous")
    ka.submit_kinetics_fitting(
        fitting_model="two_to_one_heterogeneous_ligand",
        fitting_region="association_dissociation",
        shared_smax=True,
        Kd1_values=[Kd1_true],
        Kd2_values=[Kd2_true],
        force=True,  # the fast site loses half of the signal within 5 points
    )

    df_fit = fitter.fit_params_kinetics
    assert isinstance(df_fit, pd.DataFrame)
    for col in ["Kd1 [µM]", "k_off1 [1/s]", "Kd2 [µM]", "k_off2 [1/s]", "fraction_site1", "Rmax"]:
        assert col in df_fit.columns

    assert np.isclose(df_fit["Kd1 [µM]"].iloc[0], Kd1_true, rtol=0.1)
    assert np.isclose(df_fit["k_off1 [1/s]"].iloc[0], koff1_true, rtol=0.1)
    assert np.isclose(df_fit["Kd2 [µM]"].iloc[0], Kd2_true, rtol=0.1)
    assert np.isclose(df_fit["k_off2 [1/s]"].iloc[0], koff2_true, rtol=0.1)
    assert np.isclose(df_fit["fraction_site1"].iloc[0], fraction_true, rtol=0.1)
