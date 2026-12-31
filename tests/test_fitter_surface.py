# Induced-fit test reuse added with AI assistance.
from copy import deepcopy
from functools import lru_cache

import pytest
import numpy as np
import pandas as pd

from pykingenie.main                    import KineticsAnalyzer
from pykingenie.kingenie_surface        import KinGenieCsv
from pykingenie.fitter_surface                  import KineticsFitter
from pykingenie.utils import fitting_surface
from pykingenie.utils.fitting_general   import re_fit, re_fit_2

from pykingenie.utils.fitting_surface   import (
    fit_steady_state_one_site,
    get_smax_upper_bound_factor
)
from pykingenie.utils.signal_surface import (
    steady_state_two_site,
    steady_state_two_site_cooperative,
)

from itertools import product

test_file_1 = "./test_files/simulation_Kd-10_koff-0.01.csv"
test_file_2 = "./test_files/simulation_Kd-0.5_koff-0.01_Ktr-0.005.csv"
INDUCED_FIT = "./test_files/simulation_kon-0.1_koff-0.01_kc-1_krev-10.csv"
test_file_4 = "./test_files/simulation_KinGenie_kon-0.5_koff-0.005_sigma-1_plRmax-3.5_pl2_Rmax-7.csv"

### Obtain a fitter instance

def create_fitter(file):

    kingenie = KinGenieCsv()
    kingenie.read_csv(file)

    pyKinetics = KineticsAnalyzer()
    pyKinetics.add_experiment(kingenie, 'test_surface')

    pyKinetics.merge_ligand_conc_df()

    df = pyKinetics.combined_ligand_conc_df

    pyKinetics.generate_fittings(df)

    fitter_surface = list(pyKinetics.fittings.values())[0]

    # Subset the data to include less points for faster - testing

    fitter_surface.assoc_lst = [x[::4] for x in fitter_surface.assoc_lst]
    fitter_surface.disso_lst =  [x[::4] for x in fitter_surface.disso_lst]
    fitter_surface.time_assoc_lst =  [x[::4] for x in fitter_surface.time_assoc_lst]
    fitter_surface.time_disso_lst =  [x[::4] for x in fitter_surface.time_disso_lst]

    return fitter_surface


def test_create_raw_data_df():

    fitter_surface = create_fitter(test_file_1)
    assert isinstance(fitter_surface, KineticsFitter)

    fitter_surface.get_steady_state()
    df = fitter_surface.create_export_df()

    assert isinstance(df, pd.DataFrame), "The exported data should be a pandas DataFrame."
    assert "Analyte_concentration_micromolar" in df.columns, "The DataFrame should contain the 'Analyte_concentration_micromolar' column."
    assert len(df) > 0, "The DataFrame should contain at least one row of data."

    assert "Association" in np.unique(df["Type"])
    assert "Dissociation" in np.unique(df["Type"])

def test_get_k_off_initial_guess():

    fitter_surface = KineticsFitter(
        time_assoc_lst=[[1,2,3],[1,2,3],[1,2,3]],
        association_signal_lst=[[1,2,3],[1,2,3],[1,2,3]],
        lig_conc_lst=[1,2,3]
    )

    p0, low_bounds, high_bounds = fitter_surface.get_k_off_initial_guess()
    assert p0 == [2, 0.01]
    assert low_bounds[0] == 2 / 7e2
    assert high_bounds[0] == 2 * 7e2
    assert fitter_surface.Kd_ss is None

    # Set single cycle to True and run the method again - Kd_ss should be the median of the ligand concentrations
    fitter_surface.is_single_cycle = True

    fitter_surface.get_k_off_initial_guess()

    # Verify that self.Kd_ss is 2
    assert fitter_surface.Kd_ss == 2, f"Expected Kd_ss to be 2, got {fitter_surface.Kd_ss}."

    # Now set single cycle to False and run the method again with a predefined Kd_ss
    fitter_surface.is_single_cycle = False
    fitter_surface.Kd_ss = 5
    p0, low_bounds, high_bounds = fitter_surface.get_k_off_initial_guess()

    # Verify that p0[0] is 5
    assert p0[0] == 5, f"Expected p0[0] to be 5, got {p0[0]}."


@pytest.mark.parametrize("kd_ss", [np.nan, np.inf, 0.0, -1.0])
def test_kinetic_kd_seed_uses_finite_positive_doses_when_kd_ss_is_invalid(kd_ss):
    concentrations = np.array([0.0, -1.0, 0.05, 0.35, 1.4, np.nan, np.inf])
    time = np.arange(3.0)
    fitter = KineticsFitter([time] * len(concentrations), [time] * len(concentrations), concentrations)
    fitter.Kd_ss = kd_ss

    p0, _, _ = fitter.get_k_off_initial_guess()

    assert p0[0] == pytest.approx(0.35)
    np.testing.assert_equal(fitter.Kd_ss, kd_ss)
    assert fitter.fit_params_ss is None


def test_kinetic_kd_seed_requires_a_positive_dose_when_kd_ss_is_missing():
    time = np.arange(3.0)
    fitter = KineticsFitter([time, time], [time, time], [0.0, np.nan])

    with pytest.raises(ValueError, match="requires a finite, positive concentration"):
        fitter.get_k_off_initial_guess()


def test_fit_steady_state():
    """
    Test the fitting of steady state data -
    """
    # Assuming the fitter has a method to fit steady state data
    fitter_surface = create_fitter(test_file_1)
    fitter_surface.signal_ss = None # force running self.fit_steady_state()
    fitter_surface.fit_steady_state()

    # Check if the fitting was successful - Kd should be between 9 and 11
    assert 9 < fitter_surface.Kd_ss < 11, f"Expected Kd to be between 9 and 11, got {fitter_surface.Kd}"

    fitter_surface.create_fitting_bounds_table()

    # Check if the bounds table is created correctly - the first column values should be higher than the second column values
    assert all(fitter_surface.fitted_params_boundaries.iloc[:, 0] > fitter_surface.fitted_params_boundaries.iloc[:, 1]), \
           "The first column (fitted values) of the bounds table should be higher than the second column (low bounds)."

    # Check if the fitted parameters are within the expected range
    assert all(fitter_surface.fitted_params_boundaries.iloc[:, 0] < fitter_surface.fitted_params_boundaries.iloc[:, 2]), \
           "The first column (fitted values) of the bounds table should be higher than the second column (high bounds)."

def test_re_fit():

    fitter_surface = create_fitter(test_file_1)

    signal_ss = fitter_surface.signal_ss
    lig_conc_lst_per_id = fitter_surface.lig_conc_lst_per_id

    p0 = [10,3]
    low_bounds = [0,0]
    high_bounds = [100,4]

    fit, cov, fit_vals = fit_steady_state_one_site(
        signal_ss, lig_conc_lst_per_id,
        p0, low_bounds, high_bounds)

    assert fit is not None, "The fit should not be None."

    # The Smax parameter should be close to 4 - it is actually 5 but we set wrong bounds
    np.testing.assert_almost_equal(fit[1], 4, decimal=1, err_msg="The Smax parameter should be close to 4.")

    kwargs = {
        'signal_lst': signal_ss,
        'ligand_lst': lig_conc_lst_per_id
    }

    # Now we re-fit the data
    fit, cov, fit_vals, low_bounds, high_bounds = re_fit(
        fit=fit,
        cov=cov,
        fit_vals=fit_vals,
        fit_fx=fit_steady_state_one_site,
        low_bounds=low_bounds,
        high_bounds=high_bounds,
        times=1,
        **kwargs
    )

    # Assert that Smax is now 5
    np.testing.assert_almost_equal(fit[1], 5, decimal=1, err_msg="The Smax parameter should be close to 5 after re-fitting.")

    ################ Now we test the re-fit with wrong lower bounds ########

    p0 = [50,3]
    low_bounds = [40,0]
    high_bounds = [100,8]

    fit, cov, fit_vals = fit_steady_state_one_site(
        signal_ss, lig_conc_lst_per_id,
        p0, low_bounds, high_bounds)

    assert fit is not None, "The fit should not be None."

    # The Kd should be close to 40, it is actually 10 but we set wrong bounds
    np.testing.assert_almost_equal(fit[0], 40, decimal=1, err_msg="The Kd parameter should be close to 40.")

    # Now we re-fit the data
    fit, cov, fit_vals, low_bounds, high_bounds = re_fit(
        fit,
        cov,
        fit_vals,
        fit_steady_state_one_site,
        low_bounds,
        high_bounds,
        times=1,
        **kwargs
    )

    # Assert that Kd is between 9 and 11
    assert 9 < fit[0] < 11, f"Expected Kd to be between 9 and 11, got {fit[0]}."

def test_get_smax_upper_bound_factor():

    val = get_smax_upper_bound_factor(0.1)

    assert  val == 50, f"Expected Smax upper bound factor to be 5, got {val}."

    val = get_smax_upper_bound_factor(5)

    assert  val == 1e2, f"Expected Smax upper bound factor to be 100, got {val}."

    val = get_smax_upper_bound_factor(80)

    assert  val == 1e3, f"Expected Smax upper bound factor to be 1e3, got {val}."


def _create_synthetic_ss_fitter(ligand_conc, steady_state_signal):
    time = np.linspace(0, 100, 30)
    assoc_lst = [np.full_like(time, s, dtype=float) for s in steady_state_signal]
    time_assoc_lst = [time.copy() for _ in steady_state_signal]

    return KineticsFitter(
        time_assoc_lst=time_assoc_lst,
        association_signal_lst=assoc_lst,
        lig_conc_lst=list(ligand_conc),
        time_diss_lst=None,
        dissociation_signal_lst=None,
        smax_id=[0 for _ in steady_state_signal],
        name_lst=["synthetic"],
    )


def _create_synthetic_ss_fitter_custom(ligand_conc, steady_state_signal, smax_id, name_lst):
    time = np.linspace(0, 100, 30)
    assoc_lst = [np.full_like(time, s, dtype=float) for s in steady_state_signal]
    time_assoc_lst = [time.copy() for _ in steady_state_signal]

    return KineticsFitter(
        time_assoc_lst=time_assoc_lst,
        association_signal_lst=assoc_lst,
        lig_conc_lst=list(ligand_conc),
        time_diss_lst=None,
        dissociation_signal_lst=None,
        smax_id=list(smax_id),
        name_lst=name_lst,
    )


def test_fit_steady_state_two_site_non_cooperative():

    C = np.logspace(-3, 2, 12)
    Kd_true = 0.25
    Rmax_PL_true = 6.0
    Rmax_LPL_true = 11.0

    y = steady_state_two_site(C, Rmax_PL_true, Rmax_LPL_true, Kd_true)
    fitter_surface = _create_synthetic_ss_fitter(C, y)

    fitter_surface.fit_steady_state(model='two_site', fit_sigma=False)

    assert fitter_surface.C50 == fitter_surface.Kd_ss
    assert fitter_surface.get_C50(midpoint='proteins') == pytest.approx(
        Kd_true * (np.sqrt(2) - 1))
    with pytest.raises(ValueError, match='midpoint'):
        fitter_surface.get_C50(midpoint='unknown')
    assert np.isclose(fitter_surface.Kd_ss, Kd_true, rtol=1e-2)

    df = fitter_surface.fit_params_ss
    assert df is not None
    assert "Rmax_PL" in df.columns
    assert np.isclose(df["Rmax_PL"].iloc[0], Rmax_PL_true, rtol=1e-2)
    assert np.isclose(df["Rmax_LPL"].iloc[0], Rmax_LPL_true, rtol=1e-2)
    assert "sigma" not in df.columns


def test_fit_steady_state_two_site_cooperative():

    C = np.logspace(-3, 2, 12)
    Kd_true = 0.2
    sigma_true = 3.5
    Rmax_PL_true = 5.5
    Rmax_LPL_true = 12.5

    y = steady_state_two_site_cooperative(C, Rmax_PL_true, Rmax_LPL_true, Kd_true, sigma_true)
    fitter_surface = _create_synthetic_ss_fitter(C, y)

    fitter_surface.fit_steady_state_two_site(fit_sigma=True)

    assert np.isclose(fitter_surface.Kd_ss, Kd_true, rtol=1e-2)
    assert np.isclose(fitter_surface.sigma_ss, sigma_true, rtol=1e-2)
    # Unit response per occupied site, then unit response per bound protein.
    kd, sigma = fitter_surface.Kd_ss, fitter_surface.sigma_ss
    assert steady_state_two_site_cooperative(fitter_surface.C50, 1, 2, kd, sigma) == pytest.approx(1)
    protein_midpoint = fitter_surface.get_C50(midpoint='proteins')
    assert steady_state_two_site_cooperative(protein_midpoint, 1, 1, kd, sigma) == pytest.approx(0.5)
    assert fitter_surface.C50 == fitter_surface.get_C50()

    df = fitter_surface.fit_params_ss
    assert np.isclose(df["Rmax_PL"].iloc[0], Rmax_PL_true, rtol=1e-2)
    assert np.isclose(df["Rmax_LPL"].iloc[0], Rmax_LPL_true, rtol=1e-2)
    assert "sigma" in df.columns


def test_fit_steady_state_dispatch_invalid_model():
    C = np.logspace(-3, 2, 10)
    y = steady_state_two_site(C, 5.0, 9.0, 0.2)
    fitter_surface = _create_synthetic_ss_fitter(C, y)

    with pytest.raises(ValueError):
        fitter_surface.fit_steady_state(model='invalid_model')


def test_fit_steady_state_two_site_name_fallbacks():
    # names is None -> group names should be auto-generated
    C = np.logspace(-3, 2, 10)
    y = steady_state_two_site(C, 5.0, 9.0, 0.2)
    fitter_none = _create_synthetic_ss_fitter_custom(
        C, y, smax_id=[0 for _ in C], name_lst=None
    )
    fitter_none.fit_steady_state_two_site(fit_sigma=False)
    assert fitter_none.fit_params_ss['Name'].iloc[0] == 'group_0'

    # names length mismatch -> first name repeated across groups
    C0 = np.logspace(-3, 2, 6)
    C1 = np.logspace(-3, 2, 6)
    y0 = steady_state_two_site(C0, 4.0, 8.0, 0.2)
    y1 = steady_state_two_site(C1, 7.0, 13.0, 0.2)

    ligand = list(C0) + list(C1)
    signal = list(y0) + list(y1)
    smax_id = [0 for _ in C0] + [1 for _ in C1]

    fitter_mismatch = _create_synthetic_ss_fitter_custom(
        ligand, signal, smax_id=smax_id, name_lst=['single_name']
    )
    fitter_mismatch.fit_steady_state_two_site(fit_sigma=False)
    assert set(fitter_mismatch.fit_params_ss['Name']) == {'single_name'}


def test_get_k_off_initial_guess_with_dissociation_data_branch():
    fitter_surface = _create_synthetic_ss_fitter(
        ligand_conc=np.logspace(-3, 1, 6),
        steady_state_signal=np.linspace(0.1, 1.0, 6),
    )
    fitter_surface.Kd_ss = 0.5
    time = np.arange(0., 80., 2.)
    fitter_surface.disso_lst = [np.exp(-0.02 * time)]
    fitter_surface.time_disso_lst = [time]

    p0, low_bounds, high_bounds = fitter_surface.get_k_off_initial_guess()

    assert p0 == pytest.approx([0.5, 0.02])
    assert low_bounds == pytest.approx([0.5 / 7e2, 0.02 / 7e2])
    assert high_bounds == pytest.approx([0.5 * 7e2, 0.02 * 7e2])
    assert fitter_surface.fit_results == {}


@pytest.mark.parametrize("rate", [None, np.nan, 1e-7, 10.0],
                         ids=["solver-error", "nonfinite-rate", "lower-bound", "upper-bound"])
def test_koff_initialization_uses_default_bounds_when_the_seed_is_unavailable(monkeypatch, rate):
    time = np.arange(0., 80., 2.)
    signal = np.exp(-0.02 * time)
    fitter = KineticsFitter([time], [signal], [0.5], [time], [signal])

    def estimate(*args):
        if rate is None:
            raise RuntimeError("could not estimate a decay")
        return [rate, 1.0], None, []

    monkeypatch.setattr("pykingenie.fitter_surface.fit_one_site_dissociation", estimate)

    p0, lower, upper = fitter.get_k_off_initial_guess()

    assert p0 == [0.5, 0.01]
    assert lower == [0.5 / 7e2, 1e-7]
    assert upper == [0.5 * 7e2, 10.0]


# Added with AI assistance.
@pytest.mark.parametrize("offset", [0., 0.001, np.nan], ids=["tie", "worse", "nonfinite"])
def test_koff_initialization_requires_improvement_over_a_constant_per_wash(monkeypatch, offset):
    time = np.arange(3.)
    signals = [np.array([1., 1.1, 1.2]), np.array([10., 10.1, 10.2])]
    fit = KineticsFitter([time] * 2, signals, [0.1, 1.], [time] * 2, signals)

    def estimate(signals, *args):
        # Each response level fits better than a pooled mean, even with no decay.
        predictions = [np.full_like(y, np.mean(y) + offset) for y in signals]
        return [2e-7, 1.1, 10.1], None, predictions

    monkeypatch.setattr("pykingenie.fitter_surface.fit_one_site_dissociation", estimate)
    start, low, high = fit.get_k_off_initial_guess()
    assert (start[1], low[1], high[1]) == (0.01, 1e-7, 10.)


@pytest.mark.filterwarnings("ignore:Covariance of the parameters could not be estimated")
def test_koff_initialization_accepts_an_informative_two_point_decay():
    time = np.array([0., 20.])
    signal = np.exp(-0.04 * time)
    fit = KineticsFitter([time], [signal], [0.5], [time], [signal])
    start, low, high = fit.get_k_off_initial_guess()
    assert start[1] == pytest.approx(0.04, rel=1e-5)
    assert (low[1], high[1]) == pytest.approx((start[1] / 700, start[1] * 700))


def test_koff_initialization_uses_only_valid_paired_samples(monkeypatch):
    time = np.arange(8.0)
    signal = np.exp(-0.02 * time)
    partly_missing = signal.copy()
    partly_missing[4] = np.nan
    fitter = KineticsFitter(
        [time] * 6, [signal] * 6, [0.5] * 6,
        [["invalid"], [], time, time, time, time],
        [[1.0], [], signal[:-1], np.zeros_like(signal), -signal, partly_missing],
        trim_time=3,
    )

    def estimate(signals, times, *args):
        assert len(signals) == len(times) == 1
        np.testing.assert_array_equal(times[0], time[[3, 5, 6, 7]])
        np.testing.assert_array_equal(signals[0], signal[[3, 5, 6, 7]])
        return [0.02, signal[3]], None, [signal[[3, 5, 6, 7]]]

    monkeypatch.setattr("pykingenie.fitter_surface.fit_one_site_dissociation", estimate)

    assert fitter.get_k_off_initial_guess()[0] == [0.5, 0.02]


def test_calculate_ci95_failure_returns_empty_dataframe():
    fitter_surface = _create_synthetic_ss_fitter(
        ligand_conc=np.logspace(-3, 1, 6),
        steady_state_signal=np.linspace(0.1, 1.0, 6),
    )

    fitter_surface.calculate_ci95(shared_smax=True, fixed_t0=True, fit_ktr=False)

    assert isinstance(fitter_surface.fit_params_kinetics_ci95, pd.DataFrame)
    assert fitter_surface.fit_params_kinetics_ci95.empty


def test_create_export_df_fit_skips_dissociation_if_not_fitted():
    fitter_surface = KineticsFitter(
        time_assoc_lst=[np.array([0.0, 1.0])],
        association_signal_lst=[np.array([0.1, 0.2])],
        lig_conc_lst=[1.0],
        time_diss_lst=[np.array([0.0, 1.0])],
        dissociation_signal_lst=[np.array([0.2, 0.1])],
        smax_id=[0],
        name_lst=['synthetic'],
    )
    fitter_surface.signal_assoc_fit = [np.array([0.11, 0.19])]
    fitter_surface.signal_disso_fit = None

    df = fitter_surface.create_export_df(type='fit')
    assert set(df['Type']) == {'Association'}

def test_fit_one_site_association():

    fitter_surface = create_fitter(test_file_1)

    fitter_surface.fit_one_site_association(shared_smax=True, calc_loo=True)
    assert fitter_surface.Kd_ss is None
    assert fitter_surface.C50 == fitter_surface.Kd
    # Check if the fitting was successful - Kd should be between 9 and 11
    assert 9 < fitter_surface.Kd < 11, f"Expected Kd to be between 9 and 11, got {fitter_surface.Kd}."

    # Check create fitted data df
    df = fitter_surface.create_export_df(type='fit')

    assert isinstance(df, pd.DataFrame), "The exported data should be a pandas DataFrame."
    assert "Analyte_concentration_micromolar" in df.columns, "The DataFrame should contain the 'Analyte_concentration_micromolar' column."
    assert len(df) > 0, "The DataFrame should contain at least one row of data."

    assert "Association" in np.unique(df["Type"])
    assert "Dissociation" not in np.unique(df["Type"])

    fitter_surface.fit_steady_state()
    fitter_surface.fit_one_site_association(shared_smax=False,calc_loo = True)

    # Check if the fitting was successful - Kd should be between 9 and 11
    assert 9 < fitter_surface.Kd < 11, f"Expected Kd to be between 9 and 11, got {fitter_surface.Kd}."

    fs = fitter_surface
            
    # verify the fitted values - Kd-10_koff-0.01
    
    assert (fs.Kd_loo_mean - fs.Kd_loo_std*2) < 10 * 1.05 # 5 % tolerance error for Kd
    assert (fs.Kd_loo_mean + fs.Kd_loo_std*2) > 10 * 0.95 # 5 % tolerance error for Kd
    
    assert (fs.k_off_loo_mean - fs.k_off_loo_std*2) < 0.01 * 1.05 # 5 % tolerance error for k_off
    assert (fs.k_off_loo_mean + fs.k_off_loo_std*2) > 0.01 * 0.95 # 5 % tolerance error for k_off
    


def test_fit_one_site_dissociation_with_timelimit():

    fitter_surface = create_fitter(test_file_1)
    fitter_surface.fit_one_site_dissociation(time_limit=60,calc_loo=True)

    # Check if the fitting was successful - k_off should be between 0.009 and 0.011
    assert 0.009 < fitter_surface.k_off < 0.011, f"Expected k_off to be between 0.009 and 0.011, got {fitter_surface.k_off}."

    fs = fitter_surface
                
    assert (fs.k_off_loo_mean - fs.k_off_loo_std*2) < 0.01 * 1.05 # 5 % tolerance error for k_off
    assert (fs.k_off_loo_mean + fs.k_off_loo_std*2) > 0.01 * 0.95 # 5 % tolerance error for k_off


def test_dissociation_only_fit_skips_unidentifiable_leave_one_out_folds():
    elapsed = np.arange(21.0)
    signal = 4 * np.exp(-0.03 * elapsed)
    fitter = KineticsFitter([elapsed], [signal], [0.1], [elapsed], [signal], trim_time=5)

    fitter.fit_one_site_dissociation(calc_loo=True)

    assert fitter.k_off == pytest.approx(0.03)
    assert fitter.k_off_loo == []
    assert np.isnan(fitter.k_off_loo_mean)
    assert np.isnan(fitter.k_off_loo_std)


def test_dissociation_only_fit_requires_dissociation_phases():
    times = np.arange(21.0)
    fitter = KineticsFitter([times], [times], [0.1])

    with pytest.raises(ValueError, match="requires dissociation signals and times"):
        fitter.fit_one_site_dissociation()


def test_fit_single_exponentials():

    fitter_surface = create_fitter(test_file_1)
    fitter_surface.fit_single_exponentials()

    expected = [0.010200452389933872, 0.010440995257854515, 0.010970189567279933, 0.012134417048015848,
              0.014695717505634857, 0.020330578512396707, 0.032727272727272744, 0.05999999999999999]

    np.testing.assert_almost_equal(
        fitter_surface.k_obs,
        expected,
        decimal=3,
        err_msg="The k_obs values should be close to the expected values."
    )


@pytest.mark.parametrize("error", [RuntimeError, ValueError, TypeError, None],
                         ids=["nonconvergence", "invalid-value", "invalid-shape", "nonfinite-result"])
def test_fit_single_exponentials_keeps_nan_for_unfittable_curve(monkeypatch, error):

    import pykingenie.fitter_surface as module

    fitter_surface = create_fitter(test_file_1)
    original = module.fit_single_exponential_fast
    calls = []

    def fail_on_second_curve(y, t):
        calls.append(1)
        if len(calls) == 2:
            if error is not None:
                raise error("could not fit this trace")
            return [0.0, 1.0, np.inf], None, None
        return original(y, t)

    monkeypatch.setattr(module, "fit_single_exponential_fast", fail_on_second_curve)
    fitter_surface.fit_single_exponentials()

    assert np.isnan(fitter_surface.k_obs[1])
    assert np.isfinite(np.delete(fitter_surface.k_obs, 1)).all()

def test_fit_single_exponentials_uses_distinct_finite_points_after_trimming():
    time = np.arange(12.0)
    signal = 2.0 * (1 - np.exp(-0.2 * time))
    nonfinite = signal.copy()
    nonfinite[-1] = np.nan
    fitter = KineticsFitter(
        [[], time[:4], [0., 2., 2., 3., 3.], time, time[:-1], time.tolist()],
        [[], signal[:4], signal[:5], nonfinite, signal, signal.tolist()],
        [1.0] * 6, trim_time=2,
    )
    fitter.fit_single_exponentials()

    assert np.isnan(np.asarray(fitter.k_obs)[[0, 1, 2, 4]]).all()
    assert fitter.k_obs[3] == pytest.approx(0.2)  # One missing reading leaves enough valid points.
    assert fitter.k_obs[-1] == pytest.approx(0.2)


def test_kobs_skips_constant_retained_signals_but_keeps_small_responses():
    time = np.arange(121.0)
    plateau = np.full_like(time, 5.0)
    plateau[:2] = [0.0, 2.0]
    tiny = 2e-9 * (1 - np.exp(-0.1 * time))
    fitter = KineticsFitter(
        [time] * 4, [np.zeros_like(time), np.ones_like(time), plateau, tiny],
        [0.0, 0.15, 0.5, 1.0], trim_time=2.0,
    )
    fitter.fit_single_exponentials()

    assert np.isnan(fitter.k_obs[:3]).all()
    assert fitter.k_obs[3] == pytest.approx(0.1)


def test_fit_one_site_assoc_and_disso_0():

    fitter_surface = create_fitter(test_file_1)
    fitter_surface.fit_steady_state()

    # fit with shared_smax=True, fixed_t0=True and fit_ktr=False
    fitter_surface.fit_one_site_assoc_and_disso(shared_smax=True,fixed_t0=True,fit_ktr=False)

    # Check create fitted data df
    df = fitter_surface.create_export_df(type='fit')

    assert isinstance(df, pd.DataFrame), "The exported data should be a pandas DataFrame."
    assert "Analyte_concentration_micromolar" in df.columns, "The DataFrame should contain the 'Analyte_concentration_micromolar' column."
    assert len(df) > 0, "The DataFrame should contain at least one row of data."

    assert "Association" in np.unique(df["Type"])
    assert "Dissociation" in np.unique(df["Type"])

    # Compute the asymmetric interval for Kd
    fitter_surface.calculate_ci95(shared_smax=True,fixed_t0=True,fit_ktr=False)

    ci95 = fitter_surface.fit_params_kinetics_ci95

    # Edited with AI assistance: this data is noise-free, so the interval is only about
    # 1e-14 wide (relative) and its limits can both round to the estimate.
    assert all(ci95.iloc[:, 1] <= ci95.iloc[:, 2]), \
              "The lower bound of the 95% CI should not exceed the upper bound."

    # fit with shared_smax=False, fixed_t0=True and fit_ktr=False
    fitter_surface.fit_one_site_assoc_and_disso(shared_smax=False,fixed_t0=True,fit_ktr=False)
    fitter_surface.calculate_ci95(shared_smax=False,fixed_t0=True,fit_ktr=False)

    ci95 = fitter_surface.fit_params_kinetics_ci95

    # Edited with AI assistance: this data is noise-free, so the interval is only about
    # 1e-14 wide (relative) and its limits can both round to the estimate.
    assert all(ci95.iloc[:, 1] <= ci95.iloc[:, 2]), \
              "The lower bound of the 95% CI should not exceed the upper bound."

    # fit with shared_smax=False, fixed_t0=False and fit_ktr=False
    fitter_surface.fit_one_site_assoc_and_disso(shared_smax=False,fixed_t0=False,fit_ktr=False)

    # Verify that the number of fitted parameters is correct:
    # we expect smax, Kd, koff plus one t0 per curve
    n_fitted_params = len(fitter_surface.params)

    assert n_fitted_params == 3 + len(fitter_surface.lig_conc_lst), \
           f"Expected 3 + {len(fitter_surface.lig_conc_lst)} t0 parameters, got {n_fitted_params}."


def test_fit_two_site_assoc_and_disso_df_shapes_kingenie_csv():
    """
    Regression test based on test.py workflow and
    simulation_KinGenie_kon-0.5_koff-0.005_sigma-1_plRmax-3.5_pl2_Rmax-7.csv.

    Validate that the completed two-site fitting method creates parameter/error
    dataframes with correct shape for:
    - per-curve Smax pair fitting (shared_smax=False)
    - global Smax pair fitting (shared_smax=True with one shared smax_id)
    """

    # Ground truth from filename:
    # simulation_KinGenie_kon-0.5_koff-0.005_sigma-1_plRmax-3.5_pl2_Rmax-7.csv
    kon_true = 0.5
    koff_true = 0.005
    sigma_true = 1.0
    rmax_pl_true = 3.5
    rmax_lpl_true = 7.0
    kd_true = koff_true / kon_true

    # Generate a list of combinations of shared_smax, fit_sigma, and fixed_t0 to test.
    combinations = list(product([False, True], repeat=3))

    # Test across combinations of shared_smax and sigma fitting.
    for shared_smax, fit_sigma, fixed_t0 in combinations:

        fitter_surface = create_fitter(test_file_4)
        fitter_surface.fit_steady_state_one_site()

        n_curves = len(fitter_surface.assoc_lst)
        if shared_smax:
            # Force one global Smax group for this branch.
            fitter_surface.smax_id = [0 for _ in range(n_curves)]

        fitter_surface.fit_two_site_assoc_and_disso(
            shared_smax=shared_smax,
            fit_sigma=fit_sigma,
            fixed_t0=fixed_t0,
            calc_loo=True
        )

        df_fit = fitter_surface.fit_params_kinetics
        df_err = fitter_surface.fit_params_kinetics_error

        assert isinstance(df_fit, pd.DataFrame)
        assert isinstance(df_err, pd.DataFrame)

        for col in ['Kd [µM]', 'k_off [1/s]', 'Rmax_PL', 'Rmax_LPL']:
            assert col in df_fit.columns
            assert col in df_err.columns

        if fit_sigma:
            assert 'sigma' in df_fit.columns
            assert 'sigma' in df_err.columns
        else:
            assert 'sigma' not in df_fit.columns
            assert 'sigma' not in df_err.columns

        sigma = df_fit['sigma'].iloc[0] if fit_sigma else 1
        assert steady_state_two_site_cooperative(
            fitter_surface.C50, 1, 2, fitter_surface.Kd, sigma) == pytest.approx(1)

        expected_rows = 1 if shared_smax else n_curves
        assert len(df_fit) == expected_rows
        assert len(df_err) == expected_rows

        expected_n_params = 2 + fit_sigma + 2 * (1 if shared_smax else n_curves)
        
        if not fixed_t0:
            expected_n_params += np.max(fitter_surface.smax_id) + 1  # t0 per curve

        assert len(fitter_surface.params) == expected_n_params

        # Parameter checks (tolerances are intentionally moderate for nonlinear global fits).
        assert np.isclose(float(df_fit['Kd [µM]'].median()), kd_true, rtol=0.6)
        assert np.isclose(float(df_fit['k_off [1/s]'].median()), koff_true, rtol=0.6)
        assert np.isclose(float(df_fit['Rmax_PL'].median()), rmax_pl_true, rtol=0.4)
        assert np.isclose(float(df_fit['Rmax_LPL'].median()), rmax_lpl_true, rtol=0.4)

        if fit_sigma:
            assert np.isclose(float(df_fit['sigma'].median()), sigma_true, rtol=0.5)

        assert '(Derived) k_on [1/µM/s]' in df_fit.columns
        assert np.isclose(float(df_fit['(Derived) k_on [1/µM/s]'].median()), kon_true, rtol=0.8)

        fs = fitter_surface
        
        # verify the fitted values - kon-0.5_koff-0.005_sigma-1_plRmax-3.5_pl2_Rmax-7
        Kd_true = 0.005 / 0.5

        assert (fs.Kd_loo_mean - fs.Kd_loo_std*2) < Kd_true * 1.05 # 5 % tolerance error for Kd
        assert (fs.Kd_loo_mean + fs.Kd_loo_std*2) > Kd_true * 0.95 # 5 % tolerance error for Kd

        assert (fs.k_off_loo_mean - fs.k_off_loo_std*2) < 0.005 * 1.05 # 5 % tolerance error for k_off
        assert (fs.k_off_loo_mean + fs.k_off_loo_std*2) > 0.005 * 0.95 # 5 % tolerance error for k_off


def test_fit_one_site_assoc_and_disso_1():

    fitter_surface = create_fitter(test_file_2)

    fitter_surface.Smax_upper_bound_factor = 50
    fitter_surface.fit_one_site_assoc_and_disso(shared_smax=True, fixed_t0=True, fit_ktr=True, calc_loo=True)
    assert fitter_surface.Kd_ss is None

    # Check if ktr is between 0.004 and 0.006
    ktr_fitted = fitter_surface.fit_params_kinetics['Ktr'].iloc[0]

    assert 0.004 < ktr_fitted < 0.006, f"Expected ktr to be between 0.004 and 0.006, got {ktr_fitted}."

    fs = fitter_surface
    
    # verify the fitted values - Kd-0.5_koff-0.01_Ktr-0.005
    # We check betw
    assert (fs.Kd_loo_mean - fs.Kd_loo_std*2) < 0.5 * 1.05 # 5 % tolerance error for Kd
    assert (fs.Kd_loo_mean + fs.Kd_loo_std*2) > 0.5 * 0.95 # 5 % tolerance error for Kd

    assert (fs.k_off_loo_mean - fs.k_off_loo_std*2) < 0.01 * 1.05 # 5 % tolerance error for k_off
    assert (fs.k_off_loo_mean + fs.k_off_loo_std*2) > 0.01 * 0.95 # 5 % tolerance error for k_off

    assert (fs.ktr_loo_means[0] - fs.ktr_loo_stds[0]*2) < 0.005 * 1.3 # 30 % tolerance error for Ktr
    assert (fs.ktr_loo_means[0] + fs.ktr_loo_stds[0]*2) > 0.005 * 0.7 # 30 % tolerance error for Ktr


def test_fit_one_site_assoc_and_disso_2():

    fitter_surface = create_fitter(test_file_2)
    fitter_surface.Kd_ss = 0.5
    fitter_surface.Smax_upper_bound_factor = 50

    # Now we test the fitting with not shared Smax
    fitter_surface.fit_one_site_assoc_and_disso(shared_smax=False, fixed_t0=True, fit_ktr=True, calc_loo=True)

    # Check if ktr is between 0.004 and 0.006
    ktr_fitted = fitter_surface.fit_params_kinetics['Ktr'].iloc[0]

    assert 0.004 < ktr_fitted < 0.006, f"Expected ktr to be between 0.004 and 0.006, got {ktr_fitted}."

    fs = fitter_surface
    
    # verify the fitted values - Kd-0.5_koff-0.01_Ktr-0.005
    # We check betw
    assert (fs.Kd_loo_mean - fs.Kd_loo_std*2) < 0.5 * 1.05 # 5 % tolerance error for Kd
    assert (fs.Kd_loo_mean + fs.Kd_loo_std*2) > 0.5 * 0.95 # 5 % tolerance error for Kd

    assert (fs.k_off_loo_mean - fs.k_off_loo_std*2) < 0.01 * 1.05 # 5 % tolerance error for k_off
    assert (fs.k_off_loo_mean + fs.k_off_loo_std*2) > 0.01 * 0.95 # 5 % tolerance error for k_off

    assert (fs.ktr_loo_means[0] - fs.ktr_loo_stds[0]*2) < 0.005 * 1.3 # 30 % tolerance error for Ktr
    assert (fs.ktr_loo_means[0] + fs.ktr_loo_stds[0]*2) > 0.005 * 0.7 # 30 % tolerance error for Ktr


def test_fit_one_site_assoc_and_disso_3():

    fitter_surface = create_fitter(test_file_2)
    fitter_surface.Kd_ss = 0.5
    fitter_surface.Smax_upper_bound_factor = 50
    # Now we test the fitting with shared_smax=False and fixed_t0=False
    fitter_surface.fit_one_site_assoc_and_disso(shared_smax=True, fixed_t0=False, fit_ktr=True, calc_loo=True)

    # Check if ktr is between 0.004 and 0.006
    ktr_fitted = fitter_surface.fit_params_kinetics['Ktr'].iloc[0]

    assert 0.004 < ktr_fitted < 0.006, f"Expected ktr to be between 0.004 and 0.006, got {ktr_fitted}."

    # check that the number of fitted parameters is correct: we expect smax, Kd, koff, ktr plus one t0 per Smax group
    n_fitted_params = len(fitter_surface.params)

    assert n_fitted_params == 4 + len(fitter_surface.lig_conc_lst_per_id), \
           f"Expected 4 + {len(fitter_surface.lig_conc_lst_per_id)} t0 parameters, got {n_fitted_params}."

    # Check the loo dataframe is created and has the correct shape
    assert isinstance(fitter_surface.df_fit_loo, pd.DataFrame), "The loo dataframe should be a pandas DataFrame."

    fs = fitter_surface
    
    # verify the fitted values - Kd-0.5_koff-0.01_Ktr-0.005
    # We check betw
    assert (fs.Kd_loo_mean - fs.Kd_loo_std*2) < 0.5 * 1.05 # 5 % tolerance error for Kd
    assert (fs.Kd_loo_mean + fs.Kd_loo_std*2) > 0.5 * 0.95 # 5 % tolerance error for Kd

    assert (fs.k_off_loo_mean - fs.k_off_loo_std*2) < 0.01 * 1.05 # 5 % tolerance error for k_off
    assert (fs.k_off_loo_mean + fs.k_off_loo_std*2) > 0.01 * 0.95 # 5 % tolerance error for k_off

    assert (fs.ktr_loo_means[0] - fs.ktr_loo_stds[0]*2) < 0.005 * 1.3 # 30 % tolerance error for Ktr
    assert (fs.ktr_loo_means[0] + fs.ktr_loo_stds[0]*2) > 0.005 * 0.7 # 30 % tolerance error for Ktr


def _reuse_induced_traces(solver):
    """Reuse identical phase predictions while the optimizer varies one trace's Smax."""
    @lru_cache(maxsize=128)
    def evaluate(clock, *args, **kwargs):
        return solver(np.frombuffer(clock, dtype=float), *args, **kwargs)

    def solve(time, *args, **kwargs):
        # The fitter passes 1-D float clocks. Include every sample and all model
        # arguments in the key, and keep the cached result private.
        return evaluate(time.tobytes(), *args, **kwargs).copy()

    return solve


@lru_cache(maxsize=2)
def _fit_induced_csv(path, shared_smax):
    fitter = create_fitter(path)
    fitter.fit_steady_state()
    with pytest.MonkeyPatch.context() as patch:
        if not shared_smax:
            for name in ("solve_induced_fit_association", "solve_induced_fit_dissociation"):
                patch.setattr(fitting_surface, name, _reuse_induced_traces(getattr(fitting_surface, name)))
        fitter.fit_one_site_if_assoc_and_disso(shared_smax=shared_smax, calc_loo=True)
    return fitter


def fitted_induced_csv(path, shared_smax):
    """Share the expensive fit with the correlation tests, isolating all mutable state."""
    return deepcopy(_fit_induced_csv(path, shared_smax))


def test_fit_one_site_assoc_and_disso_if():
    # Edited with AI assistance and reviewed by a human in PR #18: check C50 because kc and krev are poorly resolved.

    fitter_surface = fitted_induced_csv(INDUCED_FIT, shared_smax=True)

    # Simulated with kon 0.1, koff 0.01, kc 1 and krev 10. The conformational step is
    # fast and mostly reversed, so it only lowers C50 to
    # (koff/kon) * krev / (kc + krev) = 0.0909 µM; kc and krev are not determined
    # separately by these curves, and are not checked.
    fs = fitter_surface
    assert 0.08 < fs.k_on < 0.12, f"Expected k_on to be between 0.08 and 0.12, got {fs.k_on}."
    assert 0.008 < fs.k_off < 0.012, f"Expected k_off to be between 0.008 and 0.012, got {fs.k_off}."
    c50 = fs.C50
    assert np.isclose(c50, 0.1 / 1.1, rtol=0.02, atol=0), f"Expected C50 near 0.0909, got {c50}."

    # Check the loo dataframe is created and has the correct shape
    assert isinstance(fs.df_fit_loo, pd.DataFrame), "The loo dataframe should be a pandas DataFrame."

    assert (fs.k_on_loo_mean - fs.k_on_loo_std*2) < 0.1 * 1.05 # 5 % tolerance error for k_on
    assert (fs.k_on_loo_mean + fs.k_on_loo_std*2) > 0.1 * 0.95 # 5 % tolerance error for k_on

    # Edited with AI assistance: koff trades off against kc and krev along a valley of
    # equally good fits. Even on these noise-free curves a fit with koff 5 % low
    # reproduces the data to an SSR of 6e-16, so koff is checked with the same
    # 20 % band as the fit above.
    assert 0.008 < fs.k_off_loo_mean < 0.012, f"Expected k_off LOO mean between 0.008 and 0.012, got {fs.k_off_loo_mean}."

def test_fit_one_site_assoc_and_disso_if_non_shared_smax():
    # Edited with AI assistance and reviewed by a human in PR #18: check C50 because kc and krev are poorly resolved.

    fitter_surface = fitted_induced_csv(INDUCED_FIT, shared_smax=False)

    # Simulated with kon 0.1, koff 0.01, kc 1 and krev 10. The conformational step is
    # fast and mostly reversed, so it only lowers C50 to
    # (koff/kon) * krev / (kc + krev) = 0.0909 µM; kc and krev are not determined
    # separately by these curves, and are not checked.
    fs = fitter_surface
    assert 0.08 < fs.k_on < 0.12, f"Expected k_on to be between 0.08 and 0.12, got {fs.k_on}."
    assert 0.008 < fs.k_off < 0.012, f"Expected k_off to be between 0.008 and 0.012, got {fs.k_off}."
    c50 = fs.get_C50()
    assert np.isclose(c50, 0.1 / 1.1, rtol=0.02, atol=0), f"Expected C50 near 0.0909, got {c50}."
    np.testing.assert_allclose(fs.Smax, np.full(len(fs.lig_conc_lst), 5.0), rtol=0.02)
    assert len(fs.k_on_loo) == len(fs.k_off_loo) == len(fs.lig_conc_lst)

    # Check the loo dataframe is created and has the correct shape
    assert isinstance(fs.df_fit_loo, pd.DataFrame), "The loo dataframe should be a pandas DataFrame."

    assert (fs.k_on_loo_mean - fs.k_on_loo_std*2) < 0.1 * 1.05 # 5 % tolerance error for k_on
    assert (fs.k_on_loo_mean + fs.k_on_loo_std*2) > 0.1 * 0.95 # 5 % tolerance error for k_on

    assert (fs.k_off_loo_mean - fs.k_off_loo_std*2) < 0.01 * 1.05 # 5 % tolerance error for k_off
    assert (fs.k_off_loo_mean + fs.k_off_loo_std*2) > 0.01 * 0.95 # 5 % tolerance error for k_off


def test_joint_refit_respects_physical_upper_limits():
    def refit(*, initial_parameters, low_bounds, high_bounds):
        np.testing.assert_allclose(high_bounds, [10.0, 1.0])
        return initial_parameters, None, [], []

    *_, high = re_fit_2(
        [0.99, 0.99], None, [], [], refit,
        low_bounds=[0.0, 0.0], high_bounds=[1.0, 1.0], times=1,
        high_limits=[np.inf, 1.0],
    )

    np.testing.assert_allclose(high, [10.0, 1.0])
