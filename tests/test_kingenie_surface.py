import numpy as np
import pandas as pd
import pytest

from pykingenie import KineticsAnalyzer
from pykingenie.kingenie_surface import KinGenieCsv
from pykingenie.utils.signal_surface import (
    one_site_association_analytical,
    one_site_dissociation_analytical,
)

csv_file_single_cycle = "./test_files/single_cycle_kingenie.csv"
csv_file_multi_cycle  = "./test_files/multi_cycle_kingenie.csv"

kingenie_csv = KinGenieCsv('test_kingenie_csv')

def test_instance_creation():
    """
    Test the creation of a KinGenieCsv instance.
    """
    assert isinstance(kingenie_csv, KinGenieCsv), "The instance should be of type KinGenieCsv."
    assert kingenie_csv.name == "test_kingenie_csv"

def test_read_csv():

    kingenie_csv.read_csv(csv_file_single_cycle)

    assert len(kingenie_csv.xs) > 0, "The xs list should not be empty after reading a single cycle CSV file."

    kingenie_csv.read_csv(csv_file_multi_cycle)

    assert len(kingenie_csv.xs) > 0, "The xs list should not be empty after reading a multi-cycle CSV file."

def test_get_step_xy():
    """
    Test the get_step_xy method.
    """

    kingenie_csv.read_csv(csv_file_single_cycle)

    x = kingenie_csv.get_step_xy(kingenie_csv.sensor_names[0],
                                 location_loading=1, #  loading location for this simulated file
                                 location_sample=2,  # sample location for this simulated file
                                 step_type='ASSOC',
                                 replicate=1,
                                 type='x')
    
    # Check if x is a numpy array
    assert isinstance(x, np.ndarray), "The x should be a numpy array."

    y = kingenie_csv.get_step_xy(kingenie_csv.sensor_names[0],
                                    location_loading=1, #  loading location for this simulated file 
                                    location_sample=2,  # sample location for this simulated file
                                    step_type='ASSOC',
                                    replicate=1,
                                    type='y')
    
    # Check if y is a numpy array
    assert isinstance(y, np.ndarray), "The y should be a numpy array."

    x = kingenie_csv.get_step_xy(kingenie_csv.sensor_names[0],
                                    location_loading=1, #  loading location for this simulated file
                                    location_sample=3,  # sample location for this simulated file
                                    step_type='DISASSOC',   
                                    replicate=1,
                                    type='x')

    # Check if x is a numpy array
    assert isinstance(x, np.ndarray), "The x should be a numpy array."

    y = kingenie_csv.get_step_xy(kingenie_csv.sensor_names[0],
                                    location_loading=1, #  loading location for this simulated file
                                    location_sample=3,  # sample location for this simulated file
                                    step_type='DISASSOC',
                                    replicate=1,
                                    type='y')   
    # Check if y is a numpy array
    assert isinstance(y, np.ndarray), "The y should be a numpy array."


def test_one_multi_cycle_curve_imports_and_fits(tmp_path):
    data = pd.read_csv(csv_file_multi_cycle)
    curve = data.iloc[np.flatnonzero(data["Time"].diff() < 0)[-1]:]
    path = tmp_path / "one_curve.csv"
    curve.to_csv(path, index=False)

    analyzer = KineticsAnalyzer()
    exp = analyzer.load(path)
    assert exp.no_sensors == 1
    assert exp.no_steps == 2
    assert exp.df_steps["Start"].tolist() == [0., 300.]
    assert exp.ligand_conc_df["Concentration_micromolar"].tolist() == [0.1]
    np.testing.assert_allclose(np.concatenate(exp.ys[0]), curve["Signal"])

    analyzer.merge_ligand_conc_df()
    analyzer.generate_fittings(analyzer.combined_ligand_conc_df)
    fit = analyzer.fittings["simulation"]
    fit.fit_one_site_assoc_and_disso()
    np.testing.assert_allclose(fit.params, [0.5, 0.01, 5.], rtol=1e-5)


@pytest.mark.parametrize("doses", [[0.1, 0.2, 0.2, 0.4], [0.2, 0.2, 0.2]])
def test_repeated_single_cycle_doses_keep_each_injection(tmp_path, doses):
    time = np.arange(61.)
    wash = np.arange(21.)
    initial = 0.
    injections = []
    for i, dose in enumerate(doses):
        assoc = one_site_association_analytical(time, initial, 5., 0.01, 0.5, dose)
        disso = one_site_dissociation_analytical(wash, assoc[-1], 0.01)
        initial = disso[-1]
        injections.append(pd.DataFrame({
            "Time": np.r_[time, time[-1] + wash] + i * 80.,
            "Signal": np.r_[assoc, disso],
            "Smax": 5.,
            "Analyte_concentration_micromolar_constant": np.r_[np.full(time.size, dose), np.zeros(wash.size)],
            "Cycle": i + 1,
        }))
    path = tmp_path / "repeated.csv"
    # Cycle numbers identify acquisition order even if the export groups are reversed.
    pd.concat(injections[::-1]).to_csv(path, index=False)

    analyzer = KineticsAnalyzer()
    exp = analyzer.load(path)
    assert exp.no_sensors == 1
    assert exp.no_steps == 2 * len(doses)
    assert exp.df_steps["Type"].tolist() == ["ASSOC", "DISASSOC"] * len(doses)
    assert exp.ligand_conc_df["Concentration_micromolar"].tolist() == doses
    analyzer.merge_ligand_conc_df()
    analyzer.generate_fittings(analyzer.combined_ligand_conc_df)
    fit = analyzer.fittings["simulation"]
    np.testing.assert_allclose(fit.lig_conc_lst, doses)
    for i, injection in enumerate(injections):
        np.testing.assert_allclose(np.r_[fit.time_assoc_lst[i], fit.time_disso_lst[i]], injection["Time"])
        np.testing.assert_allclose(np.r_[fit.assoc_lst[i], fit.disso_lst[i]], injection["Signal"])
    fit.fit_one_site_assoc_and_disso()
    np.testing.assert_allclose(fit.params, [0.5, 0.01, 5.], rtol=1e-5)


@pytest.mark.parametrize("second_cycle", [[0., 0., 0.], [0.2, 0.4, 0.]])
def test_missing_or_ambiguous_dose_identifies_the_cycle(tmp_path, second_cycle):
    path = tmp_path / "invalid.csv"
    pd.DataFrame({
        "Time": [0, 1, 2, 2, 3, 4],
        "Signal": [0, 1, 0.5, 0.5, 1, 0.5],
        "Smax": 5.,
        "Analyte_concentration_micromolar_constant": [0.1, 0.1, 0., *second_cycle],
        "Cycle": [1, 1, 1, 2, 2, 2],
    }).to_csv(path, index=False)
    with pytest.raises(ValueError, match="Cycle 2.*one positive analyte concentration"):
        KinGenieCsv().read_csv(path)


@pytest.mark.parametrize("doses", [[.1, .2, .12, .1], [.1, .1, .1], [.1, .2, .2, .3]])
def test_mck_dose_after_wash_starts_an_independent_curve(tmp_path, doses):
    parts = []
    t, u = np.arange(61.), np.arange(21.)
    for dose in doses:
        assoc = one_site_association_analytical(t, 0., 10., .04, .6, dose)
        wash = one_site_dissociation_analytical(u, assoc[-1], .04)
        parts.append(pd.DataFrame({
            "Time": np.r_[t, t[-1] + u],
            "Signal": np.r_[assoc, wash],
            "Smax": 10.,
            "Analyte_concentration_micromolar_constant": np.r_[np.full(t.size, dose), np.zeros(u.size)],
        }))
    path = tmp_path / "repeat.csv"
    pd.concat(parts).to_csv(path, index=False)
    analyzer = KineticsAnalyzer()
    exp = analyzer.load(path)
    assert exp.no_sensors == len(doses)
    analyzer.merge_ligand_conc_df()
    analyzer.generate_fittings(analyzer.combined_ligand_conc_df)
    fit = analyzer.fittings["simulation"]
    assert fit.lig_conc_lst == doses
    for x, y, frame in zip(fit.assoc_lst, fit.disso_lst, parts, strict=True):
        np.testing.assert_allclose(np.r_[x, y], frame.Signal)
    fit.fit_one_site_assoc_and_disso()
    np.testing.assert_allclose(fit.params[:3], [.6, .04, 10.], rtol=1e-5)


@pytest.mark.parametrize("label", [np.nan, 1.5, np.inf])
def test_invalid_cycle_number_rejected_before_grouping(tmp_path, label):
    data = pd.read_csv(csv_file_single_cycle)
    data["Cycle"] = data["Cycle"].astype(float)
    data.loc[0, "Cycle"] = label
    path = tmp_path / "invalid-cycle.csv"
    data.to_csv(path, index=False)
    with pytest.raises(ValueError, match="cycle number"):
        KinGenieCsv().read_csv(path)
