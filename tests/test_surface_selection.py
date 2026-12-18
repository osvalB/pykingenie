"""Check repeated surface selections on the same analyzer."""

import pytest

from pykingenie import KineticsAnalyzer, KineticsFitter
from pykingenie.fitter_solution import KineticsFitterSolution
from .test_surface_csv import load_mck, mck_sensors, mck_truth


A, B = mck_truth


@pytest.fixture
def fitted_panel():
    """Fit two ligands and populate both the kinetic table and post-fit QC."""
    exp = load_mck()
    exp.subtraction(mck_sensors[:-1], "H1")
    exp.align_association()
    analyzer = KineticsAnalyzer()
    analyzer.add_experiment(exp, exp.name)
    analyzer.merge_ligand_conc_df()
    df = analyzer.combined_ligand_conc_df.copy()
    analyzer.generate_fittings(df)
    analyzer.submit_kinetics_fitting(shared_smax=True)
    assert set(analyzer.get_fitting_results()["Name"]) == {A, B}
    assert set(analyzer.postfit_qc_results) == {A, B}
    return analyzer, df


@pytest.mark.parametrize("selection", ["deselect", "filter", "zero"])
def test_regeneration_submits_only_eligible_samples(fitted_panel, selection):
    analyzer, df = fitted_panel
    if selection == "deselect":
        df.loc[df.SampleID == B, "Select"] = False
    elif selection == "filter":
        df = df[df.SampleID == A]
    else:
        concentration = next(c for c in df if "[Analyte]" in c)
        df.loc[df.SampleID == B, concentration] = 0

    analyzer.generate_fittings(df)
    assert list(analyzer.fittings) == analyzer.fittings_names == [A]
    assert analyzer.fit_params_kinetics_all.empty
    assert analyzer.postfit_qc_results == {}

    successful, failed = analyzer.submit_kinetics_fitting(shared_smax=True)
    assert successful == [analyzer.fittings[A]]
    assert failed == []
    assert set(analyzer.fit_params_kinetics_all["Name"]) == {A}
    assert set(analyzer.postfit_qc_results) == {A}


@pytest.mark.parametrize("empty_frame", [False, True])
def test_empty_selection_clears_surface_results(fitted_panel, empty_frame):
    analyzer, df = fitted_panel
    df["Select"] = False
    assert analyzer.generate_fittings(df.iloc[:0] if empty_frame else df) == []
    assert analyzer.fittings == {}
    assert analyzer.fittings_names == []
    assert analyzer.fit_params_kinetics_all.empty
    assert analyzer.postfit_qc_results == {}
    assert analyzer.submit_kinetics_fitting() == ([], [])


def test_regeneration_preserves_solution_fitting(fitted_panel):
    analyzer, df = fitted_panel
    solution = KineticsFitterSolution("solution", [], [], [], [])
    analyzer.add_fitting(solution, "solution")
    analyzer.generate_fittings(df[df.SampleID == A])
    assert analyzer.fittings_names == ["solution", A]
    assert analyzer.fittings["solution"] is solution


def test_append_updates_only_generated_samples(fitted_panel):
    analyzer, df = fitted_panel
    previous = analyzer.fittings.copy()
    verdict = analyzer.postfit_qc_results[B]
    df["Select"] = df.SampleID == A
    analyzer.generate_fittings(df, append=True)
    assert analyzer.fittings_names == [B, A]
    assert analyzer.fittings[A] is not previous[A]
    assert analyzer.fittings[B] is previous[B]
    assert analyzer.postfit_qc_results == {B: verdict}
    assert set(analyzer.fit_params_kinetics_all["Name"]) == {B}


def test_failed_generation_preserves_previous_batch(fitted_panel, monkeypatch):
    analyzer, df = fitted_panel
    previous = analyzer.fittings.copy()
    table = analyzer.fit_params_kinetics_all.copy()
    steady_state = KineticsFitter.get_steady_state

    def fail_second(fit):
        if fit.names[0].startswith(B):
            raise ValueError("invalid second sample")
        return steady_state(fit)

    monkeypatch.setattr(KineticsFitter, "get_steady_state", fail_second)
    with pytest.raises(ValueError, match="invalid second sample"):
        analyzer.generate_fittings(df)
    assert analyzer.fittings == previous
    assert analyzer.fittings_names == list(previous)
    assert analyzer.fit_params_kinetics_all.equals(table)
    assert set(analyzer.postfit_qc_results) == {A, B}


def test_append_rolls_back_if_retained_results_are_stale(fitted_panel):
    analyzer, df = fitted_panel
    previous = analyzer.fittings.copy()
    table = analyzer.fit_params_kinetics_all.copy()
    analyzer.fittings[B].lig_conc_lst[0] *= 2

    with pytest.raises(ValueError, match="Fitting data have changed"):
        analyzer.generate_fittings(df[df.SampleID == A], append=True)
    assert analyzer.fittings == previous
    assert analyzer.fittings_names == list(previous)
    assert analyzer.fit_params_kinetics_all.equals(table)
    assert set(analyzer.postfit_qc_results) == {A, B}

    # A full replacement can discard the stale sample without reading its result.
    analyzer.generate_fittings(df[df.SampleID == A])
    assert analyzer.fittings_names == [A]


@pytest.mark.parametrize("empty", [False, True])
def test_unselected_renamed_sensor_is_not_read(fitted_panel, empty):
    analyzer, df = fitted_panel
    exp, = analyzer.experiments.values()
    name = df.Sensor.iloc[0]
    df.loc[df.Sensor == name, "Select"] = False
    if empty:
        df["Select"] = False
    exp.align_association([name], inplace=True, new_names=True)
    analyzer.generate_fittings(df)
    assert list(analyzer.fittings) == ([] if empty else [A, B])
    assert analyzer.get_fitting_results().empty
    assert not analyzer.postfit_qc_results


def test_uncached_append_rejects_stale_retained_fit_before_replacing_anything():
    exp = load_mck()
    exp.subtraction(mck_sensors[:-1], "H1")
    exp.align_association()
    analyzer = KineticsAnalyzer()
    analyzer.add_experiment(exp, exp.name)
    analyzer.merge_ligand_conc_df()
    df = analyzer.combined_ligand_conc_df
    analyzer.generate_fittings(df)
    for fit in analyzer.fittings.values():
        fit.fit_one_site_assoc_and_disso()
    assert not hasattr(analyzer, "fit_params_kinetics_all")
    previous = analyzer.fittings.copy()
    analyzer.fittings[B].lig_conc_lst[0] *= 2
    with pytest.raises(ValueError, match="Fitting data have changed"):
        analyzer.generate_fittings(df[df.SampleID == A], append=True)
    assert analyzer.fittings == previous
    assert analyzer.fittings_names == list(previous)
    assert not hasattr(analyzer, "fit_params_kinetics_all")


def test_explicit_cycle_keeps_excluded_predecessor_on_other_sensor(fitted_panel):
    analyzer, df = fitted_panel
    pair = df[df.SampleID == A].iloc[:2].copy()
    pair["Cycle_ID"] = 9
    pair.loc[pair.index[0], "Select"] = False
    analyzer.generate_fittings(pair)
    assert tuple(analyzer.fittings[A].initial_state_traces) == (0,)
