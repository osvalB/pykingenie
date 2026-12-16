"""Surface fits must read each injection from its registered experiment."""

import numpy as np
import pandas as pd
import pytest

from pykingenie import KineticsAnalyzer
from .test_surface_csv import concs, load


def test_shared_internal_name_preserves_both_registered_runs():
    analyzer = KineticsAnalyzer()
    for number in (1, 2):
        experiment = load(concentrations=concs)
        # Both imports have the same sample, sensor names and step locations.
        for step, signal in enumerate(experiment.ys[0]):
            signal[:] = 100 * number + step
        analyzer.add_experiment(experiment, f"run{number}")
    originals = [e.ligand_conc_df.copy() for e in analyzer.experiments.values()]

    analyzer.merge_ligand_conc_df()
    table = analyzer.combined_ligand_conc_df.query("Sensor == 'A1'")
    assert table["Experiment"].tolist() == ["run1"] * 5 + ["run2"] * 5
    assert table["Smax_ID"].nunique() == 2
    analyzer.generate_fittings(table)
    fit = analyzer.fittings["sample"]

    # Trace order can change when grouping by injection time or cycle.
    actual = sorted((a[0], d[0], c) for a, d, c in
                    zip(fit.assoc_lst, fit.disso_lst, fit.lig_conc_lst))
    expected = [(100 * run + 3 + 2*i, 100 * run + 4 + 2*i, c)
                for run in (1, 2) for i, c in enumerate(concs)]
    np.testing.assert_allclose(actual, expected)
    for experiment, original in zip(analyzer.experiments.values(), originals):
        pd.testing.assert_frame_equal(experiment.ligand_conc_df, original)


def test_only_second_run_has_rows():
    analyzer = KineticsAnalyzer()
    empty = load(concentrations=concs)
    empty.ligand_conc_df = empty.ligand_conc_df.iloc[:0]
    analyzer.add_experiment(empty, "empty")
    analyzer.add_experiment(load(concentrations=concs), "second")
    analyzer.merge_ligand_conc_df()
    assert set(analyzer.combined_ligand_conc_df["Experiment"]) == {"second"}


def test_compact_single_run_table_becomes_ambiguous_after_adding_a_run():
    analyzer = KineticsAnalyzer()
    analyzer.add_experiment(load(concentrations=concs), "first")
    analyzer.merge_ligand_conc_df()
    table = analyzer.combined_ligand_conc_df
    assert "Experiment" not in table
    analyzer.generate_fittings(table)
    assert "sample" in analyzer.fittings

    analyzer.add_experiment(load(concentrations=concs), "second")
    with pytest.raises(ValueError, match="Experiment"):
        analyzer.generate_fittings(table)


@pytest.mark.parametrize("empty_first", [False, True])
def test_prefiltered_later_dose_keeps_both_phases(empty_first):
    """A single surviving dose must not be paired with the first injection."""
    analyzer = KineticsAnalyzer()
    if empty_first:
        empty = load(concentrations=concs)
        empty.ligand_conc_df = empty.ligand_conc_df.iloc[:0]
        analyzer.add_experiment(empty, "empty")
    run = load(concentrations=concs)
    run.ligand_conc_df = run.ligand_conc_df.iloc[[4]].copy()
    analyzer.add_experiment(run, "last")
    analyzer.merge_ligand_conc_df()
    analyzer.generate_fittings(analyzer.combined_ligand_conc_df)
    fit = analyzer.fittings["sample"]
    assert fit.lig_conc_lst == [concs[-1]]
    np.testing.assert_array_equal(fit.assoc_lst[0], run.ys[0][11])
    np.testing.assert_array_equal(fit.disso_lst[0], run.ys[0][12])


@pytest.mark.parametrize("repeated", [False, True])
def test_prefiltered_later_loading_or_replicate_keeps_injection(repeated):
    """Select the second injection by loading location or replicate number."""
    from .test_surface_csv import load_mck

    run = load_mck()
    run.ligand_conc_df = run.ligand_conc_df.iloc[[1]].copy()
    if repeated:
        run.df_steps.loc[9, "Loading_location"] = "2"
        run.ligand_conc_df["Loading_location"] = "2"
        run.ligand_conc_df["Replicate"] = 2
    analyzer = KineticsAnalyzer()
    analyzer.add_experiment(run, "one")
    analyzer.merge_ligand_conc_df()
    analyzer.generate_fittings(analyzer.combined_ligand_conc_df)
    fit, = analyzer.fittings.values()
    np.testing.assert_array_equal(fit.assoc_lst[0], run.ys[0][9])
    np.testing.assert_array_equal(fit.disso_lst[0], run.ys[0][10])


def test_prefiltered_table_keeps_locations_without_step_metadata():
    """Keep both coordinates if missing metadata prevents checking for other injections."""
    run = load(concentrations=concs)
    source = run.ligand_conc_df.iloc[[4]].copy()
    run.ligand_conc_df = source.copy()
    analyzer = KineticsAnalyzer()
    analyzer.add_experiment(run, "last")
    run.df_steps = None
    analyzer.merge_ligand_conc_df()
    table = analyzer.combined_ligand_conc_df
    for field in ("Analyte_location", "Loading_location"):
        assert table[field].tolist() == source[field].astype(int).tolist()
    pd.testing.assert_frame_equal(run.ligand_conc_df, source)
