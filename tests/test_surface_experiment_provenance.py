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
