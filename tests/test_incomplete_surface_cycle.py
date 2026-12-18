"""Cycle identity does not require a final dissociation measurement."""

import numpy as np
import pytest

from pykingenie import KineticsAnalyzer
from .test_surface_csv import concs, load


@pytest.mark.parametrize("ending", [None, "BASELINE", "KREGENERATION", "LOADING"])
@pytest.mark.parametrize("reverse", [False, True])
def test_two_injections_remain_linked_per_sensor(ending, reverse):
    run = load(concentrations=concs)
    count = 6 if ending is None else 7
    run.df_steps = run.df_steps.iloc[:count].copy()
    if ending:
        run.df_steps.loc[6, "Type"] = ending
    run.no_steps = count
    run.xs = [sensor[:count] for sensor in run.xs]
    run.ys = [sensor[:count] for sensor in run.ys]
    run.ligand_conc_df = run.ligand_conc_df.groupby("Sensor").head(2).copy()
    analyzer = KineticsAnalyzer()
    analyzer.add_experiment(run, "two")
    analyzer.merge_ligand_conc_df()
    table = analyzer.combined_ligand_conc_df
    analyzer.generate_fittings(table.iloc[::-1] if reverse else table)
    fit = analyzer.fittings["sample"]
    np.testing.assert_allclose(fit.lig_conc_lst, concs[:2] * 2)
    assert tuple(fit.cycle_id) == (0, 0, 1, 1)
    assert fit.smax_id == [0, 0, 1, 1]
    assert [len(y) for y in fit.disso_lst] == [120, 0, 120, 0]
    with pytest.raises(ValueError, match="dissociation times and responses for trace 2"):
        fit.fit_one_site_assoc_and_disso()
