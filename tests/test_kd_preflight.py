"""Grid validation must complete before even the first dataset is refitted."""

from copy import deepcopy
import numpy as np
import pytest
from pykingenie import KineticsAnalyzer
from .test_active_kinetic_table import sample


@pytest.mark.parametrize("left,right", [
    ([], None), ([True], [1]), ([1, np.nan], [2]), ([1], [np.inf]), (["0.3"], [3]),
    ([1], [1]), ([200], None), (None, [.0001]), ([.001], [.002]),
])
def test_invalid_grid_keeps_active_fit_and_qc(left, right):
    analyzer = KineticsAnalyzer()
    fit = sample()
    analyzer.add_fitting(fit, "A")
    analyzer.submit_kinetics_fitting(force=True)
    table = analyzer.get_fitting_results()
    qc = deepcopy(analyzer.postfit_qc_results)
    old = fit.active_fit_result
    with pytest.raises(ValueError, match="Kd"):
        analyzer.submit_kinetics_fitting("heterogeneous_ligand", Kd1_values=left, Kd2_values=right, force=True)
    assert old is not None and old == fit.active_fit_result
    assert table.equals(analyzer.get_fitting_results())
    assert qc == analyzer.postfit_qc_results


def test_last_dataset_cannot_partially_replace_batch():
    analyzer = KineticsAnalyzer()
    a, b = sample(), sample()
    b.lig_conc_lst = [10 * v for v in b.lig_conc_lst]
    analyzer.add_fitting(a, "A")
    analyzer.add_fitting(b, "B")
    analyzer.submit_kinetics_fitting(force=True)
    old = a.fit_params_kinetics
    with pytest.raises(ValueError, match="B:.*Kd2"):
        analyzer.submit_kinetics_fitting("heterogeneous_ligand", Kd1_values=[.05], Kd2_values=[.2], force=True)
    assert a.fit_params_kinetics is old and old is not None


@pytest.mark.parametrize("left,right", [([.01], None), (None, [5]), (np.array([.1]), [1.])])
def test_valid_partial_grid_leaves_no_seed_results(left, right):
    fit = sample()
    fit.validate_heterogeneous_grid(left, right, shared_smax=False)
    assert not fit.fit_results and fit.active_fit_result is None
