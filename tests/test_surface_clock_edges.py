"""Missing phase-edge timestamps must behave like deleting only the unmeasured row."""

import numpy as np
import pytest

from pykingenie import KineticsAnalyzer, SurfaceCsvExperiment
from pykingenie.utils.fitting_surface import _sck_sampling_gaps
from pykingenie.utils.processing import association_state_flags

from .test_joint_sck_replicates import _one_site
from .test_surface_csv_single_cycle_models import CASES, write_single_cycle_files


def _edge_fit(tmp_path, model, edge, *, drop, recorded):
    traces = _one_site() if model in ("one", "assoc") else CASES[model]["sim"]()
    files = write_single_cycle_files(tmp_path, *traces, noise_sd=0.0)
    experiment = SurfaceCsvExperiment("example")
    experiment.read_files(*files, sample_id="sample")
    experiment.align_association()
    second = np.flatnonzero(experiment.df_steps.Type == "ASSOC")[1]
    step, index = (second - 1, -1) if edge == "wash" else (second, 0)
    if drop:
        for values in (experiment.xs[0], experiment.ys[0]):
            values[step] = np.delete(values[step], index)
    else:
        experiment.xs[0][step][index] = np.nan

    analyzer = KineticsAnalyzer()
    analyzer.add_experiment(experiment, experiment.name)
    analyzer.merge_ligand_conc_df()
    analyzer.generate_fittings(analyzer.combined_ligand_conc_df.copy())
    fit = analyzer.fittings["sample"]
    assert fit.cycle_transitions[1] == ((2.0, 0.0) if edge == "wash" else (1.0, 1.0))
    if not recorded:
        fit.cycle_transitions = None
    starts, chained = association_state_flags(
        fit.time_assoc_lst, fit.time_disso_lst, fit.cycle_id, cycle_transitions=fit.cycle_transitions)
    assert not starts[1] and chained[1]
    if model == "one":
        fit.fit_one_site_assoc_and_disso()
    elif model == "assoc":
        fit.fit_one_site_association()
    elif model == "two_to_one":
        fit.fit_two_site_assoc_and_disso(shared_smax=True)
    else:
        fit.fit_one_site_if_assoc_and_disso()
    return fit


@pytest.mark.parametrize("model", ["one", "assoc", "two_to_one", "one_to_one_if"])
@pytest.mark.parametrize("edge", ["wash", "association"])
@pytest.mark.parametrize("recorded", [True, False])
def test_missing_edge_preserves_carryover(tmp_path, model, edge, recorded):
    expected = _edge_fit(tmp_path, model, edge, drop=True, recorded=recorded)
    actual = _edge_fit(tmp_path, model, edge, drop=False, recorded=recorded)
    np.testing.assert_allclose(actual.params, expected.params, rtol=1e-5, atol=1e-9)
    keep = np.isfinite(actual.time_assoc_lst[1])
    predicted = np.asarray(actual.signal_assoc_fit[1])[keep]
    assert predicted[0] > 0
    np.testing.assert_allclose(predicted, expected.signal_assoc_fit[1], rtol=1e-5, atol=1e-9)


def test_missing_edges_without_ids_respect_restarts_and_untimed_washes():
    times = [[0, 1], [np.nan, 6, 7], [np.inf, 0, 1], [np.nan, 6]]
    washes = [[2, 5, -np.inf], [8, 10], [np.nan], [7, 8]]
    starts, chained = association_state_flags(times, washes)
    np.testing.assert_array_equal(starts, [True, False, True, False])
    np.testing.assert_array_equal(chained, [False, True, False, False])


@pytest.mark.parametrize("gap", [(np.nan, 0), (0, np.inf), (-1, 0), (1,)])
def test_bad_supplied_transition_is_rejected(gap):
    with pytest.raises(ValueError, match="two finite nonnegative gaps"):
        _sck_sampling_gaps((None, gap), 2)
