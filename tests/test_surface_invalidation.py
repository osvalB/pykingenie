"""Sensor edits invalidate only results using that registered sensor."""

from copy import deepcopy
import pytest

from pykingenie import KineticsAnalyzer
from .test_surface_csv import load, concs


@pytest.fixture
def pair():
    analyzer = KineticsAnalyzer()
    for name in ("A", "B"):
        analyzer.add_experiment(load(concentrations=concs), name)
    analyzer.merge_ligand_conc_df()
    data = analyzer.combined_ligand_conc_df.query("Sensor == 'A1'").copy()
    data["SampleID"] = data["Experiment"]
    analyzer.generate_fittings(data)
    return analyzer


@pytest.mark.parametrize("action", ["replace", "experiment", "delete", "align", "subtract"])
def test_dependency_is_scoped_to_the_registered_source(pair, action):
    run = pair.experiments["A"]
    before = pair.fittings["B"]
    if action == "replace":
        pair.add_experiment(deepcopy(run), "A")
    elif action == "experiment":
        pair.delete_experiment("A")
    elif action == "delete":
        run.delete_sensors(["A1"])
        assert len(run.xs) == len(run.ys) == run.no_sensors == len(run.sensor_names) == 1
        assert "A1" not in set(run.ligand_conc_df.Sensor)
    elif action == "align":
        run.align_association(["A1"], new_names=True)
    else:
        run.subtract_experiment(pair.experiments["B"])
    assert pair.last_invalidation == {"removed": ["A"], "warnings": []}
    assert pair.fittings == {"B": before}


def test_copies_and_unused_sensors_preserve_results(pair):
    run = pair.experiments["A"]
    before = pair.fittings.copy()
    run.align_association(["A1"], inplace=False)
    run.delete_sensors([run.sensor_names[-1]])
    assert pair.fittings == before and not pair.last_invalidation["removed"]
    other = deepcopy(pair)
    other.experiments["A"].delete_sensors(["A1"])
    assert list(other.fittings) == ["B"] and pair.fittings == before


def test_stale_neighbor_cannot_leave_deleted_rows_in_combined_table(pair):
    pair.submit_kinetics_fitting(force=True)
    assert set(pair.get_fitting_results().Name) == {"A", "B"}
    pair.fittings["B"].assoc_lst[0][0] += 1
    with pytest.warns(UserWarning, match="Cleared.*B:"):
        pair.experiments["A"].delete_sensors("A1")
    assert pair.fit_params_kinetics_all.empty and pair.last_invalidation["warnings"]
    assert pair.fittings_names == ["B"] and set(pair.postfit_qc_results) == {"B"}


def test_renamed_sensor_without_baseline_invalidates_original_source():
    panel = KineticsAnalyzer()
    panel.load(["./test_files/simulation_Kd-10_koff-0.01.csv"])
    panel.merge_ligand_conc_df()
    panel.generate_fittings(panel.combined_ligand_conc_df)
    experiment, = panel.experiments.values()
    source = experiment.sensor_names[0]
    experiment.align_association([source])
    assert not experiment.last_edited_sensors and panel.fittings
    experiment.align_association([source], new_names=True)
    assert experiment.last_edited_sensors == {source}
    assert not panel.fittings and source not in experiment.sensor_names
