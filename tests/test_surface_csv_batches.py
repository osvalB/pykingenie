"""Identity and acquisition history when several surface files share an analyzer."""

import numpy as np
import pytest

from pykingenie import KineticsAnalyzer, read_surface_fitter, surface_csv_tables, write_surface_csv
from .test_active_kinetic_table import sample
from .test_association_identifiability import series
from .test_joint_sck_replicates import _experiment
from .test_surface_csv_roundtrip import assert_same_inputs


@pytest.mark.parametrize("trim,mode", [(0., "shuffle"), (.25, "shuffle"), (.25, "renumber"), (.25, "native")])
def test_joined_exports_match_one_fit_of_both_original_experiments(tmp_path, trim, mode):
    original, loaded = KineticsAnalyzer(), KineticsAnalyzer()
    for i in range(2):
        name = f"run{i}"
        scales = tuple(s + .1 * i for s in (.8, 1., 1.25))
        panel = _experiment(tmp_path, "one_to_one", scales=scales, sparse=True, late_start=True)
        original.add_experiment(panel.experiments["replicates"], name)
        if mode == "native" and i == 0:
            loaded.add_experiment(panel.experiments["replicates"], name)
            continue
        rows = panel.combined_ligand_conc_df.copy()
        rows.at[1, "Select"] = False
        panel.generate_fittings(rows, trim_time=trim)
        path = tmp_path / f"{name}.csv"
        write_surface_csv(panel.fittings["sample"], path)
        loaded.load(path)

    original.merge_ligand_conc_df()
    rows = original.combined_ligand_conc_df.copy()
    rows.loc[[1, 16], "Select"] = False
    original.generate_fittings(rows, trim_time=trim)
    loaded.merge_ligand_conc_df()
    rows = loaded.combined_ligand_conc_df.copy()
    if mode == "native":
        rows.at[1, "Select"] = False
    elif mode == "renumber":
        rows.loc[rows.Experiment == "run0", "Cycle_ID"] += 10
    else:
        rows = rows.sample(frac=1, random_state=3)
    loaded.prepare_surface_fittings(rows)
    before, after = (panel.fittings["sample"] for panel in (original, loaded))
    assert_same_inputs(before, after)
    assert after.cycle_id == before.cycle_id
    assert after.initial_state_traces == (1, 15)
    assert after.cycle_transitions[14] is None
    assert after.association_delays[14] > 0
    for panel in (original, loaded):
        assert panel.submit_kinetics_fitting()[0] == [panel.fittings["sample"]]
    np.testing.assert_array_equal(after.params, before.params)
    for field in ("signal_assoc_fit", "signal_disso_fit"):
        for actual, expected in zip(getattr(after, field), getattr(before, field), strict=True):
            np.testing.assert_array_equal(actual, expected)
    assert loaded.postfit_qc_results["sample"]["flag"] == original.postfit_qc_results["sample"]["flag"]


def test_conflicting_trims_require_override_and_leave_last_fit_intact(tmp_path):
    panel = KineticsAnalyzer()
    for i, trim in enumerate((0., .5)):
        fit = sample()
        fit.sample_id = "same"
        fit.trim_time = trim
        path = tmp_path / f"{i}.csv"
        write_surface_csv(fit, path)
        panel.load(path)
    panel.merge_ligand_conc_df()
    rows = panel.combined_ligand_conc_df
    panel.generate_fittings(rows, trim_time=.1)
    previous = panel.fittings["same"]
    assert previous.trim_time == .1
    assert panel.submit_kinetics_fitting()[0] == [previous]
    params = previous.params.copy()
    for build in (panel.generate_fittings, panel.prepare_surface_fittings):
        with pytest.raises(ValueError, match=r"same.*trim_time.*0, 0\.5"):
            build(rows)
        assert panel.fittings["same"] is previous
        np.testing.assert_array_equal(previous.params, params)
    panel.prepare_surface_fittings(rows, trim_time=0)
    assert panel.fittings["same"].trim_time == 0


def test_mixed_sources_retain_per_trace_metadata_and_new_omissions(tmp_path):
    panel = KineticsAnalyzer()
    independent = sample()
    independent.sample_id = "joint"
    independent.smax_id = [0, 1, 0, 1]
    independent.dissociation_baselines = [(1., True), (2., False), None, None]
    implicit = series([.1, .2, .4, .8], linked=True)
    implicit.cycle_id = None
    implicit.sample_id = "joint"
    for name, fit in (("a", independent), ("b", implicit)):
        path = tmp_path / f"{name}.csv"
        write_surface_csv(fit, path)
        panel.load(path)
    panel.load("test_files/multi_cycle_kingenie.csv", name="legacy")
    panel.merge_ligand_conc_df()
    rows = panel.combined_ligand_conc_df.copy()
    rows["SampleID"] = "joint"
    rows.at[5, "Select"] = False
    panel.generate_fittings(rows)
    fit = panel.fittings["joint"]
    assert fit.smax_id[:4] == [0, 1, 0, 1]
    assert fit.dissociation_baselines[:4] == independent.dissociation_baselines
    assert fit.dissociation_baselines[4:7] == [None] * 3
    assert fit.initial_state_traces == (5,)
    assert fit.cycle_id == (None,) * 4 + (0,) * 3 + (None,) * 8
    assert {name for name, sensor in fit.surface_sources} == {"a", "b", "legacy"}


def test_anonymous_simulations_reloaded_together_are_separate(tmp_path):
    direct, loaded = KineticsAnalyzer(), KineticsAnalyzer()
    original = []
    for i, filename in enumerate(("multi_cycle_kingenie.csv", "simulation_Kd-10_koff-0.01.csv")):
        path = f"test_files/{filename}"
        direct.load(path)
        panel = KineticsAnalyzer()
        panel.load(path)
        panel.merge_ligand_conc_df()
        panel.generate_fittings(panel.combined_ligand_conc_df)
        fit = panel.fittings["simulation"]
        assert panel.submit_kinetics_fitting()[0] == [fit]
        original.append(fit.params)
        target = tmp_path / f"dataset_{i}.csv"
        write_surface_csv(fit, target)
        assert read_surface_fitter(target).sample_id == target.stem
        loaded.load(target)

    np.testing.assert_allclose([params[0] for params in original], [.5, 10.], rtol=1e-5)
    for panel in (direct, loaded):
        panel.merge_ligand_conc_df()
        panel.generate_fittings(panel.combined_ligand_conc_df)
        assert len(panel.submit_kinetics_fitting()[0]) == 2
        for fit, params in zip(panel.fittings.values(), original, strict=True):
            np.testing.assert_array_equal(fit.params, params)
    assert loaded.fittings_names == ["dataset_0", "dataset_1"]


def test_same_filename_in_two_folders_never_pools_or_overwrites_fits(tmp_path):
    panel, direct = KineticsAnalyzer(), KineticsAnalyzer()
    for i in (1, 2):
        folder = tmp_path / str(i)
        folder.mkdir()
        path = folder / "sample.csv"
        fit = sample()
        fit.lig_conc_lst = [dose * i for dose in fit.lig_conc_lst]
        fit.trim_time = .25 * i
        write_surface_csv(fit, path)
        panel.load(path)
        loaded = read_surface_fitter(path)
        direct.add_fitting(loaded, loaded.sample_id)
    panel.merge_ligand_conc_df()
    panel.generate_fittings(panel.combined_ligand_conc_df)
    for analysis in (panel, direct):
        assert analysis.fittings_names == ["sample", "sample (2)"]
        assert all(fit.sample_id == name for name, fit in analysis.fittings.items())
        assert len(analysis.submit_kinetics_fitting()[0]) == 2
        assert [f.trim_time for f in analysis.fittings.values()] == [.25, .5]
        np.testing.assert_allclose([f.params[0] for f in analysis.fittings.values()], [.6, 1.2])
        # Adding a declared ID later should reuse the original filename stem
        # in both workflows, even for the already numbered second fit.
        declared = sample()
        declared.sample_id = "sample"
        analysis.add_fitting(declared, declared.sample_id)
        assert analysis.fittings_names == ["sample (2)", "sample (3)", "sample"]
        assert [fit.trim_time for fit in analysis.fittings.values()] == [.25, .5, 0.]


def test_declared_id_takes_priority_even_if_loaded_last(tmp_path):
    panel = KineticsAnalyzer()
    for filename, identity in (("simulation.csv", None), ("a.csv", "simulation (2)"), ("b.csv", "simulation")):
        fit = sample()
        fit.sample_id = identity
        write_surface_csv(fit, tmp_path / filename)
        panel.load(tmp_path / filename)
    panel.merge_ligand_conc_df()
    panel.generate_fittings(panel.combined_ligand_conc_df)
    assert panel.fittings_names == ["simulation (3)", "simulation (2)", "simulation"]
    for key in panel.fittings_names:
        table = surface_csv_tables(panel.fittings[key])[0]["table"]
        if key == "simulation (3)":
            assert "SampleID" not in table
        else:
            assert table.SampleID.eq(key).all()


@pytest.mark.parametrize("explicit_first", [True, False])
def test_direct_reader_reserves_declared_id_in_either_order(tmp_path, explicit_first):
    unnamed, named = tmp_path / "sample.csv", tmp_path / "named.csv"
    write_surface_csv(sample(), unnamed)
    declared = sample()
    declared.sample_id = "sample"
    declared.lig_conc_lst = [2 * dose for dose in declared.lig_conc_lst]
    write_surface_csv(declared, named)

    panel = KineticsAnalyzer()
    for path in ([named, unnamed] if explicit_first else [unnamed, named]):
        fit = read_surface_fitter(path)
        panel.add_fitting(fit, fit.sample_id)

    assert set(panel.fittings) == {"sample", "sample (2)"}
    assert len(panel.submit_kinetics_fitting()[0]) == 2
    for name, kd in (("sample", 1.2), ("sample (2)", .6)):
        fit = panel.fittings[name]
        assert fit.sample_id == name
        assert fit.params[0] == pytest.approx(kd)
        assert ("SampleID" in surface_csv_tables(fit)[0]["table"]) == (name == "sample")


def test_renumber_direct_imports_keeps_fits_qc_and_uncertainty(tmp_path):
    panel = KineticsAnalyzer()
    unnamed = tmp_path / "sample.csv"
    write_surface_csv(sample(), unnamed)
    first, second = read_surface_fitter(unnamed), read_surface_fitter(unnamed)
    for fit in (first, second):
        panel.add_fitting(fit, fit.sample_id)
    panel.submit_kinetics_fitting()
    panel.calculate_surface_uncertainty("rss")
    table = panel.get_fitting_results()
    verdicts = panel.postfit_qc_results.copy()
    history = panel.get_surface_uncertainty("rss")

    for name in ("sample (2)", "sample"):
        declared = sample()
        declared.sample_id = name
        panel.add_fitting(declared, name)

    assert panel.fittings_names == ["sample (3)", "sample (4)", "sample (2)", "sample"]
    assert list(panel.fittings) == panel.fittings_names
    moved = {"sample": "sample (3)", "sample (2)": "sample (4)"}
    assert panel.fit_params_kinetics_all.equals(table.assign(Name=table.Name.map(moved)))
    assert set(panel.postfit_qc_results) == set(moved.values())
    assert set(panel.get_surface_submissions()) == set(moved.values())
    after = panel.get_surface_uncertainty("rss")
    assert set(after) == set(moved.values())
    for (old, new), fit in zip(moved.items(), (first, second), strict=True):
        assert panel.fittings[new] is fit and fit.sample_id == new
        assert panel.postfit_qc_results[new] is verdicts[old]
        assert after[new]["snapshots"] == history[old]["snapshots"]
        assert after[new]["intervals"].equals(history[old]["intervals"])


def test_failed_direct_import_cannot_rename_existing_fit(tmp_path):
    path = tmp_path / "sample.csv"
    write_surface_csv(sample(), path)
    first = read_surface_fitter(path)
    panel = KineticsAnalyzer()
    panel.add_fitting(first, first.sample_id)
    panel.submit_kinetics_fitting()
    table = panel.get_fitting_results()
    verdict = panel.postfit_qc_results["sample"]
    incoming = sample()
    incoming.sample_id = "sample"
    incoming.fit_one_site_association()
    incoming.assoc_lst[0][-1] += 1.
    with pytest.raises(ValueError, match="^sample:"):
        panel.add_fitting(incoming, incoming.sample_id)
    assert panel.fittings == {"sample": first}
    assert panel.fittings_names == [first.sample_id] == ["sample"]
    assert panel.postfit_qc_results["sample"] is verdict
    assert panel.fit_params_kinetics_all.equals(table)
