"""Surface exports must preserve the order, identity and samples of every trace."""

import numpy as np
import pandas as pd
import pytest

from pykingenie import KineticsAnalyzer, KineticsFitter
from pykingenie.kingenie_surface import KinGenieCsv
from .test_joint_sck_replicates import _experiment


@pytest.mark.parametrize("mode", ["MCK", "SCK", "SCK_shared_group"])
def test_analyzer_exports_all_injections(tmp_path, mode):
    if mode == "MCK":
        experiment = KinGenieCsv()
        experiment.read_csv("./test_files/simulation_Kd-10_koff-0.01.csv")
        analyzer = KineticsAnalyzer()
        analyzer.add_experiment(experiment, "test")
        analyzer.merge_ligand_conc_df()
        expected_ids = ["simulation_id_0"] * 8
    else:
        analyzer = _experiment(tmp_path, "one_to_one", sparse=True)
        expected_ids = [f"sample_id_{group}" for group in range(3) for _ in range(5)]

    data = analyzer.combined_ligand_conc_df.copy()
    if mode == "SCK_shared_group":
        data["Cycle_ID"] = data["Sensor"]
        data["Smax_ID"] = 14
        expected_ids = ["sample_id_14"] * 15
    analyzer.generate_fittings(data)
    fit, = analyzer.fittings.values()
    fit.fit_one_site_assoc_and_disso(shared_smax=True)

    for kind, assoc, disso in (("raw", fit.assoc_lst, fit.disso_lst),
                               ("fit", fit.signal_assoc_fit, fit.signal_disso_fit)):
        exported = analyzer.create_export_df(type=kind)
        assert exported["Fitting"].eq("simulation" if mode == "MCK" else "sample").all()
        assert len(exported) == sum(map(len, assoc)) + sum(map(len, disso))
        assert exported["Trace"].unique().tolist() == list(range(1, len(expected_ids) + 1))
        for i, name in enumerate(expected_ids):
            trace = exported[exported["Trace"] == i + 1]
            dose = fit.lig_conc_lst[i]
            assert trace["ID"].unique().tolist() == [name]
            assert trace["Injection_concentration_micromolar"].eq(dose).all()
            if mode == "MCK":
                assert trace["Cycle_ID"].isna().all()
            else:
                assert trace["Cycle_ID"].unique().tolist() == [i // 5]
            np.testing.assert_array_equal(trace["Time"], np.r_[fit.time_assoc_lst[i], fit.time_disso_lst[i]])
            np.testing.assert_array_equal(trace["Signal"], np.r_[assoc[i], disso[i]])
            assert trace["Type"].tolist() == ["Association"] * len(assoc[i]) + ["Dissociation"] * len(disso[i])
            np.testing.assert_array_equal(trace["Analyte_concentration_micromolar"],
                                          np.repeat([dose, 0.], [len(assoc[i]), len(disso[i])]))


def test_dissociation_export_uses_fit_window_and_keeps_original_trace_numbers():
    time = np.arange(21.)
    times = [time + 25, time[:2] + 50, time + 75]
    signals = [(i + 1) * np.exp(-0.03 * (t - t[0])) for i, t in enumerate(times)]
    fit = KineticsFitter([time] * 3, [time] * 3, [0.1, 0.2, 0.3], times, signals, trim_time=2)
    before = fit.create_export_df()
    fit.fit_one_site_dissociation(time_limit=9)

    exported = fit.create_export_df(type="fitted")
    assert exported["Type"].unique().tolist() == ["Dissociation"]
    assert exported["ID"].unique().tolist() == ["group_0"]
    # The fully trimmed second trace has no prediction. The other two retain
    # their model predictions during the initial trim, up to the time limit.
    np.testing.assert_array_equal(exported["Trace"], np.repeat([1, 3], 9))
    np.testing.assert_array_equal(exported["Injection_concentration_micromolar"], np.repeat([0.1, 0.3], 9))
    np.testing.assert_array_equal(exported["Time"], np.r_[times[0][:9], times[2][:9]])
    np.testing.assert_allclose(exported["Signal"], np.r_[signals[0][:9], signals[2][:9]])
    pd.testing.assert_frame_equal(fit.create_export_df(), before)


@pytest.mark.parametrize("names, expected", [
    (["a", "b"], ["a", "b", "a"]),
    (["one", "two", "three"], ["one", "two", "three"]),
    (["sample"], ["sample"] * 3),
])
def test_association_export_resolves_names_and_skips_unfitted_phases(names, expected):
    time = np.arange(4.)
    fit = KineticsFitter([time] * 3, [time] * 3, [1., 1., 1.],
                         name_lst=names, smax_id=[8, 2, 8])
    assert fit.create_export_df(type="fit").empty
    fit.signal_assoc_fit = [time, time + 1, time + 2]
    exported = fit.create_export_df(type="fit")
    assert exported["Type"].unique().tolist() == ["Association"]
    np.testing.assert_array_equal(exported["ID"], np.repeat(expected, len(time)))
    np.testing.assert_array_equal(exported["Trace"], np.repeat([1, 2, 3], len(time)))


def test_analyzer_keeps_numeric_columns_when_a_fit_is_skipped():
    analyzer = KineticsAnalyzer()
    assert analyzer.create_export_df(type="fit").empty
    t = np.arange(5.)
    skipped = KineticsFitter([t], [np.full_like(t, np.nan)], [0.1], name_lst=["skipped"])
    analyzer.add_fitting(skipped, "skipped")
    empty = analyzer.create_export_df(type="fit")
    assert empty.empty
    assert analyzer.create_export_df()["Signal"].isna().sum() == len(t)

    fitted = KineticsFitter([t], [t], [0.2], name_lst=["fitted"])
    fitted.signal_assoc_fit = [t + 0.1]
    analyzer.add_fitting(fitted, "fitted")
    exported = analyzer.create_export_df(type="fit")
    assert empty.columns.equals(exported.columns)
    standalone = fitted.create_export_df(type="fit")
    assert exported.columns.tolist() == [*standalone.columns, "Fitting"]
    assert exported["Fitting"].eq("fitted").all()
    pd.testing.assert_frame_equal(exported.drop(columns="Fitting"), standalone)


@pytest.mark.parametrize("names", [None, ["common", "common"]])
def test_surface_export_distinguishes_same_trace_in_different_fits(names):
    analyzer = KineticsAnalyzer()
    t = np.arange(11.)
    for label, scale in (("left", 1.), ("right", 2.)):
        wash = [scale * dose * np.exp(-0.03 * t) for dose in (0.3, 1.)]
        fit = KineticsFitter([t] * 2, [scale * t] * 2, [0.3, 1.], [t + 11] * 2, wash, name_lst=names)
        fit.fit_one_site_dissociation()
        analyzer.add_fitting(fit, label)
    for kind in ("raw", "fit", "fitted"):
        exported = analyzer.create_export_df(kind)
        assert exported["Fitting"].unique().tolist() == ["left", "right"]
        for name, fit in analyzer.fittings.items():
            part = exported[exported["Fitting"] == name].drop(columns="Fitting").reset_index(drop=True)
            pd.testing.assert_frame_equal(part, fit.create_export_df(kind))
        assert not exported.drop(columns="Signal").duplicated().any()


@pytest.mark.parametrize("n", [2, 11])
def test_surface_export_repeats_a_composite_cycle_id(n):
    t = np.arange(n, dtype=float)
    cycles = [("exp", 4), ("exp", 7)]
    wash = [dose * np.exp(-0.03 * t) for dose in (0.3, 1.)]
    fit = KineticsFitter([t] * 2, [t] * 2, [0.3, 1.], [t + n] * 2, wash, cycle_id=cycles)
    fit.fit_one_site_dissociation()
    for kind, count in (("raw", 2 * n), ("fit", n)):
        expected = [cycle for cycle in cycles for _ in range(count)]
        assert fit.create_export_df(kind)["Cycle_ID"].tolist() == expected
