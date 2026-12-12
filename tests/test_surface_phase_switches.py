"""Use the recorded association-to-dissociation switch in joint fits."""

import numpy as np
import pytest

from pykingenie import KineticsAnalyzer, KineticsFitter, SprTextExperiment
from pykingenie.utils.signal_surface import (
    one_site_association_analytical,
    one_site_dissociation_analytical,
)

KD, KOFF, SMAX = 0.300, 0.060, 5.0
DOSES = [0.08, 0.25, 0.70, 1.8]


def _write_trace(path, single_cycle, sparse):
    starts = 20 + 72 * np.arange(len(DOSES))
    ends = starts + 30
    assoc_time = np.array([0, 2, 4, 7, 10, 13, 16, 19, 22]) if sparse else np.arange(0, 30, 0.125)
    disso_time = np.array([8, 11, 15, 19, 23, 29, 35, 39]) if sparse else np.arange(0, 42, 0.125)
    pairs = []
    bound = 0.0
    for start, end, dose in zip(starts, ends, DOSES):
        assoc = one_site_association_analytical(assoc_time, bound, SMAX, KOFF, KD, dose)
        switch = one_site_association_analytical(30, bound, SMAX, KOFF, KD, dose)
        disso = one_site_dissociation_analytical(disso_time, switch, KOFF)
        pairs.append(np.column_stack([np.r_[start + assoc_time, end + disso_time], np.r_[assoc, disso]]))
        if single_cycle:
            bound = one_site_dissociation_analytical(42, switch, KOFF)
    columns = np.concatenate(pairs) if single_cycle else np.column_stack(pairs)
    labels = ["sensor"] if single_cycle else [f"sensor {i}" for i in range(len(DOSES))]
    header = "\t".join(f"{label}_{axis}" for label in labels for axis in "XY")
    np.savetxt(path, columns, delimiter="\t", header=header, comments="")
    return labels, starts.tolist(), ends.tolist()


@pytest.mark.parametrize("single_cycle", [False, True], ids=["MCK", "SCK"])
@pytest.mark.parametrize("sparse", [False, True], ids=["dense", "sampling-gap"])
def test_joint_one_to_one_fit_uses_recorded_phase_switch(tmp_path, single_cycle, sparse):
    path = tmp_path / "sensorgrams.txt"
    labels, starts, ends = _write_trace(path, single_cycle, sparse)
    experiment = SprTextExperiment()
    experiment.read_file(
        path, single_cycle=single_cycle, concentrations=DOSES, sample_id="sample",
        association_start=starts, association_end=ends,
    )
    assert experiment.sensor_names == labels
    analyzer = KineticsAnalyzer()
    analyzer.add_experiment(experiment, experiment.name)
    analyzer.merge_ligand_conc_df()
    analyzer.generate_fittings(analyzer.combined_ligand_conc_df)
    fitter = analyzer.fittings["sample"]
    assert fitter.phase_switches == ((30.0, 8.0 if sparse else 0.0),) * len(DOSES)
    assert (fitter.cycle_id is not None) == single_cycle

    # Use a starting guess independent of steady-state QC.
    fitter.Kd_ss = float(np.median(DOSES))
    successful, failed = analyzer.submit_kinetics_fitting(shared_smax=True, compute_k_obs=False, force=True)
    assert successful == [fitter] and not failed

    assert fitter.Kd == pytest.approx(KD, rel=1e-8)
    assert fitter.k_off == pytest.approx(KOFF, rel=1e-8)
    for actual, fitted in zip(fitter.assoc_lst + fitter.disso_lst,
                              fitter.signal_assoc_fit + fitter.signal_disso_fit):
        np.testing.assert_allclose(fitted, actual, rtol=1e-8, atol=1e-10)


def test_invalid_phase_switches_fall_back_to_sample_timing(tmp_path):
    path = tmp_path / "sensorgrams.txt"
    labels, starts, ends = _write_trace(path, single_cycle=False, sparse=True)
    experiment = SprTextExperiment()
    experiment.read_file(path, association_start=starts, association_end=ends, concentrations=DOSES,
                         sample_id="sample")
    sensor = labels[0]
    experiment.exp_info["association_end_seconds_by_curve"][sensor] = starts[0] + 20
    assert experiment._association_dissociation_switch(sensor, 0, 1, 1) is None
    experiment.exp_info["association_end_seconds_by_curve"][sensor] = ends[0] + 9
    assert experiment._association_dissociation_switch(sensor, 0, 1, 1) is None
    experiment.exp_info.pop("association_end_seconds_by_curve")
    experiment.df_steps = experiment.df_steps.drop(columns="Start")
    assert experiment._association_dissociation_switch(sensor, 0, 1, 1) is None
    experiment.df_steps.at[2, "Type"] = "BASELINE"
    assert experiment._association_dissociation_switch(sensor, 0, 1, 1) is None


def test_fitter_requires_one_phase_switch_per_trace():
    with pytest.raises(ValueError, match="phase_switches must have one entry per association trace"):
        KineticsFitter([[0, 1]], [[0, 0.1]], [0.1], phase_switches=[])
