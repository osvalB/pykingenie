# This file contains AI-generated tests.
"""SCK residuals compare new binding with the injection step and washout with total binding."""

import numpy as np
import pytest

from pykingenie import KineticsAnalyzer, KineticsFitter, read_surface_fitter, write_surface_csv
from .test_association_identifiability import KD, KOFF, SMAX, series
from .test_surface_csv import concs, load


def measured(association, wash, **options):
    """Continuous acquisition with eight samples per phase and known residuals."""
    n = len(association)
    times = [np.arange(8.) + i * 16 for i in range(n)]
    fit = KineticsFitter(times, np.asarray(association, float), np.arange(1., n + 1),
                         [t + 8 for t in times], np.asarray(wash, float),
                         is_single_cycle=True, **options)
    fit.signal_assoc_fit = fit.assoc_lst - 1.
    fit.signal_disso_fit = fit.disso_lst - 1.
    analyzer = KineticsAnalyzer()
    analyzer.add_fitting(fit, 'sample')
    return analyzer, fit


def scores(analyzer, **options):
    return analyzer.check_kinetics_fit_rmse(**options)['sample']['traces']


RISE = np.array([0., 0, 0, 50, 50, 50, 50, 50])
DECAY = np.array([50., 50, 50, 45, 44, 40, 40, 40])
FAST = np.array([40., 48, 49, 50, 50, 50, 50, 50])


@pytest.mark.parametrize('cycle_id', [None, (3, 3)])
def test_fast_injection_and_total_wash_response(cycle_id):
    # The first three association readings already include most of the rise.
    # The wash tail and wash start each have a single outlier.
    analyzer, fit = measured([RISE, FAST], [[50, 50, 50, 45, 44, 40, 500, 40],
                                           [500, 50, 50, 45, 44, 40, 40, 40]],
                             cycle_id=cycle_id, smax_id=[0, 1])
    fit.signal_disso_fit[1] = fit.disso_lst[1] - 4
    rows = scores(analyzer)
    assert list(rows['Association response span']) == [50, 10, 50, 10]
    assert list(rows['Normalisation response']) == [50, 10, 50, 50]
    assert list(rows['Normalised RMSE (%)']) == [2, 10, 2, 8]
    assert list(rows['Flag']) == ['pass', 'warn', 'pass', 'warn']
    assert 'previous wash' in rows['Normalisation source'][1]
    assert 'first association' in rows['Normalisation source'][3]


def test_cycle_origins_are_independent_of_smax_and_other_sensors():
    # Different offsets on the same Smax. Only the final wash of a series
    # stores the baseline. The last trace is an independent injection.
    analyzer, _ = measured([RISE + 5, FAST + 5, RISE - 80, FAST - 80, RISE],
                           [DECAY + 5, DECAY + 5, DECAY - 80, DECAY - 80, DECAY + 10],
                           cycle_id=(0, 0, 1, 1, None), smax_id=[0] * 5,
                           dissociation_baselines=[None, (3., True), None, (-80., False), (0., True)])
    rows = scores(analyzer)
    assert list(rows['Normalisation response']) == [50, 10, 50, 10, 50, 52, 52, 50, 50, 50]
    assert 'recorded baseline' in rows['Normalisation source'][5]
    assert rows['Normalisation source'][9] == 'Association span'


def test_no_wash_tail_across_restart_and_no_invented_baseline():
    analyzer, fit = measured([RISE, RISE + 100, FAST + 100], [DECAY, DECAY + 100, DECAY + 100],
                             cycle_id=(1, 1, 1), initial_state_traces=(1,))
    assert list(scores(analyzer)['Normalisation response']) == [50, 50, 10, 50, 150, 150]
    fit.initial_state_traces = (0, 1)
    rows = scores(analyzer).iloc[3:]
    assert rows['Normalisation response'].isna().all()
    assert rows['Flag'].eq('not_evaluated').all()
    assert rows['Reason'].str.contains('cycle baseline').all()
    fit.dissociation_baselines = [None, None, (0., True)]
    assert list(scores(analyzer)['Normalisation response'][3:]) == [50, 150, 150]


def test_mck_and_isolated_injections_keep_the_association_span():
    analyzer, fit = measured([RISE, FAST], [DECAY, DECAY], cycle_id=(0, 1))
    # The independent step uses p95(abs(FAST - median([40, 48, 49]))).
    expected = [50, 5.9, 50, 5.9]
    np.testing.assert_allclose(scores(analyzer)['Normalisation response'], expected)
    fit.is_single_cycle = False
    fit.cycle_id = None
    np.testing.assert_allclose(scores(analyzer)['Normalisation response'], expected)


def test_trimmed_and_time_limited_washes_use_only_fitted_pairs():
    analyzer, fit = measured([RISE, FAST], [DECAY, DECAY], cycle_id=(1, 1), trim_time=1)
    fit.signal_assoc_fit = None
    fit.disso_lst[0] = [900., np.nan, 40, 39, 38, 37, 10, 8]
    fit.time_disso_lst[0][2] = np.nan
    fit.time_disso_lst_subset = [time[:n] for time, n in zip(fit.time_disso_lst, [6, 3])]
    fit.disso_lst_subset = [wash[:n] for wash, n in zip(fit.disso_lst, [6, 3])]
    fit.signal_disso_fit = [wash - 1 for wash in fit.disso_lst_subset]
    rows = scores(analyzer, min_signal_to_noise=0)
    assert list(rows['Fitted points']) == [3, 2]
    assert rows['Normalisation response'][0] == 38
    assert rows['Normalised RMSE (%)'][0] == pytest.approx(100 / 38)
    assert rows['Flag'][1] == 'not_evaluated'
    assert np.isnan(rows['Normalised RMSE (%)'][1])


def test_weak_increment_does_not_suppress_wash_or_mask_its_error():
    analyzer, fit = measured([RISE, np.full(8, 40.)], [DECAY, np.full(8, 40.)], cycle_id=(1, 1))
    fit.signal_disso_fit[1] -= [4, 5, 3, 5, 5, 4, 6, 3]
    rows = scores(analyzer, min_response=10, min_signal_to_noise=0)
    assert rows['Flag'][1] == 'low_signal'
    assert rows['Flag'][3] == 'fail'
    assert rows['Signal / noise'][3] == pytest.approx(40 / rows['Estimated noise'][3])
    assert scores(analyzer, min_signal_to_noise=100)['Flag'][3] == 'low_signal'
    assert scores(analyzer, min_response=40)['Flag'][3] == 'low_signal'


def test_known_one_site_sck_fit_and_diagnostics_agree():
    fit = series([.1, .3, 1., 3.], linked=True)
    analyzer = KineticsAnalyzer()
    analyzer.add_fitting(fit, 'sample')
    assert analyzer.submit_kinetics_fitting(shared_smax=True, compute_k_obs=False) == ([fit], [])
    np.testing.assert_allclose(fit.params, [KD, KOFF, SMAX], rtol=1e-5)
    assert analyzer.postfit_qc_results['sample']['flag'] == 'pass'
    rows = scores(analyzer)
    assert rows['Flag'].eq('pass').all()
    np.testing.assert_allclose(rows['Normalisation response'][4:], [wash[1] for wash in fit.disso_lst])


def test_recorded_baseline_survives_excluding_final_injection_and_csv_reload(tmp_path):
    analyzer = KineticsAnalyzer()
    analyzer.add_experiment(load(concentrations=concs), 'run')
    analyzer.merge_ligand_conc_df()
    rows = analyzer.combined_ligand_conc_df.query("Sensor == 'A1'").copy()
    analyzer.generate_fittings(rows)
    full = analyzer.fittings['sample']
    reference = full.dissociation_baselines[-1]
    assert reference[1] and reference[0] != full.assoc_lst[0][0]
    expected = [abs(np.median(y[:3]) - reference[0]) for y in full.disso_lst[:-1]]

    complete = tmp_path / 'complete.csv'
    write_surface_csv(full, complete)
    assert 'cycle_baselines' not in complete.read_text()
    restored = KineticsAnalyzer()
    restored.load(complete)
    restored.merge_ligand_conc_df()
    mask = restored.combined_ligand_conc_df.copy()
    mask.loc[mask.index[-1], 'Select'] = False
    restored.generate_fittings(mask)

    rows.loc[rows.index[-1], 'Select'] = False
    analyzer.generate_fittings(rows)
    selected = analyzer.fittings['sample']
    path = tmp_path / 'truncated.csv'
    write_surface_csv(selected, path)
    for fit in (selected, read_surface_fitter(path), restored.fittings['sample']):
        # No final wash for pre-fit QC. The original baseline still applies to every wash.
        assert fit.dissociation_baselines == [None] * 4
        fit.signal_disso_fit = fit.disso_lst
        panel = KineticsAnalyzer()
        panel.add_fitting(fit, 'sample')
        measured_washes = scores(panel)
        np.testing.assert_allclose(measured_washes['Normalisation response'], expected)
        assert measured_washes['Normalisation source'].str.contains('recorded baseline').all()
