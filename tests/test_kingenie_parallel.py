"""Parallel KinGenie simulations share rates but have independent response histories."""

import numpy as np
import pandas as pd
import pytest

from pykingenie import KineticsAnalyzer

CONCENTRATION = 'Analyte_concentration_micromolar_constant'
DENSITIES = [5.0, 1.25, 3.0]
DOSES = [0.02, 0.1, 0.1, 0.5]
KD, KOFF = 0.05, 0.01


def simulation(single_cycle=True):
    # The exporter writes all densities for injection 1, then injection 2, etc.
    frames = []
    remaining = 0.0
    for cycle, dose in enumerate(DOSES, 1):
        t = np.arange(81. if single_cycle else 601.)
        wash = np.arange(21. if cycle < len(DOSES) else 201.)
        start = (cycle - 1) * 100 if single_cycle else 0
        equilibrium = dose / (dose + KD)
        assoc = equilibrium + (remaining - equilibrium) * np.exp(-KOFF * (1 + dose / KD) * t)
        diss = assoc[-1] * np.exp(-KOFF * wash)
        for smax in DENSITIES:
            frames.append(pd.DataFrame({
                'Time': start + np.r_[t, t[-1] + wash],
                'Signal': smax * np.r_[assoc, diss],
                'Smax': smax,
                CONCENTRATION: np.r_[np.full_like(t, dose), np.zeros_like(wash)],
                'Cycle': cycle,
            }))
        if single_cycle:
            remaining = diss[-1]
    df = pd.concat(frames, ignore_index=True)
    if single_cycle:
        return df
    # Independent exports contain all doses for one density before the next.
    return pd.concat([df[df.Smax == smax] for smax in DENSITIES]).drop(columns='Cycle')


@pytest.mark.parametrize('single_cycle', [True, False])
def test_parallel_kinetics(tmp_path, single_cycle):
    path = tmp_path / 'simulation.csv'
    simulation(single_cycle).to_csv(path, index=False)
    analyzer = KineticsAnalyzer()
    exp = analyzer.load(path)
    assert exp.no_sensors == len(DENSITIES) * (1 if single_cycle else len(DOSES))
    assert len(exp.df_steps) == 2 * (len(DOSES) if single_cycle else 1)
    assert all(len(steps) == len(exp.df_steps) for steps in exp.xs)
    analyzer.merge_ligand_conc_df()
    table = analyzer.combined_ligand_conc_df
    assert table['Smax'].tolist() == np.repeat(DENSITIES, len(DOSES)).tolist()
    assert table['Smax_ID'].tolist() == np.repeat(range(len(DENSITIES)), len(DOSES)).tolist()
    assert table['[Analyte] (μM)'].tolist() == DOSES * len(DENSITIES)

    # Sorting the selection by injection must not interleave the fitted histories.
    if single_cycle:
        table = table.sort_values('Analyte_location', ascending=False, kind='stable')
    analyzer.generate_fittings(table)
    if not single_cycle:
        analyzer.submit_steady_state_fitting()
    fitted, failed = analyzer.submit_kinetics_fitting(shared_smax=True)
    assert not failed
    fit, = fitted
    assert fit.is_single_cycle == single_cycle
    assert fit.smax_id == np.repeat(range(len(DENSITIES)), len(DOSES)).tolist()
    assert fit.lig_conc_lst == DOSES * len(DENSITIES)
    assert fit.Kd == pytest.approx(KD)
    assert fit.k_off == pytest.approx(KOFF)
    np.testing.assert_allclose(fit.Smax, DENSITIES, rtol=1e-6)
    np.testing.assert_allclose(np.concatenate(fit.signal_assoc_fit), np.concatenate(fit.assoc_lst), atol=1e-7)
    np.testing.assert_allclose(np.concatenate(fit.signal_disso_fit), np.concatenate(fit.disso_lst), atol=1e-7)

    if single_cycle:
        fit.calc_leave_one_out_errors()
        assert len(fit.Kd_loo) == len(table)
        np.testing.assert_allclose(fit.Kd_loo, KD, rtol=1e-5)


def test_excluded_first_injection_does_not_chain_to_another_density(tmp_path):
    path = tmp_path / 'parallel.csv'
    simulation().to_csv(path, index=False)
    analyzer = KineticsAnalyzer()
    analyzer.load(path)
    analyzer.merge_ligand_conc_df()
    table = analyzer.combined_ligand_conc_df
    table.loc[len(DOSES), 'Select'] = False
    analyzer.generate_fittings(table)
    fitted, failed = analyzer.submit_kinetics_fitting(shared_smax=True)
    assert not failed
    fit, = fitted
    assert len(fit.assoc_lst) == len(DOSES) * len(DENSITIES) - 1
    np.testing.assert_allclose(fit.Smax, DENSITIES, rtol=1e-5)
    assert fit.Kd == pytest.approx(KD, rel=1e-5)


def test_incomplete_parallel_series(tmp_path):
    path = tmp_path / 'missing.csv'
    df = simulation()
    df.loc[~((df.Smax == 1.25) & (df.Cycle == 2))].to_csv(path, index=False)
    with pytest.raises(ValueError, match='Smax.*1.25.*[Cc]ycle'):
        KineticsAnalyzer().load(path)


def test_missing_density_is_rejected_before_grouping(tmp_path):
    path = tmp_path / 'missing_smax.csv'
    df = simulation()
    df.loc[0, 'Smax'] = np.nan
    df.to_csv(path, index=False)
    with pytest.raises(ValueError, match='Each simulated trace needs an Smax value'):
        KineticsAnalyzer().load(path)


@pytest.mark.parametrize('invalid', ['missing wash', 'multiple doses'])
def test_invalid_injection_identifies_density_and_cycle(tmp_path, invalid):
    path = tmp_path / 'invalid_injection.csv'
    df = simulation()
    injection = (df.Smax == 1.25) & (df.Cycle == 2)
    if invalid == 'missing wash':
        df = df.loc[~(injection & (df[CONCENTRATION] == 0))]
    else:
        df.loc[df.index[injection][0], CONCENTRATION] = 0.25
    df.to_csv(path, index=False)
    reason = (r'Missing wash for Smax 1\.25, cycle 2' if invalid == 'missing wash'
              else r'Cycle 2.*one positive analyte concentration for Smax 1\.25')
    with pytest.raises(ValueError, match=reason):
        KineticsAnalyzer().load(path)


def test_parallel_and_single_density_files_share_rates_only(tmp_path):
    # Give the bundled simulation a second density, then also load the original
    # file. The two experiments must retain distinct capacities even at Smax 5.
    original = 'test_files/single_cycle_kingenie.csv'
    df = pd.read_csv(original)
    lower = df.assign(Smax=2, Signal=df.Signal * 2 / 5)
    path = tmp_path / 'parallel.csv'
    pd.concat([df, lower]).to_csv(path, index=False)

    analyzer = KineticsAnalyzer()
    analyzer.load(path)
    analyzer.load(original)
    analyzer.merge_ligand_conc_df()
    table = analyzer.combined_ligand_conc_df
    assert table['Smax_ID'].nunique() == 3
    assert table['Smax_ID'].notna().all()
    # Independent simulations only share rates when assigned the same sample.
    assert table['SampleID'].unique().tolist() == ['parallel', 'single_cycle_kingenie']
    table['SampleID'] = 'shared'
    analyzer.generate_fittings(table)
    fitted, failed = analyzer.submit_kinetics_fitting(shared_smax=True)
    assert not failed
    fit, = fitted
    np.testing.assert_allclose(fit.Smax, [5, 2, 5], rtol=1e-5)
    assert fit.Kd == pytest.approx(0.5)


def test_density_without_association_is_not_silently_dropped(tmp_path):
    path = tmp_path / 'missing.csv'
    df = simulation(single_cycle=False)
    df.loc[df.Smax == 1.25, CONCENTRATION] = 0
    df.to_csv(path, index=False)
    with pytest.raises(ValueError, match='Smax 1.25 has no association'):
        KineticsAnalyzer().load(path)
