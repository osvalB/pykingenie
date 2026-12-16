"""Preserve the exclusions that produced each saved equilibrium prediction."""

import numpy as np
import pytest

from .test_steady_state_identifiability import series


def test_skipped_submission_preserves_previous_exclusions():
    analyzer, fit = series([0.1, 0.3, 1, 3])
    fit.assoc_lst[0] = np.linspace(0, 0.5, len(fit.assoc_lst[0]))
    with pytest.warns(UserWarning, match="curves left out"):
        analyzer.submit_steady_state_fitting()
    assert fit.steady_state_excluded == [1]

    with pytest.warns(UserWarning, match="steady-state fit skipped"):
        analyzer.submit_steady_state_fitting("heterogeneous_ligand")
    fit.restore_fit_result("steady_state_one_site")
    assert fit.steady_state_excluded == [1]
    assert np.flatnonzero(np.isnan(fit.signal_ss_fit[0])).tolist() == [0]
    assert fit.fit_result_history["steady_state_one_site"][0]["steady_state_excluded"] == [1]


def test_new_exclusions_belong_only_to_the_next_fit():
    _, fit = series([0.1, 0.3, 1, 3])
    fit.steady_state_excluded = [1]
    fit.fit_steady_state_one_site()
    fit.steady_state_excluded[:] = [2]
    fit.save_fit_result("original")
    fit.fit_steady_state_one_site()
    assert fit.steady_state_excluded == [2]
    assert np.flatnonzero(np.isnan(fit.signal_ss_fit[0])).tolist() == [1]

    fit.restore_fit_result("original")
    assert fit.steady_state_excluded == [1]
    assert np.flatnonzero(np.isnan(fit.signal_ss_fit[0])).tolist() == [0]
    fit.steady_state_excluded.clear()
    assert fit.fit_results["original"]["steady_state_excluded"] == [1]
    fit.restore_fit_result("steady_state_one_site")
    assert fit.steady_state_excluded == [2]
