"""Preserve injection indices through incomplete dissociation measurements."""

import numpy as np
import pytest

from pykingenie import KineticsAnalyzer

from .test_association_identifiability import KD, KOFF, series


def incomplete_series(missing, trim=1.):
    """Make a linked series without a complete wash at a known index."""
    fit = series([.1, .3, .6, 1.2], linked=True, trim_time=trim)
    index = 1
    if missing == "short":
        fit.time_disso_lst.pop()
        fit.disso_lst.pop()
        return fit, 3
    if missing == "first":
        index = 0
    if missing != "signal":
        fit.time_disso_lst[index] = np.array([]) if missing == "empty" else None
    if missing != "time":
        fit.disso_lst[index] = np.array([]) if missing == "empty" else None
    return fit, index


@pytest.mark.parametrize("missing", ["short", "first", "empty", "both", "time", "signal"])
def test_association_only_keeps_available_wash_clock(missing):
    """Recovery after dropping a missing wash must also hold in every LOO fold."""
    fit, _ = incomplete_series(missing)
    fit.fit_one_site_association(calc_loo=True)
    np.testing.assert_allclose(fit.params[:2], [KD, KOFF])
    np.testing.assert_allclose(fit.Kd_loo, [KD] * 4)
    np.testing.assert_allclose(fit.k_off_loo, [KOFF] * 4)


@pytest.mark.parametrize("missing", ["short", "first", "empty", "both", "time", "signal"])
@pytest.mark.parametrize("trim,limit", [(0., 0.), (1., 9.)])
def test_dissociation_only_keeps_original_indices(missing, trim, limit):
    """Exclude only the incomplete pair throughout fitting, profiles and export."""
    fit, index = incomplete_series(missing, trim)
    fit.fit_one_site_dissociation(time_limit=limit, calc_loo=True)
    assert fit.k_off == pytest.approx(KOFF)
    np.testing.assert_allclose(fit.k_off_loo, [KOFF] * 3)
    assert np.isnan(fit.fit_params_kinetics.S0[index])
    assert len(fit.signal_disso_fit) == 4
    assert not len(fit.signal_disso_fit[index])
    fit.calculate_ci95()
    assert len(fit.compare_saved_fits()) == 1
    assert set(fit.create_export_df(type="fit").Trace) == {1, 2, 3, 4} - {index + 1}


@pytest.mark.parametrize("missing", ["short", "first", "empty", "both", "time", "signal"])
def test_joint_fit_identifies_incomplete_trace(missing):
    """Report incomplete paired phases before indexing the dissociation samples."""
    fit, index = incomplete_series(missing)
    message = f"dissociation times and responses for trace {index + 1}"
    with pytest.raises(ValueError, match=message):
        fit.fit_one_site_assoc_and_disso()
    analyzer = KineticsAnalyzer()
    analyzer.add_fitting(fit, "sample")
    with pytest.warns(UserWarning, match=message):
        assert analyzer.submit_kinetics_fitting(force=True) == ([], [fit])


def test_differing_sample_counts_are_not_silently_discarded():
    """A partial measurement is distinct from an entirely absent phase."""
    fit = series([.1, .3])
    fit.disso_lst[0] = fit.disso_lst[0][1:]
    with pytest.raises(ValueError, match="Unmatched dissociation.*trace 1"):
        fit.fit_one_site_dissociation()


def test_recorded_adjacency_cannot_supply_missing_wash_duration():
    """Estimate the next starting signal even when adjacency is known."""
    fit, _ = incomplete_series("both")
    fit.cycle_transitions = (None, (0., 0.), (0., 0.), (0., 0.))
    fit.fit_one_site_association(calc_loo=True)
    np.testing.assert_allclose(fit.params[:2], [KD, KOFF])
    np.testing.assert_allclose(fit.Kd_loo, [KD] * 4)


@pytest.mark.parametrize("missing", ["time", "signal"])
@pytest.mark.parametrize("shared,trim,delay", [(True, 0., 1.), (False, 2., 3.)])
@pytest.mark.parametrize("first_delay", [0., 1.])
def test_delayed_association_after_incomplete_wash(missing, shared, trim, delay, first_delay):
    """Apply sampling delays to empty and propagated starts, never to a restart."""
    fit, index = incomplete_series(missing, trim)
    if first_delay:
        keep = fit.time_assoc_lst[0] >= first_delay
        fit.time_assoc_lst[0] = fit.time_assoc_lst[0][keep]
        fit.assoc_lst[0] = fit.assoc_lst[0][keep]
        fit.association_delays = (first_delay, 0., 0., 0.)
    # Drop early readings, leaving the physical switch and later washes intact.
    trace = index + 1
    t = fit.time_assoc_lst[trace]
    keep = t >= t[0] + delay
    fit.time_assoc_lst[trace] = t[keep]
    fit.assoc_lst[trace] = fit.assoc_lst[trace][keep]
    fit.cycle_transitions = (None, None, (0., delay), None)

    fit.fit_one_site_association(shared_smax=shared, calc_loo=True)
    np.testing.assert_allclose(fit.params[:2], [KD, KOFF])
    np.testing.assert_allclose(fit.Kd_loo, [KD] * 4)
    np.testing.assert_allclose(fit.k_off_loo, [KOFF] * 4)


@pytest.mark.parametrize("limit", [0., 9.])
@pytest.mark.parametrize("missing", ["short", "time", "signal"])
def test_saved_partial_wash_validates_the_aligned_window(missing, limit):
    """Alignment must preserve both valid snapshots and checks on their contents."""
    fit, _ = incomplete_series(missing)
    fit.fit_one_site_dissociation(time_limit=limit)
    fit.save_fit_result("original")
    fit.clear_fittings()
    fit.restore_fit_result("original")
    assert fit.k_off == pytest.approx(KOFF)

    fit.fit_results["original"]["disso_lst_subset"][0][-1] += 1.
    with pytest.raises(ValueError, match="dissociation window"):
        fit.restore_fit_result("original")
