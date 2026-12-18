"""Initialization of shared heterogeneous affinities across Smax groups."""

import numpy as np
import pytest

from pykingenie import KineticsFitter
from pykingenie.utils.signal_surface import steady_state_two_site_heterogeneous_ligand


@pytest.mark.parametrize("blank_first", [True, False])
def test_heterogeneous_fit_uses_retained_positive_doses_across_groups(blank_first):
    """A group with a zero median must neither set the Kd scale nor lose its blanks."""
    groups = [[0., 0., .1], [.01, .03, .1, .3, 1., 3., 10., 30., 1000.]]
    if not blank_first:
        groups.reverse()
    doses = sum(groups, [])
    ids = [i for i, group in enumerate(groups) for _ in group]
    response = steady_state_two_site_heterogeneous_ligand(np.array(doses), 100., .1, 3., .4)
    times = np.arange(25.)
    fit = KineticsFitter([times] * len(doses), [np.full_like(times, y) for y in response],
                         doses, smax_id=ids)
    fit.steady_state_excluded = [doses.index(1000.) + 1]
    fit.fit_steady_state_two_site_heterogeneous_ligand()

    np.testing.assert_allclose(fit.p0[:2], [.03, 3.])
    np.testing.assert_allclose(fit.params, [.1, 3., .4, 100., 100.], rtol=1e-5)
    assert np.isnan(fit.signal_ss_fit[int(blank_first)][-1])
    np.testing.assert_array_equal(fit.signal_ss_fit[int(not blank_first)][:2], [0., 0.])


def test_all_blank_group_still_rejected():
    """A blank-only group cannot contribute a fitted Rmax."""
    times = np.arange(20.)
    fit = KineticsFitter([times] * 6, [times] * 6, [0., 0., .01, .1, 1., 10.],
                         smax_id=[0, 0, 1, 1, 1, 1])
    with pytest.raises(ValueError, match="distinct positive concentrations"):
        fit.fit_steady_state_two_site_heterogeneous_ligand()
