"""Steady-state parameter tables have one label per Smax group."""

import numpy as np
import pytest

from pykingenie import KineticsFitter


@pytest.mark.parametrize("labels,expected", [
    (["panel"], ["panel", "panel"]),
    (["a", "b"], ["a", "b"]),
    (list("abcdefgh"), ["a", "a"]),
    (None, ["group_0", "group_1"]),
    ([], ["group_0", "group_1"]),
])
def test_one_site_uses_same_group_fallback_as_two_site(labels, expected):
    doses = [.1, .3, 1., 3.] * 2
    t = np.arange(51.)
    signals = [np.full_like(t, 100 * c / (.6 + c)) for c in doses]
    fit = KineticsFitter([t] * 8, signals, doses, smax_id=[0] * 4 + [1] * 4, name_lst=labels)
    fit.fit_steady_state_one_site()
    assert fit.fit_params_ss.Name.tolist() == expected
    assert fit.names == labels
    assert fit.Kd_ss == pytest.approx(.6)
