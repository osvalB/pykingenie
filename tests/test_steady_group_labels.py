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


@pytest.mark.parametrize("order", [(11, 4), (4, 11)])
@pytest.mark.parametrize("excluded", [[], [1, 4]])
def test_trace_names_follow_original_smax_groups(order, excluded):
    """Excluding the first trace must not reorder the two fitted amplitudes."""
    groups = list(order) * 6
    doses = np.repeat([.01, .1, .3, 1., 3., 10.], 2)
    names = {11: "low", 4: "high"}
    amplitudes = {11: 80., 4: 130.}
    labels = [names[group] for group in groups]
    t = np.arange(51.)
    signals = [np.full_like(t, amplitudes[group] * c / (.6 + c))
               for group, c in zip(groups, doses)]
    fit = KineticsFitter([t] * len(groups), signals, doses.tolist(),
                         smax_id=groups, name_lst=labels)
    fit.steady_state_excluded = excluded
    fit.fit_steady_state_one_site()

    assert fit.fit_params_ss.Name.tolist() == [names[group] for group in order]
    np.testing.assert_allclose(fit.fit_params_ss.Smax, [amplitudes[group] for group in order])
    assert fit.names == labels
