"""The combined kinetic table follows changes to the analyzer's active fits."""

import numpy as np
import pytest

from pykingenie import KineticsAnalyzer, KineticsFitter
from pykingenie.utils.signal_surface import one_site_association_analytical


def sample():
    """Build independent curves with a common off-rate of 0.04/s."""
    t = np.arange(201.)
    doses = [.1, .3, .6, 1.2]
    assoc = [one_site_association_analytical(t, 0., 100., .04, .6, c) for c in doses]
    disso = [y[-1] * np.exp(-.04 * t) for y in assoc]
    return KineticsFitter([t] * 4, assoc, doses, [t + 200] * 4, disso, name_lst=["panel"])


@pytest.mark.parametrize("action", ["reset", "replace", "steady", "add"])
def test_kinetic_table_tracks_active_fits(action):
    analyzer = KineticsAnalyzer()
    for name in ("a", "b"):
        fit = sample()
        fit.fit_one_site_assoc_and_disso()
        analyzer.add_fitting(fit, name)
    assert not hasattr(analyzer, "fit_params_kinetics_all")
    analyzer.get_fitting_results()
    if action == "reset":
        analyzer.init_fittings()
    elif action == "replace":
        analyzer.add_fitting(sample(), "a")
    elif action == "add":
        fit = sample()
        fit.fit_one_site_association()
        analyzer.add_fitting(fit, "c")
    else:
        analyzer.submit_steady_state_fitting(force=True)
    cached = analyzer.fit_params_kinetics_all
    assert set(cached.Name) == {"replace": {"b"}, "add": {"a", "b", "c"}}.get(action, set())
    assert cached.equals(analyzer.get_fitting_results())
