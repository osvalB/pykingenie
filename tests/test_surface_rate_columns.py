"""Consistent off-rate labels across phases and restored results."""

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


@pytest.mark.parametrize("legacy", [False, True])
def test_mixed_regions_share_rate_column(legacy):
    analyzer = KineticsAnalyzer()
    for region in ("association", "dissociation"):
        fit = sample()
        getattr(fit, "fit_one_site_" + region)()
        for table in (fit.fit_params_kinetics, fit.fit_params_kinetics_error):
            assert "k_off [1/s]" in table and "k_off" not in table
        if legacy and region == "dissociation":
            fit.fit_params_kinetics = fit.fit_params_kinetics.rename(columns={"k_off [1/s]": "k_off"})
        analyzer.add_fitting(fit, region)
    table = analyzer.get_fitting_results()
    assert "k_off" not in table
    np.testing.assert_allclose(table["k_off [1/s]"], .04, rtol=1e-5)
    if legacy:
        assert "k_off" in fit.fit_params_kinetics
