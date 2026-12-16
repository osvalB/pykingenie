"""Raw equilibrium panels use current doses and endpoint medians."""

import pytest

from pykingenie import KineticsAnalyzer
from pykingenie.utils import plotting, plotting_xy
from .test_plot_result_validation import _sample


@pytest.mark.parametrize("state", ["raw", "kinetic", "cleared"])
@pytest.mark.parametrize("backend", ["plotly", "xy"])
def test_plot_refreshes_unfitted_equilibrium_points(state, backend):
    fit = _sample()
    analyzer = KineticsAnalyzer()
    analyzer.add_fitting(fit, "sample")
    if state != "raw":
        fit.fit_one_site_assoc_and_disso()
    if state == "cleared":
        fit.clear_fittings()
    fit.lig_conc_lst[0] = .222
    fit.assoc_lst[0][-10:] = 77.
    if backend == "plotly":
        trace = plotting.plot_steady_state(analyzer).data[0]
        x, y = trace.x, trace.y
    else:
        trace = plotting_xy.plot_steady_state(analyzer).figures[0].traces[0]
        x, y = trace.x.values, trace.y.values
    assert (.222, 77.) in zip(x, y)
    if state == "kinetic":
        with pytest.raises(ValueError, match="Fitting data have changed"):
            fit.validate_fit_result()
