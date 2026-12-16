"""Surface kinetic plots skip missing dissociation observations per trace."""

import numpy as np
import pytest

from pykingenie import KineticsAnalyzer, KineticsFitter
from pykingenie.utils import plotting, plotting_xy
from pykingenie.utils.signal_surface import one_site_association_analytical


def _sample():
    time = np.arange(0.0, 120.01, 0.2)
    doses = [0.15, 0.5, 1.0]
    signals = [one_site_association_analytical(time, 0.0, 10.0, 0.05, 0.5, c) for c in doses]
    fit = KineticsFitter([time] * 3, signals, doses)
    analyzer = KineticsAnalyzer()
    analyzer.add_fitting(fit, "sample")
    return analyzer, fit


@pytest.mark.parametrize("backend", ["plotly", "xy"])
def test_association_only_plot_preserves_observations_and_predictions(backend):
    analyzer, fit = _sample()
    assert analyzer.submit_kinetics_fitting(fitting_region="association") == ([fit], [])
    assert analyzer.postfit_qc_results["sample"]["flag"] == "pass"
    assert fit.Kd == pytest.approx(0.5)
    assert fit.time_disso_lst is fit.disso_lst is fit.signal_disso_fit is None

    if backend == "plotly":
        figure = plotting.plot_association_dissociation(analyzer)
        traces = [t for t in figure.data if t.name]
        assert all(t.name.startswith("Assoc ") for t in traces)
        pairs = [(t.x, t.y) for t in traces]
    else:
        figure = plotting_xy.plot_association_dissociation(analyzer)
        pairs = [(t.x.values, t.y.values) for t in figure.figures[0].traces]
        errors = plotting_xy.plot_association_dissociation_residuals(analyzer).figures[0].traces
        assert len(errors) == 3
        for i, trace in enumerate(errors):
            np.testing.assert_array_equal(trace.x.values, fit.time_assoc_lst[i])
            np.testing.assert_allclose(trace.y.values, fit.assoc_lst[i] - fit.signal_assoc_fit[i])
    assert len(pairs) == 6
    for i, time in enumerate(fit.time_assoc_lst):
        for j, expected in enumerate((fit.assoc_lst[i], fit.signal_assoc_fit[i])):
            x, y = pairs[2 * i + j]
            np.testing.assert_array_equal(x, time)
            np.testing.assert_allclose(y, expected)


@pytest.mark.parametrize("empty", [True, False])
def test_missing_dissociation_in_raw_smoothed_interleaved_traces(empty):
    analyzer, fit = _sample()
    fit.smax_id = [0, 1, 0]
    fit.time_disso_lst, fit.disso_lst = [], []
    if not empty:
        # The middle injection has no dissociation. The last has a single
        # measurement with no time interval for the median filter.
        fit.time_disso_lst = [np.arange(121.0, 141.0), np.array([]), np.array([150.0])]
        fit.disso_lst = [np.arange(20.0), None, np.array([2.0])]
    expected = [[0.0, 0.0], [0.0]] if empty else [[0.0, 121.0, 0.0, 150.0], [0.0]]
    plotly = plotting.plot_association_dissociation(analyzer, smooth_curves_fit=True)
    groups = [[t.x[0] for t in plotly.data if t.name and t.xaxis == axis] for axis in ("x", "x2")]
    assert groups == expected
    xy = plotting_xy.plot_association_dissociation(
        analyzer, trace_config=plotting_xy.TraceConfig(smooth_curves=True))
    assert [[t.x.values[0] for t in panel.traces if t.kind == "line"]
            for panel in xy.figures] == expected
