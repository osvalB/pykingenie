"""Keep time-limited predictions aligned with dissociation observations."""

import numpy as np
import pytest

from pykingenie import KineticsAnalyzer, KineticsFitter
from pykingenie.utils import plotting, plotting_xy


def _experiment(*, short_trace=False):
    times = [np.arange(240.0), np.arange(0.0, 0.75 if short_trace else 60.0, 0.25)]
    assoc_t = np.arange(121.0)
    assoc = [amplitude * (1 - np.exp(-0.1 * assoc_t)) for amplitude in (2.0, 4.0)]
    # A small ripple makes it possible to check the residuals point by point.
    signals = [y[-1] * np.exp(-0.05 * t) + 0.01 * np.cos(t) for y, t in zip(assoc, times)]
    fit = KineticsFitter(
        [assoc_t] * 2, assoc, [0.5, 2.0], [times[0] + 121, times[1] + 200],
        signals, name_lst=["sample_id_0"], trim_time=1.0,
    )
    fit.get_steady_state()
    fit.fit_one_site_dissociation(time_limit=30)
    analyzer = KineticsAnalyzer()
    analyzer.add_fitting(fit, "sample")
    return analyzer, fit


@pytest.mark.parametrize("budget", [2000, 26])
def test_time_limited_overlays_and_residuals_use_their_own_time_vectors(budget):
    analyzer, fit = _experiment()
    fig = plotting.plot_association_dissociation(analyzer, max_points_per_plot=budget)
    raw = [trace for trace in fig.data if trace.name and trace.name.startswith("Disso 1 ")]
    lines = [trace for trace in fig.data if trace.name and trace.name.startswith("Disso fit")]
    config = plotting_xy.TraceConfig(max_points=budget)
    panel = plotting_xy.plot_association_dissociation(analyzer, trace_config=config).figures[0]
    xy_lines = [trace for trace in panel.traces if trace.kind == "line"]
    xy_raw = [trace for trace in panel.traces if trace.kind == "scatter"][1::2]
    residuals = plotting_xy.plot_association_dissociation_residuals(
        analyzer, trace_config=config).figures[0].traces
    assert len(raw) == len(lines) == len(xy_lines) == len(xy_raw) == len(residuals) == 2
    for i, time in enumerate(fit.time_disso_lst):
        full_step = int(np.ceil(len(time) / (budget / 2)))
        window = time < time[0] + 30
        step = int(np.ceil(window.sum() / (budget / 2)))
        x = time[window][::step]
        y = fit.signal_disso_fit[i][::step]
        np.testing.assert_array_equal(raw[i].x, time[::full_step])
        np.testing.assert_array_equal(xy_raw[i].x.values, time[::full_step])
        np.testing.assert_array_equal(lines[i].x, x)
        np.testing.assert_array_equal(lines[i].y, y)
        np.testing.assert_array_equal(xy_lines[i].x.values, x)
        np.testing.assert_array_equal(xy_lines[i].y.values, y)
        np.testing.assert_array_equal(residuals[i].x.values, x)
        np.testing.assert_allclose(residuals[i].y.values, fit.disso_lst[i][window][::step] - y)
    assert fit.validate_fit_result()


def test_trace_without_retained_samples_has_only_raw_observations():
    analyzer, fit = _experiment(short_trace=True)
    assert np.isnan(fit.signal_disso_fit[1]).all()
    fig = plotting.plot_association_dissociation(analyzer)
    assert sum(t.name.startswith("Disso fit") for t in fig.data if t.name) == 1
    panel = plotting_xy.plot_association_dissociation(analyzer).figures[0]
    assert sum(t.kind == "line" for t in panel.traces) == 1
    assert sum(t.kind == "scatter" for t in panel.traces) == 4
    grid = plotting_xy.plot_association_dissociation_residuals(
        analyzer, trace_config=plotting_xy.TraceConfig(smooth_curves=True))
    lines = [t for t in grid.figures[0].traces if t.kind == "line"]
    assert len(lines) == 1
    np.testing.assert_array_equal(lines[0].x.values, fit.time_disso_lst[0][:30])


def test_smoothing_a_window_with_one_point_uses_its_actual_residual():
    analyzer, fit = _experiment()
    # The first trace constrains the rate. The second has just one sample
    # before the cutoff, so there is no time step for the median filter.
    fit.trim_time = 0
    fit.time_disso_lst[1] = fit.time_disso_lst[1][::120]
    fit.disso_lst[1] = fit.disso_lst[1][::120]
    fit.fit_one_site_dissociation(time_limit=30)
    grid = plotting_xy.plot_association_dissociation_residuals(
        analyzer, trace_config=plotting_xy.TraceConfig(smooth_curves=True))
    lines = [t for t in grid.figures[0].traces if t.kind == "line"]
    np.testing.assert_array_equal(lines[1].x.values, [200.0])
    np.testing.assert_allclose(lines[1].y.values, fit.disso_lst[1][:1] - fit.signal_disso_fit[1])
