"""Surface plots must use predictions from the displayed observations."""

import numpy as np
import pytest

from pykingenie import KineticsAnalyzer, KineticsFitter
from pykingenie.utils import plotting, plotting_xy


def _sample():
    time = np.arange(121.0)
    doses = [0.05, 0.15, 0.5, 1.5, 5.0]
    assoc = [10.0 * c / (c + 0.5) * (1 - np.exp(-(0.1 * c + 0.05) * time)) for c in doses]
    disso = [y[-1] * np.exp(-0.05 * time) for y in assoc]
    fit = KineticsFitter([time] * 5, assoc, doses, [time + 120] * 5, disso, name_lst=["sample_id_0"])
    fit.get_steady_state()
    return fit


@pytest.mark.parametrize("draw", [
    plotting.plot_association_dissociation,
    plotting_xy.plot_association_dissociation,
    plotting_xy.plot_association_dissociation_residuals,
])
@pytest.mark.parametrize("edit", ["signal", "dose", "trim"])
def test_kinetic_plots_reject_edited_data_and_allow_refits(draw, edit):
    analyzer = KineticsAnalyzer()
    fit = _sample()
    analyzer.add_fitting(fit, "edited")
    fit.fit_one_site_assoc_and_disso()
    fit.names[0] = "renamed"
    assert draw(analyzer) is not None
    if edit == "dose":
        fit.lig_conc_lst[0] = 0.005
    elif edit == "signal":
        fit.assoc_lst[1][20] += 7
    else:
        fit.trim_time = 1
    with pytest.raises(ValueError, match="edited: Fitting data have changed.*run a new fit"):
        draw(analyzer)
    assert fit.active_fit_result == "one_site_association_and_dissociation"
    fit.fit_one_site_assoc_and_disso()
    assert draw(analyzer) is not None


@pytest.mark.parametrize("draw", [
    plotting.plot_steady_state,
    plotting_xy.plot_steady_state,
    plotting_xy.plot_steady_state_residuals,
])
def test_steady_state_plots_check_exclusions_even_when_fit_line_hidden(draw):
    analyzer = KineticsAnalyzer()
    fit = _sample()
    analyzer.add_fitting(fit, "equilibrium")
    fit.steady_state_excluded = [2]
    fit.fit_steady_state()
    assert np.isnan(fit.signal_ss_fit[0][1])
    assert draw(analyzer) is not None
    fit.assoc_lst[0][-1] += 1
    with pytest.raises(ValueError, match="equilibrium: Fitting data have changed"):
        draw(analyzer)


def test_xy_raw_traces_can_be_inspected_without_stale_predictions():
    analyzer = KineticsAnalyzer()
    fit = _sample()
    analyzer.add_fitting(fit, "edited")
    fit.fit_one_site_assoc_and_disso()
    fit.assoc_lst[0][12] += 7
    for config in (plotting_xy.TraceConfig(show_fit=False), plotting_xy.TraceConfig(fit_line_width=0)):
        grid = plotting_xy.plot_association_dissociation(analyzer, trace_config=config)
        traces = grid.figures[0].traces
        assert all(t.kind == "scatter" for t in traces)
        np.testing.assert_array_equal(traces[0].y.values, fit.assoc_lst[0])


def test_check_only_predictions_used_by_the_plot():
    analyzer = KineticsAnalyzer()
    kinetics, equilibrium = _sample(), _sample()
    analyzer.add_fitting(kinetics, "kinetics")
    analyzer.add_fitting(equilibrium, "equilibrium")
    kinetics.fit_one_site_dissociation()
    equilibrium.fit_steady_state()
    equilibrium.trim_time = 1
    assert plotting_xy.plot_association_dissociation_residuals(analyzer) is not None
    equilibrium.trim_time = 0
    kinetics.trim_time = 1
    assert plotting_xy.plot_steady_state_residuals(analyzer) is not None
    with pytest.raises(ValueError, match="kinetics: Fitting data have changed"):
        plotting_xy.plot_association_dissociation_residuals(analyzer)
