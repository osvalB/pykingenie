"""Interleaved kinetic traces retain their dose, predictions and residuals."""

import numpy as np
import pytest

from pykingenie import KineticsAnalyzer, KineticsFitter
from pykingenie.utils import plotting, plotting_xy
from pykingenie.utils.processing import get_colors_from_numeric_values
from pykingenie.utils.signal_surface import one_site_association_analytical


@pytest.fixture
def interleaved():
    doses = [0.05, 0.15, 0.5, 1.5, 5.0]
    groups = [8, 3, 8, 3, 8]
    times = [np.arange(121.0 + i) for i in range(len(doses))]
    assoc = [
        one_site_association_analytical(t, 0.0, 10.0 if group == 8 else 20.0, 0.05, 0.5, dose)
        for t, group, dose in zip(times, groups, doses)
    ]
    disso = [y[-1] * np.exp(-0.05 * t) for y, t in zip(assoc, times)]
    fit = KineticsFitter(
        times, assoc, doses, [t + t[-1] for t in times], disso,
        smax_id=groups, name_lst=["sample_id_8", "sample_id_3"], cycle_id=[None] * 5,
    )
    analyzer = KineticsAnalyzer()
    analyzer.add_fitting(fit, "sample")
    fit.fit_one_site_assoc_and_disso(shared_smax=True)
    return analyzer, fit


@pytest.mark.parametrize("split", [True, False])
def test_plotly_interleaved_traces_link_to_their_own_fits(interleaved, split):
    analyzer, fit = interleaved
    fig = plotting.plot_association_dissociation(analyzer, split_by_smax_id=split)
    assert [a.text for a in fig.layout.annotations] == (fit.names if split else ["sample"])
    traces = [tr for tr in fig.data if tr.name]
    assert len(traces) == 20
    for position, index in enumerate([0, 2, 4, 1, 3]):
        group = fit.smax_id[index]
        dose = fit.lig_conc_lst[index]
        color = get_colors_from_numeric_values([dose], 0.05, 5.0)[0]
        for offset, (label, times, signals, predictions) in enumerate([
            ("Assoc", fit.time_assoc_lst, fit.assoc_lst, fit.signal_assoc_fit),
            ("Disso", fit.time_disso_lst, fit.disso_lst, fit.signal_disso_fit),
        ]):
            start = position * 4 + offset * 2
            raw, prediction = traces[start:start + 2]
            assert raw.xaxis == prediction.xaxis == ("x2" if group and split else "x")
            assert raw.name == f"{label} {group + 1} {dose:.2g}"
            assert prediction.name == f"{label} fit {group + 1} {dose:.2g}"
            assert raw.marker.color == color
            np.testing.assert_array_equal(raw.x, times[index])
            np.testing.assert_array_equal(raw.y, signals[index])
            np.testing.assert_array_equal(prediction.x, times[index])
            np.testing.assert_array_equal(prediction.y, predictions[index])


@pytest.mark.parametrize("split", [True, False])
def test_xy_interleaved_traces_use_the_same_panels_and_colors_as_residuals(interleaved, split):
    analyzer, fit = interleaved
    layout = plotting_xy.LayoutConfig(split_by_smax_id=split)
    curves = plotting_xy.plot_association_dissociation(analyzer, layout_config=layout)
    residuals = plotting_xy.plot_association_dissociation_residuals(analyzer, layout_config=layout)
    expected_groups = [[0, 2, 4], [1, 3]] if split else [[0, 2, 4, 1, 3]]
    for panel, errors, indices in zip(curves.figures, residuals.figures, expected_groups, strict=True):
        assert panel.title == errors.title
        assert len(panel.traces) == 4 * len(indices)
        assert len(errors.traces) == 2 * len(indices)
        for position, index in enumerate(indices):
            for offset, (times, signals, predictions) in enumerate([
                (fit.time_assoc_lst, fit.assoc_lst, fit.signal_assoc_fit),
                (fit.time_disso_lst, fit.disso_lst, fit.signal_disso_fit),
            ]):
                phase = position * 2 + offset
                raw, prediction = panel.traces[2 * phase:2 * phase + 2]
                residual = errors.traces[phase]
                for trace in (raw, prediction, residual):
                    np.testing.assert_array_equal(trace.x.values, times[index])
                for trace in (raw, residual):
                    np.testing.assert_allclose(trace.color_ch.values, np.log10(fit.lig_conc_lst[index]))
                np.testing.assert_allclose(raw.y.values, signals[index])
                np.testing.assert_allclose(prediction.y.values, predictions[index])
                np.testing.assert_allclose(residual.y.values, signals[index] - predictions[index])


def test_raw_plots_use_current_doses_even_when_grouped_cache_is_outdated(interleaved):
    analyzer, fit = interleaved
    fit.clear_fittings()
    fit.lig_conc_lst[0] = 0.005
    assert fit.lig_conc_lst_per_id[0][0] == 0.05
    fig = plotting.plot_association_dissociation(analyzer)
    assert fig.data[0].name == "Assoc 1 0.005"
    first = plotting_xy.plot_association_dissociation(analyzer).figures[0].traces[0]
    np.testing.assert_allclose(first.color_ch.values, np.log10(0.005))
    np.testing.assert_allclose(first.color_ch.domain, np.log10([0.005, 5.0]))


def test_dissociation_fit_needs_no_steady_state_cache_or_group_names(interleaved):
    _, source = interleaved
    fit = KineticsFitter(
        source.time_assoc_lst, source.assoc_lst, source.lig_conc_lst,
        source.time_disso_lst, source.disso_lst, smax_id=source.smax_id,
    )
    fit.fit_one_site_dissociation()
    analyzer = KineticsAnalyzer()
    analyzer.add_fitting(fit, "sample")
    assert fit.lig_conc_lst_per_id is None
    fig = plotting.plot_association_dissociation(analyzer)
    assert [a.text for a in fig.layout.annotations] == ["sample_id_0", "sample_id_1"]
    grid = plotting_xy.plot_association_dissociation(analyzer)
    errors = plotting_xy.plot_association_dissociation_residuals(analyzer)
    assert [p.title for p in grid.figures] == ["sample (Smax ID 0)", "sample (Smax ID 1)"]
    assert [len(p.traces) for p in errors.figures] == [3, 2]
