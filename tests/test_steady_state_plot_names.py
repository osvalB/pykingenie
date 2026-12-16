"""Optional group names in equilibrium plots and residuals."""

import numpy as np
import pytest

from pykingenie import KineticsAnalyzer, KineticsFitter
from pykingenie.utils import plotting, plotting_xy


@pytest.mark.parametrize("groups", [1, 2])
def test_steady_state_without_names(groups):
    doses = [0.1, 0.3, 1., 3.] * groups
    times = [np.arange(50.)] * len(doses)
    signals = [np.full(50, 10 * c / (0.5 + c)) for c in doses]
    fit = KineticsFitter(times, signals, doses, smax_id=np.repeat(np.arange(groups), 4))
    analyzer = KineticsAnalyzer()
    analyzer.add_fitting(fit, "sample_A")
    analyzer.submit_steady_state_fitting(force=True)
    assert fit.fit_params_ss is not None

    fig = plotting.plot_steady_state(analyzer, plot_fit=True)
    assert fig.layout.annotations[0].text == "sample_A"
    assert [t.name for t in fig.data if t.mode == "markers"] == [
        f"sample_A_id_{i}" for i in range(groups)
    ]
    for plot in (plotting_xy.plot_steady_state, plotting_xy.plot_steady_state_residuals):
        panel = plot(analyzer).figures[0]
        assert panel.title == "sample_A"
        assert [t.name for t in panel.traces if t.kind == "scatter"] == (
            [None] if groups == 1 else ["Smax ID 0", "Smax ID 1"]
        )
    assert fit.names is None
