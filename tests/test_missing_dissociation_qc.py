"""Keep surface QC and export aligned when dissociation phases are absent."""

import numpy as np
import pytest

from pykingenie import KineticsAnalyzer, KineticsFitter
from pykingenie.utils.signal_surface import one_site_association_analytical


def _sample():
    """Build three independent curves with measurable dissociation."""
    doses = [0.15, 0.5, 1.0]
    time = np.linspace(0., 120., 601)
    assoc = [one_site_association_analytical(time, 0., 10., 0.05, 0.5, c) for c in doses]
    disso = [y[-1] * np.exp(-0.05 * time) for y in assoc]
    fit = KineticsFitter([time] * 3, assoc, doses, [time + 120.] * 3, disso, trim_time=1.)
    analyzer = KineticsAnalyzer()
    analyzer.add_fitting(fit, "sample")
    return analyzer, fit


def test_empty_dissociation_lists_preserve_associations():
    analyzer, fit = _sample()
    fit.time_disso_lst, fit.disso_lst = [], []
    qc = analyzer.classify_fittings()["sample"]
    assert qc["curves"]["Decay flag"].tolist() == ["not_evaluated"] * 3
    jumps = analyzer.check_inter_step_correction()["sample"]["traces"]
    assert jumps["Flag"].tolist() == ["not_evaluated"] * 3
    assert analyzer.submit_kinetics_fitting(fitting_region="association") == ([fit], [])
    assert fit.Kd == pytest.approx(0.5)
    for kind in ("raw", "fit"):
        frame = analyzer.create_export_df(type=kind)
        assert frame["Type"].eq("Association").all()
        np.testing.assert_array_equal(frame["Trace"], np.repeat([1, 2, 3], 601))


@pytest.mark.parametrize("missing", ["time", "response", "both", "trailing"])
def test_missing_dissociation_preserves_curve_numbers_and_highest_dose(missing):
    analyzer, fit = _sample()
    if missing == "trailing":
        fit.disso_lst.pop()
        expected = ["pass", "pass", "not_evaluated"]
        retained = [1, 2]
    else:
        if missing in ("time", "both"):
            fit.time_disso_lst[1] = None
        if missing in ("response", "both"):
            fit.disso_lst[1] = None
        expected = ["pass", "not_evaluated", "pass"]
        retained = [1, 3]

    assert analyzer.classify_fittings()["sample"]["curves"]["Decay flag"].tolist() == expected
    assert analyzer.check_fast_decay()["sample"]["flag"] == expected[-1]
    assert analyzer.check_inter_step_correction()["sample"]["traces"]["Flag"].tolist() == expected
    fractions = analyzer.check_dissociation_fraction()["sample"]
    assert fractions["flag"] == expected[-1]
    assert fractions["curves"].dropna(subset=["Dissociated fraction"])["Curve"].tolist() == retained
    frame = analyzer.create_export_df()
    np.testing.assert_array_equal(frame.loc[frame["Type"] == "Association", "Trace"], np.repeat([1, 2, 3], 601))
    np.testing.assert_array_equal(frame.loc[frame["Type"] == "Dissociation", "Trace"], np.repeat(retained, 601))
