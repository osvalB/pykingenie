"""
Fits whose parameters end up at a fitting bound: the bounds each surface fit
stores, and the flags KineticsAnalyzer derives from them.
"""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from pykingenie.kingenie_surface import KinGenieCsv
from pykingenie.main import KineticsAnalyzer

from .test_bivalent_analyte import COARSE_GRID, _fitter as bivalent_fitter
from .test_parameter_correlation import _slow_induced_fit_fitter

ONE_SITE = "./test_files/simulation_Kd-10_koff-0.01.csv"


def _analyzer():
    kingenie = KinGenieCsv()
    kingenie.read_csv(ONE_SITE)
    analyzer = KineticsAnalyzer()
    analyzer.add_experiment(kingenie, "test_surface")
    analyzer.merge_ligand_conc_df()
    analyzer.generate_fittings(analyzer.combined_ligand_conc_df)
    return analyzer


def _analyzer_with_bounds(**tables):
    """Analyzer whose fittings only hold made-up kinetics bounds."""
    analyzer = KineticsAnalyzer()
    for name, rows in tables.items():
        bounds = None if rows is None else pd.DataFrame(
            rows, columns=["Parameter", "Value", "Lower bound", "Upper bound"])
        analyzer.add_fitting(SimpleNamespace(fit_params_kinetics_bounds=bounds), name)
    return analyzer


# Each kind of fit stores its own labelled values and bounds.
def test_real_fits_pass_and_store_their_own_kind():
    analyzer = _analyzer()
    assert analyzer.check_parameter_bounds() == {}
    name = analyzer.fittings_names[0]
    fitter = analyzer.fittings[name]

    analyzer.submit_steady_state_fitting()
    assert analyzer.check_parameter_bounds() == {}
    result = analyzer.check_parameter_bounds(kind="steady_state")[name]
    assert result["flag"] == "pass"
    assert list(result["parameters"]["Parameter"]) == ["Kd [µM]", "Smax 1"]

    analyzer.submit_kinetics_fitting(shared_smax=True)
    assert analyzer.check_parameter_bounds(kind="steady_state") == {}
    result = analyzer.check_parameter_bounds()[name]
    table = result["parameters"]
    assert result["flag"] == "pass"
    assert list(table["Parameter"]) == ["Kd [µM]", "k_off [1/s]", "Smax 1"]
    assert list(table["Binding"]) == [True, True, False]
    np.testing.assert_array_equal(table["Value"], fitter.params)
    np.testing.assert_array_equal(table["Lower bound"], fitter.low_bounds)
    np.testing.assert_array_equal(table["Upper bound"], fitter.high_bounds)

    # Bounds belong to the saved result, and clearing the fit clears them.
    fitter.clear_fittings()
    assert analyzer.check_parameter_bounds() == {}
    fitter.restore_fit_result("one_site_association_and_dissociation")
    pd.testing.assert_frame_equal(analyzer.check_parameter_bounds()[name]["parameters"], table)


# Binding parameters near a bound are errors, other parameters are warnings.
def test_flags_depend_on_parameter_type_and_threshold():
    analyzer = _analyzer_with_bounds(
        ok=[("Kd [µM]", 1.0, 0.1, 10.0), ("Smax 1", 2.0, 1.0, np.inf)],
        smax=[("Kd [µM]", 1.0, 0.1, 10.0), ("Smax 1", 99.5, 1.0, 100.0)],
        koff=[("k_off [1/s]", 0.1005, 0.1, 1.0), ("t0 1", 0.0, 0.0, 0.1)],
        undefined=[("Kd [µM]", np.nan, 0.1, 10.0)],
        unfitted=None,
    )
    results = analyzer.check_parameter_bounds()
    assert {name: r["flag"] for name, r in results.items()} == {
        "ok": "pass", "smax": "warn", "koff": "error", "undefined": "pass"}
    assert list(results["smax"]["parameters"]["Near bound"]) == [None, "upper"]
    assert list(results["koff"]["parameters"]["Near bound"]) == ["lower", "lower"]

    # 0.5% away is no longer near at 0.1%; t0 sits exactly at its bound of 0.
    strict = analyzer.check_parameter_bounds(threshold=0.001)
    assert (strict["smax"]["flag"], strict["koff"]["flag"]) == ("pass", "warn")


@pytest.mark.parametrize("label, binding", [
    ("Kd1 [µM]", True), ("k_on [1/(s*µM)]", True), ("k_c [1/s]", True), ("k_rev [1/s]", True),
    ("k_a2 [1/(signal·s)]", True), ("k_d2 [1/s]", True), ("sigma", True),
    ("Ktr 1", False), ("Rmax 1", False), ("S0 (0.2 µM)", False), ("fraction_site1", False),
    ("Signal ratio (AL/ALint)", False),
])
def test_binding_parameters(label, binding):
    analyzer = _analyzer_with_bounds(fit=[(label, 1.0, 1.0, 10.0)])
    assert analyzer.check_parameter_bounds()["fit"]["flag"] == ("error" if binding else "warn")


@pytest.fixture(scope="module", params=["bivalent", "induced", "induced_variable_signal"])
def interaction_fit(request):
    """Use the actual saved model names and parameter labels from all three variants."""
    if request.param == "bivalent":
        fitter = bivalent_fitter()
        fitter.fit_bivalent_analyte_assoc_and_disso(fixed_t0=False, **COARSE_GRID)
        primary, secondary = ("Kd1", "k_off1"), ("k_a2", "k_d2")
    else:
        fitter = _slow_induced_fit_fitter()
        fitter.fit_one_site_if_assoc_and_disso(fit_signal_ratio=request.param == "induced_variable_signal")
        primary, secondary = ("k_on", "k_off"), ("k_c", "k_rev")
    analyzer = KineticsAnalyzer()
    analyzer.add_fitting(fitter, "sample")
    assert analyzer.classify_kinetics_fits()["sample"]["flag"] == "pass"
    return analyzer, fitter, primary, secondary


@pytest.mark.parametrize("bound", ["Lower bound", "Upper bound"])
def test_primary_and_secondary_bound_severity(interaction_fit, bound, monkeypatch):
    analyzer, fitter, primary, secondary = interaction_fit
    original = fitter.fit_params_kinetics_bounds
    for index, label in original["Parameter"].items():
        parameter = label.split()[0]
        table = original.copy()
        table.loc[index, bound] = table.loc[index, "Value"]
        monkeypatch.setattr(fitter, "fit_params_kinetics_bounds", table)
        check = analyzer.check_parameter_bounds()["sample"]
        assert check["flag"] == ("error" if parameter in primary else "warn"), label
        if parameter in secondary:
            assert check["parameters"].loc[index, "Binding"]
        verdict = analyzer.classify_kinetics_fits()["sample"]
        assert verdict["flag"] == ("fail" if parameter in primary else "warn"), label
        assert parameter in verdict["reasons"][0]


def test_primary_bounds_still_fail_with_minimal_decay(interaction_fit, monkeypatch):
    analyzer, fitter, primary, secondary = interaction_fit
    fractions = fitter.get_dissociated_fractions()
    fractions["Dissociated fraction"] = 0.05
    monkeypatch.setattr(fitter, "get_dissociated_fractions", fractions.copy)
    table = fitter.fit_params_kinetics_bounds.copy()
    names = table["Parameter"].str.split().str[0]
    table.loc[names.isin(secondary), "Upper bound"] = table["Value"]
    monkeypatch.setattr(fitter, "fit_params_kinetics_bounds", table)
    assert analyzer.classify_kinetics_fits()["sample"]["flag"] == "warn"
    table.loc[names.isin(primary), "Lower bound"] = table["Value"]
    result = analyzer.classify_kinetics_fits()["sample"]
    assert result["flag"] == "fail"
    assert result["reasons"][:2] == [
        "at a fitting bound: " + ", ".join(primary),
        "at a fitting bound: " + ", ".join(secondary),
    ]
    assert "upper limits" in result["reasons"][2]


def test_invalid_arguments():
    analyzer = KineticsAnalyzer()
    with pytest.raises(ValueError, match="kind must be"):
        analyzer.check_parameter_bounds(kind="other")
    for threshold in (0, -1, np.nan, np.inf):
        with pytest.raises(ValueError, match="threshold must be"):
            analyzer.check_parameter_bounds(threshold=threshold)
