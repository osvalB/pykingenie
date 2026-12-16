"""Exercise the public analyzer's time offset setting on joint surface models."""

import numpy as np
import pytest

from .test_parameter_correlation import _analyzer, MASS_TRANSPORT, ONE_SITE, TWO_SITE


@pytest.mark.parametrize("model, path, options", [
    ("one_to_one", ONE_SITE, {}),
    ("one_to_one_mtl", MASS_TRANSPORT, {}),
    ("two_to_one", TWO_SITE, {}),
    ("two_to_one", TWO_SITE, {"fit_sigma": True}),
])
def test_fixed_t0_selects_the_requested_joint_fit(model, path, options):
    analyzer = _analyzer(path)
    fitter = next(iter(analyzer.fittings.values()))
    settings = dict(fitting_model=model, shared_smax=True, compute_k_obs=False, **options)

    assert analyzer.submit_kinetics_fitting(**settings) == ([fitter], [])
    assert fitter.fit_settings["fixed_t0"] is True
    assert "t0" not in fitter.fit_params_kinetics
    fixed_count = len(fitter.params)

    assert analyzer.submit_kinetics_fitting(fixed_t0=False, **settings) == ([fitter], [])
    assert fitter.fit_settings["fixed_t0"] is False
    assert fitter.fixed_t0 is False
    assert len(fitter.params) == fixed_count + len(set(fitter.smax_id))
    assert np.isfinite(fitter.fit_params_kinetics["t0"]).all()
    assert "t0" in fitter.fit_params_kinetics_error
    assert ("Ktr" in fitter.fit_params_kinetics) == (model == "one_to_one_mtl")
    assert ("sigma" in fitter.fit_params_kinetics) == options.get("fit_sigma", False)
    assert analyzer.postfit_qc_results

    key = fitter.active_fit_result
    fitter.restore_fit_result(key, fixed_t0=True)
    assert "t0" not in fitter.fit_params_kinetics
    fitter.restore_fit_result(key, fixed_t0=False)
    assert "t0" in fitter.fit_params_kinetics


def _delayed_one_site(transport, delay, noise=0.0):
    """Simulate a known shift, with an actual observation before a delayed onset."""
    from pykingenie import KineticsAnalyzer, KineticsFitter
    from pykingenie.utils.signal_surface import (
        one_site_mass_transport_association_analytical,
        one_site_mass_transport_dissociation_analytical,
    )

    t = np.arange(0.0, 240.0, 3.0)
    wash = np.arange(0.0, 245.0, 3.0)
    doses = [0.06, 0.2, 0.6, 2.0, 7.0]
    rng = np.random.default_rng(2)
    elapsed = np.maximum(t - delay, 0.0)
    association, dissociation = [], []
    for c in doses:
        if transport:
            # Include the physical origin even for an early start.
            y = one_site_mass_transport_association_analytical(
                np.r_[0.0, elapsed], 0.0, c, 0.6, 0.025, 0.4, 6.0,
            )[1:]
            d = one_site_mass_transport_dissociation_analytical(wash, y[-1], 0.6, 0.025, 0.4, 6.0)
        else:
            y = 6 * c / (c + 0.6) * (-np.expm1(-0.025 * (1 + c / 0.6) * elapsed))
            d = y[-1] * np.exp(-0.025 * wash)
        association.append(y + rng.normal(0, noise, len(y)))
        dissociation.append(d + rng.normal(0, noise, len(d)))

    fitter = KineticsFitter([t] * 5, association, doses, [wash + 240] * 5, dissociation)
    fitter.Kd_ss = 0.6
    analyzer = KineticsAnalyzer()
    analyzer.add_fitting(fitter, "sample")
    model = "one_to_one_mtl" if transport else "one_to_one"
    good, bad = analyzer.submit_kinetics_fitting(
        fitting_model=model, fixed_t0=False, shared_smax=True, compute_k_obs=False,
    )
    assert good == [fitter] and not bad
    return fitter


@pytest.mark.parametrize("transport", [False, True])
@pytest.mark.parametrize("delay", [-0.2, 0.2])
def test_joint_onset_recovers_shift_and_holds_initial_signal(transport, delay):
    fitter = _delayed_one_site(transport, delay)
    np.testing.assert_allclose(fitter.params[:3], [0.6, 0.025, delay], atol=1e-6)
    if delay > 0:
        np.testing.assert_allclose([y[0] for y in fitter.signal_assoc_fit], 0.0, atol=1e-12)
    if transport:
        assert fitter.params[3] == pytest.approx(0.4)


@pytest.mark.parametrize("delay", [-0.4, 0.4])
def test_transport_refit_preserves_onset_limits(delay):
    fitter = _delayed_one_site(True, delay)
    assert (fitter.low_bounds[2], fitter.high_bounds[2]) == (-0.25, 0.25)
    assert fitter.params[2] == pytest.approx(np.copysign(0.25, delay), abs=1e-6)


@pytest.mark.parametrize("transport", [False, True])
def test_one_site_profile_retry_preserves_onset_limits(transport, monkeypatch):
    from pykingenie.utils import fitting_surface
    from .test_asymmetric_ci95 import capture_resolved_profiles

    fitter = _delayed_one_site(transport, 0.05, noise=0.002)
    monkeypatch.setattr(fitting_surface, "_KINETIC_BOUND_FACTORS", (5,))
    resolved = capture_resolved_profiles(monkeypatch)
    fitter.calculate_ci95()
    assert len(resolved) == 2 + int(transport)
    for (lower, upper), _, _ in resolved:
        assert (lower[2], upper[2]) == (-0.25, 0.25)
        assert upper[-1] == pytest.approx(5 * fitter.high_bounds[-1])
