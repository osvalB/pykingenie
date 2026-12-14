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
