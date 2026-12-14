"""A retained blank supplies neither a fitted amplitude nor a decay rate."""

import numpy as np
import pytest

from pykingenie import KineticsFitter
from pykingenie.utils.signal_surface import one_site_association_analytical


def sample():
    """Build independent curves with a common off-rate of 0.04/s."""
    t = np.arange(201.)
    doses = [.1, .3, .6, 1.2]
    assoc = [one_site_association_analytical(t, 0., 100., .04, .6, c) for c in doses]
    disso = [y[-1] * np.exp(-.04 * t) for y in assoc]
    return KineticsFitter([t] * 4, assoc, doses, [t + 200] * 4, disso, name_lst=["panel"])


@pytest.mark.parametrize("trim", [0, 2])
def test_zero_trace_skipped_through_refits_and_comparison(trim):
    fit = sample()
    fit.trim_time = trim
    fit.disso_lst[1][trim:] = 0.
    fit.fit_one_site_dissociation(calc_loo=True)
    assert fit.k_off == pytest.approx(.04, rel=1e-6)
    assert fit.fit_parameter_count == 4
    assert np.isnan(fit.fit_params_kinetics.S0.iloc[1])
    assert np.isnan(fit.signal_disso_fit[1]).all()
    np.testing.assert_allclose(fit.k_off_loo, [.04] * 3, rtol=1e-6)
    assert len(fit.compare_saved_fits()) == 1


def test_no_decay_from_all_zero_responses():
    fit = sample()
    for trace in fit.disso_lst:
        trace[:] = 0.
    with pytest.raises(ValueError, match="distinct retained times"):
        fit.fit_one_site_dissociation()


def test_zero_dose_with_real_decay_still_contributes():
    fit = sample()
    fit.lig_conc_lst[0] = 0.
    fit.fit_one_site_dissociation()
    assert fit.fit_params_kinetics.S0.notna().all()
