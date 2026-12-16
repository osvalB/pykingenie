"""Alignment must not use an uncorrected preparation as the reference."""

from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from .test_surface_csv import load_mck


@pytest.mark.parametrize("phase", ["LOADING", "KREGENERATION"])
@pytest.mark.parametrize("inplace", [True, False])
@pytest.mark.parametrize("step", [2, 8])
def test_alignment_skips_preparation_before_any_cycle(phase, inplace, step):
    run = load_mck()
    run.df_steps.loc[step, "Type"] = phase
    run.ys[0][step][:] = 1.5
    before = deepcopy(run)
    with pytest.warns(UserWarning, match=rf"A1.*step {step + 2}.*baseline"):
        run.align_association("A1", inplace=inplace, new_names=True)
    assert run.sensor_names == before.sensor_names
    pd.testing.assert_frame_equal(run.ligand_conc_df, before.ligand_conc_df)
    for current, original in zip(run.ys[0], before.ys[0], strict=True):
        np.testing.assert_array_equal(current, original)
