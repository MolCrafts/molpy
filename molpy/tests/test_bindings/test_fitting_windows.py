"""Window reductions of scalar and multichannel curves."""

import numpy as np
import pytest

import molpy as mp


def test_windowed_power_law_and_block_spread():
    c = mp.compute
    t = np.array([1.0, 2.0, 4.0])
    curve = c.TimeCorrelation(t, np.array([[4.0], [2.0], [1.0]]))
    assert curve.normalized().decay_time(0) == 4.0
    line = c.LinearFit(0.0, 1.0).compute(correlation=curve.log_log(), channel=0)
    assert line.slope == pytest.approx(-1)
    assert line.fitted_change == pytest.approx(-np.log(4))
    plateau = c.Plateau(0.0, 1.0).compute(correlation=curve, channel=0)
    assert plateau.sample_std == pytest.approx(np.std(t, ddof=1))
