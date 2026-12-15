"""Segment compute bindings accept strided views and return reusable arrays."""

import molpy as mp
import numpy as np


def test_segment_pipeline():
    c = mp.compute
    angles = np.tile([[0.5, 0.1], [3.0, -0.5], [-1.0, 0.2]], (5, 1))
    result = c.TorsionStates(2.0, 2).compute(angles=angles[:, ::-1])
    groups = np.zeros_like(angles)
    moments = c.OriginMoments(1, 1).compute(
        vectors=result.rotors, groups=groups, lags=[1, 2]
    )
    assert moments.product.shape == (2, 1)
    model = c.StateTransitions(3, 1).compute(
        states=result.states, groups=groups, lag=1, dt=0.1
    )
    assert model.distance(c.StateTransitionsResult.pooled(model.counts)) == 0.0
