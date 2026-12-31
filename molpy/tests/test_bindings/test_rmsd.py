"""Trajectory RMSD through the public binding."""

import molpy as mp
import numpy as np
import pytest


@pytest.mark.parametrize("scale", [1.0, 2.0**700, 2.0**-900])
def test_reporting_weights_order_and_input_ownership(scale):
    reference = np.vstack([np.eye(3), -np.eye(3), np.zeros((1, 3))])
    positions = np.stack([reference, reference * 2])
    positions[:, 6, 0] = [2, 4]
    positions += 5
    original = positions.copy()
    result = mp.compute.Rmsd().compute(
        positions=positions[::-1],
        reference=reference,
        fit=[0, 1, 2, 3, 4, 5],
        groups=[[6], [0, 6]],
        weights=scale * np.array([1.0, 2, 3, 1, 2, 3]),
        group_weights=scale * np.array([1.0, 3, 1]),
    )
    np.testing.assert_allclose(result.fitted, [1, 0])
    np.testing.assert_allclose(result.groups, [[4, np.sqrt(19 / 4)], [2, 1]])
    np.testing.assert_array_equal(positions, original)
    np.testing.assert_array_equal(reference[:3], np.eye(3))


def test_single_frame_and_invalid_data():
    reference = np.eye(3)
    inputs = dict(
        positions=reference[None],
        reference=reference,
        fit=[0, 1, 2],
        groups=[[1]],
    )
    rmsd = mp.compute.Rmsd()
    result = rmsd.compute(**inputs)
    np.testing.assert_array_equal(result.groups, [[0]])
    for invalid in (
        dict(fit=[0, 1]),
        dict(weights=np.ones(2)),
        dict(group_weights=np.ones(2)),
        dict(reference=reference[:2]),
        dict(positions=reference[None, :, :2]),
        dict(positions=np.full((1, 3, 3), np.nan)),
        dict(groups=[[3]]),
    ):
        with pytest.raises(ValueError):
            rmsd.compute(**(inputs | invalid))
