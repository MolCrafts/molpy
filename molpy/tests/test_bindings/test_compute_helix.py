"""Helix geometry at the Python array boundary."""

import numpy as np
import pytest

import molpy as mp


def test_strided_helices_with_a_short_segment():
    i = np.arange(27)
    xy = np.array([[1, 0], [0, 1], [-1, 0], [0, -1]])
    points = np.column_stack((xy[i % 4], i)).astype(float)
    positions = np.stack([points, points[::-1]])[::-1]
    indices = np.r_[0:9, 10:18, 20:30]
    helix = mp.compute.HelixGeometry(ref_axis=[0, 0, -2])
    result = helix.compute(positions=positions, residue_indices=indices)
    assert isinstance(result, mp.compute.HelixGeometryResult)
    np.testing.assert_array_equal(result.segments, [[0, 9], [17, 27]])
    np.testing.assert_array_equal(result.skipped, [[9, 17]])
    assert result.local_origins.shape == (2, 15, 3)
    assert result.local_axes.shape == (2, 13, 3)
    assert result.local_twists.shape == result.local_heights.shape == (2, 13)
    assert result.local_bends.shape == (2, 7)
    assert result.global_axes.shape == (2, 2, 3)
    np.testing.assert_array_equal(result.global_tilts, [[180, 180], [0, 0]])
    np.testing.assert_array_equal(result.local_heights, 1)
    single = mp.compute.HelixGeometry().compute(positions=positions[1:])
    assert single.global_axes.shape == (1, 1, 3)
    assert single.skipped.shape == (0, 2)
    np.testing.assert_array_equal(single.global_tilts, [[180]])


@pytest.mark.parametrize("axis", [[1, 2], [0, 0, 0], [np.inf, 0, 1]])
def test_bad_reference(axis):
    with pytest.raises(ValueError, match="ref_axis"):
        mp.compute.HelixGeometry(ref_axis=axis)


def test_invalid_selection_and_positions():
    helix = mp.compute.HelixGeometry()
    points = np.zeros((1, 9, 3))
    for ids in [[1], [0] * 9, list(range(9))[::-1]]:
        with pytest.raises(ValueError, match="residue_indices"):
            helix.compute(positions=points, residue_indices=ids)
    with pytest.raises(ValueError, match="nine"):
        helix.compute(positions=points[:, :8])
    with pytest.raises(ValueError, match="bisector"):
        helix.compute(positions=points)
    with pytest.raises(ValueError, match="frames"):
        helix.compute(positions=points[:, :, :2])
    points[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="positions"):
        helix.compute(positions=points)
