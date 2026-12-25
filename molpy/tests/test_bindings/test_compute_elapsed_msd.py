"""Physical lag and particle reductions for irregular sampling."""

import numpy as np
import pytest

import molpy as mp


def test_elapsed_msd_owns_frames_and_returns_both_reductions():
    acc = mp.compute.ElapsedMsd().accumulator()
    positions = np.zeros((2, 6))[:, ::2]
    for time, x in [(2, 0), (3, 1), (4, 3), (6, 7)]:
        positions[0, 0] = x
        acc.push(positions, time=time)
    result = acc.finish()
    np.testing.assert_array_equal(result.lag_times, [0, 1, 2, 3, 4])
    assert result.counts.dtype == np.uintp
    np.testing.assert_array_equal(result.counts, [4, 2, 2, 1, 1])
    moving = np.array([0, 2.5, (3**2 + 4**2) / 2, 6**2, 7**2])
    np.testing.assert_array_equal(result.mean, moving / 2)
    np.testing.assert_array_equal(
        result.per_item, np.column_stack((moving, moving * 0))
    )


def test_invalid_push_leaves_elapsed_msd_unchanged():
    acc = mp.compute.ElapsedMsd().accumulator()
    with pytest.raises(ValueError):
        acc.finish()
    box = mp.core.Box(mp.core.Cell.lengths([1.0] * 3))
    a = np.zeros((1, 3))
    clean = mp.compute.ElapsedMsd().accumulator()
    for stream in (acc, clean):
        stream.push(a, time=1, simbox=box)
    with pytest.raises(ValueError, match="time"):
        acc.push(a, time=1)
    with pytest.raises(ValueError, match="wrapped"):
        acc.push(a + 0.9, time=2, simbox=box)
    np.testing.assert_array_equal(acc.finish().counts, [1])
    for stream in (acc, clean):
        stream.push(a + 0.25, time=2, simbox=box)
    actual, expected = acc.finish(), clean.finish()
    np.testing.assert_array_equal(actual.counts, [2, 1])
    np.testing.assert_array_equal(actual.lag_times, expected.lag_times)
    np.testing.assert_array_equal(actual.counts, expected.counts)
    np.testing.assert_array_equal(actual.mean, expected.mean)
    np.testing.assert_array_equal(actual.per_item, expected.per_item)
