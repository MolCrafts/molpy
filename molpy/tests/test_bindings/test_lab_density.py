"""Laboratory grid counts through the Python batch and streaming interfaces."""

import numpy as np
import pytest

import molpy as mp


def test_changing_strided_selections_and_closed_corner():
    grid = mp.compute.RegularGrid([0.0] * 3, np.eye(3) * 0.5, [2] * 3, [False] * 3)
    lab = mp.compute.LabDensity(grid)
    points = np.array([[0.0, 0, 0], [1, 1, 1], [0.5, 0, 0]])
    frames = [points[::-1], points[:0], np.array([[1.0, 1, 1], [2, 0, 0]])]
    out = lab.compute(positions=frames)
    expected = np.zeros((2, 2, 2), dtype=np.uint64)
    expected[0, 0, 0] = expected[1, 0, 0] = 1
    expected[1, 1, 1] = 2
    np.testing.assert_array_equal(out.counts, expected, strict=True)
    np.testing.assert_allclose(out.density, expected / 3 / 0.125)
    assert out.n_frames == 3
    assert out.grid.dims == [2, 2, 2]
    assert out.voxel_volume == 0.125


def test_failed_push_preserves_snapshot_and_stream_can_continue():
    lab = mp.compute.LabDensity(mp.compute.RegularGrid.centered([1.0] * 3, [1] * 3))
    acc = lab.accumulator()
    with pytest.raises(ValueError):
        acc.finish()
    with pytest.raises(ValueError):
        lab.compute(positions=[])
    acc.push(positions=np.empty((0, 3)))
    snapshot = acc.finish()
    for bad in (np.zeros((2, 2)), np.array([[0.0, 0, 0], [1, 1, np.inf]])):
        with pytest.raises(ValueError):
            acc.push(positions=bad)
    assert acc.finish().counts.item() == 0
    acc.push(positions=np.zeros((1, 3)))
    assert snapshot.density.item() == 0
    assert acc.finish().density.item() == 0.5


@pytest.mark.parametrize(
    ("basis", "periodic"),
    [
        (np.eye(3), True),
        (np.diag([-1.0, 1, 1]), False),
        (np.array([[1.0, 1, 0], [0, 1, 0], [0, 0, 1]]), False),
    ],
)
def test_invalid_grid(basis, periodic):
    grid = mp.compute.RegularGrid([0.0] * 3, basis, [2] * 3, [periodic, False, False])
    with pytest.raises(ValueError, match="Cartesian"):
        mp.compute.LabDensity(grid)


@pytest.mark.parametrize(
    ("x", "visits"),
    [
        (np.nextafter(0.1, 0), [1, 0, 0]),
        (0.1, [0, 1, 0]),
        (np.nextafter(0.1, 1), [0, 1, 0]),
        (3 * 0.1, [0, 0, 1]),
        (np.nextafter(3 * 0.1, 1), [0, 0, 0]),
    ],
)
def test_decimal_voxel_faces(x, visits):
    grid = mp.compute.RegularGrid(
        [0.0] * 3, np.diag([0.1, 1, 1]), [3, 1, 1], [False] * 3
    )
    lab = mp.compute.LabDensity(grid)
    frame = np.array([[x, 0.0, 0.0]])
    acc = lab.accumulator()
    acc.push(positions=frame)
    expected = np.array(visits, dtype=np.uint64)[:, None, None]
    for result in (lab.compute(positions=[frame]), acc.finish()):
        np.testing.assert_array_equal(result.counts, expected, strict=True)
        np.testing.assert_array_equal(result.density, expected / 0.1)
