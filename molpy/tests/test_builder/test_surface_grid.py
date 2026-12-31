"""Shell ordering, supplied directions and rejection at the Python seam."""

import numpy as np
import pytest

import molpy as mp


def test_surface_grid_preserves_supplied_rows_and_filters_buried_points() -> None:
    directions = np.array([[1.0, 0, 0], [-1.0, 0, 0]])
    grid = mp.builder.SurfaceGrid(directions)
    directions[0, 0] = 4
    assert grid.directions[0, 0] == 1
    x = np.array([[0.0, 0, 0], [1.5, 0, 0]])
    points = grid.points(x, [1, 1], [2, 1], tolerance=1e-9)
    assert points.shape == (4, 3) and points.dtype == np.float64
    np.testing.assert_array_equal(points[:, 0], [-2, 3.5, -1, 2.5])
    np.testing.assert_array_equal(points[:, 1:], 0)
    np.testing.assert_array_equal(x[0], 0)


def test_surface_grid_fibonacci_and_validation() -> None:
    grid = mp.builder.SurfaceGrid.fibonacci(4, phase=0.1)
    np.testing.assert_allclose(grid.directions[:, 2], [0.75, 0.25, -0.25, -0.75])
    x = np.zeros((1, 3))
    np.testing.assert_allclose(grid.points(x, [2], [1.5]), 3 * grid.directions)
    with pytest.raises(ValueError):
        mp.builder.SurfaceGrid.fibonacci(0)
    with pytest.raises(ValueError):
        mp.builder.SurfaceGrid(x)
    with pytest.raises(ValueError):
        mp.builder.SurfaceGrid(np.ones((3, 2)))
    with pytest.raises(ValueError):
        grid.points(x, [1, 2], [1.5])
    with pytest.raises(ValueError):
        grid.points(x, [1], [1.5], tolerance=-0.1)


def test_surface_subsampling_follows_exposed_order_and_allows_repeated_indices():
    grid = mp.builder.SurfaceGrid.fibonacci(7)
    x = np.zeros((1, 3))
    whole = grid.points(x, [1], [1])
    np.testing.assert_array_equal(grid.points(x, [1], [1], count=3), whole[[0, 2, 4]])
    np.testing.assert_array_equal(
        grid.points(x, [1], [1], count=8), whole[[0, 0, 1, 2, 3, 4, 5, 6]]
    )
    with pytest.raises(ValueError):
        grid.points(x, [1], [1], count=0)
