"""Local multipole recipes and masks in atom order."""

import numpy as np
import pytest

import molpy as mp


def water():
    topology = mp.Topology(3)
    topology.add_bonds([(0, 1), (0, 2)])
    return topology


def test_symmetric_water_keeps_only_the_allowed_components():
    frames = mp.ff.charge.MultipoleFrames.from_topology(water(), [8, 1, 1], [0, 1, 1])
    row = frames.recipes
    np.testing.assert_array_equal(row, [[3, 1, 2, 0], [1, 0, 2, 1], [1, 0, 1, 2]])
    row[0, 0] = 0
    assert frames.recipes[0, 0] == mp.ff.charge.MultipoleFrames.BISECT
    x = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 1.0], [-1.0, 0.0, 1.0]])
    a, m = frames.basis(x)
    np.testing.assert_allclose(a[0], np.eye(3), atol=1.0e-14)
    np.testing.assert_array_equal(
        m, [[False, True, True, True, False], [True] * 5, [True] * 5]
    )
    assert m.dtype == np.bool_
    same = mp.ff.charge.MultipoleFrames(frames.recipes)
    frames_2, masks_2 = same.basis(np.stack((x, x + 4.0))[::-1])
    np.testing.assert_array_equal(frames_2, [a, a])
    np.testing.assert_array_equal(masks_2, [m, m])


def test_linear_planar_and_vanishing_directions():
    frames = mp.ff.charge.MultipoleFrames.from_topology(
        water(), np.array([6, 8, 8]), np.array([2, 1, 1]), linear=[True, False, False]
    )
    x = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])
    a, m = frames.basis(x)
    np.testing.assert_array_equal(frames.recipes[:, 0], [7, 2, 2])
    np.testing.assert_array_equal(a[0, 2], [1.0, 0.0, 0.0])
    np.testing.assert_array_equal(
        m[:, 1:3], [[False, True], [True, True], [True, True]]
    )
    top = mp.Topology(4)
    top.add_bonds([(0, 1), (0, 2), (0, 3)])
    frames = mp.ff.charge.MultipoleFrames.from_topology(
        top, [5, 9, 9, 9], [0, 1, 1, 1], planar=[True, False, False, False]
    )
    assert frames.recipes[0, 0] == mp.ff.charge.MultipoleFrames.NORMAL
    xy = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, -1.0, 0.0]]
    )
    a, m = frames.basis(xy)
    np.testing.assert_array_equal(np.abs(a[0, 2]), [0.0, 0.0, 1.0])
    np.testing.assert_array_equal(m[0], [False, False, True, False, False])
    a, m = frames.basis(np.zeros((4, 3)))
    assert not a.any() and not m.any()


def test_invalid_multipole_graph_and_array_layout():
    kind = mp.ff.charge.MultipoleFrames
    for z, eq in (([8], [1]), ([0, 1, 1], [0] * 3), ([8, 1, 1], [0])):
        with pytest.raises(ValueError):
            kind.from_topology(water(), z, eq)
    with pytest.raises(ValueError):
        kind.from_topology(water(), [8, 1, 1], [0, 1, 1], linear=[True])
    with pytest.raises(ValueError):
        kind.from_topology(
            water(), [8, 1, 1], [0, 1, 1], linear=[True] * 3, planar=[True] * 3
        )
    for bad in ([8, 0, 0, 0], [1, 0, 0, 0], [2, 1, 0, 0]):
        with pytest.raises(ValueError):
            kind(np.array([bad], dtype=np.int64))
    frames = kind(np.zeros((1, 4), dtype=np.int64))
    for x in (np.zeros((2, 3)), np.zeros((1, 1)), np.full((1, 3), np.inf)):
        with pytest.raises(ValueError):
            frames.basis(x)
    with pytest.raises(TypeError):
        frames.basis(np.zeros((1, 3), dtype=np.float32))


def test_local_multipoles_apply_masks_and_preserve_all_enabled_coefficients():
    frames = mp.ff.charge.MultipoleFrames.from_topology(water(), [8, 1, 1], [2, 1, 1])
    axes, masks = frames.basis(
        np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 1.0], [-1.0, 0.0, 1.0]])
    )
    coeff = np.array(
        [
            [4.0, 2.0, 3.0, 0.5, 1.0],
            [3.0, -1.0, -3.0, 1.0, 2.0],
            [6.0, 7.0, 2.0, 1.0, 0.25],
        ]
    )
    cls = mp.ff.charge.AtomicMultipoles
    m = cls.from_local(coeff, axes, masks)
    np.testing.assert_allclose(m.dipoles[0], [0.0, 0.0, 2.0], atol=1e-15)
    np.testing.assert_allclose(m.quadrupoles[0], np.diag([-0.5, -1.5, 2.0]), atol=1e-15)
    np.testing.assert_allclose(
        m.local_components(axes, masks), coeff * masks, atol=1e-14
    )
    rev = cls.from_local(coeff[::-1], axes[::-1], masks[::-1])
    np.testing.assert_allclose(rev.dipoles, m.dipoles[::-1])
    assert max(m.quadrupole_residuals()) < 1e-14
    for a, b in [(axes[:2], masks), (axes, masks[:, :4]), (axes * 2, masks)]:
        with pytest.raises(ValueError):
            cls.from_local(coeff, a, b)
        with pytest.raises(ValueError):
            m.local_components(a, b)
    with pytest.raises(TypeError):
        cls.from_local(coeff, axes, masks.astype(np.int64))
    with pytest.raises(ValueError):
        cls.from_local(np.full_like(coeff, np.nan), axes, masks)
