"""Bond-angle-torsion transforms through reusable native orders."""

import numpy as np
import pytest

import molpy as mp


def test_bat_order_and_edit():
    bonds = [[0, 1], [1, 2], [1, 3], [2, 4], [2, 5]]
    masses = np.array([16.0, 12, 12, 1, 1, 1])
    positions = np.array(
        [[[7.0, 1, 1], [0, 2, 1], [1, 2, 2], [0, 3, 2], [2, 1, 2], [1, 3, 3]]]
    )
    box = mp.core.Box(mp.core.Cell.lengths([8.0] * 3))
    for initial in (None, 5):
        order = mp.compute.BatOrder().compute(
            bonds=bonds, masses=masses, initial_atom=initial
        )
        assert order.root[0] == (0 if initial is None else 5)
        assert order.placements.shape == (3, 4)
        np.testing.assert_array_equal(order.primary, [0, 0, 0])
        order.root[:] = 1
        encoded = mp.compute.Bat().compute(
            order=order, positions=positions, boxes=[box]
        )
        rows = encoded.coordinates
        decoder = mp.compute.BatCartesian()
        xyz = decoder.compute(order=order, coordinates=rows).positions
        whole = positions.copy()
        whole[0, 0, 0] -= 8
        if initial is None:
            whole[:, :, 0] += 8
        np.testing.assert_allclose(xyz, whole, atol=1e-12)
        rows[:, 16] -= 0.7
        edited = rows.copy()
        moved = decoder.compute(order=order, coordinates=rows).positions
        np.testing.assert_array_equal(rows, edited)
        assert not np.array_equal(rows, encoded.coordinates)
        assert not np.allclose(moved, xyz)
        restored = mp.compute.Bat().compute(order=order, positions=moved)
        rows[:, 16] = (rows[:, 16] + np.pi) % (2 * np.pi) - np.pi
        np.testing.assert_allclose(restored.coordinates, rows, atol=1e-12)


def test_bat_refusals():
    setup = mp.compute.BatOrder()
    bonds = [[0, 1], [1, 2]]
    with pytest.raises(ValueError, match="terminal"):
        setup.compute(bonds=bonds, masses=np.ones(3), initial_atom=1)
    order = setup.compute(bonds=bonds, masses=np.ones(3))
    assert order.placements.shape == (0, 4)
    with pytest.raises(ValueError, match="boxes"):
        mp.compute.Bat().compute(order=order, positions=np.ones((1, 3, 3)), boxes=[])
    with pytest.raises(ValueError, match="plane"):
        mp.compute.Bat().compute(order=order, positions=np.ones((1, 3, 3)))
    with pytest.raises(ValueError, match="shape"):
        mp.compute.BatCartesian().compute(order=order, coordinates=np.ones((1, 8)))
