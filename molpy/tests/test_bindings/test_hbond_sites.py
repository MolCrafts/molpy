"""Topology-derived hydrogen-bond sites."""

import numpy as np
import pytest

import molpy as mp


def test_category_selection_and_pair_arrays():
    masses = np.array([16.0, 2.0, 1.0, 16.0])
    charges = np.array([-0.4, 0.2, 0.0, 0.0])
    ids = np.array([0, 1, 1, 0], dtype=np.uint64)
    h = mp.compute.HBonds.guess_hydrogens(
        masses, charges, categories=ids, min_mass=1.5, max_mass=2.5, min_charge=0.1
    )
    a = mp.compute.HBonds.guess_acceptors(charges, categories=ids, max_charge=-0.3)
    assert h.dtype == a.dtype == np.uint32
    np.testing.assert_array_equal(h, [1, 2])
    np.testing.assert_array_equal(a, [0, 3])

    graph = mp.core.Topology(4)
    graph.add_bonds([[3, 1], [0, 1], [0, 2]])
    pairs = mp.compute.HBonds.donor_hydrogen_pairs(graph, h)
    assert pairs.dtype == np.uint32
    np.testing.assert_array_equal(pairs, [[0, 1], [0, 2]])
    assert mp.compute.HBonds.donor_hydrogen_pairs(graph, h[:0]).shape == (0, 2)

    xyz = np.array([[0.0, 0, 0], [1.0, 0, 0], [0, 1.0, 0], [2.5, 0, 0]])
    box = mp.Box(mp.core.Cell.lengths([20.0] * 3))
    table = mp.core.NeighborQuery(box, xyz[a], 3.5).query(xyz[pairs[:, 0]])
    result = mp.compute.HBonds().compute(
        positions=xyz[None], donors=pairs, acceptors=a, pairs=[table]
    )
    (bond,) = result.per_frame[0]
    assert (bond.donor, bond.hydrogen, bond.acceptor) == (0, 1, 3)


def test_invalid_sites():
    q = np.array([0.4])
    with pytest.raises(ValueError, match="mass bounds"):
        mp.compute.HBonds.guess_hydrogens(q, q, min_mass=2.0)
    with pytest.raises(ValueError, match="categories"):
        mp.compute.HBonds.guess_acceptors(q, categories=np.array([], dtype=np.uint64))
    with pytest.raises(TypeError, match="float64"):
        mp.compute.HBonds.guess_acceptors(q.astype(np.float32))
    graph = mp.core.Topology(3)
    h = np.array([2], dtype=np.uint32)
    with pytest.raises(ValueError, match="no bonds"):
        mp.compute.HBonds.donor_hydrogen_pairs(graph, h)
    graph.add_bonds([[0, 1]])
    with pytest.raises(ValueError, match="isolated hydrogen 2"):
        mp.compute.HBonds.donor_hydrogen_pairs(graph, h)
