"""Ordered polymer backbone streams."""

import numpy as np
import pytest

import molpy as mp


@pytest.mark.parametrize("spacing", [1.0, 50.0])
def test_independent_turns_and_first_frame_spacing(spacing):
    # A 60-degree turn has cosine 1/2. Doubling all coordinates preserves it.
    r = spacing * np.array([[0, 0, 0], [1, 0, 0], [1.5, np.sqrt(3) / 2, 0]])
    acc = mp.compute.PersistenceLength().accumulator()
    acc.push(positions=r, chains=[[0, 1, 2]], bonds=[[1, 0], [1, 2]])
    acc.push(positions=2 * r)
    result = acc.finish()
    np.testing.assert_array_equal(result.counts, [4, 2])
    np.testing.assert_allclose(result.correlation, [1, 0.5])
    np.testing.assert_allclose(result.distances, [0, spacing])
    assert result.spacing == pytest.approx(spacing)
    length, curve = result.fit()
    assert length == pytest.approx(spacing / np.log(2), rel=1e-10)
    np.testing.assert_allclose(curve, result.correlation, rtol=1e-10)


def test_topology_and_geometry_errors_preserve_straight_chain():
    acc = mp.compute.PersistenceLength().accumulator()
    r = np.array([[0.0, 0, 0], [1, 0, 0], [2, 0, 0], [2, 1, 0]])
    chains = [[0, 1, 2]]
    bonds = [[0, 1], [1, 2]]
    with pytest.raises(ValueError, match="chains and bonds"):
        acc.push(positions=r)
    with pytest.raises(ValueError, match="open backbone"):
        acc.push(positions=r, chains=chains, bonds=[*bonds, [2, 0]])
    acc.push(positions=r, chains=chains, bonds=bonds)
    with pytest.raises(ValueError, match="changed topology"):
        acc.push(positions=r, chains=chains, bonds=[*bonds, [2, 3]])
    with pytest.raises(ValueError, match="changed topology"):
        acc.push(positions=r, chains=[[2, 1, 0]], bonds=bonds)
    with pytest.raises(ValueError, match="chains and bonds"):
        acc.push(positions=r, chains=chains)
    with pytest.raises(ValueError, match="nonzero"):
        acc.push(positions=np.zeros_like(r))
    result = acc.finish()
    with pytest.raises(ValueError, match="persistence length"):
        result.fit()
    np.testing.assert_array_equal(result.counts, [2, 1])
    np.testing.assert_array_equal(result.correlation, [1, 1])
