"""Site-resolved histograms through directed neighbor queries."""

import numpy as np
import pytest

import molpy as mp


def test_same_selection_cross_and_half_shell():
    box = mp.core.Box(mp.core.Cell.lengths([8.0] * 3))
    points = np.array([[0.0, 0.0, 0.0], [1.25, 0.0, 0.0]])
    search = mp.core.NeighborQuery(box, points, 2.0)
    cross = search.query(points)
    half = search.query_self()
    for table, counts in [(cross, [2, 0, 2, 0]), (half, [0, 0, 1, 0])]:
        aggregate = mp.compute.Rdf(4, 2.0, 0.0).accumulator()
        aggregate.push(table)
        np.testing.assert_array_equal(aggregate.finish().n_r, counts)

    acc = mp.compute.SiteRdf(4, 2.0, 0.0).accumulator()
    with pytest.raises(ValueError, match="NeighborQuery.query"):
        acc.push(half)
    acc.push(cross)
    result = acc.finish()
    np.testing.assert_array_equal(
        result.n_r, [[[1, 0, 0, 0], [0, 0, 1, 0]], [[0, 0, 1, 0], [1, 0, 0, 0]]]
    )
    assert result.rdf[0, 0, 0] == pytest.approx(512 * 6 / np.pi)


def test_ordered_overlap_and_snapshot():
    box = mp.core.Box(mp.core.Cell.lengths([8.0] * 3))
    points = np.array([[0.0, 0.0, 0.0], [1.25, 0.0, 0.0], [0.0, 0.0, 0.0]])
    search = mp.core.NeighborQuery(box, points[[1, 2, 0]], 2.0)
    acc = mp.compute.SiteRdf(2, 2.0, 0.0).accumulator()
    acc.push(search.query(points[:1]))
    first = acc.finish()
    with pytest.raises(ValueError, match="dimensions"):
        acc.push(search.query(points))
    assert acc.n_frames == 1
    acc.push(search.query(np.array([[4.0, 0.0, 0.0]])))
    result = acc.finish()
    assert result.n_frames == 2
    assert result.volume == 1024
    np.testing.assert_array_equal(first.n_r, [[[0, 1], [1, 0], [1, 0]]])
    np.testing.assert_array_equal(result.n_r, first.n_r)
    np.testing.assert_array_equal(first.cdf, [[[0, 1], [1, 1], [1, 1]]])
    np.testing.assert_array_equal(result.cdf, first.cdf / 2)
