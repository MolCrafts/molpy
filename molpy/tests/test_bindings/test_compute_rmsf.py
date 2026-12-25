"""Streaming RMSF through the public Python binding."""

import molpy as mp
import numpy as np
import pytest


def test_strided_frames_and_residue_slots():
    acc = mp.compute.Rmsf().accumulator()
    with pytest.raises(ValueError):
        acc.finish()
    x = np.zeros((3, 6))
    acc.push(positions=x[:, ::2])
    out = acc.finish()
    x[:, 0] = [2, 6, 0]
    acc.push(positions=x[:, ::2])
    np.testing.assert_array_equal(out.rmsf, [0, 0, 0])
    out = acc.finish()
    np.testing.assert_array_equal(out.rmsf, [1, 3, 0])
    np.testing.assert_array_equal(
        out.residues(
            residue_indices=[2, 2, 0], masses=np.array([5.0, 3.0, 1.0]), n_residues=4
        ),
        [0, -1, 2, -1],
    )
    assert acc.finish().n_frames == 2


def test_reference_is_owned_and_rows_correspond_by_selection_order():
    target = np.zeros((5, 3))
    reference = np.zeros((7, 3))
    rows = [3, 0, 4, 2]
    ref_rows = [2, 5, 1, 6]
    target[rows] = [[0, 0, 0], [1, 0, 0], [0, 2, 0], [0, 0, 3]]
    reference[ref_rows] = target[rows]
    acc = mp.compute.Rmsf().accumulator()
    ref = reference[ref_rows]
    acc.push(positions=target[rows], reference=ref)
    ref[:] = 0
    rotated = target[:, [1, 0, 2]] * [-1, 1, 1] + 5
    acc.push(positions=rotated[rows])
    np.testing.assert_allclose(acc.finish().rmsf, 0, atol=1e-12)


def test_invalid_frames_do_not_change_moments():
    acc = mp.compute.Rmsf().accumulator()
    x = np.ones((2, 3))
    for bad in (x[:0], x[:1], x[:, :2], x * np.inf):
        with pytest.raises(ValueError):
            acc.push(positions=x, reference=bad)
    acc.push(positions=x)
    for bad in (x[:0], x[:1], x[:, :2], x * np.nan):
        with pytest.raises(ValueError):
            acc.push(positions=bad)
    with pytest.raises(ValueError, match="reference"):
        acc.push(positions=x, reference=x)
    acc.push(positions=x + [0, 0, 2])
    assert acc.finish().n_frames == 2
    np.testing.assert_array_equal(acc.finish().rmsf, [1, 1])


@pytest.mark.parametrize(
    ("indices", "masses"),
    [
        ([0], [1, 2]),
        ([0, 1], [1]),
        ([0, 2], [1, 2]),
        ([0, 1], [1, -1]),
        ([0, 1], [1, np.nan]),
    ],
)
def test_invalid_residue_mapping(indices, masses):
    acc = mp.compute.Rmsf().accumulator()
    acc.push(positions=np.ones((2, 3)))
    with pytest.raises(ValueError):
        acc.finish().residues(
            residue_indices=indices, masses=np.array(masses, dtype=float), n_residues=2
        )
