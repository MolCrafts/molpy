"""Residue contact inputs, output masks and error mapping."""

import molpy as mp
import numpy as np
import pytest


def test_automatic_selection_and_strided_positions():
    frame = mp.Frame(
        {
            "atoms": {
                "res_id": np.array([1, 1, 2, 3, 4, 1], dtype=np.uint64),
                "icode": np.array(["", "A", "", "", "", ""]),
                "chain": np.array(["A"] * 5 + ["B"]),
                "name": np.array(["ca", "CA", "CA", "CA", "O", "CA"]),
                "element": np.array(["C"] * 4 + ["O", "C"]),
            }
        }
    )
    positions = np.zeros((2, 6, 6))
    positions[:, 3, 0] = [8, 6]
    positions = positions[:, :, ::2]
    boxes = [mp.Box(mp.core.Cell.lengths([length] * 3)) for length in (10, 11)]
    out = mp.compute.ResidueContacts().compute(
        topology=frame, positions=positions, boxes=boxes
    )
    assert out.distances.dtype == np.float64
    assert out.residue_pairs.dtype == np.uintp
    assert out.retained.dtype == out.selected.dtype == np.bool_
    np.testing.assert_array_equal(out.distances, [[2], [5]])
    np.testing.assert_array_equal(out.residue_pairs, [[0, 3]])
    ca = mp.compute.ResidueContacts(scheme="ca", ignore_nonprotein=False)
    out = ca.compute(topology=frame, positions=positions)
    np.testing.assert_array_equal(out.retained, [True, False, False])
    np.testing.assert_array_equal(out.distances, [[8], [6]])
    with pytest.raises(ValueError, match="boxes"):
        ca.compute(topology=frame, positions=positions, boxes=boxes[:1])
    with pytest.raises(ValueError, match="residue_pairs"):
        ca.compute(topology=frame, positions=positions, residue_pairs=[[0, 6]])


def test_sidechain_flags_and_beta_in_angstroms():
    frame = mp.Frame(
        {
            "atoms": {
                "res_id": np.array([2, 2, 5], dtype=np.uint64),
                "name": np.array(["CB", "HB", "CB"]),
            }
        }
    )
    positions = np.array([[[3.0, 0, 0], [-3.0, 0, 0], [0.0, 0, 0]]])
    calc = mp.compute.ResidueContacts(scheme="sidechain", soft_min_beta=6.0)
    out = calc.compute(
        topology=frame,
        positions=positions,
        residue_pairs=[[1, 0], [1, 0]],
        protein=[True, True],
    )
    np.testing.assert_allclose(out.distances, np.full((1, 2), 6 / (2 + np.log(2))))
    with pytest.raises(ValueError, match="protein"):
        calc.compute(topology=frame, positions=positions, protein=[True])
    with pytest.raises(ValueError, match="soft_min_beta"):
        mp.compute.ResidueContacts(soft_min_beta=np.nan)
