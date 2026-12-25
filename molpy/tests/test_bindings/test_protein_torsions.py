"""Topology and trajectory conversion at the protein torsion boundary."""

import numpy as np
import pytest

import molpy as mp


def test_janin_pair_and_boxes():
    positions = np.array(
        [[0, 1, 0], [0, 0, 0], [1, 0, 0], [1, 0, -9], [1, 1, -9]], dtype=float
    )
    result = mp.compute.ProteinTorsions("janin").compute(
        atom_names=["N", "CA", "CB", "CG1", "CD1"],
        atom_residues=[0] * 5,
        residue_names=["ILE"],
        residue_chains=[0],
        positions=np.stack([positions, positions]),
        boxes=[mp.Box.cube(10), mp.Box.cube(30)],
    )
    np.testing.assert_array_equal(result.quartets, [[0, 1, 2, 3], [1, 2, 3, 4]])
    np.testing.assert_array_equal(result.residues, [0, 0])
    np.testing.assert_allclose(
        result.angles, [[np.pi / 2, -np.pi / 2], [-np.pi / 2, np.pi / 2]]
    )


def test_missing_and_undefined_torsions():
    inputs = dict(
        atom_names=["N", "CA", "CB", "CG"],
        atom_residues=[0] * 4,
        residue_names=["ARG"],
        residue_chains=[0],
        positions=np.zeros((1, 4, 3)),
    )
    with pytest.raises(ValueError, match="missing atom"):
        mp.compute.ProteinTorsions("janin").compute(**inputs)
    with pytest.raises(ValueError, match="undefined dihedral"):
        mp.compute.ProteinTorsions("chi1").compute(**inputs)
    with pytest.raises(ValueError, match="boxes"):
        mp.compute.ProteinTorsions("phi").compute(**inputs, boxes=[])
    empty = mp.compute.ProteinTorsions("chi2").compute(**inputs)
    assert empty.angles.shape == (1, 0)
    assert empty.quartets.shape == (0, 4)
