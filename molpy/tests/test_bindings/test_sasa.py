"""Solvent-accessible areas through the Python array boundary."""

import numpy as np
import pytest

import molpy as mp


def test_sasa_repeated_snapshots_and_residue_selection():
    calc = mp.compute.Sasa(probe_radius=0.5, n_sphere_points=1)
    positions = np.array([[0.0, 0, 0], [1.0, 0, 0], [10.0, 0, 0], [20.0, 0, 0]])
    radii = np.array([0.5, 0.5, 1.5, 0.5])
    mask = np.array([True, False, True, True])
    result = calc.compute(
        positions=positions,
        radii=radii,
        residues=np.array([0, 1, 0, 0]),
        selection=mask,
    )
    np.testing.assert_array_equal(result.selection, mask)
    np.testing.assert_array_equal(result.mapping, [0, 1, 0, 0])
    np.testing.assert_array_equal(result.n_exposed, [0, 0, 1, 1])
    np.testing.assert_allclose(result.areas, [20 * np.pi, -1])
    for _ in range(2):
        atoms = calc.compute(positions=positions, radii=radii)
        np.testing.assert_array_equal(atoms.mapping, np.arange(4))
        np.testing.assert_allclose(atoms.areas, np.pi * np.array([0, 4, 16, 4]))


def test_sasa_refuses_invalid_inputs():
    with pytest.raises(ValueError, match="probe_radius"):
        mp.compute.Sasa(probe_radius=np.nan)
    with pytest.raises(ValueError, match="n_sphere_points"):
        mp.compute.Sasa(n_sphere_points=0)
    calc = mp.compute.Sasa(probe_radius=0)
    positions = np.eye(3)
    radii = np.ones(3)
    with pytest.raises(ValueError, match="residues"):
        calc.compute(positions=positions, radii=radii, residues=[0, 2, 2])
    with pytest.raises(ValueError, match="selection"):
        calc.compute(positions=positions, radii=radii, selection=np.array([True]))
    with pytest.raises(ValueError, match="effective radius"):
        calc.compute(positions=positions, radii=np.zeros(3))
    with pytest.raises(ValueError, match="coincident"):
        calc.compute(positions=np.zeros_like(positions), radii=radii)
