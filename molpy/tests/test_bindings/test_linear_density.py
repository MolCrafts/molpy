"""Frame and stream inputs to Cartesian density profiles."""

import numpy as np
import pytest

import molpy as mp


def test_linear_density_compounds_and_atoms():
    box = mp.core.Box.cube(8.0)
    positions = np.array([[1.0, 0.0, 0.0], [5.0, 0.0, 0.0]])
    masses = np.array([1.0, 3.0])
    charges = np.array([1.0, -2.0])
    labels = np.array([7, 7], dtype=np.uint32)
    method = mp.compute.LinearDensity(bin_size=2.0)
    result = method.compute(
        positions=[positions],
        simbox=[box],
        masses=[masses],
        charges=[charges],
        partition=[labels],
    )
    np.testing.assert_array_equal(result.bin_edges, np.arange(0, 9, 2))
    np.testing.assert_array_equal(result.slice_volumes, [128.0] * 3)
    assert result.mass_density.shape == (3, 4)
    assert result.mass_density[0, 2] == -4 * result.charge_density[0, 2] > 0
    np.testing.assert_array_equal(result.charge_density_stddev, 0.0)
    stream = method.accumulator()
    stream.push(positions=positions, simbox=box, masses=masses, charges=charges)
    assert stream.finish().charge_density[0, 0] > 0
    with pytest.raises(ValueError):
        stream.push(
            positions=positions,
            simbox=box,
            masses=masses,
            charges=charges,
            partition=labels,
        )
    assert stream.finish().n_frames == 1


def test_linear_density_refuses_bad_frames():
    method = mp.compute.LinearDensity()
    box = mp.core.Box.cube(8.0)
    positions = np.zeros((2, 3))
    m = np.ones(2)
    with pytest.raises(ValueError):
        method.compute(positions=[positions], simbox=[box], masses=[m], charges=[])
    stream = method.accumulator()
    for cell in (
        mp.core.Box.cube(8.0, pbc=[True, True, False]),
        mp.core.Box(np.array([[8.0, 1, 0], [0, 8, 0], [0, 0, 8]])),
    ):
        with pytest.raises(ValueError):
            stream.push(positions=positions, simbox=cell, masses=m, charges=m)
    for labels, masses in (([1], m), ([1, 1], np.zeros(2))):
        with pytest.raises(ValueError):
            stream.push(
                positions=positions,
                simbox=box,
                masses=masses,
                charges=m,
                partition=np.array(labels, dtype=np.uint64),
            )
    with pytest.raises(ValueError):
        stream.finish()
