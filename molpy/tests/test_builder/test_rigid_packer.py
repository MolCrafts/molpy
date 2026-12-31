"""Python seam for periodic rigid packing."""

import numpy as np
import pytest

import molpy as mp


def test_packed_coordinates_bind_to_rows_without_mutating_the_source() -> None:
    frame = mp.Frame()
    frame.box = mp.Box.ortho([8, 9, 10], origin=[-2, -1, 0])
    points = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [1.4, 0.0, 0.0]])
    frame.coords = points
    frame["atoms"]["mol_id"] = np.array([22, 4, 22], dtype=np.uint64)
    packed = mp.builder.RigidPacker(2.0, seed=71).pack(frame)
    np.testing.assert_array_equal(frame.coords, points)
    assert packed.shape == points.shape and packed.dtype == np.float64
    assert np.linalg.norm(packed[0] - packed[2]) == pytest.approx(1.4)
    box = frame.box
    assert box is not None
    for i in (0, 2):
        assert np.linalg.norm(box.delta(packed[1], packed[i], minimum_image=True)) >= 2


def test_invalid_packing_inputs_are_reported() -> None:
    with pytest.raises(ValueError, match="min_distance"):
        mp.builder.RigidPacker(0)
    with pytest.raises(ValueError, match="max_steps"):
        mp.builder.RigidPacker(1, max_steps=0)
    frame = mp.Frame()
    frame.box = mp.Box.cube(4)
    frame.coords = np.zeros((2, 3))
    packer = mp.builder.RigidPacker(1)
    with pytest.raises(ValueError, match="mol_id"):
        packer.pack(frame)
    frame["atoms"]["mol_id"] = np.arange(2, dtype=np.uint64)
    frame.box = mp.Box.from_lengths_tilts([5, 5, 5], [1, 0, 0])
    with pytest.raises(ValueError, match="orthorhombic"):
        packer.pack(frame)
    frame.box = mp.Box.cube(2)
    with pytest.raises(ValueError, match="converge"):
        mp.builder.RigidPacker(1.9, max_steps=2).pack(frame)
