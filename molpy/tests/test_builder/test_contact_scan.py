"""Rigid first-contact geometry and ranking through the Python binding."""

import numpy as np
import pytest

import molpy as mp


def test_contact_pose_rows_rotation_and_translation() -> None:
    target = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    probe = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    scan = mp.builder.ContactScan(target, [0.5, 0.5], probe, [0.5, 0.5])
    rot = mp.op.axis_angle([0, 0, 1], np.pi / 2)
    assert rot is not None
    directions = np.array([[3.0, 0.0, 0.0], [-4.0, 0.0, 0.0]])
    poses = scan.approach(directions, np.stack([rot, rot]), scale=1.0, site=0)
    np.testing.assert_allclose(poses.translations, [[3, 0, 0], [-1, 0, 0]])
    np.testing.assert_allclose(poses.ratios, [3, 1])
    assert poses.order() == [1, 0]
    moved = mp.op.transform_points(probe, rot, poses.translations[0])
    np.testing.assert_allclose(moved, [[3, 0, 0], [3, 1, 0]], atol=1e-14)
    np.testing.assert_array_equal(probe[1], [1, 0, 0])


def test_approximate_ties_are_ordered_by_input_row() -> None:
    # For a single probe point approaching a sphere, all directions touch
    # the same site. Tiny changes of orientation must not reorder the batch.
    z = np.zeros((1, 3))
    scan = mp.builder.ContactScan(z, [0.6], z, [0.4])
    rotation = np.repeat(np.eye(3)[None, :, :], 3, axis=0)
    rays = np.array([[3, 4, 0], [0, 0, 2], [1, 2, -1]], dtype=np.float64)
    poses = scan.approach(rays, rotation, scale=0.94, site=0)
    assert poses.order(atol=1e-12) == [0, 1, 2]
    for bad in [-1.0, np.nan, np.inf]:
        with pytest.raises(ValueError, match="atol"):
            poses.order(atol=bad)


def test_contact_errors_are_reported_at_the_boundary() -> None:
    z = np.zeros((1, 3))
    with pytest.raises(ValueError, match="radii"):
        mp.builder.ContactScan(z, [1.0], z, [0.0])
    scan = mp.builder.ContactScan(z, [1.0], z, [1.0])
    with pytest.raises(ValueError, match="rotations"):
        scan.approach(z, np.eye(3), scale=1.0, site=0)
    with pytest.raises(ValueError, match="direction"):
        scan.approach(z, np.eye(3)[None, :, :], scale=1.0, site=0)
    with pytest.raises(ValueError, match="rotation"):
        mp.op.transform_points(z, -np.eye(3), [1, 2, 3])
    with pytest.raises(ValueError, match="finite"):
        mp.op.transform_points(z, np.eye(3), [0, np.inf, 0])


def test_single_ray_may_miss_without_hiding_numerical_errors() -> None:
    points = np.zeros((1, 3))
    scan = mp.builder.ContactScan(points, [2.0], points, [3.0])
    ray = np.array([2.0, 0.0, 0.0])
    hit = scan.first_contact(ray, offset=[1, 4, 0], scale=1.0)
    assert hit is not None and hit.shape == (3,)
    np.testing.assert_allclose(hit, [3.0, 4.0, 0.0])
    axial = scan.first_contact(ray, scale=0.5)
    assert axial is not None
    np.testing.assert_array_equal(axial, [2.5, 0, 0])
    assert scan.first_contact(ray, offset=[0, 6, 0], scale=1.0) is None
    with pytest.raises(ValueError):
        scan.first_contact([0, 0, 0], scale=1.0)
    with pytest.raises(ValueError):
        scan.first_contact(ray, offset=[0, np.nan, 0], scale=1.0)
    with pytest.raises(ValueError):
        scan.first_contact(ray, scale=np.finfo(float).max)
