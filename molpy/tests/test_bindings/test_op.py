"""FFI seam of ``mp.op`` (assembly-07, mirrors ``crates/molrs-core/src/op/``).

These prove that the numeric primitives cross: arrays arrive as float64 of the
documented shape, ``Superposition`` is a frozen record whose ``freedom`` crosses as its
lowercase name, and ``SuperpositionError`` maps to ``ValueError``. They re-derive
no numerics: superposition and the eigen-gap are proven by the unit tests in
``crates/molrs-core/src/op/superpose.rs``. The one geometric value asserted (a pure
translation) is hand-checkable.
"""

from __future__ import annotations

import molpy as mp
import numpy as np
import pytest


def test_reflect_points_strided_input_and_invalid_plane() -> None:
    original = np.array([[1.0, 2.0, 3.0], [5.0, 4.0, -3.0]])
    points = original.copy()
    origin = np.array([2.0, 1.0, 0.0])
    reflected = mp.op.reflect_points(points[::-1], [0.0, -7.0, 0.0], origin)
    np.testing.assert_array_equal(reflected, [[5.0, -2.0, -3.0], [1.0, 0.0, 3.0]])
    np.testing.assert_array_equal(points, original)
    assert reflected.dtype == np.float64
    assert mp.op.reflect_points(points[:0], [0, 1, 0], origin).shape == (0, 3)
    with pytest.raises(ValueError, match="points"):
        mp.op.reflect_points(points[:, :2], [0, 1, 0], origin)
    for normal in ([0.0] * 3, [np.nan, 1.0, 0.0]):
        with pytest.raises(ValueError, match="normal"):
            mp.op.reflect_points(points, normal, origin)
    with pytest.raises(ValueError, match="origin"):
        mp.op.reflect_points(points, [1, 0, 0], [0, 0, np.inf])
    points[1, 0] = np.inf
    with pytest.raises(ValueError, match="finite"):
        mp.op.reflect_points(points, [0, 1, 0], origin)


# Position, numerical (tester contract: 1e-8).
POS_TOL = 1e-8

# Three non-collinear points: the rotation is unique.
TRIANGLE = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


def test_force_resultants_for_each_sample():
    positions = np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])
    forces = np.array([[0.0, 2.0, 0.0], [0.0, -2.0, 0.0]])
    force, torque = mp.op.force_resultants(positions, forces)
    np.testing.assert_array_equal(force, [0.0, 0.0, 0.0])
    np.testing.assert_array_equal(torque, [0.0, 0.0, 4.0])
    force, torque = mp.op.force_resultants(
        np.stack([positions, positions]), np.stack([forces, -forces])[::-1]
    )
    np.testing.assert_array_equal(force, np.zeros((2, 3)))
    np.testing.assert_array_equal(torque, [[0.0, 0.0, -4.0], [0.0, 0.0, 4.0]])
    with pytest.raises(ValueError):
        mp.op.force_resultants(positions, forces[:1])
    forces[0, 2] = np.inf
    with pytest.raises(ValueError):
        mp.op.force_resultants(positions, forces)


class TestModule:
    def test_default_gap_tol(self):
        # `op::DEFAULT_GAP_TOL`.
        assert mp.op.DEFAULT_GAP_TOL == 1e-4


class TestSuperpose:
    def test_returns_a_fit_with_float64_arrays_of_the_documented_shape(self):
        fit = mp.op.superpose(TRIANGLE, TRIANGLE + [1.0, 2.0, 3.0])

        assert isinstance(fit, mp.op.Superposition)
        assert fit.rotation.dtype == np.float64
        assert fit.rotation.shape == (3, 3)
        assert fit.translation.dtype == np.float64
        assert fit.translation.shape == (3,)
        assert fit.center.shape == (3,)
        assert fit.singular_values.shape == (3,)
        np.testing.assert_allclose(
            fit.singular_values, [1.0, 1.0 / 3.0, 0.0], atol=1e-14
        )
        assert isinstance(fit.rmsd, float)
        assert isinstance(fit.rho, float)

    def test_a_pure_translation_is_recovered(self):
        # Hand-derived: target = reference + t ⇒ R = I, translation = t,
        # rmsd = 0, center = target centroid = (1/3, 1/3, 0) + t.
        t = np.array([1.0, 2.0, 3.0])
        fit = mp.op.superpose(TRIANGLE, TRIANGLE + t)

        np.testing.assert_allclose(fit.rotation, np.eye(3), rtol=0, atol=POS_TOL)
        np.testing.assert_allclose(fit.translation, t, rtol=0, atol=POS_TOL)
        np.testing.assert_allclose(
            fit.center, [1.0 / 3.0 + 1.0, 1.0 / 3.0 + 2.0, 3.0], rtol=0, atol=POS_TOL
        )
        assert fit.rmsd == pytest.approx(0.0, abs=POS_TOL)

    def test_explicit_uniform_weights_equal_the_default(self):
        target = TRIANGLE + [1.0, 2.0, 3.0]
        default = mp.op.superpose(TRIANGLE, target)
        weighted = mp.op.superpose(TRIANGLE, target, weights=np.ones(3))

        np.testing.assert_array_equal(weighted.rotation, default.rotation)
        np.testing.assert_array_equal(weighted.translation, default.translation)

    @pytest.mark.parametrize(
        ("reference", "freedom", "has_axis"),
        [
            (TRIANGLE, "unique", False),
            # Two points fix every direction but the line through them.
            (TRIANGLE[:2], "spin", True),
            # One point fixes no rotation at all.
            (TRIANGLE[:1], "free", False),
        ],
        ids=["unique", "spin", "free"],
    )
    def test_freedom_crosses_as_its_lowercase_name(self, reference, freedom, has_axis):
        fit = mp.op.superpose(reference, reference + [0.5, 0.0, 0.0])

        assert fit.freedom == freedom
        if has_axis:
            assert fit.axis.dtype == np.float64
            assert fit.axis.shape == (3,)
        else:
            assert fit.axis is None

    def test_fit_is_frozen(self):
        fit = mp.op.superpose(TRIANGLE, TRIANGLE)
        with pytest.raises(AttributeError):
            fit.rmsd = 1.0

    def test_a_length_mismatch_is_a_value_error(self):
        with pytest.raises(ValueError, match="mismatch"):
            mp.op.superpose(TRIANGLE, TRIANGLE[:2])

    def test_a_weight_count_mismatch_is_a_value_error(self):
        with pytest.raises(ValueError):
            mp.op.superpose(TRIANGLE, TRIANGLE, weights=np.ones(2))

    def test_a_non_xyz_array_is_a_value_error(self):
        with pytest.raises(ValueError):
            mp.op.superpose(TRIANGLE[:, :2], TRIANGLE[:, :2])


class TestCentroid:
    def test_weighted_centroid(self):
        # Hand-derived: (1·0 + 3·2) / 4 = 1.5.
        c = mp.op.centroid(
            np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]]), np.array([1.0, 3.0])
        )
        assert c.dtype == np.float64
        np.testing.assert_allclose(c, [1.5, 0.0, 0.0], rtol=0, atol=1e-12)

    def test_zero_total_weight_has_no_centroid(self):
        assert mp.op.centroid(TRIANGLE, np.zeros(3)) is None


class TestPlaceFromInternalCoords:
    """``op::place_from_internal_coords`` crosses: lists or arrays in, a
    float64 ``(3,)`` array out, angles in radians."""

    A = [0.0, 1.0, 0.0]
    B = [0.0, 0.0, 0.0]
    C = [1.52, 0.0, 0.0]

    @staticmethod
    def _angle(b, c, d):
        u, v = np.subtract(b, c), np.subtract(d, c)
        return np.arccos(np.dot(u, v) / np.linalg.norm(u) / np.linalg.norm(v))

    @staticmethod
    def _dihedral(a, b, c, d):
        b0, b1, b2 = np.subtract(a, b), np.subtract(c, b), np.subtract(d, c)
        b1 = b1 / np.linalg.norm(b1)
        v = b0 - np.dot(b0, b1) * b1
        w = b2 - np.dot(b2, b1) * b1
        return np.arctan2(np.dot(np.cross(b1, v), w), np.dot(v, w))

    def test_the_point_has_the_bond_angle_and_torsion_asked_for(self):
        deg = mp.core.UnitRegistry().factor("deg", "rad")
        d = mp.op.place_from_internal_coords(
            self.A, self.B, self.C, 1.33, 116.0 * deg, -75.0 * deg
        )
        assert d.dtype == np.float64 and d.shape == (3,)
        np.testing.assert_allclose(np.linalg.norm(d - self.C), 1.33, rtol=1e-12)
        np.testing.assert_allclose(
            self._angle(self.B, self.C, d), 116.0 * deg, rtol=1e-12
        )
        np.testing.assert_allclose(
            self._dihedral(self.A, self.B, self.C, d), -75.0 * deg, rtol=1e-12
        )

    def test_trans_lies_in_the_plane_opposite_a(self):
        # Hand-derived: ∠ 90°, torsion 180° from a = +y puts d at c − y.
        d = mp.op.place_from_internal_coords(
            np.array(self.A), np.array(self.B), np.array(self.C), 1.0, np.pi / 2, np.pi
        )
        np.testing.assert_allclose(d, [1.52, -1.0, 0.0], rtol=0, atol=1e-12)

    def test_collinear_points_leave_only_the_axial_component(self):
        d = mp.op.place_from_internal_coords(
            [-1.0, 0.0, 0.0], self.B, self.C, 1.0, np.pi / 2, 0.3
        )
        np.testing.assert_allclose(d, self.C, rtol=0, atol=1e-12)

    def test_a_point_not_of_three_coordinates_is_rejected(self):
        with pytest.raises((TypeError, ValueError)):
            mp.op.place_from_internal_coords([0.0, 1.0], self.B, self.C, 1.0, 1.0, 1.0)


class TestAxisAngle:
    """``op::axis_angle`` / ``alignment_axis_angle`` / ``rotation_axis_angle``
    cross: a ``(3, 3)`` float64 matrix out, ``(axis, angle)`` back, ``None``
    and ``ValueError`` where the core has no answer."""

    def test_a_quarter_turn_about_z_takes_x_to_y(self):
        rotation = mp.op.axis_angle([0.0, 0.0, 2.0], np.pi / 2)
        assert rotation.dtype == np.float64 and rotation.shape == (3, 3)
        np.testing.assert_allclose(
            rotation @ [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], atol=1e-12
        )

    def test_a_zero_axis_is_refused(self):
        with pytest.raises(ValueError, match="no direction"):
            mp.op.axis_angle([0.0, 0.0, 0.0], 1.0)

    def test_rotation_axis_angle_inverts_axis_angle(self):
        rotation = mp.op.axis_angle([1.0, 1.0, 0.0], 2.5)
        axis, angle = mp.op.rotation_axis_angle(rotation)
        np.testing.assert_allclose(
            axis, np.array([1.0, 1.0, 0.0]) / np.sqrt(2.0), atol=1e-12
        )
        assert angle == pytest.approx(2.5, abs=1e-12)

    def test_the_identity_has_no_axis(self):
        assert mp.op.rotation_axis_angle(np.eye(3)) is None

    def test_a_rotation_not_three_by_three_is_refused(self):
        with pytest.raises(ValueError, match=r"\(3, 3\)"):
            mp.op.rotation_axis_angle(np.eye(4))

    def test_alignment_turns_x_onto_y(self):
        axis, angle = mp.op.alignment_axis_angle([2.0, 0.0, 0.0], [0.0, 3.0, 0.0])
        np.testing.assert_allclose(axis, [0.0, 0.0, 1.0], atol=1e-12)
        assert angle == pytest.approx(np.pi / 2, abs=1e-12)

    def test_aligned_directions_need_no_turn(self):
        assert mp.op.alignment_axis_angle([1.0, 0.0, 0.0], [5.0, 0.0, 0.0]) is None


def test_quaternion_matrix_scalar_first_and_scale_invariant():
    q = np.array([2.0, 0.0, 0.0, 2.0])
    rotation = mp.op.quat_to_matrix(q)
    assert rotation.shape == (3, 3) and rotation.dtype == np.float64
    np.testing.assert_allclose(rotation @ [1, 0, 0], [0, 1, 0], atol=1e-15)
    np.testing.assert_array_equal(rotation, mp.op.quat_to_matrix(-q))
    for bad in ([0.0] * 4, [1.0, 0.0, np.nan, 0.0]):
        with pytest.raises(ValueError, match="quaternion"):
            mp.op.quat_to_matrix(bad)
    with pytest.raises(ValueError, match="angle"):
        mp.op.axis_angle([1, 0, 0], np.inf)


def test_rotation_vector_in_radians():
    np.testing.assert_array_equal(mp.op.rotvec_to_matrix([0.0, 0.0, 0.0]), np.eye(3))
    m = mp.op.rotvec_to_matrix(np.array([0.0, 0.0, -np.pi / 2]))
    np.testing.assert_allclose(m @ [1.0, 0.0, 0.0], [0.0, -1.0, 0.0], atol=1e-15)
    with pytest.raises(ValueError, match="rotation vector"):
        mp.op.rotvec_to_matrix([np.nan, 0.0, 0.0])


def test_native_frame_axes_and_radii() -> None:
    frame = mp.op.orthonormal_frame([0, 2, 0], [0, 1, 3])
    np.testing.assert_allclose(frame, [[0, 0, 1], [1, 0, 0], [0, 1, 0]])
    np.testing.assert_allclose(mp.op.normalize([0, 3, 4]), [0, 0.6, 0.8])
    with pytest.raises(ValueError, match="direction"):
        mp.op.normalize([0, 0, 0])
    with pytest.raises(ValueError, match="independent"):
        mp.op.orthonormal_frame([0, 0, 1], [0, 0, -3])
    points = np.array(
        [[0.0, -2.0, 0.0], [0.0, 2.0, 0.0], [-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
    )
    variances, axes = mp.op.principal_axes(points)
    np.testing.assert_allclose(variances, [2, 0.5, 0])
    np.testing.assert_allclose(axes[:, 0], [0, 1, 0])
    np.testing.assert_allclose(np.linalg.det(axes), 1)
    weighted, _ = mp.op.principal_axes(points, np.array([0.0, 0.0, 1.0, 1.0]))
    np.testing.assert_allclose(weighted, [1, 0, 0])
    with pytest.raises(ValueError, match="weights"):
        mp.op.principal_axes(points, np.array([-1.0, 1.0, 1.0, 1.0]))


class TestRotate:
    def test_quarter_turn_about_a_pivot(self):
        moved = mp.op.rotate(
            np.array([[2.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
            [0.0, 0.0, 1.0],
            np.pi / 2,
            about=[1.0, 0.0, 0.0],
        )
        np.testing.assert_allclose(
            moved, [[1.0, 1.0, 0.0], [1.0, 0.0, 0.0]], atol=POS_TOL
        )

    def test_turning_the_far_side_of_a_bond_adds_to_its_dihedral(self):
        a, b, c, d = TRIANGLE[1], TRIANGLE[0], [0.0, 0.0, 1.0], [0.0, 1.0, 1.0]
        before = mp.op.dihedral(a, b, c, d)
        (moved,) = mp.op.rotate(np.array([d]), np.subtract(c, b), 0.3, about=c)
        assert mp.op.dihedral(a, b, c, moved) == pytest.approx(before + 0.3, abs=1e-12)

    def test_a_bad_axis_or_shape_is_refused(self):
        with pytest.raises(ValueError, match="direction"):
            mp.op.rotate(TRIANGLE, [0.0, 0.0, 0.0], 1.0)
        with pytest.raises(ValueError, match=r"\(n, 3\)"):
            mp.op.rotate(np.zeros((2, 2)), [0.0, 0.0, 1.0], 1.0)


class TestDihedral:
    def test_trans_is_pi(self):
        assert mp.op.dihedral(
            [1.0, 1.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, -1.0, 0.0]
        ) == pytest.approx(np.pi, abs=1e-12)
