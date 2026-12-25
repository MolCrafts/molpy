//! Rigid motions `p' = R p + t` and the quaternion kernels.

use crate::op::vec3::{add, cross, dot, norm, normalize, perpendicular, scale, sub, unit_or_zero};
use crate::op::{F, Mat3, Quat, Vec3};

/// A rigid motion `p' = R p + t`: rotate by `rotation`, then translate by
/// `translation`.
///
/// [`Rigid`] is a plain value; the operations on it are free functions
/// (the functional style scoped to `molrs::op`). Rotations are proper
/// orthogonal [`Mat3`]s: `Rᵀ R = I` and `det R = +1`, so lengths and angles
/// are kept and no mirror image is made.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rigid {
    /// Proper rotation `R` (orthogonal, `det = +1`), row-major.
    pub rotation: Mat3,
    /// Translation `t`, applied after the rotation, in the length unit of the
    /// points it moves (Å throughout molrs).
    pub translation: Vec3,
}

impl Rigid {
    /// The motion that moves nothing: `R = I`, `t = 0`.
    pub const IDENTITY: Rigid = Rigid {
        rotation: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        translation: [0.0, 0.0, 0.0],
    };

    /// Apply this rigid motion to each point, in input order.
    ///
    /// The batched transform uses fused multiply-adds in x, y, z order
    /// and adds the translation last for reproducible Cartesian records.
    ///
    /// # Errors
    ///
    /// Rejects reflections, non-orthogonal rotations (tolerance 1e-10 on
    /// row inner products and determinant), non-finite shifts or coordinates.
    pub fn transform_points(&self, points: &[Vec3]) -> Result<Vec<Vec3>, &'static str> {
        let r = &self.rotation;
        let tol = 1e-10;
        if !r.iter().flatten().all(|x| x.is_finite())
            || (crate::op::det3(r) - 1.).abs() > tol
            || (0..3).any(|i| {
                (0..=i).any(|j| {
                    let expected = if i == j { 1. } else { 0. };
                    (dot(r[i], r[j]) - expected).abs() > tol
                })
            })
        {
            return Err("expected a finite proper rotation");
        }
        if !self.translation.iter().all(|x| x.is_finite()) {
            return Err("translation must be finite");
        }
        points
            .iter()
            .map(|&[x, y, z]| {
                let q: Vec3 = std::array::from_fn(|i| {
                    let [a, b, c] = r[i];
                    c.mul_add(z, b.mul_add(y, a * x)) + self.translation[i]
                });
                if q.iter().all(|x| x.is_finite()) {
                    Ok(q)
                } else {
                    Err("transformed coordinates must be finite")
                }
            })
            .collect()
    }
}

/// `m · v`.
#[inline]
fn mat_vec(m: &Mat3, v: Vec3) -> Vec3 {
    [dot(m[0], v), dot(m[1], v), dot(m[2], v)]
}

/// The image `R p + t` of one point.
#[inline]
pub fn transform_point(rigid: &Rigid, point: Vec3) -> Vec3 {
    add(mat_vec(&rigid.rotation, point), rigid.translation)
}

/// Reflect points across the plane through `origin` perpendicular to `normal`.
///
/// The normal can have any finite, nonzero length. Its sign does not change
/// the reflection. Coordinates stay in input order. Reflection reverses
/// handedness while preserving distances within the reflected set.
///
/// ```
/// use molrs::op::reflect_points;
/// let points = [[2., 4., 1.], [-1., 3., 2.]];
/// let image = reflect_points(&points, [0., 2., 0.], [0., 3., 0.]).unwrap();
/// assert_eq!(image, [[2., 2., 1.], [-1., 3., 2.]]);
/// ```
///
/// # Errors
///
/// Rejects a zero or non-finite normal, a non-finite origin or coordinates,
/// and reflections with a non-finite projection or result.
pub fn reflect_points(
    points: &[Vec3],
    normal: Vec3,
    origin: Vec3,
) -> Result<Vec<Vec3>, &'static str> {
    let n = direction(normal).ok_or("plane normal must be finite and nonzero")?;
    if !origin.iter().all(|v| v.is_finite()) {
        return Err("plane origin must be finite");
    }
    points
        .iter()
        .map(|&p| {
            let height = dot(sub(p, origin), n);
            let image: Vec3 = std::array::from_fn(|i| (-2. * n[i]).mul_add(height, p[i]));
            if image.iter().all(|x| x.is_finite()) {
                Ok(image)
            } else {
                Err("reflection requires finite coordinates and result")
            }
        })
        .collect()
}

// Directions carry no length scale. Squaring small or large components
// can erase a direction or overflow. Rescale only outside the normal range
// so the common path keeps its rounding and costs one square root.
pub(crate) fn direction<const N: usize>(v: [F; N]) -> Option<[F; N]> {
    let squared: F = v.iter().map(|x| x * x).sum();
    if squared.is_normal() {
        let length = squared.sqrt();
        return Some(v.map(|x| x / length));
    }
    let max = v.iter().map(|x| x.abs()).fold(0.0, F::max);
    if max == 0.0 || !max.is_finite() || squared.is_nan() {
        return None;
    }
    let scaled = v.map(|x| x / max);
    let length = scaled.iter().map(|x| x * x).sum::<F>().sqrt();
    Some(scaled.map(|x| x / length))
}

/// The rotation by `angle` radians (right-handed) about `axis`, by Rodrigues'
/// formula `R = cos θ I + sin θ [k]ₓ + (1 − cos θ) k kᵀ` with `θ = angle`,
/// `k` the unit axis and `[k]ₓ` the cross-product matrix of `k`
/// (`[k]ₓ v = k × v`).
///
/// Any finite nonzero axis is accepted regardless of its length. Returns
/// `None` for a zero axis or a non-finite component or angle.
pub fn axis_angle(axis: Vec3, angle: F) -> Option<Mat3> {
    if !angle.is_finite() {
        return None;
    }
    let k = direction(axis)?;
    let (s, c) = angle.sin_cos();
    let t = 1.0 - c;
    Some([
        [
            c + t * k[0] * k[0],
            t * k[0] * k[1] - s * k[2],
            t * k[0] * k[2] + s * k[1],
        ],
        [
            t * k[1] * k[0] + s * k[2],
            c + t * k[1] * k[1],
            t * k[1] * k[2] - s * k[0],
        ],
        [
            t * k[2] * k[0] - s * k[1],
            t * k[2] * k[1] + s * k[0],
            c + t * k[2] * k[2],
        ],
    ])
}

/// Proper rotation whose axis is the direction of `vector` and whose
/// right-handed angle is its length in radians. The zero vector represents
/// the identity. Returns `None` if the angle is not finite.
pub fn rotvec_to_matrix(vector: Vec3) -> Option<Mat3> {
    if vector == [0.; 3] {
        return Some(Rigid::IDENTITY.rotation);
    }
    let [x, y, z] = vector;
    axis_angle(vector, x.hypot(y).hypot(z))
}

/// The motion that rotates by `rotation` about the fixed point `center`:
/// `t = c − R c`, so `center` maps to itself.
pub fn rotation_about(rotation: Mat3, center: Vec3) -> Rigid {
    let rc = mat_vec(&rotation, center);
    Rigid {
        rotation,
        translation: [center[0] - rc[0], center[1] - rc[1], center[2] - rc[2]],
    }
}

/// The rotation, as a unit axis and an angle in radians, that turns `from`
/// onto `to`.
///
/// The angle is in `[0, π]`. Antiparallel directions (cross product shorter
/// than 1e-8 after normalisation) give a half turn about a perpendicular
/// ([`perpendicular`]). `None` when the two already point the same way (cross
/// product at most 1e-15) or either one is not a direction ([`normalize`]).
pub fn alignment_axis_angle(from: Vec3, to: Vec3) -> Option<(Vec3, F)> {
    let (a, b) = (normalize(from)?, normalize(to)?);
    let axis = cross(a, b);
    let cross_norm = norm(axis);
    let cos = dot(a, b).clamp(-1.0, 1.0);
    // Near-antiparallel: `axis` is too short to carry a reliable direction, so
    // turn half a revolution about any perpendicular instead.
    if cos < 0.0 && cross_norm < 1e-8 {
        return Some((perpendicular(a)?, std::f64::consts::PI));
    }
    (cross_norm > 1e-15).then(|| {
        (
            [
                axis[0] / cross_norm,
                axis[1] / cross_norm,
                axis[2] / cross_norm,
            ],
            cross_norm.atan2(cos),
        )
    })
}

/// The unit axis and the angle in `[0, π]` (radians) of the proper rotation
/// `rotation`: the inverse of [`axis_angle`], so
/// `axis_angle(a, θ) == Some(rotation)` for the returned `(a, θ)`.
///
/// The angle is `atan2(sin θ, cos θ)` with `cos θ = (tr R − 1)/2` and
/// `2 sin θ a = (R₂₁ − R₁₂, R₀₂ − R₂₀, R₁₀ − R₀₁)`. Past a quarter turn that
/// antisymmetric part shrinks to nothing as θ → π, so the axis is read from
/// the symmetric part instead, `R + Rᵀ = 2 cos θ I + 2 (1 − cos θ) a aᵀ`, and
/// oriented along the antisymmetric part; at exactly π either orientation is
/// the same rotation. `None` for a rotation whose antisymmetric part is
/// exactly zero with a positive cosine — the identity, which turns about no
/// axis — and for a non-finite entry. `rotation` must be a proper rotation;
/// any other matrix gives an axis and angle of no meaning.
pub fn rotation_axis_angle(rotation: Mat3) -> Option<(Vec3, F)> {
    let r = rotation;
    if r.iter().flatten().any(|v| !v.is_finite()) {
        return None;
    }
    let w = [r[2][1] - r[1][2], r[0][2] - r[2][0], r[1][0] - r[0][1]];
    let cos = ((r[0][0] + r[1][1] + r[2][2] - 1.0) / 2.0).clamp(-1.0, 1.0);
    let angle = (norm(w) / 2.0).atan2(cos);
    if cos >= 0.0 {
        return normalize(w).map(|axis| (axis, angle));
    }
    // a_i² = (R_ii − cos θ) / (1 − cos θ); start from the largest component.
    let squares: [F; 3] = std::array::from_fn(|i| ((r[i][i] - cos) / (1.0 - cos)).max(0.0));
    let i = (0..3).fold(
        0,
        |best, k| if squares[k] > squares[best] { k } else { best },
    );
    let ai = squares[i].sqrt();
    let axis: Vec3 = std::array::from_fn(|j| {
        if j == i {
            ai
        } else {
            (r[i][j] + r[j][i]) / (2.0 * (1.0 - cos) * ai)
        }
    });
    let axis = if dot(axis, w) < 0.0 {
        scale(axis, -1.0)
    } else {
        axis
    };
    normalize(axis).map(|axis| (axis, angle))
}

/// The right-handed orthonormal frame whose first axis is `primary` and
/// whose second lies in the plane of `primary` and `secondary`, as the
/// columns `[e₁ e₂ e₃]` of a proper rotation: `e₁ = p̂`,
/// `e₂ = normalize(s − (s·e₁) e₁)` (Gram–Schmidt), `e₃ = e₁ × e₂`.
///
/// `R = orthonormal_frame(a, b) · orthonormal_frame(a′, b′)ᵀ` is the rotation that takes the
/// direction `a′` onto `a` and the plane of `(a′, b′)` onto that of
/// `(a, b)`. `None` when `primary` is not a direction ([`normalize`]) or
/// `secondary` has no component across it.
pub fn orthonormal_frame(primary: Vec3, secondary: Vec3) -> Option<Mat3> {
    let e1 = normalize(primary)?;
    let e2 = normalize(sub(secondary, scale(e1, dot(secondary, e1))))?;
    let e3 = cross(e1, e2);
    Some([
        [e1[0], e2[0], e3[0]],
        [e1[1], e2[1], e3[1]],
        [e1[2], e2[2], e3[2]],
    ])
}

/// All radial frames of points relative to an origin, in input order.
/// Each longest vector defines a z axis. Each longest projection onto its
/// normal plane defines an x axis. Include both signs of y, right-handed
/// first, with axes as columns. For a line use the projection of the
/// least aligned Cartesian axis, breaking ties in x, y, z order.
///
/// Lengths within `atol + rtol * maximum` of a maximum tie. A maximum
/// at or below `atol` has no direction. `atol` is in the coordinate unit.
///
/// # Errors
///
/// Non-finite vectors or lengths, no radial direction, an unresolved
/// transverse direction, a negative or non-finite absolute tolerance,
/// or a relative tolerance outside [0, 1).
pub fn radial_frames(points: &[Vec3], atol: F, rtol: F) -> Result<Vec<Mat3>, &'static str> {
    if !atol.is_finite() || atol < 0. || !(0.0..1.).contains(&rtol) {
        return Err("invalid radial frame tolerance");
    }
    let longest = |vectors: &[Vec3]| -> Result<Vec<Vec3>, &'static str> {
        let mut peak: F = 0.;
        for &v in vectors {
            let r = norm(v);
            if !r.is_finite() {
                return Err("expected finite radial lengths");
            }
            peak = peak.max(r);
        }
        let mut axes = Vec::new();
        if peak > atol {
            for &v in vectors {
                let r = norm(v);
                if r > 0. && peak - r <= atol + rtol * peak {
                    axes.push(v.map(|x| x / r));
                }
            }
        }
        Ok(axes)
    };
    let mut frames = Vec::new();
    for z in longest(points)? {
        let projected: Vec<_> = points
            .iter()
            .map(|&p| sub(p, scale(z, dot(p, z))))
            .collect();
        let transverse = longest(&projected)?;
        let mut pair = |y: Vec3| {
            let x = cross(y, z);
            for sign in [1., -1.] {
                frames.push(std::array::from_fn(|i| [x[i], sign * y[i], z[i]]));
            }
        };
        if transverse.is_empty() {
            pair(perpendicular(z).ok_or("invalid radial axis")?);
        } else {
            for x in transverse {
                pair(direction(cross(z, x)).ok_or("unresolved transverse axis")?);
            }
        }
    }
    if frames.is_empty() {
        return Err("reference geometry has no axis");
    }
    Ok(frames)
}

/// The motion `outer ∘ inner`: apply `inner`, then `outer`.
///
/// `R = R_o R_i`, `t = R_o t_i + t_o`, so `transform_point(compose_rigid(o, i), p)` equals
/// `transform_point(o, transform_point(i, p))` to rounding.
pub fn compose_rigid(outer: &Rigid, inner: &Rigid) -> Rigid {
    let mut rotation = [[0.0; 3]; 3];
    for (row, out) in rotation.iter_mut().enumerate() {
        for (col, cell) in out.iter_mut().enumerate() {
            *cell = (0..3)
                .map(|k| outer.rotation[row][k] * inner.rotation[k][col])
                .sum();
        }
    }
    Rigid {
        rotation,
        translation: transform_point(outer, inner.translation),
    }
}

/// Natural-extension reference frame (NeRF): the point `d` that sits at
/// distance `bond` from `c`, makes the angle `angle` at `c` with `b`
/// (`∠b–c–d`), and the dihedral `torsion` about `b → c` with `a`
/// (`a–b–c–d`). Angles in radians, `bond` in the length unit of the points.
///
/// The exact inverse of [`angle`](crate::op::vec3::angle) and
/// [`dihedral`](crate::op::vec3::dihedral): for the returned `d`,
/// `angle(b, c, d) == angle` and `dihedral(a, b, c, d) == torsion` to
/// rounding. With `b̂c` the unit `b → c`, `n̂` the unit normal of the plane
/// `(a, b, c)` and `m = n̂ × b̂c`, `d = c + b̂c·(−r cos θ) + m·(r sin θ cos φ) +
/// n̂·(r sin θ sin φ)`. Collinear `a, b, c` leave the plane undefined: `n̂`
/// then comes back as zero (see
/// [`unit_or_zero`](crate::op::vec3)), and so does every off-axis component.
///
/// Parsons et al., *J. Comput. Chem.* **26** (2005) 1063.
#[inline(always)]
pub fn place_from_internal_coords(
    a: Vec3,
    b: Vec3,
    c: Vec3,
    bond: F,
    angle: F,
    torsion: F,
) -> Vec3 {
    let ab = sub(b, a);
    let bc = sub(c, b);
    let axis = unit_or_zero(bc);
    let normal = cross(ab, axis);
    let reference = unit_or_zero(ab);
    let cosine = dot(reference, axis);
    // Use the BAT bond-angle sine for well-conditioned frames. Near
    // collinearity, 1 - cos² loses precision, so normalize the cross
    // product directly. Keep the same floor for degenerate arms.
    let n = if cosine.abs() <= std::f64::consts::FRAC_1_SQRT_2
        && norm(normal) >= F::EPSILON.sqrt()
        && norm(bc) >= F::EPSILON.sqrt()
    {
        let sine = (1. - cosine * cosine).sqrt();
        cross(reference, axis).map(|v| v / sine)
    } else {
        unit_or_zero(normal)
    };
    let m = cross(n, axis);
    let (st, ct) = angle.sin_cos();
    let (sp, cp) = torsion.sin_cos();
    // Finish the unit displacement before scaling and translating it.
    std::array::from_fn(|i| c[i] + bond * (m[i] * st * cp + n[i] * st * sp - axis[i] * ct))
}

/// Quaternion conjugate `q* = (w, −x, −y, −z)`.
#[inline]
pub fn quat_conj(q: Quat) -> Quat {
    [q[0], -q[1], -q[2], -q[3]]
}

/// Hamilton product `a ⊗ b` (`i ⊗ j = k`, not commutative).
#[inline]
pub fn quat_mul(a: Quat, b: Quat) -> Quat {
    let (aw, ax, ay, az) = (a[0], a[1], a[2], a[3]);
    let (bw, bx, by, bz) = (b[0], b[1], b[2], b[3]);
    [
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ]
}

/// Euclidean norm `|q|`.
#[inline]
pub fn quat_norm(q: Quat) -> F {
    quat_dot(q, q).sqrt()
}

/// Four-dimensional dot product `a · b`.
#[inline]
pub fn quat_dot(a: Quat, b: Quat) -> F {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
}

/// Rotate `v` by the unit quaternion `q`: `q v q*`.
///
/// Evaluated as `v + w t + q⃗ × t` with `t = 2 q⃗ × v`, which needs no
/// quaternion product. `q` is assumed unit; it is not normalised.
#[inline]
pub fn rotate_by_quat(q: Quat, v: Vec3) -> Vec3 {
    let (w, x, y, z) = (q[0], q[1], q[2], q[3]);
    let tx = 2.0 * (y * v[2] - z * v[1]);
    let ty = 2.0 * (z * v[0] - x * v[2]);
    let tz = 2.0 * (x * v[1] - y * v[0]);
    [
        v[0] + w * tx + (y * tz - z * ty),
        v[1] + w * ty + (z * tx - x * tz),
        v[2] + w * tz + (x * ty - y * tx),
    ]
}

/// The proper rotation matrix of `q`, which is normalised first (so any
/// finite non-zero multiple of a unit quaternion gives the same matrix).
/// A zero or non-finite quaternion gives NaN entries.
pub fn quat_to_matrix(q: Quat) -> Mat3 {
    let Some([w, x, y, z]) = direction(q) else {
        return [[F::NAN; 3]; 3];
    };
    [
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
        ],
        [
            2.0 * (x * y + w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - w * x),
        ],
        [
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            1.0 - 2.0 * (x * x + y * y),
        ],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::op::{F, Mat3, Quat, Vec3};
    use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};

    const TOL: F = 1e-12;

    #[test]
    fn radial_anchors_cover_ties_mirrors_and_linear_axes() {
        let x = [[0., 0., 3.], [1., 1., 0.], [-1., -1., 0.]];
        let frames = radial_frames(&x, 1e-10, 1e-10).unwrap();
        assert_eq!(frames.len(), 4);
        for (i, m) in frames.iter().enumerate() {
            let a = m.map(|r| r[0]);
            let b = m.map(|r| r[1]);
            let z = m.map(|r| r[2]);
            assert_eq!(z, [0., 0., 1.]);
            assert!((dot(cross(a, b), z) - if i % 2 == 0 { 1. } else { -1. }).abs() < 1e-14);
            assert_eq!(a[0].is_sign_positive(), i < 2);
        }
        let line = radial_frames(&x[..1], 0., 0.).unwrap();
        assert_eq!(line.len(), 2);
        assert_eq!(line[0], [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]);
        assert!(radial_frames(&[], 0., 0.).is_err());
        for bad in [F::MAX, F::NAN, F::INFINITY, 0.] {
            assert!(radial_frames(&[[bad; 3]], 1e-10, 1e-10).is_err());
        }
        assert!(radial_frames(&x, 0., -1.).is_err());
        assert!(radial_frames(&x, F::NAN, 0.).is_err());
    }

    #[test]
    fn reflection_is_an_involution_through_an_offset_plane() {
        // Plane x + y = 4. Points in that plane stay fixed.
        let p = [[1., 0., -1.], [2., 2., 9.], [2., 4., 3.]];
        let origin = [1., 3., -5.];
        for k in [1., -1e-250, 1e250] {
            let n = [k, k, 0.];
            let q = reflect_points(&p, n, origin).unwrap();
            assert_vec_close(q[0], [4., 3., -1.]);
            assert_vec_close(q[1], p[1]);
            assert_vec_close(q[2], [0., 2., 3.]);
            let back = reflect_points(&q, n, origin).unwrap();
            for (a, b) in back.into_iter().zip(p) {
                assert_vec_close(a, b);
            }
        }
    }

    #[test]
    fn reflection_rejects_undefined_planes_and_invalid_coordinates() {
        let x = [1., 0., 0.];
        for bad in [0., F::NAN, F::INFINITY] {
            assert!(reflect_points(&[], [bad, 0., 0.], x).is_err());
        }
        assert!(reflect_points(&[], x, [F::NAN; 3]).is_err());
        assert!(reflect_points(&[[0., 0., F::NAN]], x, x).is_err());
        assert!(reflect_points(&[[0.; 3]], x, [F::MAX; 3]).is_err());
        assert_eq!(
            reflect_points(&[[F::MAX, 0., 0.]], x, [0.; 3]).unwrap()[0],
            [-F::MAX, 0., 0.]
        );
    }

    #[test]
    fn point_rows_use_fused_products_before_the_final_translation() {
        let motion = Rigid {
            rotation: [[0.6, -0.8, 0.], [0.8, 0.6, 0.], [0., 0., 1.]],
            translation: [0., 0., 0.5],
        };
        // Binary64 stores 4 * 0.6 - 3 * 0.8 exactly one epsilon below zero.
        // Rounding both products before adding would double that residual.
        let q = motion.transform_points(&[[4., 3., 0.]]).unwrap();
        assert_eq!(q[0], [-F::EPSILON, 5., 0.5]);
        assert!(motion.transform_points(&[[F::NAN, 0., 0.]]).is_err());
        let bad = Rigid {
            translation: [F::INFINITY; 3],
            ..motion
        };
        assert!(bad.transform_points(&[]).is_err());
    }

    /// Quarter turn about +z: x̂ → ŷ, ŷ → −x̂.
    const RZ90: Mat3 = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];

    fn assert_vec_close(got: Vec3, want: Vec3) {
        for d in 0..3 {
            assert!(
                (got[d] - want[d]).abs() < TOL,
                "component {d}: expected {want:?}, got {got:?}"
            );
        }
    }

    #[test]
    fn rotation_axis_angle_inverts_axis_angle_over_the_whole_half_turn() {
        let axis = normalize([1.0, -2.0, 0.5]).unwrap();
        for angle in [1e-6, 0.3, FRAC_PI_2, 2.0, 3.0, PI - 1e-9, PI] {
            let r = axis_angle(axis, angle).unwrap();
            let (got_axis, got_angle) = rotation_axis_angle(r).unwrap();
            assert!((got_angle - angle).abs() < 1e-9, "{angle}: {got_angle}");
            assert_mat_close(axis_angle(got_axis, got_angle).unwrap(), r);
        }
    }

    #[test]
    fn rotation_axis_angle_reads_a_quarter_turn_about_z() {
        let (axis, angle) = rotation_axis_angle(RZ90).unwrap();
        assert_vec_close(axis, [0.0, 0.0, 1.0]);
        assert!((angle - FRAC_PI_2).abs() < TOL);
    }

    #[test]
    fn rotation_axis_angle_has_no_axis_for_the_identity_or_nan() {
        let identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        assert_eq!(rotation_axis_angle(identity), None);
        let mut broken = RZ90;
        broken[1][1] = F::NAN;
        assert_eq!(rotation_axis_angle(broken), None);
    }

    fn assert_quat_close(got: Quat, want: Quat) {
        for d in 0..4 {
            assert!(
                (got[d] - want[d]).abs() < TOL,
                "component {d}: expected {want:?}, got {got:?}"
            );
        }
    }

    fn assert_mat_close(got: Mat3, want: Mat3) {
        for r in 0..3 {
            for c in 0..3 {
                assert!(
                    (got[r][c] - want[r][c]).abs() < TOL,
                    "entry [{r}][{c}]: expected {want:?}, got {got:?}"
                );
            }
        }
    }

    // ---------- Rigid / apply ----------

    #[test]
    fn identity_leaves_points_unchanged() {
        assert_eq!(
            transform_point(&Rigid::IDENTITY, [1.5, -2.0, 3.0]),
            [1.5, -2.0, 3.0]
        );
    }

    #[test]
    fn apply_rotates_then_translates() {
        let rigid = Rigid {
            rotation: RZ90,
            translation: [1.0, 2.0, 3.0],
        };
        // R x̂ + t = ŷ + (1,2,3)
        assert_vec_close(transform_point(&rigid, [1.0, 0.0, 0.0]), [1.0, 3.0, 3.0]);
    }

    // ---------- axis_angle ----------

    #[test]
    fn axis_angle_quarter_turn_about_z_maps_x_to_y() {
        let r = axis_angle([0.0, 0.0, 1.0], FRAC_PI_2).expect("ẑ is a direction");
        assert_vec_close(mat_vec(&r, [1.0, 0.0, 0.0]), [0.0, 1.0, 0.0]);
        assert_mat_close(r, RZ90);
    }

    #[test]
    fn axis_angle_normalizes_a_non_unit_axis() {
        let r = axis_angle([0.0, 0.0, 5.0], FRAC_PI_2).expect("5ẑ is a direction");
        assert_mat_close(r, RZ90);
    }

    #[test]
    fn axis_angle_refuses_zero_axis() {
        assert_eq!(axis_angle([0.0, 0.0, 0.0], FRAC_PI_2), None);
    }

    // ---------- about ----------

    #[test]
    fn about_keeps_its_center_fixed() {
        let c = [1.0, 2.0, 3.0];
        let rigid = rotation_about(RZ90, c);
        assert_vec_close(transform_point(&rigid, c), c);
        // A point one unit along x̂ from the centre ends one unit along ŷ.
        assert_vec_close(transform_point(&rigid, [2.0, 2.0, 3.0]), [1.0, 3.0, 3.0]);
    }

    // ---------- quaternion kernels ----------

    // ---------- alignment ----------

    #[test]
    fn alignment_of_perpendicular_directions_is_a_quarter_turn() {
        let (axis, angle) =
            alignment_axis_angle([1.0, 0.0, 0.0], [0.0, 2.0, 0.0]).expect("distinct");
        assert_vec_close(axis, [0.0, 0.0, 1.0]);
        assert!((angle - FRAC_PI_2).abs() < TOL, "angle = {angle}");
    }

    #[test]
    fn alignment_of_antiparallel_directions_is_a_half_turn_about_a_perpendicular() {
        let (axis, angle) =
            alignment_axis_angle([1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]).expect("antiparallel");
        assert!((angle - PI).abs() < TOL, "angle = {angle}");
        assert!(axis[0].abs() < TOL, "axis {axis:?} not ⟂ x̂");
        let len = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
        assert!((len - 1.0).abs() < TOL, "|axis| = {len}");
    }

    #[test]
    fn alignment_of_parallel_directions_is_none() {
        assert_eq!(alignment_axis_angle([0.0, 1.0, 0.0], [0.0, 3.0, 0.0]), None);
    }

    #[test]
    fn alignment_refuses_a_zero_direction() {
        assert_eq!(alignment_axis_angle([0.0, 0.0, 0.0], [0.0, 1.0, 0.0]), None);
    }

    // ---------- frame ----------

    #[test]
    fn frame_takes_the_primary_axis_and_the_secondary_plane() {
        // primary +y, secondary (1, 1, 0): e1 = ŷ, e2 = x̂, e3 = ŷ × x̂ = −ẑ.
        let f = orthonormal_frame([0.0, 2.0, 0.0], [1.0, 1.0, 0.0]).expect("a frame");
        assert_eq!(f, [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]]);
    }

    #[test]
    fn frame_refuses_a_secondary_along_the_primary() {
        assert_eq!(orthonormal_frame([1.0, 0.0, 0.0], [-3.0, 0.0, 0.0]), None);
        assert_eq!(orthonormal_frame([0.0, 0.0, 0.0], [1.0, 0.0, 0.0]), None);
    }

    // ---------- compose ----------

    #[test]
    fn compose_applies_inner_then_outer() {
        // inner: quarter turn about z then +x; outer: shift +z.
        let inner = Rigid {
            rotation: RZ90,
            translation: [1.0, 0.0, 0.0],
        };
        let outer = Rigid {
            rotation: Rigid::IDENTITY.rotation,
            translation: [0.0, 0.0, 2.0],
        };
        // (1, 0, 0) -> RZ90 -> (0, 1, 0) -> +x -> (1, 1, 0) -> +z -> (1, 1, 2).
        let p = [1.0, 0.0, 0.0];
        assert_vec_close(
            transform_point(&compose_rigid(&outer, &inner), p),
            [1.0, 1.0, 2.0],
        );
        assert_vec_close(
            transform_point(&compose_rigid(&outer, &inner), p),
            transform_point(&outer, transform_point(&inner, p)),
        );
    }

    #[test]
    fn quat_conj_negates_the_vector_part() {
        assert_eq!(quat_conj([1.0, 2.0, 3.0, 4.0]), [1.0, -2.0, -3.0, -4.0]);
    }

    #[test]
    fn quat_mul_i_times_j_is_k() {
        let i = [0.0, 1.0, 0.0, 0.0];
        let j = [0.0, 0.0, 1.0, 0.0];
        assert_quat_close(quat_mul(i, j), [0.0, 0.0, 0.0, 1.0]);
        // Hamilton, not commutative: j ⊗ i = −k.
        assert_quat_close(quat_mul(j, i), [0.0, 0.0, 0.0, -1.0]);
    }

    #[test]
    fn quat_mul_conjugate_times_q_is_squared_norm() {
        // |q|² = 1 + 4 + 9 + 16 = 30.
        let q = [1.0, 2.0, 3.0, 4.0];
        assert_quat_close(quat_mul(quat_conj(q), q), [30.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn quat_norm_of_known_quaternion() {
        assert!((quat_norm([1.0, 2.0, 3.0, 4.0]) - 30.0_f64.sqrt()).abs() < TOL);
    }

    #[test]
    fn quat_dot_of_known_quaternions() {
        // 5 + 12 + 21 + 32 = 70
        assert_eq!(quat_dot([1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]), 70.0);
    }

    #[test]
    fn rotate_by_quat_quarter_turn_about_z_maps_x_to_y() {
        let q = [FRAC_PI_4.cos(), 0.0, 0.0, FRAC_PI_4.sin()];
        assert_vec_close(rotate_by_quat(q, [1.0, 0.0, 0.0]), [0.0, 1.0, 0.0]);
    }

    #[test]
    fn rotate_by_conjugate_quat_inverts_the_rotation() {
        let q = [FRAC_PI_4.cos(), 0.0, 0.0, FRAC_PI_4.sin()];
        let v = [0.3, -1.2, 2.5];
        let back = rotate_by_quat(quat_conj(q), rotate_by_quat(q, v));
        assert_vec_close(back, v);
    }

    #[test]
    fn quat_to_matrix_half_turn_about_y() {
        let r = quat_to_matrix([0.0, 0.0, 1.0, 0.0]);
        assert_mat_close(r, [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]]);
    }

    #[test]
    fn rotation_vector_length_is_the_angle() {
        assert_eq!(rotvec_to_matrix([0.; 3]), Some(Rigid::IDENTITY.rotation));
        assert_mat_close(rotvec_to_matrix([0., 0., FRAC_PI_2]).unwrap(), RZ90);
        assert_mat_close(
            rotvec_to_matrix([1., -2., -2.]).unwrap(),
            axis_angle([1., -2., -2.], 3.).unwrap(),
        );
        assert!(rotvec_to_matrix([F::NAN, 0., 0.]).is_none());
        assert!(rotvec_to_matrix([F::MAX, F::MAX, 0.]).is_none());
    }

    #[test]
    fn rotation_is_independent_of_extreme_finite_scales() {
        for t in [F::from_bits(1), 1e-200, -1e200, -F::MAX] {
            assert_mat_close(quat_to_matrix([t, 0., 0., t]), RZ90);
            assert_mat_close(
                axis_angle([0., 0., t], FRAC_PI_2.copysign(t)).unwrap(),
                RZ90,
            );
        }
    }

    #[test]
    fn invalid_quaternions_and_axes_have_no_rotation() {
        for t in [0., F::INFINITY, F::NAN] {
            assert!(
                quat_to_matrix([t, 0., 0., 0.])
                    .iter()
                    .flatten()
                    .all(|x| x.is_nan())
            );
            assert!(axis_angle([0., t, 0.], 1.).is_none());
        }
    }

    #[test]
    fn axis_angle_rejects_nonfinite_angle() {
        for angle in [F::NAN, F::INFINITY] {
            assert!(axis_angle([0., 1., 0.], angle).is_none());
        }
    }

    #[test]
    fn quat_to_matrix_normalizes_its_input() {
        // (2, 0, 0, 0) is the identity rotation once normalised.
        let r = quat_to_matrix([2.0, 0.0, 0.0, 0.0]);
        assert_mat_close(r, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
    }

    #[test]
    fn nerf_translates_the_complete_displacement() {
        // The axial and transverse terms each contribute -2.75 along x.
        // Their sum rounds to -6 at this origin, separately they give -4.
        let x = -2_f64.powi(53);
        let a = [x - 4., 0., 0.];
        let b = [x - 2., -2., 0.];
        let c = [x, 0., 0.];
        let d = place_from_internal_coords(a, b, c, 5.5, FRAC_PI_4, 0.);
        assert_eq!(d[0] - x, -6.);
    }

    #[test]
    fn nerf_translates_the_complete_displacement_with_short_plane_height() {
        // The arm exceeds the floor, but its transverse component does not.
        let floor = F::EPSILON.sqrt();
        let a = [-0.75 * floor, 0.8 * floor, 0.];
        let d = place_from_internal_coords(a, [0.; 3], [1., 0., 0.], 1., FRAC_PI_2, 0.);
        assert!((d[1] - 0.8).abs() < TOL);
    }

    #[test]
    fn nerf_inverts_angle_and_dihedral() {
        use crate::op::vec3::{angle, dihedral};
        let (a, b, c) = ([0.3, -1.1, 0.2], [0.0, 0.0, 0.0], [1.5, 0.1, -0.2]);
        for &(r, theta, phi) in &[(1.09, 1.91, 0.4), (1.53, 2.1, -2.9), (0.96, 1.2, PI)] {
            let d = place_from_internal_coords(a, b, c, r, theta, phi);
            assert!((norm(sub(d, c)) - r).abs() < 1e-12);
            assert!((angle(b, c, d) - theta).abs() < 1e-12);
            let got = dihedral(a, b, c, d);
            let wrapped = (got - phi + PI).rem_euclid(2.0 * PI) - PI;
            assert!(wrapped.abs() < 1e-12, "torsion {phi} came back {got}");
        }
    }
}
