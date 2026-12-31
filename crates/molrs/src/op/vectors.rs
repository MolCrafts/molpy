//! Batched lengths and directions of Cartesian displacement vectors.

use super::{F, rigid, vec3};
use ndarray::{ArrayD, ArrayViewD, IxDyn};

/// Cross products of two arrays of Cartesian vectors.
///
/// The trailing dimension of each array must be 3. The leading
/// dimensions broadcast from the right, with singleton axes repeated.
///
/// # Errors
/// Invalid shape, nonfinite component, or unrepresentable result.
///
/// ```
/// use ndarray::array;
/// let a = array![1., 0., 0.];
/// let b = array![[0., 1., 0.], [0., 0., 2.]];
/// let n = molrs::op::cross_products(a.view().into_dyn(), b.view().into_dyn())?;
/// assert_eq!(n[[0, 2]], 1.);
/// assert_eq!(n[[1, 1]], -2.);
/// # Ok::<(), &'static str>(())
/// ```
pub fn cross_products(
    left: ArrayViewD<'_, F>,
    right: ArrayViewD<'_, F>,
) -> Result<ArrayD<F>, &'static str> {
    let invalid = "expected broadcastable vectors of shape (..., 3)";
    let mut shape = vec![1; left.ndim().max(right.ndim())];
    for input in [&left, &right] {
        if input.shape().last() != Some(&3) {
            return Err(invalid);
        }
        for (out, &n) in shape.iter_mut().rev().zip(input.shape().iter().rev()) {
            if *out == 1 {
                *out = n;
            } else if n != 1 && n != *out {
                return Err(invalid);
            }
        }
        if !input.iter().all(|x| x.is_finite()) {
            return Err("nonfinite vector component");
        }
    }
    let count = shape
        .iter()
        .try_fold(1_usize, |n, &m| n.checked_mul(m))
        .ok_or(invalid)?;
    let mut product = Vec::new();
    product
        .try_reserve_exact(count)
        .map_err(|_| "cross product result is too large")?;
    let a = left.broadcast(IxDyn(&shape)).ok_or(invalid)?;
    let b = right.broadcast(IxDyn(&shape)).ok_or(invalid)?;
    for (u, v) in a.rows().into_iter().zip(b.rows()) {
        let normal = vec3::cross([u[0], u[1], u[2]], [v[0], v[1], v[2]]);
        if !normal.iter().all(|x| x.is_finite()) {
            return Err("nonfinite cross product");
        }
        product.extend(normal);
    }
    ArrayD::from_shape_vec(IxDyn(&shape), product).map_err(|_| invalid)
}

/// Lengths of vectors of shape `(..., 3)` in input order.
///
/// The result has the leading shape `(...,)`, including a scalar array
/// for a single vector. A zero vector has length zero.
///
/// # Errors
///
/// Missing Cartesian axis, non-finite component or unrepresentable length.
pub fn vector_lengths(vectors: ArrayViewD<'_, F>) -> Result<ArrayD<F>, &'static str> {
    let Some((&3, shape)) = vectors.shape().split_last() else {
        return Err("expected vectors of shape (..., 3)");
    };
    let mut lengths = Vec::with_capacity(vectors.len() / 3);
    for row in vectors.rows() {
        let v = [row[0], row[1], row[2]];
        let squared = vec3::dot(v, v);
        let length = if squared.is_normal() {
            squared.sqrt()
        } else {
            v[0].hypot(v[1]).hypot(v[2])
        };
        if !length.is_finite() {
            return Err("expected finite vector lengths");
        }
        lengths.push(length);
    }
    ArrayD::from_shape_vec(IxDyn(shape), lengths).map_err(|_| "invalid vector dimensions")
}

/// Normalize vectors of shape `(..., 3)`, also returning their original lengths.
///
/// Each length must exceed `min_length` in the unit of the input.
/// Use [`vec3::MIN_DIRECTION_LENGTH`] for ordinary molecular coordinates.
///
/// # Errors
///
/// The errors of [`vector_lengths`], a negative or non-finite threshold,
/// or any vector at or below the threshold.
///
/// ```
/// let v = ndarray::array![[3., 4., 0.], [0., 0., -2.]];
/// let (u, d) = molrs::op::normalize_vectors(v.view().into_dyn(), 1e-6)?;
/// assert_eq!(u[[1, 2]], -1.);
/// assert_eq!(d[[0]], 5.);
/// # Ok::<(), &'static str>(())
/// ```
pub fn normalize_vectors(
    vectors: ArrayViewD<'_, F>,
    min_length: F,
) -> Result<(ArrayD<F>, ArrayD<F>), &'static str> {
    if !min_length.is_finite() || min_length < 0. {
        return Err("expected a nonnegative finite minimum length");
    }
    let lengths = vector_lengths(vectors.view())?;
    let mut units = Vec::with_capacity(vectors.len());
    for (row, &length) in vectors.rows().into_iter().zip(&lengths) {
        if length <= min_length {
            return Err("vector length must exceed the minimum length");
        }
        let v = [row[0], row[1], row[2]];
        let u = if length.is_normal() {
            v.map(|x| x / length)
        } else {
            // The rounded length of a subnormal vector can lose almost
            // all precision. Scale its components before normalizing.
            rigid::direction(v).ok_or("invalid direction")?
        };
        units.extend(u);
    }
    let units = ArrayD::from_shape_vec(vectors.raw_dim(), units)
        .map_err(|_| "invalid direction dimensions")?;
    Ok((units, lengths))
}

/// Net force and torque about the origin for each set of atoms.
///
/// Both inputs have shape `(..., atoms, 3)`. Positions are unwrapped
/// lever arms relative to the requested origin. The two outputs have
/// shape `(..., 3)` and retain the order of the leading axes.
///
/// # Errors
///
/// The arrays disagree in shape, an atom set is empty, or an input or
/// result is nonfinite.
///
/// ```
/// let r = ndarray::array![[2., 0., 0.]];
/// let f = ndarray::array![[0., 3., 0.]];
/// let (force, torque) = molrs::op::force_resultants(r.view().into_dyn(), f.view().into_dyn())?;
/// assert_eq!(force[[1]], 3.);
/// assert_eq!(torque[[2]], 6.);
/// # Ok::<(), &'static str>(())
/// ```
pub fn force_resultants(
    positions: ArrayViewD<'_, F>,
    forces: ArrayViewD<'_, F>,
) -> Result<(ArrayD<F>, ArrayD<F>), &'static str> {
    let [leading @ .., atoms, 3] = positions.shape() else {
        return Err("expected positions of shape (..., atoms, 3)");
    };
    if *atoms == 0 || positions.shape() != forces.shape() {
        return Err("expected matching positions and forces for at least one atom");
    }
    let shape = [leading, &[3]].concat();
    let mut force = ArrayD::<F>::zeros(IxDyn(&shape));
    let mut torque = ArrayD::<F>::zeros(IxDyn(&shape));
    let mut pairs = positions.rows().into_iter().zip(forces.rows());
    for (mut total, mut moment) in force.rows_mut().into_iter().zip(torque.rows_mut()) {
        for (r, f) in pairs.by_ref().take(*atoms) {
            let tau = vec3::cross([r[0], r[1], r[2]], [f[0], f[1], f[2]]);
            for k in 0..3 {
                total[k] += f[k];
                moment[k] += tau[k];
            }
        }
        if !total.iter().chain(moment.iter()).all(|v| v.is_finite()) {
            return Err("nonfinite force or torque");
        }
    }
    Ok((force, torque))
}

/// Right-handed local frames from pairs of outward bond vectors.
///
/// Input shape `(..., 2, 3)` gives `(..., 3, 3)` with x, y, z along the
/// rows. The z axis follows the first direction, or the normalized sum of
/// the unit directions in bisector mode. The second direction has positive
/// x projection in either case. The y axis is z × x.
///
/// # Errors
///
/// Nonfinite or invalid input, a bond length at or below `min_length`,
/// or a bisector sum or transverse projection at or below `min_direction`.
///
/// ```
/// let bonds = ndarray::array![[0., 0., 1.], [2., 0., 0.]];
/// let axes = molrs::op::bond_frames(bonds.view().into_dyn(), false, 1e-6, 1e-6)?;
/// assert_eq!(axes[[1, 1]], 1.);
/// # Ok::<(), &'static str>(())
/// ```
pub fn bond_frames(
    vectors: ArrayViewD<'_, F>,
    bisector: bool,
    min_length: F,
    min_direction: F,
) -> Result<ArrayD<F>, &'static str> {
    use vec3::{add, cross, norm};
    let [leading @ .., 2, 3] = vectors.shape() else {
        return Err("expected bond pairs of shape (..., 2, 3)");
    };
    if !min_direction.is_finite() || !(0. ..1.).contains(&min_direction) {
        return Err("expected a minimum direction length in [0, 1)");
    }
    let direction = |v| {
        let length = norm(v);
        if length <= min_direction {
            return Err("degenerate bond frame");
        }
        Ok(v.map(|x| x / length))
    };
    let (unit, _) = normalize_vectors(vectors.view(), min_length)?;
    let mut frames = Vec::with_capacity(unit.len() / 6 * 9);
    for &[ax, ay, az, bx, by, bz] in unit
        .as_slice()
        .ok_or("invalid vector layout")?
        .as_chunks::<6>()
        .0
    {
        let (a, b) = ([ax, ay, az], [bx, by, bz]);
        let z = if bisector { direction(add(a, b))? } else { a };
        // The norm of z × b is the transverse projection length.
        // A second cross product avoids cancellation along z for a
        // nearly collinear pair.
        let normal = direction(cross(z, b))?;
        let x = direction(cross(normal, z))?;
        // The first normal can have a small longitudinal rounding error
        // amplified by division by a tiny sine. Restore perpendicularity.
        let y = direction(cross(z, x))?;
        frames.extend(x);
        frames.extend(y);
        frames.extend(z);
    }
    ArrayD::from_shape_vec(IxDyn(&[leading, &[3, 3]].concat()), frames)
        .map_err(|_| "invalid bond frame dimensions")
}

/// Oriented area vector and centroid of three unit bond endpoints.
///
/// For outward vectors of shape `(..., 3, 3)`, both outputs have shape
/// `(..., 3)`. With unit directions a, b, c the outputs are
/// (a − b) × (c − b) and (a + b + c) / 3. The first has magnitude twice
/// the triangle's area and is zero for a collapsed triangle. With `paired`,
/// return a × (b − c) and (b + c) / 2 instead.
///
/// # Errors
///
/// Invalid triad shape or any error of [`normalize_vectors`].
///
/// ```
/// let bonds = ndarray::array![[1., 0., 0.], [0., 1., 0.], [0., 2., 0.]];
/// let (area, mean) = molrs::op::pyramidal_geometry(bonds.view().into_dyn(), false, 1e-6)?;
/// assert_eq!(area[[0]], 0.);
/// assert_eq!(mean[[1]], 2. / 3.);
/// # Ok::<(), &'static str>(())
/// ```
pub fn pyramidal_geometry(
    vectors: ArrayViewD<'_, F>,
    paired: bool,
    min_length: F,
) -> Result<(ArrayD<F>, ArrayD<F>), &'static str> {
    use vec3::{add, cross, scale, sub};
    let [.., 3, 3] = vectors.shape() else {
        return Err("expected three bond vectors of shape (..., 3, 3)");
    };
    let (unit, _) = normalize_vectors(vectors.view(), min_length)?;
    let mut axes = Vec::with_capacity(unit.len() / 3);
    let mut means = Vec::with_capacity(unit.len() / 3);
    for xyz in unit
        .as_slice()
        .ok_or("invalid vector layout")?
        .as_chunks::<9>()
        .0
    {
        let [a, b, c] = std::array::from_fn(|i| [xyz[i * 3], xyz[i * 3 + 1], xyz[i * 3 + 2]]);
        if paired {
            axes.extend(cross(a, sub(b, c)));
            means.extend(scale(add(b, c), 0.5));
        } else {
            axes.extend(cross(sub(a, b), sub(c, b)));
            means.extend(scale(add(add(a, b), c), 1. / 3.));
        }
    }
    let rows = &vectors.shape()[..vectors.ndim() - 1];
    Ok((
        ArrayD::from_shape_vec(IxDyn(rows), axes).map_err(|_| "invalid normal dimensions")?,
        ArrayD::from_shape_vec(IxDyn(rows), means).map_err(|_| "invalid centroid dimensions")?,
    ))
}

/// Unit normal and signed height of three bond directions per site.
///
/// The input has shape (..., 3, 3) with three outward bond vectors as rows.
/// For unit directions a, b, c the normal is parallel to (a − b) × (c − b).
/// The height is the projection of their mean onto the normal. With
/// `paired`, use a × (b − c) and the mean of b, c instead. Swapping the
/// last two bonds reverses both signs and preserves the projected vector.
///
/// # Errors
///
/// Wrong shape, non-finite input, or a bond or defining cross product of
/// length at most [`vec3::MIN_DIRECTION_LENGTH`].
pub fn pyramidal_projection(
    vectors: ArrayViewD<'_, F>,
    paired: bool,
) -> Result<(ArrayD<F>, ArrayD<F>), &'static str> {
    let (mut axes, means) = pyramidal_geometry(vectors, paired, vec3::MIN_DIRECTION_LENGTH)?;
    let mut heights = Vec::with_capacity(axes.len() / 3);
    for (mut axis, mean) in axes.rows_mut().into_iter().zip(means.rows()) {
        let n = vec3::normalize([axis[0], axis[1], axis[2]]).ok_or("degenerate bond directions")?;
        heights.push(vec3::dot([mean[0], mean[1], mean[2]], n));
        for k in 0..3 {
            axis[k] = n[k];
        }
    }
    let leading = &means.shape()[..means.ndim() - 1];
    Ok((
        axes,
        ArrayD::from_shape_vec(IxDyn(leading), heights).map_err(|_| "invalid height dimensions")?,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{ArrayD, array, s};

    #[test]
    fn cross_products_broadcast_preserving_the_orientation() {
        let x = array![[[1., 0., 0.]], [[0., 1., 0.]]];
        let y = array![[0., 1., 0.], [0., 0., 1.], [1., 0., 0.]];
        let out = cross_products(x.view().into_dyn(), y.view().into_dyn()).unwrap();
        assert_eq!(out.shape(), &[2, 3, 3]);
        assert_eq!(out[[1, 2, 2]], -1.);
        assert_eq!(out[[0, 1, 1]], -1.);
        assert_eq!(out[[0, 0, 2]], 1.);
        assert!(cross_products(y.view().into_dyn(), y.slice(s![..2, ..]).into_dyn()).is_err());
        let v = array![F::MAX, 0., 0.];
        let w = array![0., 2., 0.];
        assert!(cross_products(v.view().into_dyn(), w.view().into_dyn()).is_err());
    }

    #[test]
    fn almost_parallel_bonds_still_define_perpendicular_axes() {
        let v = array![[3., 5., 7.], [3.00000001, 4.99999999, 7.00000002]];
        let axes = bond_frames(v.view().into_dyn(), false, 0., 1e-11).unwrap();
        let gram = axes.view().into_dimensionality::<ndarray::Ix2>().unwrap();
        let diff = gram.dot(&gram.t()) - ndarray::Array2::<F>::eye(3);
        assert!(diff.iter().all(|v| v.abs() < 1e-14));
    }

    #[test]
    fn triad_orientation_and_zero_area_survive_scaling() {
        let v = array![[1., 0., 0.], [0., 2., 0.], [0., 0., 3.]];
        let (n, m) = pyramidal_geometry(v.view().into_dyn(), false, 0.).unwrap();
        assert_eq!(n, array![-1., -1., -1.].into_dyn());
        let (other, same) =
            pyramidal_geometry(v.slice(s![..;-1, ..]).into_dyn(), false, 0.).unwrap();
        assert_eq!(other, -n);
        assert_eq!(same, m);
        let line = array![[1., 0., 0.], [-1., 0., 0.], [1., 0., 0.]];
        let (area, _) = pyramidal_geometry(line.view().into_dyn(), false, 0.).unwrap();
        assert!(area.iter().all(|&x| x == 0.));
        assert!(pyramidal_projection(line.view().into_dyn(), false).is_err());
    }

    #[test]
    fn local_frame_uses_separate_length_and_angular_thresholds() {
        let v = array![[0., 0., 2.], [3., 0., 4.]];
        assert!(bond_frames(v.view().into_dyn(), false, 1., 0.61).is_err());
        assert!(bond_frames(v.view().into_dyn(), false, 2., 0.59).is_err());
        let axes = bond_frames(v.view().into_dyn(), false, 1., 0.59).unwrap();
        assert_eq!(axes, ndarray::Array2::<F>::eye(3).into_dyn());
        for threshold in [-1., 1., F::NAN] {
            assert!(bond_frames(v.view().into_dyn(), false, 0., threshold).is_err());
        }
    }

    #[test]
    fn translating_the_force_origin_changes_only_the_moment() {
        let r = array![[2., 0., 0.], [0., 1., 0.]];
        let f = array![[0., 1., 0.], [0., 0., 3.]];
        let (net, moment) = force_resultants(r.view().into_dyn(), f.view().into_dyn()).unwrap();
        assert_eq!(net, array![0., 1., 3.].into_dyn());
        assert_eq!(moment, array![3., 0., 2.].into_dyn());
        let moved = &r - &array![1., 0., 0.];
        let (same, shifted) =
            force_resultants(moved.view().into_dyn(), f.view().into_dyn()).unwrap();
        assert_eq!(same, net);
        assert_eq!(shifted, array![3., 3., 1.].into_dyn());
    }

    #[test]
    fn resultants_reject_missing_and_overflowing_rows() {
        let r = array![[2., 0., 0.]];
        let f = array![[0., F::MAX, 0.]];
        assert!(force_resultants(r.view().into_dyn(), f.view().into_dyn()).is_err());
        let mut x = ArrayD::ones(vec![2, 1, 1, 3]);
        let (net, _) = force_resultants(x.view(), x.view()).unwrap();
        assert_eq!(net.shape(), [2, 1, 3]);
        x[[1, 0, 0, 2]] = F::NAN;
        assert!(force_resultants(x.view(), x.view()).is_err());
        let empty = ArrayD::zeros(vec![1, 0, 3]);
        assert!(force_resultants(empty.view(), empty.view()).is_err());
    }

    #[test]
    fn planar_star_and_pair_height_are_length_independent() {
        let bonds = array![[2., 0., 0.], [0., 3., 4.], [0., -6., 8.]];
        let (n, h) = pyramidal_projection(bonds.view().into_dyn(), true).unwrap();
        assert_eq!(n, array![0., 0., 1.].into_dyn());
        assert_eq!(h[[]], 0.8);
        let planar = array![[1., 0., 0.], [-1., 1., 0.], [-1., -1., 0.]];
        let (_, h) = pyramidal_projection(planar.view().into_dyn(), false).unwrap();
        assert_eq!(h[[]], 0.);
        let bad = ArrayD::ones(vec![2, 3, 3]);
        assert!(pyramidal_projection(bad.view(), false).is_err());
    }

    #[test]
    fn directions_and_lengths_keep_the_order_of_the_view() {
        let v = array![
            [[3., 4., 0.], [0., 0., -2.]],
            [[0., 7., 0.], [0., -5., 12.]]
        ];
        let view = v.slice(s![..;-1, .., ..;-1]).into_dyn();
        let (u, d) = normalize_vectors(view, 1e-6).unwrap();
        assert_eq!(d, array![[7., 13.], [5., 2.]].into_dyn());
        assert_eq!(u[[0, 1, 0]], 12. / 13.);
        assert_eq!(u[[1, 1, 0]], -1.);
        assert_eq!(u[[1, 0, 2]], 0.6);
    }

    #[test]
    fn extreme_scales_have_finite_directions() {
        for scale in [F::from_bits(1), 1e-250, 1e250] {
            let v = array![scale, -scale, 0.];
            let (u, d) = normalize_vectors(v.view().into_dyn(), 0.).unwrap();
            assert!(d[[]] > 0.);
            assert!((u[[0]] - 0.5_f64.sqrt()).abs() < 1e-15);
            assert_eq!(u[[0]], -u[[1]]);
        }
    }

    #[test]
    fn no_direction_for_a_missing_or_short_axis() {
        let v = array![[1., 2., 3.], [0., 0., 0.]];
        assert_eq!(vector_lengths(v.view().into_dyn()).unwrap()[[1]], 0.);
        assert!(normalize_vectors(v.view().into_dyn(), 0.).is_err());
        let v = array![0., 1e-7, 0.];
        for threshold in [-1., F::NAN, F::INFINITY, 1e-7, 1e-6] {
            assert!(normalize_vectors(v.view().into_dyn(), threshold).is_err());
        }
        for shape in [&[][..], &[0, 2], &[3, 1]] {
            assert!(vector_lengths(ArrayD::zeros(shape).view()).is_err());
        }
        for x in [F::INFINITY, F::NAN, F::MAX] {
            assert!(vector_lengths(array![x, x, 0.].view().into_dyn()).is_err());
        }
        let empty = ArrayD::zeros(&[2, 0, 3][..]);
        let (u, d) = normalize_vectors(empty.view(), 1e-6).unwrap();
        assert_eq!(u.shape(), [2, 0, 3]);
        assert_eq!(d.shape(), [2, 0]);
    }
}
