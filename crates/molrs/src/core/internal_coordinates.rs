//! Internal coordinates measured on indexed paths, with one minimum image
//! per arm. The atom table stays in the caller's order.

use super::{Mic, MolRsError, SimBox};
use crate::op::vec3::{
    MIN_DIRECTION_LENGTH, add, cross, dihedral, dot, norm, normalize, scale, sub,
};
use crate::op::{F, Vec3};
use ndarray::{Array2, ArrayD, ArrayView2, ArrayViewD, Axis, Ix3};

pub(crate) fn position_frames(
    xyz: ArrayViewD<'_, F>,
) -> Result<ndarray::ArrayView3<'_, F>, MolRsError> {
    let source = if xyz.ndim() == 2 {
        xyz.insert_axis(Axis(0))
    } else {
        xyz
    };
    let error = || {
        MolRsError::validation(
            "expected positions of shape (atoms, 3) or (frames, atoms, 3) with at least one frame",
        )
    };
    let positions = source.into_dimensionality::<Ix3>().map_err(|_| error())?;
    if positions.dim().2 != 3 || positions.dim().0 == 0 {
        return Err(error());
    }
    Ok(positions)
}

fn measure<const N: usize>(
    xyz: ArrayViewD<'_, F>,
    paths: &[[usize; N]],
    kind: &str,
    mut value: impl FnMut([Vec3; N]) -> Option<F>,
) -> Result<ArrayD<F>, MolRsError> {
    let single = xyz.ndim() == 2;
    let positions = position_frames(xyz)?;
    let (frames, n, _) = positions.dim();
    for (index, path) in paths.iter().enumerate() {
        for (j, &row) in path.iter().enumerate() {
            if row >= n || path[..j].contains(&row) {
                return Err(MolRsError::validation(format!(
                    "invalid or repeated atom row {row} in {kind} {index}"
                )));
            }
        }
    }
    let mut result = Array2::zeros((frames, paths.len()));
    for (i, frame) in positions.outer_iter().enumerate() {
        if !frame.iter().all(|v| v.is_finite()) {
            return Err(MolRsError::validation(format!(
                "nonfinite positions in frame {i}"
            )));
        }
        for (j, path) in paths.iter().enumerate() {
            let points = path.map(|row| [frame[[row, 0]], frame[[row, 1]], frame[[row, 2]]]);
            result[[i, j]] = value(points).filter(|x| x.is_finite()).ok_or_else(|| {
                MolRsError::validation(format!("undefined {kind} {j} in frame {i}"))
            })?;
        }
    }
    Ok(if single {
        result.index_axis_move(Axis(0), 0).into_dyn()
    } else {
        result.into_dyn()
    })
}

/// The local Jacobian is sparse. Store derivatives only for atoms on the
/// indexed path, in that path's order, sharing all validation with measure.
fn gradients<const N: usize>(
    xyz: ArrayViewD<'_, F>,
    paths: &[[usize; N]],
    kind: &str,
    value: impl Fn([Vec3; N]) -> Option<(F, [Vec3; N])>,
) -> Result<(ArrayD<F>, ArrayD<F>), MolRsError> {
    let mut rows = Vec::new();
    let values = measure(xyz, paths, kind, |points| {
        let (v, grad) = value(points)?;
        if !grad.iter().flatten().all(|x| x.is_finite()) {
            return None;
        }
        rows.extend(grad);
        Some(v)
    })?;
    let mut shape = values.shape().to_vec();
    shape.extend([N, 3]);
    let derivative = ArrayD::from_shape_vec(ndarray::IxDyn(&shape), rows.into_flattened())
        .map_err(|_| MolRsError::validation("invalid gradient dimensions"))?;
    Ok((values, derivative))
}

fn direction(v: Vec3) -> Option<(Vec3, F)> {
    let r = norm(v);
    (r.is_finite() && r > MIN_DIRECTION_LENGTH).then(|| (v.map(|x| x / r), r))
}

fn arms(mic: &Mic, [a, b, c]: [Vec3; 3]) -> Option<(Vec3, Vec3)> {
    Some((
        normalize(mic.apply(sub(a, b)))?,
        normalize(mic.apply(sub(c, b)))?,
    ))
}

impl SimBox {
    /// Shortest and longest minimum-image distance among distinct atom rows.
    ///
    /// A single structure gives a pair of bounds. An array of shape
    /// `(frames, atoms, 3)` gives one row of bounds per frame. Coincident
    /// sites at different rows have distance zero. Each unordered pair is
    /// visited once, without allocating a distance matrix.
    ///
    /// # Errors
    /// Invalid coordinates, fewer than two atoms or a nonfinite distance.
    ///
    /// ```
    /// use molrs::core::{Cell, SimBox};
    /// let cell = SimBox::new(Cell::Undefined, [0.; 3], [false; 3]).unwrap();
    /// let xyz = ndarray::array![[0., 0., 0.], [3., 0., 0.], [3., 4., 0.]];
    /// let bounds = cell.pair_distance_bounds(xyz.view().into_dyn()).unwrap();
    /// assert_eq!(bounds.as_slice().unwrap(), &[3., 5.]);
    /// ```
    pub fn pair_distance_bounds(
        &self,
        positions: ArrayViewD<'_, F>,
    ) -> Result<ArrayD<F>, MolRsError> {
        let single = positions.ndim() == 2;
        let positions = position_frames(positions)?;
        let (frames, n, _) = positions.dim();
        if n < 2 {
            return Err(MolRsError::validation(
                "pair distances require at least two atoms",
            ));
        }
        let mic = self.mic();
        let mut out = Array2::zeros((frames, 2));
        for (frame, x) in positions.outer_iter().enumerate() {
            let point = |i: usize| [x[[i, 0]], x[[i, 1]], x[[i, 2]]];
            let (mut low, mut high) = (F::INFINITY, 0.0_f64);
            for i in 0..n - 1 {
                let a = point(i);
                for j in i + 1..n {
                    let d = norm(mic.apply(sub(point(j), a)));
                    if !d.is_finite() {
                        return Err(MolRsError::validation(format!(
                            "nonfinite distance between rows {i} and {j} in frame {frame}"
                        )));
                    }
                    low = low.min(d);
                    high = high.max(d);
                }
            }
            out[[frame, 0]] = low;
            out[[frame, 1]] = high;
        }
        Ok(if single {
            out.index_axis_move(Axis(0), 0).into_dyn()
        } else {
            out.into_dyn()
        })
    }

    /// Measure distances for zero-based atom pairs. Each distance uses the
    /// minimum image along the periodic axes. Positions of shape `(N, 3)` or
    /// `(frames, N, 3)` give output of shape `(pairs,)` or `(frames, pairs)`.
    ///
    /// # Examples
    ///
    /// ```
    /// use molrs::core::{Cell,SimBox};
    /// let cell=SimBox::new(Cell::Lengths([10.;3]),[0.;3],[true;3]).unwrap();
    /// let x=ndarray::array![[9.5,0.,0.],[0.5,0.,0.],[0.5,1.,0.]];
    /// let d=cell.bond_lengths(x.view().into_dyn(),&[[0,1]]).unwrap();
    /// assert!((d[[0]]-1.).abs()<1e-12);
    /// let theta=cell.bond_angles(x.view().into_dyn(),&[[0,1,2]]).unwrap();
    /// assert_eq!(theta[[0]],std::f64::consts::FRAC_PI_2);
    /// ```
    ///
    /// # Errors
    /// Rejects malformed or nonfinite coordinates, out-of-range atom rows,
    /// repeated rows within a pair or nonfinite results.
    pub fn bond_lengths(
        &self,
        positions: ArrayViewD<'_, F>,
        pairs: &[[usize; 2]],
    ) -> Result<ArrayD<F>, MolRsError> {
        let mic = self.mic();
        measure(positions, pairs, "bond", |[a, b]| {
            Some(norm(mic.apply(sub(b, a))))
        })
    }

    /// Shortest and longest bond of each molecule in a packed atom table.
    ///
    /// Each row of `sizes` gives the number of consecutive atoms and bonds
    /// of one molecule. Both endpoints in `pairs` are zero-based offsets
    /// within that molecule. Each distance uses its own minimum image.
    /// The result has shape `(molecules, 2)`, with the minimum first.
    ///
    /// # Errors
    /// Rejects malformed, nonfinite or unused rows, missing atoms or bonds,
    /// self-bonds, and endpoints outside the current molecule.
    ///
    /// ```
    /// use molrs::core::{Cell, SimBox};
    /// use ndarray::array;
    /// let cell = SimBox::new(Cell::Undefined, [0.; 3], [false; 3]).unwrap();
    /// let x = array![[0., 0., 0.], [0., 3., 4.], [2., 0., 0.], [0., 0., 0.]];
    /// let pairs = array![[0, 1], [0, 1]];
    /// let sizes = array![[2, 1], [2, 1]];
    /// let bounds = cell.bond_length_bounds(x.view(), pairs.view(), sizes.view()).unwrap();
    /// assert_eq!(bounds, array![[5., 5.], [2., 2.]]);
    /// ```
    pub fn bond_length_bounds(
        &self,
        positions: ArrayView2<'_, F>,
        pairs: ArrayView2<'_, i64>,
        sizes: ArrayView2<'_, i64>,
    ) -> Result<Array2<F>, MolRsError> {
        if positions.ncols() != 3 || pairs.ncols() != 2 || sizes.ncols() != 2 {
            return Err(MolRsError::validation(
                "expected positions (N, 3), pairs (B, 2) and sizes (M, 2)",
            ));
        }
        if !positions.iter().all(|v| v.is_finite()) {
            return Err(MolRsError::validation("nonfinite positions"));
        }
        let mic = self.mic();
        let mut result = Array2::zeros((sizes.nrows(), 2));
        let (mut start, mut edge) = (0, 0);
        for (i, size) in sizes.outer_iter().enumerate() {
            let invalid = || MolRsError::validation(format!("invalid or truncated molecule {i}"));
            let atoms = usize::try_from(size[0]).map_err(|_| invalid())?;
            let bonds = usize::try_from(size[1]).map_err(|_| invalid())?;
            if atoms == 0
                || bonds == 0
                || atoms > positions.nrows() - start
                || bonds > pairs.nrows() - edge
            {
                return Err(invalid());
            }
            let point = |row: usize| std::array::from_fn(|k| positions[[start + row, k]]);
            let (mut lo, mut hi) = (F::INFINITY, 0_f64);
            for j in edge..edge + bonds {
                let endpoint = |k| usize::try_from(pairs[[j, k]]).ok().filter(|&v| v < atoms);
                let (Some(a), Some(b)) = (endpoint(0), endpoint(1)) else {
                    return Err(MolRsError::validation(format!(
                        "nonlocal bond {} in molecule {i}",
                        j - edge
                    )));
                };
                let length = norm(mic.apply(sub(point(b), point(a))));
                if a == b || !length.is_finite() {
                    return Err(MolRsError::validation(format!(
                        "invalid bond {} in molecule {i}",
                        j - edge
                    )));
                }
                lo = lo.min(length);
                hi = hi.max(length);
            }
            result[[i, 0]] = lo;
            result[[i, 1]] = hi;
            start += atoms;
            edge += bonds;
        }
        if start != positions.nrows() || edge != pairs.nrows() {
            return Err(MolRsError::validation("unused atom or bond rows"));
        }
        Ok(result)
    }

    /// Bond lengths and their derivatives with respect to both positions.
    ///
    /// Values have the shape of [`Self::bond_lengths`]. The second array
    /// appends axes `(2, 3)` for the two atoms of each path and their
    /// Cartesian components. Derivatives hold the chosen minimum image fixed.
    ///
    /// # Errors
    /// Invalid paths or positions, or a bond at or below the minimum
    /// direction length.
    pub fn bond_length_gradients(
        &self,
        positions: ArrayViewD<'_, F>,
        pairs: &[[usize; 2]],
    ) -> Result<(ArrayD<F>, ArrayD<F>), MolRsError> {
        let mic = self.mic();
        gradients(positions, pairs, "bond gradient", |[a, b]| {
            let (unit, r) = direction(mic.apply(sub(a, b)))?;
            Some((r, [unit, scale(unit, -1.)]))
        })
    }

    /// Angles in radians in `[0, π]` for triples `[a, vertex, c]`.
    /// Each arm uses its own minimum image. Input and result shapes follow
    /// [`Self::bond_lengths`] with one value per triple.
    ///
    /// # Errors
    /// Rejects invalid inputs as in [`Self::bond_lengths`] and zero-length
    /// arms without a defined direction.
    pub fn bond_angles(
        &self,
        positions: ArrayViewD<'_, F>,
        triples: &[[usize; 3]],
    ) -> Result<ArrayD<F>, MolRsError> {
        let mic = self.mic();
        measure(positions, triples, "angle", |path| {
            let (u, v) = arms(&mic, path)?;
            Some(norm(cross(u, v)).atan2(dot(u, v)))
        })
    }

    /// Sine and cosine of each angle, in the shape of [`Self::bond_angles`].
    ///
    /// The cross product of the two unit arms resolves tiny deviations
    /// from a straight line even when their dot product rounds to −1.
    ///
    /// # Errors
    /// The errors of [`Self::bond_angles`].
    ///
    /// ```
    /// use molrs::core::{Cell, SimBox};
    /// let cell = SimBox::new(Cell::Undefined, [0.; 3], [false; 3]).unwrap();
    /// let x = ndarray::array![[-1.,0.,0.], [0.,0.,0.], [1.,0.,0.]];
    /// let (s, c) = cell.bond_angle_components(x.view().into_dyn(), &[[0,1,2]]).unwrap();
    /// assert_eq!((s[[0]], c[[0]]), (0., -1.));
    /// ```
    pub fn bond_angle_components(
        &self,
        positions: ArrayViewD<'_, F>,
        triples: &[[usize; 3]],
    ) -> Result<(ArrayD<F>, ArrayD<F>), MolRsError> {
        let mic = self.mic();
        let mut cosines = Vec::new();
        let sines = measure(positions, triples, "angle", |path| {
            let (u, v) = arms(&mic, path)?;
            cosines.push(dot(u, v).clamp(-1., 1.));
            Some(norm(cross(u, v)).min(1.))
        })?;
        let cosines = ArrayD::from_shape_vec(sines.raw_dim(), cosines)
            .map_err(|_| MolRsError::validation("invalid angle dimensions"))?;
        Ok((sines, cosines))
    }

    /// Bond angles in radians and local Cartesian derivatives in path order.
    ///
    /// Each arm uses its own minimum image. The derivative shape appends
    /// `(3, 3)` to the shape of [`Self::bond_angles`]. When `linear_zero` is
    /// set, a straight bend (negative cosine and sine at most 1e-12)
    /// returns π and a zero row. This convention is useful only if the
    /// corresponding energy slope vanishes at π.
    ///
    /// # Errors
    /// The errors of [`Self::bond_angles`], a collapsed bend (positive
    /// cosine and sine at most 1e-10), or a straight bend when `linear_zero`
    /// is false.
    pub fn bond_angle_gradients(
        &self,
        positions: ArrayViewD<'_, F>,
        triples: &[[usize; 3]],
        linear_zero: bool,
    ) -> Result<(ArrayD<F>, ArrayD<F>), MolRsError> {
        let mic = self.mic();
        gradients(positions, triples, "angle gradient", |[a, b, c]| {
            let (u, r) = direction(mic.apply(sub(a, b)))?;
            let (v, s) = direction(mic.apply(sub(c, b)))?;
            let plane = cross(u, v);
            let sin = norm(plane);
            let cos = dot(u, v);
            if sin <= 1e-10 && cos >= 0. {
                return None;
            }
            if sin <= 1e-12 {
                return linear_zero.then_some((std::f64::consts::PI, [[0.; 3]; 3]));
            }
            // Avoid subtracting nearly equal vectors close to a linear bend.
            let n = scale(plane, sin.recip());
            let left = scale(cross(u, n), r.recip());
            let right = scale(cross(n, v), s.recip());
            Some((sin.atan2(cos), [left, scale(add(left, right), -1.), right]))
        })
    }

    /// Signed torsions in radians in `(−π, π]` for zero-based quadruples.
    /// Positive rotation is clockwise looking from the second atom to the
    /// third. Each of the three consecutive displacements uses its own
    /// minimum image. Input and result shapes follow [`Self::bond_lengths`].
    ///
    /// # Errors
    /// Rejects invalid inputs as in [`Self::bond_lengths`] and torsions
    /// having a zero-length arm or an undefined plane.
    pub fn dihedral_angles(
        &self,
        positions: ArrayViewD<'_, F>,
        quadruples: &[[usize; 4]],
    ) -> Result<ArrayD<F>, MolRsError> {
        let mic = self.mic();
        measure(positions, quadruples, "dihedral", |[a, b, c, d]| {
            let (u, v) = arms(&mic, [a, b, c])?;
            let w = normalize(mic.apply(sub(d, c)))?;
            normalize(cross(u, v))?;
            normalize(cross(v, w))?;
            Some(dihedral(u, [0.; 3], v, add(v, w)))
        })
    }

    /// Cosines of signed dihedrals and their local Cartesian derivatives.
    ///
    /// The projection onto the plane perpendicular to the central bond
    /// avoids dividing by the sine of the torsion at cis and trans.
    /// The second array appends axes `(4, 3)` to the value shape. Each
    /// displacement uses a fixed minimum image as in [`Self::dihedral_angles`].
    ///
    /// # Errors
    /// Malformed or nonfinite paths, or a central bond or projected
    /// terminal arm at or below the minimum direction length.
    ///
    /// ```
    /// use molrs::core::{Cell, SimBox};
    /// let space = SimBox::new(Cell::Undefined, [0.; 3], [false; 3]).unwrap();
    /// let x = ndarray::array![[0.,1.,0.],[0.,0.,0.],[1.,0.,0.],[1.,0.,1.]];
    /// let (c, grad) = space.dihedral_cosine_gradients(x.view().into_dyn(), &[[0,1,2,3]]).unwrap();
    /// assert_eq!(c[[0]], 0.);
    /// assert_eq!(grad[[0,0,2]], 1.);
    /// ```
    pub fn dihedral_cosine_gradients(
        &self,
        positions: ArrayViewD<'_, F>,
        quadruples: &[[usize; 4]],
    ) -> Result<(ArrayD<F>, ArrayD<F>), MolRsError> {
        let mic = self.mic();
        gradients(
            positions,
            quadruples,
            "dihedral cosine gradient",
            |[a, b, c, d]| {
                let (axis, length) = direction(mic.apply(sub(c, b)))?;
                let left = mic.apply(sub(a, b));
                let right = mic.apply(sub(d, c));
                let l = dot(left, axis);
                let r = dot(right, axis);
                let (u, s) = direction(sub(left, scale(axis, l)))?;
                let (v, t) = direction(sub(right, scale(axis, r)))?;
                let cosine = dot(u, v).clamp(-1., 1.);
                let dl = scale(sub(v, scale(u, cosine)), s.recip());
                let dr = scale(sub(u, scale(v, cosine)), t.recip());
                let db = scale(add(scale(dl, l), scale(dr, r)), -length.recip());
                Some((cosine, [dl, scale(add(dl, db), -1.), sub(db, dr), dr]))
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::Cell;
    use ndarray::array;
    use std::f64::consts::{FRAC_PI_2, PI};

    #[test]
    fn extrema_skip_self_pairs_but_keep_coincident_rows_and_images() {
        let cell = SimBox::new(Cell::Lengths([8.; 3]), [0.; 3], [true, false, true]).unwrap();
        let mut x = array![
            [[0., 0., 0.], [7., 0., 0.], [7., 7., 0.]],
            [[1., 0., 0.], [9., 0., 0.], [5., 0., 0.]]
        ];
        let result = cell.pair_distance_bounds(x.view().into_dyn()).unwrap();
        assert_eq!(result, array![[1., 50.0_f64.sqrt()], [0., 4.]].into_dyn());
        let one = x.index_axis(Axis(0), 1);
        let d = cell.pair_distance_bounds(one.into_dyn()).unwrap();
        assert_eq!(d, array![0., 4.].into_dyn());
        assert!(
            cell.pair_distance_bounds(x.slice(ndarray::s![.., ..1, ..]).into_dyn())
                .is_err()
        );
        x[[1, 2, 2]] = F::NAN;
        assert!(cell.pair_distance_bounds(x.view().into_dyn()).is_err());
    }

    #[test]
    fn packed_extrema_reject_out_of_range_rows_and_unused_atoms() {
        let cell = SimBox::new(Cell::Lengths([10.; 3]), [0.; 3], [true; 3]).unwrap();
        let x = array![
            [0., 0., 0.],
            [9., 0., 0.],
            [2., 0., 0.],
            [0., 1., 0.],
            [0., 1., 0.]
        ];
        let p = array![[0, 1], [1, 2], [0, 1]];
        let sizes = array![[3, 2], [2, 1]];
        let bounds = cell
            .bond_length_bounds(x.view(), p.view(), sizes.view())
            .unwrap();
        assert!((bounds[[0, 0]] - 1.).abs() < 1e-14);
        assert!((bounds[[0, 1]] - 3.).abs() < 1e-14);
        assert_eq!(bounds[[1, 0]], 0.);
        for bad in [
            array![[2, 2], [3, 1]],
            array![[3, 2], [2, 0]],
            array![[3, 2], [-1, 1]],
        ] {
            assert!(
                cell.bond_length_bounds(x.view(), p.view(), bad.view())
                    .is_err()
            );
        }
        let extra = array![[3, 2]];
        assert!(
            cell.bond_length_bounds(x.view(), p.slice(ndarray::s![..2, ..]), extra.view())
                .is_err()
        );
    }

    #[test]
    fn sine_preserves_a_tiny_bend_on_either_side_of_the_vertex() {
        let cell = SimBox::new(Cell::Undefined, [0.; 3], [false; 3]).unwrap();
        let x = array![
            [1., 0., 0.],
            [0., 0., 0.],
            [-1., 1e-14, 0.],
            [1., -1e-14, 0.]
        ];
        let (s, c) = cell
            .bond_angle_components(x.view().into_dyn(), &[[0, 1, 2], [0, 1, 3]])
            .unwrap();
        assert_eq!(s, array![1e-14, 1e-14].into_dyn());
        assert_eq!(c, array![-1., 1.].into_dyn());
    }

    #[test]
    fn local_derivatives_agree_with_cartesian_perturbations() {
        let cell = SimBox::new(Cell::Lengths([10.; 3]), [0.; 3], [true; 3]).unwrap();
        // The middle bond crosses the x face. Neither terminal arm is normal to it.
        let mut x = array![
            [8.8, 1.8, -0.2],
            [9.4, 0., 0.1],
            [0.5, 0.1, 0.],
            [0.9, 1.2, 1.6]
        ];
        let values = |xyz: &Array2<F>| {
            let view = xyz.view().into_dyn();
            [
                cell.bond_lengths(view.clone(), &[[0, 1]]).unwrap()[[0]],
                cell.bond_angles(view.clone(), &[[0, 1, 2]]).unwrap()[[0]],
                cell.dihedral_angles(view, &[[0, 1, 2, 3]]).unwrap()[[0]].cos(),
            ]
        };
        let view = x.view().into_dyn();
        let rows = [
            cell.bond_length_gradients(view.clone(), &[[0, 1]]).unwrap(),
            cell.bond_angle_gradients(view.clone(), &[[0, 1, 2]], false)
                .unwrap(),
            cell.dihedral_cosine_gradients(view, &[[0, 1, 2, 3]])
                .unwrap(),
        ];
        let h = 1e-5;
        for (i, (value, deriv)) in rows.iter().enumerate() {
            assert!((value[[0]] - values(&x)[i]).abs() < 1e-14);
            assert_eq!(deriv.shape(), [1, i + 2, 3]);
            for j in 0..(i + 2) {
                for k in 0..3 {
                    let initial = x[[j, k]];
                    x[[j, k]] = initial + h;
                    let plus = values(&x)[i];
                    x[[j, k]] = initial - h;
                    let minus = values(&x)[i];
                    x[[j, k]] = initial;
                    let numeric = (plus - minus) / (2. * h);
                    assert!((numeric - deriv[[0, j, k]]).abs() < 2e-9, "{i} {j} {k}");
                }
            }
        }
    }

    #[test]
    fn torsion_cosines_are_smooth_at_cis_and_trans() {
        let cell = SimBox::new(Cell::Undefined, [0.; 3], [false; 3]).unwrap();
        let x = array![
            [0., 1., 0.],
            [0., 0., 0.],
            [1., 0., 0.],
            [1., 1., 0.],
            [1., -2., 0.]
        ];
        let paths = [[0, 1, 2, 3], [0, 1, 2, 4]];
        let (c, g) = cell
            .dihedral_cosine_gradients(x.view().into_dyn(), &paths)
            .unwrap();
        assert_eq!(c.as_slice().unwrap(), &[1., -1.]);
        assert!(g.iter().all(|v| *v == 0.));
    }

    #[test]
    fn singular_paths_require_explicit_linear_equilibrium() {
        let cell = SimBox::new(Cell::Undefined, [0.; 3], [false; 3]).unwrap();
        let x = array![[0., 0., 0.], [1., 0., 0.], [2., 0., 0.], [1., 0., 0.]];
        let view = || x.view().into_dyn();
        assert!(cell.bond_length_gradients(view(), &[[1, 3]]).is_err());
        assert!(
            cell.bond_angle_gradients(view(), &[[0, 1, 2]], false)
                .is_err()
        );
        assert!(
            cell.bond_angle_gradients(view(), &[[1, 0, 2]], true)
                .is_err()
        );
        let (theta, g) = cell
            .bond_angle_gradients(view(), &[[0, 1, 2]], true)
            .unwrap();
        assert_eq!(theta[[0]], PI);
        assert!(g.iter().all(|v| *v == 0.));
        assert!(
            cell.dihedral_cosine_gradients(view(), &[[0, 1, 2, 3]])
                .is_err()
        );
    }

    #[test]
    fn pairwise_distances_broadcast_one_static_partner() {
        let cell = SimBox::new(Cell::Lengths([10.; 3]), [0.; 3], [true; 3]).unwrap();
        let a = array![[[9., 0., 0.], [5., 0., 0.]], [[7., 0., 0.], [6., 0., 0.]]];
        let b = array![[0., 0., 0.]];
        let d = cell
            .pairwise_distances_batch(a.view().into_dyn(), b.view().into_dyn())
            .unwrap();
        assert_eq!(d.shape(), [2, 2, 1]);
        for (r, want) in d.iter().zip([1., 5., 3., 4.]) {
            assert!((r - want).abs() < 1e-12);
        }
        let mismatch = ndarray::Array3::zeros((3, 4, 3));
        assert!(
            cell.pairwise_distances_batch(a.view().into_dyn(), mismatch.view().into_dyn())
                .is_err()
        );
    }

    #[test]
    fn paths_follow_bond_images_instead_of_an_endpoint_chord() {
        let cell = SimBox::new(Cell::Lengths([10.; 3]), [0.; 3], [true; 3]).unwrap();
        let x = array![
            [9.5, 0.5, 0.],
            [9.5, 9.5, 0.],
            [0.5, 9.5, 0.],
            [0.5, 9.5, 9.]
        ];
        let xyz = x.view().into_dyn();
        let lengths = cell
            .bond_lengths(xyz.clone(), &[[0, 1], [2, 1], [2, 3]])
            .unwrap();
        for d in lengths {
            assert!((d - 1.).abs() < 1e-12);
        }
        let angles = cell
            .bond_angles(xyz.clone(), &[[0, 1, 2], [1, 2, 3]])
            .unwrap();
        for angle in angles {
            assert!((angle - FRAC_PI_2).abs() < 1e-12);
        }
        let phi = cell
            .dihedral_angles(xyz, &[[0, 1, 2, 3], [3, 2, 1, 0]])
            .unwrap();
        for dihedral in phi {
            assert!((dihedral + FRAC_PI_2).abs() < 1e-12);
        }
    }

    #[test]
    fn skew_and_nonperiodic_directions_use_the_same_mic_as_pair_distances() {
        let cell = SimBox::new(
            Cell::Matrix([[8., 2., 0.], [0., 9., 0.], [0., 0., 7.]]),
            [0.; 3],
            [true, true, false],
        )
        .unwrap();
        let x = array![
            [2., 10., 0.],
            [0., 0., 0.],
            [1., 0., 0.],
            [1., -1., 0.],
            [1., 0., 7.]
        ];
        let xyz = x.view().into_dyn();
        let d = cell.bond_lengths(xyz.clone(), &[[0, 1], [2, 4]]).unwrap();
        assert!((d[[0]] - 1.).abs() < 1e-12);
        assert_eq!(d[[1]], 7.);
        let phi = cell.dihedral_angles(xyz, &[[0, 1, 2, 3]]).unwrap();
        assert_eq!(phi[[0]], PI);
    }

    #[test]
    fn batched_paths_reject_bad_indices_and_undefined_planes() {
        let cell = SimBox::new(Cell::Undefined, [0.; 3], [false; 3]).unwrap();
        let x = array![[[0., 0., 0.], [1., 0., 0.], [2., 0., 0.], [2., 1., 0.]]];
        let xyz = x.view().into_dyn();
        assert_eq!(cell.bond_lengths(xyz.clone(), &[]).unwrap().shape(), [1, 0]);
        assert_eq!(
            cell.bond_angles(xyz.clone(), &[[0, 1, 2]]).unwrap()[[0, 0]],
            PI
        );
        assert!(cell.bond_angles(xyz.clone(), &[[0, 1, 0]]).is_err());
        assert!(cell.bond_lengths(xyz.clone(), &[[0, 4]]).is_err());
        assert!(cell.dihedral_angles(xyz, &[[0, 1, 2, 3]]).is_err());
        let bad = array![[0., 0., F::NAN], [0., 1., 0.]];
        assert!(cell.bond_lengths(bad.view().into_dyn(), &[[0, 1]]).is_err());
    }
}
