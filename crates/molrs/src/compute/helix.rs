//! HELANAL geometry of ordered alpha-carbon trajectories.
use crate::compute::{Compute, ComputeError, ParamValue};
use crate::op::vec3::{add, cross, dot, norm, scale, sub};
use crate::op::{F, Vec3, centroid, eigh_sym_3x3, to_vec3};
use ndarray::{Array2, Array3, ArrayView3};

/// Local four-residue geometry and the principal axis of the local origins.
/// The default tilt reference is +z.
///
/// ```
/// use molrs::compute::{Compute, HelixGeometry, HelixGeometryInput};
/// let points = ndarray::Array3::from_shape_fn((1, 9, 3), |(_, i, j)| {
///     let [x, y] = [[1., 0.], [0., 1.], [-1., 0.], [0., -1.]][i % 4];
///     [x, y, i as f64][j]
/// });
/// let result = HelixGeometry::default().compute(HelixGeometryInput {
///     positions: points.view(), residue_indices: None,
/// }).unwrap();
/// assert_eq!(result.global_tilts[[0, 0]], 180.);
/// ```
#[derive(Debug, Clone, Copy)]
pub struct HelixGeometry {
    ref_axis: Vec3,
}

impl Default for HelixGeometry {
    fn default() -> Self {
        Self {
            ref_axis: [0., 0., 1.],
        }
    }
}

crate::compute::spec::compute_spec! {
    HelixGeometry as "HelixGeometry";
    params |s| {
        ref_axis: FloatList = ParamValue::FloatList(Self::default().ref_axis.to_vec()) => ParamValue::FloatList(s.ref_axis.to_vec());
    }
    inputs { positions: Trajectory; residue_indices: Indices, optional; }
}

/// One whole, unwrapped selection, in sequence order.
#[derive(Clone, Copy)]
pub struct HelixGeometryInput<'a> {
    /// Frames × alpha carbons × 3, in Å.
    pub positions: ArrayView3<'a, F>,
    /// Strictly increasing topology indices. Gaps separate segments.
    pub residue_indices: Option<&'a [usize]>,
}

/// Each frame concatenates retained segments in selection order.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct HelixGeometryResult {
    /// Half-open selection ranges, one row per retained segment.
    pub segments: Array2<usize>,
    /// Half-open ranges of segments shorter than nine residues.
    pub skipped: Array2<usize>,
    /// Frames × Σ(N−2) × 3, in Å.
    pub local_origins: Array3<F>,
    /// Frames × Σ(N−3) × 3, successive bisector cross products normalized or zero.
    pub local_axes: Array3<F>,
    /// Frames × Σ(N−3), in degrees.
    pub local_twists: Array2<F>,
    /// Frames × Σ(N−3), unsigned rise in Å.
    pub local_heights: Array2<F>,
    /// Frames × Σ(N−6), angles in degrees between axes three windows apart.
    pub local_bends: Array2<F>,
    /// Frames × segments × 3, oriented toward the first origin.
    pub global_axes: Array3<F>,
    /// Frames × segments, in degrees from the reference direction.
    pub global_tilts: Array2<F>,
}

impl HelixGeometry {
    /// Configure the finite nonzero reference vector for global tilt.
    pub fn new(ref_axis: &[F]) -> Result<Self, ComputeError> {
        let ref_axis: Vec3 = ref_axis
            .try_into()
            .map_err(|_| ComputeError::DimensionMismatch {
                expected: 3,
                got: ref_axis.len(),
                what: "ref_axis",
            })?;
        if ref_axis == [0.; 3] || !ref_axis.iter().all(|v| v.is_finite()) {
            return Err(ComputeError::OutOfRange {
                field: "ref_axis",
                value: format!("{ref_axis:?}"),
            });
        }
        Ok(Self { ref_axis })
    }
}

/// Leading right singular vector of the centered origin scatter, oriented
/// toward the first origin as in MDAnalysis vector_of_best_fit.
fn fitted_axis(origins: &[Vec3], weights: &[F]) -> Result<Vec3, &'static str> {
    let center = centroid(origins, weights).ok_or("undefined origin centroid")?;
    let mut scatter = [[0.; 3]; 3];
    for &origin in origins {
        let v = sub(origin, center);
        for (column, x) in scatter.iter_mut().zip(v) {
            *column = add(*column, scale(v, x));
        }
    }
    let max = scatter.iter().flatten().copied().fold(0., F::max);
    if max == 0. || !scatter.iter().flatten().all(|x| x.is_finite()) {
        return Err("zero or nonfinite origin scatter");
    }

    // First step of bidiagonalization. Project onto the first column,
    // then reflect the last two coordinates to eliminate the top right
    // entry. This follows the SVD reduction even for nearly axial fits.
    let [a, b, c] = scatter;
    let d = a[0].hypot(a[1]).hypot(a[2]);
    let u = if d == 0. { [0.; 3] } else { a.map(|x| x / d) };
    let (y, z) = (dot(u, b), dot(u, c));
    let (beta, tau, v) = if z == 0. {
        (y, 0., 0.)
    } else {
        let beta = -y.hypot(z).copysign(y);
        let tau = (beta - y) / beta;
        let v = z / (y - beta);
        (beta, tau, v)
    };
    let b = sub(b, scale(u, y)).map(|x| x / max);
    let c = sub(c, scale(u, z)).map(|x| x / max);
    let work = add(b, scale(c, v));
    let p = sub(b, scale(work, tau));
    let q = sub(c, scale(work, tau * v));
    let (d, e) = (d / max, beta / max);
    let gram = [
        [d * d, d * e, 0.],
        [d * e, e * e + dot(p, p), dot(p, q)],
        [0., dot(p, q), dot(q, q)],
    ];
    let (values, axes) = eigh_sym_3x3(&gram);
    if values[0] - values[1] <= 64. * F::EPSILON * values[0] {
        return Err("origins have no unique principal axis");
    }
    // One power iteration recovers components below Jacobi's stopping
    // threshold. Undo the right reflection before choosing the sign.
    let axis = axes.map(|row| row[0]);
    let refined = gram.map(|row| dot(row, axis));
    let [x, y, z] = scale(refined, norm(refined).recip());
    // Apply I − tau [1, v]ᵀ[1, v] with a single rounding at cancellation.
    let work = v.mul_add(z, y);
    let g = [x, (-tau).mul_add(work, y), (-tau * v).mul_add(work, z)];
    let g = scale(g, norm(g).recip());
    let projection = dot(g, sub(origins[0], center));
    let rms = (max / origins.len() as F * values[0].sqrt()).sqrt();
    if !projection.is_finite() || projection.abs() <= 32. * F::EPSILON * rms {
        return Err("first origin does not orient the principal axis");
    }
    Ok(scale(g, projection.signum()))
}

impl Compute for HelixGeometry {
    type Input<'a> = HelixGeometryInput<'a>;
    type Output = HelixGeometryResult;

    fn compute(&self, input: Self::Input<'_>) -> Result<Self::Output, ComputeError> {
        let HelixGeometryInput {
            positions,
            residue_indices,
        } = input;
        let (frames, n, d) = positions.dim();
        if frames == 0 || n == 0 || d != 3 || positions.len() > isize::MAX as usize / size_of::<F>()
        {
            return Err(ComputeError::BadShape {
                expected: "nonempty frames × residues × 3".into(),
                got: format!("{:?}", positions.dim()),
            });
        }
        if let Some(index) = positions.iter().position(|x| !x.is_finite()) {
            return Err(ComputeError::NonFinite {
                where_: "positions",
                index,
            });
        }
        let mut segments = Vec::new();
        let mut skipped = Vec::new();
        let mut start = 0;
        let mut retain = |end: usize| {
            if end - start >= 9 {
                segments.push([start, end]);
            } else {
                skipped.push([start, end]);
            }
            start = end;
        };
        if let Some(ids) = residue_indices {
            if ids.len() != n {
                return Err(ComputeError::DimensionMismatch {
                    expected: n,
                    got: ids.len(),
                    what: "residue_indices",
                });
            }
            for (i, w) in ids.windows(2).enumerate() {
                if w[1] <= w[0] {
                    return Err(ComputeError::OutOfRange {
                        field: "residue_indices",
                        value: format!("expected strictly increasing indices at {i}: {w:?}"),
                    });
                }
                if w[1] - w[0] > 1 {
                    retain(i + 1);
                }
            }
        }
        retain(n);
        let count = segments.len();
        let lengths = segments.iter().map(|[a, b]| b - a);
        let longest = lengths
            .clone()
            .max()
            .ok_or_else(|| ComputeError::BadShape {
                expected: "at least one segment of nine or more residues".into(),
                got: format!("{skipped:?}"),
            })?;
        // Every output fits within the validated trajectory size.
        let total: usize = lengths.sum();
        let windows = total - 3 * count;
        let mut out = HelixGeometryResult {
            segments: Array2::from(segments),
            skipped: Array2::from(skipped),
            local_origins: Array3::zeros((frames, total - 2 * count, 3)),
            local_axes: Array3::zeros((frames, windows, 3)),
            local_twists: Array2::zeros((frames, windows)),
            local_heights: Array2::zeros((frames, windows)),
            local_bends: Array2::zeros((frames, windows - 3 * count)),
            global_axes: Array3::zeros((frames, count, 3)),
            global_tilts: Array2::zeros((frames, count)),
        };
        let weights = vec![1.; longest - 2];
        let max = self.ref_axis.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        let reference = self.ref_axis.map(|x| x / max);
        let origins = out
            .local_origins
            .as_slice_mut()
            .unwrap()
            .as_chunks_mut::<3>()
            .0;
        let axes = out
            .local_axes
            .as_slice_mut()
            .unwrap()
            .as_chunks_mut::<3>()
            .0;
        for (t, frame) in positions.outer_iter().enumerate() {
            let mut offset = 0;
            for (s, range) in out.segments.outer_iter().enumerate() {
                let (start, end) = (range[0], range[1]);
                let invalid = |reason: &str| ComputeError::OutOfRange {
                    field: "positions",
                    value: format!("frame {t}, segment {start}..{end}: {reason}"),
                };
                let len = end - start;
                let first = t * (total - 2 * count) + offset - 2 * s;
                let origins = &mut origins[first..first + len - 2];
                let w = offset - 3 * s;
                let first = t * windows + w;
                let axes = &mut axes[first..first + len - 3];
                let p = |i| to_vec3(frame.row(start + i));
                let mut bond = sub(p(2), p(1));
                let mut b = sub(sub(p(1), p(0)), bond);
                let mut m = norm(b);
                for i in 0..len - 3 {
                    let next = sub(p(i + 3), p(i + 2));
                    let c = sub(bond, next);
                    let k = norm(c);
                    let q = m * k;
                    if q == 0. || !q.is_finite() {
                        return Err(invalid("zero or nonfinite bisector magnitude product"));
                    }
                    let cosine = (dot(b, c) / q).clamp(-1., 1.);
                    out.local_twists[[t, w + i]] = cosine;
                    let normal = cross(b, c);
                    let length = norm(normal);
                    if !length.is_finite() {
                        return Err(invalid("nonfinite local axis"));
                    }
                    let axis = if length == 0. {
                        [0.; 3]
                    } else {
                        normal.map(|x| x / length)
                    };
                    axes[i] = axis;
                    out.local_heights[[t, w + i]] = dot(bond, axis).abs();
                    if i >= 3 {
                        let other = axes[i - 3];
                        let bend_cosine = if axis == [0.; 3] && other == [0.; 3] {
                            1.
                        } else {
                            dot(other, axis).clamp(-1., 1.)
                        };
                        out.local_bends[[t, offset - 6 * s + i - 3]] = bend_cosine;
                    }
                    let radius = q.sqrt() / if cosine == 1. { 2. } else { 2. * (1. - cosine) };
                    origins[i] = sub(p(i + 1), b.map(|x| radius * (x / m)));
                    if i == len - 4 {
                        origins[i + 1] = sub(p(i + 2), c.map(|x| radius * (x / k)));
                    }
                    (bond, b, m) = (next, c, k);
                }
                let g = fitted_axis(origins, &weights[..len - 2]).map_err(invalid)?;
                for (j, component) in g.into_iter().enumerate() {
                    out.global_axes[[t, s, j]] = component;
                }
                out.global_tilts[[t, s]] = (dot(reference, g) / (norm(reference) * norm(g)))
                    .clamp(-1., 1.)
                    .acos()
                    .to_degrees();
                offset += len;
            }
        }
        // Keep acos calls out of the rolling window loop. The output buffers
        // hold cosines until all axes and origins have been computed.
        for angles in [&mut out.local_twists, &mut out.local_bends] {
            angles.mapv_inplace(|cosine| cosine.acos().to_degrees());
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{array, s};

    fn quarter_turn(n: usize) -> Array3<F> {
        Array3::from_shape_fn((1, n, 3), |(_, i, j)| {
            let [x, y] = [[1., 0.], [0., 1.], [-1., 0.], [0., -1.]][i % 4];
            [x, y, 2. * i as F][j]
        })
    }

    #[test]
    fn oriented_axes_follow_sequence_and_reference() {
        let p = quarter_turn(9);
        for reversed in [false, true] {
            let positions = if reversed {
                p.slice(s![..,..;-1,..])
            } else {
                p.view()
            };
            let input = HelixGeometryInput {
                positions,
                residue_indices: None,
            };
            let result = HelixGeometry::default().compute(input).unwrap();
            let sign = if reversed { -1. } else { 1. };
            for i in 0..7 {
                assert_eq!(
                    result.local_origins.slice(s![0, i, ..]),
                    array![0., 0., positions[[0, i + 1, 2]]]
                );
            }
            assert!(
                result
                    .local_axes
                    .index_axis(ndarray::Axis(0), 0)
                    .rows()
                    .into_iter()
                    .all(|a| a == array![0., 0., sign])
            );
            assert!(result.local_twists.iter().all(|&x| x == 90.));
            assert!(result.local_heights.iter().all(|&x| x == 2.));
            assert!(result.local_bends.iter().all(|&x| x == 0.));
            assert_eq!(result.global_axes[[0, 0, 2]], -sign);
            assert_eq!(
                result.global_tilts[[0, 0]],
                if reversed { 0. } else { 180. }
            );
            let tilted = HelixGeometry::new(&[2., 0., 2.])
                .unwrap()
                .compute(input)
                .unwrap();
            assert!((tilted.global_tilts[[0, 0]] - (90. + 45. * sign)).abs() < 1e-12);
        }
    }

    #[test]
    fn nearly_aligned_fit_preserves_small_components() {
        let y = F::EPSILON;
        let origins = [[1., y, 0.], [0.; 3], [-1., -y, 0.]];
        let axis = fitted_axis(&origins, &[1.; 3]).unwrap();
        assert!((axis[1] / y - 1.).abs() < 1e-12);
    }

    #[test]
    fn distorted_end_shares_final_radius() {
        let mut p = quarter_turn(9);
        p[[0, 8, 2]] += 2.;
        let r = HelixGeometry::default()
            .compute(HelixGeometryInput {
                positions: p.view(),
                residue_indices: None,
            })
            .unwrap();
        let radius = 2_f64.powf(0.25);
        assert!((r.local_origins[[0, 5, 0]] - (radius - 1.)).abs() < 1e-12);
        assert!((r.local_origins[[0, 6, 2]] - (14. + radius / 2_f64.sqrt())).abs() < 1e-12);
        assert!((r.local_bends[[0, 2]] - 45.).abs() < 1e-12);
        // Window 2 differs from 5, while its neighbour still points along z.
        assert_eq!(r.local_axes[[0, 3, 2]], 1.);
    }

    #[test]
    fn gaps_skip_short_runs_and_preserve_rigid_motion() {
        let mut p = quarter_turn(27);
        for mut point in p.index_axis_mut(ndarray::Axis(0), 0).rows_mut() {
            let (x, z) = (point[0], point[2]);
            point[0] = z + 10.;
            point[2] = -x;
        }
        let ids: Vec<_> = (0..9).chain(12..20).chain(21..31).collect();
        let r = HelixGeometry::default()
            .compute(HelixGeometryInput {
                positions: p.view(),
                residue_indices: Some(&ids),
            })
            .unwrap();
        assert_eq!(r.segments, array![[0, 9], [17, 27]]);
        assert_eq!(r.skipped, array![[9, 17]]);
        assert_eq!(r.local_origins.dim(), (1, 15, 3));
        assert_eq!(r.local_origins[[0, 7, 0]], 46.);
        assert_eq!(r.global_axes[[0, 1, 0]], -1.);
        assert_eq!(r.global_tilts, array![[90., 90.]]);
    }

    #[test]
    fn parallel_bisectors_and_undefined_fits() {
        let mut p = Array3::from_shape_fn((1, 9, 3), |(_, i, j)| [(i * i) as F, i as F, 0.][j]);
        let run = |p: &Array3<F>| {
            HelixGeometry::default().compute(HelixGeometryInput {
                positions: p.view(),
                residue_indices: None,
            })
        };
        let result = run(&p).unwrap();
        assert_eq!(result.local_origins[[0, 0, 0]], 2.);
        assert_eq!(result.local_twists[[0, 0]], 0.);
        assert_eq!(result.local_bends[[0, 2]], 0.);
        p[[0, 8, 2]] = 1.;
        assert_eq!(run(&p).unwrap().local_bends[[0, 2]], 90.);
        p.fill(0.);
        assert!(run(&p).is_err());
        assert!(fitted_axis(&[[1.; 3]; 4], &[1.; 4]).is_err());
        assert!(
            fitted_axis(
                &[[1., 0., 0.], [-1., 0., 0.], [0., 1., 0.], [0., -1., 0.]],
                &[1.; 4]
            )
            .is_err()
        );
        assert!(fitted_axis(&[[0.; 3], [1., 0., 0.], [-1., 0., 0.]], &[1.; 3]).is_err());
    }
}
