//! Streaming population fluctuations of selected Cartesian coordinates.

use ndarray::{Array1, ArrayView1, ArrayView2};

use super::guards::require_finite;
use crate::compute::{Accumulate, ComputeError, Stream};
use crate::op::vec3::{add, dot, scale, sub};
use crate::op::{DEFAULT_GAP_TOL, F, Rigid, Vec3, horn_fit, to_vec3, transform_point};

/// Root mean square fluctuation about each atom's time mean.
///
/// Push prealigned frames, or supply a reference on the first frame to fit
/// each frame by a proper rotation and translation with equal atom weights.
/// No periodic correction is applied.
///
/// ```
/// use molrs::compute::{Accumulate, Rmsf, RmsfFrame, Stream};
/// let mut acc = Rmsf.accumulator();
/// for x in [1., 5.] {
///     acc.push(RmsfFrame { positions: ndarray::array![[x, 0., 0.]].view(), reference: None })?;
/// }
/// assert_eq!(acc.finish()?.rmsf[0], 2.);
/// # Ok::<(), molrs::compute::ComputeError>(())
/// ```
#[derive(Debug, Clone, Copy, Default)]
pub struct Rmsf;

/// One selected frame, in the same row order throughout the stream.
pub struct RmsfFrame<'a> {
    /// Nonempty N × 3 coordinates.
    pub positions: ArrayView2<'a, F>,
    /// Corresponding rows of the fixed alignment reference, first push only.
    pub reference: Option<ArrayView2<'a, F>>,
}

/// Running means and traces of centred sums of squares, O(N) storage.
#[derive(Debug, Clone, Default)]
pub struct RmsfAccumulator {
    n_frames: usize,
    origin: Vec<Vec3>,
    mean: Vec<Vec3>,
    m2: Vec<F>,
    fit: Option<FitReference>,
}

/// Only the orientation of the fitted frame matters. Adding the same
/// reference centroid to every frame leaves the variance unchanged.
#[derive(Debug, Clone)]
struct FitReference {
    centered: Vec<Vec3>,
    norm_squared: F,
}

impl FitReference {
    fn centroid(points: &[Vec3]) -> Vec3 {
        let sum = points.iter().copied().fold([0.; 3], add);
        sum.map(|x| x / points.len() as F)
    }

    fn new(mut points: Vec<Vec3>) -> Self {
        let center = Self::centroid(&points);
        let mut norm_squared = 0.;
        for p in &mut points {
            *p = sub(*p, center);
            norm_squared += dot(*p, *p);
        }
        Self {
            centered: points,
            norm_squared,
        }
    }

    fn fit(&self, points: &[Vec3]) -> (Vec3, Rigid) {
        let center = Self::centroid(points);
        let mut covariance = [[0.; 3]; 3];
        let mut norm_squared = 0.;
        for (&point, target) in points.iter().zip(&self.centered) {
            let p = sub(point, center);
            norm_squared += dot(p, p);
            for a in 0..3 {
                for b in 0..3 {
                    covariance[a][b] += p[a] * target[b];
                }
            }
        }
        let (rotation, ..) = horn_fit(
            &covariance,
            norm_squared,
            self.norm_squared,
            DEFAULT_GAP_TOL,
        );
        (
            center,
            Rigid {
                rotation,
                translation: [0.; 3],
            },
        )
    }
}

/// Population fluctuations in the input length unit.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct RmsfResult {
    /// Root mean square fluctuation in selected row order.
    pub rmsf: Array1<F>,
    /// Number of accepted frames.
    pub n_frames: usize,
    #[cfg_attr(feature = "serde", serde(skip))]
    variance: Array1<F>,
}

impl Stream for Rmsf {
    type Accumulator = RmsfAccumulator;

    fn accumulator(&self) -> RmsfAccumulator {
        RmsfAccumulator::default()
    }
}

impl Accumulate for RmsfAccumulator {
    type Item<'a> = RmsfFrame<'a>;
    type Output = RmsfResult;

    /// # Errors
    /// Rejects empty, mismatched or nonfinite coordinates and late references.
    fn push(&mut self, frame: RmsfFrame<'_>) -> Result<(), ComputeError> {
        let n = frame.positions.nrows();
        if n == 0 {
            return Err(ComputeError::EmptyInput);
        }
        if self.n_frames > 0 && frame.reference.is_some() {
            return Err(ComputeError::OutOfRange {
                field: "reference",
                value: "only accepted on the first frame".into(),
            });
        }
        let rows = if self.n_frames == 0 {
            n
        } else {
            self.mean.len()
        };
        for (name, coords) in [
            ("positions", Some(frame.positions)),
            ("reference", frame.reference),
        ] {
            if let Some(x) = coords {
                if x.dim() != (rows, 3) {
                    return Err(ComputeError::BadShape {
                        expected: format!("{name} {rows} × 3"),
                        got: format!("{} × {}", x.nrows(), x.ncols()),
                    });
                }
                // A non-short-circuit reduction lets LLVM check several coordinates
                // at once. Locate the first error in logical order only on failure.
                if x.as_slice_memory_order()
                    .is_some_and(|values| values.iter().fold(true, |ok, v| ok & v.is_finite()))
                {
                    continue;
                }
                require_finite(x, name)?;
            }
        }

        let positions = frame.positions.as_standard_layout();
        let points = positions
            .as_slice()
            .expect("standard layout")
            .as_chunks::<3>()
            .0;
        if let Some(reference) = frame.reference {
            self.fit = Some(FitReference::new(
                reference.rows().into_iter().map(to_vec3).collect(),
            ));
        }
        let fit = self.fit.as_ref().map(|reference| reference.fit(points));
        let aligned = |p| {
            fit.as_ref().map_or(p, |(center, rotation)| {
                transform_point(rotation, sub(p, *center))
            })
        };
        if self.n_frames == 0 {
            // Keep small changes representable in the running mean even far from zero.
            self.origin = points.iter().copied().map(aligned).collect();
            self.mean.resize(n, [0.; 3]);
            self.m2.resize(n, 0.);
            self.n_frames = 1;
            return Ok(());
        }
        let inv = 1. / (self.n_frames + 1) as F;
        let factor = self.n_frames as F * inv;
        let moments = self.mean.iter_mut().zip(&mut self.m2);
        for ((mean, m2), (&point, &origin)) in moments.zip(points.iter().zip(&self.origin)) {
            let y = sub(aligned(point), origin);
            let delta = sub(y, *mean);
            *mean = add(*mean, scale(delta, inv));
            *m2 += factor * dot(delta, delta);
        }
        self.n_frames += 1;
        Ok(())
    }

    /// # Errors
    /// An empty stream has no population mean.
    fn finish(&self) -> Result<RmsfResult, ComputeError> {
        if self.n_frames == 0 {
            return Err(ComputeError::EmptyInput);
        }
        let variance = Array1::from_iter(self.m2.iter().map(|m| m / self.n_frames as F));
        Ok(RmsfResult {
            rmsf: variance.mapv(F::sqrt),
            variance,
            n_frames: self.n_frames,
        })
    }
}

impl RmsfResult {
    /// Square root of each residue's mass-weighted mean atomic variance.
    /// Returns −1 for each topology slot with zero selected mass.
    ///
    /// # Errors
    /// Both arrays must match the selection. Indices must be below
    /// `n_residues` and masses finite and nonnegative. The output buffers
    /// must fit in memory.
    pub fn residues(
        &self,
        residue_indices: &[usize],
        masses: ArrayView1<'_, F>,
        n_residues: usize,
    ) -> Result<Array1<F>, ComputeError> {
        for (what, got) in [
            ("residue_indices", residue_indices.len()),
            ("masses", masses.len()),
        ] {
            if got != self.variance.len() {
                return Err(ComputeError::DimensionMismatch {
                    expected: self.variance.len(),
                    got,
                    what,
                });
            }
        }
        let mut sums = Vec::new();
        let mut totals = Vec::new();
        for buffer in [&mut sums, &mut totals] {
            buffer
                .try_reserve_exact(n_residues)
                .map_err(|_| ComputeError::OutOfRange {
                    field: "n_residues",
                    value: n_residues.to_string(),
                })?;
            buffer.resize(n_residues, 0.);
        }
        for ((&i, &mass), &v) in residue_indices.iter().zip(masses).zip(&self.variance) {
            if i >= n_residues {
                return Err(ComputeError::OutOfRange {
                    field: "residue_indices",
                    value: i.to_string(),
                });
            }
            if !mass.is_finite() || mass < 0. {
                return Err(ComputeError::OutOfRange {
                    field: "masses",
                    value: mass.to_string(),
                });
            }
            sums[i] += mass * v;
            totals[i] += mass;
        }
        for (sum, mass) in sums.iter_mut().zip(totals) {
            *sum = if mass > 0. { (*sum / mass).sqrt() } else { -1. };
        }
        Ok(Array1::from_vec(sums))
    }
}

crate::compute::spec::compute_spec! {
    Rmsf as "Rmsf", Frames;
    params |s| {}
    inputs {
        positions: Positions;
        reference: Positions, optional;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::op::superpose;
    use ndarray::array;

    #[test]
    fn cached_rotation_matches_unit_weight_superposition() {
        let points = [[0., 0., 0.], [1., 0., 0.], [0., 2., 0.], [0., 0., 3.]];
        for target in [
            points.map(|[x, y, z]| [-y, x, z]),
            points.map(|[x, y, z]| [-x, y, z]),
            points.map(|[x, _, _]| [0., x, 0.]),
            [[3.; 3]; 4],
        ] {
            let full = superpose(&points, &target, &[1.; 4], DEFAULT_GAP_TOL).unwrap();
            let (_, cached) = FitReference::new(target.to_vec()).fit(&points);
            assert_eq!(cached.rotation, full.rigid.rotation);
        }
    }

    #[test]
    fn fitted_expansion_fluctuates_about_the_time_mean() -> Result<(), ComputeError> {
        // Opposite pairs keep the centre fixed. After undoing the quarter
        // turn, the x pair has radii 2 and 6, while the y pair stays fixed.
        let reference = array![[1., 0., 0.], [-1., 0., 0.], [0., 3., 0.], [0., -3., 0.]];
        let first = array![[2., 0., 0.], [-2., 0., 0.], [0., 3., 0.], [0., -3., 0.]];
        let second = array![[5., 6., 0.], [5., -6., 0.], [2., 0., 0.], [8., 0., 0.]];
        let mut acc = Rmsf.accumulator();
        acc.push(RmsfFrame {
            positions: first.view(),
            reference: Some(reference.view()),
        })?;
        acc.push(RmsfFrame {
            positions: second.view(),
            reference: None,
        })?;
        for (&value, expected) in acc.finish()?.rmsf.iter().zip([2., 2., 0., 0.]) {
            assert!((value - expected).abs() < 1e-12);
        }
        Ok(())
    }

    #[test]
    fn one_ulp_fluctuation_is_translation_invariant() -> Result<(), ComputeError> {
        let mut acc = Rmsf.accumulator();
        let offset = 2_f64.powi(40);
        let step = 2_f64.powi(-12);
        for d in [0., step, 0.] {
            acc.push(RmsfFrame {
                positions: array![[d, 0., 0.], [offset + d, 0., 0.]].view(),
                reference: None,
            })?;
        }
        let out = acc.finish()?;
        assert_eq!(out.rmsf[0], out.rmsf[1]);
        let expected = step * 2_f64.sqrt() / 3.;
        assert!((out.rmsf[0] - expected).abs() <= expected * F::EPSILON);
        Ok(())
    }

    #[test]
    fn impossible_residue_count_returns_an_error() -> Result<(), ComputeError> {
        let mut acc = Rmsf.accumulator();
        acc.push(RmsfFrame {
            positions: array![[0., 0., 0.]].view(),
            reference: None,
        })?;
        assert!(matches!(
            acc.finish()?.residues(&[0], array![1.].view(), usize::MAX),
            Err(ComputeError::OutOfRange {
                field: "n_residues",
                ..
            })
        ));
        Ok(())
    }

    #[test]
    fn population_and_residue_variances() -> Result<(), ComputeError> {
        let mut acc = Rmsf.accumulator();
        assert!(acc.finish().is_err());
        for d in [-1., 1.] {
            let x = array![[1e12 + d, 0., 0.], [0., 3. * d, 4. * d], [1., 1., 1.]];
            acc.push(RmsfFrame {
                positions: x.view(),
                reference: None,
            })?;
            if d < 0. {
                assert_eq!(acc.finish()?.rmsf, array![0., 0., 0.]);
            }
        }
        let out = acc.finish()?;
        assert_eq!(out.rmsf, array![1., 5., 0.]);
        let masses = array![2., 1., 0.];
        assert_eq!(
            out.residues(&[1, 1, 0], masses.view(), 3)?,
            array![-1., 3., -1.]
        );
        Ok(())
    }

    #[test]
    fn rigid_motion_of_a_deformed_structure_has_no_fluctuation() -> Result<(), ComputeError> {
        let mut acc = Rmsf.accumulator();
        let reference = array![[0., 0., 0.], [1., 0., 0.], [0., 2., 0.], [0., 0., 3.]];
        let x = array![[0., 0., 0.], [2., 0., 0.], [0., 2., 0.], [0., 0., 3.]];
        let rotated = array![[4., 5., 6.], [4., 7., 6.], [2., 5., 6.], [4., 5., 9.]];
        acc.push(RmsfFrame {
            positions: x.view(),
            reference: Some(reference.view()),
        })?;
        acc.push(RmsfFrame {
            positions: rotated.view(),
            reference: None,
        })?;
        assert!(acc.finish()?.rmsf.iter().all(|&v| v < 1e-12));
        Ok(())
    }
}
