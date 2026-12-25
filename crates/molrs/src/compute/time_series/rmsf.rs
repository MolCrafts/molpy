//! Streaming population fluctuations of selected Cartesian coordinates.

use ndarray::{Array1, ArrayView1, ArrayView2};

use super::guards::require_finite;
use crate::compute::{Accumulate, ComputeError, Stream};
use crate::op::vec3::{add, dot, scale, sub};
use crate::op::{DEFAULT_GAP_TOL, F, Vec3, superpose, to_vec3, transform_point};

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
    mean: Vec<Vec3>,
    m2: Vec<F>,
    // Selected reference and unit weights for the rigid fit.
    fit: Option<(Vec<Vec3>, Vec<F>)>,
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
                require_finite(x, name)?;
            }
        }

        let positions = frame.positions.as_standard_layout();
        let points = positions
            .as_slice()
            .expect("standard layout")
            .as_chunks::<3>()
            .0;
        let first_fit = frame
            .reference
            .map(|r| (r.rows().into_iter().map(to_vec3).collect(), vec![1.; n]));
        let rigid = if let Some((reference, weights)) = first_fit.as_ref().or(self.fit.as_ref()) {
            let fit = superpose(points, reference, weights, DEFAULT_GAP_TOL).map_err(|e| {
                ComputeError::OutOfRange {
                    field: "reference",
                    value: e.to_string(),
                }
            })?;
            Some(fit.rigid)
        } else {
            None
        };
        if self.n_frames == 0 {
            self.fit = first_fit;
            self.mean = points
                .iter()
                .map(|&p| rigid.as_ref().map_or(p, |r| transform_point(r, p)))
                .collect();
            self.m2.resize(n, 0.);
            self.n_frames = 1;
            return Ok(());
        }
        let inv = 1. / (self.n_frames + 1) as F;
        let factor = self.n_frames as F * inv;
        for ((mean, m2), &point) in self.mean.iter_mut().zip(&mut self.m2).zip(points) {
            let y = rigid.as_ref().map_or(point, |r| transform_point(r, point));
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
    /// `n_residues` and masses finite and nonnegative.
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
        let mut sums = Array1::<F>::zeros(n_residues);
        let mut totals = vec![0.; n_residues];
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
        Ok(sums)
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
    use ndarray::array;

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
