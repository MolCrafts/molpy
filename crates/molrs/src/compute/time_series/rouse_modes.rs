//! Cosine modes of contiguous equal-length linear chains.
use crate::compute::{Compute, ComputeError};
use crate::op::F;

/// Cosine modes of contiguous equal-length linear chains.
/// The p-th mode is the mean of r_j cos(π p (j + 1/2) / N), j starting
/// at zero. Pass its chain columns to [`crate::compute::Correlator`]
/// with the product kernel. The translational mode is excluded.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RouseModes {
    beads: usize,
    modes: usize,
}

/// Borrowed data for [`RouseModes`].
#[derive(Clone, Copy)]
pub struct RouseModesInput<'a> {
    /// Whole chain coordinates, frames × (chains · beads) × 3.
    pub positions: ndarray::ArrayView3<'a, F>,
}

/// Measurements from [`RouseModes`].
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct RouseModesResult {
    /// Frames × (modes · chains) × 3, mode-major, starting at p = 1.
    pub amplitudes: ndarray::Array3<F>,
}

impl RouseModes {
    /// Configure cosine modes of contiguous equal-length linear chains.
    pub fn new(beads: usize, modes: usize) -> Result<Self, ComputeError> {
        if beads < 2 || modes == 0 || modes >= beads {
            return Err(ComputeError::OutOfRange {
                field: "modes",
                value: format!("{modes} for {beads} beads"),
            });
        }

        Ok(Self { beads, modes })
    }
}
impl Compute for RouseModes {
    type Input<'a> = RouseModesInput<'a>;
    type Output = RouseModesResult;
    fn compute(&self, input: RouseModesInput<'_>) -> Result<Self::Output, ComputeError> {
        let RouseModesInput { positions } = input;
        let Self { beads, modes } = *self;

        let (frames, n, d) = positions.dim();
        if frames == 0 || n == 0 || !n.is_multiple_of(beads) || d != 3 {
            return Err(ComputeError::BadShape {
                expected: format!("nonempty chains of {beads} beads in 3D"),
                got: format!("{:?}", positions.dim()),
            });
        }
        if let Some(index) = positions.iter().position(|v| !v.is_finite()) {
            return Err(ComputeError::NonFinite {
                where_: "positions",
                index,
            });
        }
        let chains = n / beads;
        let basis = ndarray::Array2::from_shape_fn((modes, beads), |(p, j)| {
            (std::f64::consts::PI * (p + 1) as F * (j as F + 0.5) / beads as F).cos() / beads as F
        });
        let mut amplitudes = ndarray::Array3::zeros((frames, modes * chains, 3));
        for t in 0..frames {
            for i in 0..chains {
                for p in 0..modes {
                    for j in 0..beads {
                        for axis in 0..3 {
                            amplitudes[[t, p * chains + i, axis]] +=
                                basis[[p, j]] * positions[[t, i * beads + j, axis]];
                        }
                    }
                }
            }
        }
        Ok(RouseModesResult { amplitudes })
    }
}

crate::compute::spec::compute_spec! {
    RouseModes as "RouseModes";
    params |s| {beads: Int; modes: Int; }
    inputs {positions: Trajectory; }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn two_beads_remove_translation() {
        let xyz = array![[[1., 2., 3.], [3., 2., 3.]]];
        let out = RouseModes::new(2, 1)
            .unwrap()
            .compute(RouseModesInput {
                positions: xyz.view(),
            })
            .unwrap();
        assert!((out.amplitudes[[0, 0, 0]] + std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-12);
        assert!(RouseModes::new(2, 2).is_err());
    }
}
