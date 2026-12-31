//! Signed rotamers, unit-circle coordinates and adjacent simultaneous jumps.
use crate::compute::{Compute, ComputeError};
use crate::op::F;

/// Signed rotamers, unit-circle coordinates and adjacent simultaneous jumps.
/// Use [`crate::compute::DistributionFunction::samples`] for each frame.
/// A jump is any observed state change. No interpolation or recrossing
/// filter is applied. Missing neighbor pairs or jumps contribute zero.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TorsionStates {
    trans_cutoff: F,
    chain_length: usize,
}

/// Borrowed data for [`TorsionStates`].
#[derive(Clone, Copy)]
pub struct TorsionStatesInput<'a> {
    /// Frames × ordered torsions, radians in [−π, π].
    pub angles: ndarray::ArrayView2<'a, F>,
}

/// Measurements from [`TorsionStates`].
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct TorsionStatesResult {
    /// Trans, positive gauche and negative gauche coded 0, 1, 2.
    pub states: ndarray::Array2<F>,
    /// Trans = 0, other = 1.
    pub binary: ndarray::Array2<F>,
    /// Cosine and sine of each angle.
    pub rotors: ndarray::Array3<F>,
    /// Trans, positive gauche and negative gauche fractions.
    pub fractions: ndarray::Array1<F>,
    /// Probability that both neighbors jump during a sample interval.
    pub joint_jump: F,
    /// Product of the marginal adjacent jump probabilities.
    pub independent_jump: F,
    /// Probability the right neighbor jumps given that the left jumps.
    pub neighbor_given_jump: F,
}

impl TorsionStates {
    /// Configure signed rotamers, unit-circle coordinates and adjacent simultaneous jumps.
    pub fn new(trans_cutoff: F, chain_length: usize) -> Result<Self, ComputeError> {
        if !(0. ..=std::f64::consts::PI).contains(&trans_cutoff)
            || trans_cutoff == 0.
            || chain_length == 0
        {
            return Err(ComputeError::OutOfRange {
                field: "rotamer limits",
                value: format!("{trans_cutoff}, {chain_length}"),
            });
        }

        Ok(Self {
            trans_cutoff,
            chain_length,
        })
    }
}
impl Compute for TorsionStates {
    type Input<'a> = TorsionStatesInput<'a>;
    type Output = TorsionStatesResult;
    fn compute(&self, input: TorsionStatesInput<'_>) -> Result<Self::Output, ComputeError> {
        let TorsionStatesInput { angles } = input;
        let Self {
            trans_cutoff,
            chain_length,
        } = *self;

        let (t, n) = angles.dim();
        if t < 2 || n == 0 || !n.is_multiple_of(chain_length) {
            return Err(ComputeError::BadShape {
                expected: "two or more frames of complete chains".into(),
                got: format!("{t} × {n}"),
            });
        }
        let mut states = ndarray::Array2::zeros((t, n));
        let mut binary = ndarray::Array2::zeros((t, n));
        let mut fractions = ndarray::Array1::<F>::zeros(3);
        let mut rotors = ndarray::Array3::zeros((t, n, 2));
        let (mut total, mut left, mut right, mut joint) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
        for ((i, j), &phi) in angles.indexed_iter() {
            if !phi.is_finite() || phi.abs() > std::f64::consts::PI {
                return Err(ComputeError::OutOfRange {
                    field: "angle",
                    value: phi.to_string(),
                });
            }
            let state = if phi.abs() >= trans_cutoff {
                0
            } else if phi >= 0. {
                1
            } else {
                2
            };
            states[[i, j]] = state as F;
            binary[[i, j]] = F::from(state != 0);
            fractions[state] += 1.;
            let (s, c) = phi.sin_cos();
            rotors[[i, j, 0]] = c;
            rotors[[i, j, 1]] = s;
            if i > 0 && j % chain_length != 0 {
                let a = states[[i, j - 1]] != states[[i - 1, j - 1]];
                let b = states[[i, j]] != states[[i - 1, j]];
                total += 1.;
                left += F::from(a);
                right += F::from(b);
                joint += F::from(a && b);
            }
        }
        fractions /= angles.len() as F;
        Ok(TorsionStatesResult {
            states,
            binary,
            rotors,
            fractions,
            joint_jump: joint / total.max(1.),
            independent_jump: left * right / total.max(1.).powi(2),
            neighbor_given_jump: joint / left.max(1.),
        })
    }
}

crate::compute::spec::compute_spec! {
    TorsionStates as "TorsionStates";
    params |s| {trans_cutoff: Float; chain_length: Int; }
    inputs {angles: Series; }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn jumps_exclude_chain_boundaries() {
        let a = array![[0., 0., 0., 0.], [0., -1., 3., 3.]];
        let r = TorsionStates::new(2., 2)
            .unwrap()
            .compute(TorsionStatesInput { angles: a.view() })
            .unwrap();
        assert_eq!(r.states.row(1).to_vec(), [1., 2., 0., 0.]);
        assert_eq!(r.joint_jump, 0.5);
        assert_eq!(r.neighbor_given_jump, 1.);
    }
}
