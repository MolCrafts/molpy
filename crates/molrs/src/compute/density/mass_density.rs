//! Bulk mass density from a fixed composition and a volume trace.
use crate::compute::{Compute, ComputeError};
use crate::core::unit_factors::MOLAR_MASS_PER_NM3_TO_G_PER_CM3;
use crate::op::F;
use ndarray::{Array1, ArrayView1};

/// Bulk mass density in g/cm³, with GROMACS topology and energy units.
///
/// ```
/// use molrs::compute::{MassDensity, MassDensityInput, Compute};
/// use ndarray::array;
/// let out = MassDensity::new().compute(MassDensityInput {
///     masses: array![602.214076].view(), volumes: array![1., 2.].view(),
/// })?;
/// assert!((out.density[0] - 1.).abs() < 1e-12);
/// # Ok::<(), molrs::compute::ComputeError>(())
/// ```
#[derive(Debug, Clone, Copy, Default)]
pub struct MassDensity;

/// One composition and an arbitrary number of snapshots.
#[derive(Debug, Clone, Copy)]
pub struct MassDensityInput<'a> {
    /// Particle masses in g/mol.
    pub masses: ArrayView1<'a, F>,
    /// Positive volumes in nm³.
    pub volumes: ArrayView1<'a, F>,
}

/// One density per input volume.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct MassDensityResult {
    /// Bulk densities in g/cm³.
    pub density: Array1<F>,
}

impl MassDensity {
    /// A bulk-density calculation for unchanging particle masses.
    pub fn new() -> Self {
        Self
    }
}

impl Compute for MassDensity {
    type Input<'a> = MassDensityInput<'a>;
    type Output = MassDensityResult;
    fn compute(&self, input: MassDensityInput<'_>) -> Result<Self::Output, ComputeError> {
        if input.volumes.is_empty() || input.masses.is_empty() {
            return Err(ComputeError::EmptyInput);
        }
        for (field, values, positive) in [
            ("masses", input.masses, false),
            ("volumes", input.volumes, true),
        ] {
            if let Some(x) = values
                .iter()
                .find(|&&x| !x.is_finite() || x < 0. || (positive && x == 0.))
            {
                return Err(ComputeError::OutOfRange {
                    field,
                    value: x.to_string(),
                });
            }
        }
        let factor = MOLAR_MASS_PER_NM3_TO_G_PER_CM3.get();
        let mass = input.masses.iter().sum::<F>() * factor;
        Ok(MassDensityResult {
            density: input.volumes.mapv(|v| mass / v),
        })
    }
}
crate::compute::spec::compute_spec! {
    MassDensity as "MassDensity";
    params |s| {}
    inputs { masses: Scalars; volumes: Scalars; }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;
    #[test]
    fn inverse_volume() {
        let run = |v: F| {
            MassDensity::new().compute(MassDensityInput {
                masses: array![602.214076].view(),
                volumes: array![v].view(),
            })
        };
        assert!((run(2.).unwrap().density[0] - 0.5).abs() < 1e-12);
        assert!(run(0.).is_err());
    }
}
