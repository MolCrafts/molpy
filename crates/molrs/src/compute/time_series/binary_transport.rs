//! Einstein transport coefficients of an electroneutral binary salt.
use crate::compute::dielectric::DielectricPrefactor;
use crate::compute::{Compute, ComputeError, LinearFit, LinearFitInput, TimeCorrelation};
use crate::core::{constants::ELEMENTARY_CHARGE, unit_factors};
use crate::op::F;

/// Equal populations with charges ±q in a common reference frame.
/// The input is the selected diffusive window. All five channels use the
/// same free-intercept fit. Negative finite-window estimates are retained.
///
/// ```
/// use molrs::compute::{BinaryTransport, BinaryTransportInput, Compute, TimeCorrelation};
/// use ndarray::array;
/// let curve = TimeCorrelation {
///     lag_times: array![10., 20.],
///     values: array![[1., 2., 1., 2., 0.], [2., 4., 2., 4., 0.]],
/// };
/// let out = BinaryTransport::new(1.)?.compute(BinaryTransportInput {
///     correlation: &curve, pairs: 1, volume: 30., temperature: 300.,
/// })?;
/// assert_eq!(out.sigma, out.sigma_ne);
/// # Ok::<(), molrs::compute::ComputeError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BinaryTransport {
    charge: F,
}

/// Three-dimensional single-ion and collective displacement curves.
#[derive(Debug, Clone, Copy)]
pub struct BinaryTransportInput<'a> {
    /// Five Å² channels at lags in ps: cation and anion MSD per ion, then
    /// the ++, -- and +- sums from [`crate::compute::OnsagerCorrelation`].
    pub correlation: &'a TimeCorrelation,
    /// Number of ions of each sign.
    pub pairs: usize,
    /// Mean volume in nm³.
    pub volume: F,
    /// Absolute temperature in kelvin.
    pub temperature: F,
}

/// Einstein coefficients before volume normalization (m²/s), conductivities
/// in mS/cm and the cation transference number in the supplied frame.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct BinaryTransportResult {
    /// Cation self diffusivity.
    pub d_plus: F,
    /// Anion self diffusivity.
    pub d_minus: F,
    /// Collective cation term.
    pub pp: F,
    /// Collective anion term.
    pub mm: F,
    /// Cross term (one ordering).
    pub pm: F,
    /// Sum of single-cation contributions.
    pub self_pp: F,
    /// Sum of single-anion contributions.
    pub self_mm: F,
    /// Cation distinct term.
    pub distinct_pp: F,
    /// Anion distinct term.
    pub distinct_mm: F,
    /// Ionic conductivity in mS/cm.
    pub sigma: F,
    /// Nernst–Einstein conductivity in mS/cm.
    pub sigma_ne: F,
    /// Cation transference number.
    pub t_plus: F,
}

impl BinaryTransport {
    /// Set the positive charge magnitude in elementary charges.
    pub fn new(charge: F) -> Result<Self, ComputeError> {
        if !charge.is_finite() || charge <= 0. {
            return Err(ComputeError::OutOfRange {
                field: "charge",
                value: charge.to_string(),
            });
        }
        Ok(Self { charge })
    }
}
impl Compute for BinaryTransport {
    type Input<'a> = BinaryTransportInput<'a>;
    type Output = BinaryTransportResult;
    fn compute(&self, input: BinaryTransportInput<'_>) -> Result<Self::Output, ComputeError> {
        let BinaryTransportInput {
            correlation,
            pairs,
            volume,
            temperature,
        } = input;
        if correlation.n_channels() != 5 {
            return Err(ComputeError::DimensionMismatch {
                expected: 5,
                got: correlation.n_channels(),
                what: "binary transport channels",
            });
        }
        if pairs == 0 {
            return Err(ComputeError::EmptyInput);
        }
        let prefactor =
            DielectricPrefactor::si(volume * unit_factors::NM3_TO_M3.get(), temperature)?;
        let fit = LinearFit::new(0., 1.)?;
        let mut terms = [0.; 5];
        for (channel, value) in terms.iter_mut().enumerate() {
            let line = fit.compute(LinearFitInput {
                correlation,
                channel,
            })?;
            *value = line.slope * unit_factors::ANGSTROM2_PER_PS_TO_M2_PER_S.get() / 6.;
        }
        let [d_plus, d_minus, pp, mm, pm] = terms;
        let self_pp = d_plus * pairs as F;
        let self_mm = d_minus * pairs as F;
        let total = pp + mm - 2. * pm;
        if total == 0. || !total.is_finite() {
            return Err(ComputeError::OutOfRange {
                field: "net charge displacement slope",
                value: total.to_string(),
            });
        }
        // The Einstein divisor already includes the three dimensions.
        let scale = 3.
            * prefactor.total_current()
            * (self.charge * ELEMENTARY_CHARGE).powi(2)
            * unit_factors::S_PER_M_TO_MS_PER_CM.get();
        Ok(BinaryTransportResult {
            d_plus,
            d_minus,
            pp,
            mm,
            pm,
            self_pp,
            self_mm,
            distinct_pp: pp - self_pp,
            distinct_mm: mm - self_mm,
            sigma: total * scale,
            sigma_ne: (self_pp + self_mm) * scale,
            t_plus: (pp - pm) / total,
        })
    }
}

crate::compute::spec::compute_spec! {
    BinaryTransport as "BinaryTransport";
    params |s| {charge:Float;}
    inputs {correlation: Upstream("TimeCorrelation"); pairs: Count; volume: Scalar; temperature: Scalar;}
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;
    #[test]
    fn uncorrelated_salt_and_charge_scaling() {
        let c = TimeCorrelation {
            lag_times: array![1., 2.],
            values: array![[0., 0., 0., 0., 0.], [6., 12., 12., 24., 0.]],
        };
        let run = |charge| {
            BinaryTransport::new(charge)
                .unwrap()
                .compute(BinaryTransportInput {
                    correlation: &c,
                    pairs: 2,
                    temperature: 300.,
                    volume: 1.,
                })
                .unwrap()
        };
        let r = run(1.);
        assert!((r.d_plus - 1e-8).abs() < 1e-20);
        assert_eq!(r.distinct_pp, 0.);
        assert_eq!(r.sigma, r.sigma_ne);
        assert!((r.t_plus - 1. / 3.).abs() < 1e-12);
        assert!((run(0.75).sigma / r.sigma - 0.5625).abs() < 1e-12);
        assert!((r.sigma - 3_718.497_556_635_421_5).abs() < 1e-10);
    }
}
