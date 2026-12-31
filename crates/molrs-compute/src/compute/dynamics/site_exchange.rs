//! Count persistent site changes within and between linear chains.
use crate::compute::{Compute, ComputeError};
use crate::op::F;

/// Count persistent site changes within and between linear chains.
/// A new site must persist for min_frames successive observations. A
/// shorter visit leaves the previous anchor intact. An unbound frame
/// resets it, so no change across a dissociation is counted.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SiteExchange {
    chain_length: usize,
    min_frames: usize,
}

/// Borrowed data for [`SiteExchange`].
#[derive(Clone, Copy)]
pub struct SiteExchangeInput<'a> {
    /// Frames × ions, nearest donor indices or −1.
    pub nearest: ndarray::ArrayView2<'a, F>,
    /// Time between frames.
    pub dt: F,
}

/// Measurements from [`SiteExchange`].
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct SiteExchangeResult {
    /// Within-chain transfers.
    pub intra: F,
    /// Between-chain transfers.
    pub inter: F,
    /// Within-chain events per ion per unit time.
    pub intra_rate: F,
    /// Between-chain events per ion per unit time.
    pub inter_rate: F,
    /// Unbound fraction of ion samples.
    pub unbound: F,
}

impl SiteExchange {
    /// Configure count persistent site changes within and between linear chains.
    pub fn new(chain_length: usize, min_frames: usize) -> Result<Self, ComputeError> {
        if chain_length == 0 || min_frames == 0 {
            return Err(ComputeError::EmptyInput);
        }

        Ok(Self {
            chain_length,
            min_frames,
        })
    }
}
impl Compute for SiteExchange {
    type Input<'a> = SiteExchangeInput<'a>;
    type Output = SiteExchangeResult;
    fn compute(&self, input: SiteExchangeInput<'_>) -> Result<Self::Output, ComputeError> {
        let SiteExchangeInput { nearest, dt } = input;
        let Self {
            chain_length,
            min_frames,
        } = *self;

        let (t, n) = nearest.dim();
        if t < 2 || n == 0 || min_frames > t || !dt.is_finite() || dt <= 0. {
            return Err(ComputeError::OutOfRange {
                field: "sampling",
                value: format!("{t}, {n}, {dt}"),
            });
        }
        let (mut intra, mut inter, mut unbound) = (0., 0., 0.);
        for col in nearest.columns() {
            let mut anchor = None;
            let mut last = -1.;
            let mut age = 0;
            for &x in col {
                if x.fract() != 0. || x < -1. || x > u32::MAX as F {
                    return Err(ComputeError::OutOfRange {
                        field: "site",
                        value: x.to_string(),
                    });
                }
                if x < 0. {
                    unbound += 1.;
                    anchor = None;
                }
                age = if x == last { age + 1 } else { 1 };
                last = x;
                if age != min_frames || x < 0. {
                    continue;
                }
                let site = x as usize;
                if let Some(old) = anchor
                    && old != site
                {
                    if old / chain_length == site / chain_length {
                        intra += 1.;
                    } else {
                        inter += 1.;
                    }
                }
                anchor = Some(site);
            }
        }
        let exposure = (t - 1) as F * n as F * dt;
        Ok(SiteExchangeResult {
            intra,
            inter,
            intra_rate: intra / exposure,
            inter_rate: inter / exposure,
            unbound: unbound / nearest.len() as F,
        })
    }
}

crate::compute::spec::compute_spec! {
    SiteExchange as "SiteExchange";
    params |s| {chain_length: Int; min_frames: Int; }
    inputs {nearest: Series; dt: Scalar; }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn recrossings_and_unbound_gaps_do_not_transfer() {
        let a = array![[0.], [0.], [1.], [0.], [0.], [2.], [2.], [-1.], [1.], [1.]];
        let r = SiteExchange::new(2, 2)
            .unwrap()
            .compute(SiteExchangeInput {
                nearest: a.view(),
                dt: 1.,
            })
            .unwrap();
        assert_eq!(r.intra, 0.);
        assert_eq!(r.inter, 1.);
    }
}
