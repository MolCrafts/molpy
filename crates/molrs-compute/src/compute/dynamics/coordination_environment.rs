//! Classify polymer donor sites by their bound ions and co-ligands.
use super::PairPresence;
use crate::compute::{Compute, ComputeError};
use crate::core::QueryMode;
use crate::op::F;
use ndarray::Array1;
/// Classify polymer donor sites by their bound ions and co-ligands.
/// Reuses [`PairPresence`] neighbor selection. Cutoffs are strict. Multiple
/// ions take precedence over co-ligation, which precedes interchain bridging.
/// A tie for nearest donor is resolved by the lower donor index.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CoordinationEnvironment {
    chain_length: usize,
    donor_cutoff: F,
    ligand_cutoff: F,
}

/// Borrowed data for [`CoordinationEnvironment`].
#[derive(Clone, Copy)]
pub struct CoordinationEnvironmentInput<'a> {
    /// Ion queries against chain-major donor sites.
    pub donors: &'a dyn crate::core::PairSource,
    /// The same ion queries against co-ligands.
    pub ligands: &'a dyn crate::core::PairSource,
}

/// Measurements from [`CoordinationEnvironment`].
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct CoordinationEnvironmentResult {
    /// Donor class: free, single intrachain, bridge, co-ligated, multiple ions.
    pub labels: ndarray::Array1<F>,
    /// Closest donor index for each ion, or −1 if uncoordinated.
    pub nearest: ndarray::Array1<F>,
    /// Donor contact count per ion.
    pub coordination: ndarray::Array1<F>,
    /// Bound ion count per donor.
    pub ion_counts: ndarray::Array1<F>,
}

impl CoordinationEnvironment {
    /// Configure classify polymer donor sites by their bound ions and co-ligands.
    pub fn new(
        chain_length: usize,
        donor_cutoff: F,
        ligand_cutoff: F,
    ) -> Result<Self, ComputeError> {
        if chain_length == 0 {
            return Err(ComputeError::EmptyInput);
        }
        PairPresence::new(donor_cutoff, false)?;
        PairPresence::new(ligand_cutoff, false)?;

        Ok(Self {
            chain_length,
            donor_cutoff,
            ligand_cutoff,
        })
    }
}
impl Compute for CoordinationEnvironment {
    type Input<'a> = CoordinationEnvironmentInput<'a>;
    type Output = CoordinationEnvironmentResult;
    fn compute(
        &self,
        input: CoordinationEnvironmentInput<'_>,
    ) -> Result<Self::Output, ComputeError> {
        let CoordinationEnvironmentInput { donors, ligands } = input;
        let Self {
            chain_length,
            donor_cutoff,
            ligand_cutoff,
        } = *self;

        let (
            QueryMode::CrossQuery {
                n_query_points: n,
                n_points: m,
            },
            QueryMode::CrossQuery {
                n_query_points: q, ..
            },
        ) = (donors.mode(), ligands.mode())
        else {
            return Err(ComputeError::OutOfRange {
                field: "neighbor mode",
                value: "requires two directed cross queries".into(),
            });
        };
        if n != q || m == 0 || n == 0 || !m.is_multiple_of(chain_length) {
            return Err(ComputeError::BadShape {
                expected: "matching query populations and complete chains".into(),
                got: format!("{n}, {q}, {m}"),
            });
        }
        let mut labels = Array1::zeros(m);
        let mut nearest = Array1::from_elem(n, -1.);
        let mut coordination = Array1::<F>::zeros(n);
        let mut ion_counts = Array1::<F>::zeros(m);
        let mut best = vec![F::INFINITY; n];
        let mut bound = vec![false; n];
        let mut chains = vec![None; n];
        let mut bridge = vec![false; n];
        for ((i, _), d2) in PairPresence::new(ligand_cutoff, false)?.frame_pairs(ligands)? {
            if i as usize >= n {
                return Err(ComputeError::OutOfRange {
                    field: "ion",
                    value: i.to_string(),
                });
            }
            if d2 < ligand_cutoff.powi(2) {
                bound[i as usize] = true;
            }
        }
        let contacts = PairPresence::new(donor_cutoff, false)?.frame_pairs(donors)?;
        for (&(i, j), &d2) in &contacts {
            let (i, j) = (i as usize, j as usize);
            if i >= n || j >= m {
                return Err(ComputeError::OutOfRange {
                    field: "donor pair",
                    value: format!("{i},{j}"),
                });
            }
            if d2 >= donor_cutoff.powi(2) {
                continue;
            }
            coordination[i] += 1.;
            ion_counts[j] += 1.;
            if d2 < best[i] || (d2 == best[i] && (j as F) < nearest[i]) {
                nearest[i] = j as F;
                best[i] = d2;
            }
            let chain = j / chain_length;
            bridge[i] |= chains[i].is_some_and(|c| c != chain);
            chains[i] = Some(chain);
        }
        for ((i, j), d2) in contacts {
            if d2 >= donor_cutoff.powi(2) {
                continue;
            }
            let (i, j) = (i as usize, j as usize);
            labels[j] = if ion_counts[j] > 1. {
                4.
            } else if bound[i] {
                3.
            } else if bridge[i] {
                2.
            } else {
                1.
            };
        }
        Ok(CoordinationEnvironmentResult {
            labels,
            nearest,
            coordination,
            ion_counts,
        })
    }
}

crate::compute::spec::compute_spec! {
    CoordinationEnvironment as "CoordinationEnvironment";
    params |s| {chain_length: Int; donor_cutoff: Float; ligand_cutoff: Float; }
    inputs {donors: PairSource; ligands: PairSource; }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn shared_ion_bridges_two_chains() {
        use crate::core::{NeighborQuery, SimBox};
        let cell = SimBox::new(crate::core::Cell::Lengths([20.; 3]), [0.; 3], [true; 3]).unwrap();
        let sites = array![[0., 0., 0.], [1., 0., 0.]];
        let ions = array![[0.25, 0., 0.]];
        let donors = NeighborQuery::new(&cell, sites.view(), 2.)
            .unwrap()
            .query(ions.view());
        let far = array![[5., 0., 0.]];
        let ligands = NeighborQuery::new(&cell, far.view(), 2.)
            .unwrap()
            .query(ions.view());
        let r = CoordinationEnvironment::new(1, 2., 2.)
            .unwrap()
            .compute(CoordinationEnvironmentInput {
                donors: &donors,
                ligands: &ligands,
            })
            .unwrap();
        assert_eq!(r.labels, array![2., 2.]);
        assert_eq!(r.nearest, array![0.]);
    }
}
