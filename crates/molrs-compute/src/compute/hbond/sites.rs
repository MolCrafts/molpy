//! Topology selections for hydrogen bonds, following MDAnalysis 2.11
//! HydrogenBondAnalysis (guess_hydrogens, guess_acceptors, _group_categories
//! and _get_dh_pairs). Category IDs stand for complete labels.

use std::collections::HashSet;

use molrs::core::Topology;
use molrs::op::F;
use ndarray::ArrayView1;

use super::HBonds;
use crate::compute::ComputeError;

impl HBonds {
    /// Exclusive lower hydrogen mass bound in daltons.
    pub const DEFAULT_MIN_MASS: F = 0.9;
    /// Exclusive upper hydrogen mass bound in daltons.
    pub const DEFAULT_MAX_MASS: F = 1.1;
    /// Exclusive lower hydrogen charge bound in elementary charges.
    pub const DEFAULT_MIN_CHARGE: F = 0.3;
    /// Exclusive upper acceptor charge bound in elementary charges.
    pub const DEFAULT_MAX_CHARGE: F = -0.5;

    /// Select atoms inside the open mass interval and above the charge threshold.
    /// With category IDs, include all members of each matching category in atom order.
    ///
    /// # Errors
    /// Rejects unequal lengths, non-finite inputs, inverted bounds and index overflow.
    ///
    /// ```
    /// use molrs::compute::HBonds;
    /// let h = HBonds::guess_hydrogens((&[16., 1.][..]).into(), (&[-0.8, 0.4][..]).into(), None, 0.9, 1.1, 0.3)?;
    /// assert_eq!(h, [1]);
    /// # Ok::<(), molrs::compute::ComputeError>(())
    /// ```
    pub fn guess_hydrogens(
        masses: ArrayView1<'_, F>,
        charges: ArrayView1<'_, F>,
        categories: Option<ArrayView1<'_, u64>>,
        min_mass: F,
        max_mass: F,
        min_charge: F,
    ) -> Result<Vec<u32>, ComputeError> {
        if masses.len() != charges.len() {
            return Err(ComputeError::DimensionMismatch {
                expected: charges.len(),
                got: masses.len(),
                what: "HBonds masses",
            });
        }
        if !min_mass.is_finite() || !max_mass.is_finite() || min_mass > max_mass {
            return Err(ComputeError::OutOfRange {
                field: "HBonds mass bounds",
                value: format!("{min_mass}..{max_mass}"),
            });
        }
        select(charges, categories, min_charge, |i, charge| {
            let mass = masses[i];
            if !mass.is_finite() {
                return Err(ComputeError::NonFinite {
                    where_: "HBonds masses",
                    index: i,
                });
            }
            Ok(min_mass < mass && mass < max_mass && charge > min_charge)
        })
    }

    /// Select atoms below the charge threshold in atom order, expanding
    /// matching categories as in [Self::guess_hydrogens].
    ///
    /// # Errors
    /// Rejects unequal lengths, non-finite inputs and index overflow.
    pub fn guess_acceptors(
        charges: ArrayView1<'_, F>,
        categories: Option<ArrayView1<'_, u64>>,
        max_charge: F,
    ) -> Result<Vec<u32>, ComputeError> {
        select(charges, categories, max_charge, |_, charge| {
            Ok(charge < max_charge)
        })
    }

    /// Pair each supplied hydrogen with its lowest-index bonded partner,
    /// preserving input order and multiplicity.
    ///
    /// # Errors
    /// Requires a nonempty bond graph, valid bonded hydrogens and u32 donors.
    pub fn donor_hydrogen_pairs(
        topology: &Topology,
        hydrogens: ArrayView1<'_, u32>,
    ) -> Result<Vec<[u32; 2]>, ComputeError> {
        if topology.n_bonds() == 0 {
            return Err(ComputeError::BadShape {
                expected: "at least one topology bond".into(),
                got: "no bonds".into(),
            });
        }
        let mut pairs = Vec::with_capacity(hydrogens.len());
        for &h in hydrogens {
            if h as usize >= topology.n_atoms() {
                return Err(ComputeError::OutOfRange {
                    field: "HBonds hydrogen index",
                    value: h.to_string(),
                });
            }
            let donor = topology
                .neighbors(h as usize)
                .into_iter()
                .min()
                .ok_or_else(|| ComputeError::BadShape {
                    expected: "a bonded hydrogen".into(),
                    got: format!("isolated hydrogen {h}"),
                })?;
            pairs.push([atom_index(donor)?, h]);
        }
        Ok(pairs)
    }
}

fn atom_index(index: usize) -> Result<u32, ComputeError> {
    u32::try_from(index).map_err(|_| ComputeError::OutOfRange {
        field: "HBonds atom index",
        value: index.to_string(),
    })
}

fn select(
    charges: ArrayView1<'_, F>,
    categories: Option<ArrayView1<'_, u64>>,
    threshold: F,
    matches: impl Fn(usize, F) -> Result<bool, ComputeError>,
) -> Result<Vec<u32>, ComputeError> {
    if !threshold.is_finite() {
        return Err(ComputeError::OutOfRange {
            field: "HBonds charge threshold",
            value: threshold.to_string(),
        });
    }
    if let Some(ids) = categories
        && ids.len() != charges.len()
    {
        return Err(ComputeError::DimensionMismatch {
            expected: charges.len(),
            got: ids.len(),
            what: "HBonds categories",
        });
    }
    let mut sites = Vec::new();
    let mut matched = HashSet::new();
    for (i, &charge) in charges.iter().enumerate() {
        if !charge.is_finite() {
            return Err(ComputeError::NonFinite {
                where_: "HBonds charges",
                index: i,
            });
        }
        if matches(i, charge)? {
            if let Some(ids) = categories {
                matched.insert(ids[i]);
            } else {
                sites.push(atom_index(i)?);
            }
        }
    }
    if let Some(ids) = categories {
        for (i, id) in ids.iter().enumerate() {
            if matched.contains(id) {
                sites.push(atom_index(i)?);
            }
        }
    }
    Ok(sites)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn expand_only_strict_matches_in_atom_order() {
        let masses = array![0.9, 1., 1.1, 1., 1.];
        let charges = array![0.4, 0.3, 0.4, 0.4, -0.5];
        let ids = array![u64::MAX, 3, 2, u64::MAX, 1];
        let guess = |categories, lo| {
            HBonds::guess_hydrogens(masses.view(), charges.view(), categories, lo, 1.1, 0.3)
        };
        assert_eq!(guess(None, 0.9).unwrap(), [3]);
        assert_eq!(guess(Some(ids.view()), 0.9).unwrap(), [0, 3]);
        assert!(guess(None, 1.1).unwrap().is_empty());
        assert!(guess(None, 1.2).is_err());
        assert!(
            HBonds::guess_acceptors(charges.view(), None, -0.5)
                .unwrap()
                .is_empty()
        );
        assert_eq!(
            HBonds::guess_acceptors(charges.view(), Some(ids.view()), 0.4).unwrap(),
            [1, 4]
        );
    }

    #[test]
    fn invalid_columns_are_refused_even_when_masked() {
        let q = array![0.];
        let bad = array![F::NAN];
        assert!(HBonds::guess_hydrogens(bad.view(), q.view(), None, 1., 1., 1.).is_err());
        assert!(
            HBonds::guess_hydrogens(q.view(), array![0., 1.].view(), None, 0., 1., 0.).is_err()
        );
        assert!(HBonds::guess_acceptors(bad.view(), None, 0.).is_err());
        assert!(HBonds::guess_acceptors(q.view(), None, F::INFINITY).is_err());
        assert!(HBonds::guess_acceptors(q.view(), Some(array![1, 2].view()), 0.).is_err());
    }

    #[test]
    fn lowest_partner_in_hydrogen_order_requires_connectivity() {
        let mut graph = Topology::with_atoms(5);
        let empty = array![];
        assert!(HBonds::donor_hydrogen_pairs(&graph, empty.view()).is_err());
        graph.add_bonds(&[[3, 1], [1, 0], [2, 0]]);
        assert!(
            HBonds::donor_hydrogen_pairs(&graph, empty.view())
                .unwrap()
                .is_empty()
        );
        assert_eq!(
            HBonds::donor_hydrogen_pairs(&graph, array![2, 1, 2].view()).unwrap(),
            [[0, 2], [0, 1], [0, 2]]
        );
        for h in [4, 5] {
            assert!(HBonds::donor_hydrogen_pairs(&graph, array![h].view()).is_err());
        }
    }
}
