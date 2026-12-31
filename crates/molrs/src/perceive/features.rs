//! Dimensionless local graph descriptors in live atom and bond order.

use super::{
    Hybridization, perceive_conjugated_bonds, perceive_hybridizations, perceive_relevant_rings,
    perceive_rings,
};
use crate::core::{Atomistic, BondOrder, MolRsError, PropValue, keys};
use crate::op::F;
use ndarray::Array2;
use std::collections::HashSet;

/// Follow the representation used by the delocalized canonical order.
/// An explicit atom flag takes precedence over incident aromatic bonds.
pub(super) fn aromatic_flags(mol: &Atomistic) -> Result<Vec<bool>, MolRsError> {
    let rows = mol.atom_table();
    let mut flags = vec![false; mol.n_atoms()];
    for (id, bond) in mol.bonds() {
        if mol.bond_type(id)?.is_aromatic() {
            for atom in bond.nodes {
                flags[rows.row(atom).expect("a live bond endpoint")] = true;
            }
        }
    }
    for (flag, (_, atom)) in flags.iter_mut().zip(mol.atoms()) {
        match atom.get(keys::IS_AROMATIC) {
            None => (),
            Some(PropValue::Bool(value)) => *flag = *value,
            Some(PropValue::Int(value @ (0 | 1))) => *flag = *value == 1,
            _ => return Err(MolRsError::validation("expected a boolean aromatic flag")),
        }
    }
    Ok(flags)
}

/// Which cycles contribute to atom ring-size indicators.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum RingBasis {
    /// Every cycle that occurs in at least one minimum basis.
    #[default]
    Relevant,
    /// One minimum cycle basis. Choices among tied cycles can depend on row order.
    Minimum,
}

/// One row per atom for a molecular graph with caller-selected element
/// and ring-size columns. No coordinates or atom maps enter these features.
///
/// Columns in order are element indicators in `elements` order, formal
/// charge, degree, number of explicitly bonded hydrogens, aromatic flag,
/// membership in any ring, membership in each requested ring size for
/// `ring_basis` and the three hybridization indicators sp, sp², sp³. Only degree
/// and hydrogen count are multiplied by `degree_scale`. Other hybridizations
/// have three zero indicators.
///
/// # Errors
/// Missing or repeated elements, repeated ring sizes, ring sizes below
/// three, invalid atom properties or an invalid or overflowing scale.
///
/// ```
/// # #[cfg(feature = "smiles")] {
/// use molrs::io::smiles::SmilesIr;
/// use molrs::perceive::{RingBasis, perceive_atom_features};
/// let water = SmilesIr::parse("[H]O[H]").unwrap().to_atomistic().unwrap();
/// let table = perceive_atom_features(&water, &[1, 8], &[5, 6], 0.25, RingBasis::Relevant).unwrap();
/// assert_eq!(table.dim(), (3, 12));
/// assert_eq!((table[[1, 3]], table[[1, 4]]), (0.5, 0.5));
/// # }
/// ```
pub fn perceive_atom_features(
    mol: &Atomistic,
    elements: &[u8],
    ring_sizes: &[usize],
    degree_scale: F,
    ring_basis: RingBasis,
) -> Result<Array2<F>, MolRsError> {
    if elements.is_empty()
        || elements.iter().copied().collect::<HashSet<_>>().len() != elements.len()
    {
        return Err(MolRsError::validation(
            "expected unique elements in a nonempty vocabulary",
        ));
    }
    if ring_sizes.iter().any(|&n| n < 3)
        || ring_sizes.iter().copied().collect::<HashSet<_>>().len() != ring_sizes.len()
    {
        return Err(MolRsError::validation(
            "expected distinct ring sizes of at least three",
        ));
    }
    if !degree_scale.is_finite() || degree_scale <= 0. {
        return Err(MolRsError::validation(
            "expected a positive finite degree scale",
        ));
    }
    let numbers = mol.atomic_numbers();
    let charges = mol.formal_charges()?;
    let flags = aromatic_flags(mol)?;
    let top = mol.topology();
    let rings = match ring_basis {
        RingBasis::Relevant => perceive_relevant_rings(mol),
        RingBasis::Minimum => perceive_rings(mol),
    };
    let hybrid = perceive_hybridizations(mol);
    let start = elements.len();
    let last = start + 5 + ring_sizes.len();
    let mut result = Array2::zeros((mol.n_atoms(), last + 3));
    for (i, id) in mol.atom_ids().enumerate() {
        let mut row = result.row_mut(i);
        let index = elements
            .iter()
            .position(|&z| z == numbers[i])
            .ok_or_else(|| {
                MolRsError::validation(format!(
                    "element {} at atom {i} is outside the vocabulary",
                    numbers[i]
                ))
            })?;
        row[index] = 1.;
        let neighbors = top.neighbors(i);
        let degree = neighbors.len() as F * degree_scale;
        if !degree.is_finite() {
            return Err(MolRsError::validation("nonfinite scaled degree"));
        }
        row[start] = F::from(charges[i]);
        row[start + 1] = degree;
        row[start + 2] = neighbors.iter().filter(|&&j| numbers[j] == 1).count() as F * degree_scale;
        row[start + 3] = F::from(flags[i]);
        let sizes = rings.atom_ring_sizes(id);
        row[start + 4] = F::from(!sizes.is_empty());
        for (k, n) in ring_sizes.iter().enumerate() {
            row[start + 5 + k] = F::from(sizes.contains(n));
        }
        for (k, h) in [Hybridization::Sp, Hybridization::Sp2, Hybridization::Sp3]
            .into_iter()
            .enumerate()
        {
            row[last + k] = F::from(hybrid[i] == h);
        }
    }
    Ok(result)
}

/// One row per bond. The six columns indicate single, double, triple,
/// aromatic, conjugated and ring bonds. The first four use bond class
/// independent of the selected Kekulé form.
///
/// # Errors
/// A bond has unknown class.
///
/// ```
/// # #[cfg(feature = "smiles")] {
/// use molrs::io::smiles::SmilesIr;
/// use molrs::perceive::perceive_bond_features;
/// let mol = SmilesIr::parse("C#N").unwrap().to_atomistic().unwrap();
/// let table = perceive_bond_features(&mol).unwrap();
/// assert_eq!(table.dim(), (1, 6));
/// assert_eq!(table[[0, 2]], 1.);
/// # }
/// ```
pub fn perceive_bond_features(mol: &Atomistic) -> Result<Array2<F>, MolRsError> {
    let conjugated = perceive_conjugated_bonds(mol);
    let rings = perceive_relevant_rings(mol);
    let mut result = Array2::zeros((mol.n_bonds(), 6));
    for (i, (id, _)) in mol.bonds().enumerate() {
        let class = mol.bond_type(id)?;
        if class == BondOrder::Unknown {
            return Err(MolRsError::validation(format!("unknown class at bond {i}")));
        }
        result[[i, class.code() as usize - 1]] = 1.;
        result[[i, 4]] = F::from(conjugated[i]);
        result[[i, 5]] = F::from(rings.is_bond_in_ring(id));
    }
    Ok(result)
}

#[cfg(all(test, feature = "smiles"))]
mod tests {
    use super::*;
    use crate::io::smiles::SmilesIr;
    use crate::perceive::assign_kekule_bond_orders;

    #[test]
    fn explicit_hydrogen_counts_and_formal_charge_follow_atom_rows() {
        let mol = SmilesIr::parse("[H][O-]").unwrap().to_atomistic().unwrap();
        let a = perceive_atom_features(&mol, &[8, 1], &[], 0.25, RingBasis::Relevant).unwrap();
        assert_eq!(a.dim(), (2, 10));
        assert_eq!((a[[0, 1]], a[[1, 0]]), (1., 1.));
        assert_eq!((a[[0, 2]], a[[1, 2]]), (0., -1.));
        assert_eq!((a[[0, 4]], a[[1, 4]]), (0., 0.25));
        assert!(perceive_atom_features(&mol, &[8], &[], 1., RingBasis::Relevant).is_err());
        assert!(perceive_atom_features(&mol, &[8, 1], &[3, 3], 1., RingBasis::Minimum).is_err());
    }

    #[test]
    fn tied_bridges_can_belong_to_distinct_minimum_bases() {
        let mol = SmilesIr::parse("C1CC2CC1C2")
            .unwrap()
            .to_atomistic()
            .unwrap();
        let flags = |kind| perceive_atom_features(&mol, &[6], &[4, 5], 1., kind).unwrap();
        let all = flags(RingBasis::Relevant);
        let one = flags(RingBasis::Minimum);
        assert_eq!(all.column(6), one.column(6));
        assert_eq!((one.column(7).sum(), all.column(7).sum()), (5., 6.));
    }

    #[test]
    fn aromatic_ring_bonds_and_substituent_use_their_drawn_classes() {
        let mut mol = SmilesIr::parse("Cc1ccccc1")
            .unwrap()
            .to_atomistic()
            .unwrap();
        assert!(assign_kekule_bond_orders(&mut mol).unwrap());
        let a = perceive_atom_features(&mol, &[6], &[6, 5], 1., RingBasis::Relevant).unwrap();
        assert_eq!(
            a.row(0).to_vec(),
            [1., 0., 1., 0., 0., 0., 0., 0., 0., 0., 1.]
        );
        assert_eq!(
            a.row(1).to_vec(),
            [1., 0., 3., 0., 1., 1., 1., 0., 0., 1., 0.]
        );
        let b = perceive_bond_features(&mol).unwrap();
        assert_eq!(b.row(0).to_vec(), [1., 0., 0., 0., 0., 0.]);
        assert!(
            b.rows()
                .into_iter()
                .skip(1)
                .all(|r| r.to_vec() == [0., 0., 0., 1., 1., 1.])
        );
    }
}
