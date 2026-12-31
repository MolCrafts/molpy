//! Geometric connectivity for a finite, non-periodic molecule.

use crate::core::{Atomistic, MolRsError, Topology};
use crate::op::F;
use std::collections::BinaryHeap;

/// Build a bond graph from Cartesian coordinates (Å). Two atoms are
/// connected when their separation is at most `scale` times the sum of
/// their covalent radii. This non-periodic geometric criterion names
/// candidate bonds only. It does not infer charge, valence or bond order.
///
/// # Errors
///
/// Missing or non-finite coordinates, coincident sites, an element with
/// no positive covalent radius, or a non-positive or non-finite scale.
pub fn perceive_connectivity(mol: &Atomistic, scale: F) -> Result<Topology, MolRsError> {
    if !scale.is_finite() || scale <= 0.0 {
        return Err(MolRsError::validation(
            "connectivity needs a finite positive scale",
        ));
    }
    let mut pairs = Vec::new();
    visit_pairs(mol, |pair, squared, sum| {
        let threshold = scale * sum;
        if !(threshold * threshold).is_finite() {
            return Err(MolRsError::validation("invalid connectivity threshold"));
        }
        if squared <= threshold * threshold {
            pairs.push(pair);
        }
        Ok(())
    })?;
    let mut result = Topology::with_atoms(mol.n_atoms());
    result.add_bonds(&pairs);
    Ok(result)
}

/// Estimate a finite molecule's connectivity given its number of bonds.
///
/// Rank each distinct atom pair by distance divided by the sum of the
/// two covalent radii. Select the smallest `n_bonds` ratios, breaking
/// ties by the two atom rows. Output bonds are in lexicographic order.
/// This is a geometric proposal only. A known bond count does not
/// establish valence, bond order or an isomorphism to a template.
///
/// # Errors
/// A count larger than the number of pairs, missing or invalid coordinates,
/// coincident sites, or an element without a covalent radius.
///
/// ```
/// use molrs::{core::{Atomistic, Element, keys}, perceive::perceive_connectivity_by_count, props};
/// let mut mol = Atomistic::new();
/// for x in [0., 2., 2.75] {
///     mol.add_atom(props! {keys::ATOMIC_NUMBER => Element::H,
///         keys::X => x, keys::Y => 0., keys::Z => 0.}).unwrap();
/// }
/// let top = perceive_connectivity_by_count(&mol, 1).unwrap();
/// assert_eq!(top.bonds(), [[1, 2]]);
/// ```
pub fn perceive_connectivity_by_count(
    mol: &Atomistic,
    n_bonds: usize,
) -> Result<Topology, MolRsError> {
    let n = mol.n_atoms();
    if n_bonds > n.saturating_mul(n.saturating_sub(1)) / 2 {
        return Err(MolRsError::validation(
            "more bonds than distinct atom pairs",
        ));
    }
    // Keep at most n_bonds entries. For positive finite floats the unsigned
    // representation has the same order as the value.
    let mut best = BinaryHeap::new();
    visit_pairs(mol, |pair, squared, sum| {
        let key = ((squared.sqrt() / sum).to_bits(), pair);
        if best.len() < n_bonds {
            best.push(key);
        } else if let Some(mut last) = best.peek_mut()
            && key < *last
        {
            *last = key;
        }
        Ok(())
    })?;
    let mut edges: Vec<_> = best.into_iter().map(|(_, pair)| pair).collect();
    edges.sort_unstable();
    let mut top = Topology::with_atoms(n);
    top.add_bonds(&edges);
    Ok(top)
}

fn visit_pairs(
    mol: &Atomistic,
    mut visit: impl FnMut([usize; 2], F, F) -> Result<(), MolRsError>,
) -> Result<(), MolRsError> {
    let xyz = mol.coords()?;
    if !xyz.iter().all(|v| v.is_finite()) {
        return Err(MolRsError::validation("non-finite Cartesian coordinates"));
    }
    let radii = mol.covalent_radii()?;
    for i in 0..radii.len() {
        for j in i + 1..radii.len() {
            let squared: F = (0..3).map(|k| (xyz[[i, k]] - xyz[[j, k]]).powi(2)).sum();
            if !squared.is_finite() || squared == 0.0 {
                return Err(MolRsError::validation("invalid pair distance"));
            }
            visit([i, j], squared, radii[i] + radii[j])?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        core::{Element, keys},
        props,
    };
    #[test]
    fn connectivity_by_count_ranks_by_ratio_and_then_rows() {
        let mut mol = Atomistic::new();
        for (z, x) in [
            (Element::H, 0.),
            (Element::H, 1.),
            (Element::H, -1.),
            (Element::C, 5.),
            (Element::C, 6.5),
        ] {
            mol.add_atom(
                props! {keys::ATOMIC_NUMBER => z, keys::X => x, keys::Y => 0., keys::Z => 0.},
            )
            .unwrap();
        }
        let by_count = |k| perceive_connectivity_by_count(&mol, k).unwrap().bonds();
        assert!(by_count(0).is_empty());
        assert_eq!(by_count(1), [[3, 4]]);
        assert_eq!(by_count(2), [[0, 1], [3, 4]]);
        assert_eq!(by_count(3), [[0, 1], [0, 2], [3, 4]]);
        assert_eq!(by_count(10).len(), 10);
        assert!(perceive_connectivity_by_count(&mol, usize::MAX).is_err());
        assert_eq!(mol.n_bonds(), 0);
        mol.add_atom(
            props! {keys::ATOMIC_NUMBER => 0_i32, keys::X => 0., keys::Y => 0., keys::Z => 7.},
        )
        .unwrap();
        assert!(perceive_connectivity_by_count(&mol, 1).is_err());
    }

    #[test]
    fn disconnected_and_scale_dependent_geometry() {
        let mut m = Atomistic::new();
        for x in [0., 0.96, 1.98, 9.] {
            m.add_atom(
                props! {keys::ATOMIC_NUMBER=>Element::H, keys::X=>x,keys::Y=>0.,keys::Z=>0.},
            )
            .unwrap();
        }
        let graph = perceive_connectivity(&m, 1.6).unwrap();
        assert_eq!(graph.bonds(), [[0, 1]]);
        assert_eq!(graph.n_components(), 3);
        assert_eq!(
            perceive_connectivity(&m, 1.7).unwrap().bonds(),
            [[0, 1], [1, 2]]
        );
        assert_eq!(m.n_bonds(), 0);
        assert!(perceive_connectivity(&m, 0.).is_err());
        assert!(perceive_connectivity(&m, F::NAN).is_err());
        m.add_atom(props! {keys::ATOMIC_NUMBER=>Element::O, keys::X=>0.,keys::Y=>0.,keys::Z=>0.})
            .unwrap();
        assert!(perceive_connectivity(&m, 1.25).is_err());
    }
}
