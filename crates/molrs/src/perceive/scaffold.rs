//! The ring-and-linker framework of a molecular graph.

use crate::core::{Atomistic, BondNumber, BondOrder, MolRsError, NodeId};
use std::collections::{HashMap, VecDeque};

use super::features::aromatic_flags;
use super::valence::atomic_number;

/// Atoms of the Bemis–Murcko scaffold, in the original atom-table order.
///
/// Prune terminal branches to leave cycles and the paths joining them,
/// then retain exocyclic atoms multiply bonded directly to that framework.
/// Hydrogens never belong. An acyclic component contributes no atoms.
/// This selection leaves valence, charge and stereo unchanged. The
/// returned handles belong to the input molecule.
///
/// # Examples
///
/// A methyl substituent on a benzene ring leaves the six ring atoms.
///
/// ```
/// # #[cfg(feature = "smiles")] {
/// use molrs::io::smiles::SmilesIr;
/// use molrs::perceive::perceive_scaffold;
/// let mol = SmilesIr::parse("Cc1ccccc1").unwrap().to_atomistic().unwrap();
/// assert_eq!(perceive_scaffold(&mol).len(), 6);
/// # }
/// ```
pub fn perceive_scaffold(mol: &Atomistic) -> Vec<NodeId> {
    let topo = mol.topology();
    let atoms: Vec<_> = mol.atoms().collect();
    let heavy: Vec<_> = atoms.iter().map(|(_, a)| atomic_number(a) > 1).collect();
    let mut degree: Vec<_> = (0..atoms.len())
        .map(|i| topo.neighbors(i).iter().filter(|&&j| heavy[j]).count())
        .collect();
    let mut core = heavy.clone();
    let mut leaves: VecDeque<_> = (0..atoms.len())
        .filter(|&i| core[i] && degree[i] < 2)
        .collect();
    while let Some(i) = leaves.pop_front() {
        core[i] = false;
        for j in topo.neighbors(i) {
            if core[j] {
                degree[j] -= 1;
                if degree[j] == 1 {
                    leaves.push_back(j);
                }
            }
        }
    }
    let mut selected = core.clone();
    let rows = mol.atom_table();
    for (id, bond) in mol.bonds() {
        let [i, j] = [bond.nodes[0], bond.nodes[1]]
            .map(|node| rows.row(node).expect("bond endpoints are live"));
        if core[i] != core[j]
            && heavy[i]
            && heavy[j]
            && matches!(
                mol.bond_number(id).expect("a live bond"),
                BondNumber::Double | BondNumber::Triple | BondNumber::Quadruple
            )
        {
            selected[i] = true;
            selected[j] = true;
        }
    }
    atoms
        .into_iter()
        .enumerate()
        .filter_map(|(i, (id, _))| selected[i].then_some(id))
        .collect()
}

/// Canonical, stereochemistry-independent scaffold labels and connectivity.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub struct ScaffoldSignature {
    /// Atomic number, integer formal charge and aromaticity in canonical order.
    pub atoms: Vec<(u8, i32, bool)>,
    /// Sorted pairs of canonical rows (lower first), with the bond class code.
    pub bonds: Vec<(usize, usize, u32)>,
}

/// Canonicalize the graph induced by [`perceive_scaffold`].
///
/// Atom maps, isotopes, coordinates, implicit hydrogen counts, stereochemistry
/// and the phase of an aromatic Kekulé structure do not enter the result.
/// The caller should assign aromaticity first. If the scaffold is empty,
/// `acyclic_heavy` selects the graph without hydrogen atoms, keeping all
/// atoms when only hydrogens were drawn. Otherwise the signature is empty.
///
/// # Errors
/// Invalid subgraph, charges, aromatic flags or unknown bond class.
///
/// ```
/// # #[cfg(feature = "smiles")] {
/// use molrs::io::smiles::SmilesIr;
/// use molrs::perceive::perceive_scaffold_signature;
/// let mol = SmilesIr::parse("CC1CC1").unwrap().to_atomistic().unwrap();
/// let key = perceive_scaffold_signature(&mol, false).unwrap();
/// assert_eq!(key.atoms, vec![(6, 0, false); 3]);
/// assert_eq!(key.bonds, [(0, 1, 1), (0, 2, 1), (1, 2, 1)]);
/// # }
/// ```
pub fn perceive_scaffold_signature(
    mol: &Atomistic,
    acyclic_heavy: bool,
) -> Result<ScaffoldSignature, MolRsError> {
    let mut selected = perceive_scaffold(mol);
    if selected.is_empty() && acyclic_heavy {
        selected.extend(
            mol.atoms()
                .filter_map(|(id, atom)| (atomic_number(&atom) != 1).then_some(id)),
        );
        if selected.is_empty() {
            selected.extend(mol.atom_ids());
        }
    }
    if selected.is_empty() {
        return Ok(ScaffoldSignature::default());
    }
    let (graph, _) = mol.induced_subgraph(&selected)?;
    let numbers = graph.atomic_numbers();
    let charges = graph.formal_charges()?;
    let aromatic = aromatic_flags(&graph)?;
    let table = graph.atom_table();
    let mut inverse = HashMap::with_capacity(graph.n_atoms());
    let mut atoms = Vec::with_capacity(graph.n_atoms());
    for id in graph.delocalized_order() {
        let i = table.row(id).expect("a live atom");
        inverse.insert(id, atoms.len());
        atoms.push((numbers[i], charges[i], aromatic[i]));
    }
    let mut bonds = Vec::with_capacity(graph.n_bonds());
    for (id, bond) in graph.bonds() {
        let (i, j) = (inverse[&bond.nodes[0]], inverse[&bond.nodes[1]]);
        let class = graph.bond_type(id)?;
        if class == BondOrder::Unknown {
            return Err(MolRsError::validation("unknown bond class in scaffold"));
        }
        bonds.push((i.min(j), i.max(j), class.code()));
    }
    bonds.sort_unstable();
    Ok(ScaffoldSignature { atoms, bonds })
}

#[cfg(all(test, feature = "smiles"))]
mod tests {
    use super::*;
    use crate::io::smiles::SmilesIr;
    use crate::perceive::add_hydrogens;

    #[test]
    fn signature_ignores_branches_and_maps_but_keeps_exocyclic_bonds() {
        let key = |s, heavy| {
            let mol = SmilesIr::parse(s).unwrap().to_atomistic().unwrap();
            perceive_scaffold_signature(&mol, heavy).unwrap()
        };
        assert_eq!(key("[CH3:5]C1CC1", false), key("C1(O)CC1", false));
        assert_ne!(key("O=C1CC1", true), key("OC1CC1", true));
        assert_eq!(key("CCO", false), ScaffoldSignature::default());
        assert_eq!(key("CCO", true), key("[H]OCC", true));
        assert_ne!(key("CCO", true), key("CC[O-]", true));
    }

    #[test]
    fn pruning_retains_linkers_and_only_the_first_exocyclic_atom() {
        for (s, rows) in [
            ("CC(=O)N", vec![]),
            ("CC1CC1", vec![1, 2, 3]),
            ("O=C1CC1", vec![0, 1, 2, 3]),
            ("CC=C1CC1", vec![1, 2, 3, 4]),
            ("C1CC1CC(C)C1CC1", vec![0, 1, 2, 3, 4, 6, 7, 8]),
            ("CCC.C1CC1", vec![3, 4, 5]),
        ] {
            let mol = SmilesIr::parse(s).unwrap().to_atomistic().unwrap();
            for g in [&mol, &add_hydrogens(&mol).unwrap()] {
                let table = g.atom_table();
                let found: Vec<_> = perceive_scaffold(g)
                    .into_iter()
                    .map(|id| table.row(id).unwrap())
                    .collect();
                assert_eq!(found, rows, "{s}");
            }
        }
    }
}
