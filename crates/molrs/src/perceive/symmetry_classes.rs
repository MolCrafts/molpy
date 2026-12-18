//! Topological symmetry classes: which atoms the bare connectivity cannot tell apart.
//!
//! The partition is colour refinement on the element-labelled graph with bond
//! orders and formal charges erased, the partition RDKit's
//! `CanonicalRankAtoms(breakTies=False)` gives on a molecule whose bonds were
//! all set single and whose charges were all set to zero. The two oxygens of a
//! carboxylate, written `C(=O)[O-]`, fall in one class; so do the three
//! hydrogens of a methyl group. A force field that must give such atoms one
//! parameter averages over these classes.
//!
//! Each atom starts from its element, isotope, degree, a declared implicit
//! hydrogen count and the number of its bonds that lie in a ring. Every seed is
//! invariant under the molecule's automorphisms, so no seed can split a true
//! symmetry class. The number of SSSR rings through an atom is *not* such an
//! invariant: on a bridged system the SSSR keeps some of a set of equivalent
//! rings and drops the rest (bicyclo[2.2.2]octane keeps two of its three six-rings), so
//! seeding with it splits equivalent bridges apart. Each round replaces an atom's colour by its colour and the sorted multiset
//! of its neighbours' colours, until the number of classes stops growing.
//! Colours are ranks of the signatures, never hashes, so two classes never
//! merge by collision.

use std::collections::{BTreeMap, BTreeSet};

use crate::core::{Atomistic, MolRsError, Topology, keys};

use super::rings::{ring_bond_mask, saturating_i32};
use super::valence::atomic_number;

/// Every atom's class, in atom-table order: the row of the class's first member.
///
/// Two atoms share a value iff they fall in one class, and the value is a row of
/// the atom table, so it is itself an atom of the class. Isotope labels
/// distinguish sites and their neighborhoods. Atom map numbers, formal
/// charges, stereochemistry and bond orders do not participate.
pub fn perceive_symmetry_classes(mol: &Atomistic) -> Vec<usize> {
    refine(mol, false)
}

/// Dense, row-independent ranks for selecting reference atoms on a molecular graph.
///
/// Start with the explicit degree, atomic number, isotope and declared hydrogen
/// count. Refine tied groups by the ranks of their neighbours in descending
/// order, processing the highest pending group first. Break remaining ties
/// by the number of incident ring bonds and propagate any new distinctions.
/// This preserves the ties of [`perceive_symmetry_classes`] without using
/// row numbers to order the groups. Charges, bond classes, atom maps,
/// stereochemistry and coordinates do not enter the ordering.
///
/// The returned ranks start at zero. Unlike the first rows returned by
/// [`perceive_symmetry_classes`], they can be compared across a renumbering.
/// As with other colour refinements, equality alone does not prove an
/// automorphism.
///
/// ```
/// # #[cfg(feature = "smiles")] {
/// use molrs::io::smiles::SmilesIr;
/// use molrs::perceive::perceive_symmetry_ranks;
/// let mol = SmilesIr::parse("CC(=O)[O-]").unwrap().to_atomistic().unwrap();
/// assert_eq!(perceive_symmetry_ranks(&mol), [0, 2, 1, 1]);
/// # }
/// ```
pub fn perceive_symmetry_ranks(mol: &Atomistic) -> Vec<usize> {
    let n = mol.n_atoms();
    let topology = mol.topology();
    let adjacent: Vec<_> = (0..n).map(|i| topology.neighbors(i)).collect();
    let mut seeds = BTreeMap::new();
    for (i, (_, atom)) in mol.atoms().enumerate() {
        let seed = (
            adjacent[i].len(),
            atomic_number(&atom),
            atom.get_int(keys::ISOTOPE).unwrap_or(0),
            atom.get_int(keys::H_COUNT).unwrap_or(0),
        );
        seeds.entry(seed).or_insert_with(Vec::new).push(i);
    }
    // Each class owns a contiguous interval as wide as its population. A
    // split subdivides this interval without changing any other class's rank.
    let mut classes = vec![Vec::new(); n];
    let mut label = vec![0; n];
    let mut pending = BTreeSet::new();
    let mut start = 0;
    for members in seeds.into_values() {
        for &i in &members {
            label[i] = start;
        }
        if members.len() > 1 {
            pending.insert(start);
        }
        classes[start] = members;
        start += classes[start].len();
    }
    propagate_ranks(
        &adjacent,
        &mut classes,
        &mut label,
        &vec![0; n],
        &mut pending,
    );
    // Degree and neighbour ranks alone cannot always tell a path inside
    // a ring from a linker. Use cyclic edges only to refine residual ties,
    // preserving comparisons already settled by the neighbourhood.
    let cyclic = ring_bond_counts(&topology);
    for (first, group) in classes.iter().enumerate() {
        if group.iter().any(|&i| cyclic[i] != cyclic[group[0]]) {
            pending.insert(first);
        }
    }
    propagate_ranks(&adjacent, &mut classes, &mut label, &cyclic, &mut pending);
    for (rank, members) in classes.iter().filter(|group| !group.is_empty()).enumerate() {
        for &i in members {
            label[i] = rank;
        }
    }
    label
}

fn ring_bond_counts(topology: &Topology) -> Vec<usize> {
    let mut counts = vec![0; topology.n_atoms()];
    for ([a, b], cyclic) in topology.bonds().into_iter().zip(ring_bond_mask(topology)) {
        if cyclic {
            counts[a] += 1;
            counts[b] += 1;
        }
    }
    counts
}

fn propagate_ranks(
    adjacent: &[Vec<usize>],
    classes: &mut [Vec<usize>],
    label: &mut [usize],
    cyclic: &[usize],
    pending: &mut BTreeSet<usize>,
) {
    while let Some(first) = pending.pop_last() {
        let mut split = BTreeMap::new();
        for &i in &classes[first] {
            let mut around: Vec<_> = adjacent[i].iter().map(|&j| label[j]).collect();
            around.sort_unstable_by(|a, b| b.cmp(a));
            split
                .entry((cyclic[i], around))
                .or_insert_with(Vec::new)
                .push(i);
        }
        if split.len() == 1 {
            continue;
        }
        let mut start = first;
        for members in split.into_values() {
            for &i in &members {
                label[i] = start;
            }
            classes[start] = members;
            start += classes[start].len();
        }
        // Only neighbours of atoms whose label changed need another pass.
        for members in &classes[first + 1..start] {
            for &i in members {
                for &j in &adjacent[i] {
                    if classes[label[j]].len() > 1 {
                        pending.insert(label[j]);
                    }
                }
            }
        }
    }
}

/// Refine the colour classes of a graph including bond classes and formal
/// charges. Each value is the first atom-table row in its class.
///
/// This separates, for example, the differently charged oxygens of a
/// localized carboxylate. An aromatic bond uses its class, so a choice
/// between alternating Kekulé structures cannot split a ring. Atom maps,
/// coordinates and stereochemical labels are ignored. As with
/// [`perceive_symmetry_classes`], colour refinement is not an automorphism
/// search.
pub fn perceive_chemical_classes(mol: &Atomistic) -> Vec<usize> {
    refine(mol, true)
}

fn refine(mol: &Atomistic, chemistry: bool) -> Vec<usize> {
    let colours = colours(mol, chemistry);
    let mut first: BTreeMap<usize, usize> = BTreeMap::new();
    (0..colours.len())
        .map(|i| *first.entry(colours[i]).or_insert(i))
        .collect()
}

pub(super) fn colours(mol: &Atomistic, chemistry: bool) -> Vec<usize> {
    let rows = mol.atom_table();
    let ids: Vec<_> = mol.atom_ids().collect();
    let n = ids.len();
    let mut adjacency = vec![Vec::new(); n];
    for (id, bond) in mol.bonds() {
        if let (Some(i), Some(j)) = (rows.row(bond.nodes[0]), rows.row(bond.nodes[1])) {
            let order = if chemistry {
                mol.bond_type(id).expect("a live bond").code()
            } else {
                0
            };
            adjacency[i].push((order, j));
            adjacency[j].push((order, i));
        }
    }
    let ring_bonds = ring_bond_counts(&mol.topology());
    let seeds: Vec<_> = mol
        .atoms()
        .enumerate()
        .map(|(row, (id, atom))| {
            let declared_h = if chemistry {
                super::valence::n_implicit_hydrogens(mol, id).map_or(-1, |n| n as i32)
            } else {
                atom.get_int(keys::H_COUNT).unwrap_or(0)
            };
            (
                atomic_number(&atom),
                adjacency[row].len(),
                declared_h,
                ring_bonds[row],
                if chemistry { atom.formal_charge() } else { 0 },
                atom.get_int(keys::ISOTOPE).unwrap_or(0),
            )
        })
        .collect();
    let mut colours = ranks(&seeds);
    let mut n_classes = count(&colours);
    loop {
        let signatures: Vec<_> = (0..n)
            .map(|i| {
                let mut around: Vec<_> = adjacency[i]
                    .iter()
                    .map(|&(order, j)| (order, colours[j]))
                    .collect();
                around.sort_unstable();
                (colours[i], around)
            })
            .collect();
        let refined = ranks(&signatures);
        let refined_classes = count(&refined);
        colours = refined;
        if refined_classes == n_classes {
            break;
        }
        n_classes = refined_classes;
    }
    colours
}

/// Perceive symmetry classes and write them onto `mol`, in place: every atom
/// receives a [`keys::SYMMETRY_CLASS`], the atom-table row of its class's first
/// member.
pub fn assign_symmetry_classes(mol: &mut Atomistic) -> Result<(), MolRsError> {
    let classes = perceive_symmetry_classes(mol);
    let ids: Vec<_> = mol.atom_ids().collect();
    for (id, class) in ids.into_iter().zip(classes) {
        mol.set_atom(id, keys::SYMMETRY_CLASS, saturating_i32(class))?;
    }
    Ok(())
}

/// Dense ranks of `values`: equal values share a rank, ranks follow the order.
fn ranks<T: Ord + Clone>(values: &[T]) -> Vec<usize> {
    let mut order: BTreeMap<T, usize> = BTreeMap::new();
    for value in values {
        order.entry(value.clone()).or_insert(0);
    }
    for (rank, slot) in order.values_mut().enumerate() {
        *slot = rank;
    }
    values.iter().map(|value| order[value]).collect()
}

/// Number of distinct values.
fn count(colours: &[usize]) -> usize {
    let mut seen = colours.to_vec();
    seen.sort_unstable();
    seen.dedup();
    seen.len()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{Element, NodeId, Props};
    use crate::props;

    #[test]
    #[cfg(feature = "smiles")]
    fn chemical_classes_distinguish_localized_bond_orders_but_ignore_maps() {
        let mol = crate::io::smiles::SmilesIr::parse("CC(=O)[O-]")
            .unwrap()
            .to_atomistic()
            .unwrap();
        let bare = perceive_symmetry_classes(&mol);
        let chemical = perceive_chemical_classes(&mol);
        assert_eq!(bare[2], bare[3]);
        assert_ne!(chemical[2], chemical[3]);
        let ring = crate::io::smiles::SmilesIr::parse("[cH:1]1[cH:2]cccc1")
            .unwrap()
            .to_atomistic()
            .unwrap();
        let classes = perceive_chemical_classes(&super::super::add_hydrogens(&ring).unwrap());
        assert_eq!(&classes[..6], &[0; 6]);
        assert_eq!(&classes[6..], &[6; 6]);
    }

    fn atom(el: Element) -> Props {
        props! { keys::ATOMIC_NUMBER => el }
    }

    /// A molecule from elements and bonds `(i, j, bond_number)`.
    fn molecule(elements: &[Element], bonds: &[(usize, usize, i32)]) -> (Atomistic, Vec<NodeId>) {
        let mut mol = Atomistic::new();
        let ids: Vec<NodeId> = elements
            .iter()
            .map(|&el| mol.add_atom(atom(el)).unwrap())
            .collect();
        for &(i, j, order) in bonds {
            mol.add_bond(ids[i], ids[j], props! { keys::BOND_NUMBER => order })
                .unwrap();
        }
        (mol, ids)
    }

    #[test]
    fn symmetry_ranks_propagate_across_ties_and_ignore_row_order() {
        use Element::{C, F, O};
        let chain = [(0, 1, 1), (1, 2, 1), (2, 3, 1), (3, 4, 1), (4, 5, 1)];
        let (forward, _) = molecule(&[F, C, C, C, C, O], &chain);
        let (backward, _) = molecule(&[O, C, C, C, C, F], &chain);
        let (symmetric, _) = molecule(&[F, C, C, C, C, F], &chain);
        assert_eq!(perceive_symmetry_ranks(&forward), [1, 3, 5, 4, 2, 0]);
        assert_eq!(perceive_symmetry_ranks(&backward), [0, 2, 4, 5, 3, 1]);
        assert_eq!(perceive_symmetry_ranks(&symmetric), [0, 1, 2, 2, 1, 0]);
        assert!(perceive_symmetry_ranks(&Atomistic::new()).is_empty());
    }

    #[test]
    fn symmetry_ranks_separate_ring_atoms_from_an_equally_coordinated_linker() {
        // Two triangles connected by a path with two inner vertices.
        // Each two-coordinate carbon sees one two- and one three-coordinate
        // neighbour. Ring membership distinguishes the linker.
        let bonds = [
            (0, 1, 1),
            (1, 2, 1),
            (2, 0, 1),
            (2, 3, 1),
            (3, 4, 1),
            (4, 5, 1),
            (5, 6, 1),
            (6, 7, 1),
            (7, 5, 1),
        ];
        let (mol, _) = molecule(&[Element::C; 8], &bonds);
        assert_eq!(perceive_symmetry_ranks(&mol), [1, 1, 2, 0, 0, 2, 1, 1]);
    }

    #[test]
    fn a_carboxylates_oxygens_share_a_class_whatever_the_bond_orders() {
        // Acetate, written CH3-C(=O)-O(-): C0 C1 O2 O3 H4 H5 H6.
        let (mut mol, ids) = molecule(
            &[
                Element::C,
                Element::C,
                Element::O,
                Element::O,
                Element::H,
                Element::H,
                Element::H,
            ],
            &[
                (0, 1, 1),
                (1, 2, 2),
                (1, 3, 1),
                (0, 4, 1),
                (0, 5, 1),
                (0, 6, 1),
            ],
        );
        mol.set_atom(ids[3], keys::FORMAL_CHARGE, -1_i32).unwrap();
        assert_eq!(perceive_symmetry_classes(&mol), vec![0, 1, 2, 2, 4, 4, 4]);
    }

    #[test]
    fn isotope_labels_split_the_attached_groups_but_maps_do_not() {
        let (mut mol, ids) = molecule(
            &[Element::H, Element::C, Element::C, Element::H],
            &[(0, 1, 1), (1, 2, 1), (2, 3, 1)],
        );
        mol.set_atom(ids[0], keys::ATOM_MAP, 1_i32).unwrap();
        assert_eq!(perceive_symmetry_classes(&mol), [0, 1, 1, 0]);
        mol.set_atom(ids[0], keys::ISOTOPE, 2_i32).unwrap();
        assert_eq!(perceive_symmetry_classes(&mol), [0, 1, 2, 3]);
        mol.set_atom(ids[3], keys::ISOTOPE, 2_i32).unwrap();
        assert_eq!(perceive_symmetry_classes(&mol), [0, 1, 1, 0]);
    }

    #[test]
    fn ring_skeletons_split_by_distance_from_the_junction() {
        // Decalin's carbon skeleton (two fused 6-rings) and bicyclopentyl's (two
        // 5-rings joined by a bond): junction, next to the junction, the rest.
        let decalin = [
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 4),
            (4, 5),
            (5, 0),
            (5, 6),
            (6, 7),
            (7, 8),
            (8, 9),
            (9, 0),
        ];
        let joined = [
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 4),
            (4, 0),
            (0, 5),
            (5, 6),
            (6, 7),
            (7, 8),
            (8, 9),
            (9, 5),
        ];
        let carbons = [Element::C; 10];
        let with = |bonds: &[(usize, usize)]| {
            let b: Vec<_> = bonds.iter().map(|&(i, j)| (i, j, 1)).collect();
            molecule(&carbons, &b).0
        };
        let fused = perceive_symmetry_classes(&with(&decalin));
        let bridged = perceive_symmetry_classes(&with(&joined));
        assert_eq!(fused, vec![0, 1, 2, 2, 1, 0, 1, 2, 2, 1]);
        assert_eq!(bridged, vec![0, 1, 2, 2, 1, 0, 1, 2, 2, 1]);
    }

    #[test]
    fn bicyclooctanes_three_bridges_share_a_class_although_the_sssr_drops_a_ring() {
        // Bicyclo[2.2.2]octane: bridgeheads C0 and C1; bridges C2-C3, C4-C5, C6-C7.
        // Its three six-rings are equivalent and its SSSR holds two of them, so
        // one bridge lies in two SSSR rings and the other two in one.
        let bonds = [
            (0, 2, 1),
            (2, 3, 1),
            (3, 1, 1),
            (0, 4, 1),
            (4, 5, 1),
            (5, 1, 1),
            (0, 6, 1),
            (6, 7, 1),
            (7, 1, 1),
        ];
        let (mol, _) = molecule(&[Element::C; 8], &bonds);
        assert_eq!(
            perceive_symmetry_classes(&mol),
            vec![0, 0, 2, 2, 2, 2, 2, 2]
        );
    }

    #[test]
    fn assign_writes_the_class_row_on_every_atom() {
        let (mut mol, ids) = molecule(
            &[Element::O, Element::H, Element::H],
            &[(0, 1, 1), (0, 2, 1)],
        );
        assign_symmetry_classes(&mut mol).unwrap();
        let class = |id| {
            mol.get_atom(id)
                .unwrap()
                .get_int(keys::SYMMETRY_CLASS)
                .unwrap()
        };
        assert_eq!((class(ids[0]), class(ids[1]), class(ids[2])), (0, 1, 1));
    }
}
