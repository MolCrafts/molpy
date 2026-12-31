//! MMFF94 aromaticity perception, and the topology snapshot it runs on.
//!
//! [`MmffTopology`] is the immutable per-atom / per-bond snapshot every MMFF
//! pass reads (ported, data-flow only, from the per-atom queries RDKit's
//! `AtomTyper.cpp` makes on an `ROMol`: `getAtomicNum`, `getDegree`,
//! `getTotalDegree`, `getFormalCharge`, `getBondBetweenAtoms`,
//! `getValence(EXPLICIT) + getNumImplicitHs()`, plus the derived
//! Kekulé/SSSR/aromaticity flags and the hybridization [`super::perceive_hybridizations`]
//! derives; RDKit `Code/GraphMol/ForceFieldHelpers/MMFF/AtomTyper.cpp` and
//! `Code/GraphMol/ConjugHybrid.cpp`, BSD-3, RDKit contributors).
//!
//! [`set_mmff_aromaticity`] is a faithful port of
//! `RDKit::MolOps::setMMFFAromaticity` (`Code/GraphMol/Aromaticity.cpp`,
//! BSD-3, RDKit contributors). It walks every SSSR ring and counts pi
//! electrons (2 per ring double bond, +1 per exocyclic double bond to an
//! aromatic neighbour, +2 for a 5-ring carrying N/O/divalent-S with no
//! exocyclic double bond and an odd ring size). A ring whose pi count
//! satisfies the 4n+2 Hückel rule and contains only sp2 carbon / nitrogen is
//! flagged aromatic; its ring bonds are promoted to the aromatic bond class.
//! The outer `while` loop iterates until no further atoms are marked, so
//! fused systems converge. The output is a new snapshot (the input is left
//! untouched).
//!
//! MMFF's typifier (`ff::typifier`, MMFF94 / MMFF94s) is the consumer; the
//! perception itself is chemistry and lives here.

// The ring loop indexes several parallel per-ring arrays by ring index,
// mirroring the C++ `for (i = 0; i < atomRings.size(); ++i)` structure.
#![allow(clippy::needless_range_loop)]

use std::collections::HashMap;

use crate::core::Element;
use crate::core::NeighborKinds;
use crate::core::{Atomistic, BondNumber, BondOrder, NodeId};
use crate::perceive::Hybridization;
use crate::perceive::{RingSet, perceive_rings};

use super::valence::atomic_number;

/// The bond class MMFF perceives against, from a localized bond number.
///
/// MMFF assigns its own aromatic classes after counting localized π bonds.
/// It reads an unknown non-aromatic or quadruple bond as single or triple.
fn class_of_number(n: BondNumber) -> BondOrder {
    match n {
        BondNumber::Triple | BondNumber::Quadruple => BondOrder::Triple,
        BondNumber::Double => BondOrder::Double,
        BondNumber::Single | BondNumber::Unknown => BondOrder::Single,
    }
}

/// Immutable per-atom / per-bond snapshot used by all MMFF passes.
#[derive(Debug, Clone)]
#[doc(hidden)]
pub struct MmffTopology {
    /// Atom ids in stable iteration order (this defines the public index).
    pub(crate) atom_ids: Vec<NodeId>,
    /// atom id -> dense index into `atom_ids`.
    idx_of: HashMap<NodeId, usize>,
    /// atomic number per atom index.
    pub atno: Vec<u8>,
    /// formal charge per atom index (from `"formal_charge"` prop, default 0).
    pub formal_charge: Vec<i32>,
    /// neighbor atom indices per atom index.
    pub nbrs: Vec<Vec<usize>>,
    /// bond order to each neighbor (parallel to `nbrs`); ring bonds become
    /// `Aromatic` after aromaticity perception.
    pub nbr_order: Vec<Vec<BondOrder>>,
    /// kekulé bond order to each neighbor (parallel to `nbrs`); never rewritten
    /// by aromaticity, so total-bond-order tests stay correct.
    pub(crate) nbr_kekule: Vec<Vec<BondOrder>>,
    /// SSSR ring info.
    pub rings: RingSet,
    /// rings expressed as dense atom indices (parallel to `rings.rings()`).
    pub ring_idx: Vec<Vec<usize>>,
    /// MMFF aromatic flag per atom (set by [`set_mmff_aromaticity`]).
    pub is_aromatic: Vec<bool>,
    /// MMFF aromatic flag per ring (parallel to `ring_idx`).
    pub(crate) ring_aromatic: Vec<bool>,
    /// RDKit hybridization per atom ([`crate::perceive::perceive_hybridizations`]),
    /// read by MMFF aromaticity to reject non-sp² ring carbon and nitrogen.
    pub(crate) hybridization: Vec<Hybridization>,
}

impl MmffTopology {
    /// Build the snapshot from an [`Atomistic`] molecule.
    ///
    /// MMFF types a molecule whose hydrogens are all drawn: the snapshot's
    /// degrees and valences count bonds only.
    ///
    /// Returns an error naming the atom for a wildcard atom (`atomic_number`
    /// 0), which names no element MMFF could type, and for one that carries
    /// hydrogens the graph does not draw ([`n_implicit_hydrogens`](crate::perceive::n_implicit_hydrogens)
    /// above zero): run `add_hydrogens` first. Unnumbered aromatic systems must
    /// admit a Kekulé assignment.
    #[doc(hidden)]
    pub fn build(mol: &Atomistic) -> Result<Self, String> {
        // A graph from an aromatic file may carry only the class. Localize
        // those bonds on a private copy before querying valence or hybridization.
        let mut needs_assignment = false;
        for (b, _) in mol.bonds() {
            if mol.bond_type(b).map_err(|e| e.to_string())?.is_aromatic()
                && mol.bond_number(b).map_err(|e| e.to_string())? == BondNumber::Unknown
            {
                needs_assignment = true;
                break;
            }
        }
        let mut localized;
        let mol = if needs_assignment {
            localized = mol.clone();
            if !crate::perceive::assign_kekule_bond_orders(&mut localized)
                .map_err(|e| e.to_string())?
            {
                return Err("MMFF requires a legal Kekulé assignment for aromatic bonds".into());
            }
            &localized
        } else {
            mol
        };
        let atom_ids: Vec<NodeId> = mol.atom_ids().collect();
        for (i, &id) in atom_ids.iter().enumerate() {
            if let Some(n) = crate::perceive::n_implicit_hydrogens(mol, id)
                && n > 0
            {
                return Err(format!(
                    "atom {i} carries {n} hydrogen(s) the graph does not draw; MMFF types \
                     explicit hydrogens only — add them first (perceive::add_hydrogens)"
                ));
            }
        }
        // A snapshot's own index (it outlives no edit of `mol`).
        let idx_of: HashMap<NodeId, usize> = atom_ids
            .iter()
            .enumerate()
            .map(|(i, &id)| (id, i))
            .collect();

        let n = atom_ids.len();
        let mut atno = vec![0u8; n];
        let mut formal_charge = vec![0i32; n];
        let mut nbrs = vec![Vec::new(); n];
        let mut nbr_kekule = vec![Vec::new(); n];

        for (i, &id) in atom_ids.iter().enumerate() {
            let atom = mol.get_atom(id).map_err(|e| e.to_string())?;
            let el = Element::by_number(atomic_number(&atom)).ok_or_else(|| {
                format!("atom {i} is the wildcard '*', which names no element MMFF types")
            })?;
            atno[i] = el.z();
            formal_charge[i] = atom.formal_charge();
            for (nbr_id, bid) in mol.neighbors(id, NeighborKinds::BONDS) {
                let j = idx_of[&nbr_id];
                let kekule = class_of_number(mol.bond_number(bid).map_err(|e| e.to_string())?);
                nbrs[i].push(j);
                nbr_kekule[i].push(kekule);
            }
        }

        let rings = perceive_rings(mol);
        let ring_idx: Vec<Vec<usize>> = rings
            .rings()
            .iter()
            .map(|r| r.iter().map(|id| idx_of[id]).collect())
            .collect();
        let ring_aromatic = vec![false; ring_idx.len()];

        Ok(Self {
            atom_ids,
            idx_of,
            atno,
            formal_charge,
            nbrs,
            // Only the MMFF ring pass promotes bonds to aromatic. Rings
            // excluded by this model retain their single and double bonds.
            nbr_order: nbr_kekule.clone(),
            nbr_kekule,
            rings,
            ring_idx,
            is_aromatic: vec![false; n],
            ring_aromatic,
            hybridization: crate::perceive::perceive_hybridizations(mol),
        })
    }

    /// Number of atoms.
    #[doc(hidden)]
    pub fn n_atoms(&self) -> usize {
        self.atom_ids.len()
    }

    /// `NodeId` for a dense atom index.
    #[doc(hidden)]
    pub fn id(&self, i: usize) -> NodeId {
        self.atom_ids[i]
    }

    /// RDKit `getDegree()`: number of explicit (heavy + H) neighbors.
    ///
    /// [`build`](Self::build) refuses undrawn hydrogens, so this equals
    /// `getTotalDegree()` as well.
    #[doc(hidden)]
    pub fn degree(&self, i: usize) -> usize {
        self.nbrs[i].len()
    }

    /// RDKit `getTotalDegree()`: `degree`, every hydrogen being drawn
    /// ([`build`](Self::build)).
    #[doc(hidden)]
    pub fn total_degree(&self, i: usize) -> usize {
        self.degree(i)
    }

    /// Bond order between atoms `i` and `j` if bonded.
    #[doc(hidden)]
    pub fn bond_order(&self, i: usize, j: usize) -> Option<BondOrder> {
        self.nbrs[i]
            .iter()
            .position(|&k| k == j)
            .map(|p| self.nbr_order[i][p])
    }

    /// RDKit `getValence(EXPLICIT) + getNumImplicitHs()` — the total bond
    /// order around the atom. [`build`](Self::build) refuses undrawn
    /// hydrogens, so `getNumImplicitHs() == 0` and this is the integer sum of
    /// Kekulé bond orders.
    #[doc(hidden)]
    pub fn total_bond_order(&self, i: usize) -> u32 {
        self.nbr_kekule[i]
            .iter()
            .map(|o| match o {
                BondOrder::Single | BondOrder::Aromatic | BondOrder::Unknown => 1,
                BondOrder::Double => 2,
                BondOrder::Triple => 3,
            })
            .sum()
    }

    /// Number of hydrogen neighbors.
    #[doc(hidden)]
    pub fn n_h_neighbors(&self, i: usize) -> usize {
        self.nbrs[i].iter().filter(|&&j| self.atno[j] == 1).count()
    }

    /// Is atom `i` in a ring of exactly `size` atoms?
    #[doc(hidden)]
    pub fn is_atom_in_ring_of_size(&self, i: usize, size: usize) -> bool {
        self.rings
            .rings_of_size(size)
            .iter()
            .any(|r| r.iter().any(|&id| self.idx_of[&id] == i))
    }

    /// Are all the listed atoms in the same ring of exactly `size`?
    #[doc(hidden)]
    pub fn atoms_in_same_ring_of_size(&self, size: usize, atoms: &[usize]) -> bool {
        self.ring_idx
            .iter()
            .filter(|r| r.len() == size)
            .any(|r| atoms.iter().all(|a| r.contains(a)))
    }

    /// Is atom `i` in an *aromatic* ring of exactly `size` atoms?
    /// (RDKit `RingMembershipSize::isAtomInAromaticRingOfSize`.)
    #[doc(hidden)]
    pub fn is_atom_in_aromatic_ring_of_size(&self, i: usize, size: usize) -> bool {
        if !self.is_aromatic[i] {
            return false;
        }
        self.ring_idx
            .iter()
            .zip(self.ring_aromatic.iter())
            .any(|(r, &arom)| arom && r.len() == size && r.contains(&i))
    }
}

/// Run MMFF aromaticity perception, returning an updated snapshot.
#[doc(hidden)]
pub fn set_mmff_aromaticity(input: &MmffTopology) -> MmffTopology {
    let mut topo = input.clone();
    let n_rings = topo.ring_idx.len();
    if n_rings == 0 {
        return topo;
    }

    let n_atoms = topo.n_atoms();
    let mut arom_bit = vec![false; n_atoms];
    let mut arom_ring = vec![false; n_rings];

    let mut arom_rings_all_set = false;
    let mut n_arom_set: i64 = 0;
    let mut old_n_arom_set: i64 = -1;

    while !arom_rings_all_set && n_arom_set > old_n_arom_set {
        for ri in 0..n_rings {
            let ring = topo.ring_idx[ri].clone();
            let rsize = ring.len();
            let mut pi_e: u32 = 0;
            let mut move_to_next_ring = false;
            let mut is_nos_in_ring = false;
            let mut exo_double_bond = false;

            for j in 0..rsize {
                if move_to_next_ring {
                    break;
                }
                let a = ring[j];
                let atno = topo.atno[a];
                if atno == 7 || atno == 8 || (atno == 16 && topo.degree(a) == 2) {
                    is_nos_in_ring = true;
                }
                let next = if j == rsize - 1 { ring[0] } else { ring[j + 1] };
                if topo.bond_order(a, next) == Some(BondOrder::Double) {
                    pi_e += 2;
                } else {
                    // carbon, or nitrogen with total bond order == 4
                    let tbo = topo.total_bond_order(a);
                    if atno != 6 && !(atno == 7 && tbo == 4) {
                        continue;
                    }
                    for (p, &nbr) in topo.nbrs[a].iter().enumerate() {
                        // exocyclic only
                        if ring.contains(&nbr) {
                            continue;
                        }
                        let bo = topo.nbr_order[a][p];
                        if bo == BondOrder::Single {
                            continue;
                        }
                        // neighbor in a ring whose aromaticity is not yet set:
                        // defer this whole ring.
                        if topo.rings.is_atom_in_ring(topo.id(nbr)) && !arom_bit[nbr] {
                            move_to_next_ring = true;
                            break;
                        }
                        if bo == BondOrder::Double {
                            if arom_bit[nbr] {
                                pi_e += 1;
                            } else {
                                exo_double_bond = true;
                            }
                        }
                    }
                }
            }

            if move_to_next_ring {
                continue;
            }

            // mark perceived; reject non-sp2 C/N rings
            let mut can_be_aromatic = true;
            for &a in &ring {
                arom_bit[a] = true;
                let atno = topo.atno[a];
                if (atno == 6 || atno == 7) && topo.hybridization[a] != Hybridization::Sp2 {
                    can_be_aromatic = false;
                }
            }
            if !can_be_aromatic {
                continue;
            }

            if is_nos_in_ring && !exo_double_bond && (rsize % 2 == 1) {
                pi_e += 2;
            }

            if pi_e > 2 && (pi_e - 2).is_multiple_of(4) {
                arom_ring[ri] = true;
                for &a in &ring {
                    topo.is_aromatic[a] = true;
                }
            }
        }

        old_n_arom_set = n_arom_set;
        n_arom_set = 0;
        arom_rings_all_set = true;
        for ring in &topo.ring_idx {
            for &a in ring {
                if arom_bit[a] {
                    n_arom_set += 1;
                } else {
                    arom_rings_all_set = false;
                }
            }
        }
    }

    // Promote aromatic ring bonds to the aromatic bond order (so later passes
    // that test for Bond::AROMATIC behave like RDKit after setMMFFAromaticity).
    topo.ring_aromatic = arom_ring.clone();
    let arom_ring_bonds: Vec<(usize, usize)> = topo
        .ring_idx
        .iter()
        .enumerate()
        .filter(|(ri, _)| arom_ring[*ri])
        .flat_map(|(_, ring)| {
            let rsize = ring.len();
            (0..rsize).map(move |j| {
                let a = ring[j];
                let b = if j == rsize - 1 { ring[0] } else { ring[j + 1] };
                (a, b)
            })
        })
        .collect();
    for (a, b) in arom_ring_bonds {
        set_bond_aromatic(&mut topo, a, b);
    }

    topo
}

fn set_bond_aromatic(topo: &mut MmffTopology, a: usize, b: usize) {
    if let Some(p) = topo.nbrs[a].iter().position(|&k| k == b) {
        topo.nbr_order[a][p] = BondOrder::Aromatic;
    }
    if let Some(p) = topo.nbrs[b].iter().position(|&k| k == a) {
        topo.nbr_order[b][p] = BondOrder::Aromatic;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::perceive::{add_hydrogens, reassign_aromaticity};
    use crate::smiles::SmilesIr;

    fn explicit(s: &str) -> Atomistic {
        let mut graph = SmilesIr::parse(s).unwrap().to_atomistic().unwrap();
        reassign_aromaticity(&mut graph).unwrap();
        add_hydrogens(&graph).unwrap()
    }

    #[test]
    fn count_pi_bonds_in_the_localized_graph_even_for_aromatic_input() {
        for (s, n) in [
            ("c1ccccc1", 6),
            ("C1=CC=CC=C1", 6),
            ("n1ccccc1", 6),
            ("[nH]1cccc1", 5),
            ("c1ccsc1", 5),
            ("c1ccc2ccccc2c1", 10),
        ] {
            let g = explicit(s);
            let base = MmffTopology::build(&g).unwrap();
            let perceived = set_mmff_aromaticity(&base);
            assert_eq!(
                perceived.is_aromatic.iter().filter(|&&v| v).count(),
                n,
                "{s}"
            );
            assert_eq!(perceived.nbr_kekule, base.nbr_kekule);
            assert!(perceived.ring_aromatic.iter().all(|&v| v), "{s}");
        }
    }

    #[test]
    fn exocyclic_double_bond_can_exclude_a_generically_aromatic_ring() {
        let g = explicit("O=c1cncc[nH]1");
        let t = set_mmff_aromaticity(&MmffTopology::build(&g).unwrap());
        assert!(!t.is_aromatic.contains(&true));
        assert_eq!(t.nbr_order, t.nbr_kekule);
        assert_eq!(t.bond_order(0, 1), Some(BondOrder::Double));
    }

    #[test]
    fn reject_an_aromatic_graph_without_a_legal_phase() {
        let graph = SmilesIr::parse("c1cccc1").unwrap().to_atomistic().unwrap();
        let g = add_hydrogens(&graph).unwrap();
        assert!(MmffTopology::build(&g).unwrap_err().contains("Kekulé"));
    }

    #[test]
    fn localize_unassigned_aromatic_bonds_without_mutating_the_input() {
        let mut g = explicit("c1ccccc1");
        let ring: Vec<_> = g
            .bonds()
            .map(|(id, _)| id)
            .filter(|&b| g.bond_type(b).unwrap() == BondOrder::Aromatic)
            .collect();
        for &b in &ring {
            g.set_bond_class(b, BondOrder::Aromatic, BondNumber::Unknown)
                .unwrap();
        }
        let t = set_mmff_aromaticity(&MmffTopology::build(&g).unwrap());
        assert_eq!(t.is_aromatic.iter().filter(|&&v| v).count(), 6);
        assert!(
            ring.iter()
                .all(|&id| g.bond_number(id).unwrap() == BondNumber::Unknown)
        );
    }
}
