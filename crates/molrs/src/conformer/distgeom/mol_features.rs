//! Lightweight chemical perception for distance-geometry typing.
//!
//! `molrs::core::MolGraph` stores only connectivity and a numeric bond
//! `"order"`; it carries neither hybridization nor aromaticity. RDKit's
//! bounds-matrix builder, however, keys almost every decision off
//! `Atom::getHybridization()` / `getIsAromatic()` and `Bond::getIsConjugated`.
//!
//! This module gathers the perception RDKit would have computed: aromaticity,
//! and RDKit's own hybridization and conjugation from
//! [`molrs::perceive::perceive_hybridizations`] / [`molrs::perceive::perceive_conjugated_atoms`]. It is
//! intentionally scoped to the organic main group (the molecules this port is
//! validated against); it is **not** a general aromaticity model and will not
//! reproduce RDKit on exotic ring systems (documented in `mod.rs`).

use std::collections::HashMap;

use crate::core::NeighborKinds;
use molrs::core::Atomistic;
use molrs::core::MolRsError;
use molrs::core::NodeId;
use molrs::core::PropValue;
use molrs::core::keys;
use molrs::perceive::{Hybridization, perceive_conjugated_atoms, perceive_hybridizations};
use molrs::perceive::{RingSet, perceive_rings};

/// Per-atom perceived properties consumed by the bounds builder.
#[derive(Clone, Debug)]
pub struct PerceivedAtom {
    /// Atomic number; `0` is a dummy atom (`*`), embedded as RDKit embeds it.
    pub z: u8,
    pub hybridization: Hybridization,
    pub aromatic: bool,
    pub conjugated: bool,
    pub degree: usize,
    /// Heavy + H σ-bond count plus π contributions, used for S charge flags.
    pub total_valence: f64,
}

/// DgFeatures view of a molecule: index-aligned atoms, neighbour lists, bond
/// orders, ring info, and aromatic bond flags.
pub struct DgFeatures {
    /// Explicit stereochemical references in the same atom row space.
    pub stereo: crate::perceive::StereoGeometry,
    pub atom_ids: Vec<NodeId>,
    pub atoms: Vec<PerceivedAtom>,
    /// `adj[i]` = sorted neighbour indices of atom `i`.
    pub adj: Vec<Vec<usize>>,
    /// `order[(min,max)]` = graph bond order between the two atoms.
    pub order: HashMap<(usize, usize), f64>,
    /// Aromatic flag per atom-pair bond.
    pub aromatic_bond: HashMap<(usize, usize), bool>,
    pub rings: RingSet,
    /// Ring atom-index sets (each ring as a `Vec<usize>` in ring order).
    pub ring_idx: Vec<Vec<usize>>,
}

/// A bond angle `i-j-k` (centre `j`), as RDKit's bounds builder lists one.
#[derive(Clone, Copy, Debug)]
pub struct BondAngle {
    /// `[i, centre, k]` atom indices.
    pub atoms: [usize; 3],
    /// The centre is sp: the angle is held linear (RDKit `angle[3]`).
    pub linear: bool,
}

impl DgFeatures {
    /// Every bond as `[i, j]`, `i < j`, in index order.
    pub fn bonds(&self) -> Vec<[usize; 2]> {
        let mut out: Vec<[usize; 2]> = self.order.keys().map(|&(i, j)| [i, j]).collect();
        out.sort_unstable();
        out
    }

    /// Every bond angle: each pair of neighbours of each atom.
    pub fn angles(&self) -> Vec<BondAngle> {
        let mut out = Vec::new();
        for (j, nbrs) in self.adj.iter().enumerate() {
            let linear = self.atoms[j].hybridization == Hybridization::Sp;
            for (a, &i) in nbrs.iter().enumerate() {
                for &k in &nbrs[a + 1..] {
                    out.push(BondAngle {
                        atoms: [i, j, k],
                        linear,
                    });
                }
            }
        }
        out
    }

    /// Bond order between atom indices `i` and `j`, or `0.0` if not bonded.
    pub fn bond_order(&self, i: usize, j: usize) -> f64 {
        let key = if i < j { (i, j) } else { (j, i) };
        self.order.get(&key).copied().unwrap_or(0.0)
    }

    /// Whether the bond `i-j` is aromatic.
    pub fn is_aromatic_bond(&self, i: usize, j: usize) -> bool {
        let key = if i < j { (i, j) } else { (j, i) };
        self.aromatic_bond.get(&key).copied().unwrap_or(false)
    }
}

/// The atomic number of atom `id`, read from its [`keys::ATOMIC_NUMBER`]. A
/// dummy atom (`Z = 0`, SMILES `*`) is embedded as RDKit embeds one: radii 0,
/// no UFF type, so its bonds take the 1-2 fallback.
fn atomic_number_of(mol: &Atomistic, id: NodeId) -> Result<u8, MolRsError> {
    mol.get_atom(id)?.atomic_number().ok_or_else(|| {
        MolRsError::validation(format!(
            "conformer: atom {id:?} has no valid `{}`",
            keys::ATOMIC_NUMBER
        ))
    })
}

/// Perceive hybridization, aromaticity and conjugation for `mol`.
///
/// # Errors
///
/// [`MolRsError::Validation`] when an atom has no valid atomic number; the error of
/// [`assign_aromaticity`](molrs::perceive::assign_aromaticity) when a flag
/// cannot be written.
pub fn perceive_dg_features(mol: &Atomistic) -> Result<DgFeatures, MolRsError> {
    let atom_ids: Vec<NodeId> = mol.atom_ids().collect();
    let rows = mol.atom_table();
    let n = atom_ids.len();

    // Aromaticity: the shared RDKit-aligned model in `perceive`
    // (`assign_aromaticity`), not re-derived here. It keeps the aromaticity
    // the input declares (a SMILES `c1ccccc1`) and perceives it from scratch
    // only when the input declares none; either way it marks the aromatic
    // atoms and bonds. It annotates a clone — same ids, same atom order — so
    // the caller's graph is untouched and the flags read back by id.
    let mut probe = mol.clone();
    molrs::perceive::assign_aromaticity(&mut probe)?;

    let mut adj = vec![Vec::new(); n];
    let mut order: HashMap<(usize, usize), f64> = HashMap::new();
    for (i, &aid) in atom_ids.iter().enumerate() {
        let mut nbrs: Vec<usize> = Vec::new();
        for (nid, bid) in mol.neighbors(aid, NeighborKinds::BONDS) {
            if let Some(j) = rows.row(nid) {
                nbrs.push(j);
                let key = if i < j { (i, j) } else { (j, i) };
                // Distance geometry wants a bond-length proxy, so an aromatic
                // bond is the partial order its geometry actually has.
                let ord = if probe.bond_type(bid)?.is_aromatic() {
                    1.5
                } else {
                    mol.bond_number(bid)?.count().max(1) as f64
                };
                order.insert(key, ord);
            }
        }
        nbrs.sort_unstable();
        nbrs.dedup();
        adj[i] = nbrs;
    }

    let rings = perceive_rings(mol);
    let ring_idx: Vec<Vec<usize>> = rings
        .rings()
        .iter()
        .map(|r| r.iter().filter_map(|aid| rows.row(*aid)).collect())
        .collect();

    let mut aromatic_atom = vec![false; n];
    for (i, (_, atom)) in probe.atoms().enumerate().take(n) {
        if atom.get(keys::IS_AROMATIC) == Some(&PropValue::Bool(true)) {
            aromatic_atom[i] = true;
        }
    }

    // Hybridization and conjugation are RDKit's (`perceive`), which is what
    // its bounds builder keys on.
    let hybridization = perceive_hybridizations(mol);
    let conjugated = perceive_conjugated_atoms(mol);
    let atoms: Vec<PerceivedAtom> = atom_ids
        .iter()
        .enumerate()
        .map(|(i, &aid)| {
            Ok(PerceivedAtom {
                z: atomic_number_of(mol, aid)?,
                hybridization: hybridization[i],
                aromatic: aromatic_atom[i],
                conjugated: conjugated[i],
                degree: adj[i].len(),
                total_valence: adj[i].iter().map(|&j| bond_order_of(&order, i, j)).sum(),
            })
        })
        .collect::<Result<_, MolRsError>>()?;

    // Aromatic bond flags: the perceived bond class, not a guess from the
    // atoms — two aromatic atoms in one ring need not share an aromatic bond
    // (fluorene's five-membered ring, biphenylene's four-membered one).
    let mut aromatic_bond: HashMap<(usize, usize), bool> = HashMap::new();
    for (bid, bond) in probe.bonds() {
        let (Some(i), Some(j)) = (rows.row(bond.nodes[0]), rows.row(bond.nodes[1])) else {
            continue;
        };
        let key = if i < j { (i, j) } else { (j, i) };
        aromatic_bond.insert(key, probe.bond_type(bid)?.is_aromatic());
    }

    Ok(DgFeatures {
        stereo: crate::perceive::StereoGeometry::from_graph(mol)?,
        atom_ids,
        atoms,
        adj,
        order,
        aromatic_bond,
        rings,
        ring_idx,
    })
}

/// The graph bond order between atoms `i` and `j` (1 when unrecorded).
fn bond_order_of(order: &HashMap<(usize, usize), f64>, i: usize, j: usize) -> f64 {
    order.get(&(i.min(j), i.max(j))).copied().unwrap_or(1.0)
}

#[cfg(all(test, feature = "smiles"))]
mod tests {
    use super::perceive_dg_features;
    use molrs::io::smiles::SmilesIr;

    /// The number of atoms and bonds the DG features flag aromatic.
    fn aromatic_counts(smiles: &str) -> (usize, usize) {
        let mol = SmilesIr::parse(smiles)
            .expect("valid SMILES")
            .to_atomistic()
            .expect("a molecule");
        let features = perceive_dg_features(&mol).expect("features");
        (
            features.atoms.iter().filter(|a| a.aromatic).count(),
            features.aromatic_bond.values().filter(|&&b| b).count(),
        )
    }

    /// Aromatic SMILES states no Kekulé number on its aromatic bonds; the
    /// declared aromaticity must reach distance geometry as written.
    #[test]
    fn a_smiles_benzene_has_its_six_ring_atoms_aromatic() {
        assert_eq!(aromatic_counts("c1ccccc1"), (6, 6));
    }

    #[test]
    fn declared_fused_and_heteroaromatic_rings_keep_their_aromatic_atoms() {
        assert_eq!(aromatic_counts("c1ccc2ccccc2c1"), (10, 11));
        assert_eq!(aromatic_counts("c1cc[nH]c1"), (5, 5));
    }

    /// A Kekulé input declares no aromaticity, so it is perceived.
    #[test]
    fn a_kekule_benzene_is_perceived_aromatic() {
        assert_eq!(aromatic_counts("C1=CC=CC=C1"), (6, 6));
    }

    /// Fluorene's biaryl bond joins two aromatic atoms inside its
    /// five-membered ring and is not aromatic: the flag is the perceived bond
    /// class, not "both ends aromatic, one ring shared".
    #[test]
    fn fluorene_keeps_its_biaryl_bond_single() {
        assert_eq!(aromatic_counts("c1ccc2c(c1)Cc1ccccc1-2"), (12, 12));
        assert_eq!(aromatic_counts("C1=CC=C2C(=C1)CC1=CC=CC=C12"), (12, 12));
    }

    #[test]
    fn an_alkane_has_no_aromatic_atom() {
        assert_eq!(aromatic_counts("CCCCCC"), (0, 0));
    }
}
