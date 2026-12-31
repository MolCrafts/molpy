//! Stereochemistry support for molecular graphs.

use std::collections::HashMap;

use super::stereo_geometry::trans_path;
use crate::core::Atomistic;
use crate::core::MolRsError;
use crate::core::bond_order::carries_ez;
use crate::core::stereo::{
    TetrahedralSite, alkene_sites, priority_substituent, tetrahedral_reference,
};
use crate::core::{NodeId, RelationId};
use crate::op::vec3::{cross, dot, sub};

// ---------------------------------------------------------------------------
// Public enums
// ---------------------------------------------------------------------------

/// Tetrahedral stereochemistry at an atom.
///
/// `Clockwise` and `CounterClockwise` are the clock sense of the reference
/// order, seen from its first substituent.
/// That is the bond neighbors in bond order when all four are atoms. It is
/// not RDKit `CHI_TETRAHEDRAL_CW`, and it is not the SMILES `@@` glyph: `@`
/// and `@@` are this same clock after the string's own neighbor permutation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TetrahedralStereo {
    /// Clockwise in the reference order, seen from the first substituent.
    Clockwise,
    /// Counter-clockwise in the reference order, seen from the first substituent.
    CounterClockwise,
    /// No stereo information available or applicable.
    Unspecified,
}

/// Double-bond stereochemistry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BondStereo {
    /// E (trans) — high-priority groups on opposite sides.
    E,
    /// Z (cis) — high-priority groups on the same side.
    Z,
    /// Double bond with unspecified stereo.
    Either,
    /// Not a stereo bond (no double bond or not applicable).
    None,
}

// ---------------------------------------------------------------------------
// Chiral volume
// ---------------------------------------------------------------------------

pub(super) fn volume([a, b, c, d]: [crate::op::Vec3; 4]) -> f64 {
    dot(sub(a, d), cross(sub(b, d), sub(c, d)))
}

/// Compute the signed volume of the four substituents at the centre.
/// The magnitude is six times the tetrahedron's volume.
///
/// `neighbor_order` should list the four substituents in the order that
/// determines the sign convention you want to test (typically CIP priority
/// order, lowest last).
///
/// * Positive return → CCW arrangement of n1→n2→n3 when viewed from n4 (S
///   configuration when the substituents are in CIP order).
/// * Negative return → CW arrangement (R configuration).
/// * Zero → the four atoms are coplanar (degenerate).
///
/// Returns `0.0` if any atom lacks `x`/`y`/`z` coordinates.
pub fn chiral_volume(mol: &Atomistic, center: NodeId, neighbor_order: &[NodeId; 4]) -> f64 {
    let pos = |id| mol.get_atom(id).ok()?.position();
    let [Some(a), Some(b), Some(c), Some(d)] = neighbor_order.map(pos) else {
        return 0.;
    };
    if pos(center).is_none() {
        return 0.;
    }
    volume([a, b, c, d])
}

// ---------------------------------------------------------------------------
// Chiral centre detection
// ---------------------------------------------------------------------------

/// Return the atom IDs that are potential tetrahedral stereocentres:
/// atoms with four distinct neighbours, or pyramidal P, As, S and Se
/// atoms with three distinct neighbours and a lone pair.
///
/// Note: this is a *topological* screen only.  Two neighbours may be
/// constitutionally identical.  CIP rank comparison is outside the scope
/// of this module.
pub fn perceive_chiral_centers(mol: &Atomistic) -> Vec<NodeId> {
    let mut centers = Vec::new();
    for (id, atom) in mol.atoms() {
        let nbrs: Vec<NodeId> = mol
            .neighbors(id, NeighborKinds::BONDS)
            .map(|(nb, _)| nb)
            .collect();
        let lone_pair = nbrs.len() == 3
            && matches!(atom.atomic_number(), Some(15 | 16 | 33 | 34))
            && tetrahedral_reference(mol, id).is_some_and(|r| r[0] == TetrahedralSite::LonePair);
        if nbrs.len() == 4 || lone_pair {
            let mut unique = nbrs.clone();
            unique.sort_unstable();
            unique.dedup();
            if unique.len() == nbrs.len() {
                centers.push(id);
            }
        }
    }
    centers
}

// ---------------------------------------------------------------------------
// Stereo assignment from 3D coordinates
// ---------------------------------------------------------------------------

/// Infer tetrahedral chirality for every potential stereocentre from 3-D
/// coordinates.
///
/// The sign of the chiral volume uses the four atoms of the reference order.
/// For a centre whose four neighbors are atoms and
/// whose `h_count` is absent or zero, that is the bond-neighbor order. The
/// label is geometric, not CIP-ranked. At a pyramidal centre the centre
/// itself represents the lone pair in the signed volume.
///
/// An implicit hydrogen is not an atom, and perception does not invent
/// coordinates for it, so a centre such as `[C@H]` (three neighbors and
/// `h_count` 1) stays unlabeled. Four neighbors plus a non-zero `h_count` is an
/// inconsistent graph and stays unlabeled too.
///
/// Returns a map `NodeId → TetrahedralStereo`. Atoms without 3-D coordinates
/// receive `Unspecified`.
pub fn perceive_tetrahedral_stereo(mol: &Atomistic) -> HashMap<NodeId, TetrahedralStereo> {
    let mut result = HashMap::new();
    for center in perceive_chiral_centers(mol) {
        result.insert(center, tetrahedral_label(mol, center));
    }
    result
}

fn tetrahedral_label(mol: &Atomistic, center: NodeId) -> TetrahedralStereo {
    let Some(reference) = tetrahedral_reference(mol, center) else {
        return TetrahedralStereo::Unspecified;
    };
    let mut nbrs = Vec::with_capacity(4);
    for site in reference {
        match site {
            TetrahedralSite::Atom(id) => nbrs.push(id),
            TetrahedralSite::LonePair => nbrs.push(center),
            TetrahedralSite::Hydrogen => return TetrahedralStereo::Unspecified,
        }
    }
    if nbrs.len() != 4 {
        return TetrahedralStereo::Unspecified;
    }
    let volume = chiral_volume(mol, center, &[nbrs[0], nbrs[1], nbrs[2], nbrs[3]]);
    if volume > 1e-9 {
        TetrahedralStereo::CounterClockwise
    } else if volume < -1e-9 {
        TetrahedralStereo::Clockwise
    } else {
        TetrahedralStereo::Unspecified
    }
}

/// Infer E/Z stereochemistry for every double bond from 3-D coordinates.
///
/// Each end requires one or two explicit substituents and must allow
/// planar geometry. A bond in a cumulene has no local E/Z configuration.
/// All paths across the double bond must agree after accounting for the
/// side of each substituent relative to the reference at its end. Missing,
/// degenerate or conflicting positions give [`BondStereo::Either`].
///
/// Returns a map `RelationId → BondStereo`.
pub fn perceive_bond_stereo(mol: &Atomistic) -> HashMap<RelationId, BondStereo> {
    let mut result = HashMap::new();

    for (bid, bond) in mol.bonds() {
        // A genuine double bond. An aromatic ring bond has no E/Z even when its
        // Kekulé phase is double — the ring is planar and the phase arbitrary.
        if !carries_ez(&bond.props) {
            result.insert(bid, BondStereo::None);
            continue;
        }

        let (a, b) = (bond.nodes[0], bond.nodes[1]);

        let (Some(left), Some(right)) = (alkene_sites(mol, a, b), alkene_sites(mol, b, a)) else {
            result.insert(bid, BondStereo::None);
            continue;
        };
        let position = |id: NodeId| {
            let atom = mol.get_atom(id).expect("a live atom");
            Some([atom.get_f64("x")?, atom.get_f64("y")?, atom.get_f64("z")?])
        };
        let configuration = || {
            let sa = priority_substituent(mol, &left)?;
            let sb = priority_substituent(mol, &right)?;
            let (p, q) = (position(a)?, position(b)?);
            let mut opposite = None;
            for l in left {
                for &r in &right {
                    let trans = trans_path([position(l)?, p, q, position(r)?])?;
                    let sense = trans ^ (l != sa) ^ (r != sb);
                    if opposite
                        .replace(sense)
                        .is_some_and(|previous| previous != sense)
                    {
                        return None;
                    }
                }
            }
            opposite
        };
        let stereo = match configuration() {
            Some(true) => BondStereo::E,
            Some(false) => BondStereo::Z,
            None => BondStereo::Either,
        };
        result.insert(bid, stereo);
    }

    result
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

use crate::core::NeighborKinds;
/// Atom / bond prop written by [`assign_stereo`]: the perceived descriptor.
use crate::core::keys::STEREO;

/// Perceive stereochemistry from 3-D coordinates and write it onto `mol`, in
/// place.
///
/// Geometric candidates with two interchangeable substituents are skipped.
/// Chemical equivalence ignores map numbers and preserves isotopes, formal
/// charges, bond classes and existing stereochemical references. All checks
/// see the graph before any new label is written.
///
/// The [`perceive_tetrahedral_stereo`] and [`perceive_bond_stereo`] side
/// tables, projected as props. Both are **maps**, and the bond map is
/// *total*: it carries [`BondStereo::None`] for every bond that is not a
/// double bond. That variant is a sentinel meaning "not a stereo bond", not a
/// perceived fact, so it is **skipped** — as is
/// [`TetrahedralStereo::Unspecified`]. A `stereo` prop appears only where a real
/// descriptor was perceived: `"CW"` / `"CCW"` on atoms, `"E"` / `"Z"` /
/// `"either"` on bonds.
///
/// # Storage convention
///
/// Stereochemistry labels may be persisted in atom/bond properties:
/// * atom `"stereo"` → `"CW"` | `"CCW"` | `"unspecified"`
/// * bond `"stereo"` → `"E"` | `"Z"` | `"either"` | `"none"`
///
/// Two of those strings are *sentinels* rather than descriptors: `"unspecified"`
/// ([`TetrahedralStereo::Unspecified`]) means "this atom is not a stereocentre",
/// and `"none"` ([`BondStereo::None`]) means "this bond is not a stereo bond".
/// They record the **absence** of a stereochemical fact, not a perceived one.
/// Accordingly, this function writes **only** the real descriptors — `"CW"` /
/// `"CCW"` on atoms and `"E"` / `"Z"` / `"either"` on bonds — and omits the sentinels entirely, so a `"stereo"`
/// prop is present exactly where stereochemistry was perceived and absent
/// everywhere else. The full four-way vocabulary above still applies to graphs
/// written by other producers (a file reader, or a caller persisting the maps
/// returned by [`perceive_tetrahedral_stereo`] / [`perceive_bond_stereo`], both of
/// which are total and do carry the sentinel variants).
///
/// # Errors
///
/// [`MolRsError`] when a descriptor cannot be written (a column of `mol`
/// holding the key under a foreign dtype); `mol` may then be partly annotated.
pub fn assign_stereo(mol: &mut Atomistic) -> Result<(), MolRsError> {
    let mut atom_stereo = perceive_tetrahedral_stereo(mol);
    let mut bond_stereo = perceive_bond_stereo(mol);
    atom_stereo.retain(|_, label| *label != TetrahedralStereo::Unspecified);
    bond_stereo.retain(|_, label| *label != BondStereo::None);
    if atom_stereo.is_empty() && bond_stereo.is_empty() {
        return Ok(());
    }
    let graph = super::mapping::Molecule::new(mol, true)
        .ok_or_else(|| MolRsError::validation("invalid molecular graph or stereo reference"))?;
    let table = mol.atom_table();
    let row = |id| table.row(id).expect("a live atom");
    let distinct = |center, skip| {
        let subs: Vec<_> = mol
            .neighbors(center, NeighborKinds::BONDS)
            .map(|(id, _)| id)
            .filter(|&id| Some(id) != skip)
            .collect();
        if skip.is_some() && subs.len() > 2 {
            return false;
        }
        if let [only] = subs.as_slice() {
            let atom = mol.get_atom(*only).expect("a live atom");
            if super::valence::atomic_number(&atom) == 1
                && atom.get_int(crate::core::keys::ISOTOPE).unwrap_or(0) == 0
                && atom.formal_charge() == 0
                && super::valence::n_implicit_hydrogens(mol, center) == Some(1)
            {
                return false;
            }
        }
        subs.iter().enumerate().all(|(i, &a)| {
            subs[..i]
                .iter()
                .all(|&b| !graph.interchangeable(row(center), row(a), row(b)))
        })
    };
    atom_stereo.retain(|&id, _| distinct(id, None));
    bond_stereo.retain(|&id, _| {
        let ends = mol.get_bond(id).expect("a live bond").nodes;
        distinct(ends[0], Some(ends[1])) && distinct(ends[1], Some(ends[0]))
    });
    for (id, s) in atom_stereo {
        let label = match s {
            TetrahedralStereo::Clockwise => "CW",
            TetrahedralStereo::CounterClockwise => "CCW",
            TetrahedralStereo::Unspecified => continue,
        };
        mol.set_atom(id, STEREO, label)?;
    }
    for (bid, s) in bond_stereo {
        let label = match s {
            BondStereo::E => "E",
            BondStereo::Z => "Z",
            BondStereo::Either => "either",
            BondStereo::None => continue,
        };
        mol.set_bond(bid, STEREO, label)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{BondNumber, BondOrder, Element, Props, keys};
    use crate::props;

    /// An atom of element `el` at `(x, y, z)`.
    fn atom_xyz(el: Element, x: f64, y: f64, z: f64) -> Props {
        props! { keys::ATOMIC_NUMBER => el, keys::X => x, keys::Y => y, keys::Z => z }
    }

    fn double() -> Props {
        props! { keys::BOND_TYPE => BondOrder::Double, keys::BOND_NUMBER => BondNumber::Double }
    }

    fn add_double_bond(mol: &mut Atomistic, a: NodeId, b: NodeId) {
        mol.add_bond(a, b, double()).expect("add double bond");
    }

    #[test]
    fn assignment_checks_chemical_equivalence_without_using_maps() {
        let mut g = Atomistic::new();
        let c = g.add_atom(atom_xyz(Element::C, 0.0, 0.0, 0.0)).unwrap();
        let mut ids = Vec::new();
        for (el, x, y, z) in [
            (Element::F, 1., 0., 0.),
            (Element::Cl, 0., 1., 0.),
            (Element::H, 0., 0., 1.),
            (Element::H, -1., -1., -1.),
        ] {
            let id = g.add_atom(atom_xyz(el, x, y, z)).unwrap();
            ids.push(id);
            g.set_atom(id, keys::ATOM_MAP, ids.len() as i32).unwrap();
            g.add_bond(c, id, props! {}).unwrap();
        }
        assign_stereo(&mut g).unwrap();
        assert_eq!(g.get_atom(c).unwrap().get_str(STEREO), None);
        g.set_atom(ids[3], keys::ISOTOPE, 2_i32).unwrap();
        assign_stereo(&mut g).unwrap();
        assert_eq!(g.get_atom(c).unwrap().get_str(STEREO), Some("CCW"));
        crate::perceive::validate_stereo(&g).unwrap();
        g.set_atom(ids[0], keys::X, -2.0).unwrap();
        assert!(crate::perceive::validate_stereo(&g).is_err());
    }

    #[test]
    fn assignment_ignores_double_bonds_with_identical_branches() {
        let mut g = Atomistic::new();
        let a = g.add_atom(atom_xyz(Element::C, 0., 0., 0.)).unwrap();
        let b = g.add_atom(atom_xyz(Element::C, 1.3, 0., 0.)).unwrap();
        let d = g.add_bond(a, b, double()).unwrap();
        for (end, el, x, y) in [
            (a, Element::H, -0.5, 1.),
            (a, Element::H, -0.5, -1.),
            (b, Element::F, 1.8, 1.),
            (b, Element::H, 1.8, -1.),
        ] {
            let id = g.add_atom(atom_xyz(el, x, y, 0.)).unwrap();
            g.add_bond(end, id, props! {}).unwrap();
        }
        assign_stereo(&mut g).unwrap();
        assert_eq!(g.get_bond(d).unwrap().props.get_str(STEREO), None);
    }

    // --- Chiral volume tests ---

    #[test]
    fn test_chiral_volume_sign() {
        // Four atoms at known positions forming a right-handed tetrahedron.
        // center at origin, neighbours along +x, +y, +z, and -x-y-z.
        let mut g = Atomistic::new();
        let c = g.add_atom(atom_xyz(Element::C, 0.0, 0.0, 0.0)).unwrap();
        let n1 = g.add_atom(atom_xyz(Element::H, 1.0, 0.0, 0.0)).unwrap();
        let n2 = g.add_atom(atom_xyz(Element::H, 0.0, 1.0, 0.0)).unwrap();
        let n3 = g.add_atom(atom_xyz(Element::H, 0.0, 0.0, 1.0)).unwrap();
        let n4 = g.add_atom(atom_xyz(Element::H, -1.0, -1.0, -1.0)).unwrap();
        for &n in &[n1, n2, n3, n4] {
            g.add_bond(c, n, props! {}).expect("add bond");
        }
        let vol = chiral_volume(&g, c, &[n1, n2, n3, n4]);
        assert!(vol > 0.0, "expected positive chiral volume, got {}", vol);
    }

    #[test]
    fn coplanar_substituents_have_zero_volume_even_for_an_off_plane_center() {
        let mut g = Atomistic::new();
        let c = g.add_atom(atom_xyz(Element::C, 0., 0., 1.)).unwrap();
        let ids = [[1., 0.], [0., 1.], [-1., 0.], [0., -1.]]
            .map(|[x, y]| g.add_atom(atom_xyz(Element::H, x, y, 0.)).unwrap());
        assert_eq!(chiral_volume(&g, c, &ids), 0.);
    }

    #[test]
    fn test_chiral_volume_opposite_sign() {
        let mut g = Atomistic::new();
        let c = g.add_atom(atom_xyz(Element::C, 0.0, 0.0, 0.0)).unwrap();
        let n1 = g.add_atom(atom_xyz(Element::H, 1.0, 0.0, 0.0)).unwrap();
        let n2 = g.add_atom(atom_xyz(Element::H, 0.0, 1.0, 0.0)).unwrap();
        let n3 = g.add_atom(atom_xyz(Element::H, 0.0, 0.0, 1.0)).unwrap();
        let n4 = g.add_atom(atom_xyz(Element::H, -1.0, -1.0, -1.0)).unwrap();
        for &n in &[n1, n2, n3, n4] {
            g.add_bond(c, n, props! {}).expect("add bond");
        }
        // Swapping two neighbours flips the sign
        let vol_swapped = chiral_volume(&g, c, &[n2, n1, n3, n4]);
        assert!(vol_swapped < 0.0);
    }

    // --- perceive_chiral_centers ---

    #[test]
    fn test_no_chiral_centers_in_ethane() {
        let mut g = Atomistic::new();
        let c1 = g.add_atom(atom_xyz(Element::C, 0.0, 0.0, 0.0)).unwrap();
        let c2 = g.add_atom(atom_xyz(Element::C, 1.5, 0.0, 0.0)).unwrap();
        g.add_bond(c1, c2, props! {}).expect("add bond");
        assert!(perceive_chiral_centers(&g).is_empty());
    }

    #[test]
    fn test_4_neighbor_atom_detected_as_center() {
        let mut g = Atomistic::new();
        let c = g.add_atom(atom_xyz(Element::C, 0.0, 0.0, 0.0)).unwrap();
        for i in 0..4_usize {
            let h = g
                .add_atom(atom_xyz(Element::H, i as f64, 0.0, 0.0))
                .unwrap();
            g.add_bond(c, h, props! {}).expect("add bond");
        }
        // 4 neighbours, all with distinct IDs → detected
        let centers = perceive_chiral_centers(&g);
        assert_eq!(centers.len(), 1);
        assert_eq!(centers[0], c);
    }

    #[test]
    fn an_implicit_hydrogen_is_not_labeled_from_coordinates() {
        // Three neighbors and `h_count` 1 is a tetrahedral reference whose
        // first site is the implicit hydrogen. Perception does not invent
        // coordinates for that hydrogen, so the centre stays unlabeled.
        let mut g = Atomistic::new();
        let c = g.add_atom(atom_xyz(Element::C, 0.0, 0.0, 0.0)).unwrap();
        g.set_atom(c, keys::H_COUNT, 1).unwrap();
        for (el, x, y, z) in [
            (Element::F, 1.0, 0.0, 0.0),
            (Element::Cl, 0.0, 1.0, 0.0),
            (Element::Br, 0.0, 0.0, 1.0),
        ] {
            let neighbor = g.add_atom(atom_xyz(el, x, y, z)).unwrap();
            g.add_bond(c, neighbor, props! {}).expect("add bond");
        }
        assert!(perceive_chiral_centers(&g).is_empty());
        assert!(!perceive_tetrahedral_stereo(&g).contains_key(&c));
        let reference = tetrahedral_reference(&g, c).expect("three neighbors, one hydrogen");
        assert_eq!(reference[0], TetrahedralSite::Hydrogen);
    }

    // --- perceive_tetrahedral_stereo ---

    #[test]
    fn test_assign_stereo_returns_entry_for_center() {
        let mut g = Atomistic::new();
        let c = g.add_atom(atom_xyz(Element::C, 0.0, 0.0, 0.0)).unwrap();
        let n1 = g.add_atom(atom_xyz(Element::F, 1.0, 0.0, 0.0)).unwrap();
        let n2 = g.add_atom(atom_xyz(Element::Cl, 0.0, 1.0, 0.0)).unwrap();
        let n3 = g.add_atom(atom_xyz(Element::Br, 0.0, 0.0, 1.0)).unwrap();
        let n4 = g.add_atom(atom_xyz(Element::H, -1.0, -1.0, -1.0)).unwrap();
        for &n in &[n1, n2, n3, n4] {
            g.add_bond(c, n, props! {}).expect("add bond");
        }
        let stereo = perceive_tetrahedral_stereo(&g);
        assert!(stereo.contains_key(&c));
        assert_ne!(stereo[&c], TetrahedralStereo::Unspecified);
    }

    // --- perceive_bond_stereo ---

    #[test]
    fn test_cis_2_butene_is_z() {
        // cis-2-butene: both methyl groups on same side.
        //   CH3      CH3
        //      \    /
        //       C=C
        // Place C1 at origin, C2 at (1.34, 0, 0).
        // Sub on C1 in +y direction, sub on C2 also in +y direction → Z.
        let mut g = Atomistic::new();
        let c1 = g.add_atom(atom_xyz(Element::C, 0.0, 0.0, 0.0)).unwrap();
        let c2 = g.add_atom(atom_xyz(Element::C, 1.34, 0.0, 0.0)).unwrap();
        let sub1 = g.add_atom(atom_xyz(Element::C, -0.5, 1.0, 0.0)).unwrap(); // +y side
        let sub2 = g.add_atom(atom_xyz(Element::C, 1.84, 1.0, 0.0)).unwrap(); // +y side
        add_double_bond(&mut g, c1, c2);
        g.add_bond(c1, sub1, props! {}).expect("add bond");
        g.add_bond(c2, sub2, props! {}).expect("add bond");

        let stereo = perceive_bond_stereo(&g);
        let double_bid = stereo
            .iter()
            .find(|&(_, v)| *v == BondStereo::Z || *v == BondStereo::E)
            .map(|(&k, _)| k);
        assert!(double_bid.is_some(), "no E/Z bond found");
        assert_eq!(stereo[&double_bid.unwrap()], BondStereo::Z);
    }

    #[test]
    fn test_trans_2_butene_is_e() {
        // trans: sub on C1 in +y, sub on C2 in -y direction.
        let mut g = Atomistic::new();
        let c1 = g.add_atom(atom_xyz(Element::C, 0.0, 0.0, 0.0)).unwrap();
        let c2 = g.add_atom(atom_xyz(Element::C, 1.34, 0.0, 0.0)).unwrap();
        let sub1 = g.add_atom(atom_xyz(Element::C, -0.5, 1.0, 0.0)).unwrap(); // +y side
        let sub2 = g.add_atom(atom_xyz(Element::C, 1.84, -1.0, 0.0)).unwrap(); // -y side
        add_double_bond(&mut g, c1, c2);
        g.add_bond(c1, sub1, props! {}).expect("add bond");
        g.add_bond(c2, sub2, props! {}).expect("add bond");

        let stereo = perceive_bond_stereo(&g);
        let double_bid = stereo
            .iter()
            .find(|&(_, v)| *v == BondStereo::E || *v == BondStereo::Z)
            .map(|(&k, _)| k);
        assert!(double_bid.is_some(), "no E/Z bond found");
        assert_eq!(stereo[&double_bid.unwrap()], BondStereo::E);
    }

    #[test]
    fn every_explicit_branch_must_support_the_same_configuration() {
        let mut g = Atomistic::new();
        let a = g.add_atom(atom_xyz(Element::C, 0., 0., 0.)).unwrap();
        let b = g.add_atom(atom_xyz(Element::C, 1.3, 0., 0.)).unwrap();
        let d = g.add_bond(a, b, double()).unwrap();
        for (end, el, x, y) in [
            (a, Element::Cl, -0.5, 1.),
            (a, Element::H, -0.5, -1.),
            (b, Element::F, 1.8, -1.),
            (b, Element::H, 1.8, 1.),
        ] {
            let id = g.add_atom(atom_xyz(el, x, y, 0.)).unwrap();
            g.add_bond(end, id, props! {}).unwrap();
        }
        assert_eq!(perceive_bond_stereo(&g)[&d], BondStereo::E);
        let last = g.atom_ids().last().unwrap();
        g.set_atom(last, keys::Y, -0.3).unwrap();
        assert_eq!(perceive_bond_stereo(&g)[&d], BondStereo::Either);
        g.set_atom(last, keys::Y, 1.).unwrap();
        g.set_atom(b, keys::H_COUNT, 1_i32).unwrap();
        assert_eq!(perceive_bond_stereo(&g)[&d], BondStereo::None);
        g.set_atom(b, keys::H_COUNT, 0_i32).unwrap();
        let extra = g.add_atom(atom_xyz(Element::C, 1.8, 0., 1.)).unwrap();
        g.add_bond(b, extra, props! {}).unwrap();
        assert_eq!(perceive_bond_stereo(&g)[&d], BondStereo::None);
    }

    #[test]
    fn test_single_bond_has_no_stereo() {
        let mut g = Atomistic::new();
        let a = g.add_atom(atom_xyz(Element::C, 0.0, 0.0, 0.0)).unwrap();
        let b = g.add_atom(atom_xyz(Element::C, 1.5, 0.0, 0.0)).unwrap();
        g.add_bond(a, b, props! {}).expect("add bond"); // default single bond
        let stereo = perceive_bond_stereo(&g);
        let bid = g.bonds().next().unwrap().0;
        assert_eq!(stereo[&bid], BondStereo::None);
    }
    /// The E/Z label must be a function of the geometry, not of bond order.
    ///
    /// 3-methyl-2-pentene: both substituents on C3 are carbon, so the
    /// atomic-number key ties. `max_by_key` keeps the last maximum, so a
    /// ranking that relied on it would flip the label between E and Z when the
    /// two C3 bonds are swapped on identical coordinates.
    #[test]
    fn the_ez_label_does_not_depend_on_bond_insertion_order() {
        let build = |methyl_first: bool| {
            let mut mol = Atomistic::new();
            let c1 = mol.add_atom(atom_xyz(Element::C, -2.5, 0.6, 0.0)).unwrap();
            let c2 = mol.add_atom(atom_xyz(Element::C, -1.2, 0.0, 0.0)).unwrap();
            let c3 = mol.add_atom(atom_xyz(Element::C, 0.0, 0.6, 0.0)).unwrap();
            let me = mol.add_atom(atom_xyz(Element::C, 0.1, 2.1, 0.0)).unwrap();
            let et = mol.add_atom(atom_xyz(Element::C, 1.3, -0.1, 0.0)).unwrap();
            mol.add_bond(c1, c2, props! {}).unwrap();
            let d = mol.add_bond(c2, c3, double()).unwrap();
            if methyl_first {
                mol.add_bond(c3, me, props! {}).unwrap();
                mol.add_bond(c3, et, props! {}).unwrap();
            } else {
                mol.add_bond(c3, et, props! {}).unwrap();
                mol.add_bond(c3, me, props! {}).unwrap();
            }
            let stereo = perceive_bond_stereo(&mol);
            stereo.get(&d).copied()
        };

        assert_eq!(
            build(true),
            build(false),
            "the same molecule with the same coordinates got two different labels"
        );
    }
}
