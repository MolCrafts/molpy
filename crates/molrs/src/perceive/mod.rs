//! Chemical perception algorithms operating on molecular graphs:
//! aromaticity, bond-type perception, hydrogen handling, ring detection,
//! stereochemistry, rotatable bonds, SMARTS matching, and subgraph matching
//! of coarse-grained bead graphs.
//!
//! *Perception* means deriving chemical facts that a connectivity graph
//! implies but does not state — which atoms lie on rings, which rings are
//! aromatic, which centres are chiral. SMARTS (SMILES Arbitrary Target
//! Specification) is the substructure query language matched here;
//! [`SubgraphMatcher`] is its coarse-grained counterpart, finding groups of
//! beads (one node per group of atoms) by bead type. Building a new
//! coarse-grained graph from such groups is construction, not perception: it
//! is `crate::builder::Coarsener`.
//!
//! Gasteiger charges are a *charge model*, not a perception: they sit with the
//! other charge models in `crate::ff::charge` (feature `ff`), reached through
//! the `ChargeModel` trait there.
//!
//! # Two verbs: `perceive_*` reports, `assign_*` writes
//!
//! Every perception is a free function, in one of two shapes — the split
//! RDKit makes between a query and an `Assign*` (`AssignStereochemistry`,
//! `AssignAtomChiralTagsFromStructure`), and the term the literature uses for
//! the computation itself (ring perception, bond-order perception):
//!
//! - **`perceive_<fact>(mol) -> table`** computes a fact and returns it as a
//!   side table, leaving the graph alone: [`perceive_rings`] → [`RingSet`],
//!   [`perceive_rotatable_bonds`], [`perceive_chiral_centers`],
//!   [`perceive_tetrahedral_stereo`], [`perceive_bond_stereo`],
//!   [`perceive_equivalence_classes`], [`perceive_bond_orders`],
//!   [`perceive_hybridizations`], [`perceive_conjugated_atoms`],
//!   [`perceive_ring_classes`].
//! - **`assign_<fact>(&mut mol) -> Result`** writes a perceived fact onto the
//!   graph itself, as atom / bond props: [`assign_rings`],
//!   [`assign_aromaticity`], [`assign_stereo`], [`assign_rotatable_bonds`],
//!   [`assign_bond_orders`], [`assign_kekule_bond_orders`],
//!   [`assign_bcc_bond_types`], [`assign_equivalence_classes`]. A caller that
//!   must keep its input clones it first.
//!
//! [`add_hydrogens`] / [`remove_hydrogens`] are edits of the graph, not
//! perceptions, and keep their verbs.
//! [`n_implicit_hydrogens`] is the per-atom count of the valence model they
//! and every other perception here share.
//!
//! | Function | Atom props | Bond props |
//! |---|---|---|
//! | [`assign_rings`] | `is_in_ring` (0/1), `n_rings` | `is_in_ring` (0/1), `n_rings` |
//! | [`assign_aromaticity`] | `is_aromatic` (0/1) | `bond_type` (aromatic), `bond_number` |
//! | [`assign_stereo`] | `stereo` (`"CW"` / `"CCW"`) | `stereo` (`"E"` / `"Z"` / `"either"`) |
//! | [`assign_rotatable_bonds`] | — | `is_rotatable` (0/1) |
//! | [`assign_bond_orders`] | — | `bond_number`, `bond_type` (antechamber's Kekulé structure) |
//! | [`assign_kekule_bond_orders`] | — | `bond_number` of every aromatic bond |
//! | [`assign_bcc_bond_types`] | — | `bcc_bond_type` (1/2/3/6/7/8/9), from the [`BondOrderSource`] named |
//! | [`assign_equivalence_classes`] | `equiv_class` (0-based class id) | — |
//!
//! The modules are private; every name is re-exported here, so the Rust path
//! `molrs::perceive::<name>` is the Python path `molpy.perceive.<name>`.

/// Executable specification for the Aromatic Bond Representation Standard.
/// Tests only; see the module docs for how to run the red line.
#[cfg(all(test, feature = "smiles"))]
mod aromatic_standard;
mod aromaticity;
mod bcc_bond_class;
mod bond_order;
mod bonds;
mod connectivity;
mod coordination;
mod equivalence;
mod features;
mod hybridization;
mod hydrogens;
mod kekule;
mod lewis;
// Runs ByteFF's two SMARTS on the matcher below, so it needs `smiles` too.
#[cfg(feature = "smiles")]
mod linear_dihedrals;
mod mapping;
#[cfg(feature = "ff")]
pub(crate) mod mmff_aromaticity;
mod ring_class;
mod rings;
mod rotatable;
mod scaffold;
mod secondary_structure;
// SMARTS matching compiles from the `io::smiles` parser, so it needs `smiles`.
#[cfg(feature = "smiles")]
pub mod smarts;
mod stereo;
mod stereo_geometry;
mod subgraph;
mod symmetry_classes;
mod valence;

pub use aromaticity::{assign_aromaticity, reassign_aromaticity};
pub use bcc_bond_class::{BondOrderSource, assign_bcc_bond_types};
pub use bond_order::{assign_bond_orders, perceive_bond_orders};
pub use bonds::{
    BondPerception, BondRule, BoundaryPartners, FrameBonding, IMAGE_KEYS, PairWindow,
    PerceivedBonds, boundary_partners, with_boundary_partners,
};
pub use connectivity::{perceive_connectivity, perceive_connectivity_by_count};
pub use coordination::{Polyhedron, coordination_polyhedra};
pub use equivalence::{
    EquivalenceClasses, EquivalenceLevel, EquivalenceOptions, assign_equivalence_classes,
    perceive_equivalence_classes,
};
pub use features::{RingBasis, perceive_atom_features, perceive_bond_features};
pub use hybridization::{
    Hybridization, perceive_conjugated_atoms, perceive_conjugated_bonds, perceive_hybridizations,
};
#[cfg(feature = "smiles")]
pub(crate) use hydrogens::implicitize_hydrogens;
pub use hydrogens::{add_hydrogens, remove_hydrogens};
pub use kekule::assign_kekule_bond_orders;
pub use lewis::assign_lewis_structure;
#[cfg(feature = "smiles")]
pub use linear_dihedrals::perceive_linear_dihedrals;
#[cfg(feature = "smiles")]
pub(crate) use mapping::interchangeable;
pub use mapping::{perceive_atom_mappings, perceive_atom_orbits};
pub use ring_class::{
    AntechamberRingMembership, AntechamberRingSummary, RingClasses, perceive_ring_classes,
};
pub use rings::{
    RingSet, SMALL_RING_SIZE, assign_rings, assign_small_rings, perceive_relevant_rings,
    perceive_rings, small_ring_closure,
};
pub use rotatable::{
    RotatableBond, UnknownBondPolicy, assign_rotatable_bonds, downstream_atoms,
    perceive_rotatable_bonds,
};
pub use scaffold::{ScaffoldSignature, perceive_scaffold, perceive_scaffold_signature};
pub use secondary_structure::{Backbone, SecondaryStructure, dssp, zhang_skolnick};
pub use stereo::{
    BondStereo, TetrahedralStereo, assign_stereo, chiral_volume, perceive_bond_stereo,
    perceive_chiral_centers, perceive_tetrahedral_stereo,
};
#[cfg(feature = "conformer")]
pub(crate) use stereo_geometry::StereoGeometry;
pub use stereo_geometry::{validate_stereo, validate_stereo_positions};
pub use subgraph::SubgraphMatcher;
pub use symmetry_classes::{
    assign_symmetry_classes, perceive_chemical_classes, perceive_symmetry_classes,
    perceive_symmetry_ranks,
};
pub use valence::{
    n_hydrogens, n_implicit_hydrogens, perceive_explicit_valences, perceive_valence_deficits,
};
