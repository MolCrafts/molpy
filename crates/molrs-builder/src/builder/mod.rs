//! Structure builders — produce molecular graphs / paths from parameters.
//!
//! This is the inverse direction of `crate::compute` (Frame → analysis; a
//! separate feature, so not linked here).
//! Everything that *constructs* structure from a few scalars lives here:
//!
//! | Builder | Output |
//! |---------|--------|
//! | [`GrapheneBuilder`] | flat honeycomb sheet [`Frame`](crate::core::Frame) |
//! | [`CarbonTubeBuilder`] | rolled SWCNT [`Frame`](crate::core::Frame) (exact graphene quotient) |
//! | [`SelfAvoidingWalk`] | multi-chain [`Trace`](crate::core::Trace)s + [`SimBox`](crate::core::SimBox) (no chemistry) |
//! | [`SitePlacer`], [`GrowthPlacer`] (each a [`Placer`]) | one pose ([`Rigid`](crate::op::Rigid)) per site: centroid on the site, or grown onto the parent's port |
//! | [`AxisOrienter`] (an [`Orienter`]) | one rotation per site, about the template's centroid: chain units onto the site axis and bond line, branch units by port-direction fit |
//! | [`ContactScan`] | approach a target with a rotated rigid probe along given rays |
//! | [`SurfaceGrid`] | sample exposed points around atoms on one or more shells |
//! | [`RigidPacker`] | rigid molecular coordinates with a minimum periodic separation |
//! | [`Assembler`] | one placed, linked world graph (of the library templates' graph type) from a site graph (`frag_id` per site, `mol_id` per connected component) |
//! | [`System`], [`Molecule`], [`StochasticObject`] | polymer ensembles (generative BigSMILES): a site graph per sample, chain sizes drawn from a [`Distribution`] |
//! | [`update_junctions`] | a linked graph's atom types (by [`Retype`]) and graph-derived terms brought up to its new bonds |
//! | [`Coarsener`] | a coarse-grained graph from disjoint node groups of a source graph (any graph type): one site per group at its centre of mass, with its axis |
//!
//! The SARW path generator is a clean-room port of the kernel from the CAVS
//! LAMMPS tutorial `mc_gen.c` (Mark A. Tschopp & Don K. Ward), with chemistry
//! and file I/O stripped; FCC is one [`GrowthStrategy`] among others.

mod assemble;
mod carbon_tube;
mod coarsen;
mod contact;
mod graphene;
mod growth_strategy;
mod junction;
mod lattice;
mod occupancy;
mod orient;
mod packing;
mod place;
mod polymer;
mod self_avoiding_walk;
mod surface;

pub use assemble::{AssembleError, Assembler};
pub use carbon_tube::{CarbonTubeBuilder, CarbonTubeError, TubeExtent};
pub use coarsen::{CoarsenError, Coarsener};
pub use contact::{ContactPoses, ContactScan};
pub use graphene::{GrapheneBuilder, GrapheneError};
pub use growth_strategy::{FccLattice, GrowthStrategy, OffLattice};
#[cfg(feature = "ff")]
pub use junction::Perceive;
pub use junction::{
    JunctionError, JunctionReport, Patch, Retype, Retyped, Settle, update_junctions,
};
pub use lattice::{CELL_SITE_TOLERANCE, Lattice, LatticeError, Site};
pub use occupancy::OccupancyMode;
pub use orient::{AxisOrienter, OrientError, Orienter, SiteLink, SiteView};
pub use packing::RigidPacker;
pub use place::{GrowthPlacer, ParentJoin, PlaceError, PlaceSite, Placer, SitePlacer};
pub use polymer::{
    Amount, ChainSize, Distribution, Fragment, Measure, Molecule, MoleculeRecord, Part,
    PolymerError, SiteWeight, StochasticObject, System, SystemSample, Terminal,
};
pub use self_avoiding_walk::{SelfAvoidingWalk, WalkError, WalkOutput};
pub use surface::SurfaceGrid;
