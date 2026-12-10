//! # molrs
//!
//! Unified molecular simulation toolkit. A single crate whose sub-systems are
//! modules. Six are always compiled — `op`, `core`, `perceive`, `depict`,
//! `simulation` and `optimize` (whose force-field optimizers need `ff`) — and the rest are
//! feature-gated: `builder`, `io`, `compute`, `ff`, `md`, `smiles`,
//! `conformer`, and `stream`.
//!
//! ```toml
//! molcrafts-molrs = { version = "0.17", features = ["io", "smiles"] }
//! ```
//!
//! Then:
//!
//! ```
//! # #[cfg(feature = "smiles")]
//! # {
//! use molrs::io::smiles::SmilesIr;
//!
//! let molecule = SmilesIr::parse("CCO")?.to_atomistic()?;
//! assert_eq!(molecule.n_atoms(), 3);
//! # }
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! ## Features
//!
//! - `builder`   — structure builders and site-graph assembly
//! - `io`        — file I/O (PDB, XYZ, LAMMPS, CHGCAR, Cube, …; `*.mrec`
//!   record files need `zarr`, their path doors `filesystem`)
//! - `compute`   — trajectory analysis (RDF, MSD and every time correlation,
//!   spectra, clustering, tensors)
//! - `smiles`    — the line notations: SMILES and CGsmiles (`io::smiles`,
//!   `io::cgsmiles`) and SMARTS (`perceive::smarts`), over one shared grammar
//! - `ff`        — force fields (MMFF94, PME, typifier)
//! - `conformer` — 3D conformer generation
//! - `md`        — in-process molecular dynamics: integrators and force
//!   providers; the kernels are `ff::potential` (enables `ff`)
//! - `voronoi`   — radical Voronoi tessellation (enables `compute`)
//! - `full`      — everything above
//! - `stream`    — MessagePack/JSON frames and native WebSocket streaming (not in `full`)
//!
//! ## Paths
//!
//! Every public item has exactly one path: `molrs::<subsystem>::Item`, where
//! the subsystem is a top-level module (`core`, `ff`, `io`, …) or a namespace
//! its facade keeps (`ff::potential::pair`, `core::keys`, …). Implementation files are private
//! and their facade re-exports them; nothing is flattened to the crate root.
//!
//! Default: core only, plus `rayon`. Every sub-system is opt-in; name the
//! ones you use, or `full` for all of them. `default-features = false` also
//! drops `rayon` (wasm, Pyodide).
//! Storage and compute flags: `serde`, `rayon`, `zarr`, `zarr-codecs`,
//! `filesystem`.
//!
//! ## Molecular packing
//!
//! The Packmol port lives in the standalone `molcrafts-molpack` crate
//! (<https://github.com/MolCrafts/molpack>); add it as a separate dependency
//! when needed.

#![warn(rustdoc::missing_crate_level_docs)]

// Let in-crate paths refer to this crate by its public name `molrs::` (e.g.
// `molrs::core::Frame`, `molrs::io::read_xyz`), matching how downstream code and
// doctests spell them. The sub-system modules below use this alias for their
// cross-module paths.
extern crate self as molrs;

// Op is always compiled: the numeric base beneath core (vector, rigid-motion,
// linear-algebra kernels). It names no other molrs module.
pub mod op;

// Core is always compiled: the data model (Frame, Block, Trajectory), the
// molecular graph (MolGraph, Atomistic, Topology, Element), space (SimBox,
// regions, neighbour search), numerics and units, all flat on `molrs::core`,
// with the vocabularies `core::keys`, `core::schema` and `core::constants`.
pub mod core;

// Structure builders (graphene, nanotubes, self-avoiding walks, trace
// assembly, …). Builders sit above `core` and produce frames / paths without
// depending on feature-gated analysis or force fields; `full` includes them.
#[cfg(feature = "builder")]
pub mod builder;

// Chemical perception: one layer above `core`, below `ff` / `conformer`.
// Always compiled, except SMARTS (`perceive::smarts`), which parses its
// patterns with the crate's line-notation grammar and so needs the `smiles`
// feature.
pub mod perceive;

// Molecular surfaces as triangle meshes (voxel grids, marching cubes, hulls,
// alpha shapes): one layer above `core`. Always compiled.
pub mod surface;

// The line notations' shared grammar (SMILES, SMARTS, SMILES fragment
// bodies): one AST, scanner, parser, writer and error. Crate-private; its
// public faces are `io::smiles` / `io::cgsmiles` and `perceive::smarts`, so
// io and perceive build on it without depending on each other.
#[cfg(feature = "smiles")]
pub(crate) mod line_notation;

#[cfg(feature = "io")]
pub mod io;

#[cfg(feature = "compute")]
pub mod compute;

#[cfg(feature = "ff")]
pub mod ff;

// 2D depiction: drawing coordinates for a molecular graph. Always compiled
// (core + perceive only), so every binding — molwasm included — has it.
pub mod depict;

// Geometry optimization; always compiled (its module docs say what needs `ff`).
pub mod optimize;

// The simulation protocol: what to run (stages, their algorithms, one unit
// system), independent of the engine that runs it. Data over `core` only;
// the engine codecs that write it are `io`'s. Always compiled.
pub mod simulation;

/// In-process MD. `md::MD` walks the LAMMPS phase list. Integrators,
/// evaluators, and fixes are components mounted on that list. Energy kernels
/// stay in [`ff::potential`] (the `md` feature enables `ff`).
#[cfg(feature = "md")]
pub mod md;

#[cfg(feature = "conformer")]
pub mod conformer;

// `serde::Serialize`/`Deserialize` for the core model (Frame/Block/Column/
// SimBox). Impls only; no public items. Enabled by `serde` (and by `stream`).
#[cfg(feature = "serde")]
mod serialize;

// Live `Frame` streaming: the transport encoding (MessagePack / JSON) over the
// `serde`-serializable core model, plus the WebSocket server and control
// commands that ride it. Kept out of `io` — and out of `full` — because it
// pulls third-party runtime dependencies that `io` must not acquire.
#[cfg(feature = "stream")]
pub mod stream;
