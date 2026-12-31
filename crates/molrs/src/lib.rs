//! # molrs
//!
//! Unified molecular simulation toolkit. Its sub-systems are crates of their own
//! (`molcrafts-molrs-core`, `molcrafts-molrs-io`, ...), which this one re-exports as
//! modules; depend on this one only. Seven are always there — `op`, `core`, `perceive`, `depict`,
//! `surface`, `simulation` and `optimize` (whose force-field optimizers need `ff`) — and the rest are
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

pub use molrs_core::{core, op, props, simulation};
pub use molrs_optimize::optimize;
pub use molrs_perceive::{depict, perceive, surface};

#[cfg(feature = "builder")]
pub use molrs_builder::builder;
#[cfg(feature = "compute")]
pub use molrs_compute::compute;
#[cfg(feature = "conformer")]
pub use molrs_conformer::conformer;
#[cfg(feature = "ff")]
pub use molrs_ff::ff;
#[cfg(feature = "io")]
pub use molrs_io::io;
#[cfg(feature = "md")]
pub use molrs_md::md;
#[cfg(feature = "stream")]
pub use molrs_stream::stream;
