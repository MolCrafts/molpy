//! Part of [molrs](https://docs.rs/molcrafts-molrs), which re-exports it: data model (Frame, Block, MolGraph, SimBox), units and numerics.
//!
//! Use the crate `molcrafts-molrs`. Items marked `doc(hidden)` are for its other parts.

extern crate self as molrs;

pub mod core;
pub mod op;
#[cfg(feature = "serde")]
mod serialize;
pub mod simulation;
