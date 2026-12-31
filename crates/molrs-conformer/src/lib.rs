//! Part of [molrs](https://docs.rs/molcrafts-molrs), which re-exports it: 3D conformer generation.
//!
//! Use the crate `molcrafts-molrs`. Items marked `doc(hidden)` are for its other parts.

use molrs_core::core;
use molrs_core::op;
#[cfg(test)]
use molrs_core::props;
use molrs_ff::ff;
use molrs_optimize::optimize;
use molrs_perceive::perceive;
#[cfg(test)]
use molrs_perceive::smiles;

extern crate self as molrs;

pub mod conformer;
