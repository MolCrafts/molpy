//! Part of [molrs](https://docs.rs/molcrafts-molrs), which re-exports it: force fields: potentials, typifiers, parameters.
//!
//! Use the crate `molcrafts-molrs`. Items marked `doc(hidden)` are for its other parts.

use molrs_core::core;
use molrs_core::op;
use molrs_core::props;
use molrs_perceive::line_notation;
use molrs_perceive::perceive;
#[cfg(test)]
use molrs_perceive::smiles;

extern crate self as molrs;

pub mod ff;
