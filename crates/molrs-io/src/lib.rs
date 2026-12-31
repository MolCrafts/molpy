//! Part of [molrs](https://docs.rs/molcrafts-molrs), which re-exports it: file formats and line notations.
//!
//! Use the crate `molcrafts-molrs`. Items marked `doc(hidden)` are for its other parts.

#[cfg(all(feature = "builder", feature = "smiles"))]
use molrs_builder::builder;
use molrs_core::core;
use molrs_core::op;
#[cfg(feature = "ff")]
use molrs_core::simulation;
#[cfg(feature = "ff")]
use molrs_ff::ff;
#[cfg(feature = "smiles")]
use molrs_perceive::line_notation;
use molrs_perceive::perceive;
#[cfg(feature = "stream")]
use molrs_stream::stream;

extern crate self as molrs;

pub mod io;
