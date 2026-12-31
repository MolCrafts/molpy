//! Part of [molrs](https://docs.rs/molcrafts-molrs), which re-exports it: in-process molecular dynamics.
//!
//! Use the crate `molcrafts-molrs`. Items marked `doc(hidden)` are for its other parts.

use molrs_compute::compute;
use molrs_core::core;
use molrs_core::op;
use molrs_ff::ff;

extern crate self as molrs;

pub mod md;
