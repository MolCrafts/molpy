//! Part of [molrs](https://docs.rs/molcrafts-molrs), which re-exports it: geometry optimization.
//!
//! Use the crate `molcrafts-molrs`. Items marked `doc(hidden)` are for its other parts.

use molrs_core::core;
use molrs_core::op;
#[cfg(feature = "ff")]
use molrs_ff::ff;

pub mod optimize;
