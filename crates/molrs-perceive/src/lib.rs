//! Part of [molrs](https://docs.rs/molcrafts-molrs), which re-exports it: chemical perception, SMARTS, surfaces and 2D depiction.
//!
//! Use the crate `molcrafts-molrs`. Items marked `doc(hidden)` are for its other parts.

use molrs_core::core;
use molrs_core::op;
use molrs_core::props;

extern crate self as molrs;

pub mod depict;
#[doc(hidden)]
pub mod line_notation;
pub mod perceive;
#[doc(hidden)]
pub mod smiles;
pub mod surface;
