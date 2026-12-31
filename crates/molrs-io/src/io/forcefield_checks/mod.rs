//! The force fields of `ff` against the files that engines write and read.

mod builtin_conformance;
mod dihedral_charmm;
mod engine_codec_check;
mod equivalence_check;
mod ir_invariance;
mod one_four_check;
mod openmm_check;
mod opls_typing;
#[cfg(feature = "zarr")]
mod records;
