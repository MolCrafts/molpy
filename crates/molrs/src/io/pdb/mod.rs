//! PDB, the Protein Data Bank coordinate format (PDB 3.3,
//! <https://www.wwpdb.org/documentation/file-format-content/format33/sect9.html>).
//!
//! The doors are functions of [`crate::io`]: [`read_pdb`](crate::io::read_pdb)
//! (the first `MODEL`) and [`write_pdb`](crate::io::write_pdb) (one frame, with
//! `END`). This module holds the format's classes: [`PdbReader`] (every `MODEL`,
//! random access; [`PdbReader::open`] opens a path or bytes), [`PdbWriter`]
//! ([`PdbWriter::create`] writes one `MODEL` per frame), and
//! [`PdbIndexBuilder`], the chunked frame indexer, whose frames
//! [`read_pdb_model`] decodes.
//!
//! `HELIX` and `SHEET` are read as the
//! [`secondary_structure`](crate::core::keys::SECONDARY_STRUCTURE) column of
//! `atoms`; the writer emits neither.

pub(crate) mod codec;
pub(crate) mod labels;

pub use codec::{PdbIndexBuilder, PdbReader, PdbWriter, read_pdb_model};
