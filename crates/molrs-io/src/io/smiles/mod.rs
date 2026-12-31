//! SMILES, the Simplified Molecular Input Line Entry System: a molecule as one
//! line of text (`CCO` is ethanol, `c1ccccc1` benzene).
//!
//! This module holds the notation's classes:
//!
//! - [`SmilesIr`], the parsed text — the syntax tree ([`Chain`],
//!   [`AtomNode`], [`AtomSpec`], …): [`SmilesIr::parse`] reads SMILES text,
//!   [`SmilesIr::to_atomistic`] builds the molecule (connectivity only:
//!   implicit hydrogens are not added, no coordinates are generated),
//!   [`SmilesIr::from_atomistic`] goes the other way as
//!   [`SmilesEmitOptions`] say, and its `Display` writes the text;
//!   [`SmilesIr::validate`] checks it;
//! - [`FragmentIr`], a fragment body with `CGsmiles` / `BigSMILES` bonding
//!   descriptors `[$]`, `[<]`, `[>]`, `[!]` ([`SmilesIr::from_fragment`]
//!   parses one), whose [`to_atomistic`](FragmentIr::to_atomistic) returns
//!   the descriptor map beside the graph;
//! - PSMILES, a polymer repeat unit whose two `*` are joining sites:
//!   [`SmilesIr::from_psmiles`] reads each `*` as the `$` descriptor and
//!   hands back the same [`FragmentIr`];
//! - [`SmilesError`], every refusal of the SMILES family of notations
//!   (SMILES, SMARTS, CGsmiles, PSMILES: its [`Notation`] says which);
//! - [`SmilesReader`], a `.smi` file read one molecule per line.
//!
//! The grammar is the crate's one line-notation grammar, shared with SMARTS
//! ([`crate::perceive::smarts`]): the syntax tree carries SMARTS query nodes
//! too ([`AtomQuery`], [`BondQuery`]), which a SMILES conversion refuses.
//!
//! # Pipeline
//!
//! ```text
//! SMILES text → SmilesIr::parse() → SmilesIr → SmilesIr::to_atomistic() → Atomistic
//! Atomistic → SmilesIr::from_atomistic() → SmilesIr → to_string() → SMILES text
//! fragment body → SmilesIr::from_fragment() → FragmentIr
//!     → FragmentIr::to_atomistic() → (Atomistic, descriptor map)
//! ```
//!
//! # Examples
//!
//! ```
//! use molrs::io::smiles::{SmilesEmitOptions, SmilesIr};
//!
//! let ir = SmilesIr::parse("CCO").unwrap();
//! let mol = ir.to_atomistic().unwrap();
//! assert_eq!(mol.n_atoms(), 3);
//! let text = SmilesIr::from_atomistic(&mol, &SmilesEmitOptions::default())
//!     .unwrap()
//!     .to_string();
//! assert_eq!(SmilesIr::parse(&text).unwrap().to_atomistic().unwrap().n_atoms(), 3);
//! ```

mod line_reader;

pub use line_reader::SmilesReader;
pub use molrs_perceive::smiles::{
    AromaticEmit, AtomNode, AtomPrimitive, AtomQuery, AtomSpec, BondKind, BondQuery,
    BondingDescriptor, BracketSymbol, Chain, ChainElement, Chirality, DescriptorKind, FragmentIr,
    HydrogenEmit, MultiComponentEmit, Notation, SmilesEmitOptions, SmilesError, SmilesErrorKind,
    SmilesIr, Span,
};
