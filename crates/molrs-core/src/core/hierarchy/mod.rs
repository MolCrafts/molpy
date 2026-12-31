//! Structural hierarchy of a frame's atoms: chain → residue → atom, and
//! molecules.
//!
//! A [`Hierarchy`] reads the canonical grouping columns of an `atoms` block
//! (`chain`, `res_id`, `icode`, `res_name`, `mol_id`) once and indexes them,
//! so a viewer's outline, a ribbon's residue trace and the selection
//! language's `byres` / `bymol` all group atoms the same way.
//!
//! - A **residue** is the set of atoms sharing `(chain, res_id, icode)`;
//!   `chain` and `icode` count only when the block has them. Residues are
//!   numbered in order of first appearance, and list their atoms in row
//!   order. An atom whose `res_id` is null belongs to no residue.
//! - A **chain** is the set of residues sharing `chain` (one unnamed chain,
//!   `""`, without the column), in order of first appearance.
//! - A **molecule** is the set of atoms sharing `mol_id`; an atom whose
//!   `mol_id` is null belongs to none.
//!
//! The frame itself is the model level: one frame, one model.
//!
//! # Example
//!
//! ```
//! use molrs::core::{Block, Frame, Hierarchy};
//! use ndarray::Array1;
//!
//! let mut atoms = Block::new();
//! let chain: Vec<String> = ["A", "A", "A", "B"].map(String::from).to_vec();
//! atoms.insert("chain", Array1::from_vec(chain).into_dyn(), None)?;
//! atoms.insert("res_id", Array1::from_vec(vec![1_u64, 1, 2, 1]).into_dyn(), None)?;
//! let mut frame = Frame::new();
//! frame.insert("atoms", atoms);
//!
//! let hierarchy = Hierarchy::from_frame(&frame);
//! assert_eq!(hierarchy.residues().len(), 3);
//! assert_eq!(hierarchy.residues()[0].atoms, [0, 1]);
//! assert_eq!(hierarchy.chains()[1].id, "B");
//! assert_eq!(hierarchy.residue_of(3), Some(2));
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use std::collections::HashMap;

use crate::core::{Block, Column, Frame, keys};
use crate::op::Idx;

/// One chain: its id and its residues (indices into
/// [`Hierarchy::residues`]), in order of first appearance.
#[derive(Debug, Clone, PartialEq)]
pub struct Chain {
    /// The `chain` value; `""` when the frame has no `chain` column.
    pub id: String,
    /// The chain's residues.
    pub residues: Vec<usize>,
}

/// One residue: the atoms sharing `(chain, res_id, icode)`.
#[derive(Debug, Clone, PartialEq)]
pub struct Residue {
    /// Index of the residue's chain in [`Hierarchy::chains`].
    pub chain: usize,
    /// The `res_id` value.
    pub res_id: Idx,
    /// The insertion code; `""` without an `icode` column.
    pub icode: String,
    /// `res_name` of the residue's first atom; `""` without the column.
    pub name: String,
    /// The residue's atom rows, ascending.
    pub atoms: Vec<usize>,
}

/// One molecule: the atoms sharing `mol_id`.
#[derive(Debug, Clone, PartialEq)]
pub struct Molecule {
    /// The `mol_id` value.
    pub mol_id: Idx,
    /// The molecule's atom rows, ascending.
    pub atoms: Vec<usize>,
}

/// Chains, residues and molecules of one frame's atoms. See the module
/// documentation for how atoms are grouped.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Hierarchy {
    chains: Vec<Chain>,
    residues: Vec<Residue>,
    residue_of: Vec<Option<usize>>,
    molecules: Vec<Molecule>,
    molecule_of: Vec<Option<usize>>,
}

/// A text column's cells. Block insertion holds every canonical key to its
/// schema type, so `chain` / `icode` / `res_name` are text when present.
fn texts<'a>(atoms: &'a Block, key: &str) -> Option<Vec<&'a str>> {
    match atoms.get(key)? {
        Column::String(a) => Some(a.iter().map(String::as_str).collect()),
        _ => None,
    }
}

/// An id column's cells, `None` where null. `res_id` / `mol_id` are
/// unsigned ids when present (see [`texts`]).
fn ids(atoms: &Block, key: &str) -> Option<Vec<Option<Idx>>> {
    let Column::Uint(a) = atoms.get(key)? else {
        return None;
    };
    let valid = atoms.validity(key);
    Some(
        a.iter()
            .enumerate()
            .map(|(i, &id)| valid.is_none_or(|v| v[i]).then_some(id))
            .collect(),
    )
}

impl Hierarchy {
    /// Index the `atoms` block of `frame` (empty without one).
    pub fn from_frame(frame: &Frame) -> Self {
        frame.get("atoms").map(Self::from_atoms).unwrap_or_default()
    }

    /// Index a block of atoms.
    pub fn from_atoms(atoms: &Block) -> Self {
        let n = atoms.n_rows().unwrap_or(0);
        let mut hierarchy = Self {
            residue_of: vec![None; n],
            molecule_of: vec![None; n],
            ..Self::default()
        };
        if let Some(res_id) = ids(atoms, keys::RES_ID) {
            hierarchy.index_residues(
                &res_id,
                texts(atoms, keys::CHAIN).as_deref(),
                texts(atoms, keys::ICODE).as_deref(),
                texts(atoms, keys::RES_NAME).as_deref(),
            );
        }
        if let Some(mol_id) = ids(atoms, keys::MOL_ID) {
            hierarchy.index_molecules(&mol_id);
        }
        hierarchy
    }

    fn index_residues(
        &mut self,
        res_id: &[Option<Idx>],
        chain: Option<&[&str]>,
        icode: Option<&[&str]>,
        res_name: Option<&[&str]>,
    ) {
        let text = |column: Option<&[&str]>, i: usize| -> String {
            column.map_or_else(String::new, |c| c[i].to_string())
        };
        let mut chain_index: HashMap<String, usize> = HashMap::new();
        let mut residue_index: HashMap<(String, Idx, String), usize> = HashMap::new();
        for (i, id) in res_id.iter().enumerate() {
            let Some(id) = *id else {
                continue;
            };
            let (chain_id, code) = (text(chain, i), text(icode, i));
            let key = (chain_id.clone(), id, code.clone());
            let r = match residue_index.get(&key) {
                Some(&r) => r,
                None => {
                    let c = *chain_index.entry(chain_id.clone()).or_insert_with(|| {
                        self.chains.push(Chain {
                            id: chain_id,
                            residues: Vec::new(),
                        });
                        self.chains.len() - 1
                    });
                    let r = self.residues.len();
                    self.chains[c].residues.push(r);
                    self.residues.push(Residue {
                        chain: c,
                        res_id: id,
                        icode: code,
                        name: text(res_name, i),
                        atoms: Vec::new(),
                    });
                    residue_index.insert(key, r);
                    r
                }
            };
            self.residues[r].atoms.push(i);
            self.residue_of[i] = Some(r);
        }
    }

    fn index_molecules(&mut self, mol_id: &[Option<Idx>]) {
        let mut molecule_index: HashMap<Idx, usize> = HashMap::new();
        for (i, id) in mol_id.iter().enumerate() {
            let Some(id) = *id else {
                continue;
            };
            let m = *molecule_index.entry(id).or_insert_with(|| {
                self.molecules.push(Molecule {
                    mol_id: id,
                    atoms: Vec::new(),
                });
                self.molecules.len() - 1
            });
            self.molecules[m].atoms.push(i);
            self.molecule_of[i] = Some(m);
        }
    }

    /// Number of atoms indexed.
    pub fn n_atoms(&self) -> usize {
        self.residue_of.len()
    }

    /// The chains, in order of first appearance.
    pub fn chains(&self) -> &[Chain] {
        &self.chains
    }

    /// The residues, in order of first appearance.
    pub fn residues(&self) -> &[Residue] {
        &self.residues
    }

    /// The molecules, in order of first appearance.
    pub fn molecules(&self) -> &[Molecule] {
        &self.molecules
    }

    /// The residue holding atom row `atom`, if any.
    pub fn residue_of(&self, atom: usize) -> Option<usize> {
        self.residue_of.get(atom).copied().flatten()
    }

    /// The molecule holding atom row `atom`, if any.
    pub fn molecule_of(&self, atom: usize) -> Option<usize> {
        self.molecule_of.get(atom).copied().flatten()
    }
}

#[cfg(test)]
mod tests;
