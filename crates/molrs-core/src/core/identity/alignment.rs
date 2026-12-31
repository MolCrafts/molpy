//! Rows of one block permuted onto another's by `id`.

use std::collections::HashMap;

use super::ids;
use crate::core::{Block, MolRsError};

/// Which row of a moving block lands on each row of a reference block.
///
/// A trajectory format often writes coordinates in increasing-id order
/// (DCD, XTC) while the topology keeps its own file order (LAMMPS data):
/// overlaying coordinates row by row then puts them on the wrong atoms.
/// The alignment maps them by `id`:
///
/// - reference without ids → identity (rows correspond as they are);
/// - moving with ids → each moving row goes to the reference row of the
///   same id;
/// - moving without ids → its `k`-th row goes to the reference row with the
///   `k`-th smallest id (the order such formats write in).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Alignment {
    source: Option<Vec<usize>>,
}

impl Alignment {
    /// The alignment of `moving`'s rows onto `reference`'s.
    ///
    /// # Errors
    ///
    /// [`MolRsError::Validation`] when the blocks differ in row count, an id
    /// repeats, a moving id is missing from the reference, or the mapping is
    /// not a permutation.
    pub fn between(reference: &Block, moving: &Block) -> Result<Self, MolRsError> {
        let n = reference.n_rows().unwrap_or(0);
        let m = moving.n_rows().unwrap_or(0);
        if m != n {
            return Err(MolRsError::validation(format!(
                "cannot align {m} rows onto {n}"
            )));
        }
        let Some(reference_ids) = ids(reference) else {
            return Ok(Self { source: None });
        };
        let mut row_of = HashMap::with_capacity(n);
        for (row, &id) in reference_ids.iter().enumerate() {
            if row_of.insert(id, row).is_some() {
                return Err(MolRsError::validation(format!("duplicate id {id}")));
            }
        }
        let destination: Vec<usize> = match ids(moving) {
            Some(moving_ids) => moving_ids
                .iter()
                .map(|id| {
                    row_of.get(id).copied().ok_or_else(|| {
                        MolRsError::validation(format!("id {id} is missing from the reference"))
                    })
                })
                .collect::<Result<_, _>>()?,
            None => {
                let mut order: Vec<usize> = (0..n).collect();
                order.sort_by_key(|&row| reference_ids[row]);
                order
            }
        };
        let mut source = vec![usize::MAX; n];
        for (from, &to) in destination.iter().enumerate() {
            if source[to] != usize::MAX {
                return Err(MolRsError::validation(
                    "the id alignment is not a permutation",
                ));
            }
            source[to] = from;
        }
        let identity = source.iter().enumerate().all(|(row, &from)| row == from);
        Ok(Self {
            source: (!identity).then_some(source),
        })
    }

    /// Whether every row stays where it is.
    pub fn is_identity(&self) -> bool {
        self.source.is_none()
    }

    /// The moving row for each reference row, or `None` for the identity.
    pub fn source_rows(&self) -> Option<&[usize]> {
        self.source.as_deref()
    }

    /// `moving` with its rows in the reference's order.
    ///
    /// # Errors
    ///
    /// [`MolRsError::Validation`] when `moving` has fewer rows than the
    /// alignment covers.
    pub fn apply(&self, moving: &Block) -> Result<Block, MolRsError> {
        match &self.source {
            None => Ok(moving.clone()),
            Some(rows) => moving
                .select_rows(rows)
                .map_err(|e| MolRsError::validation(e.to_string())),
        }
    }
}
