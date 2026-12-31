//! Reversible edits naming rows by `id`.

use std::collections::{HashMap, HashSet};

use super::ids;
use crate::core::{Block, Column, Frame, MolRsError, keys};
use crate::op::Idx;

/// One edit of a frame's block, naming rows by their `id`.
#[derive(Debug, Clone)]
pub enum Edit {
    /// Put `rows` into `block` — at the final row positions `at`
    /// (ascending), or appended when `None`. When the block has an `id`
    /// column, `rows` must carry one with ids new to the block. Rows put
    /// into `atoms` shift the bonds' `atomi` / `atomj` with them.
    Insert {
        /// The block edited (created when absent).
        block: String,
        /// The rows to put in.
        rows: Box<Block>,
        /// Where they end up, or `None` to append.
        at: Option<Vec<usize>>,
    },
    /// Take the rows with these ids out of `block`. Removing atoms removes
    /// the bonds that touch them and renumbers the rest.
    Remove {
        /// The block edited.
        block: String,
        /// The ids of the rows removed.
        ids: Vec<Idx>,
    },
    /// Take rows out of `block` by position (ascending) — for blocks
    /// without an `id` column, such as bonds named by their endpoints. It
    /// cascades from `atoms` as [`Edit::Remove`] does.
    RemoveRows {
        /// The block edited.
        block: String,
        /// The rows removed, ascending.
        rows: Vec<usize>,
    },
    /// Overwrite `column` of the rows with these ids with `values` (one per
    /// id, of the column's type).
    Set {
        /// The block edited.
        block: String,
        /// The ids of the rows changed.
        ids: Vec<Idx>,
        /// The column changed; it must exist.
        column: String,
        /// The new values, one per id.
        values: Column,
    },
}

/// Edits applied in order; applying a changeset yields the edited frame and
/// the changeset that restores the original exactly — the same rows, in
/// the same order, with the same values.
#[derive(Debug, Clone, Default)]
pub struct Changeset {
    edits: Vec<Edit>,
}

fn invalid(message: impl Into<String>) -> MolRsError {
    MolRsError::validation(message.into())
}

fn block_error(e: impl std::fmt::Display) -> MolRsError {
    invalid(e.to_string())
}

impl Changeset {
    /// A changeset of `edits`, applied in order.
    pub fn new(edits: Vec<Edit>) -> Self {
        Self { edits }
    }

    /// The edits.
    pub fn edits(&self) -> &[Edit] {
        &self.edits
    }

    /// `frame` with the edits applied, and the changeset undoing them;
    /// `frame` is not changed.
    ///
    /// # Errors
    ///
    /// [`MolRsError::Validation`] when an edit names a block or column that
    /// is not there, an id the block lacks (or, inserting, one it already
    /// has), a block without an `id` column where ids are needed, values of
    /// the wrong count or type, or positions that are not ascending within
    /// the final rows. Nothing is applied then.
    pub fn apply(&self, frame: &Frame) -> Result<(Frame, Changeset), MolRsError> {
        let mut out = frame.clone();
        let mut undo: Vec<Vec<Edit>> = Vec::with_capacity(self.edits.len());
        for edit in &self.edits {
            undo.push(match edit {
                Edit::Insert { block, rows, at } => insert(&mut out, block, rows, at.as_deref())?,
                Edit::Remove { block, ids } => {
                    let target = block_named(&out, block)?;
                    let mut rows = rows_of(target, block, ids)?;
                    rows.sort_unstable();
                    remove_rows(&mut out, block, &rows)?
                }
                Edit::RemoveRows { block, rows } => {
                    let n = block_named(&out, block)?.n_rows().unwrap_or(0);
                    let ascending = rows.windows(2).all(|w| w[0] < w[1]);
                    if !ascending || rows.last().is_some_and(|&r| r >= n) {
                        return Err(invalid(format!(
                            "rows removed from '{block}' must ascend within its {n} rows"
                        )));
                    }
                    remove_rows(&mut out, block, rows)?
                }
                Edit::Set {
                    block,
                    ids,
                    column,
                    values,
                } => set(&mut out, block, ids, column, values)?,
            });
        }
        let edits = undo.into_iter().rev().flatten().collect();
        Ok((out, Changeset { edits }))
    }
}

/// Rows of `block` holding `wanted`, in the order given.
fn rows_of(block: &Block, name: &str, wanted: &[Idx]) -> Result<Vec<usize>, MolRsError> {
    let present = ids(block).ok_or_else(|| invalid(format!("'{name}' has no id column")))?;
    let row_of: HashMap<Idx, usize> = present.iter().enumerate().map(|(r, &id)| (id, r)).collect();
    let mut seen = HashSet::new();
    wanted
        .iter()
        .map(|id| {
            if !seen.insert(*id) {
                return Err(invalid(format!("id {id} is named twice")));
            }
            row_of
                .get(id)
                .copied()
                .ok_or_else(|| invalid(format!("'{name}' has no row with id {id}")))
        })
        .collect()
}

fn insert(
    frame: &mut Frame,
    name: &str,
    rows: &Block,
    at: Option<&[usize]>,
) -> Result<Vec<Edit>, MolRsError> {
    let target = frame.get(name).cloned().unwrap_or_default();
    let target_had_ids = target.contains_key(keys::ID);
    let n = target.n_rows().unwrap_or(0);
    let m = rows.n_rows().unwrap_or(0);
    let new_ids = ids(rows);
    if target.contains_key(keys::ID) {
        let Some(new_ids) = &new_ids else {
            return Err(invalid(format!("rows put into '{name}' need an id column")));
        };
        let mut taken: HashSet<Idx> = ids(&target).unwrap_or_default().into_iter().collect();
        if let Some(id) = new_ids.iter().find(|id| !taken.insert(**id)) {
            return Err(invalid(format!("'{name}' already has a row with id {id}")));
        }
    }
    let positions: Vec<usize> = match at {
        None => (n..n + m).collect(),
        Some(at) => {
            let ascending = at.windows(2).all(|w| w[0] < w[1]);
            if at.len() != m || !ascending || at.last().is_some_and(|&p| p >= n + m) {
                return Err(invalid(format!(
                    "positions for {m} rows into '{name}' must ascend within its {} rows",
                    n + m
                )));
            }
            at.to_vec()
        }
    };
    // Final row p takes the next new row when p is a position, else the
    // next old one; `moved[r]` is where old row r ends up.
    let mut order = Vec::with_capacity(n + m);
    let mut moved = Vec::with_capacity(n);
    let (mut old, mut new) = (0, 0);
    for p in 0..n + m {
        if positions.get(new) == Some(&p) {
            order.push(n + new);
            new += 1;
        } else {
            order.push(old);
            moved.push(p);
            old += 1;
        }
    }
    let mut combined = target;
    combined.merge(rows).map_err(block_error)?;
    let edited = combined.select_rows(&order).map_err(block_error)?;
    frame.insert(name, edited);
    if name == "atoms" {
        renumber_bonds(frame, |row| Some(moved[row]))?;
    }
    Ok(vec![match new_ids {
        Some(ids) if target_had_ids => Edit::Remove {
            block: name.to_string(),
            ids,
        },
        _ => Edit::RemoveRows {
            block: name.to_string(),
            rows: positions,
        },
    }])
}

fn block_named<'a>(frame: &'a Frame, name: &str) -> Result<&'a Block, MolRsError> {
    frame
        .get(name)
        .ok_or_else(|| invalid(format!("frame has no '{name}' block")))
}

/// Take the ascending `removed` rows out of block `name`, cascading from
/// `atoms` to the bonds; returns the edits that put them back.
fn remove_rows(frame: &mut Frame, name: &str, removed: &[usize]) -> Result<Vec<Edit>, MolRsError> {
    let target = block_named(frame, name)?.clone();
    let n = target.n_rows().unwrap_or(0);
    let gone: HashSet<usize> = removed.iter().copied().collect();
    let kept: Vec<usize> = (0..n).filter(|r| !gone.contains(r)).collect();
    let taken = target.select_rows(removed).map_err(block_error)?;
    frame.insert(name, target.select_rows(&kept).map_err(block_error)?);

    let mut undo = vec![Edit::Insert {
        block: name.to_string(),
        rows: Box::new(taken),
        at: Some(removed.to_vec()),
    }];
    if name == "atoms" {
        let mut new_row = vec![None; n];
        for (to, &from) in kept.iter().enumerate() {
            new_row[from] = Some(to);
        }
        if let Some(bonds) = cascade_bonds(frame, &gone)? {
            undo.push(bonds);
        }
        renumber_bonds(frame, |row| new_row[row])?;
    }
    Ok(undo)
}

/// Remove the bonds touching an atom row in `gone`, returning the edit that
/// puts them back (with their original `atomi` / `atomj`).
fn cascade_bonds(frame: &mut Frame, gone: &HashSet<usize>) -> Result<Option<Edit>, MolRsError> {
    let Some(bonds) = frame.get("bonds").cloned() else {
        return Ok(None);
    };
    let ends = endpoints(&bonds)?;
    let (touching, kept): (Vec<usize>, Vec<usize>) =
        (0..ends.len()).partition(|&b| gone.contains(&ends[b][0]) || gone.contains(&ends[b][1]));
    if touching.is_empty() {
        return Ok(None);
    }
    let taken = bonds.select_rows(&touching).map_err(block_error)?;
    frame.insert("bonds", bonds.select_rows(&kept).map_err(block_error)?);
    Ok(Some(Edit::Insert {
        block: "bonds".to_string(),
        rows: Box::new(taken),
        at: Some(touching),
    }))
}

fn endpoints(bonds: &Block) -> Result<Vec<[usize; 2]>, MolRsError> {
    let column = |key: &str| {
        bonds
            .get(key)
            .and_then(Column::to_numbers)
            .ok_or_else(|| invalid(format!("bonds have no numeric '{key}' column")))
    };
    let (i, j) = (column(keys::ATOMI)?, column(keys::ATOMJ)?);
    Ok(i.iter()
        .zip(&j)
        .map(|(&a, &b)| [a as usize, b as usize])
        .collect())
}

/// Rewrite the bonds' `atomi` / `atomj` through `map` (old atom row → new).
fn renumber_bonds(
    frame: &mut Frame,
    map: impl Fn(usize) -> Option<usize>,
) -> Result<(), MolRsError> {
    let Some(mut bonds) = frame.get("bonds").cloned() else {
        return Ok(());
    };
    let ends = endpoints(&bonds)?;
    for (k, key) in [keys::ATOMI, keys::ATOMJ].into_iter().enumerate() {
        let column: Vec<Idx> = ends
            .iter()
            .map(|e| {
                map(e[k])
                    .map(|r| r as Idx)
                    .ok_or_else(|| invalid(format!("a bond names removed atom row {}", e[k])))
            })
            .collect::<Result<_, _>>()?;
        bonds
            .insert(key, ndarray::Array1::from_vec(column).into_dyn(), None)
            .map_err(block_error)?;
    }
    frame.insert("bonds", bonds);
    Ok(())
}

fn set(
    frame: &mut Frame,
    name: &str,
    wanted: &[Idx],
    column: &str,
    values: &Column,
) -> Result<Vec<Edit>, MolRsError> {
    let mut target = block_named(frame, name)?.clone();
    let rows = rows_of(&target, name, wanted)?;
    if values.shape().first().copied().unwrap_or(0) != rows.len() {
        return Err(invalid(format!(
            "{} values for {} ids",
            values.shape().first().copied().unwrap_or(0),
            rows.len()
        )));
    }
    let n = target.n_rows().unwrap_or(0);
    let old = target
        .select_columns(&[column])
        .map_err(|_| invalid(format!("'{name}' has no column '{column}'")))?;
    let previous = old.select_rows(&rows).map_err(block_error)?;
    let mut incoming = Block::new();
    incoming
        .insert(column, values.clone(), None)
        .map_err(block_error)?;
    let mut combined = old;
    combined.merge(&incoming).map_err(block_error)?;
    let position: HashMap<usize, usize> = rows.iter().enumerate().map(|(k, &r)| (r, k)).collect();
    let order: Vec<usize> = (0..n)
        .map(|r| position.get(&r).map_or(r, |&k| n + k))
        .collect();
    let written = combined.select_rows(&order).map_err(block_error)?;
    let new_column = written
        .get(column)
        .cloned()
        .ok_or_else(|| invalid(format!("'{name}' has no column '{column}'")))?;
    target
        .insert(column, new_column, None)
        .map_err(block_error)?;
    frame.insert(name, target);
    let previous_values = previous
        .get(column)
        .cloned()
        .ok_or_else(|| invalid(format!("'{name}' has no column '{column}'")))?;
    Ok(vec![Edit::Set {
        block: name.to_string(),
        ids: wanted.to_vec(),
        column: column.to_string(),
        values: previous_values,
    }])
}
