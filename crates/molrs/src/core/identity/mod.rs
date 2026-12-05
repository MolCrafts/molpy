//! Stable identity: rows named by an `id` column instead of their position.
//!
//! A row number changes whenever a row before it is added or removed; an
//! `id` does not. This module is the vocabulary built on that:
//!
//! - [`Alignment`] permutes one block's rows onto another's by `id` (a
//!   trajectory's coordinates onto a topology's atoms);
//! - [`IdGraph`] is a bond graph keyed by atom and bond ids, which survives
//!   additions and removals without renumbering;
//! - [`Changeset`] is a list of reversible [`Edit`]s naming rows by `id`:
//!   applying one yields the edited frame and the changeset that undoes it;
//! - [`FrameChange`] says what changed between two frames — only
//!   positions, the bonds, or everything a viewer must rebuild;
//! - [`with_trajectory`] lays a trajectory frame's [`PER_FRAME_KEYS`]
//!   columns over a topology's atoms, aligned by `id`.

use crate::core::Block;
use crate::core::keys;
use crate::op::Idx;

mod alignment;
mod change;
mod changeset;
mod graph;
mod trajectory;

pub use alignment::Alignment;
pub use change::{ChangeKind, ChangeStage, FrameChange};
pub use changeset::{Changeset, Edit};
pub use graph::IdGraph;
pub use trajectory::{PER_FRAME_KEYS, with_trajectory};

/// The ids in `block`'s `id` column, or `None` without one (or when it
/// holds anything but non-negative whole numbers).
pub(crate) fn ids(block: &Block) -> Option<Vec<Idx>> {
    block
        .get(keys::ID)?
        .to_numbers()?
        .into_iter()
        .map(|v| (v >= 0.0 && v.fract() == 0.0).then_some(v as Idx))
        .collect()
}

#[cfg(test)]
mod tests;
