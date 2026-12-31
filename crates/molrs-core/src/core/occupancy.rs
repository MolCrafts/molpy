//! Unplaced atoms: the molecules a packer has not placed yet.
//!
//! A packer that grows a structure in place (molpack) keeps the row count
//! fixed and parks every molecule it has not placed exactly at the origin.
//! When more than one atom sits at `(0, 0, 0)` those atoms are unplaced; a
//! single atom there is a real atom. Bond perception leaves unplaced atoms
//! out and [`FrameChange::with_occupancy`] rebuilds when their number
//! changes.
//!
//! [`FrameChange::with_occupancy`]: crate::core::FrameChange::with_occupancy

use ndarray::ArrayView2;

use crate::op::F;

/// Which rows of `positions` (one `[x, y, z]` row per atom) are unplaced:
/// those exactly at the origin when more than one atom sits there; none
/// otherwise. The occupied count is the number of `false` entries.
pub fn unplaced_atoms(positions: ArrayView2<'_, F>) -> Vec<bool> {
    let parked: Vec<bool> = positions
        .rows()
        .into_iter()
        .map(|row| row.iter().all(|&v| v == 0.0))
        .collect();
    if parked.iter().filter(|&&p| p).count() > 1 {
        parked
    } else {
        vec![false; parked.len()]
    }
}

#[cfg(test)]
mod tests {
    use ndarray::array;

    use super::*;

    #[test]
    fn unplaced_atoms_need_more_than_one_atom_at_the_origin() {
        // Two atoms parked at the origin and a placed one: both parked rows
        // are unplaced.
        let parked = array![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
        assert_eq!(unplaced_atoms(parked.view()), [true, false, true]);
        // One atom at the origin is a real atom.
        let single = array![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
        assert_eq!(unplaced_atoms(single.view()), [false, false]);
        // Only the exact origin parks: an atom on an axis does not.
        let near = array![[0.0, 0.0, 1e-9], [0.0, 0.0, 0.0], [0.0, -0.0, 0.0]];
        assert_eq!(unplaced_atoms(near.view()), [false, true, true]);
        let empty = ndarray::Array2::<crate::op::F>::zeros((0, 3));
        assert!(unplaced_atoms(empty.view()).is_empty());
    }
}
