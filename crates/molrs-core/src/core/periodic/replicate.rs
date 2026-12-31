//! A periodic cell repeated along its lattice vectors — a supercell, as a
//! viewer's "Replicate" draws it.

use ndarray::Array2;

use super::{atom_columns, atom_rows, cell_atoms, lattice_shifts};
use crate::core::Frame;
use crate::op::{F, Idx};

/// `frame` repeated `counts = [na, nb, nc]` times along its cell's lattice
/// vectors: copy `(ia, ib, ic)` is every block of the frame
/// ([`Frame::replicate`]) with its atoms moved by `ia·a + ib·b + ic·c`.
/// Copies are in that order, `ic` fastest; copy `g`'s atoms are rows
/// `g·n .. (g+1)·n`.
///
/// A row that joins atoms across the cell boundary — a bond whose stored
/// pair is not the nearest image — joins, in each copy, the anchor (its
/// first atom) to the other atom's copy in the neighbouring cell, wrapped
/// into the supercell: the copies are bonded to each other, not stretched
/// back across their own cell. With `grow_cell` the box becomes the
/// supercell (each lattice vector scaled by its count); otherwise it is
/// kept. `frame` is not changed.
///
/// # Errors
///
/// A frame without a defined cell or without `atoms` positions, a cell
/// periodic on no axis (a finite cluster, such as
/// [`cell_with_boundary`](super::cell_with_boundary) makes, has no lattice to
/// repeat), a count of zero, or a block [`Frame::replicate`] refuses.
pub fn replicate_cell(frame: &Frame, counts: [usize; 3], grow_cell: bool) -> Result<Frame, String> {
    let fail = |e: String| format!("replicate_cell: {e}");
    if counts.contains(&0) {
        return Err(fail(format!("counts {counts:?} must each be at least 1")));
    }
    let (simbox, _, owned) = cell_atoms(frame).map_err(fail)?;
    if !simbox.pbc().contains(&true) {
        return Err(fail(
            "the cell is periodic on no axis: a finite cluster has no lattice to repeat".into(),
        ));
    }
    let n = owned.nrows();
    let copies = counts.iter().product::<usize>();
    let cell_of = |g: usize| {
        [
            g / (counts[1] * counts[2]),
            (g / counts[2]) % counts[1],
            g % counts[2],
        ]
    };

    let mut out = frame.replicate(copies).map_err(|e| fail(e.to_string()))?;

    let h = simbox.matrix();
    let positions = Array2::from_shape_fn((n * copies, 3), |(row, k)| {
        let shift = cell_of(row / n);
        owned[[row % n, k]] + (0..3).map(|j| h[k][j] * shift[j] as F).sum::<F>()
    });
    out.get_mut("atoms")
        .expect("replicate keeps the atoms block")
        .set_coords(positions.view())
        .map_err(|e| fail(e.to_string()))?;

    for (name, block) in frame.iter() {
        let columns = atom_columns(name, block);
        let [anchor, others @ ..] = columns.as_slice() else {
            continue;
        };
        let rows = block.n_rows().unwrap_or(0);
        let anchors = atom_rows(name, block, anchor).map_err(fail)?;
        for column in others {
            let ends = atom_rows(name, block, column).map_err(fail)?;
            let shifts = lattice_shifts(simbox, &owned, &anchors, &ends);
            let tiled = out
                .get_mut(name)
                .and_then(|b| b.get_mut(column))
                .and_then(|c| c.get_mut::<Idx>())
                .expect("replicate keeps every column");
            for (row, value) in tiled.iter_mut().enumerate() {
                let (g, r) = (row / rows, row % rows);
                let here = cell_of(g);
                let there: [usize; 3] = std::array::from_fn(|k| {
                    (here[k] as i64 - shifts[r][k]).rem_euclid(counts[k] as i64) as usize
                });
                let copy = (there[0] * counts[1] + there[1]) * counts[2] + there[2];
                *value = (ends[r] + copy * n) as Idx;
            }
        }
    }

    if grow_cell {
        let scale = Array2::from_diag(&ndarray::arr1(&counts.map(|c| c as F)));
        out.simbox = Some(
            simbox
                .transformed(&scale)
                .map_err(|e| fail(e.to_string()))?,
        );
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{Block, Cell, SimBox};
    use ndarray::{Array1, array};

    const A: F = 4.0;

    /// Two atoms bonded across the x face: atom 0 at x = 0.5, atom 1 at
    /// x = 3.5 — 1 Å apart through the boundary.
    fn crossing_pair() -> Frame {
        let mut atoms = Block::new();
        atoms
            .set_coords(array![[0.5, 1.0, 1.0], [3.5, 1.0, 1.0]].view())
            .unwrap();
        atoms
            .insert(
                "element",
                Array1::from_vec(vec!["C".to_string(), "O".to_string()]).into_dyn(),
                None,
            )
            .unwrap();
        let mut bonds = Block::new();
        bonds
            .insert("atomi", Array1::from_vec(vec![0 as Idx]).into_dyn(), None)
            .unwrap();
        bonds
            .insert("atomj", Array1::from_vec(vec![1 as Idx]).into_dyn(), None)
            .unwrap();
        let mut frame = Frame::new();
        frame.insert("atoms", atoms);
        frame.insert("bonds", bonds);
        frame.simbox = Some(SimBox::new(Cell::Lengths([A; 3]), [0.0; 3], [true; 3]).unwrap());
        frame
    }

    fn column(frame: &Frame, block: &str, name: &str) -> Vec<Idx> {
        frame[block]
            .get(name)
            .unwrap()
            .get::<Idx>()
            .unwrap()
            .iter()
            .copied()
            .collect()
    }

    /// A finite cluster (a box periodic on no axis, as the boundary leaves
    /// it) has no lattice to repeat: refused, not tiled.
    #[test]
    fn a_cell_periodic_on_no_axis_is_refused() {
        let mut cluster = crossing_pair();
        cluster.simbox = Some(SimBox::new(Cell::Lengths([A; 3]), [0.0; 3], [false; 3]).unwrap());
        let err = replicate_cell(&cluster, [2, 1, 1], true).unwrap_err();
        assert!(err.contains("periodic on no axis"), "{err}");
    }

    #[test]
    fn copies_are_moved_by_the_lattice_vectors_in_order() {
        let out = replicate_cell(&crossing_pair(), [2, 1, 3], true).unwrap();
        let x = out["atoms"].coords().unwrap();
        assert_eq!(x.nrows(), 12);
        // Copy g = (ia·1 + ib)·3 + ic: copy 1 is (0,0,1), copy 3 is (1,0,0).
        assert_eq!(x.row(2).to_vec(), vec![0.5, 1.0, 1.0 + A]);
        assert_eq!(x.row(6).to_vec(), vec![0.5 + A, 1.0, 1.0]);
        let element = out["atoms"]
            .get("element")
            .unwrap()
            .get::<String>()
            .unwrap();
        assert_eq!(element[[7]], "O");
        let grown = out.simbox.as_ref().unwrap().matrix();
        assert_eq!(
            [grown[0][0], grown[1][1], grown[2][2]],
            [2.0 * A, A, 3.0 * A]
        );
    }

    /// The bond crosses −x: in copy 1 (the right cell) atom 0 joins copy
    /// 0's atom 1, the neighbour 1 Å away; in copy 0 it wraps to copy 1.
    #[test]
    fn a_bond_across_the_boundary_joins_the_neighbouring_copy() {
        let out = replicate_cell(&crossing_pair(), [2, 1, 1], false).unwrap();
        assert_eq!(column(&out, "bonds", "atomi"), vec![0, 2]);
        assert_eq!(column(&out, "bonds", "atomj"), vec![3, 1]);
        let x = out["atoms"].coords().unwrap();
        let d = (x[[2, 0]] - x[[1, 0]]).abs();
        assert!((d - 1.0).abs() < 1e-12, "{d}");
        // The box is kept.
        assert_eq!(out.simbox.as_ref().unwrap().matrix()[0][0], A);
    }

    #[test]
    fn a_bond_inside_the_cell_stays_in_its_copy() {
        let mut frame = crossing_pair();
        let atoms = frame.get_mut("atoms").unwrap();
        atoms
            .set_coords(array![[1.0, 1.0, 1.0], [2.0, 1.0, 1.0]].view())
            .unwrap();
        let out = replicate_cell(&frame, [1, 2, 1], true).unwrap();
        assert_eq!(column(&out, "bonds", "atomi"), vec![0, 2]);
        assert_eq!(column(&out, "bonds", "atomj"), vec![1, 3]);
    }

    #[test]
    fn what_cannot_be_replicated_is_refused() {
        assert!(
            replicate_cell(&crossing_pair(), [1, 0, 1], true)
                .unwrap_err()
                .contains("at least 1")
        );
        let mut no_cell = crossing_pair();
        no_cell.simbox = None;
        assert!(
            replicate_cell(&no_cell, [2, 1, 1], true)
                .unwrap_err()
                .contains("cell")
        );
    }
}
