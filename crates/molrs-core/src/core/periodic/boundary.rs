//! A cell's atoms with their copies on its boundary — what a crystal viewer
//! draws for the range `0 ≤ x, y, z ≤ 1` (VESTA's default "boundary").

use super::ghosts::GhostSet;
use super::{atom_columns, atom_rows, cell_atoms, lattice_shifts};
use crate::core::{Cell, Frame, SimBox};
use crate::op::F;

/// `frame`'s atoms plus their periodic copies on the cell's boundary, as a
/// finite set of atoms.
///
/// The `atoms` are taken as the content of one periodic cell, inside it (as
/// a crystal read from a CIF is). A copy of an atom translated by a lattice
/// vector is added when it lies within `reach` (Å) of the cell
/// ([`GhostSet::borders`]): with a small reach, an atom on a face, edge or
/// corner gains its copies on the other faces, edges and corners, and an
/// interior atom none. Each copy is its atom's row, every column copied; the
/// rows are the atoms, then the copies. Other blocks are kept as they are:
/// their rows still index the atoms, which keep their rows, and a copy
/// joins none of them (bonds among the copies are perceived afresh). A row
/// joining atoms across the cell boundary is refused: in the finite
/// cluster it would stretch across the cell, its partner's copy unjoined.
///
/// The result's box is the same cell, periodic on no axis: with the copies
/// in, the atoms are a finite cluster, and a neighbour search over them
/// (bond perception) must not wrap. `frame` is not changed.
///
/// # Errors
///
/// A frame without a defined cell or without an `atoms` block with float
/// `x` / `y` / `z`, a row (a bond) joining atoms across the cell boundary —
/// perceive bonds after the boundary instead — or a `reach`
/// [`GhostSet::borders`] refuses.
pub fn cell_with_boundary(frame: &Frame, reach: F) -> Result<Frame, String> {
    let fail = |e: String| format!("cell_with_boundary: {e}");
    let (simbox, atoms, owned) = cell_atoms(frame).map_err(fail)?;
    for (name, block) in frame.iter() {
        let columns = atom_columns(name, block);
        let [anchor, others @ ..] = columns.as_slice() else {
            continue;
        };
        let anchors = atom_rows(name, block, anchor).map_err(fail)?;
        for column in others {
            let ends = atom_rows(name, block, column).map_err(fail)?;
            let shifts = lattice_shifts(simbox, &owned, &anchors, &ends);
            if let Some(row) = shifts.iter().position(|s| *s != [0; 3]) {
                return Err(fail(format!(
                    "'{name}' row {row} joins atoms across the cell boundary, which the \
                     copies would not follow; perceive bonds after the boundary"
                )));
            }
        }
    }
    let ghosts = GhostSet::borders(simbox, owned.view(), reach).map_err(|e| fail(e.to_string()))?;

    let rows: Vec<usize> = (0..owned.nrows())
        .chain(ghosts.owner().iter().map(|&o| o as usize))
        .collect();
    let mut with_copies = atoms.select_rows(&rows).map_err(|e| fail(e.to_string()))?;
    let positions = ghosts
        .combined(owned.view())
        .map_err(|e| fail(e.to_string()))?;
    with_copies
        .set_coords(positions.view())
        .map_err(|e| fail(e.to_string()))?;

    let mut out = frame.clone();
    out.insert("atoms", with_copies);
    out.simbox = Some(
        SimBox::new(Cell::Matrix(simbox.matrix()), simbox.origin(), [false; 3])
            .map_err(|e| fail(e.to_string()))?,
    );
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::Block;

    const A: F = 5.43;
    /// The eight atoms of the diamond cell, fractional.
    const DIAMOND: [[F; 3]; 8] = [
        [0.0, 0.0, 0.0],
        [0.0, 0.5, 0.5],
        [0.5, 0.0, 0.5],
        [0.5, 0.5, 0.0],
        [0.25, 0.25, 0.25],
        [0.25, 0.75, 0.75],
        [0.75, 0.25, 0.75],
        [0.75, 0.75, 0.25],
    ];

    fn cell_of(fracs: &[[F; 3]]) -> Frame {
        let mut atoms = Block::new();
        let xyz = ndarray::Array2::from_shape_fn((fracs.len(), 3), |(i, k)| fracs[i][k] * A);
        atoms.set_coords(xyz.view()).unwrap();
        atoms
            .insert(
                "element",
                ndarray::Array1::from_elem(fracs.len(), "Si".to_string()).into_dyn(),
                None,
            )
            .unwrap();
        let mut frame = Frame::new();
        frame.insert("atoms", atoms);
        frame.simbox = Some(SimBox::new(Cell::Lengths([A; 3]), [0.0; 3], [true; 3]).unwrap());
        frame
    }

    /// The corner atom gains the seven other corners, each face-centred
    /// atom the opposite face: 8 + 7 + 3 = 18, as VESTA draws silicon.
    #[test]
    fn the_diamond_cell_gains_its_corner_and_face_copies() {
        let frame = cell_of(&DIAMOND);
        let out = cell_with_boundary(&frame, 1e-2).unwrap();
        let atoms = out.get("atoms").unwrap();
        assert_eq!(atoms.n_rows(), Some(18));
        let element = atoms.get("element").unwrap().get::<String>().unwrap();
        assert!(element.iter().all(|s| s == "Si"));
        let xyz = atoms.coords().unwrap();
        // The first rows are the atoms as given; every copy lies on the
        // closed cell, and the far corner is among them.
        assert_eq!(xyz.row(4).to_vec(), vec![0.25 * A; 3]);
        for v in xyz.iter() {
            assert!((-1e-9..=A + 1e-9).contains(v));
        }
        assert!(
            xyz.rows()
                .into_iter()
                .any(|r| r.iter().all(|v| (v - A).abs() < 1e-9))
        );
        // A finite set on the same cell; the input is untouched.
        let simbox = out.simbox.as_ref().unwrap();
        assert_eq!(simbox.pbc(), [false; 3]);
        assert_eq!(simbox.matrix(), frame.simbox.as_ref().unwrap().matrix());
        assert_eq!(frame.get("atoms").unwrap().n_rows(), Some(8));
    }

    #[test]
    fn an_interior_atom_has_no_boundary_copy() {
        let out = cell_with_boundary(&cell_of(&[[0.3, 0.4, 0.5]]), 1e-2).unwrap();
        assert_eq!(out.get("atoms").unwrap().n_rows(), Some(1));
    }

    #[test]
    fn what_has_no_boundary_is_refused() {
        let mut no_cell = cell_of(&DIAMOND);
        no_cell.simbox = None;
        assert!(
            cell_with_boundary(&no_cell, 1e-2)
                .unwrap_err()
                .contains("cell")
        );

        assert!(cell_with_boundary(&cell_of(&DIAMOND), -1.0).is_err());
    }

    /// A bond across the cell boundary (the corner atom to the far
    /// interior one, whose nearest image is through the faces) has no place
    /// in the finite cluster: refused, not drawn stretched across the cell.
    #[test]
    fn a_bond_across_the_boundary_is_refused() {
        let mut bonded = cell_of(&DIAMOND);
        let mut bonds = Block::new();
        for (column, atom) in [("atomi", 0), ("atomj", 7)] {
            bonds
                .insert(
                    column,
                    ndarray::Array1::from_vec(vec![atom as crate::op::Idx]).into_dyn(),
                    None,
                )
                .unwrap();
        }
        bonded.insert("bonds", bonds);
        let err = cell_with_boundary(&bonded, 1e-2).unwrap_err();
        assert!(err.contains("across the cell boundary"), "{err}");
    }

    /// A bond keeps indexing the atoms it joined — they keep their rows,
    /// the copies come after them — and no copy is bonded.
    #[test]
    fn other_blocks_are_kept_and_still_index_the_atoms() {
        let mut bonded = cell_of(&DIAMOND);
        let mut bonds = Block::new();
        for (column, atom) in [("atomi", 0), ("atomj", 4)] {
            bonds
                .insert(
                    column,
                    ndarray::Array1::from_vec(vec![atom as crate::op::Idx]).into_dyn(),
                    None,
                )
                .unwrap();
        }
        bonded.insert("bonds", bonds);
        let out = cell_with_boundary(&bonded, 1e-2).unwrap();
        assert_eq!(out.get("atoms").unwrap().n_rows(), Some(18));
        let kept = &out["bonds"];
        assert_eq!(kept.n_rows(), Some(1));
        for (column, atom) in [("atomi", 0), ("atomj", 4)] {
            let ends = kept.get(column).unwrap().get::<crate::op::Idx>().unwrap();
            assert_eq!(ends.iter().copied().collect::<Vec<_>>(), vec![atom]);
        }
    }
}
