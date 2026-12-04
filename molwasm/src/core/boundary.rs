//! Boundary atoms — the WASM face of `molrs::core::cell_with_boundary`.
//!
//! A crystal viewer draws a cell's atoms together with their copies on its
//! faces, edges and corners (VESTA's default `0 ≤ x, y, z ≤ 1` boundary).

use wasm_bindgen::prelude::*;

use super::frame::Frame;

/// `frame`'s atoms plus their periodic copies within `reach` (Å) of the
/// cell, as a new frame; `frame` is unchanged
/// ([`cell_with_boundary`](molrs::core::cell_with_boundary)).
///
/// With a small reach, an atom on a face, edge or corner gains its copies
/// on the other faces, edges and corners. Each copy is its atom's row, every
/// column copied; the rows are the atoms, then the copies. The new frame's
/// box is the same cell, periodic on no axis — the atoms are now a finite
/// cluster, so bond perception over them does not wrap.
///
/// # Errors
///
/// Throws when `reach` is not a finite non-negative number, the frame has no
/// defined cell or no `atoms` positions, or it holds a block other than
/// `atoms`.
///
/// # Example (JavaScript)
///
/// ```js
/// const cell = readCif(text);                 // Si: the 8-atom cell
/// const shown = cellWithBoundary(cell, 0.01); // 18 atoms, as VESTA draws it
/// ```
#[wasm_bindgen(js_name = cellWithBoundary)]
pub fn cell_with_boundary(frame: &Frame, reach: f64) -> Result<Frame, JsValue> {
    let shown = frame.with_frame(|f| {
        molrs::core::cell_with_boundary(f, reach)
            .map_err(|e| JsValue::from_str(&format!("cellWithBoundary: {e}")))
    })?;
    Frame::from_rs(shown)
}

#[cfg(all(test, feature = "io"))]
mod tests {
    use super::*;
    use molrs::core::Block;
    use wasm_bindgen_test::*;

    /// One atom at the origin of a 4 Å cube, read from a P1 CIF.
    fn corner_atom() -> Frame {
        let cif = "data_corner
_cell_length_a 4
_cell_length_b 4
_cell_length_c 4
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
loop_
_space_group_symop_operation_xyz
x,y,z
loop_
_atom_site_label
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Cu1 0 0 0
";
        Frame::from_rs(molrs::io::read_cif(cif.as_bytes()).unwrap()).unwrap()
    }

    fn n_atoms(frame: &Frame) -> Option<usize> {
        frame
            .with_frame(|f| Ok(f.get("atoms").and_then(Block::n_rows)))
            .unwrap()
    }

    /// The corner atom gains the cube's seven other corners.
    #[wasm_bindgen_test]
    fn a_corner_atom_gains_every_corner() {
        let frame = corner_atom();
        let shown = cell_with_boundary(&frame, 0.01).unwrap();
        assert_eq!(n_atoms(&shown), Some(8));
        assert_eq!(n_atoms(&frame), Some(1));
    }

    #[wasm_bindgen_test]
    fn refuses_a_bad_reach_or_a_frame_without_a_cell() {
        assert!(cell_with_boundary(&corner_atom(), -1.0).is_err());
        let bare = Frame::from_rs(molrs::core::Frame::new()).unwrap();
        assert!(cell_with_boundary(&bare, 0.01).is_err());
    }
}
