//! Supercells — the WASM face of `molrs::core::replicate_cell`.

use wasm_bindgen::prelude::*;

use super::frame::Frame;

/// `frame` repeated `na × nb × nc` times along its cell's lattice vectors,
/// as a new frame; `frame` is unchanged
/// ([`replicate_cell`](molrs::core::replicate_cell)).
///
/// Copy `(ia, ib, ic)` is every block of the frame with its atoms moved by
/// `ia·a + ib·b + ic·c`, `ic` fastest; copy `g`'s atoms are rows
/// `g·n .. (g+1)·n`. A bond across the cell boundary joins, in each copy,
/// its first atom to the other atom's copy in the neighbouring cell
/// (wrapped into the supercell). With `growCell` the box becomes the
/// supercell; otherwise it is kept.
///
/// # Errors
///
/// Throws when a count is zero, the frame has no defined cell or no
/// `atoms` positions, or a block indexes rows it cannot follow.
///
/// # Example (JavaScript)
///
/// ```js
/// const big = replicateCell(cell, 2, 2, 2, true); // 8 cells, box doubled
/// ```
#[wasm_bindgen(js_name = replicateCell)]
pub fn replicate_cell(
    frame: &Frame,
    na: usize,
    nb: usize,
    nc: usize,
    grow_cell: bool,
) -> Result<Frame, JsValue> {
    let tiled = frame.with_frame(|f| {
        molrs::core::replicate_cell(f, [na, nb, nc], grow_cell)
            .map_err(|e| JsValue::from_str(&format!("replicateCell: {e}")))
    })?;
    Frame::from_rs(tiled)
}

#[cfg(all(test, feature = "io"))]
mod tests {
    use super::*;
    use wasm_bindgen_test::*;

    const COPPER: &str = "data_Cu
_cell_length_a 3.6
_cell_length_b 3.6
_cell_length_c 3.6
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_symmetry_space_group_name_H-M 'F m -3 m'
loop_
_atom_site_label
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Cu1 0 0 0
";

    fn copper() -> Frame {
        Frame::from_rs(molrs::io::read_cif(COPPER.as_bytes()).unwrap()).unwrap()
    }

    #[wasm_bindgen_test]
    fn the_fcc_cell_repeats_into_its_supercell() {
        let big = replicate_cell(&copper(), 2, 2, 2, true).unwrap();
        big.with_frame(|f| {
            assert_eq!(f.get("atoms").unwrap().n_rows(), Some(32));
            assert_eq!(f.simbox.as_ref().unwrap().matrix()[0][0], 7.2);
            Ok::<(), JsValue>(())
        })
        .unwrap();
    }

    #[wasm_bindgen_test]
    fn a_zero_count_is_refused() {
        assert!(replicate_cell(&copper(), 0, 1, 1, true).is_err());
    }
}
