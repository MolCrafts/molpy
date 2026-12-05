//! Pairs through every lattice image — the WASM face of
//! `molrs::core::image_pairs`.
//!
//! In a cell whose periodic plane spacing is at most twice the cutoff one
//! atom pair can be within the cutoff through two images, and a
//! minimum-image search keeps only one. `imagePairs` lists every image.
//!
//! # Example (JavaScript)
//!
//! ```js
//! if (needsImages(frame.simbox, 2.0)) {
//!   const pairs = imagePairs(frame, 2.0);
//!   pairs.i(); pairs.j(); pairs.images(); pairs.disp(); pairs.distance();
//! }
//! ```

use wasm_bindgen::prelude::*;

use super::frame::Frame;
use super::simbox::Box as WasmBox;
use crate::core::frame_coords;

/// Pairs within a cutoff, one per lattice image, `i <= j`.
#[wasm_bindgen]
#[derive(Debug, Clone)]
pub struct ImagePairs {
    pairs: Vec<molrs::core::ImagePair>,
}

#[wasm_bindgen]
impl ImagePairs {
    /// Number of pairs.
    #[wasm_bindgen(getter)]
    pub fn count(&self) -> usize {
        self.pairs.len()
    }

    /// First atom row of each pair.
    pub fn i(&self) -> Vec<u32> {
        self.pairs.iter().map(|p| p.i as u32).collect()
    }

    /// Second atom row of each pair.
    pub fn j(&self) -> Vec<u32> {
        self.pairs.iter().map(|p| p.j as u32).collect()
    }

    /// The lattice translation of `j` each pair reaches, xyz triples: the
    /// pair runs from `r_i` to `r_j + H·image`.
    pub fn images(&self) -> Vec<i32> {
        self.pairs.iter().flat_map(|p| p.image).collect()
    }

    /// `r_j + H·image − r_i` per pair, xyz triples (Å).
    pub fn disp(&self) -> Vec<f64> {
        self.pairs.iter().flat_map(|p| p.disp).collect()
    }

    /// Distance per pair (Å).
    pub fn distance(&self) -> Vec<f64> {
        self.pairs.iter().map(|p| p.distance).collect()
    }
}

/// Whether a minimum-image search of `cutoff` (Å) can miss a partner in
/// `simbox`: a periodic axis whose plane spacing is at most twice it.
#[wasm_bindgen(js_name = needsImages)]
pub fn needs_images(simbox: &WasmBox, cutoff: f64) -> bool {
    molrs::core::needs_images(&simbox.inner, cutoff)
}

/// Every pair of `frame`'s atoms within `cutoff` (Å) through every lattice
/// image of its box. Positions need not be wrapped; images are relative to
/// them as given.
///
/// @throws when the frame has no box or no positions, or the cutoff is not
/// a non-negative length.
#[wasm_bindgen(js_name = imagePairs)]
pub fn image_pairs(frame: &Frame, cutoff: f64) -> Result<ImagePairs, JsValue> {
    frame.with_frame(|f| {
        let simbox = f
            .simbox
            .as_ref()
            .ok_or_else(|| JsValue::from_str("imagePairs: the frame has no box"))?;
        let positions = frame_coords(f)?;
        molrs::core::image_pairs(simbox, positions.view(), cutoff)
            .map(|pairs| ImagePairs { pairs })
            .map_err(|e| JsValue::from_str(&format!("imagePairs: {e}")))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use molrs::core::{Block, Cell, SimBox};
    use ndarray::Array1;
    use wasm_bindgen_test::*;

    #[wasm_bindgen_test]
    fn a_thin_cell_lists_both_images_of_a_pair() {
        let mut atoms = Block::new();
        for (key, values) in [("x", [1.95, 0.0]), ("y", [1.95, 1.95]), ("z", [1.95, 1.95])] {
            atoms
                .insert(key, Array1::from_vec(values.to_vec()).into_dyn(), None)
                .unwrap();
        }
        let mut rs = molrs::core::Frame::new();
        rs.insert("atoms", atoms);
        rs.simbox = Some(SimBox::new(Cell::Lengths([3.9; 3]), [0.0; 3], [true; 3]).unwrap());
        let pairs = image_pairs(&Frame::from_rs(rs).unwrap(), 2.0).unwrap();
        assert_eq!(pairs.count(), 2);
        let mut images = pairs.images();
        images.sort_unstable();
        assert_eq!(images, [0, 0, 0, 0, 0, 1]);
        assert!(pairs.distance().iter().all(|d| (d - 1.95).abs() < 1e-9));
    }
}
