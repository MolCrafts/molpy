//! 2D depiction — the WASM face of [`molrs::depict`].
//!
//! [`Depictor::layout`] gives every atom of a molecule a drawing position in
//! the `z = 0` plane (rings as regular polygons, chains as a 120° zigzag,
//! disconnected species side by side), as a 2D sketch draws it.
//!
//! # Example (JavaScript)
//!
//! ```js
//! const flat = new Depictor().layout(SmilesIr.parse("c1ccccc1O").toFrame());
//! flat.get("atoms").copy("x");   // drawing coordinates, bonds 1.5 long
//! new Depictor().complete(frame); // keeps x/y every atom already has
//! ```

use wasm_bindgen::prelude::*;

use crate::core::frame::Frame;
use crate::perceive::frame_out;

/// Lays a molecular graph out in 2D for drawing.
#[wasm_bindgen]
#[derive(Debug, Clone, Copy)]
pub struct Depictor {
    inner: molrs::depict::Depictor,
}

#[wasm_bindgen]
impl Depictor {
    /// A depictor drawing every bond `bondLength` long (default 1.5).
    ///
    /// @throws when `bondLength` is not a finite positive number.
    #[wasm_bindgen(constructor)]
    pub fn new(bond_length: Option<f64>) -> Result<Depictor, JsValue> {
        let inner = match bond_length {
            None => molrs::depict::Depictor::default(),
            Some(length) => molrs::depict::Depictor::new(length)
                .map_err(|e| JsValue::from_str(&format!("Depictor: {e}")))?,
        };
        Ok(Depictor { inner })
    }

    /// The bond length this depictor draws.
    #[wasm_bindgen(getter, js_name = bondLength)]
    pub fn bond_length(&self) -> f64 {
        self.inner.bond_length()
    }

    /// A new frame: `frame`'s molecule with `x` / `y` from the layout and
    /// `z = 0` on every atom, replacing any coordinates it had. Every other
    /// column travels unchanged; `frame` itself is not changed. Input needs
    /// `"atoms"` and, for anything but isolated atoms, `"bonds"`
    /// (`atomi` / `atomj`).
    ///
    /// @throws when the frame cannot be read as a molecule.
    pub fn layout(&self, frame: &Frame) -> Result<Frame, JsValue> {
        frame_out(frame, "Depictor.layout", |mol| self.inner.layout(mol))
    }

    /// A new frame: `frame` unchanged when every atom already has a finite
    /// `x` and `y` (drawn or read coordinates win), otherwise
    /// [`layout`](Self::layout) of it.
    ///
    /// @throws when the frame cannot be read as a molecule.
    pub fn complete(&self, frame: &Frame) -> Result<Frame, JsValue> {
        frame_out(frame, "Depictor.complete", |mol| self.inner.complete(mol))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use molrs::core::{Block, keys};
    use molrs::op::Idx;
    use ndarray::Array1;
    use wasm_bindgen_test::*;

    /// A six-membered carbon ring, no coordinates.
    fn ring() -> Frame {
        let mut atoms = Block::new();
        atoms
            .insert(
                keys::ATOMIC_NUMBER,
                Array1::<Idx>::from_vec(vec![6; 6]).into_dyn(),
                None,
            )
            .unwrap();
        let mut bonds = Block::new();
        let i: Vec<Idx> = (0..6).collect();
        let j: Vec<Idx> = (0..6).map(|k| (k + 1) % 6).collect();
        bonds
            .insert(keys::ATOMI, Array1::from_vec(i).into_dyn(), None)
            .unwrap();
        bonds
            .insert(keys::ATOMJ, Array1::from_vec(j).into_dyn(), None)
            .unwrap();
        let mut rs = molrs::core::Frame::new();
        rs.insert("atoms", atoms);
        rs.insert("bonds", bonds);
        Frame::from_rs(rs).unwrap()
    }

    #[wasm_bindgen_test]
    fn lays_a_ring_out_as_a_regular_hexagon_of_the_bond_length() {
        let flat = Depictor::new(Some(2.0)).unwrap().layout(&ring()).unwrap();
        let xyz = flat.with_frame(crate::core::frame_coords).unwrap();
        assert_eq!(xyz.nrows(), 6);
        for k in 0..6 {
            let (a, b) = (xyz.row(k), xyz.row((k + 1) % 6));
            let d = ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt();
            assert!((d - 2.0).abs() < 1e-9, "bond {k} is {d} long");
            assert_eq!(a[2], 0.0);
        }
    }

    #[wasm_bindgen_test]
    fn complete_keeps_drawn_coordinates_and_lays_out_the_rest() {
        let drawn = Depictor::new(Some(2.0)).unwrap().layout(&ring()).unwrap();
        let before = drawn.with_frame(crate::core::frame_coords).unwrap();
        // A wider depictor keeps the 2.0-long drawing as it is.
        let kept = Depictor::new(Some(5.0)).unwrap().complete(&drawn).unwrap();
        assert_eq!(kept.with_frame(crate::core::frame_coords).unwrap(), before);
        // The ring without coordinates is laid out.
        let placed = Depictor::new(Some(5.0)).unwrap().complete(&ring()).unwrap();
        let xyz = placed.with_frame(crate::core::frame_coords).unwrap();
        let (a, b) = (xyz.row(0), xyz.row(1));
        assert!((((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt() - 5.0).abs() < 1e-9);
    }

    #[wasm_bindgen_test]
    fn refuses_a_non_positive_bond_length() {
        assert!(Depictor::new(Some(0.0)).is_err());
        assert_eq!(Depictor::new(None).unwrap().bond_length(), 1.5);
    }
}
