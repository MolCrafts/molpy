//! Bonds from geometry — the WASM face of `molrs::perceive::BondPerception`.
//!
//! Species come from `atoms.atomic_number` (call `fillAtomicNumbers(frame)`
//! on a frame that spells symbols); positions from `x` / `y` / `z`; the box,
//! when the frame has one, makes the search periodic. In a cell too thin for
//! the minimum image a pair can bond through two images; each bond then
//! names the image it reaches (`images()`).
//!
//! # Example (JavaScript)
//!
//! ```js
//! const bonds = BondPerception.covalent(1.2).perceive(frame);
//! bonds.i(); bonds.j();                 // Uint32Array endpoints
//! bonds.images();                       // Int32Array xyz triples, or undefined
//! const tio = BondPerception.pairWindows(["Ti"], ["O"], [1.8], [2.1]);
//! ```

use molrs::core::Element;
use molrs::perceive::{BondRule, PairWindow};
use wasm_bindgen::prelude::*;

use crate::core::frame::Frame;

fn js(e: impl std::fmt::Display) -> JsValue {
    JsValue::from_str(&e.to_string())
}

/// A rule for which atom pairs are bonded, and the search that applies it.
#[wasm_bindgen]
#[derive(Debug, Clone)]
pub struct BondPerception {
    inner: molrs::perceive::BondPerception,
}

#[wasm_bindgen]
impl BondPerception {
    /// Every pair within `cutoff` Å.
    pub fn distance(cutoff: f64) -> BondPerception {
        Self::from_rule(BondRule::Distance { cutoff })
    }

    /// Every pair within `tolerance × (r_i + r_j)`, covalent radii.
    pub fn covalent(tolerance: f64) -> BondPerception {
        Self::from_rule(BondRule::Covalent { tolerance })
    }

    /// Element-pair windows: window `k` bonds species `a[k]` and `b[k]`
    /// (symbols, either order) at a distance in `[min[k], max[k]]` Å.
    ///
    /// @throws when the lists differ in length or a symbol is no element.
    #[wasm_bindgen(js_name = pairWindows)]
    pub fn pair_windows(
        a: Vec<String>,
        b: Vec<String>,
        min: &[f64],
        max: &[f64],
    ) -> Result<BondPerception, JsValue> {
        if [b.len(), min.len(), max.len()] != [a.len(); 3] {
            return Err(js("pairWindows: a, b, min and max differ in length"));
        }
        let element = |s: &str| {
            Element::by_symbol(s).ok_or_else(|| js(format!("pairWindows: '{s}' is no element")))
        };
        let windows = (0..a.len())
            .map(|k| {
                Ok(PairWindow {
                    a: element(&a[k])?,
                    b: element(&b[k])?,
                    min: min[k],
                    max: max[k],
                })
            })
            .collect::<Result<Vec<_>, JsValue>>()?;
        Ok(Self::from_rule(BondRule::Pairs(windows)))
    }

    /// Pairs closer than this (Å) are never bonded by the distance and
    /// covalent rules. Default 0.4.
    #[wasm_bindgen(getter, js_name = minDistance)]
    pub fn min_distance(&self) -> f64 {
        self.inner.min_distance
    }

    #[wasm_bindgen(setter, js_name = minDistance)]
    pub fn set_min_distance(&mut self, value: f64) {
        self.inner.min_distance = value;
    }

    /// The bonds among `frame`'s atoms.
    ///
    /// @throws when the frame has no coordinates, the rule needs species and
    /// the frame has no valid `atomic_number`, or a length is not positive.
    pub fn perceive(&self, frame: &Frame) -> Result<PerceivedBonds, JsValue> {
        frame.with_frame(|f| {
            self.inner
                .perceive_frame(f)
                .map(|inner| PerceivedBonds { inner })
                .map_err(js)
        })
    }
}

impl BondPerception {
    fn from_rule(rule: BondRule) -> Self {
        Self {
            inner: molrs::perceive::BondPerception::new(rule),
        }
    }
}

/// Perceived bonds, sorted by `(i, j, image)`.
#[wasm_bindgen]
#[derive(Debug, Clone)]
pub struct PerceivedBonds {
    inner: molrs::perceive::PerceivedBonds,
}

#[wasm_bindgen]
impl PerceivedBonds {
    /// Number of bonds.
    #[wasm_bindgen(getter)]
    pub fn count(&self) -> usize {
        self.inner.i.len()
    }

    /// First atom row of each bond.
    pub fn i(&self) -> Vec<u32> {
        self.inner.i.iter().map(|&v| v as u32).collect()
    }

    /// Second atom row of each bond.
    pub fn j(&self) -> Vec<u32> {
        self.inner.j.iter().map(|&v| v as u32).collect()
    }

    /// The lattice image of `j` each bond reaches, xyz triples, when the
    /// cell was too thin for the minimum image; `undefined` otherwise.
    pub fn images(&self) -> Option<Vec<i32>> {
        self.inner
            .image
            .as_ref()
            .map(|images| images.iter().flatten().copied().collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use molrs::core::{Block, Cell, SimBox};
    use ndarray::Array1;
    use wasm_bindgen_test::*;

    fn frame(x: Vec<f64>, z: Vec<u64>, simbox: Option<SimBox>) -> Frame {
        let n = x.len();
        let mut atoms = Block::new();
        atoms
            .insert("x", Array1::from_vec(x).into_dyn(), None)
            .unwrap();
        atoms
            .insert("y", Array1::from_vec(vec![1.95; n]).into_dyn(), None)
            .unwrap();
        atoms
            .insert("z", Array1::from_vec(vec![1.95; n]).into_dyn(), None)
            .unwrap();
        atoms
            .insert("atomic_number", Array1::from_vec(z).into_dyn(), None)
            .unwrap();
        let mut rs = molrs::core::Frame::new();
        rs.insert("atoms", atoms);
        rs.simbox = simbox;
        Frame::from_rs(rs).unwrap()
    }

    #[wasm_bindgen_test]
    fn covalent_bonds_come_back_as_endpoint_arrays() {
        let bonds = BondPerception::covalent(1.2)
            .perceive(&frame(vec![0.0, 1.54, 3.54], vec![6, 6, 6], None))
            .unwrap();
        assert_eq!((bonds.count(), bonds.i(), bonds.j()), (1, vec![0], vec![1]));
        assert_eq!(bonds.images(), None);
    }

    #[wasm_bindgen_test]
    fn pair_windows_in_a_thin_cell_name_each_image() {
        // Ti at 1.95 Å and O at 0 along x in a 3.9 Å cubic cell.
        let bx = SimBox::new(Cell::Lengths([3.9; 3]), [0.0; 3], [true; 3]).unwrap();
        let rule =
            BondPerception::pair_windows(vec!["Ti".into()], vec!["O".into()], &[0.0], &[2.0])
                .unwrap();
        let bonds = rule
            .perceive(&frame(vec![1.95, 0.0], vec![22, 8], Some(bx)))
            .unwrap();
        assert_eq!(bonds.count(), 2);
        assert_eq!(bonds.images(), Some(vec![0, 0, 0, 1, 0, 0]));
    }

    #[wasm_bindgen_test]
    fn an_unknown_symbol_is_refused() {
        assert!(
            BondPerception::pair_windows(vec!["Xx".into()], vec!["O".into()], &[0.0], &[2.0])
                .is_err()
        );
    }
}
