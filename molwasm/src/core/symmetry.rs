//! Space-group symmetry — the WASM face of `molrs::core::SpaceGroup`.
//!
//! A crystal is often published as an asymmetric unit plus a space group;
//! [`SpaceGroup`] holds the group's affine operators on fractional
//! coordinates and expands sites (or a whole frame) into the unit cell.
//!
//! # Example (JavaScript)
//!
//! ```js
//! const group = SpaceGroup.fromName("P 21/c");
//! console.log(group.order);                       // 4
//! const images = group.equivalentPositions([0.1, 0.2, 0.3], 1e-4);
//! const cell = SpaceGroup.fromFrame(asymmetricUnit).expandFrame(asymmetricUnit, 1e-4);
//! ```

use wasm_bindgen::prelude::*;

use super::frame::Frame;
use super::simbox::Box;

fn sym_err(op: &str) -> impl Fn(String) -> JsValue + '_ {
    move |e| JsValue::from_str(&format!("SpaceGroup.{op}: {e}"))
}

/// A space group as its list of affine operators `x' = R x + t` on
/// fractional coordinates, identity included.
#[wasm_bindgen]
#[derive(Debug, Clone)]
pub struct SpaceGroup {
    inner: molrs::core::SpaceGroup,
}

#[wasm_bindgen]
impl SpaceGroup {
    /// The group of an explicit, complete list of Jones-faithful triplets
    /// (`"-y+1/2, x, z+1/4"`, the form CIFs use), taken verbatim.
    ///
    /// @throws when a triplet does not parse.
    #[wasm_bindgen(js_name = fromTriplets)]
    pub fn from_triplets(triplets: Vec<String>) -> Result<SpaceGroup, JsValue> {
        molrs::core::SpaceGroup::from_triplets(triplets.iter().map(String::as_str))
            .map(|inner| SpaceGroup { inner })
            .map_err(sym_err("fromTriplets"))
    }

    /// The group closed from a few generator triplets (identity added).
    ///
    /// @throws when a triplet does not parse or the set does not close.
    #[wasm_bindgen(js_name = fromGenerators)]
    pub fn from_generators(generators: Vec<String>) -> Result<SpaceGroup, JsValue> {
        molrs::core::SpaceGroup::from_generators(generators.iter().map(String::as_str))
            .map(|inner| SpaceGroup { inner })
            .map_err(sym_err("fromGenerators"))
    }

    /// The group a Hall symbol (`"-P 2ybc"`) generates.
    ///
    /// @throws when the symbol does not parse.
    #[wasm_bindgen(js_name = fromHall)]
    pub fn from_hall(symbol: &str) -> Result<SpaceGroup, JsValue> {
        molrs::core::SpaceGroup::from_hall(symbol)
            .map(|inner| SpaceGroup { inner })
            .map_err(sym_err("fromHall"))
    }

    /// The group a Hermann–Mauguin symbol or International Tables number
    /// names (`"P 21/c"`, `"F d -3 m :2"`, `"227"`). `cell` decides an R
    /// lattice's axes when the symbol does not.
    ///
    /// @throws when no setting of the 230 groups has the name.
    #[wasm_bindgen(js_name = fromName)]
    pub fn from_name(name: &str, cell: Option<Box>) -> Result<SpaceGroup, JsValue> {
        molrs::core::SpaceGroup::from_name(name, cell.as_ref().map(|b| &b.inner))
            .map(|inner| SpaceGroup { inner })
            .map_err(sym_err("fromName"))
    }

    /// The group a frame's metadata states (`symops`, else `space_group`),
    /// as the CIF and PDB readers record it.
    ///
    /// @throws when the frame states neither (no symmetry is not taken to be P1).
    #[wasm_bindgen(js_name = fromFrame)]
    pub fn from_frame(frame: &Frame) -> Result<SpaceGroup, JsValue> {
        frame
            .with_frame(|f| molrs::core::SpaceGroup::from_frame(f).map_err(sym_err("fromFrame")))
            .map(|inner| SpaceGroup { inner })
    }

    /// Number of operators.
    #[wasm_bindgen(getter)]
    pub fn order(&self) -> usize {
        self.inner.order()
    }

    /// Every operator as 12 numbers — rotation `R` row-major (9), then
    /// translation `t` (3) — concatenated in group order.
    pub fn operators(&self) -> Vec<f64> {
        self.inner
            .operators()
            .iter()
            .flat_map(|op| {
                let r = op.rotation();
                let t = op.translation();
                r.into_iter().flatten().chain(t)
            })
            .collect()
    }

    /// Every symmetry image of fractional site `frac` (3 numbers) in
    /// `[0, 1)`, images within `symprec` of an earlier one dropped; flat
    /// `[x0, y0, z0, x1, …]`. The site's multiplicity is `length / 3`.
    ///
    /// @throws when `frac` does not hold exactly 3 numbers.
    #[wasm_bindgen(js_name = equivalentPositions)]
    pub fn equivalent_positions(&self, frac: &[f64], symprec: f64) -> Result<Vec<f64>, JsValue> {
        let [x, y, z] = frac else {
            return Err(JsValue::from_str(&format!(
                "SpaceGroup.equivalentPositions: frac needs 3 numbers, got {}",
                frac.len()
            )));
        };
        Ok(self
            .inner
            .equivalent_positions([*x, *y, *z], symprec)
            .into_iter()
            .flatten()
            .collect())
    }

    /// `frame`'s asymmetric unit expanded into the full unit cell, as a new
    /// frame stated P1; `frame` is unchanged.
    ///
    /// @throws when the frame has no cell, no `atoms` positions, or another
    /// block (its rows would no longer index the expanded atoms).
    #[wasm_bindgen(js_name = expandFrame)]
    pub fn expand_frame(&self, frame: &Frame, symprec: f64) -> Result<Frame, JsValue> {
        let cell = frame.with_frame(|f| {
            self.inner
                .expand_frame(f, symprec)
                .map_err(sym_err("expandFrame"))
        })?;
        Frame::from_rs(cell)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wasm_bindgen_test::*;

    #[wasm_bindgen_test]
    fn p21c_has_four_operators_and_a_general_site_of_multiplicity_four() {
        let group = SpaceGroup::from_name("P 21/c", None).unwrap();
        assert_eq!(group.order(), 4);
        assert_eq!(group.operators().len(), 4 * 12);
        let images = group.equivalent_positions(&[0.1, 0.2, 0.3], 1e-6).unwrap();
        assert_eq!(images.len(), 4 * 3);
        // The inversion centre at the origin maps (x, y, z) to (-x, -y, -z).
        let has = |p: [f64; 3]| {
            images
                .as_chunks::<3>()
                .0
                .iter()
                .any(|q| q.iter().zip(p).all(|(a, b)| (a - b).abs() < 1e-9))
        };
        assert!(has([0.1, 0.2, 0.3]));
        assert!(has([0.9, 0.8, 0.7]));
    }

    #[wasm_bindgen_test]
    fn triplets_and_generators_agree_on_the_group_order() {
        let listed = SpaceGroup::from_triplets(vec!["x,y,z".into(), "-x,-y,-z".into()]).unwrap();
        let closed = SpaceGroup::from_generators(vec!["-x,-y,-z".into()]).unwrap();
        assert_eq!(listed.order(), 2);
        assert_eq!(closed.order(), 2);
    }

    #[wasm_bindgen_test]
    fn refuses_bad_input_naming_the_operation() {
        let err = SpaceGroup::from_triplets(vec!["x,y".into()]).unwrap_err();
        assert!(err.as_string().unwrap().contains("fromTriplets"));
        assert!(SpaceGroup::from_name("Q 99", None).is_err());
        let group = SpaceGroup::from_hall("-P 1").unwrap();
        assert!(group.equivalent_positions(&[0.1, 0.2], 1e-6).is_err());
    }
}
