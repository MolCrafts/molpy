//! Bond-angle-torsion coordinates.
use molrs::compute::{self as mc, Compute};
use wasm_bindgen::prelude::*;

use super::handle::{described, output};
use super::wire::Fields;

output! {
    /// Root, placement quadruplets and primary indices.
    BatOrderResult => mc::BatOrderResult
}
output! {
    /// BAT coordinates in Å and radians.
    BatResult => mc::BatResult
}
output! {
    /// Whole Cartesian positions in Å.
    BatCartesianResult => mc::BatCartesianResult
}

/// Order the atoms of one bonded molecule.
#[wasm_bindgen]
#[derive(Default)]
pub struct BatOrder {
    inner: mc::BatOrder,
}

#[wasm_bindgen]
impl BatOrder {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self::default()
    }

    /// Flat bond pairs, masses in molecular index order and optional terminal row.
    pub fn compute(&self, data: &JsValue) -> Result<BatOrderResult, JsError> {
        let fields = Fields::new(data, "BatOrder")?;
        let bonds: Vec<_> = fields
            .pairs("bonds")?
            .into_iter()
            .map(|(i, j)| [i as usize, j as usize])
            .collect();
        let masses = fields.reals("masses")?;
        Ok(self
            .inner
            .compute(mc::BatOrderInput {
                bonds: &bonds,
                masses: masses.view(),
                initial_atom: fields.opt_count("initial_atom")?,
            })?
            .into())
    }
}

/// Convert Cartesian frames to BAT rows.
#[wasm_bindgen]
#[derive(Default)]
pub struct Bat {
    inner: mc::Bat,
}

#[wasm_bindgen]
impl Bat {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self::default()
    }

    /// Order handle, T × N × 3 positions and optional cell per frame.
    pub fn compute(&self, data: &JsValue) -> Result<BatResult, JsError> {
        let fields = Fields::new(data, "Bat")?;
        let order: BatOrderResult = fields.handle("order", "BatOrderResult")?;
        let positions = fields.cube("positions")?;
        let boxes = fields.opt_boxes("boxes")?;
        Ok(self
            .inner
            .compute(mc::BatInput {
                order: &order.inner,
                positions: positions.view(),
                boxes: boxes.as_deref(),
            })?
            .into())
    }
}

/// Reconstruct whole molecules from BAT rows.
#[wasm_bindgen]
#[derive(Default)]
pub struct BatCartesian {
    inner: mc::BatCartesian,
}

#[wasm_bindgen]
impl BatCartesian {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self::default()
    }

    /// Order handle and T × 3N coordinates.
    pub fn compute(&self, data: &JsValue) -> Result<BatCartesianResult, JsError> {
        let fields = Fields::new(data, "BatCartesian")?;
        let order: BatOrderResult = fields.handle("order", "BatOrderResult")?;
        let coordinates = fields.matrix("coordinates", None)?;
        Ok(self
            .inner
            .compute(mc::BatCartesianInput {
                order: &order.inner,
                coordinates: coordinates.view(),
            })?
            .into())
    }
}
described!(BatOrder=>mc::BatOrder,Bat=>mc::Bat,BatCartesian=>mc::BatCartesian);
