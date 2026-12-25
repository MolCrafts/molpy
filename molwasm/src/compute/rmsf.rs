//! Per-atom fluctuations over ordered frames.

use molrs::compute::{self as mc, Accumulate, Stream};
use wasm_bindgen::prelude::*;

use super::handle::{described, output};
use super::wire::{Fields, records};

output! {
    /// Population RMSF in selected atom order and the accepted frame count.
    RmsfResult => mc::RmsfResult
}

#[wasm_bindgen]
impl RmsfResult {
    /// Mass-weighted RMSF by topology slot. Pass `residue_indices`, `masses`
    /// and `n_residues`. Slots with no selected mass return −1.
    pub fn residues(&self, mapping: &JsValue) -> Result<Vec<f64>, JsError> {
        let data = Fields::new(mapping, "RmsfResult.residues")?;
        Ok(self
            .inner
            .residues(
                &data.indices("residue_indices")?,
                data.reals("masses")?.view(),
                data.index("n_residues")?,
            )?
            .into_raw_vec_and_offset()
            .0)
    }
}

/// Root mean square fluctuation about each atom's time mean.
#[derive(Default)]
#[wasm_bindgen]
pub struct Rmsf {
    inner: mc::Rmsf,
}

#[wasm_bindgen]
impl Rmsf {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self::default()
    }

    /// Fold records with N × 3 `positions`. A matching `reference` on the
    /// first record enables rigid fitting of every frame.
    pub fn compute(&self, frames: &JsValue) -> Result<RmsfResult, JsError> {
        let mut acc = self.inner.accumulator();
        for frame in records(frames, "Rmsf")? {
            let data = Fields::new(&frame, "Rmsf")?;
            let positions = data.matrix("positions", Some(3))?;
            let reference = data.opt_matrix("reference", Some(3))?;
            acc.push(mc::RmsfFrame {
                positions: positions.view(),
                reference: reference.as_ref().map(|r| r.view()),
            })?;
        }
        Ok(acc.finish()?.into())
    }
}

described!(Rmsf => mc::Rmsf);
