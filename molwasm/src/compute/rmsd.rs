//! Trajectory RMSD after a common fit.
use molrs::compute::{self as mc, Compute};
use wasm_bindgen::prelude::*;

use super::handle::{described, output};
use super::wire::Fields;

output! {
    /// Per-frame fitted RMSD and frame-by-group reporting RMSDs.
    RmsdResult => mc::RmsdResult
}

/// Fit each frame once and measure ordered reporting groups.
#[wasm_bindgen]
pub struct Rmsd {
    inner: mc::Rmsd,
}

#[wasm_bindgen]
impl Rmsd {
    #[wasm_bindgen(constructor)]
    #[allow(clippy::new_without_default)]
    pub fn new() -> Rmsd {
        Self {
            inner: mc::Rmsd::new(),
        }
    }

    /// Supply `{ positions, reference, fit, groups, weights?, group_weights? }`.
    /// Reporting weights follow flattened group order.
    pub fn compute(&self, data: &JsValue) -> Result<RmsdResult, JsError> {
        let data = Fields::new(data, "Rmsd")?;
        let positions = data.cube("positions")?;
        let reference = data.matrix("reference", Some(3))?;
        let weights = data.opt_reals("weights")?;
        let group_weights = data.opt_reals("group_weights")?;
        let input = mc::RmsdInput {
            positions: positions.view(),
            reference: reference.view(),
            fit: &data.indices("fit")?,
            groups: &data.index_lists("groups")?,
            weights: weights.as_ref().map(|w| w.view()),
            group_weights: group_weights.as_ref().map(|w| w.view()),
        };
        Ok(self.inner.compute(input)?.into())
    }
}

described!(Rmsd => mc::Rmsd);
