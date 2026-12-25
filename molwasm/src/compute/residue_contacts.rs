//! Topology-based residue contact distances.
use molrs::compute::{self as mc, Compute};
use wasm_bindgen::prelude::*;

use super::handle::{described, output};
use super::wire::Fields;
use crate::core::frame::Frame;

output! {
    /// Distances in Å, ordered residue pairs and retained and selected masks.
    ResidueContactsResult => mc::ResidueContactsResult
}

/// Minimum or soft minimum distances between residues.
#[wasm_bindgen]
pub struct ResidueContacts {
    inner: mc::ResidueContacts,
}

#[wasm_bindgen]
impl ResidueContacts {
    /// Select atoms by scheme. A positive soft_min_beta is in Å.
    #[wasm_bindgen(constructor)]
    pub fn new(
        scheme: Option<String>,
        ignore_nonprotein: Option<bool>,
        soft_min_beta: Option<f64>,
    ) -> Result<Self, JsError> {
        Ok(Self {
            inner: mc::ResidueContacts::new(
                scheme
                    .as_deref()
                    .map(str::parse)
                    .transpose()?
                    .unwrap_or(mc::ResidueContacts::DEFAULT_SCHEME),
                ignore_nonprotein.unwrap_or(mc::ResidueContacts::DEFAULT_IGNORE_NONPROTEIN),
                soft_min_beta,
            )?,
        })
    }

    /// A topology Frame, shaped positions, optional flat residue_pairs and boxes.
    /// Supply a protein flag per residue for side-chain schemes.
    pub fn compute(&self, data: &JsValue) -> Result<ResidueContactsResult, JsError> {
        let data = Fields::new(data, "ResidueContacts")?;
        let frame: Frame = data.handle("topology", "Frame")?;
        let positions = data.cube("positions")?;
        let pairs = data
            .opt_index_pairs("residue_pairs")?
            .map(|pairs| pairs.into_iter().map(|(i, j)| [i, j]).collect::<Vec<_>>());
        let boxes = data.opt_boxes("boxes")?;
        let protein = data
            .opt_value("protein")?
            .map(|_| data.mask("protein"))
            .transpose()?;
        let result = frame
            .with_frame(|topology| {
                Ok(self.inner.compute(mc::ResidueContactsInput {
                    topology,
                    positions: positions.view(),
                    residue_pairs: pairs.as_deref(),
                    boxes: boxes.as_deref(),
                    protein: protein.as_deref(),
                }))
            })
            .map_err(|e| JsError::new(&format!("{e:?}")))??;
        Ok(result.into())
    }
}

described!(ResidueContacts => mc::ResidueContacts,);
