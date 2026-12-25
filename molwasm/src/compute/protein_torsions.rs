//! Topology-resolved protein torsions.
use molrs::compute::{self as mc, Compute};
use wasm_bindgen::prelude::*;

use super::handle::{described, output};
use super::wire::Fields;

output! {
    /// Atom quartets, global residue ordinals and frame-major signed radians.
    ProteinTorsionsResult => mc::ProteinTorsionsResult
}

/// Resolve a backbone, side-chain or paired Janin family.
#[wasm_bindgen]
pub struct ProteinTorsions {
    inner: mc::ProteinTorsions,
}

#[wasm_bindgen]
impl ProteinTorsions {
    #[wasm_bindgen(constructor)]
    pub fn new(family: &str) -> Result<ProteinTorsions, JsError> {
        Ok(Self {
            inner: mc::ProteinTorsions::new(family.parse()?),
        })
    }

    /// Supply atom_names, atom_residues, residue_names, residue_chains,
    /// positions and optionally one box per frame in boxes.
    pub fn compute(&self, data: &JsValue) -> Result<ProteinTorsionsResult, JsError> {
        let fields = Fields::new(data, "ProteinTorsions")?;
        let positions = fields.cube("positions")?;
        Ok(self
            .inner
            .compute(mc::ProteinTorsionsInput {
                atom_names: &fields.strings("atom_names")?,
                atom_residues: &fields.indices("atom_residues")?,
                residue_names: &fields.strings("residue_names")?,
                residue_chains: &fields.indices("residue_chains")?,
                positions: positions.view(),
                boxes: fields.opt_boxes("boxes")?.as_deref(),
            })?
            .into())
    }
}
described! { ProteinTorsions => mc::ProteinTorsions, }
