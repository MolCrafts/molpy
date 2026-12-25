//! HELANAL geometry of ordered alpha-carbon trajectories.
use molrs::compute::{self as mc, Compute};
use wasm_bindgen::prelude::*;

use super::handle::{described, output};
use super::wire::Fields;

output! {
    /// Segment ranges and frame-major helix geometry, in Å and degrees.
    HelixGeometryResult => mc::HelixGeometryResult
}

/// Local and global geometry of ordered alpha-carbon segments.
#[wasm_bindgen]
pub struct HelixGeometry {
    inner: mc::HelixGeometry,
}

#[wasm_bindgen]
impl HelixGeometry {
    /// The optional tilt reference defaults to +z.
    #[wasm_bindgen(constructor)]
    pub fn new(ref_axis: Option<Vec<f64>>) -> Result<HelixGeometry, JsError> {
        Ok(Self {
            inner: match ref_axis {
                Some(axis) => mc::HelixGeometry::new(&axis)?,
                None => mc::HelixGeometry::default(),
            },
        })
    }

    /// Supply whole `positions` (frames × residues × 3) and optional
    /// strictly increasing `residue_indices` whose gaps split segments.
    pub fn compute(&self, data: &JsValue) -> Result<HelixGeometryResult, JsError> {
        let data = Fields::new(data, "HelixGeometry")?;
        let positions = data.cube("positions")?;
        let indices = data.opt_indices("residue_indices")?;
        Ok(self
            .inner
            .compute(mc::HelixGeometryInput {
                positions: positions.view(),
                residue_indices: indices.as_deref(),
            })?
            .into())
    }
}

described!(HelixGeometry => mc::HelixGeometry);
