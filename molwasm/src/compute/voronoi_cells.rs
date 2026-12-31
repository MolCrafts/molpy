//! Imported and native cell geometry for coordination and other Voronoi analyses.

use molrs::compute as mc;
use wasm_bindgen::prelude::*;

use super::handle::output;
use super::wire::Fields;

output! {
    /// Volumes and directed faces for each generator.
    /// Native cells also include vertices and per-face image vectors (Å).
    VoronoiCells => mc::VoronoiCells
}

#[wasm_bindgen]
impl VoronoiCells {
    /// Import directed ordinary faces in dimension d (2 or 3). Use volumes
    /// in Å^d, weights in Å^(d−1), image distances in Å, and zero-based
    /// offsets and neighbors. Each face exposes its signed pyramid_volume.
    pub fn from_faces(data: &JsValue) -> Result<VoronoiCells, JsError> {
        let data = Fields::new(data, "VoronoiCells")?;
        Ok(mc::VoronoiCells::from_faces(
            data.reals("volumes")?.view(),
            data.indices("offsets")?.as_slice().into(),
            data.indices("neighbors")?.as_slice().into(),
            data.reals("weights")?.view(),
            data.reals("distances")?.view(),
            data.index("dimension")?,
        )?
        .into())
    }
}
