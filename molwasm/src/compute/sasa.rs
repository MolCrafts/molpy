//! Nonperiodic solvent-accessible areas.

use molrs::compute::{self as mc, Compute};
use wasm_bindgen::prelude::*;

use super::handle::{described, output};
use super::wire::{Fields, natural};

output! {
    /// Areas (Å²), atom mapping, exposed counts and atom selection.
    SasaResult => mc::SasaResult
}

/// Shrake–Rupley solvent-accessible area of one snapshot.
#[wasm_bindgen]
pub struct Sasa {
    inner: mc::Sasa,
}

#[wasm_bindgen]
impl Sasa {
    /// Probe radius in Å and sample count, defaulting to 1.4 and 960.
    #[wasm_bindgen(constructor)]
    pub fn new(probe_radius: Option<f64>, n_sphere_points: Option<f64>) -> Result<Sasa, JsError> {
        let count = n_sphere_points.unwrap_or(mc::Sasa::DEFAULT_N_SPHERE_POINTS as f64);
        let count = natural(count)
            .ok_or_else(|| JsError::new("n_sphere_points must be a non-negative integer"))?;
        let inner = mc::Sasa::new(
            probe_radius.unwrap_or(mc::Sasa::DEFAULT_PROBE_RADIUS),
            count as usize,
        )?;
        Ok(Self { inner })
    }

    /// Positions and radii in Å. Optional dense residue indices group the
    /// areas. The boolean selection controls which atoms contribute.
    pub fn compute(&self, data: &JsValue) -> Result<SasaResult, JsError> {
        let data = Fields::new(data, "Sasa")?;
        let positions = data.matrix("positions", Some(3))?;
        let radii = data.reals("radii")?;
        let residues = data
            .opt_value("residues")?
            .map(|_| data.indices("residues"))
            .transpose()?;
        let selection = data
            .opt_value("selection")?
            .map(|_| data.mask("selection"))
            .transpose()?;
        let input = mc::SasaInput {
            positions: positions.view(),
            radii: radii.view(),
            residues: residues.as_deref(),
            selection: selection.as_deref(),
        };
        Ok(self.inner.compute(input)?.into())
    }
}

described!(Sasa => mc::Sasa,);
