//! Cartesian slab profiles over frame records.
use super::handle::{described, output};
use super::wire::{Fields, records};
use molrs::compute::{self as mc, Accumulate, Stream};
use molrs::op::F;
use wasm_bindgen::prelude::*;

output! {
    /// Mass and signed charge profiles and their population deviations.
    LinearDensityResult => mc::LinearDensityResult
}

/// Cartesian slab profiles with a requested width in Å.
#[wasm_bindgen]
pub struct LinearDensity {
    inner: mc::LinearDensity,
}

#[wasm_bindgen]
impl LinearDensity {
    #[wasm_bindgen(constructor)]
    pub fn new(bin_size: Option<F>) -> Result<LinearDensity, JsError> {
        Ok(Self {
            inner: mc::LinearDensity::new(bin_size.unwrap_or(mc::LinearDensity::DEFAULT_BIN_SIZE))?,
        })
    }

    /// `[{ positions, simbox, masses, charges, partition? }, …]`.
    pub fn compute(&self, frames: &JsValue) -> Result<LinearDensityResult, JsError> {
        let mut accumulator = self.inner.accumulator();
        for frame in records(frames, "LinearDensity")? {
            let data = Fields::new(&frame, "LinearDensity")?;
            let positions = data.matrix("positions", Some(3))?;
            let simbox = data.simbox("simbox")?;
            let masses = data.reals("masses")?;
            let charges = data.reals("charges")?;
            let partition = data.opt_partition("partition")?;
            accumulator.push(mc::LinearDensityFrame {
                positions: positions.view(),
                simbox: &simbox,
                masses: masses.view(),
                charges: charges.view(),
                partition: partition.as_ref().map(|p| p.as_dyn()),
            })?;
        }
        Ok(accumulator.finish()?.into())
    }
}
described!(LinearDensity => mc::LinearDensity);
