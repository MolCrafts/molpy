//! Ordered polymer backbone correlations.

use molrs::compute::{self as mc, Accumulate, Stream};
use wasm_bindgen::prelude::*;

use super::groups::index_pairs;
use super::handle::{described, output};
use super::wire::{Fields, records, to_js};

output! {
    /// Tangent correlation, counts, first-frame spacing and contour distances.
    PersistenceLengthResult => mc::PersistenceLengthResult
}

#[wasm_bindgen]
impl PersistenceLengthResult {
    /// Return [persistence length in Å, fitted curve] or throw for undefined decay.
    pub fn fit(&self) -> Result<JsValue, JsError> {
        to_js(&self.inner.fit()?)
    }
}

/// Tangent correlations of equal-length open chains.
#[wasm_bindgen]
#[derive(Default)]
pub struct PersistenceLength {
    inner: mc::PersistenceLength,
}

#[wasm_bindgen]
impl PersistenceLength {
    /// Measure every contour separation.
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self::default()
    }

    /// Each frame has whole-chain positions. Supply chains (index lists) and
    /// bonds (flat index pairs) on the first frame, then both or neither.
    pub fn compute(&self, frames: &JsValue) -> Result<PersistenceLengthResult, JsError> {
        let mut acc = self.inner.accumulator();
        for frame in records(frames, "PersistenceLength")? {
            let data = Fields::new(&frame, "PersistenceLength")?;
            let positions = data.matrix("positions", Some(3))?;
            let chains = data
                .opt_value("chains")?
                .map(|_| data.index_lists("chains"))
                .transpose()?;
            let bonds = data
                .opt_value("bonds")?
                .map(|_| index_pairs(&data, "bonds"))
                .transpose()?;
            acc.push(mc::PersistenceLengthFrame {
                positions: positions.view(),
                chains: chains.as_deref(),
                bonds: bonds.as_deref(),
            })?;
        }
        Ok(acc.finish()?.into())
    }
}

described!(PersistenceLength => mc::PersistenceLength);

#[cfg(test)]
mod tests {
    use super::*;
    use js_sys::{Array, Object, Reflect};
    use wasm_bindgen_test::wasm_bindgen_test;

    #[wasm_bindgen_test]
    fn topology_is_required_only_on_the_first_frame() {
        let frame = Object::new();
        let positions = js_sys::Float64Array::from(&[0., 0., 0., 1., 0., 0., 2., 0., 0.][..]);
        Reflect::set(&frame, &"positions".into(), &positions).unwrap();
        let analysis = PersistenceLength::new();
        assert!(analysis.compute(&Array::of1(&frame)).is_err());
        let first = Object::new();
        Object::assign(&first, &frame);
        let chain = js_sys::Uint32Array::from(&[0, 1, 2][..]);
        Reflect::set(&first, &"chains".into(), &Array::of1(&chain)).unwrap();
        let bonds = js_sys::Uint32Array::from(&[0, 1, 1, 2][..]);
        Reflect::set(&first, &"bonds".into(), &bonds).unwrap();
        let result = analysis.compute(&Array::of2(&first, &frame)).unwrap();
        assert_eq!(result.inner.counts.to_vec(), [4, 2]);
        assert!(result.fit().is_err());
        assert!(result.to_json().is_ok());
        let bent =
            js_sys::Float64Array::from(&[0., 0., 0., 1., 0., 0., 1.5, 3_f64.sqrt() / 2., 0.][..]);
        Reflect::set(&first, &"positions".into(), &bent).unwrap();
        let result = analysis.compute(&Array::of1(&first)).unwrap();
        let fit = Array::from(&result.fit().unwrap());
        assert!((fit.get(0).as_f64().unwrap() - 1. / std::f64::consts::LN_2).abs() < 1e-10);
    }
}
