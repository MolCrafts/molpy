//! Atom selection — the WASM face of `molrs::core::Selection` / `Formula`.
//!
//! One expression language for every binding: the same text selects the same
//! atoms here as in Python. A refused expression throws an `Error` named
//! `SelectError` whose `start` / `end` give the offending range of the text,
//! `expression` the text itself; its message reads
//! `Expression "<text>": <reason> (at <start>..<end>)`.
//!
//! # Example (JavaScript)
//!
//! ```js
//! const pocket = new Selection("within 5 of (res_name LIG) and not element H");
//! const rows = pocket.indices(frame);          // Uint32Array
//! const flags = pocket.mask(frame);            // Uint8Array, one 0/1 per atom
//! const r = new Formula("sqrt(x^2 + y^2)").values(frame); // Float64Array
//! ```

use std::collections::HashMap;

use wasm_bindgen::prelude::*;

use super::frame::Frame;

/// A JS `Error` named `SelectError` for the refused `text`, carrying the
/// span as `start` / `end` and the text as `expression`.
fn select_err(text: &str, e: molrs::core::SelectError) -> JsValue {
    let error = js_sys::Error::new(&format!("Expression \"{text}\": {e}"));
    error.set_name("SelectError");
    let set = |key: &str, value: JsValue| {
        let _ = js_sys::Reflect::set(&error, &JsValue::from_str(key), &value);
    };
    set("start", JsValue::from(e.span.start as u32));
    set("end", JsValue::from(e.span.end as u32));
    set("expression", JsValue::from_str(text));
    error.into()
}

/// `named` as masks: each own property of the object is a `Uint8Array` (or
/// any array-like of numbers), nonzero meaning selected.
fn named_masks(named: Option<js_sys::Object>) -> HashMap<String, Vec<bool>> {
    let Some(named) = named else {
        return HashMap::new();
    };
    js_sys::Object::entries(&named)
        .iter()
        .filter_map(|entry| {
            let pair = js_sys::Array::from(&entry);
            let name = pair.get(0).as_string()?;
            let flags = js_sys::Uint8Array::new(&pair.get(1)).to_vec();
            Some((name, flags.into_iter().map(|f| f != 0).collect()))
        })
        .collect()
}

/// A parsed selection expression: a condition over a frame's atoms.
#[wasm_bindgen]
#[derive(Debug, Clone)]
pub struct Selection {
    inner: molrs::core::Selection,
}

#[wasm_bindgen]
impl Selection {
    /// Parse `text` (see the molrs selection language).
    ///
    /// @throws SelectError when the text does not parse or is no condition.
    #[wasm_bindgen(constructor)]
    pub fn new(text: &str) -> Result<Selection, JsValue> {
        molrs::core::Selection::parse(text)
            .map(|inner| Selection { inner })
            .map_err(|e| select_err(text, e))
    }

    /// The expression text.
    #[wasm_bindgen(getter)]
    pub fn text(&self) -> String {
        self.inner.text().to_string()
    }

    /// One 0/1 flag per row of `frame`'s `atoms` block (empty without one).
    /// `named` maps each `$name` the expression uses to its mask.
    ///
    /// @throws SelectError when the expression cannot be evaluated on `frame`.
    pub fn mask(&self, frame: &Frame, named: Option<js_sys::Object>) -> Result<Vec<u8>, JsValue> {
        let named = named_masks(named);
        let mask = frame.with_frame(|f| {
            self.inner
                .mask(f, &named)
                .map_err(|e| select_err(self.inner.text(), e))
        })?;
        Ok(mask.into_iter().map(u8::from).collect())
    }

    /// The selected row indices, ascending.
    ///
    /// @throws SelectError when the expression cannot be evaluated on `frame`.
    pub fn indices(
        &self,
        frame: &Frame,
        named: Option<js_sys::Object>,
    ) -> Result<Vec<u32>, JsValue> {
        let named = named_masks(named);
        let mask = frame.with_frame(|f| {
            self.inner
                .mask(f, &named)
                .map_err(|e| select_err(self.inner.text(), e))
        })?;
        Ok((0..mask.len() as u32)
            .filter(|&i| mask[i as usize])
            .collect())
    }
}

/// A parsed formula: one number per atom, for a computed column.
#[wasm_bindgen]
#[derive(Debug, Clone)]
pub struct Formula {
    inner: molrs::core::Formula,
}

#[wasm_bindgen]
impl Formula {
    /// Parse `text` (see the molrs selection language).
    ///
    /// @throws SelectError when the text does not parse.
    #[wasm_bindgen(constructor)]
    pub fn new(text: &str) -> Result<Formula, JsValue> {
        molrs::core::Formula::parse(text)
            .map(|inner| Formula { inner })
            .map_err(|e| select_err(text, e))
    }

    /// The expression text.
    #[wasm_bindgen(getter)]
    pub fn text(&self) -> String {
        self.inner.text().to_string()
    }

    /// One value per row of `frame`'s `atoms` block; a condition counts 1
    /// where it holds, a null cell yields NaN.
    ///
    /// @throws SelectError when the formula cannot be evaluated on `frame`.
    pub fn values(&self, frame: &Frame) -> Result<Vec<f64>, JsValue> {
        frame.with_frame(|f| {
            self.inner
                .values(f)
                .map_err(|e| select_err(self.inner.text(), e))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use molrs::core::Block;
    use molrs::op::Idx;
    use ndarray::Array1;
    use wasm_bindgen_test::*;

    /// The goldens every binding checks, owned by molrs.
    const CASES: &str = include_str!("../../../crates/molrs-core/src/core/select/cases.json");
    const UINT_COLUMNS: &[&str] = &["res_id", "mol_id", "atomi", "atomj"];

    fn get(object: &JsValue, key: &str) -> JsValue {
        js_sys::Reflect::get(object, &JsValue::from_str(key)).unwrap()
    }

    fn block(columns: &JsValue) -> Block {
        let mut block = Block::new();
        for key in js_sys::Object::keys(&js_sys::Object::from(columns.clone())).iter() {
            let name = key.as_string().unwrap();
            let values = js_sys::Array::from(&get(columns, &name));
            if values.get(0).is_string() {
                let text: Vec<String> = values.iter().map(|v| v.as_string().unwrap()).collect();
                block
                    .insert(&name, Array1::from_vec(text).into_dyn(), None)
                    .unwrap();
            } else if UINT_COLUMNS.contains(&name.as_str()) {
                let ids: Vec<Idx> = values.iter().map(|v| v.as_f64().unwrap() as Idx).collect();
                block
                    .insert(&name, Array1::from_vec(ids).into_dyn(), None)
                    .unwrap();
            } else {
                let nums: Vec<f64> = values.iter().map(|v| v.as_f64().unwrap()).collect();
                block
                    .insert(&name, Array1::from_vec(nums).into_dyn(), None)
                    .unwrap();
            }
        }
        block
    }

    fn fixture() -> (JsValue, Frame) {
        let cases = js_sys::JSON::parse(CASES).unwrap();
        let mut rs = molrs::core::Frame::new();
        rs.insert("atoms", block(&get(&cases, "atoms")));
        rs.insert("bonds", block(&get(&cases, "bonds")));
        (cases, Frame::from_rs(rs).unwrap())
    }

    fn list(cases: &JsValue, key: &str) -> js_sys::Array {
        js_sys::Array::from(&get(cases, key))
    }

    #[wasm_bindgen_test]
    fn every_golden_selection_picks_its_rows() {
        let (cases, frame) = fixture();
        for case in list(&cases, "selections").iter() {
            let text = get(&case, "expression").as_string().unwrap();
            let want: Vec<u32> = js_sys::Array::from(&get(&case, "indices"))
                .iter()
                .map(|v| v.as_f64().unwrap() as u32)
                .collect();
            let got = Selection::new(&text)
                .unwrap()
                .indices(&frame, None)
                .unwrap();
            assert_eq!(got, want, "{text}");
        }
    }

    #[wasm_bindgen_test]
    fn every_golden_formula_yields_its_values() {
        let (cases, frame) = fixture();
        for case in list(&cases, "formulas").iter() {
            let text = get(&case, "expression").as_string().unwrap();
            let got = Formula::new(&text).unwrap().values(&frame).unwrap();
            let want = js_sys::Array::from(&get(&case, "values"));
            for (g, w) in got.iter().zip(want.iter()) {
                assert!((g - w.as_f64().unwrap()).abs() < 1e-12, "{text}: {got:?}");
            }
        }
    }

    #[wasm_bindgen_test]
    fn every_golden_error_throws_a_select_error_with_its_span() {
        let (cases, frame) = fixture();
        for case in list(&cases, "errors").iter() {
            let text = get(&case, "expression").as_string().unwrap();
            let span = js_sys::Array::from(&get(&case, "span"));
            let error = Selection::new(&text)
                .and_then(|s| s.mask(&frame, None))
                .expect_err(&text);
            assert_eq!(get(&error, "name").as_string().unwrap(), "SelectError");
            assert_eq!(
                get(&error, "start").as_f64(),
                span.get(0).as_f64(),
                "{text}"
            );
            assert_eq!(get(&error, "end").as_f64(), span.get(1).as_f64(), "{text}");
            // The message and an `expression` property name the refused text.
            assert_eq!(
                get(&error, "expression").as_string().as_deref(),
                Some(text.as_str())
            );
            let message = get(&error, "message").as_string().unwrap();
            assert!(
                message.starts_with(&format!("Expression \"{text}\": ")),
                "{message}"
            );
        }
    }

    #[wasm_bindgen_test]
    fn named_masks_come_from_an_object_of_flag_arrays() {
        let (_, frame) = fixture();
        let named = js_sys::Object::new();
        let pocket = js_sys::Uint8Array::from(&[0u8, 0, 0, 0, 1, 0, 0, 1][..]);
        js_sys::Reflect::set(&named, &JsValue::from_str("pocket"), &pocket).unwrap();
        let rows = Selection::new("$pocket and element O")
            .unwrap()
            .indices(&frame, Some(named))
            .unwrap();
        assert_eq!(rows, [7]);
    }
}
