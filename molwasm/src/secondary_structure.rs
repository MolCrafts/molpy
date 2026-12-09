//! Protein secondary structure — the WASM face of `molrs::perceive::dssp`
//! and `molrs::perceive::zhang_skolnick`.
//!
//! Residues are given in chain order as flat arrays: `chain[k]` labels
//! residue `k`'s chain (a run of equal labels is one segment), positions
//! are xyz triples with `NaN` for an atom the model lacks. The result is
//! one code per residue: 0 coil, 1 α helix (H), 2 3₁₀ helix (G), 3 π helix
//! (I), 4 strand (E), 5 bridge (B), 6 turn (T).
//!
//! # Example (JavaScript)
//!
//! ```js
//! // backbone: N, CA, C, O of each residue — 12 numbers per residue.
//! const codes = dssp(chain, backbone);        // Uint8Array, or undefined
//! const rough = zhangSkolnick(chain, caOnly); // Uint8Array
//! ```

use molrs::perceive::{Backbone, SecondaryStructure};
use wasm_bindgen::prelude::*;

/// The point at `xyz[3 * k ..]`, or `None` when any coordinate is NaN.
fn point(xyz: &[f64], k: usize) -> Option<[f64; 3]> {
    let p = [xyz[3 * k], xyz[3 * k + 1], xyz[3 * k + 2]];
    p.iter().all(|v| !v.is_nan()).then_some(p)
}

fn labels(chain: &[u32]) -> Vec<usize> {
    chain.iter().map(|&c| c as usize).collect()
}

fn codes(ss: Vec<SecondaryStructure>) -> Vec<u8> {
    ss.into_iter().map(|s| s as u8).collect()
}

/// DSSP codes per residue from `backbone` (N, CA, C, O xyz of each residue,
/// 12 numbers per residue), or `undefined` when the backbone is too
/// incomplete (fewer than five residues, or fewer than half complete).
///
/// @throws when `backbone` is not 12 numbers per chain label.
#[wasm_bindgen]
pub fn dssp(chain: &[u32], backbone: &[f64]) -> Result<Option<Vec<u8>>, JsValue> {
    if backbone.len() != 12 * chain.len() {
        return Err(JsValue::from_str(&format!(
            "dssp: {} backbone numbers for {} residues (12 each)",
            backbone.len(),
            chain.len()
        )));
    }
    let residues: Vec<Backbone> = (0..chain.len())
        .map(|r| Backbone {
            n: point(backbone, 4 * r),
            ca: point(backbone, 4 * r + 1),
            c: point(backbone, 4 * r + 2),
            o: point(backbone, 4 * r + 3),
        })
        .collect();
    Ok(molrs::perceive::dssp(&residues, &labels(chain)).map(codes))
}

/// Zhang–Skolnick codes per residue (0 coil, 1 helix, 4 strand) from the CA
/// xyz of each residue.
///
/// @throws when `ca` is not 3 numbers per chain label.
#[wasm_bindgen(js_name = zhangSkolnick)]
pub fn zhang_skolnick(chain: &[u32], ca: &[f64]) -> Result<Vec<u8>, JsValue> {
    if ca.len() != 3 * chain.len() {
        return Err(JsValue::from_str(&format!(
            "zhangSkolnick: {} CA numbers for {} residues (3 each)",
            ca.len(),
            chain.len()
        )));
    }
    let points: Vec<Option<[f64; 3]>> = (0..chain.len()).map(|r| point(ca, r)).collect();
    Ok(codes(molrs::perceive::zhang_skolnick(
        &points,
        &labels(chain),
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use wasm_bindgen_test::*;

    fn helix_cas(len: usize) -> Vec<f64> {
        (0..len)
            .flat_map(|i| {
                let phi = (i as f64) * 100_f64.to_radians();
                [2.3 * phi.cos(), 2.3 * phi.sin(), 1.5 * i as f64]
            })
            .collect()
    }

    #[wasm_bindgen_test]
    fn zhang_skolnick_codes_an_ideal_helix() {
        let codes = zhang_skolnick(&[0; 6], &helix_cas(6)).unwrap();
        assert_eq!(codes, [1, 1, 0, 0, 0, 0]);
    }

    #[wasm_bindgen_test]
    fn a_missing_atom_is_nan_and_too_few_residues_give_undefined() {
        let mut ca = helix_cas(6);
        ca[3] = f64::NAN; // residue 1
        // Residue 0's window (CA 0 → CA 2, 3, 4) never meets CA 1.
        assert_eq!(zhang_skolnick(&[0; 6], &ca).unwrap(), [1, 0, 0, 0, 0, 0]);
        assert_eq!(dssp(&[0; 4], &[0.0; 48]).unwrap(), None);
        assert!(dssp(&[0; 4], &[0.0; 12]).is_err());
    }
}
