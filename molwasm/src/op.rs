//! Geometry operations — the WASM face of [`molrs::op`].
//!
//! [`superpose`] fits the rigid motion that maps one matched point set onto
//! another (Horn's quaternion method, weighted), returning a
//! [`Superposition`] with the rotation, translation and RMSD.
//!
//! # Example (JavaScript)
//!
//! ```js
//! // reference and target are flat [x0, y0, z0, x1, …] arrays of matched points.
//! const fit = superpose(reference, target);          // unit weights
//! const r = fit.rotation();                           // 9 numbers, row-major
//! const t = fit.translation();                        // 3 numbers
//! console.log(fit.rmsd, fit.freedom);                 // Å, "unique" | "spin" | "free"
//! ```

use wasm_bindgen::prelude::*;

use molrs::op::{DEFAULT_GAP_TOL, Freedom, Vec3};

/// The rigid motion `y ≈ R r + t` that best maps a reference point set onto
/// a target, from [`superpose`].
#[wasm_bindgen]
#[derive(Debug, Clone)]
pub struct Superposition {
    inner: molrs::op::Superposition,
}

#[wasm_bindgen]
impl Superposition {
    /// Proper rotation `R`, 9 numbers in row-major order.
    pub fn rotation(&self) -> Vec<f64> {
        self.inner
            .rigid
            .rotation
            .iter()
            .flatten()
            .copied()
            .collect()
    }

    /// Translation `t` (Å), applied after the rotation.
    pub fn translation(&self) -> Vec<f64> {
        self.inner.rigid.translation.to_vec()
    }

    /// Weighted RMSD between the moved reference and the target (Å).
    #[wasm_bindgen(getter)]
    pub fn rmsd(&self) -> f64 {
        self.inner.rmsd
    }

    /// Scale-free eigen-gap of the fit; small values mean the rotation is
    /// barely determined.
    #[wasm_bindgen(getter)]
    pub fn rho(&self) -> f64 {
        self.inner.rho
    }

    /// Weighted target centroid (Å), the point a spin axis passes through.
    pub fn center(&self) -> Vec<f64> {
        self.inner.center.to_vec()
    }

    /// How far the data determine the rotation: `"unique"`, `"spin"` (any
    /// rotation about [`spinAxis`](Self::spin_axis) fits equally well) or
    /// `"free"` (no rotation is determined; the fit is a translation).
    #[wasm_bindgen(getter)]
    pub fn freedom(&self) -> String {
        match self.inner.freedom {
            Freedom::Unique => "unique",
            Freedom::Spin { .. } => "spin",
            Freedom::Free => "free",
        }
        .to_string()
    }

    /// Unit spin axis through [`center`](Self::center) when
    /// [`freedom`](Self::freedom) is `"spin"`, otherwise `undefined`.
    #[wasm_bindgen(js_name = spinAxis)]
    pub fn spin_axis(&self) -> Option<Vec<f64>> {
        match self.inner.freedom {
            Freedom::Spin { axis } => Some(axis.to_vec()),
            Freedom::Unique | Freedom::Free => None,
        }
    }
}

fn points(name: &str, flat: &[f64]) -> Result<Vec<Vec3>, JsValue> {
    let (chunks, rest) = flat.as_chunks::<3>();
    if !rest.is_empty() {
        return Err(JsValue::from_str(&format!(
            "superpose: {name} has {} numbers, not a multiple of 3",
            flat.len()
        )));
    }
    Ok(chunks.to_vec())
}

/// Fit the rigid motion mapping `reference` onto `target`.
///
/// `reference` and `target` are flat `[x0, y0, z0, x1, …]` arrays of the same
/// matched points. `weights` (one per point, non-negative) defaults to 1 for
/// every point; pass masses for a mass-weighted fit. A point of weight 0 does
/// not enter the fit.
///
/// # Errors
///
/// Throws when an array length is not a multiple of 3, the point or weight
/// counts differ, a weight is negative or non-finite, a weighted coordinate is
/// non-finite, or no weight is positive.
#[wasm_bindgen]
pub fn superpose(
    reference: &[f64],
    target: &[f64],
    weights: Option<Vec<f64>>,
) -> Result<Superposition, JsValue> {
    let reference = points("reference", reference)?;
    let target = points("target", target)?;
    let weights = weights.unwrap_or_else(|| vec![1.0; reference.len()]);
    molrs::op::superpose(&reference, &target, &weights, DEFAULT_GAP_TOL)
        .map(|inner| Superposition { inner })
        .map_err(|e| JsValue::from_str(&e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use wasm_bindgen_test::*;

    /// A tetrahedron turned 90° about z and shifted by (1, 2, 3).
    fn turned_tetrahedron() -> (Vec<f64>, Vec<f64>) {
        let reference = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.0, 0.0, 3.0],
        ];
        let target: Vec<f64> = reference
            .iter()
            .flat_map(|[x, y, z]| [-y + 1.0, *x + 2.0, z + 3.0])
            .collect();
        (reference.iter().flatten().copied().collect(), target)
    }

    #[wasm_bindgen_test]
    fn recovers_a_known_rigid_motion() {
        let (reference, target) = turned_tetrahedron();
        let fit = superpose(&reference, &target, None).unwrap();
        assert!(fit.rmsd() < 1e-12, "rmsd {}", fit.rmsd());
        assert_eq!(fit.freedom(), "unique");
        let expected = [0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        for (got, want) in fit.rotation().iter().zip(expected) {
            assert!((got - want).abs() < 1e-12, "rotation {:?}", fit.rotation());
        }
        for (got, want) in fit.translation().iter().zip([1.0, 2.0, 3.0]) {
            assert!(
                (got - want).abs() < 1e-12,
                "translation {:?}",
                fit.translation()
            );
        }
        assert!(fit.spin_axis().is_none());
    }

    #[wasm_bindgen_test]
    fn zero_weight_points_do_not_enter_the_fit() {
        let (reference, mut target) = turned_tetrahedron();
        target[0] += 50.0;
        let fit = superpose(&reference, &target, Some(vec![0.0, 1.0, 1.0, 1.0])).unwrap();
        assert!(fit.rmsd() < 1e-12, "rmsd {}", fit.rmsd());
    }

    #[wasm_bindgen_test]
    fn refuses_mismatched_and_ragged_input() {
        let (reference, target) = turned_tetrahedron();
        assert!(superpose(&reference[..9], &target, None).is_err());
        assert!(superpose(&reference[..10], &target[..10], None).is_err());
        assert!(superpose(&reference, &target, Some(vec![1.0; 3])).is_err());
    }
}
