//! Surfaces of point sets, no grid — `molrs::surface`'s `hull_surface`,
//! `ConvexHull` and `AlphaShape`.

use molrs::op::F;
use wasm_bindgen::prelude::*;

use super::mesh::SurfaceMesh;
use super::{js_error, rows};

/// The convex hull of a point set with positive volume.
#[wasm_bindgen]
#[derive(Debug, Clone)]
pub struct ConvexHull {
    inner: molrs::surface::ConvexHull,
}

#[wasm_bindgen]
impl ConvexHull {
    /// The faces as index triples into the input points, wound so the
    /// right-hand normal points outward. Interior points appear in none.
    pub fn triangles(&self) -> Vec<u32> {
        self.inner.triangles.iter().flatten().copied().collect()
    }

    /// The hull flat-shaded (a copy): one vertex per face corner carrying
    /// its face's outward normal, so vertices `3f..3f + 3` are face `f`.
    pub fn mesh(&self) -> SurfaceMesh {
        self.inner.mesh.clone().into()
    }
}

/// The surface of the Delaunay tetrahedra smaller than a probe sphere.
#[wasm_bindgen]
#[derive(Debug, Clone)]
pub struct AlphaShape {
    inner: molrs::surface::AlphaShape,
}

#[wasm_bindgen]
impl AlphaShape {
    /// The boundary of the kept tetrahedra (a copy), wound outward; empty
    /// when none survived (flat input, or a probe below the point spacing).
    pub fn mesh(&self) -> SurfaceMesh {
        self.inner.mesh.clone().into()
    }

    /// Tetrahedra the probe filter kept.
    #[wasm_bindgen(getter, js_name = solidCount)]
    pub fn solid_count(&self) -> usize {
        self.inner.solid_count
    }
}

/// The convex hull of `points` (xyz triples), or `undefined` when they are
/// fewer than four, collinear or coplanar and so bound no volume.
///
/// @throws when `points` is not xyz triples or holds a non-finite
/// coordinate.
#[wasm_bindgen(js_name = convexHull)]
pub fn convex_hull(points: &[F]) -> Result<Option<ConvexHull>, JsValue> {
    let op = "convexHull";
    molrs::surface::ConvexHull::new(rows(op, points)?)
        .map(|hull| hull.map(|inner| ConvexHull { inner }))
        .map_err(|e| js_error(format!("{op}: {e}")))
}

/// The convex hull of the spheres of `radii[i]` (Å) around each atom of
/// `positions` (xyz triples, Å), each sampled at `samplesPerAtom()` points,
/// flat-shaded. Scale the radii first (`atomRadii`). Empty when the samples
/// bound no volume.
///
/// @throws when `positions` is not xyz triples or holds a non-finite
/// coordinate, `radii` is not one per atom, or a radius is negative or not
/// finite.
#[wasm_bindgen(js_name = hullSurface)]
pub fn hull_surface(positions: &[F], radii: &[F]) -> Result<SurfaceMesh, JsValue> {
    let op = "hullSurface";
    molrs::surface::hull_surface(rows(op, positions)?, radii)
        .map(Into::into)
        .map_err(|e| js_error(format!("{op}: {e}")))
}

/// The alpha shape of atom centres `positions` (xyz triples, Å) for probe
/// radius `probeRadius` (Å; negative counts as zero, `Infinity` keeps every
/// tetrahedron), after `smoothing` Taubin passes (0 leaves raw facets).
///
/// @throws when `probeRadius` is NaN, `positions` is not xyz triples or
/// holds a non-finite coordinate, or there are more than
/// `maxDelaunayPoints()` points.
#[wasm_bindgen(js_name = alphaShape)]
pub fn alpha_shape(
    positions: &[F],
    probe_radius: F,
    smoothing: u32,
) -> Result<AlphaShape, JsValue> {
    let op = "alphaShape";
    molrs::surface::AlphaShape::new(rows(op, positions)?, probe_radius, smoothing as usize)
        .map(|inner| AlphaShape { inner })
        .map_err(|e| js_error(format!("{op}: {e}")))
}

/// Most points `alphaShape` triangulates (`MAX_DELAUNAY_POINTS`).
#[wasm_bindgen(js_name = maxDelaunayPoints)]
pub fn max_delaunay_points() -> usize {
    molrs::surface::MAX_DELAUNAY_POINTS
}

/// Sphere samples per atom `hullSurface` takes (`SAMPLES_PER_ATOM`).
#[wasm_bindgen(js_name = samplesPerAtom)]
pub fn samples_per_atom() -> usize {
    molrs::surface::SAMPLES_PER_ATOM
}

#[cfg(test)]
mod tests {
    use super::super::tests::message;
    use super::*;
    use wasm_bindgen_test::*;

    const TETRAHEDRON: [F; 12] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];

    #[wasm_bindgen_test]
    fn a_tetrahedron_hull_indexes_its_points_and_a_flat_set_has_none() {
        let hull = convex_hull(&TETRAHEDRON).unwrap().expect("a volume");
        let mut triangles = hull.triangles();
        assert_eq!(triangles.len(), 12);
        triangles.sort_unstable();
        assert_eq!(triangles, [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3]);
        assert_eq!(hull.mesh().vertex_count(), 12);
        let square = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0];
        assert!(convex_hull(&square).unwrap().is_none());
        assert!(message(convex_hull(&[0.0, F::NAN, 0.0]).unwrap_err()).contains("convexHull"));
    }

    #[wasm_bindgen_test]
    fn hull_and_alpha_shapes_pass_their_radii_and_probe_through() {
        // One atom of radius 1.7: every vertex on that sphere.
        let mesh = hull_surface(&[0.0; 3], &[1.7]).unwrap();
        let p = mesh.positions();
        let r = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
        assert!((r - 1.7).abs() < 1e-5);
        assert!(hull_surface(&[0.0; 3], &[1.7, 1.0]).is_err());
        // The tetrahedron's circumradius is √3/2 ≈ 0.866.
        let kept = alpha_shape(&TETRAHEDRON, 1.0, 0).unwrap();
        assert_eq!((kept.solid_count(), kept.mesh().triangle_count()), (1, 4));
        assert!(alpha_shape(&TETRAHEDRON, 0.8, 0).unwrap().mesh().is_empty());
        assert!(alpha_shape(&TETRAHEDRON, F::NAN, 0).is_err());
        assert_eq!((max_delaunay_points(), samples_per_atom()), (131_072, 42));
    }
}
