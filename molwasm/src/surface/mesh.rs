//! The surface mesh every algorithm hands back — `molrs::surface::SurfaceMesh`.

use molrs::op::F;
use wasm_bindgen::prelude::*;

use super::js_error;

/// Triangles over shared vertices, a unit normal per vertex, and an optional
/// class per vertex (0 paints in a style's colour, 1 in its secondary).
///
/// Accessors copy into fresh typed arrays: `positions()` / `normals()` as
/// `Float32Array` xyz triples, `indices()` as `Uint32Array` corner triples
/// wound counter-clockwise seen from outside.
#[wasm_bindgen]
#[derive(Debug, Clone, Default)]
pub struct SurfaceMesh {
    pub(crate) inner: molrs::surface::SurfaceMesh,
}

impl From<molrs::surface::SurfaceMesh> for SurfaceMesh {
    fn from(inner: molrs::surface::SurfaceMesh) -> Self {
        Self { inner }
    }
}

/// `points` flattened to `f32` xyz triples.
fn flat32(points: &[[F; 3]]) -> Vec<f32> {
    points.iter().flatten().map(|&x| x as f32).collect()
}

#[wasm_bindgen]
impl SurfaceMesh {
    /// Vertex positions, xyz triples (Å).
    pub fn positions(&self) -> Vec<f32> {
        flat32(&self.inner.positions)
    }

    /// Unit normal per vertex, xyz triples, pointing out of the enclosed
    /// region.
    pub fn normals(&self) -> Vec<f32> {
        flat32(&self.inner.normals)
    }

    /// Triangle corners as vertex indices, three per triangle.
    pub fn indices(&self) -> Vec<u32> {
        self.inner.triangles.iter().flatten().copied().collect()
    }

    /// A class per vertex as `Float32Array` (the vertex-attribute type), or
    /// `undefined` when the mesh carries none.
    pub fn classes(&self) -> Option<Vec<f32>> {
        self.inner
            .classes
            .as_ref()
            .map(|c| c.iter().map(|&v| f32::from(v)).collect())
    }

    /// Number of vertices.
    #[wasm_bindgen(getter, js_name = vertexCount)]
    pub fn vertex_count(&self) -> usize {
        self.inner.positions.len()
    }

    /// Number of triangles.
    #[wasm_bindgen(getter, js_name = triangleCount)]
    pub fn triangle_count(&self) -> usize {
        self.inner.triangles.len()
    }

    /// Whether the mesh has no triangles.
    #[wasm_bindgen(getter, js_name = isEmpty)]
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    /// Replace the normals with `normals`, xyz triples, one per vertex — the
    /// `Float32Array` [`gradient_normals`](super::gradient_normals) returns.
    ///
    /// @throws when `normals` is not three numbers per vertex.
    #[wasm_bindgen(js_name = setNormals)]
    pub fn set_normals(&mut self, normals: &[f32]) -> Result<(), JsValue> {
        if normals.len() != 3 * self.inner.positions.len() {
            return Err(js_error(format!(
                "setNormals: {} numbers for {} vertices (3 each)",
                normals.len(),
                self.inner.positions.len()
            )));
        }
        self.inner.normals = normals
            .as_chunks::<3>()
            .0
            .iter()
            .map(|n| n.map(F::from))
            .collect();
        Ok(())
    }

    /// Replace the classes with `classes`, one per vertex.
    ///
    /// @throws when `classes` does not hold one entry per vertex.
    #[wasm_bindgen(js_name = setClasses)]
    pub fn set_classes(&mut self, classes: Vec<u8>) -> Result<(), JsValue> {
        if classes.len() != self.inner.positions.len() {
            return Err(js_error(format!(
                "setClasses: {} classes for {} vertices",
                classes.len(),
                self.inner.positions.len()
            )));
        }
        self.inner.classes = Some(classes);
        Ok(())
    }

    /// `a` then `b` as one mesh, `b`'s indices shifted past `a`'s vertices.
    /// Classes survive when either part carries them; a part without them is
    /// class 0. Neither input is consumed.
    pub fn merge(a: &SurfaceMesh, b: &SurfaceMesh) -> SurfaceMesh {
        molrs::surface::SurfaceMesh::merge(&[a.inner.clone(), b.inner.clone()]).into()
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::message;
    use super::*;
    use wasm_bindgen_test::*;

    fn triangle(z: F) -> SurfaceMesh {
        molrs::surface::SurfaceMesh {
            positions: vec![[0.0, 0.0, z], [1.0, 0.0, z], [0.0, 1.0, z]],
            normals: vec![[0.0, 0.0, 1.0]; 3],
            triangles: vec![[0, 1, 2]],
            classes: None,
        }
        .into()
    }

    #[wasm_bindgen_test]
    fn a_mesh_crosses_as_flat_typed_arrays() {
        let mesh = triangle(2.0);
        assert_eq!(mesh.positions()[6..], [0.0, 1.0, 2.0]);
        assert_eq!(mesh.normals()[..3], [0.0, 0.0, 1.0]);
        assert_eq!(mesh.indices(), [0, 1, 2]);
        assert_eq!(mesh.classes(), None);
        assert_eq!((mesh.vertex_count(), mesh.triangle_count()), (3, 1));
        assert!(!mesh.is_empty() && SurfaceMesh::default().is_empty());
    }

    #[wasm_bindgen_test]
    fn setters_check_lengths_and_merge_shifts_and_classes() {
        let mut a = triangle(0.0);
        a.set_normals(&[0.0, 0.0, -1.0, 0.0, 0.0, -1.0, 0.0, 0.0, -1.0])
            .unwrap();
        assert_eq!(a.normals()[2], -1.0);
        assert!(message(a.set_normals(&[0.0; 3]).unwrap_err()).contains("setNormals"));
        let mut b = triangle(1.0);
        b.set_classes(vec![1, 1, 1]).unwrap();
        assert!(b.set_classes(vec![1]).is_err());
        let merged = SurfaceMesh::merge(&a, &b);
        assert_eq!(merged.indices(), [0, 1, 2, 3, 4, 5]);
        assert_eq!(merged.classes(), Some(vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0]));
        // The inputs are untouched.
        assert_eq!(a.vertex_count(), 3);
    }
}
