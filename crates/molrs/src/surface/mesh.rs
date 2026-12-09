//! The mesh every surface algorithm returns.

use crate::op::F;

/// A surface as triangles over shared vertices, with a normal per vertex.
///
/// `classes`, when present, gives each vertex a class a renderer paints
/// apart (a pore surface marks its largest pore 0 and every other one 1).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SurfaceMesh {
    /// Vertex positions (Å).
    pub positions: Vec<[F; 3]>,
    /// Unit normal per vertex, pointing out of the enclosed region.
    pub normals: Vec<[F; 3]>,
    /// Triangles as vertex indices, counter-clockwise seen from outside.
    pub triangles: Vec<[u32; 3]>,
    /// A class per vertex, or `None`.
    pub classes: Option<Vec<u8>>,
}

impl SurfaceMesh {
    /// Whether the mesh has no triangles.
    pub fn is_empty(&self) -> bool {
        self.triangles.is_empty()
    }

    /// The meshes concatenated into one. Classes survive when any part
    /// carries them; a part without them is class 0.
    pub fn merge(meshes: &[SurfaceMesh]) -> SurfaceMesh {
        let classed = meshes.iter().any(|m| m.classes.is_some());
        let mut out = SurfaceMesh {
            classes: classed.then(Vec::new),
            ..SurfaceMesh::default()
        };
        for m in meshes {
            let shift = out.positions.len() as u32;
            out.triangles
                .extend(m.triangles.iter().map(|t| t.map(|v| v + shift)));
            if let Some(classes) = &mut out.classes {
                match &m.classes {
                    Some(c) => classes.extend_from_slice(c),
                    None => classes.extend(std::iter::repeat_n(0, m.positions.len())),
                }
            }
            out.positions.extend_from_slice(&m.positions);
            out.normals.extend_from_slice(&m.normals);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn triangle(z: F, classes: Option<Vec<u8>>) -> SurfaceMesh {
        SurfaceMesh {
            positions: vec![[0.0, 0.0, z], [1.0, 0.0, z], [0.0, 1.0, z]],
            normals: vec![[0.0, 0.0, 1.0]; 3],
            triangles: vec![[0, 1, 2]],
            classes,
        }
    }

    #[test]
    fn merging_shifts_the_second_mesh_indices_past_the_first() {
        let merged = SurfaceMesh::merge(&[triangle(0.0, None), triangle(1.0, None)]);
        assert_eq!(merged.triangles, [[0, 1, 2], [3, 4, 5]]);
        assert_eq!(merged.positions[3], [0.0, 0.0, 1.0]);
        assert_eq!(merged.classes, None);
    }

    #[test]
    fn a_part_without_classes_merges_as_class_zero() {
        let merged = SurfaceMesh::merge(&[triangle(0.0, None), triangle(1.0, Some(vec![1; 3]))]);
        assert_eq!(merged.classes, Some(vec![0, 0, 0, 1, 1, 1]));
        assert!(SurfaceMesh::default().is_empty() && !merged.is_empty());
    }
}
