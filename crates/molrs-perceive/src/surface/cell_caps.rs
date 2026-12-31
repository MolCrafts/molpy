//! Caps that close a periodic surface where the cell faces cut it.
//!
//! Meshed on a periodic cell, a bulk surface stops at the six faces and
//! leaves the solid open there; seen from outside, the cell then reads as a
//! shell, not a material. Capping fills each face where the field is solid
//! (`value > isovalue`) — the cut face of the material — and leaves the pores
//! open, the usual look of a pore-surface figure.
//!
//! Each face is the voxel slice at index 0 of its axis (index `n` is the
//! same slice on a periodic grid), triangulated by marching squares: per
//! square, walk the four corners in order, keep the solid ones and the edge
//! crossings, and fan the resulting convex polygon. Opposite faces share the
//! slice, so their caps match, mirrored, as periodic images must.
//! [`SurfaceMesh::merge`] joins them to the
//! [`marching_cubes`](super::marching_cubes) surface of the same field.

use super::{SurfaceMesh, VoxelGrid};
use crate::core::MolRsError;
use crate::op::F;

/// `(a, b, c)` cyclic, so `b × c = a` and a polygon walked in `(b, c)` faces
/// `+a`.
const AXES: [[usize; 3]; 3] = [[0, 1, 2], [1, 2, 0], [2, 0, 1]];

/// Square corners in walk order, as `(Δb, Δc)`.
const SQUARE: [[usize; 2]; 4] = [[0, 0], [1, 0], [1, 1], [0, 1]];

/// The caps on the six faces of `grid`'s cell over the solid part of
/// `values` (`value > isovalue`), facing out of the cell.
///
/// Every polygon owns its vertices, all carrying the face's outward normal.
///
/// # Errors
///
/// [`MolRsError::Validation`] when `grid` is not periodic (a free grid has
/// no cell faces to cap), when `values` does not hold one value per voxel,
/// and when the caps would need more vertices than a `u32` index reaches.
pub fn cell_caps(grid: &VoxelGrid, values: &[F], isovalue: F) -> Result<SurfaceMesh, MolRsError> {
    if !grid.periodic() {
        return Err(MolRsError::validation(
            "cell caps need a periodic grid; a free grid has no cell faces",
        ));
    }
    if values.len() != grid.voxel_count() {
        return Err(MolRsError::validation(format!(
            "{} values do not fill a {:?} grid",
            values.len(),
            grid.shape()
        )));
    }
    let shape = grid.shape();
    let steps = grid.steps();
    let mut mesh = SurfaceMesh::default();
    let mut polygon: Vec<[F; 2]> = Vec::with_capacity(8);
    for [a, b, c] in AXES {
        let face = Face {
            axes: [a, b, c],
            length: shape[a] as F * steps[a],
            origin: grid.origin(),
        };
        let sample = |ib: usize, ic: usize| -> F {
            let mut ijk = [0; 3];
            ijk[b] = ib % shape[b];
            ijk[c] = ic % shape[c];
            values[grid.index(ijk[0], ijk[1], ijk[2])]
        };
        for ib in 0..shape[b] {
            for ic in 0..shape[c] {
                polygon.clear();
                for (corner, d) in SQUARE.iter().enumerate() {
                    let e = SQUARE[(corner + 1) % 4];
                    let va = sample(ib + d[0], ic + d[1]);
                    let vb = sample(ib + e[0], ic + e[1]);
                    if va > isovalue {
                        polygon.push([(ib + d[0]) as F * steps[b], (ic + d[1]) as F * steps[c]]);
                    }
                    if (va > isovalue) != (vb > isovalue) {
                        let t = (isovalue - va) / (vb - va);
                        let along = |x: usize, lo: usize, hi: usize| -> F {
                            x as F + lo as F + t * (hi as F - lo as F)
                        };
                        polygon.push([
                            along(ib, d[0], e[0]) * steps[b],
                            along(ic, d[1], e[1]) * steps[c],
                        ]);
                    }
                }
                if polygon.len() < 3 {
                    continue;
                }
                for high in [false, true] {
                    face.emit_fan(&polygon, high, &mut mesh)?;
                }
            }
        }
    }
    Ok(mesh)
}

/// The pair of cell faces normal to one axis.
struct Face {
    /// `(a, b, c)`: the face normal, then the two in-face axes.
    axes: [usize; 3],
    /// Cell edge along `a` (Å).
    length: F,
    /// Lower corner of the cell (Å).
    origin: [F; 3],
}

impl Face {
    /// Append `polygon` (in-face `(b, c)` offsets, Å) as a triangle fan on
    /// the low or `high` face, wound to face out of the cell.
    fn emit_fan(
        &self,
        polygon: &[[F; 2]],
        high: bool,
        mesh: &mut SurfaceMesh,
    ) -> Result<(), MolRsError> {
        let [a, b, c] = self.axes;
        let first = u32::try_from(mesh.positions.len() + polygon.len())
            .map_err(|_| MolRsError::validation("surface mesh passes u32::MAX vertices"))?
            - polygon.len() as u32;
        let mut normal = [0.0; 3];
        normal[a] = if high { 1.0 } else { -1.0 };
        for &[u, v] in polygon {
            let mut point = [0.0; 3];
            point[a] = self.origin[a] + if high { self.length } else { 0.0 };
            point[b] = self.origin[b] + u;
            point[c] = self.origin[c] + v;
            mesh.positions.push(point);
            mesh.normals.push(normal);
        }
        // The walk is counter-clockwise seen from +a: keep it on the high
        // face, reverse it on the low face, so every cap faces out.
        for t in 1..polygon.len() as u32 - 1 {
            mesh.triangles.push(if high {
                [first, first + t, first + t + 1]
            } else {
                [first, first + t + 1, first + t]
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::marching_cubes;
    use super::super::marching_cubes::tests::{closed_and_oriented, signed_volume, winding_normal};
    use super::*;

    /// A periodic 4³ grid of unit voxels at `origin` with value 1.5 − i:
    /// solid (> 0) at i = 0, 1 and, wrapping, i = 4; crossings at x = 1.5
    /// and x = 3.5. Within the cell the solid is x ∈ [0, 1.5] ∪ [3.5, 4].
    fn slab(origin: [F; 3]) -> (VoxelGrid, Vec<F>) {
        let grid = VoxelGrid::on_cell(origin, [4.0; 3], 1.0).unwrap();
        assert_eq!(grid.shape(), [4; 3]);
        let values = (0..64).map(|v| 1.5 - (v / 16) as F).collect();
        (grid, values)
    }

    fn area(mesh: &SurfaceMesh, t: usize) -> F {
        let n = winding_normal(mesh, t);
        (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt() / 2.0
    }

    #[test]
    fn caps_cover_the_solid_part_of_each_face_facing_out() {
        // x faces: slice i = 0 is solid everywhere, 16 full squares of 2
        // triangles, area 16 each. y and z faces: per row of 4 squares, the
        // solid spans x ∈ [0, 1] (square), [1, 1.5] and [3.5, 4] (quads),
        // 6 triangles over area 2; ×4 rows = 24 triangles, area 8 per face.
        let (grid, values) = slab([0.0; 3]);
        let caps = cell_caps(&grid, &values, 0.0).unwrap();
        assert_eq!(caps.triangles.len(), 2 * 32 + 4 * 24);
        let mut face_area = [[0.0; 2]; 3];
        for (t, tri) in caps.triangles.iter().enumerate() {
            let n = caps.normals[tri[0] as usize];
            let axis = (0..3).find(|&x| n[x] != 0.0).unwrap();
            let high = n[axis] > 0.0;
            let w = winding_normal(&caps, t);
            assert!(w[axis] * n[axis] > 0.0, "wound to face its normal");
            for &v in tri {
                let p = caps.positions[v as usize];
                assert_eq!(caps.normals[v as usize], n);
                assert_eq!(p[axis], if high { 4.0 } else { 0.0 });
                if axis != 0 {
                    assert!(
                        p[0] <= 1.5 + 1e-12 || p[0] >= 3.5 - 1e-12,
                        "{p:?} in the pore"
                    );
                }
            }
            face_area[axis][usize::from(high)] += area(&caps, t);
        }
        let expected = [[16.0, 16.0], [8.0, 8.0], [8.0, 8.0]];
        for axis in 0..3 {
            for side in 0..2 {
                assert!((face_area[axis][side] - expected[axis][side]).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn caps_close_the_periodic_surface_into_the_solid_in_the_cell() {
        // Marching cubes gives the planes x = 1.5 (normal +x) and x = 3.5
        // (−x) across the whole cell; the caps close them on the six faces,
        // so the union bounds the solid in the cell, width 2 × 4 × 4 = 32 Å³.
        let origin = [10.0, 20.0, 30.0];
        let (grid, values) = slab(origin);
        let surface =
            marching_cubes(&values, grid.shape(), grid.cell(), origin, 0.0, true).unwrap();
        let caps = cell_caps(&grid, &values, 0.0).unwrap();
        assert!(!closed_and_oriented(&surface, None));
        let closed = SurfaceMesh::merge(&[surface, caps]);
        assert!(closed_and_oriented(&closed, None));
        assert!((signed_volume(&closed) - 32.0).abs() < 1e-9);
    }

    #[test]
    fn caps_need_a_periodic_grid_and_a_full_field() {
        let (grid, values) = slab([0.0; 3]);
        assert!(cell_caps(&grid, &values[..63], 0.0).is_err());
        let points = ndarray::array![[0.0, 0.0, 0.0]];
        let free = VoxelGrid::around(points.view(), 1.0, 1.0);
        let field = vec![1.0; free.voxel_count()];
        assert!(cell_caps(&free, &field, 0.0).is_err());
        // A field solid nowhere has nothing to cap.
        assert!(cell_caps(&grid, &[-1.0; 64], 0.0).unwrap().is_empty());
    }
}
