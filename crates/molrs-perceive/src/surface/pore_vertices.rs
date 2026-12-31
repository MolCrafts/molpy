//! Per-vertex quantities of a mesh on a periodic cell: smooth normals from
//! the field, the pore each vertex of a void surface bounds, and a majority
//! vote that cleans per-vertex classes.
//!
//! All three read a [`SurfaceMesh`] — typically marching cubes over the
//! same field on the same [`VoxelGrid`] — and return a new per-vertex array;
//! none moves a vertex.

use std::collections::HashMap;

use super::pores::check_field;
use super::{SurfaceMesh, VoxelGrid};
use crate::core::MolRsError;
use crate::op::F;

/// A gradient shorter than this has no direction.
const MIN_GRADIENT: F = 1e-12;

/// Smooth vertex normals from the gradient of `values`: central differences
/// on the periodic `grid`, trilinearly interpolated at each vertex, and
/// pointed the way the mesh's own (flat) normal already points. Where the
/// gradient vanishes the flat normal is kept. The vertices do not move, so a
/// narrow channel stays exactly as narrow; only the shading stops showing
/// the voxel facets.
///
/// # Errors
///
/// [`MolRsError::Validation`] when `grid` is not periodic, `values` does not
/// hold one value per voxel, or the mesh has a different number of normals
/// than positions.
pub fn gradient_normals(
    mesh: &SurfaceMesh,
    grid: &VoxelGrid,
    values: &[F],
) -> Result<Vec<[F; 3]>, MolRsError> {
    check_field(grid, values.len(), "field")?;
    if mesh.normals.len() != mesh.positions.len() {
        return Err(MolRsError::validation(format!(
            "mesh has {} normals for {} positions",
            mesh.normals.len(),
            mesh.positions.len()
        )));
    }
    Ok(mesh
        .positions
        .iter()
        .zip(&mesh.normals)
        .map(|(p, flat)| match unit_gradient(grid, values, *p) {
            Some(g) => {
                let sign = if dot(g, *flat) < 0.0 { -1.0 } else { 1.0 };
                g.map(|x| sign * x)
            }
            None => *flat,
        })
        .collect())
}

/// Pore of each vertex of a void surface: the label of the probe-centre
/// region one probe radius (`reach`, Å) in from the vertex, along the
/// gradient of `void_field` (positive in the void — the negated envelope).
/// A point on the swept surface is exactly one probe radius from the centre
/// that swept it, so this finds that centre's pore; the nearest labelled
/// voxel within `search` voxels per axis absorbs grid rounding. −1 when no
/// labelled voxel is in reach.
///
/// `labels` holds a label per voxel of `grid`, −1 outside the centre region
/// (as [`PoreLabels::labels`](super::PoreLabels::labels)). Where the
/// gradient vanishes the vertex is looked up where it stands.
///
/// # Errors
///
/// [`MolRsError::Validation`] when `grid` is not periodic, `void_field` or
/// `labels` does not hold one value per voxel, or `reach` is not finite.
pub fn vertex_pores(
    mesh: &SurfaceMesh,
    grid: &VoxelGrid,
    void_field: &[F],
    labels: &[i32],
    reach: F,
    search: usize,
) -> Result<Vec<i32>, MolRsError> {
    check_field(grid, void_field.len(), "void field")?;
    check_field(grid, labels.len(), "labels")?;
    if !reach.is_finite() {
        return Err(MolRsError::validation(format!(
            "reach must be finite, got {reach}"
        )));
    }
    let shape = grid.shape();
    let (origin, steps) = (grid.origin(), grid.steps());
    let search = search as i64;
    let label_at = |c: [i64; 3]| {
        labels[grid.index(
            wrap(c[0], shape[0]),
            wrap(c[1], shape[1]),
            wrap(c[2], shape[2]),
        )]
    };
    Ok(mesh
        .positions
        .iter()
        .map(|p| {
            let inward = unit_gradient(grid, void_field, *p).unwrap_or([0.0; 3]);
            let f: [F; 3] =
                std::array::from_fn(|a| (p[a] + reach * inward[a] - origin[a]) / steps[a]);
            // Half rounds up, as JavaScript's Math.round.
            let centre = f.map(|x| (x + 0.5).floor() as i64);
            let mut best = -1;
            let mut best_distance = F::INFINITY;
            for di in -search..=search {
                for dj in -search..=search {
                    for dk in -search..=search {
                        let c = [centre[0] + di, centre[1] + dj, centre[2] + dk];
                        let label = label_at(c);
                        if label < 0 {
                            continue;
                        }
                        let d: F = (0..3).map(|a| (c[a] as F - f[a]).powi(2)).sum();
                        if d < best_distance {
                            best_distance = d;
                            best = label;
                        }
                    }
                }
            }
            best
        })
        .collect())
}

/// Clean per-vertex classes by a majority vote over a neighbourhood of
/// `radius` Å: votes are summed per cubic cell of that size, and a vertex
/// takes the majority of its cell and the 26 around it. Linear in the
/// vertex count. `raw` holds 0, 1, or −1 for unknown; unknown vertices do
/// not vote and take the majority; a vertex with no known neighbour is
/// class 1. Ties keep the vertex's own class.
///
/// # Errors
///
/// [`MolRsError::Validation`] when `radius` is not positive and finite,
/// `raw` does not hold one class per vertex, or a class is not −1, 0 or 1.
pub fn majority_classes(mesh: &SurfaceMesh, raw: &[i8], radius: F) -> Result<Vec<u8>, MolRsError> {
    if !(radius.is_finite() && radius > 0.0) {
        return Err(MolRsError::validation(format!(
            "majority radius must be positive, got {radius}"
        )));
    }
    let positions = &mesh.positions;
    if raw.len() != positions.len() {
        return Err(MolRsError::validation(format!(
            "{} classes for {} vertices",
            raw.len(),
            positions.len()
        )));
    }
    if let Some(bad) = raw.iter().find(|c| !(-1..=1).contains(*c)) {
        return Err(MolRsError::validation(format!(
            "a vertex class must be -1, 0 or 1, got {bad}"
        )));
    }
    let mut lo = [F::INFINITY; 3];
    for p in positions {
        lo = std::array::from_fn(|a| lo[a].min(p[a]));
    }
    let cell_of = |p: &[F; 3]| -> [i64; 3] {
        std::array::from_fn(|a| ((p[a] - lo[a]) / radius).floor() as i64)
    };
    // Votes per occupied cell, [class 0, class 1].
    let mut votes: HashMap<[i64; 3], [u32; 2]> = HashMap::new();
    for (p, &class) in positions.iter().zip(raw) {
        if class >= 0 {
            votes.entry(cell_of(p)).or_default()[class as usize] += 1;
        }
    }
    Ok(positions
        .iter()
        .zip(raw)
        .map(|(p, &own)| {
            let c = cell_of(p);
            let [mut zero, mut one] = [0u32; 2];
            for n in 0..27 {
                let neighbour = [c[0] + n / 9 - 1, c[1] + n / 3 % 3 - 1, c[2] + n % 3 - 1];
                if let Some([z, o]) = votes.get(&neighbour) {
                    zero += z;
                    one += o;
                }
            }
            match zero.cmp(&one) {
                std::cmp::Ordering::Equal => {
                    if own < 0 {
                        1
                    } else {
                        own as u8
                    }
                }
                std::cmp::Ordering::Greater => 0,
                std::cmp::Ordering::Less => 1,
            }
        })
        .collect())
}

/// The field's gradient at `p` as a unit vector, or `None` where it
/// vanishes.
fn unit_gradient(grid: &VoxelGrid, values: &[F], p: [F; 3]) -> Option<[F; 3]> {
    let g = field_gradient(grid, values, p);
    let len = dot(g, g).sqrt();
    if len < MIN_GRADIENT {
        return None;
    }
    Some(g.map(|x| x / len))
}

/// The gradient of `values` at `p`: periodic central differences at the
/// eight voxels around `p`, trilinearly interpolated.
fn field_gradient(grid: &VoxelGrid, values: &[F], p: [F; 3]) -> [F; 3] {
    let shape = grid.shape();
    let (origin, steps) = (grid.origin(), grid.steps());
    let at = |c: [i64; 3]| {
        values[grid.index(
            wrap(c[0], shape[0]),
            wrap(c[1], shape[1]),
            wrap(c[2], shape[2]),
        )]
    };
    let central = |c: [i64; 3]| -> [F; 3] {
        std::array::from_fn(|a| {
            let (mut up, mut down) = (c, c);
            up[a] += 1;
            down[a] -= 1;
            (at(up) - at(down)) / (2.0 * steps[a])
        })
    };
    let f: [F; 3] = std::array::from_fn(|a| (p[a] - origin[a]) / steps[a]);
    let base = f.map(F::floor);
    let t: [F; 3] = std::array::from_fn(|a| f[a] - base[a]);
    let mut g = [0.0; 3];
    for corner in 0..8 {
        let d = [corner & 1, (corner >> 1) & 1, (corner >> 2) & 1];
        let w: F = (0..3)
            .map(|a| if d[a] == 1 { t[a] } else { 1.0 - t[a] })
            .product();
        let gc = central(std::array::from_fn(|a| base[a] as i64 + d[a]));
        g = std::array::from_fn(|a| g[a] + w * gc[a]);
    }
    g
}

/// `v` folded into `0..n`.
fn wrap(v: i64, n: usize) -> usize {
    v.rem_euclid(n as i64) as usize
}

fn dot(a: [F; 3], b: [F; 3]) -> F {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mesh(positions: Vec<[F; 3]>, normals: Vec<[F; 3]>) -> SurfaceMesh {
        SurfaceMesh {
            positions,
            normals,
            ..SurfaceMesh::default()
        }
    }

    fn points(positions: Vec<[F; 3]>) -> SurfaceMesh {
        let normals = vec![[0.0; 3]; positions.len()];
        mesh(positions, normals)
    }

    /// `f` sampled at every voxel position of `grid`.
    fn sample(grid: &VoxelGrid, f: impl Fn([F; 3]) -> F) -> Vec<F> {
        let [nx, ny, nz] = grid.shape();
        let mut values = vec![0.0; grid.voxel_count()];
        for i in 0..nx {
            for j in 0..ny {
                for k in 0..nz {
                    values[grid.index(i, j, k)] = f(grid.position(i, j, k));
                }
            }
        }
        values
    }

    fn assert_close(a: [F; 3], b: [F; 3]) {
        assert!(
            (0..3).all(|k| (a[k] - b[k]).abs() < 1e-12),
            "{a:?} != {b:?}"
        );
    }

    #[test]
    fn gradient_normals_of_a_linear_field_follow_its_gradient() {
        // Steps (1.25, 4/3, 4/3) Å — 10/1.25 = 8 voxels, 8/1.25 = 6.4 → 6 —
        // so a gradient taken per voxel instead of per Å would tilt. The
        // field 2x + y − 2z has gradient (2, 1, −2), unit (2, 1, −2)/3.
        // The vertex sits 3.2, 2.625, 2.625 voxels in, so every central
        // difference stays inside the cell, clear of the periodic seam where
        // the linear field jumps.
        let origin = [10.0, -5.0, 0.0];
        let grid = VoxelGrid::on_cell(origin, [10.0, 8.0, 8.0], 1.25).unwrap();
        assert_eq!(grid.shape(), [8, 6, 6]);
        let values = sample(&grid, |p| 2.0 * p[0] + p[1] - 2.0 * p[2]);
        let p = [origin[0] + 4.0, origin[1] + 3.5, origin[2] + 3.5];
        let flats = vec![[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
        let normals = gradient_normals(&mesh(vec![p; 3], flats), &grid, &values).unwrap();
        let up = [2.0 / 3.0, 1.0 / 3.0, -2.0 / 3.0];
        assert_close(normals[0], up);
        // A flat normal against the gradient flips it.
        assert_close(normals[1], up.map(|x| -x));
        // A zero flat normal is not "against".
        assert_close(normals[2], up);
    }

    #[test]
    fn gradient_normals_keep_the_flat_normal_where_the_field_is_flat() {
        let grid = VoxelGrid::on_cell([0.0; 3], [8.0; 3], 1.0).unwrap();
        let values = vec![3.0; grid.voxel_count()];
        let flats = vec![[0.0, 1.0, 0.0], [0.6, 0.0, 0.8]];
        let m = mesh(vec![[1.5, 2.5, 3.5], [7.9, 0.1, 4.0]], flats.clone());
        assert_eq!(gradient_normals(&m, &grid, &values).unwrap(), flats);
    }

    #[test]
    fn gradient_normals_reject_mismatched_input() {
        let grid = VoxelGrid::on_cell([0.0; 3], [8.0; 3], 1.0).unwrap();
        let values = vec![0.0; grid.voxel_count()];
        let lopsided = mesh(vec![[1.0; 3]; 2], vec![[0.0; 3]]);
        assert!(gradient_normals(&lopsided, &grid, &values).is_err());
        assert!(gradient_normals(&points(vec![]), &grid, &values[1..]).is_err());
        let free = VoxelGrid::around(ndarray::array![[0.0, 0.0, 0.0]].view(), 1.0, 0.5);
        let free_values = vec![0.0; free.voxel_count()];
        assert!(gradient_normals(&points(vec![]), &free, &free_values).is_err());
    }

    /// An 8 × 8 × 8 cell of 1 Å voxels with label 0 at (5,4,4), label 1 at
    /// (2,4,4), and −1 elsewhere.
    fn labelled_cell() -> (VoxelGrid, Vec<i32>) {
        let grid = VoxelGrid::on_cell([0.0; 3], [8.0; 3], 1.0).unwrap();
        let mut labels = vec![-1; grid.voxel_count()];
        labels[grid.index(5, 4, 4)] = 0;
        labels[grid.index(2, 4, 4)] = 1;
        (grid, labels)
    }

    #[test]
    fn vertex_pores_step_one_reach_up_the_void_field() {
        // Void field = x: inward is +x everywhere away from the seam. From
        // (3,4,4) two Å in lands on (5,4,4), label 0 — though label 1 at
        // (2,4,4) is the nearer one to the vertex itself. From (3,0,0) the
        // landing (5,0,0) has no label within two voxels (labels sit at
        // y = 4): −1.
        let (grid, labels) = labelled_cell();
        let void_field = sample(&grid, |p| p[0]);
        let m = points(vec![[3.0, 4.0, 4.0], [3.0, 0.0, 0.0]]);
        let owner = vertex_pores(&m, &grid, &void_field, &labels, 2.0, 2).unwrap();
        assert_eq!(owner, [0, -1]);
    }

    #[test]
    fn vertex_pores_follow_the_voxel_a_vertex_sits_in_without_a_gradient() {
        // A flat void field gives no inward step: the vertex at (2.2,4,4)
        // takes the label of voxel (2,4,4); (5,4,4) is 3 voxels off, out of
        // a search of 2.
        let (grid, labels) = labelled_cell();
        let flat = vec![0.0; grid.voxel_count()];
        let m = points(vec![[2.2, 4.0, 4.0]]);
        assert_eq!(
            vertex_pores(&m, &grid, &flat, &labels, 2.0, 2).unwrap(),
            [1]
        );
    }

    #[test]
    fn vertex_pores_search_across_the_periodic_face() {
        // Void field = y: from (7.4,4,4) two Å in is (7.4,6,4), rounded to
        // voxel (7,6,4); the only label sits at (0,6,4), one voxel over the
        // +x face.
        let grid = VoxelGrid::on_cell([0.0; 3], [8.0; 3], 1.0).unwrap();
        let mut labels = vec![-1; grid.voxel_count()];
        labels[grid.index(0, 6, 4)] = 2;
        let void_field = sample(&grid, |p| p[1]);
        let m = points(vec![[7.4, 4.0, 4.0]]);
        assert_eq!(
            vertex_pores(&m, &grid, &void_field, &labels, 2.0, 2).unwrap(),
            [2]
        );
    }

    #[test]
    fn vertex_pores_reject_mismatched_input() {
        let (grid, labels) = labelled_cell();
        let field = vec![0.0; grid.voxel_count()];
        let m = points(vec![[1.0; 3]]);
        assert!(vertex_pores(&m, &grid, &field, &labels[1..], 2.0, 2).is_err());
        assert!(vertex_pores(&m, &grid, &field[1..], &labels, 2.0, 2).is_err());
        assert!(vertex_pores(&m, &grid, &field, &labels, F::NAN, 2).is_err());
    }

    #[test]
    fn majority_classes_take_the_vote_of_neighbouring_cells() {
        // Radius 1 Å, cells along x from 0: cell 0 holds two 0s; the 1 at
        // x = 1.5 (cell 1) sees them and turns 0; the 0 at 3.6 (cell 3)
        // sees nobody but itself; the 1 at 5.0 and the unknown at 5.2
        // (cell 5) vote 1; the unknown at 9.0 sees no vote at all: 1.
        let m = points(vec![
            [0.0, 0.0, 0.0],
            [0.3, 0.0, 0.0],
            [1.5, 0.0, 0.0],
            [3.6, 0.0, 0.0],
            [5.0, 0.0, 0.0],
            [5.2, 0.0, 0.0],
            [9.0, 0.0, 0.0],
        ]);
        let raw = [0, 0, 1, 0, 1, -1, -1];
        assert_eq!(
            majority_classes(&m, &raw, 1.0).unwrap(),
            [0, 0, 0, 0, 1, 1, 1]
        );
    }

    #[test]
    fn majority_classes_count_diagonal_cells_and_keep_ties() {
        // (1.5,1.5,1.5) is in cell (1,1,1), a corner neighbour of (0,0,0):
        // two 0s outvote it.
        let corner = points(vec![[0.0; 3], [0.1, 0.0, 0.0], [1.5; 3]]);
        assert_eq!(
            majority_classes(&corner, &[0, 0, 1], 1.0).unwrap(),
            [0, 0, 0]
        );
        // One vote each: the known vertices keep their own, the unknown is 1.
        let tie = points(vec![[0.0; 3], [0.5, 0.0, 0.0], [0.7, 0.0, 0.0]]);
        assert_eq!(majority_classes(&tie, &[0, 1, -1], 1.0).unwrap(), [0, 1, 1]);
        assert!(
            majority_classes(&points(vec![]), &[], 1.0)
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn majority_classes_reject_bad_input() {
        let m = points(vec![[0.0; 3], [1.0; 3]]);
        assert!(majority_classes(&m, &[0, 1], 0.0).is_err());
        assert!(majority_classes(&m, &[0, 1], F::NAN).is_err());
        assert!(majority_classes(&m, &[0], 1.0).is_err());
        assert!(majority_classes(&m, &[0, 2], 1.0).is_err());
    }
}
