//! Voxel grids and the level sets meshed on them — `molrs::surface`'s
//! `VoxelGrid`, `marching_cubes` and `cell_caps`.

use molrs::op::F;
use wasm_bindgen::prelude::*;

use super::mesh::SurfaceMesh;
use super::{fixed, js_error, rows};

/// A uniform voxel grid: voxel `(i, j, k)` sits at
/// `origin + (i·steps[0], j·steps[1], k·steps[2])`, a field over it stored
/// row-major with `i` outermost. A periodic grid wraps, voxel `n` being
/// voxel `0`.
#[wasm_bindgen]
#[derive(Debug, Clone)]
pub struct VoxelGrid {
    pub(crate) inner: molrs::surface::VoxelGrid,
}

impl From<molrs::surface::VoxelGrid> for VoxelGrid {
    fn from(inner: molrs::surface::VoxelGrid) -> Self {
        Self { inner }
    }
}

#[wasm_bindgen]
impl VoxelGrid {
    /// A free grid over the bounding box of `positions` (xyz triples, Å)
    /// grown by `pad` Å on every side, voxels `spacing` Å apart — or wider
    /// when the grid would pass the voxel ceiling (`clamped`). Each edge is
    /// at least `max(2·pad, 1)` Å; no points is a box at the origin.
    ///
    /// @throws when `positions` is not xyz triples.
    pub fn around(positions: &[F], pad: F, spacing: F) -> Result<VoxelGrid, JsValue> {
        let points = rows("VoxelGrid.around", positions)?;
        Ok(molrs::surface::VoxelGrid::around(points, pad, spacing).into())
    }

    /// A periodic grid on the orthorhombic cell at `origin` (3 numbers, Å)
    /// with edge `lengths` (3 numbers, Å): each axis takes the voxel count
    /// nearest `length / spacing` (at least four).
    ///
    /// @throws when `origin` or `lengths` is not three numbers, or a length
    /// is not positive and finite.
    #[wasm_bindgen(js_name = onCell)]
    pub fn on_cell(origin: &[F], lengths: &[F], spacing: F) -> Result<VoxelGrid, JsValue> {
        let op = "VoxelGrid.onCell";
        molrs::surface::VoxelGrid::on_cell(
            fixed(op, "origin", origin)?,
            fixed(op, "lengths", lengths)?,
            spacing,
        )
        .map(Into::into)
        .map_err(|e| js_error(format!("{op}: {e}")))
    }

    /// Voxels per axis, `[nx, ny, nz]`.
    #[wasm_bindgen(getter)]
    pub fn shape(&self) -> Vec<u32> {
        self.inner.shape().iter().map(|&n| n as u32).collect()
    }

    /// Position of voxel `(0, 0, 0)` (Å).
    #[wasm_bindgen(getter)]
    pub fn origin(&self) -> Vec<F> {
        self.inner.origin().to_vec()
    }

    /// Voxel spacing per axis (Å).
    #[wasm_bindgen(getter)]
    pub fn steps(&self) -> Vec<F> {
        self.inner.steps().to_vec()
    }

    /// The largest step (Å): the resolution a report quotes.
    #[wasm_bindgen(getter)]
    pub fn spacing(&self) -> F {
        self.inner.spacing()
    }

    /// Whether the grid wraps on every axis.
    #[wasm_bindgen(getter)]
    pub fn periodic(&self) -> bool {
        self.inner.periodic()
    }

    /// Whether the requested spacing was raised to stay under the voxel
    /// ceiling.
    #[wasm_bindgen(getter)]
    pub fn clamped(&self) -> bool {
        self.inner.clamped()
    }

    /// Number of voxels.
    #[wasm_bindgen(getter, js_name = voxelCount)]
    pub fn voxel_count(&self) -> usize {
        self.inner.voxel_count()
    }

    /// The cell the grid spans, column-major (9 numbers; column `a` is
    /// `n_a · step_a` along axis `a`) — the `cell` `marchingCubes` takes.
    pub fn cell(&self) -> Vec<F> {
        self.inner.cell().iter().flatten().copied().collect()
    }
}

/// The level set of `values` at `isovalue` as triangles.
///
/// `shape` is `[nx, ny, nz]`, `values` one per voxel (row-major, `i`
/// outermost), `cell` the column-major 3 × 3 spanning the grid (skew is
/// fine; a `VoxelGrid` passes `cell()`, a cube or CHGCAR file its lattice)
/// and `origin` the position of voxel `(0, 0, 0)`: voxel `(i, j, k)` sits
/// at `origin + (i/nx)·a + (j/ny)·b + (k/nz)·c`. With `periodic` the cubes
/// across the faces are meshed too. Every triangle owns its three vertices
/// and flat face normal, pointing out of the region at or above `isovalue`.
///
/// @throws when `shape`, `cell` or `origin` has the wrong length, an axis
/// has fewer than two voxels, or `values` does not fill the grid.
#[wasm_bindgen(js_name = marchingCubes)]
pub fn marching_cubes(
    values: &[F],
    shape: &[u32],
    cell: &[F],
    origin: &[F],
    isovalue: F,
    periodic: bool,
) -> Result<SurfaceMesh, JsValue> {
    let op = "marchingCubes";
    let shape: [u32; 3] = fixed(op, "shape", shape)?;
    let cell: [F; 9] = fixed(op, "cell", cell)?;
    let columns: [[F; 3]; 3] =
        std::array::from_fn(|c| [cell[3 * c], cell[3 * c + 1], cell[3 * c + 2]]);
    molrs::surface::marching_cubes(
        values,
        shape.map(|n| n as usize),
        columns,
        fixed(op, "origin", origin)?,
        isovalue,
        periodic,
    )
    .map(Into::into)
    .map_err(|e| js_error(format!("{op}: {e}")))
}

/// The caps closing a periodic surface on the six faces of `grid`'s cell,
/// over the solid part of `values` (`value > isovalue`), facing out —
/// merge them onto the `marchingCubes` mesh with `SurfaceMesh.merge`.
///
/// @throws when `grid` is not periodic or `values` does not fill it.
#[wasm_bindgen(js_name = cellCaps)]
pub fn cell_caps(grid: &VoxelGrid, values: &[F], isovalue: F) -> Result<SurfaceMesh, JsValue> {
    molrs::surface::cell_caps(&grid.inner, values, isovalue)
        .map(Into::into)
        .map_err(|e| js_error(format!("cellCaps: {e}")))
}

#[cfg(test)]
mod tests {
    use super::super::tests::message;
    use super::*;
    use wasm_bindgen_test::*;

    const UNIT: [F; 9] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];

    #[wasm_bindgen_test]
    fn a_grid_around_one_point_and_a_refused_cell() {
        // One point, pad 1, spacing 0.5: edge 2 Å, ⌈2 / 0.5⌉ + 1 = 5 voxels
        // from −1 Å.
        let grid = VoxelGrid::around(&[2.0, 2.0, 2.0], 1.0, 0.5).unwrap();
        assert_eq!(grid.shape(), [5, 5, 5]);
        assert_eq!(grid.origin(), [1.0, 1.0, 1.0]);
        assert_eq!(grid.steps(), [0.5; 3]);
        assert_eq!((grid.spacing(), grid.voxel_count()), (0.5, 125));
        assert!(!grid.periodic() && !grid.clamped());
        assert_eq!(grid.cell(), [2.5, 0.0, 0.0, 0.0, 2.5, 0.0, 0.0, 0.0, 2.5]);
        assert!(VoxelGrid::around(&[0.0; 2], 1.0, 0.5).is_err());

        let cell = VoxelGrid::on_cell(&[0.0; 3], &[4.0, 4.0, 8.0], 1.0).unwrap();
        assert!(cell.periodic());
        assert_eq!(cell.shape(), [4, 4, 8]);
        let refused = VoxelGrid::on_cell(&[0.0; 3], &[4.0, 0.0, 4.0], 1.0).unwrap_err();
        assert!(message(refused).contains("positive"));
        assert!(VoxelGrid::on_cell(&[0.0; 2], &[4.0; 3], 1.0).is_err());
    }

    #[wasm_bindgen_test]
    fn marching_cubes_of_one_raised_voxel_is_an_octahedron() {
        // The centre of 3³ above the isovalue: each of the 8 cubes around it
        // cuts one corner, one triangle each.
        let mut values = vec![0.0; 27];
        values[13] = 1.0;
        let mesh = marching_cubes(&values, &[3, 3, 3], &UNIT, &[0.0; 3], 0.5, false).unwrap();
        assert_eq!(mesh.triangle_count(), 8);
        assert_eq!(mesh.vertex_count(), 24);
        // A skewed or shifted cell crosses too: the origin moves every vertex.
        let shifted =
            marching_cubes(&values, &[3, 3, 3], &UNIT, &[10.0, 0.0, 0.0], 0.5, false).unwrap();
        let (p, q) = (mesh.positions(), shifted.positions());
        assert!((q[0] - p[0] - 10.0).abs() < 1e-5 && q[1] == p[1]);
        assert!(marching_cubes(&values, &[3, 3], &UNIT, &[0.0; 3], 0.5, false).is_err());
        assert!(marching_cubes(&values, &[3, 3, 3], &UNIT[..6], &[0.0; 3], 0.5, false).is_err());
        let short = marching_cubes(&values[1..], &[3, 3, 3], &UNIT, &[0.0; 3], 0.5, false);
        assert!(message(short.unwrap_err()).contains("marchingCubes"));
    }

    #[wasm_bindgen_test]
    fn caps_need_a_periodic_grid() {
        let cell = VoxelGrid::on_cell(&[0.0; 3], &[4.0; 3], 1.0).unwrap();
        let solid = vec![1.0; cell.voxel_count()];
        // An all-solid cell caps all six faces whole: 16 squares each, a fan
        // of 2 triangles per square.
        assert_eq!(cell_caps(&cell, &solid, 0.0).unwrap().triangle_count(), 192);
        let free = VoxelGrid::around(&[0.0; 3], 1.0, 0.5).unwrap();
        assert!(cell_caps(&free, &vec![1.0; free.voxel_count()], 0.0).is_err());
    }
}
