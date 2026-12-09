//! Pores of a field on a periodic cell and the per-vertex quantities of the
//! surface bounding them — `molrs::surface`'s `label_pores`,
//! `gradient_normals`, `vertex_pores` and `majority_classes`.

use molrs::op::F;
use wasm_bindgen::prelude::*;

use super::grid::VoxelGrid;
use super::js_error;
use super::mesh::SurfaceMesh;

/// Voxels per axis `vertexPores` searches around a vertex's probe centre
/// when the caller names none: the window molvis's own lookup used.
const DEFAULT_SEARCH: u32 = 2;

/// The void of a field split into pores, largest first.
#[wasm_bindgen]
#[derive(Debug, Clone)]
pub struct PoreLabels {
    inner: molrs::surface::PoreLabels,
}

#[wasm_bindgen]
impl PoreLabels {
    /// Pore index per voxel (a copy), −1 for solid.
    pub fn labels(&self) -> Vec<i32> {
        self.inner.labels.clone()
    }

    /// Void voxels over all voxels.
    #[wasm_bindgen(getter, js_name = voidFraction)]
    pub fn void_fraction(&self) -> F {
        self.inner.void_fraction
    }

    /// Number of pores.
    #[wasm_bindgen(getter)]
    pub fn count(&self) -> usize {
        self.inner.pores.len()
    }

    /// Voxel count per pore, by decreasing count.
    pub fn voxels(&self) -> Vec<u32> {
        self.inner.pores.iter().map(|p| p.voxels as u32).collect()
    }

    /// Volume per pore (Å³).
    pub fn volumes(&self) -> Vec<F> {
        self.inner.pores.iter().map(|p| p.volume).collect()
    }

    /// Spanning dimension per pore: 0 closed cavity, 1 channel, 2 sheet,
    /// 3 network through the cell.
    pub fn dimensions(&self) -> Vec<u8> {
        self.inner.pores.iter().map(|p| p.dimension as u8).collect()
    }
}

/// Label the void of `values` (`value <= isovalue`) on the periodic `grid`
/// into face-connected pores, joined across the cell faces.
///
/// @throws when `grid` is not periodic or `values` does not fill it.
#[wasm_bindgen(js_name = labelPores)]
pub fn label_pores(grid: &VoxelGrid, values: &[F], isovalue: F) -> Result<PoreLabels, JsValue> {
    molrs::surface::label_pores(&grid.inner, values, isovalue)
        .map(|inner| PoreLabels { inner })
        .map_err(|e| js_error(format!("labelPores: {e}")))
}

/// Smooth vertex normals of `mesh` from the gradient of `values` on the
/// periodic `grid`, pointed the way the mesh's flat normals point; xyz
/// triples, ready for `mesh.setNormals`. The vertices do not move.
///
/// @throws when `grid` is not periodic or `values` does not fill it.
#[wasm_bindgen(js_name = gradientNormals)]
pub fn gradient_normals(
    mesh: &SurfaceMesh,
    grid: &VoxelGrid,
    values: &[F],
) -> Result<Vec<f32>, JsValue> {
    molrs::surface::gradient_normals(&mesh.inner, &grid.inner, values)
        .map(|normals| normals.iter().flatten().map(|&x| x as f32).collect())
        .map_err(|e| js_error(format!("gradientNormals: {e}")))
}

/// The pore each vertex of a void surface bounds: the label (from
/// `labels`, one per voxel, −1 outside the probe-centre region) found
/// `reach` Å (the probe radius) in from the vertex along the gradient of
/// `voidField` (positive in the void), taking the nearest labelled voxel
/// within `search` voxels per axis (default 2, the window molvis used); −1
/// when none is in reach.
///
/// @throws when `grid` is not periodic, `voidField` or `labels` does not
/// fill it, or `reach` is not finite.
#[wasm_bindgen(js_name = vertexPores)]
pub fn vertex_pores(
    mesh: &SurfaceMesh,
    grid: &VoxelGrid,
    void_field: &[F],
    labels: &[i32],
    reach: F,
    search: Option<u32>,
) -> Result<Vec<i32>, JsValue> {
    let search = search.unwrap_or(DEFAULT_SEARCH) as usize;
    molrs::surface::vertex_pores(&mesh.inner, &grid.inner, void_field, labels, reach, search)
        .map_err(|e| js_error(format!("vertexPores: {e}")))
}

/// Per-vertex classes of `mesh` cleaned by a majority vote over `radius` Å.
/// `raw` holds 0, 1, or −1 for unknown (no vote, takes the majority); a
/// vertex with no known neighbour is class 1, ties keep the vertex's own.
/// Ready for `mesh.setClasses`.
///
/// @throws when `radius` is not positive and finite, `raw` is not one per
/// vertex, or a class is not −1, 0 or 1.
#[wasm_bindgen(js_name = majorityClasses)]
pub fn majority_classes(mesh: &SurfaceMesh, raw: &[i8], radius: F) -> Result<Vec<u8>, JsValue> {
    molrs::surface::majority_classes(&mesh.inner, raw, radius)
        .map_err(|e| js_error(format!("majorityClasses: {e}")))
}

#[cfg(test)]
mod tests {
    use super::super::tests::message;
    use super::*;
    use wasm_bindgen_test::*;

    /// A 4³ unit cell solid everywhere but the row `j = k = 1`, which runs
    /// out through +x and back in through −x: one channel of 4 voxels.
    fn channel() -> (VoxelGrid, Vec<F>) {
        let grid = VoxelGrid::on_cell(&[0.0; 3], &[4.0; 3], 1.0).unwrap();
        let mut values = vec![1.0; grid.voxel_count()];
        for i in 0..4 {
            values[grid.inner.index(i, 1, 1)] = -1.0;
        }
        (grid, values)
    }

    fn point(p: [F; 3]) -> SurfaceMesh {
        molrs::surface::SurfaceMesh {
            positions: vec![p],
            normals: vec![[0.0, 0.0, 1.0]],
            ..Default::default()
        }
        .into()
    }

    #[wasm_bindgen_test]
    fn pore_labels_cross_with_their_pores() {
        let (grid, values) = channel();
        let pores = label_pores(&grid, &values, 0.0).unwrap();
        assert_eq!(pores.count(), 1);
        assert_eq!(
            (pores.voxels(), pores.volumes(), pores.dimensions()),
            (vec![4], vec![4.0], vec![1])
        );
        assert_eq!(pores.void_fraction(), 4.0 / 64.0);
        let labels = pores.labels();
        assert_eq!((labels[grid.inner.index(2, 1, 1)], labels[0]), (0, -1));
        let free = VoxelGrid::around(&[0.0; 3], 1.0, 0.5).unwrap();
        let refused = label_pores(&free, &vec![0.0; free.voxel_count()], 0.0).unwrap_err();
        assert!(message(refused).contains("labelPores"));
    }

    #[wasm_bindgen_test]
    fn vertex_quantities_cross_per_vertex() {
        let (grid, values) = channel();
        let labels = label_pores(&grid, &values, 0.0).unwrap().labels();
        // A vertex on the channel voxel (2, 1, 1): its own pore, at any
        // reach the flat void field leaves pointing nowhere.
        let flat = vec![0.0; grid.voxel_count()];
        let on = point([2.0, 1.0, 1.0]);
        assert_eq!(
            vertex_pores(&on, &grid, &flat, &labels, 1.0, None).unwrap(),
            [0]
        );
        // Three voxels off with no search window: nothing labelled in reach.
        let far = point([2.0, 1.0, 3.0]);
        assert_eq!(
            vertex_pores(&far, &grid, &flat, &labels, 0.0, Some(0)).unwrap(),
            [-1]
        );
        assert!(vertex_pores(&on, &grid, &flat, &labels[1..], 1.0, None).is_err());

        // A vanishing gradient keeps the flat normal.
        assert_eq!(
            gradient_normals(&on, &grid, &flat).unwrap(),
            [0.0, 0.0, 1.0]
        );
        assert!(gradient_normals(&on, &grid, &flat[1..]).is_err());

        assert_eq!(majority_classes(&on, &[-1], 1.0).unwrap(), [1]);
        assert!(message(majority_classes(&on, &[2], 1.0).unwrap_err()).contains("-1, 0 or 1"));
    }
}
