//! Molecular surfaces as triangle meshes — the WASM face of `molrs::surface`.
//!
//! Every algorithm ends in a [`SurfaceMesh`]: marching cubes over a scalar
//! field on a [`VoxelGrid`] (the solvent family, a cube or CHGCAR grid), the
//! convex hull of sampled atom spheres, or an alpha shape over Delaunay
//! tetrahedra. On a periodic grid the void splits into pores
//! ([`label_pores`]) whose surface vertices take smooth normals, the pore
//! they bound and cleaned classes.
//!
//! Conventions at the seam:
//!
//! - Point sets are flat `Float64Array`s, `[x0, y0, z0, x1, …]` (Å).
//! - A cell is a column-major 3 × 3 `Float64Array`: elements `3c..3c + 3`
//!   are spanning vector `c`.
//! - A field over a grid is a `Float64Array` with one value per voxel,
//!   row-major with `i` outermost: `values[(i·ny + j)·nz + k]`.
//! - Every array a binding returns is a fresh copy; it outlives `free()`.
//!   Mesh coordinates come back as `Float32Array`, bound for a GPU buffer.
//! - Every refusal throws a JS `Error` carrying the molrs message.
//!
//! # Example (JavaScript)
//!
//! ```js
//! const surface = new SolventSurface("ses", 0.4, 1.4, 1.0, "tkatchenko");
//! const field = frame.simbox                       // a fully periodic box
//!   ? surface.computeOnCell(xyz, atomicNumbers, frame.simbox)
//!   : surface.compute(xyz, atomicNumbers);         // 0 = unknown species
//! const g = field.grid;
//! let mesh = marchingCubes(field.values(), g.shape, g.cell(), g.origin,
//!                          field.isovalue, g.periodic);
//! if (g.periodic) {
//!   mesh.setNormals(gradientNormals(mesh, g, field.values()));
//!   mesh = SurfaceMesh.merge(mesh, cellCaps(g, field.values(), field.isovalue));
//! }
//! mesh.positions(); mesh.normals(); mesh.indices(); // Float32/Float32/Uint32
//!
//! const hull = convexHull(ligands);                 // undefined when flat
//! hull?.triangles();                                // indices into `ligands`
//! ```

use molrs::op::F;
use ndarray::ArrayView2;
use wasm_bindgen::prelude::*;

mod grid;
mod mesh;
mod point_sets;
mod pores;
mod solvent;

pub use grid::{VoxelGrid, cell_caps, marching_cubes};
pub use mesh::SurfaceMesh;
pub use point_sets::{
    AlphaShape, ConvexHull, alpha_shape, convex_hull, hull_surface, max_delaunay_points,
    samples_per_atom,
};
pub use pores::{PoreLabels, gradient_normals, label_pores, majority_classes, vertex_pores};
pub(crate) use solvent::species_of;
pub use solvent::{SolventField, SolventSurface, atom_radii};

/// A thrown JS `Error` with `message`.
pub(crate) fn js_error(message: impl std::fmt::Display) -> JsValue {
    js_sys::Error::new(&message.to_string()).into()
}

/// The flat `[x0, y0, z0, …]` array `flat` viewed as `N × 3`, no copy.
pub(crate) fn rows<'a>(op: &str, flat: &'a [F]) -> Result<ArrayView2<'a, F>, JsValue> {
    if !flat.len().is_multiple_of(3) {
        return Err(js_error(format!(
            "{op}: {} coordinates are not xyz triples",
            flat.len()
        )));
    }
    ArrayView2::from_shape((flat.len() / 3, 3), flat).map_err(|e| js_error(format!("{op}: {e}")))
}

/// `values` as a fixed-length array, or a thrown `Error` naming `what`.
fn fixed<const N: usize, T: Copy>(op: &str, what: &str, values: &[T]) -> Result<[T; N], JsValue> {
    values.try_into().map_err(|_| {
        js_error(format!(
            "{op}: {what} needs {N} numbers, got {}",
            values.len()
        ))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use wasm_bindgen::JsCast;
    use wasm_bindgen_test::*;

    /// The message of a thrown `Error`.
    pub(super) fn message(e: JsValue) -> String {
        e.dyn_into::<js_sys::Error>()
            .expect("a thrown Error")
            .message()
            .into()
    }

    #[wasm_bindgen_test]
    fn flat_arrays_must_be_triples_and_fixed_lengths_must_match() {
        assert_eq!(rows("t", &[0.0; 6]).unwrap().nrows(), 2);
        assert!(message(rows("t", &[0.0; 4]).unwrap_err()).contains("not xyz triples"));
        assert_eq!(
            fixed::<3, f64>("t", "origin", &[1.0, 2.0, 3.0]).unwrap()[2],
            3.0
        );
        assert!(message(fixed::<9, f64>("t", "cell", &[0.0; 3]).unwrap_err()).contains("9"));
    }
}
