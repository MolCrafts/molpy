//! Coordination polyhedra — the WASM face of
//! `molrs::perceive::coordination_polyhedra`.
//!
//! The caller picks the coordinates and the cell: positions are a flat
//! `Float64Array` of xyz triples (Å), species one atomic number per atom
//! (0 is an unknown species and matches no window). `coordinationPolyhedra`
//! searches free space; `coordinationPolyhedraInCell` searches through the
//! periodic axes of a `Box` (borrowed, not consumed). Window `k` is
//! directed: an atom of species `a[k]` is a centre, each atom of species
//! `b[k]` within `[min[k], max[k]]` Å one of its ligands.
//!
//! # Example (JavaScript)
//!
//! ```js
//! const polyhedra = coordinationPolyhedraInCell(
//!   xyz, atomicNumbers, ["Ti"], ["O"], [0], [2.3], atomCount, frame.simbox);
//! for (let k = 0; k < polyhedra.count; k++) {
//!   polyhedra.center(k);      // atom row of the centre
//!   polyhedra.vertices(k);    // Float64Array xyz, unwrapped around the centre
//!   polyhedra.triangles(k);   // Uint32Array index triples into the vertices
//!   polyhedra.edges(k);       // Uint32Array index pairs (outline)
//! }
//! polyhedra.free();
//! ```

use molrs::core::SimBox;
use molrs::op::F;
use molrs::perceive::Polyhedron;
use wasm_bindgen::prelude::*;

use crate::bonds::pair_windows;
use crate::core::simbox::Box as WasmBox;
use crate::surface::{js_error, rows, species_of};

/// Coordination polyhedra, sorted by centre row. Every array an accessor
/// returns is a fresh copy.
#[wasm_bindgen]
#[derive(Debug, Clone)]
pub struct CoordinationPolyhedra {
    inner: Vec<Polyhedron>,
}

#[wasm_bindgen]
impl CoordinationPolyhedra {
    /// Number of polyhedra.
    #[wasm_bindgen(getter)]
    pub fn count(&self) -> usize {
        self.inner.len()
    }

    /// Atom row of polyhedron `k`'s centre.
    ///
    /// @throws when `k` is not below `count`.
    pub fn center(&self, k: usize) -> Result<u32, JsValue> {
        Ok(self.get("center", k)?.center as u32)
    }

    /// Polyhedron `k`'s vertices, xyz triples (Å), unwrapped around its
    /// centre.
    ///
    /// @throws when `k` is not below `count`.
    pub fn vertices(&self, k: usize) -> Result<Vec<f64>, JsValue> {
        Ok(self.get("vertices", k)?.vertices.as_flattened().to_vec())
    }

    /// Polyhedron `k`'s faces, index triples into its vertices.
    ///
    /// @throws when `k` is not below `count`.
    pub fn triangles(&self, k: usize) -> Result<Vec<u32>, JsValue> {
        Ok(self.get("triangles", k)?.triangles.as_flattened().to_vec())
    }

    /// Polyhedron `k`'s outline edges, index pairs into its vertices.
    ///
    /// @throws when `k` is not below `count`.
    pub fn edges(&self, k: usize) -> Result<Vec<u32>, JsValue> {
        Ok(self.get("edges", k)?.edges.as_flattened().to_vec())
    }
}

impl CoordinationPolyhedra {
    fn get(&self, op: &str, k: usize) -> Result<&Polyhedron, JsValue> {
        self.inner.get(k).ok_or_else(|| {
            js_error(format!(
                "CoordinationPolyhedra.{op}: index {k} out of range for {} polyhedra",
                self.inner.len()
            ))
        })
    }
}

/// The coordination polyhedra of atoms at `xyz` (xyz triples, Å) with
/// species `atomicNumbers` (0 = unknown), searched in free space. Only rows
/// below `centreRows` may be centres; later rows serve only as ligands.
///
/// @throws when `xyz` is not xyz triples or holds a non-finite coordinate,
/// `atomicNumbers` is not one per atom or holds a number past 118, the
/// window lists differ in length, a symbol is no element, or a window's
/// `max` is not positive or its `min` lies outside `[0, max]`.
#[wasm_bindgen(js_name = coordinationPolyhedra)]
pub fn coordination_polyhedra(
    xyz: &[F],
    atomic_numbers: &[u8],
    a: Vec<String>,
    b: Vec<String>,
    min: &[F],
    max: &[F],
    centre_rows: usize,
) -> Result<CoordinationPolyhedra, JsValue> {
    let op = "coordinationPolyhedra";
    run(op, xyz, atomic_numbers, &a, &b, min, max, centre_rows, None)
}

/// `coordinationPolyhedra` through the periodic axes of `simbox`: ligands
/// are placed around their centre by the minimum image, or through every
/// lattice image when the cell is too thin for one.
///
/// @throws as `coordinationPolyhedra`, and when the cell cannot be searched.
#[wasm_bindgen(js_name = coordinationPolyhedraInCell)]
#[allow(clippy::too_many_arguments)]
pub fn coordination_polyhedra_in_cell(
    xyz: &[F],
    atomic_numbers: &[u8],
    a: Vec<String>,
    b: Vec<String>,
    min: &[F],
    max: &[F],
    centre_rows: usize,
    simbox: &WasmBox,
) -> Result<CoordinationPolyhedra, JsValue> {
    let op = "coordinationPolyhedraInCell";
    let cell = Some(&simbox.inner);
    run(op, xyz, atomic_numbers, &a, &b, min, max, centre_rows, cell)
}

#[allow(clippy::too_many_arguments)]
fn run(
    op: &str,
    xyz: &[F],
    atomic_numbers: &[u8],
    a: &[String],
    b: &[String],
    min: &[F],
    max: &[F],
    centre_rows: usize,
    cell: Option<&SimBox>,
) -> Result<CoordinationPolyhedra, JsValue> {
    let positions = rows(op, xyz)?;
    let species = species_of(op, atomic_numbers)?;
    let windows = pair_windows(op, a, b, min, max)?;
    molrs::perceive::coordination_polyhedra(positions, &species, cell, &windows, centre_rows)
        .map(|inner| CoordinationPolyhedra { inner })
        .map_err(|e| js_error(format!("{op}: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use molrs::core::Cell;
    use wasm_bindgen_test::*;

    /// Cubic SrTiO₃ (a = 3.9 Å): Sr, Ti, three O.
    const PEROVSKITE: [F; 15] = [
        0.0, 0.0, 0.0, 1.95, 1.95, 1.95, 1.95, 1.95, 0.0, 1.95, 0.0, 1.95, 0.0, 1.95, 1.95,
    ];
    const SPECIES: [u8; 5] = [38, 22, 8, 8, 8];

    fn ti_o(xyz: &[F], z: &[u8], cell: Option<&WasmBox>) -> Result<CoordinationPolyhedra, JsValue> {
        let (a, b) = (vec!["ti".to_string()], vec!["O".to_string()]);
        match cell {
            Some(bx) => coordination_polyhedra_in_cell(xyz, z, a, b, &[0.0], &[2.3], 5, bx),
            None => coordination_polyhedra(xyz, z, a, b, &[0.0], &[2.3], 5),
        }
    }

    fn cubic(edge: F) -> WasmBox {
        WasmBox {
            inner: SimBox::new(Cell::Lengths([edge; 3]), [0.0; 3], [true; 3]).unwrap(),
        }
    }

    #[wasm_bindgen_test]
    fn a_thin_cell_gives_the_ti_a_whole_octahedron() {
        let polyhedra = ti_o(&PEROVSKITE, &SPECIES, Some(&cubic(3.9))).unwrap();
        assert_eq!(polyhedra.count(), 1);
        assert_eq!(polyhedra.center(0).unwrap(), 1);
        let vertices = polyhedra.vertices(0).unwrap();
        assert_eq!(vertices.len(), 6 * 3);
        for v in vertices.chunks(3) {
            let d: F = v.iter().map(|x| (x - 1.95).powi(2)).sum::<F>().sqrt();
            assert!((d - 1.95).abs() < 1e-9);
        }
        assert_eq!(polyhedra.triangles(0).unwrap().len(), 8 * 3);
        assert_eq!(polyhedra.edges(0).unwrap().len(), 12 * 2);
    }

    #[wasm_bindgen_test]
    fn free_space_finds_only_the_ligands_in_reach() {
        // Without the cell the Ti reaches each O once: a flat triangle.
        let polyhedra = ti_o(&PEROVSKITE, &SPECIES, None).unwrap();
        assert_eq!(polyhedra.count(), 1);
        assert_eq!(polyhedra.vertices(0).unwrap().len(), 3 * 3);
        let mut face = polyhedra.triangles(0).unwrap();
        face.sort_unstable();
        assert_eq!(face, [0, 1, 2]);
        assert_eq!(polyhedra.edges(0).unwrap().len(), 3 * 2);
        // An unknown species (0) is no ligand: two O are too few.
        let unknown = [38, 22, 8, 8, 0];
        assert_eq!(ti_o(&PEROVSKITE, &unknown, None).unwrap().count(), 0);
    }

    #[wasm_bindgen_test]
    fn bad_inputs_and_indices_throw() {
        assert!(ti_o(&PEROVSKITE[..14], &SPECIES, None).is_err());
        assert!(ti_o(&PEROVSKITE, &SPECIES[..4], None).is_err());
        assert!(ti_o(&PEROVSKITE, &[38, 22, 8, 8, 200], None).is_err());
        let unknown_symbol = coordination_polyhedra(
            &PEROVSKITE,
            &SPECIES,
            vec!["Xx".into()],
            vec!["O".into()],
            &[0.0],
            &[2.3],
            5,
        );
        assert!(unknown_symbol.is_err());
        let ragged = coordination_polyhedra(
            &PEROVSKITE,
            &SPECIES,
            vec!["Ti".into()],
            vec!["O".into()],
            &[0.0, 1.0],
            &[2.3],
            5,
        );
        assert!(ragged.is_err());
        let polyhedra = ti_o(&PEROVSKITE, &SPECIES, None).unwrap();
        assert!(polyhedra.center(1).is_err());
        assert!(polyhedra.vertices(1).is_err());
        assert!(polyhedra.triangles(1).is_err());
        assert!(polyhedra.edges(1).is_err());
    }
}
