//! The solvent-family envelopes and the radii that size them —
//! `molrs::surface`'s `SolventSurface`, `SolventField` and `RadiusSet`.

use molrs::core::{Element, SimBox};
use molrs::op::F;
use molrs::surface::{FALLBACK_RADIUS, RadiusSet, SolventMode};
use wasm_bindgen::prelude::*;

use super::grid::VoxelGrid;
use super::{js_error, rows};
use crate::core::simbox::Box as WasmBox;

fn mode_of(op: &str, mode: &str) -> Result<SolventMode, JsValue> {
    match mode {
        "vdw" => Ok(SolventMode::Vdw),
        "sas" => Ok(SolventMode::Sas),
        "ses" => Ok(SolventMode::Ses),
        _ => Err(js_error(format!(
            "{op}: mode must be \"vdw\", \"sas\" or \"ses\", got \"{mode}\""
        ))),
    }
}

fn mode_name(mode: SolventMode) -> &'static str {
    match mode {
        SolventMode::Vdw => "vdw",
        SolventMode::Sas => "sas",
        SolventMode::Ses => "ses",
    }
}

fn radius_set_of(op: &str, set: &str) -> Result<RadiusSet, JsValue> {
    match set {
        "tkatchenko" => Ok(RadiusSet::Tkatchenko),
        "bondi" => Ok(RadiusSet::Bondi),
        _ => Err(js_error(format!(
            "{op}: radius set must be \"tkatchenko\" or \"bondi\", got \"{set}\""
        ))),
    }
}

/// Species per atom from atomic numbers: 0 is an unknown species (`None`).
pub(crate) fn species_of(op: &str, atomic_numbers: &[u8]) -> Result<Vec<Option<Element>>, JsValue> {
    atomic_numbers
        .iter()
        .map(|&z| match z {
            0 => Ok(None),
            _ => Element::by_number(z).map(Some).ok_or_else(|| {
                js_error(format!(
                    "{op}: {z} is not an atomic number (0 for unknown, 1..=118)"
                ))
            }),
        })
        .collect()
}

/// Parameters of a solvent-family surface: `compute` turns atoms into its
/// field, ready for `marchingCubes`.
#[wasm_bindgen]
#[derive(Debug, Clone, Copy)]
pub struct SolventSurface {
    inner: molrs::surface::SolventSurface,
}

#[wasm_bindgen]
impl SolventSurface {
    /// `mode` is `"vdw"` (the union of atomic spheres), `"sas"` (spheres
    /// grown by the probe) or `"ses"` (the Connolly surface); `spacing` the
    /// target voxel spacing (Å); `probeRadius` the solvent probe (Å,
    /// ignored by vdW); `radiusScale` a multiplier on the tabulated radii;
    /// `radiusSet` `"tkatchenko"` or `"bondi"`. Parameter values are
    /// checked by `compute`.
    ///
    /// @throws when `mode` or `radiusSet` is not one of the names above.
    #[wasm_bindgen(constructor)]
    pub fn new(
        mode: &str,
        spacing: F,
        probe_radius: F,
        radius_scale: F,
        radius_set: &str,
    ) -> Result<SolventSurface, JsValue> {
        let op = "SolventSurface";
        Ok(Self {
            inner: molrs::surface::SolventSurface {
                mode: mode_of(op, mode)?,
                spacing,
                probe_radius,
                radius_scale,
                radius_set: radius_set_of(op, radius_set)?,
            },
        })
    }

    /// The field of atoms at `positions` (xyz triples, Å) with optional
    /// `atomicNumbers` (one per atom; 0 is an unknown species, sized by the
    /// fallback radius; omitted, every atom is), on the atoms' padded
    /// bounding box.
    ///
    /// @throws when `positions` is not xyz triples, an atomic number is
    /// past 118, or molrs refuses the input (species count, non-finite
    /// position, non-positive spacing / scale / SAS-SES probe).
    pub fn compute(
        &self,
        positions: &[F],
        atomic_numbers: Option<Vec<u8>>,
    ) -> Result<SolventField, JsValue> {
        self.run("SolventSurface.compute", positions, atomic_numbers, None)
    }

    /// `compute` on the periodic cell of `simbox` (borrowed, not consumed),
    /// which must be periodic on every axis and orthorhombic: the surface
    /// continues through the faces and the grid wraps.
    ///
    /// @throws as `compute`, and when the box is not periodic on every axis,
    /// is triclinic, or has a non-positive edge.
    #[wasm_bindgen(js_name = computeOnCell)]
    pub fn compute_on_cell(
        &self,
        positions: &[F],
        atomic_numbers: Option<Vec<u8>>,
        simbox: &WasmBox,
    ) -> Result<SolventField, JsValue> {
        self.run(
            "SolventSurface.computeOnCell",
            positions,
            atomic_numbers,
            Some(&simbox.inner),
        )
    }
}

impl SolventSurface {
    fn run(
        &self,
        op: &str,
        positions: &[F],
        atomic_numbers: Option<Vec<u8>>,
        cell: Option<&SimBox>,
    ) -> Result<SolventField, JsValue> {
        let points = rows(op, positions)?;
        let species = atomic_numbers.map(|z| species_of(op, &z)).transpose()?;
        self.inner
            .compute(points, species.as_deref(), cell)
            .map(|inner| SolventField { inner })
            .map_err(|e| js_error(format!("{op}: {e}")))
    }
}

/// A solvent surface's scalar field, positive inside.
#[wasm_bindgen]
#[derive(Debug, Clone)]
pub struct SolventField {
    inner: molrs::surface::SolventField,
}

#[wasm_bindgen]
impl SolventField {
    /// The grid the field lives on (a copy); periodic when built on a box.
    #[wasm_bindgen(getter)]
    pub fn grid(&self) -> VoxelGrid {
        self.inner.grid.clone().into()
    }

    /// Field value per voxel (a copy), in the grid's row-major order.
    pub fn values(&self) -> Vec<F> {
        self.inner.values.clone()
    }

    /// The level to mesh at (0).
    #[wasm_bindgen(getter)]
    pub fn isovalue(&self) -> F {
        self.inner.isovalue
    }

    /// The envelope actually built, `"vdw"` | `"sas"` | `"ses"`: the
    /// requested one, or `"vdw"` when the probe was too small to resolve.
    #[wasm_bindgen(getter)]
    pub fn mode(&self) -> String {
        mode_name(self.inner.mode).to_owned()
    }

    /// For SES, the solvent-accessible field (a copy) whose `≤ 0` region is
    /// where a probe centre can sit — the field pores are labelled on;
    /// `undefined` for the other modes.
    pub fn centres(&self) -> Option<Vec<F>> {
        self.inner.centres.clone()
    }

    /// Whether any atom took the fallback radius: no atomic numbers given,
    /// or an atomic number was 0.
    #[wasm_bindgen(getter, js_name = usedFallbackRadius)]
    pub fn used_fallback_radius(&self) -> bool {
        self.inner.used_fallback_radius
    }

    /// Symbols of the species the radius set lacks (sized from Tkatchenko
    /// instead), each once in order of appearance.
    #[wasm_bindgen(js_name = missingRadii)]
    pub fn missing_radii(&self) -> Vec<String> {
        self.inner
            .missing_radii
            .iter()
            .map(|e| e.symbol().to_owned())
            .collect()
    }
}

/// The radius of each atom (Å) from `radiusSet` (`"tkatchenko"` | `"bondi"`;
/// an element Bondi lacks takes Tkatchenko's), times `scale` — the radii a
/// solvent surface sizes its atoms with, for `hullSurface`. Atomic number 0
/// is an unknown species and takes the fallback radius (1.7 Å) times
/// `scale`.
///
/// @throws when `radiusSet` is unknown, `scale` is not positive and finite,
/// or an atomic number is past 118.
#[wasm_bindgen(js_name = atomRadii)]
pub fn atom_radii(atomic_numbers: &[u8], radius_set: &str, scale: F) -> Result<Vec<F>, JsValue> {
    let op = "atomRadii";
    let set = radius_set_of(op, radius_set)?;
    if !(scale.is_finite() && scale > 0.0) {
        return Err(js_error(format!(
            "{op}: scale must be positive, got {scale}"
        )));
    }
    Ok(species_of(op, atomic_numbers)?
        .into_iter()
        .map(|e| e.map_or(FALLBACK_RADIUS, |e| set.radius(e)) * scale)
        .collect())
}

#[cfg(test)]
mod tests {
    use super::super::tests::message;
    use super::*;
    use molrs::core::Cell;
    use wasm_bindgen_test::*;

    fn vdw() -> SolventSurface {
        SolventSurface::new("vdw", 0.5, 1.4, 1.0, "tkatchenko").unwrap()
    }

    #[wasm_bindgen_test]
    fn a_solvent_field_crosses_with_its_grid_and_flags() {
        // C at the origin, unknown species 10 Å along x: grid as
        // `VoxelGrid.around` with pad 1.91 + 3·0.5 Å.
        let field = vdw()
            .compute(&[0.0, 0.0, 0.0, 10.0, 0.0, 0.0], Some(vec![6, 0]))
            .unwrap();
        let grid = field.grid();
        assert!((grid.origin()[0] + 3.41).abs() < 1e-12);
        assert_eq!(field.values().len(), grid.voxel_count());
        assert_eq!((field.isovalue(), field.mode().as_str()), (0.0, "vdw"));
        assert!(field.used_fallback_radius() && field.centres().is_none());
        assert!(field.missing_radii().is_empty());

        let known = vdw().compute(&[0.0; 3], Some(vec![6])).unwrap();
        assert!(!known.used_fallback_radius());
        let bare = vdw().compute(&[0.0; 3], None).unwrap();
        assert!(bare.used_fallback_radius());
    }

    #[wasm_bindgen_test]
    fn ses_on_a_box_names_missing_radii_and_keeps_centres() {
        // Fe has no Bondi radius; a fully periodic 10 Å cube grids the cell.
        let cube = WasmBox {
            inner: SimBox::new(Cell::Lengths([10.0; 3]), [0.0; 3], [true; 3]).unwrap(),
        };
        let field = SolventSurface::new("ses", 0.5, 1.4, 1.0, "bondi")
            .unwrap()
            .compute_on_cell(&[5.0, 5.0, 5.0], Some(vec![26]), &cube)
            .unwrap();
        assert!(field.grid().periodic());
        assert_eq!(field.grid().shape(), [20, 20, 20]);
        assert_eq!(field.mode(), "ses");
        assert_eq!(field.centres().map(|c| c.len()), Some(8000));
        assert_eq!(field.missing_radii(), ["Fe"]);
        // A probe no wider than a voxel builds vdW instead.
        let thin = SolventSurface::new("sas", 0.5, 0.5, 1.0, "bondi").unwrap();
        assert_eq!(thin.compute(&[0.0; 3], None).unwrap().mode(), "vdw");
    }

    #[wasm_bindgen_test]
    fn bad_names_species_and_parameters_throw() {
        assert!(
            message(SolventSurface::new("vdW", 0.5, 1.4, 1.0, "bondi").unwrap_err())
                .contains("mode")
        );
        assert!(SolventSurface::new("vdw", 0.5, 1.4, 1.0, "uff").is_err());
        assert!(message(vdw().compute(&[0.0; 3], Some(vec![119])).unwrap_err()).contains("119"));
        // One species for two atoms: molrs's own refusal, passed through.
        let mismatch = vdw().compute(&[0.0; 6], Some(vec![6])).unwrap_err();
        assert!(message(mismatch).contains("1 species for 2 positions"));
        let zero = SolventSurface::new("vdw", 0.0, 1.4, 1.0, "bondi").unwrap();
        assert!(zero.compute(&[0.0; 3], None).is_err());
    }

    #[wasm_bindgen_test]
    fn atom_radii_size_known_and_unknown_species() {
        assert_eq!(atom_radii(&[6, 0], "tkatchenko", 1.0).unwrap(), [1.91, 1.7]);
        // Bondi C 1.7, Fe falls back to Tkatchenko 2.436; halved.
        assert_eq!(atom_radii(&[6, 26], "bondi", 0.5).unwrap(), [0.85, 1.218]);
        assert!(atom_radii(&[6], "bondi", 0.0).is_err());
        assert!(atom_radii(&[200], "bondi", 1.0).is_err());
    }
}
