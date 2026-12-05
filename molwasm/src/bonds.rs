//! Bonds from geometry — the WASM face of `molrs::perceive::BondPerception`.
//!
//! Species come from `atoms.atomic_number` (call `fillAtomicNumbers(frame)`
//! on a frame that spells symbols); positions from `x` / `y` / `z`; the box,
//! when the frame has one, makes the search periodic. In a cell too thin for
//! the minimum image a pair can bond through two images; each bond then
//! names the image it reaches (`images()`).
//!
//! # Example (JavaScript)
//!
//! ```js
//! const bonds = BondPerception.covalent(1.2).perceive(frame);
//! bonds.i(); bonds.j();                 // Uint32Array endpoints
//! bonds.images();                       // Int32Array xyz triples, or undefined
//! const tio = BondPerception.pairWindows(["Ti"], ["O"], [1.8], [2.1]);
//! const bonded = tio.bondFrame(frame, true, undefined, true); // a new Frame
//! ```

use molrs::core::Element;
use molrs::perceive::{BondRule, FrameBonding, IMAGE_KEYS, PairWindow};
use wasm_bindgen::prelude::*;

use crate::core::frame::Frame;

fn js(e: impl std::fmt::Display) -> JsValue {
    JsValue::from_str(&e.to_string())
}

/// A rule for which atom pairs are bonded, and the search that applies it.
#[wasm_bindgen]
#[derive(Debug, Clone)]
pub struct BondPerception {
    inner: molrs::perceive::BondPerception,
}

#[wasm_bindgen]
impl BondPerception {
    /// Every pair within `cutoff` Å.
    pub fn distance(cutoff: f64) -> BondPerception {
        Self::from_rule(BondRule::Distance { cutoff })
    }

    /// Every pair within `tolerance × (r_i + r_j)`, covalent radii.
    pub fn covalent(tolerance: f64) -> BondPerception {
        Self::from_rule(BondRule::Covalent { tolerance })
    }

    /// Element-pair windows: window `k` bonds species `a[k]` and `b[k]`
    /// (symbols, either order) at a distance in `[min[k], max[k]]` Å.
    ///
    /// @throws when the lists differ in length or a symbol is no element.
    #[wasm_bindgen(js_name = pairWindows)]
    pub fn pair_windows(
        a: Vec<String>,
        b: Vec<String>,
        min: &[f64],
        max: &[f64],
    ) -> Result<BondPerception, JsValue> {
        let windows = pair_windows("pairWindows", &a, &b, min, max)?;
        Ok(Self::from_rule(BondRule::Pairs(windows)))
    }

    /// Pairs closer than this (Å) are never bonded by the distance and
    /// covalent rules. Default 0.4.
    #[wasm_bindgen(getter, js_name = minDistance)]
    pub fn min_distance(&self) -> f64 {
        self.inner.min_distance
    }

    #[wasm_bindgen(setter, js_name = minDistance)]
    pub fn set_min_distance(&mut self, value: f64) {
        self.inner.min_distance = value;
    }

    /// The bonds among `frame`'s atoms.
    ///
    /// @throws when the frame has no coordinates, the rule needs species and
    /// the frame has no valid `atomic_number`, or a length is not positive.
    pub fn perceive(&self, frame: &Frame) -> Result<PerceivedBonds, JsValue> {
        frame.with_frame(|f| {
            self.inner
                .perceive_frame(f)
                .map(|inner| PerceivedBonds { inner })
                .map_err(js)
        })
    }

    /// `frame` with its `bonds` block replaced by the bonds among its atoms
    /// (`atomi`/`atomj` frame rows, plus the [`bondImageKeys`] columns when
    /// a bond goes through an image the minimum image misses); every other
    /// block, the metadata and the box are kept, and a frame without any
    /// bond has no `bonds` block.
    ///
    /// `skipOriginSentinels` leaves out atoms parked at the origin when more
    /// than one sits there (unplaced molecules of a packer). An atom with
    /// atomic number 0 bonds as `unknownSpecies` (a symbol), or takes no
    /// part when it is `undefined`. `useCell` searches through the box along
    /// its periodic axes; unwrapped `xu`/`yu`/`zu` positions are always
    /// searched with free boundaries.
    ///
    /// @throws when the frame has no atoms or coordinates, the rule needs
    /// species and `atomic_number` is missing or invalid, or
    /// `unknownSpecies` is no element.
    #[wasm_bindgen(js_name = bondFrame)]
    pub fn bond_frame(
        &self,
        frame: &Frame,
        skip_origin_sentinels: bool,
        unknown_species: Option<String>,
        use_cell: bool,
    ) -> Result<Frame, JsValue> {
        let unknown_species = unknown_species
            .map(|s| {
                Element::by_symbol(&s).ok_or_else(|| js(format!("bondFrame: '{s}' is no element")))
            })
            .transpose()?;
        let how = FrameBonding {
            skip_origin_sentinels,
            unknown_species,
            use_cell,
        };
        let bonded = frame.with_frame(|f| {
            self.inner
                .bond_frame(f, &how)
                .map_err(|e| js(format!("bondFrame: {e}")))
        })?;
        Frame::from_rs(bonded)
    }
}

/// The bonds-block columns `bondFrame` writes the lattice image of `atomj`
/// into: the bond runs from `r_i` to `r_j + H·image`.
#[wasm_bindgen(js_name = bondImageKeys)]
pub fn bond_image_keys() -> Vec<String> {
    IMAGE_KEYS.iter().map(|k| k.to_string()).collect()
}

/// Windows `k` from symbols `a[k]`, `b[k]` and range `[min[k], max[k]]`.
pub(crate) fn pair_windows(
    op: &str,
    a: &[String],
    b: &[String],
    min: &[f64],
    max: &[f64],
) -> Result<Vec<PairWindow>, JsValue> {
    if [b.len(), min.len(), max.len()] != [a.len(); 3] {
        return Err(js(format!("{op}: a, b, min and max differ in length")));
    }
    let element =
        |s: &str| Element::by_symbol(s).ok_or_else(|| js(format!("{op}: '{s}' is no element")));
    (0..a.len())
        .map(|k| {
            Ok(PairWindow {
                a: element(&a[k])?,
                b: element(&b[k])?,
                min: min[k],
                max: max[k],
            })
        })
        .collect()
}

impl BondPerception {
    fn from_rule(rule: BondRule) -> Self {
        Self {
            inner: molrs::perceive::BondPerception::new(rule),
        }
    }
}

/// Perceived bonds, sorted by `(i, j, image)`.
#[wasm_bindgen]
#[derive(Debug, Clone)]
pub struct PerceivedBonds {
    inner: molrs::perceive::PerceivedBonds,
}

#[wasm_bindgen]
impl PerceivedBonds {
    /// Number of bonds.
    #[wasm_bindgen(getter)]
    pub fn count(&self) -> usize {
        self.inner.i.len()
    }

    /// First atom row of each bond.
    pub fn i(&self) -> Vec<u32> {
        self.inner.i.iter().map(|&v| v as u32).collect()
    }

    /// Second atom row of each bond.
    pub fn j(&self) -> Vec<u32> {
        self.inner.j.iter().map(|&v| v as u32).collect()
    }

    /// The lattice image of `j` each bond reaches, xyz triples, when the
    /// cell was too thin for the minimum image; `undefined` otherwise.
    pub fn images(&self) -> Option<Vec<i32>> {
        self.inner
            .image
            .as_ref()
            .map(|images| images.iter().flatten().copied().collect())
    }
}

/// VESTA boundary mode 2: the cluster `frame` (positions, `atomic_number`,
/// and the cell of its box) with the lattice images of its centres'
/// partners that it lacks appended as atom rows; each copy repeats every
/// column of its source row at its new position. Window `k` is directed:
/// an atom of species `a[k]` gains each image of an atom of species `b[k]`
/// at a distance in `[min[k], max[k]]` Å. Atoms with atomic number 0 take
/// no part; a frame without a box comes back unchanged.
///
/// @throws when the frame has no positions or valid `atomic_number`, the
/// lists differ in length, or a symbol is no element.
#[wasm_bindgen(js_name = withBoundaryPartners)]
pub fn with_boundary_partners(
    frame: &Frame,
    a: Vec<String>,
    b: Vec<String>,
    min: &[f64],
    max: &[f64],
) -> Result<Frame, JsValue> {
    let windows = pair_windows("withBoundaryPartners", &a, &b, min, max)?;
    let grown = frame.with_frame(|f| {
        molrs::perceive::with_boundary_partners(f, &windows)
            .map_err(|e| js(format!("withBoundaryPartners: {e}")))
    })?;
    Frame::from_rs(grown)
}

#[cfg(test)]
mod tests {
    use super::*;
    use molrs::core::{Block, Cell, SimBox};
    use ndarray::Array1;
    use wasm_bindgen_test::*;

    fn frame(x: Vec<f64>, z: Vec<u64>, simbox: Option<SimBox>) -> Frame {
        let n = x.len();
        let mut atoms = Block::new();
        atoms
            .insert("x", Array1::from_vec(x).into_dyn(), None)
            .unwrap();
        atoms
            .insert("y", Array1::from_vec(vec![1.95; n]).into_dyn(), None)
            .unwrap();
        atoms
            .insert("z", Array1::from_vec(vec![1.95; n]).into_dyn(), None)
            .unwrap();
        atoms
            .insert("atomic_number", Array1::from_vec(z).into_dyn(), None)
            .unwrap();
        let mut rs = molrs::core::Frame::new();
        rs.insert("atoms", atoms);
        rs.simbox = simbox;
        Frame::from_rs(rs).unwrap()
    }

    #[wasm_bindgen_test]
    fn covalent_bonds_come_back_as_endpoint_arrays() {
        let bonds = BondPerception::covalent(1.2)
            .perceive(&frame(vec![0.0, 1.54, 3.54], vec![6, 6, 6], None))
            .unwrap();
        assert_eq!((bonds.count(), bonds.i(), bonds.j()), (1, vec![0], vec![1]));
        assert_eq!(bonds.images(), None);
    }

    #[wasm_bindgen_test]
    fn pair_windows_in_a_thin_cell_name_each_image() {
        // Ti at 1.95 Å and O at 0 along x in a 3.9 Å cubic cell.
        let bx = SimBox::new(Cell::Lengths([3.9; 3]), [0.0; 3], [true; 3]).unwrap();
        let rule =
            BondPerception::pair_windows(vec!["Ti".into()], vec!["O".into()], &[0.0], &[2.0])
                .unwrap();
        let bonds = rule
            .perceive(&frame(vec![1.95, 0.0], vec![22, 8], Some(bx)))
            .unwrap();
        assert_eq!(bonds.count(), 2);
        assert_eq!(bonds.images(), Some(vec![0, 0, 0, 1, 0, 0]));
    }

    fn column(frame: &Frame, block: &str, key: &str) -> Option<Vec<f64>> {
        frame
            .with_frame(|f| {
                let Some(c) = f.get(block).and_then(|b| b.get(key)) else {
                    return Ok(None);
                };
                let floats = c.get::<f64>().map(|a| a.iter().copied().collect());
                let uints = || {
                    c.get::<u64>()
                        .map(|a| a.iter().map(|&v| v as f64).collect())
                };
                let ints = || {
                    c.get::<i32>()
                        .map(|a| a.iter().map(|&v| f64::from(v)).collect())
                };
                Ok(floats.or_else(uints).or_else(ints))
            })
            .unwrap()
    }

    #[wasm_bindgen_test]
    fn a_cluster_centre_gains_the_partner_across_its_boundary_as_a_row() {
        // Ti at x = 1.95 and O at x = 0 in a 3.9 Å cell, free on every axis:
        // the O image at x = 3.9 is the Ti's missing partner, appended as
        // row 2.
        let bx = SimBox::new(Cell::Lengths([3.9; 3]), [0.0; 3], [false; 3]).unwrap();
        let cluster = frame(vec![1.95, 0.0], vec![22, 8], Some(bx));
        let grown = with_boundary_partners(
            &cluster,
            vec!["Ti".into()],
            vec!["O".into()],
            &[0.0],
            &[2.0],
        )
        .unwrap();
        let x = column(&grown, "atoms", "x").unwrap();
        let expected = [1.95, 0.0, 3.9];
        assert_eq!(x.len(), 3);
        assert!(x.iter().zip(expected).all(|(a, b)| (a - b).abs() < 1e-9));
        assert_eq!(
            column(&grown, "atoms", "atomic_number"),
            Some(vec![22.0, 8.0, 8.0])
        );
    }

    #[wasm_bindgen_test]
    fn bond_frame_writes_the_bonds_block_and_its_images() {
        // As above but periodic: the Ti bonds the O and the O's image.
        let bx = SimBox::new(Cell::Lengths([3.9; 3]), [0.0; 3], [true; 3]).unwrap();
        let rule =
            BondPerception::pair_windows(vec!["Ti".into()], vec!["O".into()], &[0.0], &[2.0])
                .unwrap();
        let input = frame(vec![1.95, 0.0], vec![22, 8], Some(bx));
        let bonded = rule.bond_frame(&input, false, None, true).unwrap();
        assert_eq!(column(&bonded, "bonds", "atomi"), Some(vec![0.0, 0.0]));
        assert_eq!(column(&bonded, "bonds", "atomj"), Some(vec![1.0, 1.0]));
        let keys = bond_image_keys();
        assert_eq!(keys, ["image_a", "image_b", "image_c"]);
        assert_eq!(column(&bonded, "bonds", &keys[0]), Some(vec![0.0, 1.0]));
        // Without the cell the pair is 1.95 Å apart once.
        let free = rule.bond_frame(&input, false, None, false).unwrap();
        assert_eq!(column(&free, "bonds", "atomi"), Some(vec![0.0]));
    }

    #[wasm_bindgen_test]
    fn bond_frame_bonds_unknown_atoms_as_the_named_species() {
        let input = frame(vec![0.0, 1.54], vec![6, 0], None);
        let rule = BondPerception::covalent(1.2);
        let left_out = rule.bond_frame(&input, false, None, true).unwrap();
        assert_eq!(column(&left_out, "bonds", "atomi"), None);
        let as_carbon = rule
            .bond_frame(&input, false, Some("C".into()), true)
            .unwrap();
        assert_eq!(column(&as_carbon, "bonds", "atomj"), Some(vec![1.0]));
        assert!(
            rule.bond_frame(&input, false, Some("Xx".into()), true)
                .is_err()
        );
    }

    #[wasm_bindgen_test]
    fn an_unknown_symbol_is_refused() {
        assert!(
            BondPerception::pair_windows(vec!["Xx".into()], vec!["O".into()], &[0.0], &[2.0])
                .is_err()
        );
    }
}
