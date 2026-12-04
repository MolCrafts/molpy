//! Space-group symmetry: affine operators on fractional coordinates.
//!
//! A crystal structure is usually published as an *asymmetric unit* plus a
//! space group; the unit cell is recovered by applying every operator to each
//! site. [`SpaceGroup`] holds the operators — from an explicit list of
//! Jones-faithful triplets (`"-y+1/2, x, z+1/4"`, the form CIFs use), from
//! what a frame's metadata states ([`SpaceGroup::from_frame`]), or closed from a
//! handful of generators — and expands a fractional site into its symmetry
//! images, de-duplicated under the periodic boundary.
//!
//! Operators compose in floating point, so a translation such as
//! `1/3 + 2/3` comes out as `0.9999999999999999`; every translation is
//! wrapped into `[0, 1)` with a tolerance ([`WRAP_TOL`]), and operators are
//! compared on keys rounded to [`KEY_DECIMALS`] places.

use std::collections::HashSet;

use crate::core::periodic::cell_atoms;
use crate::core::{Frame, MetaValue, SimBox, keys};
use crate::op::F;

mod hall;
mod lookup;
mod table;

/// A wrapped coordinate this close below 1 is the lattice translation 0.
pub const WRAP_TOL: F = 1e-9;
/// Decimal places an operator is rounded to when two are compared.
pub const KEY_DECIMALS: i32 = 6;
/// The largest group [`SpaceGroup::from_generators`] closes before it gives
/// up on a set that is not crystallographic.
pub const MAX_ORDER: usize = 1536;

/// One affine operator: `x' = R x + t` on fractional coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SymOp {
    rotation: [[F; 3]; 3],
    translation: [F; 3],
}

impl SymOp {
    /// The identity.
    pub const IDENTITY: Self = Self {
        rotation: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        translation: [0.0; 3],
    };

    /// Parse a Jones-faithful triplet (`"x,y,z"`, `"-y+1/2, x+1/2, z"`).
    ///
    /// # Errors
    ///
    /// A triplet without exactly three components, an empty component, or a
    /// term that is neither a coordinate (`x`, `-2y`, `1/2z`) nor a number
    /// (`1/4`, `0.5`), named.
    pub fn parse(triplet: &str) -> Result<Self, String> {
        let comps: Vec<&str> = triplet.split(',').collect();
        let [a, b, c] = comps.as_slice() else {
            return Err(format!(
                "expected 3 components, got {}: {triplet:?}",
                comps.len()
            ));
        };
        let mut rotation = [[0.0; 3]; 3];
        let mut translation = [0.0; 3];
        for (axis, comp) in [a, b, c].into_iter().enumerate() {
            let (row, t) =
                parse_component(comp).map_err(|e| format!("{e} in triplet {triplet:?}"))?;
            rotation[axis] = row;
            translation[axis] = t;
        }
        Ok(Self::new(rotation, translation))
    }

    /// The rotation / reflection, row-major.
    pub fn rotation(&self) -> [[F; 3]; 3] {
        self.rotation
    }

    /// The translation, each component in `[0, 1)` (every constructor
    /// wraps it).
    pub fn translation(&self) -> [F; 3] {
        self.translation
    }

    /// The operator `(rotation, translation)`, its translation wrapped into
    /// `[0, 1)` at [`WRAP_TOL`]: every operator this module makes — parsed,
    /// composed or read from a Hall symbol — is built here.
    fn new(rotation: [[F; 3]; 3], translation: [F; 3]) -> Self {
        Self {
            rotation,
            translation: translation.map(|v| wrap(v, WRAP_TOL)),
        }
    }

    /// `self` applied after `first`: `R = R₂R₁`, `t = R₂t₁ + t₂` wrapped.
    fn after(&self, first: &SymOp) -> SymOp {
        let rotation = std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                (0..3)
                    .map(|k| self.rotation[i][k] * first.rotation[k][j])
                    .sum()
            })
        });
        let translation: [F; 3] = std::array::from_fn(|i| {
            (0..3)
                .map(|k| self.rotation[i][k] * first.translation[k])
                .sum::<F>()
                + self.translation[i]
        });
        SymOp::new(rotation, translation)
    }

    /// The image of fractional point `p`, wrapped into `[0, 1)`.
    pub fn apply(&self, p: [F; 3], tol: F) -> [F; 3] {
        std::array::from_fn(|i| {
            let v = (0..3).map(|k| self.rotation[i][k] * p[k]).sum::<F>() + self.translation[i];
            wrap(v, tol)
        })
    }

    /// A key equal for operators that differ only by rounding: the
    /// translation is rounded before it is reduced mod 1, so `0.9999…` and
    /// `0.0` key alike.
    fn key(&self) -> [i64; 12] {
        let scale = 10f64.powi(KEY_DECIMALS);
        let round = |v: F| (v * scale).round() as i64;
        let modulus = scale as i64;
        let mut key = [0; 12];
        for i in 0..3 {
            for j in 0..3 {
                key[3 * i + j] = round(self.rotation[i][j]);
            }
            key[9 + i] = round(self.translation[i]).rem_euclid(modulus);
        }
        key
    }
}

/// `v` reduced into `[0, 1)`; a value within `tol` below 1 is 0.
fn wrap(v: F, tol: F) -> F {
    let w = v.rem_euclid(1.0);
    if w >= 1.0 - tol { 0.0 } else { w }
}

/// One component (`"1/4-y"`) as its `[cx, cy, cz]` row and its translation
/// (as written; [`SymOp::new`] wraps it).
fn parse_component(comp: &str) -> Result<([F; 3], F), String> {
    let compact: String = comp.chars().filter(|c| !c.is_whitespace()).collect();
    if compact.is_empty() {
        return Err("empty coordinate component".to_owned());
    }
    let mut row = [0.0; 3];
    let mut translation = 0.0;
    // Split before every sign so each term carries its own.
    let mut terms = Vec::new();
    let mut start = 0;
    for (i, ch) in compact.char_indices() {
        if (ch == '+' || ch == '-') && i > start {
            terms.push(&compact[start..i]);
            start = i;
        }
    }
    terms.push(&compact[start..]);
    for term in terms {
        let (sign, body) = match term.strip_prefix('-') {
            Some(rest) => (-1.0, rest),
            None => (1.0, term.strip_prefix('+').unwrap_or(term)),
        };
        match body.chars().last() {
            Some(axis @ ('x' | 'y' | 'z' | 'X' | 'Y' | 'Z')) => {
                let coeff = &body[..body.len() - 1];
                let value = if coeff.is_empty() {
                    1.0
                } else {
                    number(coeff)?
                };
                row["xyz".find(axis.to_ascii_lowercase()).expect("an axis")] += sign * value;
            }
            _ => translation += sign * number(body)?,
        }
    }
    Ok((row, translation))
}

/// A number written `a/b` or as a decimal.
fn number(text: &str) -> Result<F, String> {
    let parse = |s: &str| {
        s.parse::<F>()
            .map_err(|_| format!("{text:?} is not a number or a coordinate"))
    };
    match text.split_once('/') {
        Some((num, den)) => Ok(parse(num)? / parse(den)?),
        None => parse(text),
    }
}

/// Fractional positions within `symprec` of each other on every axis,
/// under the periodic boundary.
fn coincide(p: &[F; 3], q: &[F; 3], symprec: F) -> bool {
    (0..3).all(|k| {
        let d = p[k] - q[k];
        (d - d.round()).abs() < symprec
    })
}

/// Images in `[0, 1)³` binned on a periodic grid of bins no narrower than
/// `symprec`, so the images that may [`coincide`] with a point are those of
/// its own and the 26 adjacent bins: finding a repeated image is then linear
/// in the number of images, not quadratic.
struct ImageGrid {
    bins: i64,
    cells: std::collections::HashMap<[i64; 3], Vec<usize>>,
}

impl ImageGrid {
    /// At most this many bins per axis: a finer `symprec` only makes each
    /// bin wider than it needs to be, never misses a neighbour.
    const MAX_BINS: i64 = 1 << 16;

    fn new(symprec: F) -> Self {
        let bins = if symprec > 0.0 {
            ((1.0 / symprec).floor() as i64).clamp(1, Self::MAX_BINS)
        } else {
            Self::MAX_BINS
        };
        Self {
            bins,
            cells: std::collections::HashMap::new(),
        }
    }

    fn bin(&self, p: &[F; 3]) -> [i64; 3] {
        std::array::from_fn(|k| ((p[k].rem_euclid(1.0) * self.bins as F) as i64).min(self.bins - 1))
    }

    fn insert(&mut self, p: &[F; 3], index: usize) {
        let bin = self.bin(p);
        self.cells.entry(bin).or_default().push(index);
    }

    /// Indices of the images in `p`'s bin and the bins around it (each once).
    fn near(&self, p: &[F; 3]) -> impl Iterator<Item = usize> + '_ {
        let [i, j, k] = self.bin(p);
        let n = self.bins;
        let mut keys: Vec<[i64; 3]> = Vec::with_capacity(27);
        for di in -1..=1 {
            for dj in -1..=1 {
                for dk in -1..=1 {
                    let key = [
                        (i + di).rem_euclid(n),
                        (j + dj).rem_euclid(n),
                        (k + dk).rem_euclid(n),
                    ];
                    if !keys.contains(&key) {
                        keys.push(key);
                    }
                }
            }
        }
        keys.into_iter()
            .filter_map(move |key| self.cells.get(&key))
            .flatten()
            .copied()
    }
}

/// A space group as its list of affine operators, identity included.
#[derive(Clone, Debug, PartialEq)]
pub struct SpaceGroup {
    operators: Vec<SymOp>,
}

impl SpaceGroup {
    /// The group of an explicit, complete operator list, taken verbatim.
    ///
    /// # Errors
    ///
    /// The first triplet that does not parse ([`SymOp::parse`]).
    pub fn from_triplets<'a>(triplets: impl IntoIterator<Item = &'a str>) -> Result<Self, String> {
        let operators = triplets
            .into_iter()
            .map(SymOp::parse)
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self { operators })
    }

    /// The group a frame's metadata states: its operator list
    /// ([`keys::SYMOPS`]) when it has one, else its Hermann–Mauguin symbol
    /// ([`keys::SPACE_GROUP`], resolved as [`from_name`](Self::from_name)
    /// resolves it against the frame's cell) — what the CIF and PDB readers
    /// record. A crystal the CIF reader read as its unit cell states P1.
    ///
    /// # Errors
    ///
    /// A frame stating neither (a structure with no symmetry stated is not
    /// taken to be P1), a `symops` that is no list of strings, a triplet
    /// that does not parse, or a symbol no setting has.
    pub fn from_frame(frame: &Frame) -> Result<Self, String> {
        let Some(symops) = frame.meta.get(keys::SYMOPS) else {
            return match frame.meta.get(keys::SPACE_GROUP) {
                Some(MetaValue::String(name)) => Self::from_name(name, frame.simbox.as_ref()),
                Some(other) => Err(format!(
                    "meta '{}' is not a symbol: {other:?}",
                    keys::SPACE_GROUP
                )),
                None => Err(format!(
                    "frame.meta has neither '{}' nor '{}'; refusing to assume P1",
                    keys::SYMOPS,
                    keys::SPACE_GROUP
                )),
            };
        };
        let MetaValue::Json(serde_json::Value::Array(items)) = symops else {
            return Err(format!("meta '{}' is not a list of triplets", keys::SYMOPS));
        };
        let triplets = items
            .iter()
            .map(|v| {
                v.as_str()
                    .ok_or_else(|| format!("meta '{}' holds a non-string {v}", keys::SYMOPS))
            })
            .collect::<Result<Vec<_>, _>>()?;
        Self::from_triplets(triplets)
    }

    /// The group closed from `generators`: compose operators until the set
    /// is closed under multiplication; the identity is added when absent.
    ///
    /// # Errors
    ///
    /// A triplet that does not parse, or a set that has not closed by
    /// `MAX_ORDER` (1536) operators (it is not crystallographic).
    pub fn from_generators<'a>(
        generators: impl IntoIterator<Item = &'a str>,
    ) -> Result<Self, String> {
        Self::closed(Self::from_triplets(generators)?.operators)
    }

    /// The group a Hall symbol (`"-P 2ybc"`, `"F 4d 2 3 -1d"`) generates:
    /// its centring, inversion and matrix symbols, closed.
    ///
    /// # Errors
    ///
    /// A symbol that does not parse, the part named.
    pub fn from_hall(symbol: &str) -> Result<Self, String> {
        Self::closed(hall::generators(symbol)?)
    }

    /// The group a Hermann–Mauguin symbol or *International Tables* number
    /// names, in the setting it states (`"P 21/c"`, `"P 21/n"`,
    /// `"F d -3 m :2"`, `"R -3 :H"`, `"227"`) — VESTA's reading of a CIF that
    /// gives only its space group.
    ///
    /// Without a stated choice the standard setting is taken (origin choice
    /// 1), except that an R lattice is on rhombohedral axes when `cell` has
    /// three equal angles other than 120°, hexagonal otherwise.
    ///
    /// # Errors
    ///
    /// A name no setting of the 230 groups has, or a choice the group does
    /// not offer.
    pub fn from_name(name: &str, cell: Option<&SimBox>) -> Result<Self, String> {
        Self::from_hall(lookup::find(name, cell)?.hall)
    }

    /// The closure of `operators` under composition, the identity added
    /// when absent.
    fn closed(generators: Vec<SymOp>) -> Result<Self, String> {
        let mut seen: HashSet<[i64; 12]> = HashSet::new();
        let mut operators: Vec<SymOp> = std::iter::once(SymOp::IDENTITY)
            .chain(generators)
            .filter(|op| seen.insert(op.key()))
            .collect();
        let mut i = 0;
        while i < operators.len() {
            let first = operators[i];
            for j in 0..operators.len() {
                let op = operators[j].after(&first);
                if seen.insert(op.key()) {
                    operators.push(op);
                    if operators.len() > MAX_ORDER {
                        return Err(format!(
                            "generator set did not close (> {MAX_ORDER} operators)"
                        ));
                    }
                }
            }
            i += 1;
        }
        Ok(Self { operators })
    }

    /// The operators, in group order.
    pub fn operators(&self) -> &[SymOp] {
        &self.operators
    }

    /// Number of operators.
    pub fn order(&self) -> usize {
        self.operators.len()
    }

    /// Every symmetry image of fractional site `frac` in `[0, 1)`, an image
    /// within `symprec` (per fractional axis, under the periodic boundary)
    /// of an earlier one dropped — the site's multiplicity is the length.
    pub fn equivalent_positions(&self, frac: [F; 3], symprec: F) -> Vec<[F; 3]> {
        let mut out: Vec<[F; 3]> = Vec::new();
        for op in &self.operators {
            let p = op.apply(frac, symprec);
            if !out.iter().any(|q| coincide(&p, q, symprec)) {
                out.push(p);
            }
        }
        out
    }

    /// Every symmetry image of every site of an asymmetric unit, as
    /// `(site, image)` pairs: sites in order, each site's images those of
    /// [`equivalent_positions`](Self::equivalent_positions) at `symprec`.
    ///
    /// Each site comes with its `kind` (its species). An image that falls on
    /// an earlier site's image of the same kind is the same atom listed
    /// twice — a file that lists two equivalent sites — and is dropped, so
    /// the cell holds it once. Sites of different kinds on one position (a
    /// mixed, partially occupied site) are all kept.
    ///
    /// The one expansion of an asymmetric unit:
    /// [`expand_frame`](Self::expand_frame) and the lattice builder's
    /// `Lattice::from_spacegroup` both take their images from it.
    pub fn expand_sites<K: PartialEq>(
        &self,
        sites: impl IntoIterator<Item = ([F; 3], K)>,
        symprec: F,
    ) -> Vec<(usize, [F; 3])> {
        let sites: Vec<([F; 3], K)> = sites.into_iter().collect();
        let mut out: Vec<(usize, [F; 3])> = Vec::new();
        let mut grid = ImageGrid::new(symprec);
        for (site, (frac, kind)) in sites.iter().enumerate() {
            for image in self.equivalent_positions(*frac, symprec) {
                let listed = grid.near(&image).any(|i| {
                    let (s, q) = &out[i];
                    *s != site && sites[*s].1 == *kind && coincide(&image, q, symprec)
                });
                if !listed {
                    grid.insert(&image, out.len());
                    out.push((site, image));
                }
            }
        }
        out
    }

    /// The unit cell of `frame`, whose `atoms` are an asymmetric unit: each
    /// site's row is repeated once per symmetry image
    /// ([`expand_sites`](Self::expand_sites) at `symprec`), in site order,
    /// every column copied, the positions those images wrapped into the
    /// cell. The CIF reader applies it to the structures it reads.
    ///
    /// The result is a new frame stating P1: `symops` becomes `["x,y,z"]`
    /// and the space-group symbol is dropped, so expanding it again is the
    /// identity. `frame` is not changed.
    ///
    /// # Errors
    ///
    /// A frame without a cell (fractional positions need one), without an
    /// `atoms` block with float `x` / `y` / `z`, or with another block (its
    /// rows would no longer index the expanded atoms).
    pub fn expand_frame(&self, frame: &Frame, symprec: F) -> Result<Frame, String> {
        let fail = |e: String| format!("expand_frame: {e}");
        let (simbox, atoms, xyz) = cell_atoms(frame).map_err(fail)?;
        // A site's images are new rows: unlike a boundary copy or a
        // supercell copy, they leave no row of another block indexing the
        // atom it meant.
        if let Some(other) = frame.keys().find(|&k| k != "atoms") {
            return Err(fail(format!(
                "block '{other}' indexes asymmetric-unit rows; \
                 expand the atoms before building it"
            )));
        }
        let frac = simbox.to_frac(xyz.view());

        // Species tell a repeated site from a mixed one; a frame without
        // them takes every coinciding site for a repeat.
        let species = atoms.get("element").and_then(|c| c.get::<String>());
        let kind = |i: usize| species.map(|s| s[[i]].clone());
        let expanded = self.expand_sites(
            frac.rows()
                .into_iter()
                .enumerate()
                .map(|(i, p)| ([p[0], p[1], p[2]], kind(i))),
            symprec,
        );
        let rows: Vec<usize> = expanded.iter().map(|&(site, _)| site).collect();
        let images = ndarray::Array2::from_shape_fn((expanded.len(), 3), |(i, k)| expanded[i].1[k]);

        let mut unit_cell = atoms.select_rows(&rows).map_err(|e| fail(e.to_string()))?;
        unit_cell
            .set_coords(simbox.to_cart(images.view()).view())
            .map_err(|e| fail(e.to_string()))?;

        let mut cell = frame.clone();
        cell.insert("atoms", unit_cell);
        Self::state_p1(&mut cell);
        Ok(cell)
    }

    /// Mark `frame` as a crystal's unit cell, every atom of it listed:
    /// `symops` becomes `["x,y,z"]` and any space-group symbol goes. What
    /// [`expand_frame`](Self::expand_frame) leaves, and what a builder that
    /// tiles whole cells states; the CIF writer writes such a frame as a
    /// crystal.
    pub fn state_p1(frame: &mut Frame) {
        frame
            .meta
            .insert(keys::SYMOPS, MetaValue::Json(serde_json::json!(["x,y,z"])));
        frame.meta.remove(keys::SPACE_GROUP);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every one of the 530 Hall settings closes into exactly the operator
    /// set spglib lists for it (order and an FNV-1a fingerprint of the
    /// sorted operators, translations in 24ths; `settings_spglib.txt`).
    #[test]
    fn every_hall_setting_closes_into_the_spglib_operators() {
        let expected = include_str!("settings_spglib.txt")
            .lines()
            .filter(|l| !l.starts_with('#'))
            .map(|l| {
                let f: Vec<&str> = l.split_whitespace().collect();
                (
                    f[1].parse::<usize>().unwrap(),
                    u64::from_str_radix(f[2], 16).unwrap(),
                )
            });
        let mut checked = 0;
        for ((number, setting), (order, print)) in (1..).zip(table::SETTINGS).zip(expected) {
            let group = SpaceGroup::from_hall(setting.hall)
                .unwrap_or_else(|e| panic!("Hall {number} {:?}: {e}", setting.hall));
            let mut keys: Vec<[i64; 12]> = group
                .operators()
                .iter()
                .map(|op| {
                    let mut k = [0i64; 12];
                    for i in 0..3 {
                        for j in 0..3 {
                            k[3 * i + j] = op.rotation[i][j].round() as i64;
                        }
                        k[9 + i] = ((op.translation[i] * 24.0).round() as i64).rem_euclid(24);
                    }
                    k
                })
                .collect();
            keys.sort_unstable();
            let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
            for v in keys.iter().flatten() {
                for byte in v.to_le_bytes() {
                    hash ^= u64::from(byte);
                    hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
                }
            }
            assert_eq!(
                (group.order(), hash),
                (order, print),
                "Hall {number} {:?} ({})",
                setting.hall,
                setting.short
            );
            checked += 1;
        }
        assert_eq!(checked, 530);
    }

    #[test]
    fn a_name_gives_the_group_of_its_setting() {
        let si = SpaceGroup::from_name("F d -3 m", None).unwrap();
        assert_eq!(si.order(), 192);
        assert_eq!(si.equivalent_positions([0.0; 3], 1e-6).len(), 8);
        // Origin choice 2 puts the inversion at the origin: 8a is (1/8,1/8,1/8).
        let z = SpaceGroup::from_name("F d -3 m :2", None).unwrap();
        assert_eq!(z.equivalent_positions([0.125; 3], 1e-6).len(), 8);
        assert_eq!(SpaceGroup::from_name("P 21/c", None).unwrap().order(), 4);
        assert!(SpaceGroup::from_name("P 99/q", None).is_err());
    }

    #[test]
    fn a_triplet_parses_its_rotation_and_wrapped_translation() {
        let op = SymOp::parse("-y+1/2, x, z-1/4").unwrap();
        assert_eq!(
            op.rotation,
            [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
        );
        assert_eq!(op.translation, [0.5, 0.0, 0.75]);
        // A translation rounding left just below 1 is the lattice
        // translation 0, as when operators compose.
        assert_eq!(
            SymOp::parse("x+0.99999999999,y-0.000000000001,z")
                .unwrap()
                .translation,
            [0.0; 3]
        );
        assert_eq!(
            SymOp::parse("1/2-x, 0.5+Y, 2z").unwrap().rotation[2],
            [0.0, 0.0, 2.0]
        );
        for bad in ["x,y", "x,,z", "x,y,q"] {
            assert!(SymOp::parse(bad).is_err(), "{bad}");
        }
    }

    /// Inversion alone closes into P-1 (order 2); adding the two
    /// face-centring translations makes the F-centred group four times that.
    #[test]
    fn generators_close_into_the_group() {
        let p1bar = SpaceGroup::from_generators(["-x,-y,-z"]).unwrap();
        assert_eq!(p1bar.order(), 2);
        let f_centred =
            SpaceGroup::from_generators(["-x,-y,-z", "x,y+1/2,z+1/2", "x+1/2,y,z+1/2"]).unwrap();
        assert_eq!(f_centred.order(), 8);
        assert!(SpaceGroup::from_generators(["x+1/7,y,z"]).is_ok());
    }

    /// A general position has the group's order of images; a special one,
    /// fewer.
    #[test]
    fn equivalent_positions_collapse_on_special_positions() {
        let group = SpaceGroup::from_generators(["-x,-y,-z", "x+1/2,y+1/2,z"]).unwrap();
        assert_eq!(group.order(), 4);
        assert_eq!(group.equivalent_positions([0.1, 0.2, 0.3], 1e-5).len(), 4);
        assert_eq!(group.equivalent_positions([0.0, 0.0, 0.0], 1e-5).len(), 2);
    }

    #[test]
    fn a_frame_states_its_operators_or_its_symbol_or_is_refused() {
        let mut frame = Frame::new();
        assert!(SpaceGroup::from_frame(&frame).unwrap_err().contains("P1"));
        frame.meta.insert(keys::SPACE_GROUP, "P 21/c");
        assert_eq!(SpaceGroup::from_frame(&frame).unwrap().order(), 4);
        // An operator list wins over the symbol.
        frame.meta.insert(
            keys::SYMOPS,
            MetaValue::Json(serde_json::json!(["x,y,z", "-x,-y,-z"])),
        );
        assert_eq!(SpaceGroup::from_frame(&frame).unwrap().order(), 2);
        let mut unknown = Frame::new();
        unknown.meta.insert(keys::SPACE_GROUP, "Q 42");
        assert!(SpaceGroup::from_frame(&unknown).is_err());
    }

    /// Generators of F d -3 m (origin choice 1), taken from the COD Si entry
    /// 9011998's operator list: the two face-centring translations, a
    /// three-fold, a four-fold screw, the inversion and a mirror.
    const FD3M_GENERATORS: [&str; 6] = [
        "x,1/2+y,1/2+z",
        "1/2+x,y,1/2+z",
        "-y,+z,-x",
        "3/4+z,3/4-x,1/4+y",
        "1/4-x,1/4-y,1/4-z",
        "x,+z,+y",
    ];

    /// Silicon's asymmetric unit (one site at the origin) in its cubic cell,
    /// as the CIF reader gives it: the operators in `symops`, the site's
    /// species in `element`.
    fn silicon_asymmetric_unit() -> Frame {
        use crate::core::{Block, Cell, SimBox};
        let a = 5.430941;
        let mut atoms = Block::new();
        atoms
            .set_coords(ndarray::array![[0.0, 0.0, 0.0]].view())
            .unwrap();
        atoms
            .insert(
                "element",
                ndarray::Array1::from_vec(vec!["Si".to_string()]).into_dyn(),
                None,
            )
            .unwrap();
        let mut frame = Frame::new();
        frame.insert("atoms", atoms);
        frame.simbox = Some(
            SimBox::new(
                Cell::LengthsAngles {
                    lengths: [a; 3],
                    angles: [90.0; 3],
                },
                [0.0; 3],
                [true; 3],
            )
            .unwrap(),
        );
        let group = SpaceGroup::from_generators(FD3M_GENERATORS).unwrap();
        let ops: Vec<serde_json::Value> = group
            .operators()
            .iter()
            .map(|op| serde_json::Value::String(triplet(op)))
            .collect();
        frame
            .meta
            .insert(keys::SYMOPS, MetaValue::Json(serde_json::Value::Array(ops)));
        frame.meta.insert(keys::SPACE_GROUP, "F d -3 m :1");
        frame
    }

    /// An operator written back as a triplet, so a test can state a group
    /// in `symops` the way a CIF does.
    fn triplet(op: &SymOp) -> String {
        (0..3)
            .map(|i| {
                let mut s = String::new();
                for (k, axis) in ["x", "y", "z"].iter().enumerate() {
                    let c = op.rotation[i][k];
                    if c != 0.0 {
                        s.push_str(if c > 0.0 { "+" } else { "-" });
                        s.push_str(axis);
                    }
                }
                format!("{s}+{}", op.translation[i])
            })
            .collect::<Vec<_>>()
            .join(",")
    }

    #[test]
    fn diamond_closes_into_its_192_operators() {
        assert_eq!(
            SpaceGroup::from_generators(FD3M_GENERATORS)
                .unwrap()
                .order(),
            192
        );
    }

    /// Silicon's one site at 8a expands into the eight atoms of the diamond
    /// cell, each a copy of the site's row, every bond the diamond one.
    #[test]
    fn expand_frame_builds_the_diamond_cell_from_one_site() {
        let frame = silicon_asymmetric_unit();
        let group = SpaceGroup::from_frame(&frame).unwrap();
        let cell = group.expand_frame(&frame, 1e-4).unwrap();

        let atoms = cell.get("atoms").unwrap();
        assert_eq!(atoms.n_rows(), Some(8));
        let element = atoms.get("element").unwrap().get::<String>().unwrap();
        assert!(element.iter().all(|s| s == "Si"));

        let a = 5.430941;
        let xyz = atoms.coords().unwrap();
        let bond = a * 3f64.sqrt() / 4.0;
        for i in 0..8 {
            for k in 0..3 {
                assert!((0.0..a).contains(&xyz[[i, k]]), "atom {i} outside the cell");
            }
            // Four nearest neighbours at the diamond bond length, under
            // the periodic boundary.
            let neighbours = (0..8)
                .filter(|&j| j != i)
                .flat_map(|j| {
                    let xyz = &xyz;
                    (0..27).map(move |s| {
                        let shift = [s % 3, (s / 3) % 3, s / 9].map(|v| (v as f64 - 1.0) * a);
                        (0..3)
                            .map(|k| (xyz[[j, k]] + shift[k] - xyz[[i, k]]).powi(2))
                            .sum::<f64>()
                            .sqrt()
                    })
                })
                .filter(|d| (d - bond).abs() < 1e-6)
                .count();
            assert_eq!(neighbours, 4, "atom {i}");
        }
        // The cell is kept, and the frame now states P1: expanding it
        // again changes nothing.
        assert!(cell.simbox.is_some());
        assert_eq!(cell.meta.get(keys::SPACE_GROUP), None);
        // Exactly this spelling: viewers key "a crystal read as its unit
        // cell" on it (molvis `isCrystalCell`).
        assert_eq!(
            cell.meta.get(keys::SYMOPS),
            Some(&MetaValue::Json(serde_json::json!(["x,y,z"])))
        );
        let again = SpaceGroup::from_frame(&cell).unwrap();
        assert_eq!(again.order(), 1);
        assert_eq!(
            again
                .expand_frame(&cell, 1e-4)
                .unwrap()
                .get("atoms")
                .unwrap()
                .n_rows(),
            Some(8)
        );
        // The input is untouched.
        assert_eq!(frame.get("atoms").unwrap().n_rows(), Some(1));
    }

    /// A general position yields the group's order of atoms; sites are
    /// expanded independently and keep their order.
    #[test]
    fn expand_frame_keeps_site_order_and_multiplicity() {
        let mut frame = silicon_asymmetric_unit();
        let group = SpaceGroup::from_generators(["-x,-y,-z", "x+1/2,y+1/2,z"]).unwrap();
        let a = 5.430941;
        let atoms = frame.get_mut("atoms").unwrap();
        *atoms = atoms.select_rows(&[0, 0]).unwrap();
        atoms
            .set_coords(ndarray::array![[0.0, 0.0, 0.0], [0.1 * a, 0.2 * a, 0.3 * a]].view())
            .unwrap();
        let cell = group.expand_frame(&frame, 1e-4).unwrap();
        // Origin: inversion-invariant, so 2 images; the general site: 4.
        assert_eq!(cell.get("atoms").unwrap().n_rows(), Some(6));
        let x = cell.get("atoms").unwrap().coords().unwrap();
        assert!(x.row(0).iter().all(|v| v.abs() < 1e-9));
        assert!((x[[2, 0]] - 0.1 * a).abs() < 1e-9);
    }

    /// A file listing the Si site twice — once at the origin, once at the
    /// equivalent (1/4, 3/4, 3/4) — still gives the 8-atom cell; Al on the
    /// Si position (a mixed site) is a second atom there.
    #[test]
    fn a_repeated_site_is_one_atom_and_a_mixed_site_two() {
        let a = 5.430941;
        let group = SpaceGroup::from_name("F d -3 m", None).unwrap();
        let listed = |species: [&str; 2], second: [F; 3]| {
            let mut frame = silicon_asymmetric_unit();
            let atoms = frame.get_mut("atoms").unwrap();
            *atoms = atoms.select_rows(&[0, 0]).unwrap();
            atoms
                .set_coords(ndarray::array![[0.0, 0.0, 0.0], second.map(|f| f * a)].view())
                .unwrap();
            atoms
                .insert(
                    "element",
                    ndarray::Array1::from_vec(species.map(String::from).to_vec()).into_dyn(),
                    None,
                )
                .unwrap();
            group.expand_frame(&frame, 1e-4).unwrap()
        };
        let n = |f: &Frame| f.get("atoms").unwrap().n_rows();
        assert_eq!(n(&listed(["Si", "Si"], [0.25, 0.75, 0.75])), Some(8));
        assert_eq!(n(&listed(["Si", "Al"], [0.0, 0.0, 0.0])), Some(16));
    }

    #[test]
    fn expand_frame_refuses_what_it_cannot_expand() {
        let group = SpaceGroup::from_generators(["-x,-y,-z"]).unwrap();

        let mut no_cell = silicon_asymmetric_unit();
        no_cell.simbox = None;
        assert!(
            group
                .expand_frame(&no_cell, 1e-4)
                .unwrap_err()
                .contains("cell")
        );
        no_cell.simbox = Some(
            crate::core::SimBox::new(crate::core::Cell::Undefined, [0.0; 3], [false; 3]).unwrap(),
        );
        assert!(
            group
                .expand_frame(&no_cell, 1e-4)
                .unwrap_err()
                .contains("cell")
        );

        let mut no_atoms = silicon_asymmetric_unit();
        no_atoms.remove("atoms");
        assert!(
            group
                .expand_frame(&no_atoms, 1e-4)
                .unwrap_err()
                .contains("atoms")
        );

        // A bond block indexes atom rows the expansion would renumber.
        let mut bonded = silicon_asymmetric_unit();
        bonded.insert("bonds", crate::core::Block::new());
        assert!(
            group
                .expand_frame(&bonded, 1e-4)
                .unwrap_err()
                .contains("bonds")
        );
    }
}
