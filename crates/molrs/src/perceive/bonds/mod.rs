//! Bonds from geometry: which atom pairs sit close enough to be bonded.
//!
//! A [`BondPerception`] holds a [`BondRule`] — a fixed distance, summed
//! covalent radii, or per-element-pair windows (VESTA's "search A2 bonded to
//! A1") — and turns positions into bonded pairs. In a periodic box the
//! search uses the minimum image while every periodic plane spacing exceeds
//! twice the search radius; in a thinner cell one pair can be bonded through
//! two images, and each bond then carries the lattice image it reaches (see
//! [`image_pairs`]).
//!
//! # Example
//!
//! ```
//! use molrs::core::Element;
//! use molrs::perceive::{BondPerception, BondRule};
//! use ndarray::array;
//!
//! // Water: O–H at 0.96 Å, H–H at 1.51 Å.
//! let positions = array![[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]];
//! let species = [Element::O, Element::H, Element::H];
//! let bonds = BondPerception::new(BondRule::Covalent { tolerance: 1.2 })
//!     .perceive(positions.view(), Some(&species), None)?;
//! assert_eq!((bonds.i, bonds.j), (vec![0, 0], vec![1, 2]));
//! # Ok::<(), molrs::core::MolRsError>(())
//! ```

use crate::core::{
    Column, Element, Frame, MolRsError, NeighborQuery, SimBox, image_pairs, keys, needs_images,
};
use crate::op::{F, Fnx3View};

/// How a pair of atoms is judged bonded.
#[derive(Debug, Clone, PartialEq)]
pub enum BondRule {
    /// Every pair within `cutoff` Å.
    Distance {
        /// Longest bond in Å.
        cutoff: F,
    },
    /// Every pair within `tolerance × (r_i + r_j)`, the covalent radii of
    /// the two species.
    Covalent {
        /// Scale on the summed radii (1.2 is customary).
        tolerance: F,
    },
    /// Every pair whose species and distance match a window; a pair of
    /// species with no window is never bonded.
    Pairs(Vec<PairWindow>),
}

/// One element-pair window: atoms of species `a` and `b` (either order)
/// at a distance in `[min, max]` Å are bonded.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PairWindow {
    /// One partner's species.
    pub a: Element,
    /// The other partner's species.
    pub b: Element,
    /// Shortest bond in Å, inclusive.
    pub min: F,
    /// Longest bond in Å, inclusive.
    pub max: F,
}

impl PairWindow {
    fn matches(&self, x: Element, y: Element, d: F) -> bool {
        ((self.a == x && self.b == y) || (self.a == y && self.b == x))
            && d >= self.min
            && d <= self.max
    }
}

/// Perceived bonds: pair `k` joins atom rows `i[k] < j[k]` — or `i[k] ==
/// j[k]` for an atom bonded to its own image — sorted by `(i, j, image)`.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct PerceivedBonds {
    /// First atom of each bond.
    pub i: Vec<usize>,
    /// Second atom of each bond.
    pub j: Vec<usize>,
    /// The lattice image of `j` each bond reaches (the bond runs from `r_i`
    /// to `r_j + H·image`), when the cell was too thin for the minimum image;
    /// `None` when every bond is a minimum-image bond.
    pub image: Option<Vec<[i32; 3]>>,
}

/// Turns positions into bonds by a [`BondRule`].
#[derive(Debug, Clone, PartialEq)]
pub struct BondPerception {
    /// The rule a pair must meet.
    pub rule: BondRule,
    /// Pairs closer than this (Å) are never bonded under
    /// [`BondRule::Distance`] and [`BondRule::Covalent`] (two atoms on top
    /// of each other are a data error, not a bond); a [`PairWindow`] carries
    /// its own minimum.
    pub min_distance: F,
}

impl BondPerception {
    /// A perception by `rule`, with a 0.4 Å minimum distance.
    pub fn new(rule: BondRule) -> Self {
        Self {
            rule,
            min_distance: 0.4,
        }
    }

    /// Bonds among `positions` (`N × 3`, Å). `species` (one per row) is
    /// needed by [`BondRule::Covalent`] and [`BondRule::Pairs`]; `simbox`
    /// makes the search periodic along its periodic axes.
    ///
    /// # Errors
    ///
    /// [`MolRsError::Validation`] when the rule needs species and none are
    /// given, `species` has the wrong length, or a length is not positive
    /// and finite.
    pub fn perceive(
        &self,
        positions: Fnx3View<'_>,
        species: Option<&[Element]>,
        simbox: Option<&SimBox>,
    ) -> Result<PerceivedBonds, MolRsError> {
        let n = positions.nrows();
        let species = match (&self.rule, species) {
            (BondRule::Distance { .. }, _) => None,
            (_, None) => {
                return Err(MolRsError::validation(
                    "covalent and pair-window bonds need each atom's species",
                ));
            }
            (_, Some(s)) if s.len() != n => {
                return Err(MolRsError::validation(format!(
                    "{} species for {n} atoms",
                    s.len()
                )));
            }
            (_, Some(s)) => Some(s),
        };
        let radius = self.search_radius(species)?;
        if n == 0 || radius <= 0.0 {
            return Ok(PerceivedBonds::default());
        }
        let bonded = |i: usize, j: usize, d: F| self.bonded(species, i, j, d);
        let periodic = simbox.filter(|b| b.pbc().iter().any(|&p| p));
        let bonds = match periodic {
            Some(bx) if needs_images(bx, radius) => {
                let mut rows: Vec<(usize, usize, [i32; 3])> = image_pairs(bx, positions, radius)
                    .map_err(|e| MolRsError::validation(e.to_string()))?
                    .into_iter()
                    .filter(|p| bonded(p.i, p.j, p.distance))
                    .map(|p| (p.i, p.j, p.image))
                    .collect();
                rows.sort_unstable();
                PerceivedBonds {
                    i: rows.iter().map(|r| r.0).collect(),
                    j: rows.iter().map(|r| r.1).collect(),
                    image: Some(rows.iter().map(|r| r.2).collect()),
                }
            }
            _ => {
                let query = match periodic {
                    Some(bx) => NeighborQuery::new(bx, positions, radius),
                    None => NeighborQuery::unbounded(positions, radius),
                }
                .map_err(|e| MolRsError::validation(e.to_string()))?;
                let pairs = query.query_self();
                let dist_sq = pairs
                    .dist_sq()
                    .expect("a neighbour query keeps its distances");
                let mut rows: Vec<(usize, usize)> = pairs
                    .query_point_indices()
                    .iter()
                    .zip(pairs.point_indices())
                    .zip(dist_sq)
                    .filter_map(|((&a, &b), &d2)| {
                        let (i, j) = (a.min(b) as usize, a.max(b) as usize);
                        bonded(i, j, d2.sqrt()).then_some((i, j))
                    })
                    .collect();
                rows.sort_unstable();
                PerceivedBonds {
                    i: rows.iter().map(|r| r.0).collect(),
                    j: rows.iter().map(|r| r.1).collect(),
                    image: None,
                }
            }
        };
        Ok(bonds)
    }

    /// Bonds among a frame's atoms: positions from `x` / `y` / `z`, species
    /// from `atomic_number` (see [`Element::fill_atomic_numbers`]), the box
    /// from the frame.
    ///
    /// # Errors
    ///
    /// As [`perceive`](Self::perceive), and when the frame has no
    /// coordinates, or the rule needs species and the frame has no
    /// `atomic_number` column or holds a number that is no element.
    pub fn perceive_frame(&self, frame: &Frame) -> Result<PerceivedBonds, MolRsError> {
        let positions = frame.coords()?;
        let species = match self.rule {
            BondRule::Distance { .. } => None,
            _ => Some(frame_species(frame)?),
        };
        self.perceive(positions.view(), species.as_deref(), frame.simbox.as_ref())
    }

    fn search_radius(&self, species: Option<&[Element]>) -> Result<F, MolRsError> {
        let positive = |what: &str, v: F| {
            if v.is_finite() && v > 0.0 {
                Ok(v)
            } else {
                Err(MolRsError::validation(format!(
                    "{what} must be a positive length, got {v}"
                )))
            }
        };
        match &self.rule {
            BondRule::Distance { cutoff } => positive("cutoff", *cutoff),
            BondRule::Covalent { tolerance } => {
                positive("tolerance", *tolerance)?;
                let largest = species
                    .unwrap_or_default()
                    .iter()
                    .map(|e| F::from(e.covalent_radius()))
                    .fold(0.0, F::max);
                Ok(2.0 * largest * tolerance)
            }
            BondRule::Pairs(windows) => {
                for w in windows {
                    positive("a window's max", w.max)?;
                    if !(w.min >= 0.0 && w.min <= w.max) {
                        return Err(MolRsError::validation(format!(
                            "a window's min must lie in [0, max], got {}",
                            w.min
                        )));
                    }
                }
                Ok(windows.iter().map(|w| w.max).fold(0.0, F::max))
            }
        }
    }

    fn bonded(&self, species: Option<&[Element]>, i: usize, j: usize, d: F) -> bool {
        match (&self.rule, species) {
            (BondRule::Distance { cutoff }, _) => d >= self.min_distance && d <= *cutoff,
            (BondRule::Covalent { tolerance }, Some(s)) => {
                let reach = F::from(s[i].covalent_radius() + s[j].covalent_radius()) * tolerance;
                d >= self.min_distance && d <= reach
            }
            (BondRule::Pairs(windows), Some(s)) => windows.iter().any(|w| w.matches(s[i], s[j], d)),
            _ => unreachable!("species are checked before the search"),
        }
    }
}

/// Each atom's species from `atoms.atomic_number`.
fn frame_species(frame: &Frame) -> Result<Vec<Element>, MolRsError> {
    let atoms = frame
        .get("atoms")
        .ok_or_else(|| MolRsError::validation("frame has no 'atoms' block"))?;
    let numbers = atoms
        .get(keys::ATOMIC_NUMBER)
        .and_then(Column::to_numbers)
        .ok_or_else(|| {
            MolRsError::validation(format!(
                "bonds by species need an '{}' atom column (Element::fill_atomic_numbers)",
                keys::ATOMIC_NUMBER
            ))
        })?;
    numbers
        .iter()
        .enumerate()
        .map(|(row, &z)| {
            (z.fract() == 0.0 && (1.0..=255.0).contains(&z))
                .then(|| Element::by_number(z as u8))
                .flatten()
                .ok_or_else(|| {
                    MolRsError::validation(format!(
                        "atoms row {row}: atomic number {z} is no element"
                    ))
                })
        })
        .collect()
}

#[cfg(test)]
mod tests;
