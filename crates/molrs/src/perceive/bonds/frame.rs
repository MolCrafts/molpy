//! Bond perception over a whole frame: which rows take part, which
//! coordinates they use, and the bonds block written back.

use ndarray::{Array1, Array2};

use super::BondPerception;
use crate::core::{Block, Element, Frame, MolRsError, keys};
use crate::op::{F, Idx};

/// The bonds-block columns holding the lattice image of `atomj` each bond
/// reaches (the bond runs from `r_i` to `r_j + H·image`); written only when
/// a bond goes through an image the minimum image misses.
pub const IMAGE_KEYS: [&str; 3] = ["image_a", "image_b", "image_c"];

/// How a frame's rows enter [`BondPerception::bond_frame`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameBonding {
    /// Leave out molecules a packer has not placed yet: when more than one
    /// atom sits exactly at the origin, those atoms (molpack parks unplaced
    /// molecules there). A single atom at the origin is a real atom.
    pub skip_origin_sentinels: bool,
    /// The species an atom with atomic number 0 (unknown) bonds as; `None`
    /// leaves such atoms out.
    pub unknown_species: Option<Element>,
    /// Search through the frame's box along its periodic axes; `false`
    /// searches with free boundaries.
    pub use_cell: bool,
}

impl BondPerception {
    /// `frame` with its `bonds` block replaced by the bonds perceived among
    /// its atoms; every other block, the metadata and the box are kept.
    /// Without any bond the frame has no `bonds` block.
    ///
    /// Positions are `x`/`y`/`z`; a frame with only the unwrapped
    /// `xu`/`yu`/`zu` is searched with free boundaries whatever `how` says,
    /// since unwrapped positions are not in the cell. Species come from
    /// `atomic_number`, or the `element` symbols without it, and are needed
    /// by every rule but [`BondRule::Distance`] (where they are not read);
    /// atomic number 0 and a symbol that is no element are unknown. Bonds name frame rows; a bond through an
    /// image the minimum image misses fills the [`IMAGE_KEYS`] columns.
    ///
    /// [`BondRule::Distance`]: super::BondRule::Distance
    ///
    /// # Errors
    ///
    /// [`MolRsError::Validation`] when the frame has no atoms or no
    /// coordinates, the rule needs species and there is no `atomic_number`
    /// or `element` column or a number is no element, or as
    /// [`perceive`](Self::perceive).
    pub fn bond_frame(&self, frame: &Frame, how: &FrameBonding) -> Result<Frame, MolRsError> {
        let atoms = frame
            .get("atoms")
            .ok_or_else(|| MolRsError::validation("bond_frame: the frame has no atoms block"))?;
        let (positions, names) = coordinates(atoms)?;
        let wrapped = names == WRAPPED;
        let n = positions.nrows();
        let species = match self.rule {
            super::BondRule::Distance { .. } => None,
            _ => Some(species_of(atoms, how.unknown_species)?),
        };
        let parked = |i: usize| positions.row(i).iter().all(|&v| v == 0.0);
        let skip_origin = how.skip_origin_sentinels && (0..n).filter(|&i| parked(i)).count() > 1;
        let kept: Vec<usize> = (0..n)
            .filter(|&i| !(skip_origin && parked(i)))
            .filter(|&i| species.as_ref().is_none_or(|s| s[i].is_some()))
            .collect();

        let mut subset = Array2::<F>::zeros((kept.len(), 3));
        for (k, &i) in kept.iter().enumerate() {
            subset.row_mut(k).assign(&positions.row(i));
        }
        let kept_species: Option<Vec<Element>> = species
            .as_ref()
            .map(|s| kept.iter().filter_map(|&i| s[i]).collect());
        let cell = if how.use_cell && wrapped {
            frame.simbox.as_ref()
        } else {
            None
        };
        let bonds = self.perceive(subset.view(), kept_species.as_deref(), cell)?;

        let mut out = frame.clone();
        out.remove("bonds");
        if bonds.i.is_empty() {
            return Ok(out);
        }
        let rows =
            |side: &[usize]| -> Array1<Idx> { side.iter().map(|&k| kept[k] as Idx).collect() };
        let mut block = Block::new();
        let invalid = |e: crate::core::BlockError| MolRsError::validation(e.to_string());
        block
            .insert(keys::ATOMI, rows(&bonds.i).into_dyn(), None)
            .map_err(invalid)?;
        block
            .insert(keys::ATOMJ, rows(&bonds.j).into_dyn(), None)
            .map_err(invalid)?;
        if let Some(images) = &bonds.image {
            for (axis, key) in IMAGE_KEYS.iter().enumerate() {
                let column: Array1<i32> = images.iter().map(|image| image[axis]).collect();
                block
                    .insert(*key, column.into_dyn(), None)
                    .map_err(invalid)?;
            }
        }
        out.insert("bonds", block);
        Ok(out)
    }
}

/// Wrapped coordinate keys, read first.
const WRAPPED: [&str; 3] = keys::COORDS;
/// Unwrapped coordinate keys, read when the wrapped ones are missing.
const UNWRAPPED: [&str; 3] = ["xu", "yu", "zu"];

/// The atoms' positions and the keys they were read from: [`WRAPPED`], or
/// [`UNWRAPPED`] when the block has no wrapped coordinates.
pub(super) fn coordinates(atoms: &Block) -> Result<(Array2<F>, [&'static str; 3]), MolRsError> {
    for names in [WRAPPED, UNWRAPPED] {
        let columns: Option<Vec<Vec<F>>> = names
            .iter()
            .map(|key| atoms.get(key).and_then(|c| c.to_numbers()))
            .collect();
        if let Some(columns) = columns {
            let n = columns[0].len();
            let mut positions = Array2::<F>::zeros((n, 3));
            for (axis, column) in columns.iter().enumerate() {
                for (i, &v) in column.iter().enumerate() {
                    positions[[i, axis]] = v;
                }
            }
            return Ok((positions, names));
        }
    }
    Err(MolRsError::validation(
        "the atoms have neither x/y/z nor xu/yu/zu",
    ))
}

/// Each atom's species from `atomic_number`, or from the `element` symbols
/// when there is no `atomic_number`. Atomic number 0, the wildcard `*` and
/// a symbol that is no element are `unknown`, which may be `None` (the atom
/// takes no part).
pub(super) fn species_of(
    atoms: &Block,
    unknown: Option<Element>,
) -> Result<Vec<Option<Element>>, MolRsError> {
    if let Some(numbers) = atoms.get(keys::ATOMIC_NUMBER).and_then(|c| c.to_numbers()) {
        return numbers
            .iter()
            .map(|&z| {
                if z == 0.0 {
                    return Ok(unknown);
                }
                (z.fract() == 0.0 && (1.0..=255.0).contains(&z))
                    .then(|| Element::by_number(z as u8))
                    .flatten()
                    .map(Some)
                    .ok_or_else(|| {
                        MolRsError::validation(format!("atomic number {z} is no element"))
                    })
            })
            .collect();
    }
    let symbols = atoms
        .get(keys::ELEMENT)
        .and_then(|c| c.get::<String>())
        .ok_or_else(|| {
            MolRsError::validation("the atoms have neither atomic_number nor element")
        })?;
    Ok(symbols
        .iter()
        .map(|symbol| Element::by_symbol(symbol).or(unknown))
        .collect())
}

#[cfg(test)]
mod tests {
    use ndarray::Array1;

    use super::*;
    use crate::core::{Cell, SimBox};
    use crate::perceive::{BondRule, PairWindow};

    fn atoms(columns: &[(&str, Vec<F>)], numbers: Option<Vec<Idx>>) -> Frame {
        let mut block = Block::new();
        for (key, values) in columns {
            block
                .insert(*key, Array1::from_vec(values.clone()).into_dyn(), None)
                .unwrap();
        }
        if let Some(numbers) = numbers {
            block
                .insert(
                    keys::ATOMIC_NUMBER,
                    Array1::from_vec(numbers).into_dyn(),
                    None,
                )
                .unwrap();
        }
        let mut frame = Frame::new();
        frame.insert("atoms", block);
        frame
    }

    fn ends(frame: &Frame) -> Vec<(F, F)> {
        let Some(bonds) = frame.get("bonds") else {
            return Vec::new();
        };
        let i = bonds.get(keys::ATOMI).unwrap().to_numbers().unwrap();
        let j = bonds.get(keys::ATOMJ).unwrap().to_numbers().unwrap();
        i.into_iter().zip(j).collect()
    }

    const FREE: FrameBonding = FrameBonding {
        skip_origin_sentinels: false,
        unknown_species: None,
        use_cell: true,
    };

    #[test]
    fn bonds_name_frame_rows_and_the_rest_of_the_frame_is_kept() {
        // A C–C pair 1.5 Å apart, an unknown atom between them, a far O.
        let mut frame = atoms(
            &[
                ("x", vec![0.0, 0.75, 1.5, 9.0]),
                ("y", vec![0.0; 4]),
                ("z", vec![0.0; 4]),
            ],
            Some(vec![6, 0, 6, 8]),
        );
        frame.insert("angles", Block::new());
        let rule = BondPerception::new(BondRule::Covalent { tolerance: 1.2 });
        // The unknown atom takes no part: only rows 0 and 2 bond.
        let out = rule.bond_frame(&frame, &FREE).unwrap();
        assert_eq!(ends(&out), [(0.0, 2.0)]);
        assert!(out.get("angles").is_some());
        // As a carbon it bonds to both: 0.75 Å < 1.2 × 1.52.
        let as_carbon = FrameBonding {
            unknown_species: Some(Element::C),
            ..FREE
        };
        let out = rule.bond_frame(&frame, &as_carbon).unwrap();
        assert_eq!(ends(&out), [(0.0, 1.0), (0.0, 2.0), (1.0, 2.0)]);
    }

    #[test]
    fn element_symbols_stand_in_for_missing_atomic_numbers() {
        // No atomic_number: species come from the symbols, and one that is
        // no element is unknown.
        let mut frame = atoms(
            &[
                ("x", vec![0.0, 0.75, 1.5]),
                ("y", vec![0.0; 3]),
                ("z", vec![0.0; 3]),
            ],
            None,
        );
        let symbols: Array1<String> = ["c", "Xx", "C"].iter().map(|s| s.to_string()).collect();
        frame
            .get_mut("atoms")
            .unwrap()
            .insert(keys::ELEMENT, symbols.into_dyn(), None)
            .unwrap();
        let rule = BondPerception::new(BondRule::Covalent { tolerance: 1.2 });
        assert_eq!(ends(&rule.bond_frame(&frame, &FREE).unwrap()), [(0.0, 2.0)]);
    }

    #[test]
    fn parked_atoms_are_left_out_only_when_more_than_one_sits_at_the_origin() {
        let rule = BondPerception::new(BondRule::Distance { cutoff: 1.6 });
        let skip = FrameBonding {
            skip_origin_sentinels: true,
            ..FREE
        };
        // Two parked atoms at the origin and a real one 1 Å away.
        let parked = atoms(
            &[
                ("x", vec![0.0, 0.0, 1.0]),
                ("y", vec![0.0; 3]),
                ("z", vec![0.0; 3]),
            ],
            None,
        );
        assert_eq!(ends(&rule.bond_frame(&parked, &skip).unwrap()), []);
        assert_eq!(ends(&rule.bond_frame(&parked, &FREE).unwrap()).len(), 2);
        // One atom at the origin is a real atom.
        let single = atoms(
            &[
                ("x", vec![0.0, 1.0]),
                ("y", vec![0.0; 2]),
                ("z", vec![0.0; 2]),
            ],
            None,
        );
        assert_eq!(
            ends(&rule.bond_frame(&single, &skip).unwrap()),
            [(0.0, 1.0)]
        );
    }

    #[test]
    fn a_thin_cell_writes_images_and_unwrapped_positions_ignore_the_cell() {
        // One C per 1.5 Å cell along z: bonded to its own images ±c.
        let mut frame = atoms(
            &[("x", vec![1.0]), ("y", vec![1.0]), ("z", vec![0.5])],
            Some(vec![6]),
        );
        frame.simbox =
            Some(SimBox::new(Cell::Lengths([10.0, 10.0, 1.5]), [0.0; 3], [true; 3]).unwrap());
        let rule = BondPerception::new(BondRule::Pairs(vec![PairWindow {
            a: Element::C,
            b: Element::C,
            min: 1.0,
            max: 1.6,
        }]));
        let out = rule.bond_frame(&frame, &FREE).unwrap();
        assert_eq!(ends(&out), [(0.0, 0.0)]);
        let bonds = out.get("bonds").unwrap();
        let image: Vec<Vec<F>> = IMAGE_KEYS
            .iter()
            .map(|k| bonds.get(k).unwrap().to_numbers().unwrap())
            .collect();
        assert_eq!(image, [vec![0.0], vec![0.0], vec![1.0]]);
        assert!(out.simbox.is_some());

        // The cell switched off, or the same atom unwrapped: no partner.
        let off = FrameBonding {
            use_cell: false,
            ..FREE
        };
        assert!(
            rule.bond_frame(&frame, &off)
                .unwrap()
                .get("bonds")
                .is_none()
        );
        let mut unwrapped = atoms(
            &[("xu", vec![1.0]), ("yu", vec![1.0]), ("zu", vec![0.5])],
            Some(vec![6]),
        );
        unwrapped.simbox = frame.simbox.clone();
        assert!(
            rule.bond_frame(&unwrapped, &FREE)
                .unwrap()
                .get("bonds")
                .is_none()
        );
    }

    #[test]
    fn old_bonds_are_replaced_and_bad_frames_refused() {
        let mut frame = atoms(
            &[
                ("x", vec![0.0, 5.0]),
                ("y", vec![0.0; 2]),
                ("z", vec![0.0; 2]),
            ],
            None,
        );
        let mut stale = Block::new();
        stale
            .insert(
                keys::ATOMI,
                Array1::from_vec(vec![0 as Idx]).into_dyn(),
                None,
            )
            .unwrap();
        stale
            .insert(
                keys::ATOMJ,
                Array1::from_vec(vec![1 as Idx]).into_dyn(),
                None,
            )
            .unwrap();
        frame.insert("bonds", stale);
        let distance = BondPerception::new(BondRule::Distance { cutoff: 1.6 });
        assert!(
            distance
                .bond_frame(&frame, &FREE)
                .unwrap()
                .get("bonds")
                .is_none()
        );

        let covalent = BondPerception::new(BondRule::Covalent { tolerance: 1.2 });
        assert!(covalent.bond_frame(&frame, &FREE).is_err());
        assert!(distance.bond_frame(&Frame::new(), &FREE).is_err());
        let no_coords = atoms(&[("q", vec![1.0])], None);
        assert!(distance.bond_frame(&no_coords, &FREE).is_err());
        let bad = atoms(
            &[("x", vec![0.0]), ("y", vec![0.0]), ("z", vec![0.0])],
            Some(vec![200]),
        );
        assert!(covalent.bond_frame(&bad, &FREE).is_err());
    }
}
