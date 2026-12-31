//! The thermo table every engine reader returns: one [`Block`], a row per
//! output step, its columns named by [`keys::THERMO_KEYS`] whichever engine
//! printed them.
//!
//! A reader renames what its engine prints to the key of the quantity
//! (LAMMPS's `PotEng`, GROMACS's `Potential` and OpenMM's `Potential Energy
//! (kJ/mole)` are all [`keys::POTENTIAL_ENERGY`]) and hands the columns here
//! with the unit preset the engine printed them in. Every named quantity is
//! converted to the preset the caller asked for; a column no key names (a
//! LAMMPS `E_pair`, a GROMACS `LJ (SR)`) keeps its engine's name and its
//! engine's numbers (or text, for a cell that is no number: OpenMM's
//! `50.0%` progress). Nothing is derived: a column exists only if the
//! engine printed it.

use std::io;

use ndarray::Array1;

use crate::core::keys::{self, THERMO_KEYS};
use crate::core::{Block, PresetDim, UnitPreset};
use crate::op::F;

/// The cells of one printed column.
pub(crate) enum Cells {
    /// Binary step counters retain all 64 bits.
    Steps(Vec<i64>),
    /// A number per row; `None` is a row the engine printed no value in
    /// (OpenMM's `--` speed before its first interval), a null of the block.
    Numbers(Vec<Option<F>>),
    /// The engine's text, for a column whose cells are no numbers.
    Text(Vec<String>),
}

impl Cells {
    /// Every cell a value.
    pub(crate) fn numbers(values: impl IntoIterator<Item = F>) -> Self {
        Self::Numbers(values.into_iter().map(Some).collect())
    }

    /// The column's values, when every row holds a number.
    fn values(self, name: &str) -> Result<Vec<F>, String> {
        match self {
            Self::Numbers(cells) => cells
                .into_iter()
                .enumerate()
                .map(|(row, cell)| cell.ok_or_else(|| format!("`{name}` row {row} holds no value")))
                .collect(),
            Self::Steps(_) => Err(format!("{name} expects floating-point values")),
            Self::Text(cells) => Err(format!(
                "`{name}` holds `{}`, no number",
                cells.first().map_or("", String::as_str)
            )),
        }
    }
}

/// How the numbers of a named quantity convert between unit presets.
enum Scale {
    /// A count, the same in every preset: the step.
    Count,
    /// One dimension of the preset.
    Of(PresetDim),
    /// A dimension cubed: the volume, a length cubed.
    Cubed(PresetDim),
}

fn scale(key: &str) -> Option<Scale> {
    Some(match key {
        keys::STEP => Scale::Count,
        keys::TIME => Scale::Of(PresetDim::Time),
        keys::TEMPERATURE => Scale::Of(PresetDim::Temperature),
        keys::POTENTIAL_ENERGY
        | keys::KINETIC_ENERGY
        | keys::TOTAL_ENERGY
        | keys::CONSERVED_ENERGY
        | keys::ENTHALPY => Scale::Of(PresetDim::Energy),
        keys::PRESSURE => Scale::Of(PresetDim::Pressure),
        keys::VOLUME => Scale::Cubed(PresetDim::Length),
        keys::DENSITY => Scale::Of(PresetDim::Density),
        _ => return None,
    })
}

/// The thermo block of `columns` (name, one cell per row), printed in
/// `from`'s units, with every named quantity in `to`'s.
///
/// The named quantities come first, in [`THERMO_KEYS`] order, then the
/// engine's own columns in the order given. `step` is an `i64` column, every
/// other a float column.
///
/// # Errors
///
/// `InvalidData` for what the file got wrong: two columns of one name,
/// columns of different lengths, a named quantity with a cell that is no
/// number, a step that is no whole number.
/// `InvalidInput` for a quantity `from` cannot be converted to `to` in
/// ([`UnitPreset::factor_to`]): the caller's choice of units.
pub(crate) fn thermo_block(
    columns: Vec<(String, Cells)>,
    from: &UnitPreset,
    to: &UnitPreset,
) -> io::Result<Block> {
    let bad_data = |message: String| io::Error::new(io::ErrorKind::InvalidData, message);
    let mut seen = std::collections::HashSet::new();
    if let Some((name, _)) = columns.iter().find(|(name, _)| !seen.insert(name.clone())) {
        return Err(bad_data(format!(
            "the thermo table has two `{name}` columns"
        )));
    }
    let factor = |dim| {
        from.factor_to(to, dim)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))
    };
    let rank = |name: &str| {
        THERMO_KEYS
            .iter()
            .position(|spec| spec.value == name)
            .unwrap_or(THERMO_KEYS.len())
    };
    let mut ordered = columns;
    // A stable sort: the engine's own columns keep their order after the
    // named ones.
    ordered.sort_by_key(|(name, _)| rank(name));

    let mut block = Block::new();
    for (name, cells) in ordered {
        let inserted = match (scale(&name), cells) {
            (Some(Scale::Count), Cells::Steps(steps)) => {
                block.insert(name.as_str(), Array1::from(steps).into_dyn(), None)
            }
            (None, Cells::Steps(_)) => {
                return Err(bad_data(format!("unexpected step column {name}")));
            }
            (None, Cells::Numbers(cells)) => {
                let validity = cells.iter().map(Option::is_some).collect();
                let values: Vec<F> = cells.into_iter().map(|c| c.unwrap_or(F::NAN)).collect();
                block.insert(
                    name.as_str(),
                    Array1::from(values).into_dyn(),
                    Some(validity),
                )
            }
            (None, Cells::Text(cells)) => {
                block.insert(name.as_str(), Array1::from(cells).into_dyn(), None)
            }
            (Some(scale), cells) => {
                let values = cells.values(&name).map_err(bad_data)?;
                match scale {
                    Scale::Count => {
                        let steps = values
                            .iter()
                            .map(|&v| {
                                whole(v)
                                    .ok_or_else(|| bad_data(format!("step {v} is no whole number")))
                            })
                            .collect::<io::Result<Vec<i64>>>()?;
                        block.insert(name.as_str(), Array1::from(steps).into_dyn(), None)
                    }
                    Scale::Of(dim) => {
                        block.insert(name.as_str(), scaled(values, factor(dim)?), None)
                    }
                    Scale::Cubed(dim) => {
                        block.insert(name.as_str(), scaled(values, factor(dim)?.powi(3)), None)
                    }
                }
            }
        };
        inserted.map_err(|e| bad_data(format!("thermo column `{name}`: {e}")))?;
    }
    Ok(block)
}

fn scaled(values: Vec<F>, factor: F) -> ndarray::ArrayD<F> {
    // The same preset converts by exactly one: the numbers stay the
    // engine's, bit for bit.
    let values = Array1::from(values);
    if factor == 1.0 {
        values.into_dyn()
    } else {
        (values * factor).into_dyn()
    }
}

/// `value` as a whole number, when it is one.
fn whole(value: F) -> Option<i64> {
    (value.fract() == 0.0 && value.abs() < 2f64.powi(53)).then_some(value as i64)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn column(block: &Block, key: &str) -> Vec<F> {
        block
            .get(key)
            .and_then(|c| c.get::<F>())
            .unwrap_or_else(|| panic!("no float column {key}"))
            .iter()
            .copied()
            .collect()
    }

    #[test]
    fn named_quantities_come_first_and_convert() {
        let block = thermo_block(
            vec![
                ("E_pair".into(), Cells::numbers(vec![-1.0, -2.0])),
                (
                    keys::POTENTIAL_ENERGY.into(),
                    Cells::numbers(vec![-10.0, -20.0]),
                ),
                (keys::STEP.into(), Cells::numbers(vec![0.0, 10.0])),
                (keys::VOLUME.into(), Cells::numbers(vec![1000.0, 1001.0])),
                (keys::TEMPERATURE.into(), Cells::numbers(vec![300.0, 301.0])),
            ],
            &UnitPreset::real(),
            &UnitPreset::openmm(),
        )
        .unwrap();
        assert_eq!(
            block.keys().collect::<Vec<_>>(),
            [
                keys::STEP,
                keys::TEMPERATURE,
                keys::POTENTIAL_ENERGY,
                keys::VOLUME,
                "E_pair"
            ]
        );
        assert_eq!(
            block
                .get(keys::STEP)
                .and_then(|c| c.get::<i64>())
                .unwrap()
                .iter()
                .copied()
                .collect::<Vec<_>>(),
            [0, 10]
        );
        // kcal/mol → kJ/mol is 4.184; Å³ → nm³ is 1e-3; K stays K.
        let energy = column(&block, keys::POTENTIAL_ENERGY);
        assert!((energy[0] - -41.84).abs() < 1e-12, "{energy:?}");
        let volume = column(&block, keys::VOLUME);
        assert!((volume[0] - 1.0).abs() < 1e-12, "{volume:?}");
        assert_eq!(column(&block, keys::TEMPERATURE), [300.0, 301.0]);
        // The engine's own column keeps its engine's numbers.
        assert_eq!(column(&block, "E_pair"), [-1.0, -2.0]);
    }

    #[test]
    fn the_same_preset_keeps_every_number() {
        let block = thermo_block(
            vec![(keys::PRESSURE.into(), Cells::numbers(vec![0.1, 0.2]))],
            &UnitPreset::real(),
            &UnitPreset::real(),
        )
        .unwrap();
        assert_eq!(column(&block, keys::PRESSURE), [0.1, 0.2]);
    }

    #[test]
    fn what_cannot_be_read_exactly_is_refused() {
        let real = UnitPreset::real();
        let twice = vec![
            (keys::TIME.into(), Cells::numbers(vec![0.0])),
            (keys::TIME.into(), Cells::numbers(vec![1.0])),
        ];
        let err = thermo_block(twice, &real, &real).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(err.to_string().contains("two `time` columns"), "{err}");
        let half_step = vec![(keys::STEP.into(), Cells::numbers(vec![0.5]))];
        let err = thermo_block(half_step, &real, &real).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(
            err.to_string().contains("step 0.5 is no whole number"),
            "{err}"
        );
        let reduced = vec![(keys::TOTAL_ENERGY.into(), Cells::numbers(vec![1.0]))];
        let err = thermo_block(reduced, &UnitPreset::lj(), &real).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
        assert!(err.to_string().contains("reduced lj units"), "{err}");
    }
}
