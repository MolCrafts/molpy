//! OpenMM's `StateDataReporter` output, read into the thermo schema.
//!
//! The reporter writes one header line, `#"Step","Time (ps)",…` (each name
//! quoted, joined by its separator, `,` by default), then one row per report.
//! Its names and units are fixed (`openmm/app/statedatareporter.py`,
//! `_constructHeaders`): time in ps, energies in kJ/mol, temperature in K,
//! box volume in nm³ and density in g/mL — the `openmm` unit preset. A row's
//! progress (`50.0%`) and remaining time (`0:01:23`) are text, and its speed
//! is `--` until the first interval has elapsed.

use std::io;

use super::Source;
use super::thermo::{Cells, thermo_block};
use crate::core::keys;
use crate::core::{Block, UnitPreset};
use crate::op::F;

/// The [`keys::THERMO_KEYS`] quantity a reporter column prints.
fn quantity(header: &str) -> Option<&'static str> {
    Some(match header {
        "Step" => keys::STEP,
        "Time (ps)" => keys::TIME,
        "Potential Energy (kJ/mole)" => keys::POTENTIAL_ENERGY,
        "Kinetic Energy (kJ/mole)" => keys::KINETIC_ENERGY,
        "Total Energy (kJ/mole)" => keys::TOTAL_ENERGY,
        "Temperature (K)" => keys::TEMPERATURE,
        "Box Volume (nm^3)" => keys::VOLUME,
        "Density (g/mL)" => keys::DENSITY,
        _ => return None,
    })
}

/// The cell OpenMM prints for a value it has none of yet (the speed before
/// the first interval, the remaining time before the first step).
const NO_VALUE: &str = "--";

/// Read an OpenMM `StateDataReporter` file into the thermo block: a row per
/// report, each quantity the reporter names (`Step`, `Time (ps)`,
/// `Potential Energy (kJ/mole)`, …) under its [`keys::THERMO_KEYS`] name and
/// converted to the unit preset `units`, every other column (`Speed
/// (ns/day)`, `Progress (%)`) under OpenMM's name — numbers where its cells
/// are numbers (a `--` cell a null), OpenMM's text otherwise.
///
/// # Errors
///
/// `InvalidInput` when `units` names no built-in unit preset, or one the
/// `openmm` preset cannot be converted to (`lj`); `InvalidData` for a file
/// that is not the reporter's: no `#"…"` header first, a second header, a
/// row with another number of cells than the header, or a named quantity
/// with a cell that is no number.
pub fn read_openmm_state_data<'a>(src: impl Into<Source<'a>>, units: &str) -> io::Result<Block> {
    let src = src.into();
    let to = UnitPreset::builtin(units).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("`{units}` is no unit preset"),
        )
    })?;
    let columns =
        parse(&src.text()?).map_err(|e| super::invalid_data(format!("{}: {e}", src.name())))?;
    thermo_block(columns, &UnitPreset::openmm(), &to)
        .map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", src.name())))
}

/// The columns of the reporter's text, named as [`thermo_block`] takes them.
fn parse(text: &str) -> Result<Vec<(String, Cells)>, String> {
    let mut lines = text
        .lines()
        .enumerate()
        .filter(|(_, line)| !line.trim().is_empty());
    let (_, first) = lines
        .next()
        .ok_or("the file is empty: no StateDataReporter header")?;
    let (names, separator) = header(first.trim())?;
    let mut cells: Vec<Vec<&str>> = vec![Vec::new(); names.len()];
    for (at, line) in lines {
        let line = line.trim();
        if line.starts_with('#') {
            return Err(format!("line {}: a second header", at + 1));
        }
        let row: Vec<&str> = match &separator {
            Some(separator) => line.split(separator.as_str()).map(str::trim).collect(),
            None => vec![line],
        };
        if row.len() != names.len() {
            return Err(format!(
                "line {}: {} cells, the header names {}",
                at + 1,
                row.len(),
                names.len()
            ));
        }
        for (column, cell) in cells.iter_mut().zip(row) {
            column.push(cell);
        }
    }
    Ok(names
        .into_iter()
        .zip(cells)
        .map(|(name, column)| {
            let key = quantity(&name).map_or(name, str::to_owned);
            (key, printed(&column))
        })
        .collect())
}

/// `#"Step","Time (ps)"` as its names and their separator (`None` for a
/// header of one name, whose rows are one cell).
fn header(line: &str) -> Result<(Vec<String>, Option<String>), String> {
    let quoted = line
        .strip_prefix("#\"")
        .and_then(|rest| rest.strip_suffix('"'))
        .ok_or_else(|| {
            format!("`{line}` is no StateDataReporter header (`#\"Step\",\"Time (ps)\",…`)")
        })?;
    let Some(close) = quoted.find('"') else {
        return Ok((vec![quoted.to_owned()], None));
    };
    let after = &quoted[close + 1..];
    let separator = after
        .find('"')
        .map(|open| &after[..open])
        .filter(|separator| !separator.is_empty())
        .ok_or_else(|| format!("`{line}` joins its names by no separator"))?;
    let names = quoted
        .split(&format!("\"{separator}\""))
        .map(str::to_owned)
        .collect();
    Ok((names, Some(separator.to_owned())))
}

/// A column's cells: numbers when each is a number or [`NO_VALUE`], the
/// reporter's text otherwise.
fn printed(column: &[&str]) -> Cells {
    let numbers: Option<Vec<Option<F>>> = column
        .iter()
        .map(|cell| match *cell {
            NO_VALUE => Some(None),
            cell => cell.parse::<F>().ok().map(Some),
        })
        .collect();
    numbers.map_or_else(
        || Cells::Text(column.iter().map(|cell| (*cell).to_owned()).collect()),
        Cells::Numbers,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn floats(block: &Block, key: &str) -> Vec<F> {
        block
            .get(key)
            .and_then(|c| c.get::<F>())
            .unwrap_or_else(|| panic!("no float column {key}"))
            .iter()
            .copied()
            .collect()
    }

    /// The header and rows as `StateDataReporter(step=True, time=True,
    /// potentialEnergy=True, kineticEnergy=True, totalEnergy=True,
    /// temperature=True, volume=True, density=True, speed=True,
    /// progress=True, totalSteps=200)` prints them.
    const REPORT: &str = "\
#\"Progress (%)\",\"Step\",\"Time (ps)\",\"Potential Energy (kJ/mole)\",\"Kinetic Energy (kJ/mole)\",\"Total Energy (kJ/mole)\",\"Temperature (K)\",\"Box Volume (nm^3)\",\"Density (g/mL)\",\"Speed (ns/day)\"
50.0%,100,0.20000000000000004,-418.4,125.52,-292.88,300.0,27.0,0.998,--
100.0%,200,0.4000000000000001,-460.24,129.704,-330.536,310.0,27.1,0.995,12.3
";

    #[test]
    fn each_reported_quantity_is_read_under_its_thermo_key() {
        let block = read_openmm_state_data(REPORT.as_bytes(), "real").unwrap();
        assert_eq!(
            block.keys().collect::<Vec<_>>(),
            [
                "step",
                "time",
                "temperature",
                "potential_energy",
                "kinetic_energy",
                "total_energy",
                "volume",
                "density",
                "Progress (%)",
                "Speed (ns/day)"
            ]
        );
        let steps: Vec<i64> = block
            .get("step")
            .and_then(|c| c.get::<i64>())
            .unwrap()
            .iter()
            .copied()
            .collect();
        assert_eq!(steps, [100, 200]);
        // `openmm` to `real`: ps → fs 1e3, kJ/mol → kcal/mol 1/4.184,
        // nm³ → Å³ 1e3; K and g/mL are the same in both.
        let close = |got: Vec<F>, want: [F; 2]| {
            for (g, w) in got.iter().zip(want) {
                assert!(
                    (g - w).abs() <= 1e-9 * w.abs().max(1.0),
                    "{got:?} vs {want:?}"
                );
            }
        };
        close(floats(&block, "time"), [200.0, 400.0]);
        close(floats(&block, "potential_energy"), [-100.0, -110.0]);
        close(floats(&block, "kinetic_energy"), [30.0, 31.0]);
        close(floats(&block, "total_energy"), [-70.0, -79.0]);
        close(floats(&block, "temperature"), [300.0, 310.0]);
        close(floats(&block, "volume"), [27000.0, 27100.0]);
        close(floats(&block, "density"), [0.998, 0.995]);
        // The speed is OpenMM's number, null before the first interval;
        // the progress is OpenMM's text.
        assert_eq!(block.validity("Speed (ns/day)"), Some(&[false, true][..]));
        assert_eq!(floats(&block, "Speed (ns/day)")[1], 12.3);
        let progress: Vec<String> = block
            .get("Progress (%)")
            .and_then(|c| c.get::<String>())
            .unwrap()
            .iter()
            .cloned()
            .collect();
        assert_eq!(progress, ["50.0%", "100.0%"]);
    }

    #[test]
    fn another_separator_and_a_single_column_read_alike() {
        let tabs = "#\"Step\"\t\"Temperature (K)\"\n10\t300.5\n";
        let block = read_openmm_state_data(tabs.as_bytes(), "openmm").unwrap();
        assert_eq!(floats(&block, "temperature"), [300.5]);
        let one = "#\"Temperature (K)\"\n300.5\n301.5\n";
        let block = read_openmm_state_data(one.as_bytes(), "openmm").unwrap();
        assert_eq!(floats(&block, "temperature"), [300.5, 301.5]);
    }

    #[test]
    fn what_is_not_the_reporters_output_is_refused() {
        let refused = |text: &str| {
            let err = read_openmm_state_data(text.as_bytes(), "openmm").unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::InvalidData, "{err}");
            err.to_string()
        };
        assert!(refused("").contains("the file is empty"));
        assert!(refused("Step,Temp\n0,300\n").contains("no StateDataReporter header"));
        assert!(
            refused("#\"Step\",\"Time (ps)\"\n0\n").contains("line 2: 1 cells, the header names 2")
        );
        assert!(refused("#\"Step\"\n0\n#\"Step\"\n10\n").contains("line 3: a second header"));
        assert!(refused("#\"Step\"\n--\n").contains("`step` row 0 holds no value"));
        assert!(
            refused("#\"Temperature (K)\"\nhot\n").contains("`temperature` holds `hot`, no number")
        );
    }

    #[test]
    fn units_it_cannot_be_stated_in_are_refused() {
        let text = "#\"Temperature (K)\"\n300\n";
        for units in ["lj", "furlongs"] {
            let err = read_openmm_state_data(text.as_bytes(), units).unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::InvalidInput, "{err}");
        }
    }
}
