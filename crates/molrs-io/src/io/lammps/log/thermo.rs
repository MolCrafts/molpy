//! The thermo table of one LAMMPS run, in either style LAMMPS prints it.
//!
//! - `default` — one column per quantity under a header line: LAMMPS's
//!   `thermo_style one` and `custom`.
//! - `multi` — one block per output step, a `---- Step N ----- CPU = t (sec)
//!   ----` line then `Name = value` triples; read into the same table, its
//!   columns `Step`, `CPU`, then every quantity in the order printed.
//!
//! LAMMPS prints diagnostics between the rows: `WARNING:` lines and the
//! `SHAKE stats` / `RATTLE stats` blocks of a constraint fix. They are no
//! rows, and the table goes on after them; what is no row stays unconsumed,
//! so the run's warnings or `unparsed_log` keep it.

use std::io;

use super::matcher::{is_float, match_warning};
use super::{LammpsRun, LammpsThermo};
use crate::core::keys;
use crate::core::{Block, UnitPreset};
use crate::io::thermo::Cells;

/// The [`keys::THERMO_KEYS`] quantity a LAMMPS thermo keyword prints.
fn quantity(keyword: &str) -> Option<&'static str> {
    Some(match keyword {
        "Step" => keys::STEP,
        "Time" => keys::TIME,
        "Temp" => keys::TEMPERATURE,
        "PotEng" => keys::POTENTIAL_ENERGY,
        "KinEng" => keys::KINETIC_ENERGY,
        "TotEng" => keys::TOTAL_ENERGY,
        "Econserve" => keys::CONSERVED_ENERGY,
        "Enthalpy" => keys::ENTHALPY,
        "Press" => keys::PRESSURE,
        "Volume" => keys::VOLUME,
        "Density" => keys::DENSITY,
        _ => return None,
    })
}

impl LammpsRun {
    /// The run's thermo table as the one thermo schema every engine reader
    /// returns: a row per output step, each quantity LAMMPS names
    /// (`Step`, `Temp`, `PotEng`, `Press`, …) under its
    /// [`keys::THERMO_KEYS`] name and converted to the unit preset `units`;
    /// every other column (`E_pair`, `CPU`, `c_myTemp`) under LAMMPS's name,
    /// with LAMMPS's numbers. `None` for a run that printed no table.
    ///
    /// The table is printed in the run's LAMMPS unit style: the echoed
    /// [`units`](Self::units), or `deck_units` when the log echoes none.
    ///
    /// # Errors
    ///
    /// `InvalidInput` when the run's unit style is unknown (no echo and no
    /// `deck_units`), when `deck_units` contradicts the echo, when it or
    /// `units` names no built-in unit preset, or when a quantity cannot be
    /// converted (LAMMPS `lj` to any other preset); `InvalidData` when the
    /// table names a column twice or prints a step that is no whole number.
    pub fn thermo_block(&self, deck_units: Option<&str>, units: &str) -> io::Result<Option<Block>> {
        let refused = |message: String| io::Error::new(io::ErrorKind::InvalidInput, message);
        let printed = match (self.units.as_deref(), deck_units) {
            (Some(echoed), Some(stated)) if echoed != stated => {
                return Err(refused(format!(
                    "run {} echoes `units {echoed}`, not the `{stated}` stated",
                    self.index
                )));
            }
            (Some(echoed), _) => echoed,
            (None, Some(stated)) => stated,
            (None, None) => {
                return Err(refused(format!(
                    "run {} echoes no `units` command: state the deck's units",
                    self.index
                )));
            }
        };
        let from = UnitPreset::builtin(printed)
            .filter(|preset| preset.style().is_some())
            .ok_or_else(|| refused(format!("`{printed}` is no LAMMPS unit style")))?;
        let to = UnitPreset::builtin(units)
            .ok_or_else(|| refused(format!("`{units}` is no unit preset")))?;
        let Some(thermo) = &self.thermo else {
            return Ok(None);
        };
        let columns = thermo
            .columns
            .iter()
            .enumerate()
            .map(|(at, name)| {
                let key = quantity(name).map_or_else(|| name.clone(), str::to_owned);
                (key, Cells::numbers(thermo.rows.iter().map(|row| row[at])))
            })
            .collect();
        crate::io::thermo::thermo_block(columns, &from, &to)
            .map(Some)
            .map_err(|e| io::Error::new(e.kind(), format!("run {}: {e}", self.index)))
    }
}

/// How a run prints its thermo output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ThermoStyle {
    /// A header line, then one row per output step (`one`, `custom`).
    Columns,
    /// One block of `Name = value` triples per output step.
    Multi,
}

impl ThermoStyle {
    /// The style named `style`: `"default"` or `"multi"`.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for any other name: a table the reader cannot read is
    /// refused, never returned empty.
    pub(super) fn parse(style: &str) -> std::io::Result<Self> {
        match style {
            "default" => Ok(Self::Columns),
            "multi" => Ok(Self::Multi),
            other => Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!(
                    "thermo style `{other}` is none the LAMMPS log reader reads: \
                     `default` (a column per quantity: LAMMPS's `one` and `custom`) \
                     or `multi`"
                ),
            )),
        }
    }
}

/// The thermo table after a run's memory line in `lines`, which end before
/// its `Loop time` line, marking its lines consumed. `open`: the run has no
/// such line, and its last block may not be written whole.
///
/// # Errors
///
/// A table that cannot be read without guessing: a `multi` block naming
/// other quantities than the first, or an old-format constraint-stats row
/// (`type average delta`) that a three-column table's row could also be.
pub(super) fn parse_thermo(
    lines: &[&str],
    consumed: &mut [bool],
    style: ThermoStyle,
    open: bool,
) -> Result<Option<LammpsThermo>, String> {
    let start = lines
        .iter()
        .position(|line| super::matcher::match_memory(line.trim()).is_some())
        .map_or(0, |idx| idx + 1);
    let body: Vec<usize> = (start..lines.len())
        .filter(|&idx| !lines[idx].trim().is_empty())
        .collect();
    match style {
        ThermoStyle::Columns => columns(lines, consumed, &body),
        ThermoStyle::Multi => multi(lines, consumed, &body, open),
    }
}

fn columns(
    lines: &[&str],
    consumed: &mut [bool],
    body: &[usize],
) -> Result<Option<LammpsThermo>, String> {
    let Some((&header_idx, rest)) = body.split_first() else {
        return Ok(None);
    };
    let columns: Vec<String> = lines[header_idx]
        .split_whitespace()
        .map(str::to_string)
        .collect();
    let is_row = |parts: &[&str]| parts.len() == columns.len() && parts.iter().all(|p| is_float(p));

    let mut row_indices = Vec::new();
    let mut stats: Option<StatsRows> = None;
    for &idx in rest {
        let line = lines[idx].trim();
        if match_warning(line).is_some() {
            continue;
        }
        if is_constraint_stats_header(line) {
            stats = Some(StatsRows::Unseen);
            continue;
        }
        let parts: Vec<&str> = line.split_whitespace().collect();
        stats = stats.and_then(|rows| rows.after(&parts));
        if stats == Some(StatsRows::Bare) && is_row(&parts) {
            return Err(format!(
                "the constraint-stats row `{line}` could be a row of the \
                 {}-column thermo table it interleaves; add a column to the \
                 thermo_style, or use a LAMMPS that labels its rows (`Bond:`)",
                columns.len()
            ));
        }
        if stats.is_none() && is_row(&parts) {
            row_indices.push(idx);
        }
    }
    if row_indices.is_empty() {
        return Ok(None);
    }

    let rows = row_indices
        .iter()
        .map(|&idx| {
            lines[idx]
                .split_whitespace()
                .map(|p| p.parse::<f64>().map_err(|e| e.to_string()))
                .collect::<Result<Vec<f64>, _>>()
        })
        .collect::<Result<Vec<_>, _>>()?;
    consumed[header_idx] = true;
    let mut raw_lines = vec![lines[header_idx].to_string()];
    for &idx in &row_indices {
        consumed[idx] = true;
        raw_lines.push(lines[idx].to_string());
    }
    Ok(Some(LammpsThermo {
        columns,
        rows,
        raw_lines,
    }))
}

fn multi(
    lines: &[&str],
    consumed: &mut [bool],
    body: &[usize],
    open: bool,
) -> Result<Option<LammpsThermo>, String> {
    let mut columns: Option<Vec<String>> = None;
    let mut rows = Vec::new();
    let mut raw_lines = Vec::new();
    let mut at = 0;
    while at < body.len() {
        let Some((step, cpu)) = match_multi_header(lines[body[at]].trim()) else {
            at += 1;
            continue;
        };
        let mut block = vec![body[at]];
        let mut names = vec!["Step".to_owned(), "CPU".to_owned()];
        let mut values = vec![step, cpu];
        at += 1;
        while let Some(triples) = body
            .get(at)
            .and_then(|&idx| match_triples(lines[idx].trim()))
        {
            for (name, value) in triples {
                names.push(name.to_owned());
                values.push(value);
            }
            block.push(body[at]);
            at += 1;
        }
        let unfinished = open
            && at == body.len()
            && columns
                .as_ref()
                .is_none_or(|first| first.len() > names.len() && first.starts_with(&names));
        if unfinished {
            break;
        }
        match &columns {
            None => columns = Some(names),
            Some(first) if *first == names => {}
            Some(first) => {
                return Err(format!(
                    "the thermo block of step {step} prints {names:?}, the run's first \
                     {first:?}"
                ));
            }
        }
        rows.push(values);
        for idx in block {
            consumed[idx] = true;
            raw_lines.push(lines[idx].to_string());
        }
    }
    Ok(columns.map(|columns| LammpsThermo {
        columns,
        rows,
        raw_lines,
    }))
}

/// `---------------- Step 50 ----- CPU = 1.0190 (sec) ----------------`
/// as its step and CPU time.
fn match_multi_header(line: &str) -> Option<(f64, f64)> {
    let tokens: Vec<&str> = line.split_whitespace().collect();
    match tokens.as_slice() {
        [open, "Step", step, dashes, "CPU", "=", cpu, "(sec)", close]
            if [open, dashes, close]
                .iter()
                .all(|t| t.chars().all(|c| c == '-')) =>
        {
            Some((step.parse().ok()?, cpu.parse().ok()?))
        }
        _ => None,
    }
}

/// `TotEng = -5237.4580 KinEng = 1134.9186 Temp = 282.1005` as its
/// name–value pairs.
fn match_triples(line: &str) -> Option<Vec<(&str, f64)>> {
    let tokens: Vec<&str> = line.split_whitespace().collect();
    if tokens.is_empty() || !tokens.len().is_multiple_of(3) {
        return None;
    }
    tokens
        .chunks(3)
        .map(|triple| match triple {
            [name, "=", value] => value.parse().ok().map(|v| (*name, v)),
            _ => None,
        })
        .collect()
}

/// The first line of a constraint fix's statistics: `SHAKE stats
/// (type/ave/delta) on step 100`, `RATTLE stats …`.
fn is_constraint_stats_header(line: &str) -> bool {
    line.starts_with("SHAKE stats") || line.starts_with("RATTLE stats")
}

/// The rows of a constraint fix's statistics seen so far: none yet, or
/// labelled (`Bond:  4  1.111  1.4e-05  12`, as newer LAMMPS prints them),
/// or bare (`4 1.111 1.44264e-05`) — a type, its average and spread, and
/// optionally a count. One block keeps one form.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StatsRows {
    Unseen,
    Labelled,
    Bare,
}

impl StatsRows {
    /// The block after the line `parts`, or `None` when that line is none
    /// of its rows and the block has ended.
    fn after(self, parts: &[&str]) -> Option<Self> {
        let labelled = matches!(parts.first(), Some(&("Bond:" | "Angle:")));
        let bare = (3..=4).contains(&parts.len())
            && parts[0].parse::<u64>().is_ok()
            && parts[1..].iter().all(|p| is_float(p));
        match self {
            Self::Unseen | Self::Labelled if labelled => Some(Self::Labelled),
            Self::Unseen | Self::Bare if bare => Some(Self::Bare),
            _ => None,
        }
    }
}
