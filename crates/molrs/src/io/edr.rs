//! GROMACS `.edr` energy files, read into the thermo schema.
//!
//! The layout is `src/gromacs/fileio/enxio.cpp` at `enx_version` 5 (every
//! GROMACS since 4.6), all of it XDR:
//!
//! - **names**, once: int `-55555`, int version, int `nre`, then `nre` ×
//!   (XDR string name, XDR string unit);
//! - **frames**, to the end: a real probe (`-2e10`), int `-7777777`, int
//!   version, double `t` (ps), int64 `step`, int `nsum`, int64 `nsteps`,
//!   double `dt`, int `nre`, int reserved, int `nblock`, per block int `id`
//!   and int `nsub`, per sub-block int type and int count, int `e_size`, two
//!   reserved ints; then `nre` × real `e` (each followed by two reals, its
//!   sum of squared deviations and its sum, when `nsum > 0`), then each
//!   sub-block's values.
//!
//! A real is a float in a single-precision file and a double in a
//! double-precision one; `e_size` is `nre · 4 · sizeof(real)`, which tells
//! them apart. Names and units are GROMACS's (`ebin.cpp`, `units.h`):
//! energies in `kJ/mol`, `Temperature` in `K`, `Pressure` in `bar`,
//! `Volume` in `nm^3`, `Density` in `kg/m^3`.

use std::io::{self, BufRead, BufReader, Cursor, Read, Seek};

use super::Source;
use super::thermo::{Cells, thermo_block};
use super::xdr::{decode_f64, decode_i32, decode_i64, decode_real, decode_string};
use crate::core::keys;
use crate::core::{Block, UnitPreset, UnitRegistry};
use crate::op::F;

/// The `.edr` format version this reader reads (`enx_version`).
const VERSION: i32 = 5;
/// The int that opens the names (`do_enxnms_count`).
const NAMES_MAGIC: i32 = -55555;
/// The int that opens a frame header (`do_eheader`).
const FRAME_MAGIC: i32 = -7777777;
/// A frame header's first real is below this (`first_real_to_check`).
const PROBE_BELOW: f64 = -1e10;

/// The [`keys::THERMO_KEYS`] quantity a GROMACS term is, and the unit
/// GROMACS writes it in.
fn quantity(term: &str) -> Option<(&'static str, &'static str)> {
    Some(match term {
        "Potential" => (keys::POTENTIAL_ENERGY, "kJ/mol"),
        "Kinetic En." => (keys::KINETIC_ENERGY, "kJ/mol"),
        "Total Energy" => (keys::TOTAL_ENERGY, "kJ/mol"),
        "Conserved En." => (keys::CONSERVED_ENERGY, "kJ/mol"),
        "Enthalpy" => (keys::ENTHALPY, "kJ/mol"),
        "Temperature" => (keys::TEMPERATURE, "K"),
        "Pressure" => (keys::PRESSURE, "bar"),
        "Volume" => (keys::VOLUME, "nm^3"),
        "Density" => (keys::DENSITY, "kg/m^3"),
        _ => return None,
    })
}

/// Instantaneous GROMACS energy samples, in header order.
#[derive(Debug)]
pub struct Edr {
    terms: Vec<Term>,
    series: Series,
}

/// Read a version-5 GROMACS energy file in single or double precision.
/// Unsupported headers, inconsistent frames and truncated payloads are errors.
pub fn read_edr<'a>(src: impl Into<Source<'a>>) -> io::Result<Edr> {
    let src = src.into();
    EdrReader::new(src.reader()?)
        .and_then(|mut reader| reader.read_chunk(usize::MAX))
        .map_err(|e| super::invalid_data(format!("{}: {e}", src.name())))
}

impl Edr {
    /// Term names paired with their units, including empty units.
    pub fn units(&self) -> impl Iterator<Item = (&str, &str)> {
        self.terms
            .iter()
            .map(|t| (t.name.as_str(), t.unit.as_str()))
    }

    /// Integer steps, time in ps and each instantaneous term in its file units.
    pub fn block(&self) -> io::Result<Block> {
        use ndarray::Array1;
        let mut block = Block::new();
        block
            .insert(
                keys::STEP,
                Array1::from(self.series.steps.clone()).into_dyn(),
                None,
            )
            .map_err(super::invalid_data)?;
        for (name, values) in std::iter::once((keys::TIME, &self.series.times)).chain(
            self.terms
                .iter()
                .map(|t| t.name.as_str())
                .zip(&self.series.terms),
        ) {
            block
                .insert(name, Array1::from(values.clone()).into_dyn(), None)
                .map_err(super::invalid_data)?;
        }
        Ok(block)
    }

    /// Convert recognized quantities to the thermo schema and unit preset.
    /// Other columns retain their original names and units.
    pub fn thermo_block(&self, units: &str) -> io::Result<Block> {
        let to = UnitPreset::builtin(units).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("`{units}` is no unit preset"),
            )
        })?;
        let density = UnitRegistry::global()
            .factor("kilogram / meter ** 3", UnitPreset::openmm().density())
            .map_err(super::invalid_data)?;
        let mut columns = vec![
            (
                keys::STEP.to_owned(),
                Cells::Steps(self.series.steps.clone()),
            ),
            (
                keys::TIME.to_owned(),
                Cells::numbers(self.series.times.iter().copied()),
            ),
        ];
        for (term, values) in self.terms.iter().zip(&self.series.terms) {
            let key = quantity(&term.name).map_or(term.name.as_str(), |(key, _)| key);
            let scale = if term.name == "Density" { density } else { 1.0 };
            columns.push((
                key.to_owned(),
                Cells::numbers(values.iter().map(|v| v * scale)),
            ));
        }
        thermo_block(columns, &UnitPreset::openmm(), &to)
    }
}

/// One energy term of the names section.
#[derive(Debug, Clone)]
struct Term {
    name: String,
    unit: String,
}

/// The values of every frame, by term.
#[derive(Debug)]
struct Series {
    steps: Vec<i64>,
    times: Vec<F>,
    terms: Vec<Vec<F>>,
}

/// A decode error as what it means here: running out of bytes is a
/// truncated file.
fn short(e: io::Error) -> String {
    if e.kind() == io::ErrorKind::UnexpectedEof {
        "truncated".to_owned()
    } else {
        e.to_string()
    }
}

/// A count read from the file, refused when negative.
fn count(r: &mut impl Read, what: &str) -> Result<usize, String> {
    let n = decode_i32(r).map_err(short)?;
    usize::try_from(n).map_err(|_| format!("{what} is {n}"))
}

/// Bounded GROMACS energy reader. Chunks preserve the header and file units.
pub struct EdrReader<R> {
    reader: BufReader<R>,
    terms: Vec<Term>,
    double: bool,
    index: usize,
}
impl EdrReader<Box<dyn super::reader::ReadSeek>> {
    /// Open a file or own a copy of an in-memory source for incremental reads.
    pub fn open<'a>(src: impl Into<Source<'a>>) -> io::Result<Self> {
        Self::new(src.into().owned_reader()?)
    }
}
impl<R: Read + Seek> EdrReader<R> {
    /// Read the names and probe the first record without consuming it.
    pub fn new(source: R) -> io::Result<Self> {
        let mut reader = BufReader::new(source);
        let terms = names(&mut reader)
            .map_err(|e| super::invalid_data(format!("the energy names: {e}")))?;
        let double = if reader.fill_buf()?.is_empty() {
            false
        } else {
            let pos = reader.stream_position()?;
            let mut header = Vec::new();
            reader.by_ref().take(12).read_to_end(&mut header)?;
            reader.seek(io::SeekFrom::Start(pos))?;
            precision(&header).map_err(super::invalid_data)?
        };
        Ok(Self {
            reader,
            terms,
            double,
            index: 0,
        })
    }
    /// Decode at most n samples. An empty chunk indicates EOF.
    pub fn read_chunk(&mut self, n: usize) -> io::Result<Edr> {
        if n == 0 {
            return Err(super::invalid_data("zero chunk length"));
        }
        let mut series = Series {
            steps: vec![],
            times: vec![],
            terms: vec![vec![]; self.terms.len()],
        };
        while series.steps.len() < n && !self.reader.fill_buf()?.is_empty() {
            frame(&mut self.reader, self.double, &mut series)
                .map_err(|e| super::invalid_data(format!("frame {}: {e}", self.index)))?;
            self.index += 1;
        }
        Ok(Edr {
            terms: self.terms.clone(),
            series,
        })
    }
}

/// The names section: every term's name and unit.
fn names(r: &mut impl Read) -> Result<Vec<Term>, String> {
    let magic = decode_i32(r).map_err(short)?;
    if magic > 0 {
        return Err(format!(
            "a pre-4.0 energy file (version 1, {magic} terms); this reader reads version {VERSION}"
        ));
    }
    if magic != NAMES_MAGIC {
        return Err(format!(
            "magic {magic}, not GROMACS's {NAMES_MAGIC}: no .edr"
        ));
    }
    let version = decode_i32(r).map_err(short)?;
    if version != VERSION {
        return Err(format!(
            "version {version}; this reader reads version {VERSION}"
        ));
    }
    let n = count(r, "the term count")?;
    let mut seen = std::collections::HashSet::from([keys::STEP.to_owned(), keys::TIME.to_owned()]);
    let mut terms = Vec::new();
    for _ in 0..n {
        let name = decode_string(r).map_err(short)?;
        let unit = decode_string(r).map_err(short)?;
        if !seen.insert(name.clone()) {
            return Err(format!("duplicate column {name}"));
        }
        if let Some((_, expected)) = quantity(&name)
            && unit != expected
        {
            return Err(format!(
                "`{name}` is in `{unit}`, not the `{expected}` GROMACS writes it in"
            ));
        }
        terms.push(Term { name, unit });
    }
    Ok(terms)
}

/// Whether the frames hold doubles: the first frame's probe and magic read
/// as a float, or else as a double.
fn precision(frames: &[u8]) -> Result<bool, String> {
    let opens = |is_double: bool| {
        let mut r = Cursor::new(frames);
        matches!(
            (decode_real(&mut r, is_double), decode_i32(&mut r)),
            (Ok(probe), Ok(FRAME_MAGIC)) if probe < PROBE_BELOW
        )
    };
    match (opens(false), opens(true)) {
        (true, _) => Ok(false),
        (false, true) => Ok(true),
        (false, false) => Err(format!(
            "frame 0: no frame header (a real below {PROBE_BELOW}, then {FRAME_MAGIC})"
        )),
    }
}

/// A sub-block's XDR type (`XdrDataType`) and value count.
struct SubBlock {
    kind: i32,
    n: usize,
}

/// One frame: its header, its energies, its blocks skipped.
fn frame(r: &mut impl Read, is_double: bool, series: &mut Series) -> Result<(), String> {
    let real_size = if is_double { 8 } else { 4 };
    let probe = decode_real(r, is_double).map_err(short)?;
    if !probe.is_finite() || probe >= PROBE_BELOW {
        return Err(format!("invalid frame probe {probe}"));
    }
    let magic = decode_i32(r).map_err(short)?;
    if magic != FRAME_MAGIC {
        return Err(format!("magic {magic}, not {FRAME_MAGIC}"));
    }
    let version = decode_i32(r).map_err(short)?;
    if version != VERSION {
        return Err(format!(
            "version {version}; this reader reads version {VERSION}"
        ));
    }
    let time = decode_f64(r).map_err(short)?;
    let step = decode_i64(r).map_err(short)?;
    let nsum = count(r, "nsum")?;
    decode_i64(r).map_err(short)?; // nsteps
    decode_f64(r).map_err(short)?; // dt
    let nre = count(r, "the term count")?;
    if nre != series.terms.len() {
        return Err(format!(
            "{nre} terms, the names section {}",
            series.terms.len()
        ));
    }
    decode_i32(r).map_err(short)?; // reserved
    let nblock = count(r, "the block count")?;
    let mut sub_blocks = Vec::new();
    for _ in 0..nblock {
        decode_i32(r).map_err(short)?; // block id
        for _ in 0..count(r, "a sub-block count")? {
            let kind = decode_i32(r).map_err(short)?;
            let n = count(r, "a sub-block size")?;
            sub_blocks.push(SubBlock { kind, n });
        }
    }
    let e_size = decode_i32(r).map_err(short)?;
    if usize::try_from(e_size).ok() != Some(nre * 4 * real_size) {
        return Err(format!(
            "e_size {e_size}, not {} for {nre} terms of {real_size}-byte reals",
            nre * 4 * real_size
        ));
    }
    decode_i32(r).map_err(short)?; // reserved
    decode_i32(r).map_err(short)?; // reserved

    for values in &mut series.terms {
        values.push(decode_real(r, is_double).map_err(short)?);
        if nsum > 0 {
            decode_real(r, is_double).map_err(short)?; // sum of squared deviations
            decode_real(r, is_double).map_err(short)?; // sum
        }
    }
    for sub in sub_blocks {
        let width = match sub.kind {
            0 | 1 => 4, // int, float
            2 | 3 => 8, // double, int64
            4 | 5 => {
                return Err(
                    "a block of characters or strings, which this reader does not skip".into(),
                );
            }
            other => return Err(format!("a sub-block of XDR type {other}")),
        };
        let skip = (sub.n * width) as u64;
        if io::copy(&mut r.take(skip), &mut io::sink()).map_err(short)? != skip {
            return Err("truncated".into());
        }
    }
    series.steps.push(step);
    series.times.push(time);
    Ok(())
}

#[cfg(test)]
mod tests;
