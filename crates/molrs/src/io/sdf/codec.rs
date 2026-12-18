//! The SDF / MDL molfile codec (V2000 and molecular V3000 CTAB).

use crate::io::reader::{FrameReader, ReadSeek, Reader, TrajectoryReader};
use crate::io::{Source, invalid_data};
use molrs::core::Block;
use molrs::core::Frame;
use molrs::op::{F, Idx};
use ndarray::{Array1, IxDyn};
use std::collections::HashSet;
use std::io::{BufRead, Seek};

mod v3000;

fn to_array_float(vec: Vec<F>, len: usize) -> std::io::Result<ndarray::ArrayD<F>> {
    Ok(Array1::from_vec(vec)
        .into_shape_with_order(IxDyn(&[len]))
        .map_err(invalid_data)?
        .into_dyn())
}

fn to_array_uint(vec: Vec<Idx>, len: usize) -> std::io::Result<ndarray::ArrayD<Idx>> {
    Ok(Array1::<Idx>::from_vec(vec)
        .into_shape_with_order(IxDyn(&[len]))
        .map_err(invalid_data)?
        .into_dyn())
}

/// Slice `[start..end)` clamped to `s.len()`.
fn substr(s: &str, start: usize, end: usize) -> &str {
    let len = s.len();
    if start >= len {
        return "";
    }
    s.get(start..end.min(len)).unwrap_or_default()
}

/// Parsed V2000 counts line.
#[derive(Debug, Clone, Copy)]
struct Counts {
    atoms: usize,
    bonds: usize,
}

fn parse_counts_line(line: &str) -> std::io::Result<Counts> {
    if line.len() < 6 {
        return Err(invalid_data("counts line too short"));
    }
    if line.contains("V3") || !line.is_ascii() {
        return Err(invalid_data("invalid V2000 counts line"));
    }
    let atoms = substr(line, 0, 3)
        .trim()
        .parse::<usize>()
        .map_err(invalid_data)?;
    let bonds = substr(line, 3, 6)
        .trim()
        .parse::<usize>()
        .map_err(invalid_data)?;
    Ok(Counts { atoms, bonds })
}

#[derive(Debug, Clone)]
struct SdfAtom {
    element: String,
    x: F,
    y: F,
    z: F,
    properties: AtomProperties,
}

/// Properties use MDL CTfile units. A zero map, isotope or radical code
/// denotes an unstated property, not an atom or mass numbered zero.
#[derive(Debug, Clone, Default)]
struct AtomProperties {
    charge: i64,
    isotope: Idx,
    map: Idx,
    radical: Idx,
    parity: Idx,
    valence: Idx,
}

fn field(line: &str, start: usize, end: usize) -> std::io::Result<i32> {
    let raw = substr(line, start, end).trim();
    if raw.is_empty() {
        return Ok(0);
    }
    raw.parse().map_err(invalid_data)
}

fn unsigned(v: i32, max: i32, what: &str) -> std::io::Result<Idx> {
    if !(0..=max).contains(&v) {
        return Err(invalid_data(format!("invalid SDF {what}: {v}")));
    }
    Ok(v as Idx)
}

// V2000 encodes an offset from the mass number of the principal
// isotope. The usual rounded standard weight is not that mass number
// (notably for B, Br, Cu, Zn and Se).
fn isotope(symbol: &str, difference: i32) -> std::io::Result<Idx> {
    if difference == 0 {
        return Ok(0);
    }
    if !(-3..=4).contains(&difference) {
        return Err(invalid_data("SDF mass difference outside -3..4"));
    }
    let mass = match symbol {
        "H" => 1,
        "He" => 4,
        "Li" => 7,
        "Be" => 9,
        "B" => 11,
        "C" => 12,
        "N" => 14,
        "O" => 16,
        "F" => 19,
        "Ne" => 20,
        "Na" => 23,
        "Mg" => 24,
        "Al" => 27,
        "Si" => 28,
        "P" => 31,
        "S" => 32,
        "Cl" => 35,
        "Ar" => 40,
        "K" => 39,
        "Ca" => 40,
        "Sc" => 45,
        "Ti" => 48,
        "V" => 51,
        "Cr" => 52,
        "Mn" => 55,
        "Fe" => 56,
        "Co" => 59,
        "Ni" => 58,
        "Cu" => 63,
        "Zn" => 64,
        "Ga" => 69,
        "Ge" => 74,
        "As" => 75,
        "Se" => 80,
        "Br" => 79,
        "Kr" => 84,
        "Rb" => 85,
        "Sr" => 88,
        "Y" => 89,
        "Zr" => 90,
        "Nb" => 93,
        "Mo" => 98,
        "Ru" => 102,
        "Rh" => 103,
        "Pd" => 106,
        "Ag" => 107,
        "Cd" => 114,
        "In" => 115,
        "Sn" => 120,
        "Sb" => 121,
        "Te" => 130,
        "I" => 127,
        "Xe" => 132,
        _ => {
            return Err(invalid_data(format!(
                "unknown mass difference reference for {symbol}, use M  ISO"
            )));
        }
    };
    let value = mass + difference;
    if value <= 0 {
        return Err(invalid_data("nonpositive isotope mass number"));
    }
    Ok(value as Idx)
}

fn parse_atom_line(line: &str) -> std::io::Result<SdfAtom> {
    if line.len() < 34 || !line.is_ascii() {
        return Err(invalid_data("atom line too short"));
    }
    let x = substr(line, 0, 10)
        .trim()
        .parse::<F>()
        .map_err(invalid_data)?;
    let y = substr(line, 10, 20)
        .trim()
        .parse::<F>()
        .map_err(invalid_data)?;
    let z = substr(line, 20, 30)
        .trim()
        .parse::<F>()
        .map_err(invalid_data)?;
    // The atom symbol (columns 32-34) is a mandatory V2000 field, kept as the
    // file spells it. A blank one is a malformed record, not a placeholder.
    let element = substr(line, 31, 34).trim().to_string();
    if element.is_empty() {
        return Err(invalid_data(format!(
            "atom line has a blank atom symbol (columns 32-34): {line:?}"
        )));
    }
    let code = unsigned(field(line, 36, 39)?, 7, "atom charge code")?;
    let properties = AtomProperties {
        charge: if code == 0 { 0 } else { 4 - code as i64 },
        radical: if code == 4 { 2 } else { 0 },
        map: unsigned(field(line, 60, 63)?, 999, "atom map")?,
        isotope: isotope(&element, field(line, 34, 36)?)?,
        parity: unsigned(field(line, 39, 42)?, 3, "atom parity")?,
        valence: unsigned(field(line, 48, 51)?, 15, "atom valence")?,
    };
    Ok(SdfAtom {
        element,
        x,
        y,
        z,
        properties,
    })
}

#[derive(Debug, Clone, Copy)]
struct SdfBond {
    i: Idx, // 1-based in source
    j: Idx,
    order: Idx,
    stereo: Idx,
}

fn parse_bond_line(line: &str) -> std::io::Result<SdfBond> {
    if line.len() < 9 {
        return Err(invalid_data("bond line too short"));
    }
    let i = substr(line, 0, 3)
        .trim()
        .parse::<Idx>()
        .map_err(invalid_data)?;
    let j = substr(line, 3, 6)
        .trim()
        .parse::<Idx>()
        .map_err(invalid_data)?;
    let order = substr(line, 6, 9)
        .trim()
        .parse::<Idx>()
        .map_err(invalid_data)?;
    let stereo = unsigned(field(line, 9, 12)?, 6, "bond stereo")?;
    if !matches!(stereo, 0 | 1 | 3 | 4 | 6) {
        return Err(invalid_data("invalid V2000 bond stereo code"));
    }
    Ok(SdfBond {
        i,
        j,
        order,
        stereo,
    })
}

// V2000 M CHG/RAD supersede the atom-block charge code together. M ISO
// similarly replaces all mass differences. Lists can span several lines.
#[derive(Default)]
struct PropertyLists {
    charges: bool,
    isotopes: bool,
}

impl PropertyLists {
    fn read(&mut self, line: &str, atoms: &mut [SdfAtom]) -> std::io::Result<()> {
        let mut words = line.split_ascii_whitespace();
        if words.next() != Some("M") {
            return Ok(());
        }
        let Some(kind @ ("CHG" | "RAD" | "ISO")) = words.next() else {
            return Ok(());
        };
        if kind == "ISO" && !self.isotopes {
            for a in atoms.iter_mut() {
                a.properties.isotope = 0;
            }
            self.isotopes = true;
        } else if kind != "ISO" && !self.charges {
            for a in atoms.iter_mut() {
                a.properties.charge = 0;
                a.properties.radical = 0;
            }
            self.charges = true;
        }
        let mut read = || -> std::io::Result<i32> {
            words
                .next()
                .ok_or_else(|| invalid_data("short SDF property list"))?
                .parse()
                .map_err(invalid_data)
        };
        let count = read()?;
        if !(1..=8).contains(&count) {
            return Err(invalid_data("invalid SDF property count"));
        }
        for _ in 0..count {
            let index = read()?;
            let atom = usize::try_from(index)
                .ok()
                .and_then(|i| i.checked_sub(1))
                .and_then(|i| atoms.get_mut(i))
                .ok_or_else(|| invalid_data("SDF property references out-of-range atom"))?;
            let value = read()?;
            match kind {
                "CHG" if (-15..=15).contains(&value) => atom.properties.charge = i64::from(value),
                "ISO" if value > 0 => atom.properties.isotope = unsigned(value, 999, "isotope")?,
                "RAD" if (1..=3).contains(&value) => atom.properties.radical = value as Idx,
                _ => return Err(invalid_data(format!("invalid M  {kind} value {value}"))),
            }
        }
        if words.next().is_some() {
            return Err(invalid_data("extra values in SDF property list"));
        }
        Ok(())
    }
}

fn build_frame(atoms: &[SdfAtom], bonds: &[SdfBond], program: &str) -> std::io::Result<Frame> {
    let n = atoms.len();
    let mut x_vec = Vec::with_capacity(n);
    let mut y_vec = Vec::with_capacity(n);
    let mut z_vec = Vec::with_capacity(n);
    let mut id_vec: Vec<Idx> = Vec::with_capacity(n);
    let mut elements = Vec::with_capacity(n);

    for (i, a) in atoms.iter().enumerate() {
        if !a.x.is_finite() || !a.y.is_finite() || !a.z.is_finite() {
            return Err(invalid_data("non-finite SDF coordinate"));
        }
        x_vec.push(a.x);
        y_vec.push(a.y);
        z_vec.push(a.z);
        id_vec.push((i as Idx) + 1);
        elements.push(a.element.clone());
    }

    let mut atoms_block = Block::new();
    atoms_block
        .insert("x", to_array_float(x_vec, n)?, None)
        .map_err(invalid_data)?;
    atoms_block
        .insert("y", to_array_float(y_vec, n)?, None)
        .map_err(invalid_data)?;
    atoms_block
        .insert("z", to_array_float(z_vec, n)?, None)
        .map_err(invalid_data)?;
    atoms_block
        .insert("id", to_array_uint(id_vec, n)?, None)
        .map_err(invalid_data)?;
    let elements_arr = Array1::from_vec(elements)
        .into_shape_with_order(IxDyn(&[n]))
        .map_err(invalid_data)?
        .into_dyn();
    atoms_block
        .insert("element", elements_arr, None)
        .map_err(invalid_data)?;

    let charges = Array1::from_iter(atoms.iter().map(|a| a.properties.charge)).into_dyn();
    atoms_block
        .insert("formal_charge", charges, None)
        .map_err(invalid_data)?;
    for (name, column) in [
        (
            "atom_map",
            atoms.iter().map(|a| a.properties.map).collect::<Vec<_>>(),
        ),
        (
            "isotope",
            atoms.iter().map(|a| a.properties.isotope).collect(),
        ),
        (
            "sdf_radical",
            atoms.iter().map(|a| a.properties.radical).collect(),
        ),
        (
            "sdf_parity",
            atoms.iter().map(|a| a.properties.parity).collect(),
        ),
        (
            "sdf_valence",
            atoms.iter().map(|a| a.properties.valence).collect(),
        ),
    ] {
        if column.iter().any(|&val| val != 0) {
            if matches!(name, "atom_map" | "isotope") {
                atoms_block
                    .insert(name, to_array_uint(column, n)?, None)
                    .map_err(invalid_data)?;
            } else {
                // Unregistered integer fields have the graph's own integer width.
                let codes = Array1::from_iter(column.into_iter().map(|n| n as i32)).into_dyn();
                atoms_block
                    .insert(name, codes, None)
                    .map_err(invalid_data)?;
            }
        }
    }
    let mut frame = Frame::new();
    let dimension = if substr(program, 20, 22) == "3D" || atoms.iter().any(|a| a.z != 0.0) {
        "3D"
    } else {
        "2D"
    };
    frame.meta.insert("sdf_dimension", dimension);
    frame.insert("atoms", atoms_block);

    if !bonds.is_empty() {
        let bn = bonds.len();
        let mut i_vec: Vec<Idx> = Vec::with_capacity(bn);
        let mut j_vec: Vec<Idx> = Vec::with_capacity(bn);
        let mut order_vec: Vec<Idx> = Vec::with_capacity(bn);
        let mut seen = HashSet::new();
        for b in bonds {
            if b.i == b.j || !seen.insert((b.i.min(b.j), b.i.max(b.j))) {
                return Err(invalid_data("SDF self-bond or duplicate bond"));
            }
            if !(1..=4).contains(&b.order) {
                return Err(invalid_data(format!(
                    "unsupported SDF bond type {}",
                    b.order
                )));
            }
            if b.i == 0 || b.j == 0 || (b.i as usize) > n || (b.j as usize) > n {
                return Err(invalid_data(format!(
                    "bond references out-of-range atom: {}-{}",
                    b.i, b.j
                )));
            }
            // Convert 1-based to 0-based indices into the atoms block.
            i_vec.push(b.i - 1);
            j_vec.push(b.j - 1);
            order_vec.push(b.order);
        }
        let mut bonds_block = Block::new();
        bonds_block
            .insert("atomi", to_array_uint(i_vec, bn)?, None)
            .map_err(invalid_data)?;
        bonds_block
            .insert("atomj", to_array_uint(j_vec, bn)?, None)
            .map_err(invalid_data)?;
        // §14: an MDL bond block states integer orders (4 = aromatic in the
        // SDF query alphabet), so it maps onto both facts. An aromatic entry
        // carries no Kekulé phase — that is left `Unknown` for standardization.
        let numbers: Vec<Idx> = order_vec
            .iter()
            .map(|&v| if v == 4 { 0 } else { v })
            .collect();
        let types = order_vec;
        if bonds.iter().any(|b| b.stereo != 0) {
            bonds_block
                .insert(
                    "sdf_stereo",
                    Array1::from_iter(bonds.iter().map(|b| b.stereo as i32)).into_dyn(),
                    None,
                )
                .map_err(invalid_data)?;
        }
        bonds_block
            .insert("bond_type", to_array_uint(types, bn)?, None)
            .map_err(invalid_data)?;
        bonds_block
            .insert("bond_number", to_array_uint(numbers, bn)?, None)
            .map_err(invalid_data)?;
        frame.insert("bonds", bonds_block);
    }

    Ok(frame)
}

/// V2000 and molecular V3000 SDF / MDL molfile reader.
///
/// Multi-record SDF files are supported; `read_frame` returns one record
/// per call and advances past the `$$$$` terminator.
///
/// Parses the connection table (CTAB) inside MDL `.mol` files and the record
/// blocks of SDF files. V3000 accepts molecular atom and bond blocks.
/// Unsupported query bond orders, invalid references and malformed charge,
/// isotope and radical lists are errors. The dimension is available as
/// metadata "sdf_dimension" ("2D" or "3D").
///
/// Atoms have their raw element symbol, one-based id, coordinates (Å)
/// and formal charge. Atom map, isotope, sdf_radical (1 singlet, 2 doublet,
/// 3 triplet), sdf_parity and sdf_valence are present when stated. Zero
/// denotes an absent value. Bonds have zero-based endpoints, bond_type,
/// bond_number and optional sdf_stereo (V2000 codes). The latter two
/// stereo fields describe CTAB conventions, not a CIP assignment.
/// Call Element::fill_atomic_numbers before building an Atomistic.
///
/// Over a seekable stream it is also a [`TrajectoryReader`]: records by
/// index, located by [`SdfIndexBuilder`] on first use.
pub struct SdfReader<R: BufRead> {
    reader: R,
    index: Option<Vec<FrameOffset>>,
}

impl<R: BufRead> SdfReader<R> {
    /// A reader over any buffered byte stream.
    pub fn new(reader: R) -> Self {
        Self {
            reader,
            index: None,
        }
    }

    fn read_single_record(&mut self) -> std::io::Result<Option<Frame>> {
        // Header (3 lines): title, program info, comment.
        let mut header = [String::new(), String::new(), String::new()];
        for slot in &mut header {
            if self.reader.read_line(slot)? == 0 {
                return Ok(None);
            }
        }

        // Counts line.
        let mut counts_line = String::new();
        if self.reader.read_line(&mut counts_line)? == 0 {
            return Err(invalid_data("missing counts line"));
        }
        let is_v3000 = counts_line.trim_end().ends_with("V3000");
        let (mut atoms, bonds) = if is_v3000 {
            v3000::read(&mut self.reader)?
        } else {
            let counts = parse_counts_line(&counts_line)?;
            if counts.atoms == 0 {
                return Err(invalid_data("SDF record has zero atoms"));
            }

            // Atom block.
            let mut atoms = Vec::with_capacity(counts.atoms);
            for _ in 0..counts.atoms {
                let mut line = String::new();
                if self.reader.read_line(&mut line)? == 0 {
                    return Err(invalid_data("unexpected EOF in atom block"));
                }
                atoms.push(parse_atom_line(&line)?);
            }

            // Bond block.
            let mut bonds = Vec::with_capacity(counts.bonds);
            for _ in 0..counts.bonds {
                let mut line = String::new();
                if self.reader.read_line(&mut line)? == 0 {
                    return Err(invalid_data("unexpected EOF in bond block"));
                }
                bonds.push(parse_bond_line(&line)?);
            }

            (atoms, bonds)
        };
        let mut line = String::new();
        let mut properties = PropertyLists::default();
        let mut in_ctab = true;
        loop {
            line.clear();
            if self.reader.read_line(&mut line)? == 0 {
                break;
            }
            let trimmed = line.trim_end();
            if trimmed == "$$$$" {
                break;
            }
            if trimmed == "M  END" {
                in_ctab = false;
            } else if in_ctab && !is_v3000 {
                properties.read(trimmed, &mut atoms)?;
            }
        }
        if in_ctab {
            return Err(invalid_data("missing M  END in SDF"));
        }
        let mut frame = build_frame(&atoms, &bonds, &header[1])?;
        frame.meta.insert("title", header[0].trim_end().to_string());
        // Every door reads through here, so every door checks here.
        crate::io::reader::check_read_frame(&frame)?;
        Ok(Some(frame))
    }
}

impl<R: BufRead> Reader for SdfReader<R> {
    type R = R;

    fn new(reader: R) -> Self {
        SdfReader::new(reader)
    }
}

impl SdfReader<Box<dyn ReadSeek>> {
    /// Open an SDF file, or the bytes of one, for random access by record.
    pub fn open<'a>(src: impl Into<Source<'a>>) -> std::io::Result<Self> {
        Ok(Self::new(src.into().owned_reader()?))
    }
}

impl<R: BufRead + Seek> TrajectoryReader for SdfReader<R> {
    fn build_index(&mut self) -> std::io::Result<()> {
        if self.index.is_none() {
            self.index = Some(crate::io::frame_index::index_stream(
                &mut self.reader,
                Box::new(SdfIndexBuilder::new()),
            )?);
        }
        Ok(())
    }

    fn read_frame(&mut self, index: usize) -> std::io::Result<Option<Frame>> {
        self.build_index()?;
        let Some(at) = self.index.as_ref().and_then(|o| o.get(index).copied()) else {
            return Ok(None);
        };
        let bytes = crate::io::frame_index::frame_bytes(&mut self.reader, at)?;
        read_sdf(bytes.as_slice()).map(Some)
    }

    fn len(&mut self) -> std::io::Result<usize> {
        self.build_index()?;
        Ok(self.index.as_ref().map_or(0, Vec::len))
    }
}

impl<R: BufRead> FrameReader for SdfReader<R> {
    fn read(&mut self) -> std::io::Result<Option<Frame>> {
        self.read_single_record()
    }
}

/// Read the first record of an SDF / MDL molfile.
pub fn read_sdf<'a>(src: impl Into<Source<'a>>) -> std::io::Result<Frame> {
    let src = src.into();
    SdfReader::new(src.reader()?)
        .read()?
        .ok_or_else(|| invalid_data(format!("{}: no SDF record", src.name())))
}

// ============================================================================
// Streaming
// ============================================================================

use crate::io::frame_index::{FrameIndexBuilder, FrameOffset, LineAccumulator};

/// Streaming frame indexer for SDF / MDL multi-record files.
///
/// Detects record terminators (`$$$$` lines) and emits one
/// [`FrameOffset`] per record. The terminator line is included in the
/// preceding frame's byte range.
pub struct SdfIndexBuilder {
    lines: LineAccumulator,
    /// Offset of the next record's first byte (i.e. the byte after the
    /// most-recently emitted terminator's line). `0` initially.
    next_record_start: u64,
    pending_entries: Vec<FrameOffset>,
}

impl Default for SdfIndexBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl SdfIndexBuilder {
    pub fn new() -> Self {
        Self {
            lines: LineAccumulator::new(),
            next_record_start: 0,
            pending_entries: Vec::new(),
        }
    }
}

impl FrameIndexBuilder for SdfIndexBuilder {
    fn feed(&mut self, chunk: &[u8], global_offset: u64) {
        let next_record_start = &mut self.next_record_start;
        let pending_entries = &mut self.pending_entries;
        self.lines
            .feed(chunk, global_offset, |line, line_offset, line_len| {
                if line.trim_end() != "$$$$" {
                    return;
                }
                let line_end = line_offset + line_len as u64;
                let start = *next_record_start;
                let span = line_end - start;
                // span fits in u32 because per-record SDF size is always
                // small (< 1 MiB typical). Defensive saturate just in case.
                let len = span.min(u32::MAX as u64) as u32;
                pending_entries.push(FrameOffset {
                    byte_offset: start,
                    byte_len: len,
                });
                *next_record_start = line_end;
            });
    }

    fn drain(&mut self) -> Vec<FrameOffset> {
        std::mem::take(&mut self.pending_entries)
    }

    fn finish(mut self: Box<Self>) -> std::io::Result<Vec<FrameOffset>> {
        self.lines.check_line_budget()?;
        let next_record_start = &mut self.next_record_start;
        let pending_entries = &mut self.pending_entries;
        self.lines.finish(|line, line_offset, line_len| {
            if line.trim_end() != "$$$$" {
                return;
            }
            let line_end = line_offset + line_len as u64;
            let start = *next_record_start;
            let span = line_end - start;
            let len = span.min(u32::MAX as u64) as u32;
            pending_entries.push(FrameOffset {
                byte_offset: start,
                byte_len: len,
            });
            *next_record_start = line_end;
        });

        let bytes_seen = self.lines.bytes_seen();
        // Trailing record without `$$$$`: a single-record `.mol` file has
        // no terminator. Treat the trailing
        // bytes as one final frame iff they look non-empty.
        if self.next_record_start < bytes_seen {
            let span = bytes_seen - self.next_record_start;
            if span > u32::MAX as u64 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "SDF record exceeds 4 GiB",
                ));
            }
            self.pending_entries.push(FrameOffset {
                byte_offset: self.next_record_start,
                byte_len: span as u32,
            });
        }

        Ok(std::mem::take(&mut self.pending_entries))
    }

    fn bytes_seen(&self) -> u64 {
        self.lines.bytes_seen()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use molrs::core::FrameAccess;
    use std::io::Cursor;

    const WATER_SDF: &str = "962\n  -OEChem-\n\n  3  2  0     0  0  0  0  0  0999 V2000\n    0.0000    0.0000    0.1173 O   0  0  0  0  0  0  0  0  0  0  0  0\n    0.7572    0.0000   -0.4692 H   0  0  0  0  0  0  0  0  0  0  0  0\n   -0.7572    0.0000   -0.4692 H   0  0  0  0  0  0  0  0  0  0  0  0\n  1  2  1  0  0  0  0\n  1  3  1  0  0  0  0\nM  END\n$$$$\n";

    #[test]
    fn reads_water_record() {
        let mut reader = SdfReader::new(Cursor::new(WATER_SDF.as_bytes()));
        let frame = reader.read().expect("read ok").expect("frame present");

        let x = frame
            .column("atoms", "x")
            .and_then(|c| c.get::<f64>())
            .expect("x column");
        assert_eq!(x.shape(), &[3]);
        assert!((x[[0]] - 0.0).abs() < 1e-6);
        assert!((x[[1]] - 0.7572).abs() < 1e-6);

        let atomi = frame
            .column("bonds", "atomi")
            .and_then(|c| c.get::<u64>())
            .expect("atomi column");
        assert_eq!(atomi.shape(), &[2]);
        assert_eq!(atomi[[0]], 0); // 1-based -> 0-based
        assert_eq!(atomi[[1]], 0);
        let atomj = frame
            .column("bonds", "atomj")
            .and_then(|c| c.get::<u64>())
            .expect("atomj column");
        assert_eq!(atomj[[0]], 1);
        assert_eq!(atomj[[1]], 2);
    }

    #[test]
    fn rejects_a_blank_atom_symbol() {
        let bad = WATER_SDF.replacen("0.1173 O ", "0.1173   ", 1);
        let mut reader = SdfReader::new(Cursor::new(bad.as_bytes()));
        let err = reader.read().unwrap_err();
        assert!(err.to_string().contains("blank atom symbol"), "{err}");
    }

    #[test]
    fn rejects_v3000_without_ctab() {
        let bad = "name\n\n\n  0  0  0  0  0  0  0  0  0  0999 V3000\n";
        let mut reader = SdfReader::new(Cursor::new(bad.as_bytes()));
        assert!(reader.read().is_err());
    }

    // -----------------------------------------------------------------
    // Streaming index tests
    // -----------------------------------------------------------------

    fn sdf_build_chunked(bytes: &[u8], cs: usize) -> Vec<FrameOffset> {
        let mut b = Box::new(SdfIndexBuilder::new());
        let mut off: u64 = 0;
        let mut out: Vec<FrameOffset> = Vec::new();
        for piece in bytes.chunks(cs.max(1)) {
            b.feed(piece, off);
            off += piece.len() as u64;
            out.extend(b.drain());
        }
        out.extend(b.finish().expect("finish"));
        out
    }

    fn make_two_record_sdf() -> String {
        format!("{WATER_SDF}{WATER_SDF}")
    }

    /// `SdfReader::open` reads records by index, in any order.
    #[test]
    fn sdf_reader_open_reads_records_by_index() {
        let s = make_two_record_sdf();
        let mut reader = SdfReader::open(s.as_bytes()).unwrap();
        assert_eq!(reader.len().unwrap(), 2);
        assert!(reader.read_frame(1).unwrap().is_some());
        assert!(reader.read_frame(0).unwrap().is_some());
        assert!(reader.read_frame(2).unwrap().is_none());
    }

    #[test]
    fn sdf_streaming_two_records_match_chunks() {
        let s = make_two_record_sdf();
        let bytes = s.as_bytes();
        let one = sdf_build_chunked(bytes, bytes.len());
        assert_eq!(one.len(), 2);
        for cs in [1usize, 7, 13, 31, 64, 1024] {
            let chunked = sdf_build_chunked(bytes, cs);
            assert_eq!(one, chunked, "chunk size {}", cs);
        }
        for entry in &one {
            let lo = entry.byte_offset as usize;
            let hi = lo + entry.byte_len as usize;
            read_sdf(&bytes[lo..hi]).expect("parse SDF record");
        }
    }

    /// Edge: chunk boundary lands inside the literal `$$$$`.
    #[test]
    fn sdf_streaming_boundary_in_terminator() {
        let s = make_two_record_sdf();
        let bytes = s.as_bytes();
        // Find first `$$$$` and split inside it.
        let term_pos = bytes.windows(4).position(|w| w == b"$$$$").expect("$$$$");
        let split = term_pos + 2;
        let mut b = Box::new(SdfIndexBuilder::new());
        b.feed(&bytes[..split], 0);
        b.feed(&bytes[split..], split as u64);
        let mut got = b.drain();
        got.extend(b.finish().expect("finish"));
        let one_shot = sdf_build_chunked(bytes, bytes.len());
        assert_eq!(got, one_shot);
    }

    /// Edge: SDF without trailing `$$$$` — a single-record `.mol` file. Indexer
    /// should still emit one frame from `finish`.
    #[test]
    fn sdf_streaming_no_terminator() {
        // Strip the trailing $$$$\n
        let s = WATER_SDF.replace("$$$$\n", "");
        let bytes = s.as_bytes();
        let entries = sdf_build_chunked(bytes, bytes.len());
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].byte_offset, 0);
        assert_eq!(entries[0].byte_len as usize, bytes.len());
        read_sdf(bytes).expect("parse no-terminator SDF");
    }
}
