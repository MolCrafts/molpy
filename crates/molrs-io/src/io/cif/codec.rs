//! The Crystallographic Information File (CIF) codec — MVP subset.
use crate::io::frame_index::FrameOffset;
use crate::io::{Sink, SinkWriter, Source};

use crate::core::Cell;
use crate::io::frame_columns::insert_column;
use crate::io::invalid_data;
use molrs::core::keys;
use molrs::core::{MetaValue, SpaceGroup};
use std::collections::HashMap;
use std::io::{BufRead, Result, Seek, Write};

use ndarray::{Array1, Array2, IxDyn};

use molrs::core::Block;
use molrs::core::Frame;
use molrs::core::MetaMap;
use molrs::core::SimBox;
use molrs::op::{F, Idx};

use crate::io::stated_structure::{self, StructureRange, helix_of_class};
use crate::perceive::SecondaryStructure;

use crate::io::reader::{FrameReader, ReadSeek, Reader, TrajectoryReader};
use crate::io::writer::{FrameWriter, Writer};

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Strip a parenthesised standard-deviation suffix from a numeric token.
/// `5.917(3)` → `5.917`. Non-numeric tokens are returned unchanged.
fn strip_esd(token: &str) -> &str {
    if let Some(idx) = token.find('(') {
        &token[..idx]
    } else {
        token
    }
}

fn parse_float(token: &str) -> Option<F> {
    strip_esd(token).parse::<F>().ok()
}

/// Two symmetry images of a site closer than this along every fractional
/// axis are one atom. CIFs print fractional coordinates to 4–6 decimals, so
/// a site on a special position (`0.3333` for ⅓) lands within ~1e-4 of its
/// images; 1e-3 is a few mÅ in a typical cell.
const SITE_TOLERANCE: F = 1e-3;

/// Data names whose values are the symmetry-operator triplets: core CIF 1.0
/// (`_symmetry_equiv_pos_as_xyz`), core CIF 1.1 / 2.0
/// (`_space_group_symop_operation_xyz`) and their DDL2 (mmCIF) spellings.
const SYMOP_TAGS: &[&str] = &[
    "_symmetry_equiv_pos_as_xyz",
    "_space_group_symop_operation_xyz",
    "_space_group_symop.operation_xyz",
    "_symmetry_equiv.pos_as_xyz",
];

/// Data names whose value is the Hermann–Mauguin space-group symbol, in the
/// same four dialects.
const SPACE_GROUP_TAGS: &[&str] = &[
    "_symmetry_space_group_name_H-M",
    "_space_group_name_H-M_alt",
    "_space_group.name_H-M_alt",
    "_symmetry.space_group_name_H-M",
];

/// Data names whose value is the Hall symbol, in the same four dialects.
const HALL_TAGS: &[&str] = &[
    "_symmetry_space_group_name_Hall",
    "_space_group_name_Hall",
    "_space_group.name_Hall",
    "_symmetry.space_group_name_Hall",
];

/// Data names whose value is the *International Tables* group number.
const NUMBER_TAGS: &[&str] = &[
    "_symmetry_Int_Tables_number",
    "_space_group_IT_number",
    "_space_group.IT_number",
    "_symmetry.Int_Tables_number",
];

/// The mmCIF categories that state secondary structure: helices and turns,
/// then strands.
const STRUCTURE_CATEGORIES: [&str; 2] = ["_struct_conf.", "_struct_sheet_range."];

/// Is `key` a data name of one of [`STRUCTURE_CATEGORIES`]?
fn is_structure_key(key: &str) -> bool {
    STRUCTURE_CATEGORIES.iter().any(|c| key.starts_with(c))
}

/// Is `key` one of `tags`? CIF data names are case-insensitive.
fn is_tag(key: &str, tags: &[&str]) -> bool {
    tags.iter().any(|tag| key.eq_ignore_ascii_case(tag))
}

// ---------------------------------------------------------------------------
// Tokeniser
// ---------------------------------------------------------------------------
//
// We do not aim to be a strict CIF tokeniser — only good enough to feed the
// loop-row parser. Tokens emitted are owned strings (not borrowed) because
// `;`-multi-line tokens span several physical lines.

#[derive(Debug, Clone)]
struct LineSource<R: BufRead> {
    reader: R,
    /// Pending tokens from a single physical line, FIFO.
    pending: Vec<String>,
    /// One-line lookahead used by the block-restart logic. (Reserved for
    /// future use; the current parser only needs token-level pushback.)
    pushed_line: Option<String>,
    /// True after we've seen EOF on the underlying reader.
    eof: bool,
}

impl<R: BufRead> LineSource<R> {
    fn new(reader: R) -> Self {
        Self {
            reader,
            pending: Vec::new(),
            pushed_line: None,
            eof: false,
        }
    }

    fn read_raw_line(&mut self) -> Result<Option<String>> {
        if let Some(line) = self.pushed_line.take() {
            return Ok(Some(line));
        }
        if self.eof {
            return Ok(None);
        }
        let mut buf = String::new();
        let bytes = self.reader.read_line(&mut buf)?;
        if bytes == 0 {
            self.eof = true;
            return Ok(None);
        }
        Ok(Some(buf))
    }

    /// Pull the next non-empty, non-comment token.
    fn next_token(&mut self) -> Result<Option<String>> {
        loop {
            if let Some(t) = self.pending.pop() {
                return Ok(Some(t));
            }
            let line = match self.read_raw_line()? {
                Some(l) => l,
                None => return Ok(None),
            };

            // Multi-line `;...;` opens when `;` is the first column.
            if let Some(rest) = line.strip_prefix(';') {
                let mut content = String::new();
                content.push_str(rest.trim_end_matches(['\r', '\n']));
                loop {
                    let next = match self.read_raw_line()? {
                        Some(l) => l,
                        None => return Err(invalid_data("unterminated ;-block in CIF")),
                    };
                    if let Some(after) = next.strip_prefix(';') {
                        // Discard this terminator line, push remaining tokens
                        // from after the `;` (rare but allowed).
                        let rest = after.trim();
                        if !rest.is_empty() {
                            self.tokenise_line(rest);
                        }
                        break;
                    }
                    if !content.is_empty() {
                        content.push('\n');
                    }
                    content.push_str(next.trim_end_matches(['\r', '\n']));
                }
                return Ok(Some(content));
            }

            self.tokenise_line(line.trim_end_matches(['\r', '\n']));
            // Loop and pop next token.
        }
    }

    fn tokenise_line(&mut self, line: &str) {
        // Comments: full-line comments only when `#` is at column 0 OR after
        // whitespace (CIF allows `#` to start a comment after whitespace).
        // For simplicity, drop everything from the first `#` whose preceding
        // char is whitespace or start-of-line.
        let mut s = String::from(line);
        let mut cut: Option<usize> = None;
        let mut prev_is_ws = true;
        for (i, c) in s.char_indices() {
            if c == '\'' || c == '"' {
                // Don't cut inside quotes; bail out of comment search until
                // the close quote. (Approximation: track quote state.)
                // For our subset, treat the whole string as no-comment if a
                // quote appears before any '#'.
                cut = None;
                break;
            }
            if c == '#' && prev_is_ws {
                cut = Some(i);
                break;
            }
            prev_is_ws = c.is_whitespace();
        }
        if let Some(idx) = cut {
            s.truncate(idx);
        }
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return;
        }

        // Whitespace-tokenise honoring single & double quotes.
        let mut buf = String::new();
        let mut in_single = false;
        let mut in_double = false;
        let mut tokens: Vec<String> = Vec::new();
        for c in trimmed.chars() {
            if in_single {
                if c == '\'' {
                    in_single = false;
                    tokens.push(std::mem::take(&mut buf));
                } else {
                    buf.push(c);
                }
            } else if in_double {
                if c == '"' {
                    in_double = false;
                    tokens.push(std::mem::take(&mut buf));
                } else {
                    buf.push(c);
                }
            } else if c.is_whitespace() {
                if !buf.is_empty() {
                    tokens.push(std::mem::take(&mut buf));
                }
            } else if c == '\'' && buf.is_empty() {
                in_single = true;
            } else if c == '"' && buf.is_empty() {
                in_double = true;
            } else {
                buf.push(c);
            }
        }
        if !buf.is_empty() {
            tokens.push(buf);
        }
        // Reverse so we can pop in source order.
        tokens.reverse();
        for t in tokens {
            self.pending.push(t);
        }
    }
}

// ---------------------------------------------------------------------------
// Reader
// ---------------------------------------------------------------------------

struct FrameInProgress {
    name: String,
    cell_a: Option<F>,
    cell_b: Option<F>,
    cell_c: Option<F>,
    cell_alpha: Option<F>,
    cell_beta: Option<F>,
    cell_gamma: Option<F>,
    /// Misc exact-dtype metadata copied into the frame.
    meta: MetaMap,
    /// The first symmetry-operator list the block states, verbatim.
    symops: Option<Vec<String>>,
    /// The first Hermann–Mauguin symbol the block states.
    space_group: Option<String>,
    /// The first Hall symbol the block states.
    hall: Option<String>,
    /// The first *International Tables* number the block states.
    group_number: Option<String>,
    /// Per-atom column name → list of token values, in row order.
    atom_cols: HashMap<String, Vec<String>>,
    /// The mmCIF secondary-structure categories ([`STRUCTURE_CATEGORIES`]),
    /// column name → values in row order.
    structure_cols: HashMap<String, Vec<String>>,
}

impl FrameInProgress {
    fn new(name: String) -> Self {
        Self {
            name,
            cell_a: None,
            cell_b: None,
            cell_c: None,
            cell_alpha: None,
            cell_beta: None,
            cell_gamma: None,
            meta: MetaMap::new(),
            symops: None,
            space_group: None,
            hall: None,
            group_number: None,
            atom_cols: HashMap::new(),
            structure_cols: HashMap::new(),
        }
    }

    /// Keep a key-value symmetry tag: the space-group symbol, Hall symbol
    /// or number, or a lone operator written as a tag instead of a one-row
    /// loop. The first statement wins; a placeholder (`?`, `.`) states
    /// nothing.
    fn set_symmetry(&mut self, key: &str, value: &str) {
        if is_placeholder(value) {
            return;
        }
        let first = |slot: &mut Option<String>| {
            if slot.is_none() {
                *slot = Some(value.trim().to_string());
            }
        };
        if is_tag(key, SPACE_GROUP_TAGS) {
            first(&mut self.space_group);
        } else if is_tag(key, HALL_TAGS) {
            first(&mut self.hall);
        } else if is_tag(key, NUMBER_TAGS) {
            first(&mut self.group_number);
        } else if is_tag(key, SYMOP_TAGS) && self.symops.is_none() {
            self.symops = Some(vec![value.to_string()]);
        }
    }

    fn set_cell(&mut self, key: &str, value: &str) {
        let v = parse_float(value);
        match key {
            "_cell_length_a" | "_cell.length_a" => self.cell_a = v,
            "_cell_length_b" | "_cell.length_b" => self.cell_b = v,
            "_cell_length_c" | "_cell.length_c" => self.cell_c = v,
            "_cell_angle_alpha" | "_cell.angle_alpha" => self.cell_alpha = v,
            "_cell_angle_beta" | "_cell.angle_beta" => self.cell_beta = v,
            "_cell_angle_gamma" | "_cell.angle_gamma" => self.cell_gamma = v,
            _ => {}
        }
    }

    fn build_frame(self) -> Result<Frame> {
        if self.atom_cols.is_empty() {
            return Err(invalid_data(format!(
                "CIF block '{}' has no _atom_site_* loop",
                self.name
            )));
        }

        let n = self.atom_cols.values().next().map(|v| v.len()).unwrap_or(0);
        if n == 0 {
            return Err(invalid_data(format!(
                "CIF block '{}' atom loop has zero rows",
                self.name
            )));
        }
        for (k, v) in &self.atom_cols {
            if v.len() != n {
                return Err(invalid_data(format!(
                    "CIF block '{}': column '{}' has {} rows, expected {}",
                    self.name,
                    k,
                    v.len(),
                    n
                )));
            }
        }

        let mut atoms = Block::new();
        let mut frame = Frame::new();
        let block = self.name.clone();
        if !self.name.is_empty() {
            frame.meta.insert("title", self.name);
        }
        // `MetaMap` has no owned iterator. Copy in `iter` order so the frame
        // keeps the keys in the order this reader inserted them.
        frame.meta.extend(
            self.meta
                .iter()
                .map(|(key, value)| (key.clone(), value.clone())),
        );
        let stated = StatedGroup {
            hall: self.hall,
            name: self.space_group.clone(),
            number: self.group_number,
        };
        if let Some(symbol) = self.space_group {
            frame.meta.insert(keys::SPACE_GROUP, symbol);
        }
        if let Some(symops) = self.symops.filter(|ops| !ops.is_empty()) {
            let ops = symops.into_iter().map(serde_json::Value::String).collect();
            frame
                .meta
                .insert(keys::SYMOPS, MetaValue::Json(serde_json::Value::Array(ops)));
        }

        // Cell → SimBox (only if all six are present)
        let cell_present = self.cell_a.is_some()
            && self.cell_b.is_some()
            && self.cell_c.is_some()
            && self.cell_alpha.is_some()
            && self.cell_beta.is_some()
            && self.cell_gamma.is_some();
        let simbox = if cell_present {
            let lengths = [
                self.cell_a.unwrap(),
                self.cell_b.unwrap(),
                self.cell_c.unwrap(),
            ];
            let angles = [
                self.cell_alpha.unwrap(),
                self.cell_beta.unwrap(),
                self.cell_gamma.unwrap(),
            ];
            Some(
                SimBox::new(Cell::LengthsAngles { lengths, angles }, [0.0; 3], [true; 3])
                    .map_err(|e| invalid_data(format!("CIF cell → SimBox: {e:?}")))?,
            )
        } else {
            None
        };

        // Coordinates: prefer Cartn over fract.
        let cartn_x = coordinate_column(
            &self.atom_cols,
            &["_atom_site_Cartn_x", "_atom_site.Cartn_x"],
        )?;
        let cartn_y = coordinate_column(
            &self.atom_cols,
            &["_atom_site_Cartn_y", "_atom_site.Cartn_y"],
        )?;
        let cartn_z = coordinate_column(
            &self.atom_cols,
            &["_atom_site_Cartn_z", "_atom_site.Cartn_z"],
        )?;
        let fract_x = coordinate_column(
            &self.atom_cols,
            &["_atom_site_fract_x", "_atom_site.fract_x"],
        )?;
        let fract_y = coordinate_column(
            &self.atom_cols,
            &["_atom_site_fract_y", "_atom_site.fract_y"],
        )?;
        let fract_z = coordinate_column(
            &self.atom_cols,
            &["_atom_site_fract_z", "_atom_site.fract_z"],
        )?;

        let fractional = !(cartn_x.is_some() && cartn_y.is_some() && cartn_z.is_some());
        let (xs, ys, zs): (Vec<F>, Vec<F>, Vec<F>) =
            if let (Some(x), Some(y), Some(z)) = (&cartn_x, &cartn_y, &cartn_z) {
                (x.clone(), y.clone(), z.clone())
            } else if let (Some(fx), Some(fy), Some(fz), Some(simbox)) =
                (&fract_x, &fract_y, &fract_z, &simbox)
            {
                let frac = Array2::from_shape_fn((n, 3), |(i, k)| [fx, fy, fz][k][i]);
                let cart = simbox.to_cart(frac.view());
                (
                    cart.column(0).to_vec(),
                    cart.column(1).to_vec(),
                    cart.column(2).to_vec(),
                )
            } else {
                return Err(invalid_data(
                    "CIF atom loop: missing both Cartesian and fractional coordinates",
                ));
            };

        insert_column(&mut atoms, "x", xs)?;
        insert_column(&mut atoms, "y", ys)?;
        insert_column(&mut atoms, "z", zs)?;

        // Optional columns. Naming follows the PDB reader so downstream
        // molvis modifiers (element coloring, backbone ribbon, selection)
        // can consume CIF and PDB frames interchangeably.
        if let Some(ids) = masked_column(
            &self.atom_cols,
            &["_atom_site.id", "_atom_site_id"],
            |t| t.parse::<Idx>().ok(),
            "non-negative integer",
        )? {
            insert_masked(&mut atoms, "id", ids)?;
        }
        // The species field is kept raw (as the file spells it, e.g. `Fe2+`).
        // A `.` / `?` placeholder is an absent species, not a made-up one: a
        // null row (value `""`) that the explicit `Element::fill_atomic_numbers`
        // step then reports by row.
        if let Some(syms) = string_column(
            &self.atom_cols,
            &["_atom_site.type_symbol", "_atom_site_type_symbol"],
        ) {
            let valid: Vec<bool> = syms.iter().map(|s| !is_placeholder(s)).collect();
            let syms = placeholders_as_empty(syms);
            let n = syms.len();
            let arr = Array1::from_vec(syms)
                .into_shape_with_order(IxDyn(&[n]))
                .map_err(invalid_data)?
                .into_dyn();
            atoms
                .insert("element", arr, Some(valid))
                .map_err(invalid_data)?;
        } else if let Some(species) = string_column(&self.atom_cols, &["_atom_site_label"])
            .and_then(|labels| labels.iter().map(|l| species_from_label(l)).collect())
        {
            insert_column(&mut atoms, "element", species)?;
        }
        if let Some(names) = string_column(
            &self.atom_cols,
            &["_atom_site.label_atom_id", "_atom_site_label"],
        ) {
            insert_column(&mut atoms, "name", names)?;
        }
        if let Some(res_names) = string_column(
            &self.atom_cols,
            &["_atom_site.label_comp_id", "_atom_site.auth_comp_id"],
        ) {
            insert_column(&mut atoms, "res_name", res_names)?;
        }
        // The canonical residue number: unsigned, so a negative one is
        // refused here at the boundary (as the PDB reader does), and the CIF
        // placeholders `.` / `?` (a ligand or water with no polymer residue
        // number) are null rows rather than a fake 0.
        if let Some(res_ids) = masked_column(
            &self.atom_cols,
            &["_atom_site.label_seq_id", "_atom_site.auth_seq_id"],
            |t| t.parse::<Idx>().ok(),
            "non-negative integer (residue ids are unsigned)",
        )? {
            insert_masked(&mut atoms, "res_id", res_ids)?;
        }
        if let Some(chains) = string_column(
            &self.atom_cols,
            &["_atom_site.label_asym_id", "_atom_site.auth_asym_id"],
        ) {
            insert_column(&mut atoms, "chain", chains)?;
        }
        if let Some(icodes) = string_column(&self.atom_cols, &["_atom_site.pdbx_PDB_ins_code"]) {
            insert_column(&mut atoms, "icode", placeholders_as_empty(icodes))?;
        }
        if let Some(altlocs) = string_column(&self.atom_cols, &["_atom_site.label_alt_id"]) {
            insert_column(&mut atoms, "altloc", placeholders_as_empty(altlocs))?;
        }
        if let Some(letters) = structure_letters(&self.atom_cols, &self.structure_cols, &atoms)? {
            insert_column(&mut atoms, keys::SECONDARY_STRUCTURE, letters)?;
        }
        if let Some(occ) = masked_column(
            &self.atom_cols,
            &["_atom_site.occupancy", "_atom_site_occupancy"],
            parse_float,
            "number",
        )? {
            insert_masked(&mut atoms, "occupancy", occ)?;
        }
        if let Some(b) = masked_column(
            &self.atom_cols,
            &["_atom_site.B_iso_or_equiv", "_atom_site_B_iso_or_equiv"],
            parse_float,
            "number",
        )? {
            insert_masked(&mut atoms, "b_factor", b)?;
        }

        frame.insert("atoms", atoms);

        frame.simbox = simbox;

        // A crystal (sites in fractional coordinates) is read as its unit
        // cell. A Cartesian model (mmCIF) is the deposited model itself and
        // keeps its operators verbatim.
        if fractional {
            let refuse = |e: String| invalid_data(format!("CIF block '{block}': {e}"));
            if let Some(group) = stated.group(&frame).map_err(refuse)? {
                frame = group.expand_frame(&frame, SITE_TOLERANCE).map_err(refuse)?;
            }
        }

        Ok(frame)
    }
}

/// The secondary structure the block states, per atom: `_struct_conf`
/// (helices and turns), then `_struct_sheet_range` (strands).
///
/// Their residues are looked up under the names `atoms` took: the
/// `label_*` ones, whose numbers count inserted residues, or the
/// `auth_*` ones with their insertion codes when the atom loop has no
/// `label_*`.
///
/// # Errors
///
/// `InvalidData` for a residue number that is no integer. A row without
/// one (`?`) states no range.
fn structure_letters(
    atom_cols: &HashMap<String, Vec<String>>,
    structure_cols: &HashMap<String, Vec<String>>,
    atoms: &Block,
) -> Result<Option<Vec<String>>> {
    let has = |key: &str| atom_cols.contains_key(key);
    let chain_key = if has("_atom_site.label_asym_id") {
        "label_asym_id"
    } else {
        "auth_asym_id"
    };
    let by_label = has("_atom_site.label_seq_id");
    let number_key = if by_label {
        "label_seq_id"
    } else {
        "auth_seq_id"
    };

    let mut ranges = Vec::new();
    for category in STRUCTURE_CATEGORIES {
        let column = |name: String| structure_cols.get(&format!("{category}{name}"));
        let numbers = |end: &str| {
            masked_column(
                structure_cols,
                &[&format!("{category}{end}_{number_key}")],
                |t| t.parse::<i64>().ok(),
                "integer",
            )
        };
        let (Some(chains), Some(starts), Some(ends)) = (
            column(format!("beg_{chain_key}")),
            numbers("beg")?,
            numbers("end")?,
        ) else {
            continue;
        };
        let kinds = column("conf_type_id".to_string());
        let classes = column("pdbx_PDB_helix_class".to_string());
        let text = |cells: Option<&Vec<String>>, row: usize| match cells.and_then(|c| c.get(row)) {
            Some(cell) if !is_placeholder(cell) => cell.clone(),
            _ => String::new(),
        };
        let icode = |end: &str, row: usize| {
            if by_label {
                String::new()
            } else {
                text(column(format!("pdbx_{end}_PDB_ins_code")), row)
            }
        };
        for (row, chain) in chains.iter().enumerate() {
            let structure = match kinds {
                Some(_) => conformation(&text(kinds, row), &text(classes, row)),
                None => Some(SecondaryStructure::Strand),
            };
            let stated = starts.1.get(row) == Some(&true) && ends.1.get(row) == Some(&true);
            if let Some(structure) = structure.filter(|_| stated) {
                ranges.push(StructureRange {
                    chain: chain.clone(),
                    start: (starts.0[row], icode("beg", row)),
                    end: (ends.0[row], icode("end", row)),
                    structure,
                });
            }
        }
    }

    let strings = |key: &str| atoms.get(key).and_then(|c| c.get::<String>());
    let numbers = atoms.get("res_id").and_then(|c| c.get::<Idx>());
    let (Some(chains), Some(numbers)) = (strings("chain"), numbers) else {
        return Ok(None);
    };
    let valid = atoms.validity("res_id");
    let icodes = strings("icode").filter(|_| !by_label);
    let residues = (0..chains.len()).map(|i| {
        let number = valid
            .is_none_or(|v| v[i])
            .then(|| i64::try_from(numbers[[i]]).ok())
            .flatten();
        let icode = icodes.map_or("", |c| c[[i]].as_str());
        (chains[[i]].as_str(), number, icode)
    });
    Ok(stated_structure::letters(&ranges, residues))
}

/// The structure an mmCIF `_struct_conf.conf_type_id` names, a `HELX_P` by its
/// PDB helix class. `None` for what has no DSSP letter here: a polyproline
/// helix, a nucleic-acid helix (`HELX_RH_A_N`, …), a bend, `OTHER`.
fn conformation(kind: &str, helix_class: &str) -> Option<SecondaryStructure> {
    let kind = kind.to_ascii_uppercase();
    match kind.as_str() {
        "HELX_RH_3T_P" => Some(SecondaryStructure::Helix310),
        "HELX_RH_PI_P" => Some(SecondaryStructure::HelixPi),
        "HELX_LH_PP_P" => None,
        "STRN" => Some(SecondaryStructure::Strand),
        _ if kind.starts_with("TURN") => Some(SecondaryStructure::Turn),
        _ if kind.starts_with("HELX") && kind.ends_with("_P") => helix_of_class(helix_class),
        _ => None,
    }
}

/// What a block states about its space group besides an operator loop.
struct StatedGroup {
    hall: Option<String>,
    name: Option<String>,
    number: Option<String>,
}

impl StatedGroup {
    /// The group the block states, as VESTA reads it: the operator loop
    /// (already in `frame.meta`) when there is one, else the Hall symbol,
    /// else the Hermann–Mauguin symbol (its number when the symbol names no
    /// group), else the number — the last three from the table of settings,
    /// an R lattice's axes from the cell. `None` when the block states no
    /// symmetry at all: its sites are read as listed.
    ///
    /// # Errors
    ///
    /// An operator, Hall symbol or name that does not resolve.
    fn group(&self, frame: &Frame) -> std::result::Result<Option<SpaceGroup>, String> {
        if frame.meta.get(keys::SYMOPS).is_some() {
            return SpaceGroup::from_frame(frame).map(Some);
        }
        if let Some(hall) = &self.hall {
            return SpaceGroup::from_hall(hall).map(Some);
        }
        let cell = frame.simbox.as_ref();
        let by_number = || {
            self.number
                .as_deref()
                .map(|n| SpaceGroup::from_name(n, cell))
                .transpose()
        };
        match &self.name {
            Some(name) => match SpaceGroup::from_name(name, cell) {
                Ok(group) => Ok(Some(group)),
                Err(e) => by_number().map_err(|_| e.clone())?.map(Some).ok_or(e),
            },
            None => by_number(),
        }
    }
}

/// The column of the first of `keys` the loop holds, each value parsed by
/// `parse`, with the CIF placeholders (`.`, `?`) as null rows: the values and
/// their validity mask.
///
/// # Errors
///
/// `InvalidData` naming the data name and the value for a value `parse`
/// cannot read — never a made-up 0.
fn masked_column<T: Default>(
    map: &HashMap<String, Vec<String>>,
    keys: &[&str],
    parse: impl Fn(&str) -> Option<T>,
    what: &str,
) -> Result<Option<(Vec<T>, Vec<bool>)>> {
    let Some((key, col)) = keys.iter().find_map(|k| map.get(*k).map(|col| (k, col))) else {
        return Ok(None);
    };
    let mut values = Vec::with_capacity(col.len());
    let mut valid = Vec::with_capacity(col.len());
    for token in col {
        if is_placeholder(token) {
            values.push(T::default());
            valid.push(false);
            continue;
        }
        let value = parse(token.trim())
            .ok_or_else(|| invalid_data(format!("CIF {key} value {token:?} is not a {what}")))?;
        values.push(value);
        valid.push(true);
    }
    Ok(Some((values, valid)))
}

/// A coordinate column: every atom states its value.
///
/// # Errors
///
/// As [`masked_column`], and `InvalidData` naming the row for a placeholder:
/// an atom without a coordinate cannot be placed.
fn coordinate_column(map: &HashMap<String, Vec<String>>, keys: &[&str]) -> Result<Option<Vec<F>>> {
    let Some((values, valid)) = masked_column(map, keys, parse_float, "number")? else {
        return Ok(None);
    };
    if let Some(row) = valid.iter().position(|v| !v) {
        return Err(invalid_data(format!(
            "CIF atom row {row} has no {} coordinate",
            keys[0]
        )));
    }
    Ok(Some(values))
}

/// Insert a [`masked_column`] as the 1-D column `key` of `block`.
fn insert_masked<T: crate::core::BlockDtype>(
    block: &mut Block,
    key: &str,
    (values, valid): (Vec<T>, Vec<bool>),
) -> Result<()> {
    block
        .insert(key, Array1::from_vec(values).into_dyn(), Some(valid))
        .map_err(invalid_data)
}

fn string_column(map: &HashMap<String, Vec<String>>, keys: &[&str]) -> Option<Vec<String>> {
    for k in keys {
        if let Some(col) = map.get(*k) {
            return Some(col.clone());
        }
    }
    None
}

/// Is `token` one of CIF's placeholders: `.` ("not applicable"), `?`
/// ("unknown"), or empty?
/// The species a core-CIF site label starts with, by the convention the
/// label follows when `_atom_site_type_symbol` is absent (`Si`, `C12`,
/// `O1W`, `Ca2`): the leading letters, a two-letter symbol written with its
/// second letter lowercase. `None` when they name no element.
fn species_from_label(label: &str) -> Option<String> {
    let letters: Vec<char> = label
        .chars()
        .take_while(char::is_ascii_alphabetic)
        .collect();
    let first = *letters.first()?;
    if !first.is_ascii_uppercase() {
        return None;
    }
    let lookup =
        |sym: String| molrs::core::Element::by_symbol(&sym).map(|e| e.symbol().to_string());
    letters
        .get(1)
        .filter(|c| c.is_ascii_lowercase())
        .and_then(|&second| lookup(format!("{first}{second}")))
        .or_else(|| lookup(first.to_string()))
}

fn is_placeholder(token: &str) -> bool {
    matches!(token.trim(), "." | "?" | "")
}

/// A string column with the CIF placeholders read as `""` (none).
fn placeholders_as_empty(values: Vec<String>) -> Vec<String> {
    values
        .into_iter()
        .map(|v| if is_placeholder(&v) { String::new() } else { v })
        .collect()
}

/// Read one CIF data block from `src`. Returns `Ok(None)` at EOF.
fn read_one_block<R: BufRead>(src: &mut LineSource<R>) -> Result<Option<Frame>> {
    let mut current: Option<FrameInProgress> = None;

    while let Some(tok) = src.next_token()? {
        if let Some(name) = tok.strip_prefix("data_") {
            if let Some(prev) = current.take() {
                // Push back: we rebuild a fake "data_" token via the pending stack.
                // Easiest: wrap in a pseudo-line and put back through pending.
                src.pending.push(format!("data_{}", name));
                return Ok(Some(prev.build_frame()?));
            }
            current = Some(FrameInProgress::new(name.to_string()));
            continue;
        }
        let frame = match current.as_mut() {
            Some(f) => f,
            None => continue, // skip stray tokens before any data_ block
        };

        if tok == "loop_" {
            handle_loop(src, frame)?;
            continue;
        }

        if let Some(stripped) = tok.strip_prefix('_') {
            // Key-value: read the next token as value.
            let key = format!("_{}", stripped);
            let value = src
                .next_token()?
                .ok_or_else(|| invalid_data(format!("missing value for {}", key)))?;
            frame.set_cell(&key, &value);
            frame.set_symmetry(&key, &value);
            // A category of one row may be written as key-value pairs.
            if is_structure_key(&key) {
                frame
                    .structure_cols
                    .entry(key.clone())
                    .or_default()
                    .push(value.clone());
            }
            // Save scalar string values into meta when small.
            if value.len() < 256 && key.starts_with("_chemical_") {
                frame.meta.insert(key, value);
            }
            continue;
        }

        // Stray tokens outside any structure — ignore.
    }

    if let Some(f) = current {
        let frame = f.build_frame()?;
        // Every door reads through here, so every door checks here.
        crate::io::reader::check_read_frame(&frame)?;
        return Ok(Some(frame));
    }
    Ok(None)
}

/// Handle a `loop_` table. Reads header `_keys` until a non-`_` token, then
/// consumes `n_keys * n_rows` tokens as data values.
fn handle_loop<R: BufRead>(src: &mut LineSource<R>, frame: &mut FrameInProgress) -> Result<()> {
    let mut keys: Vec<String> = Vec::new();

    while let Some(tok) = src.next_token()? {
        if let Some(rest) = tok.strip_prefix('_') {
            keys.push(format!("_{}", rest));
            continue;
        }
        // First non-`_` token is the first data value — push back via pending.
        src.pending.push(tok);
        break;
    }
    if keys.is_empty() {
        return Ok(()); // empty loop_; rare but allowed
    }

    // Only the *coordinate-bearing* atom_site loop is a true atom loop.
    // Anisotropic-displacement loops (`_atom_site_aniso_*`) and similar use
    // the same prefix but lack coordinates and must be skipped. Likewise,
    // ignore any second atom loop in the same block — only the first wins.
    let has_coord_col = keys.iter().any(|k| {
        k == "_atom_site_fract_x"
            || k == "_atom_site.fract_x"
            || k == "_atom_site_Cartn_x"
            || k == "_atom_site.Cartn_x"
    });
    let already_have_atoms = !frame.atom_cols.is_empty();
    let is_atom_loop = has_coord_col && !already_have_atoms;
    let is_structure_loop = is_structure_key(&keys[0]);

    // The symmetry-operator column of the first loop that has one; any
    // other column of that loop (`_symmetry_equiv_pos_site_id`, …) is not
    // kept.
    let symop_col = keys
        .iter()
        .position(|k| is_tag(k, SYMOP_TAGS))
        .filter(|_| frame.symops.is_none());
    let mut symops = Vec::new();

    let n_cols = keys.len();
    if is_atom_loop {
        // Pre-allocate columns we care about.
        for k in &keys {
            frame.atom_cols.entry(k.clone()).or_default();
        }
    }

    // Collect data rows: read `n_cols` tokens at a time. End the loop when:
    //  - we run out of tokens (EOF), OR
    //  - the next token starts with `_`, `loop_`, `data_`, `save_`, or `global_`.
    'outer: loop {
        let mut row: Vec<String> = Vec::with_capacity(n_cols);
        for col_idx in 0..n_cols {
            let tok = match src.next_token()? {
                Some(t) => t,
                None => {
                    if col_idx == 0 {
                        break 'outer;
                    } else {
                        return Err(invalid_data(format!(
                            "CIF loop ended mid-row (got {} of {} cols)",
                            col_idx, n_cols
                        )));
                    }
                }
            };
            if col_idx == 0 {
                let lower = tok.as_str();
                if lower.starts_with('_')
                    || lower == "loop_"
                    || lower.starts_with("data_")
                    || lower.starts_with("save_")
                    || lower == "global_"
                {
                    src.pending.push(tok);
                    break 'outer;
                }
            }
            row.push(tok);
        }
        if let Some(col) = symop_col {
            symops.push(row[col].clone());
        }
        if is_atom_loop {
            for (key, val) in keys.iter().zip(row) {
                frame.atom_cols.get_mut(key).unwrap().push(val);
            }
        } else if is_structure_loop {
            for (key, val) in keys.iter().zip(row) {
                frame
                    .structure_cols
                    .entry(key.clone())
                    .or_default()
                    .push(val);
            }
        }
    }
    if symop_col.is_some() {
        frame.symops = Some(symops);
    }

    Ok(())
}

/// `FrameReader`-trait wrapper.
///
/// It covers the CIF subset most molecular work needs:
///
/// - `data_<id>` blocks. Multi-block files yield one [`Frame`] per
///   [`CifReader::read`] call.
/// - Key-value pairs `_key  value`, including parenthesized esd (`5.917(3)`).
/// - `loop_` tables. Only `_atom_site_*` (small-molecule CIF) and
///   `_atom_site.*` (mmCIF) loops are extracted into an atoms block — all
///   other loops are tolerantly skipped.
/// - Cell parameters: `_cell_length_a/b/c`, `_cell_angle_alpha/beta/gamma`.
/// - Symmetry, kept as frame metadata: the operator triplets of the first
///   `_symmetry_equiv_pos_as_xyz` / `_space_group_symop_operation_xyz` /
///   `_space_group_symop.operation_xyz` loop under
///   [`keys::SYMOPS`](crate::core::keys::SYMOPS) (a JSON array of strings,
///   verbatim, in file order), and the `_symmetry_space_group_name_H-M` /
///   `_space_group_name_H-M_alt` / `_space_group.name_H-M_alt` symbol under
///   [`keys::SPACE_GROUP`](crate::core::keys::SPACE_GROUP) (a string). The
///   mmCIF `_symmetry_equiv.pos_as_xyz` and `_symmetry.space_group_name_H-M`
///   are read too. [`CifWriter`] writes both back.
/// - A crystal is read as its unit cell, as VESTA reads it: when the sites
///   are fractional, every site is expanded by the group the block states
///   ([`SpaceGroup::expand_frame`](crate::core::SpaceGroup::expand_frame)),
///   each image a copy of its site's row, a site listed twice kept once,
///   and the frame then states P1 (`symops` is `["x,y,z"]`, no space-group
///   symbol), so writing it and reading it back gives the same cell. The
///   group is the operator loop; without one, the Hall symbol
///   (`_space_group_name_Hall`, …), else the Hermann–Mauguin symbol, else
///   the number (`_space_group_IT_number`, `_symmetry_Int_Tables_number`),
///   resolved against the 230 groups' settings
///   ([`SpaceGroup::from_name`](crate::core::SpaceGroup::from_name):
///   origin choice 1 unless stated, an R lattice's axes from the cell). A
///   block stating none of them is read as the sites it lists. A Cartesian
///   model (mmCIF) is the deposited model and keeps its operators verbatim.
/// - Atom-site columns: `label`, `type_symbol`, `fract_x/y/z`, `Cartn_x/y/z`,
///   `occupancy`, `B_iso_or_equiv`. Without `type_symbol`, the species is
///   the element the `label` starts with (`Si`, `C12`, `Ca2`), when every
///   label names one.
/// - The secondary structure an mmCIF states (`_struct_conf.*`,
///   `_struct_sheet_range.*`), as the
///   [`secondary_structure`](crate::core::keys::SECONDARY_STRUCTURE) column
///   of `atoms`. [`CifWriter`] does not write it.
/// - Comments (`#`) and blank lines.
/// - Multi-line strings (`;...;`) are recognised and skipped when they appear
///   as a column value — their content is preserved as a single token.
/// - Quoted strings (`'...'`, `"..."`).
/// - Special values `?` and `.` (treated as empty).
///
/// Out of scope: full CIF dictionary validation, `save_` blocks and `loop_`
/// nesting.
pub struct CifReader<R: BufRead> {
    src: LineSource<R>,
    index: Option<Vec<FrameOffset>>,
}

impl<R: BufRead> Reader for CifReader<R> {
    type R = R;
    fn new(reader: R) -> Self {
        Self {
            src: LineSource::new(reader),
            index: None,
        }
    }
}

impl CifReader<Box<dyn ReadSeek>> {
    /// Open a CIF file, or the bytes of one, for random access by `data_`
    /// block.
    pub fn open<'a>(src: impl Into<Source<'a>>) -> Result<Self> {
        Ok(Self::new(src.into().owned_reader()?))
    }
}

impl<R: BufRead + Seek> TrajectoryReader for CifReader<R> {
    fn build_index(&mut self) -> Result<()> {
        if self.index.is_none() {
            // A `data_` line inside a `;`-delimited text field opens no
            // block: the parser reads the field as one value.
            let mut in_text = false;
            self.index = Some(crate::io::frame_index::index_line_records(
                &mut self.src.reader,
                |line| {
                    if line.starts_with(';') {
                        in_text = !in_text;
                        return false;
                    }
                    !in_text && line.trim_start().starts_with("data_")
                },
            )?);
        }
        Ok(())
    }

    fn read_frame(&mut self, index: usize) -> Result<Option<Frame>> {
        self.build_index()?;
        let Some(at) = self.index.as_ref().and_then(|o| o.get(index).copied()) else {
            return Ok(None);
        };
        let bytes = crate::io::frame_index::frame_bytes(&mut self.src.reader, at)?;
        read_cif(bytes.as_slice()).map(Some)
    }

    fn len(&mut self) -> Result<usize> {
        self.build_index()?;
        Ok(self.index.as_ref().map_or(0, Vec::len))
    }
}

impl<R: BufRead> FrameReader for CifReader<R> {
    fn read(&mut self) -> Result<Option<Frame>> {
        // Validate on the way out: a frame that violates the vocabulary
        // is a malformed file or a reader bug, not a result to return.
        read_one_block(&mut self.src)
    }
}

/// Read the first `data_` block of a CIF file.
pub fn read_cif<'a>(src: impl Into<Source<'a>>) -> Result<Frame> {
    let src = src.into();
    CifReader::new(src.reader()?)
        .read()?
        .ok_or_else(|| invalid_data(format!("{}: no CIF data_ block", src.name())))
}

// ---------------------------------------------------------------------------
// Writer
// ---------------------------------------------------------------------------

/// Write a frame as a single-block CIF file.
pub fn write_cif<'a>(sink: impl Into<Sink<'a>>, frame: &Frame) -> Result<()> {
    sink.into().put_with(|w| write_frame_to(w, frame))
}

/// Write a Frame as a single CIF data block. Cell parameters come from
/// `frame.simbox`; atoms from the `atoms` block.
///
/// A frame that states P1 on a fully periodic cell (see [`crystal_cell`])
/// is a crystal's unit cell and is written as one: fractional sites
/// (`_atom_site_fract_*`) and the `x,y,z` operator loop, the form VESTA and
/// other crystallographic tools read, and the form this reader reads back as
/// the same unit cell. Every other frame — no symmetry stated, operators
/// beyond the identity (a Cartesian model's own), or no periodic cell — is
/// written as listed, in Cartesian sites (`_atom_site_Cartn_*`): nothing
/// here assumes P1 for a frame that does not state it.
fn write_frame_to<W: Write>(writer: &mut W, frame: &Frame) -> Result<()> {
    crate::io::null_cells::refuse_null_cells(frame, "atoms", &["x", "y", "z"])?;
    // Every door writes through here, so every door checks here.
    crate::io::writer::check_write_frame(frame)?;
    let atoms = frame
        .get("atoms")
        .ok_or_else(|| invalid_data("CIF write: frame has no atoms block"))?;
    let n = atoms
        .n_rows()
        .ok_or_else(|| invalid_data("CIF write: atoms block has no rows"))?;

    let title = frame
        .meta
        .get("title")
        .and_then(|value| value.as_str())
        .unwrap_or("molrs");
    writeln!(writer, "data_{}", sanitise_data_name(title))?;

    if let Some(sb) = frame.simbox.as_ref() {
        let lengths = sb.lengths();
        writeln!(writer, "_cell_length_a    {:.6}", lengths[0])?;
        writeln!(writer, "_cell_length_b    {:.6}", lengths[1])?;
        writeln!(writer, "_cell_length_c    {:.6}", lengths[2])?;
        // Compute angles from H columns.
        let h = ndarray::arr2(&sb.matrix());
        let v1 = [h[(0, 0)], h[(1, 0)], h[(2, 0)]];
        let v2 = [h[(0, 1)], h[(1, 1)], h[(2, 1)]];
        let v3 = [h[(0, 2)], h[(1, 2)], h[(2, 2)]];
        let alpha = angle_deg(&v2, &v3);
        let beta = angle_deg(&v1, &v3);
        let gamma = angle_deg(&v1, &v2);
        writeln!(writer, "_cell_angle_alpha {:.6}", alpha)?;
        writeln!(writer, "_cell_angle_beta  {:.6}", beta)?;
        writeln!(writer, "_cell_angle_gamma {:.6}", gamma)?;
    }
    write_symmetry(writer, frame)?;
    let cell = crystal_cell(frame);
    writeln!(writer)?;
    writeln!(writer, "loop_")?;
    writeln!(writer, "_atom_site_label")?;
    writeln!(writer, "_atom_site_type_symbol")?;
    let axis = if cell.is_some() { "fract" } else { "Cartn" };
    for c in ["x", "y", "z"] {
        writeln!(writer, "_atom_site_{axis}_{c}")?;
    }

    let xs = atoms
        .get("x")
        .and_then(|c| c.get::<f64>())
        .ok_or_else(|| invalid_data("atoms.x missing"))?;
    let ys = atoms
        .get("y")
        .and_then(|c| c.get::<f64>())
        .ok_or_else(|| invalid_data("atoms.y missing"))?;
    let zs = atoms
        .get("z")
        .and_then(|c| c.get::<f64>())
        .ok_or_else(|| invalid_data("atoms.z missing"))?;
    let labels = atoms.get("name").and_then(|c| c.get::<String>());
    // A null name is generated like an absent column (`null_cells`).
    let name_valid = atoms.validity("name");
    // CIF spells species as `_atom_site_type_symbol`; the writer reads the
    // `element` column and nothing else. An empty value writes CIF's own
    // "unknown" placeholder `?`.
    let symbols = atoms
        .get("element")
        .and_then(|c| c.get::<String>())
        .ok_or_else(|| {
            invalid_data(
                "CIF write: atoms block has no string 'element' column; a frame that \
                 carries only atomic_number needs `Element::fill_symbols(&mut frame)` \
                 first",
            )
        })?;

    let xyz = Array2::from_shape_fn((n, 3), |(i, k)| [xs, ys, zs][k][[i]]);
    let sites = match cell {
        Some(simbox) => simbox.to_frac(xyz.view()),
        None => xyz,
    };
    for i in 0..n {
        let label = match labels {
            Some(c) if name_valid.is_none_or(|valid| valid[i]) => c[[i]].clone(),
            _ => format!("X{}", i + 1),
        };
        let sym = match symbols[[i]].trim() {
            "" => "?",
            s => s,
        };
        writeln!(
            writer,
            "{} {} {:.6} {:.6} {:.6}",
            label,
            sym,
            sites[(i, 0)],
            sites[(i, 1)],
            sites[(i, 2)]
        )?;
    }
    Ok(())
}

/// The cell of a frame that is a crystal's unit cell: it states P1 (its
/// [`keys::SYMOPS`] are the identity alone, as the reader leaves a crystal it
/// expanded), its box is periodic along all three axes, and its sites read
/// back as themselves — every one inside the cell and no two of one element
/// on one position, so the reader's expansion keeps each where it is.
/// `None` for any other frame, including one that states no symmetry at all
/// and a Cartesian model that states P1 but lists atoms outside its cell or
/// on top of each other (alternate locations): written as fractional sites,
/// those would be wrapped and merged on reading.
fn crystal_cell(frame: &Frame) -> Option<&SimBox> {
    let simbox = frame.simbox.as_ref()?;
    if !simbox.pbc().iter().all(|&periodic| periodic) {
        return None;
    }
    frame.meta.get(keys::SYMOPS)?;
    let group = SpaceGroup::from_frame(frame).ok()?;
    if group.order() != 1 {
        return None;
    }
    let atoms = frame.get("atoms")?;
    let column = |name: &str| atoms.get(name).and_then(|c| c.get::<f64>());
    let (x, y, z) = (column("x")?, column("y")?, column("z")?);
    let xyz = Array2::from_shape_fn((x.len(), 3), |(i, k)| [x[[i]], y[[i]], z[[i]]][k]);
    let frac = simbox.to_frac(xyz.view());
    let species = atoms.get("element").and_then(|c| c.get::<String>());
    let sites: Vec<([F; 3], Option<&String>)> = frac
        .rows()
        .into_iter()
        .enumerate()
        .map(|(i, p)| ([p[0], p[1], p[2]], species.map(|s| &s[[i]])))
        .collect();
    let images = group.expand_sites(sites.iter().cloned(), SITE_TOLERANCE);
    let reads_back = images.len() == sites.len()
        && images.iter().all(|(site, image)| {
            let listed = sites[*site].0;
            (0..3).all(|k| (image[k] - listed[k]).abs() <= SAME_SITE)
        });
    reads_back.then_some(simbox)
}

/// How far (fractional) a site may move on being read back and still be the
/// site that was written: rounding, not wrapping (which moves it by ~1).
const SAME_SITE: F = 1e-9;

/// Write the frame's [`keys::SPACE_GROUP`] and [`keys::SYMOPS`] metadata
/// back as the `_space_group_name_H-M_alt` tag and the
/// `_space_group_symop_operation_xyz` loop, so a CIF read and written again
/// keeps its symmetry.
///
/// # Errors
///
/// `InvalidData` when either key holds a value of the wrong form: the symbol
/// must be a string, the operators a JSON array of strings.
fn write_symmetry<W: Write>(writer: &mut W, frame: &Frame) -> Result<()> {
    if let Some(value) = frame.meta.get(keys::SPACE_GROUP) {
        let symbol = value.as_str().ok_or_else(|| {
            invalid_data(format!(
                "CIF write: meta '{}' must be a string, got {}",
                keys::SPACE_GROUP,
                value.dtype()
            ))
        })?;
        writeln!(writer, "_space_group_name_H-M_alt {}", quote_value(symbol))?;
    }
    let Some(value) = frame.meta.get(keys::SYMOPS) else {
        return Ok(());
    };
    let ops = symop_strings(value).ok_or_else(|| {
        invalid_data(format!(
            "CIF write: meta '{}' must be a JSON array of operator strings",
            keys::SYMOPS
        ))
    })?;
    if ops.is_empty() {
        return Ok(());
    }
    writeln!(writer)?;
    writeln!(writer, "loop_")?;
    writeln!(writer, "_space_group_symop_operation_xyz")?;
    for op in ops {
        writeln!(writer, "{}", quote_value(op))?;
    }
    Ok(())
}

/// The operator strings of a [`keys::SYMOPS`] value, or `None` when it is
/// not a JSON array of strings.
fn symop_strings(value: &MetaValue) -> Option<Vec<&str>> {
    let MetaValue::Json(serde_json::Value::Array(items)) = value else {
        return None;
    };
    items.iter().map(serde_json::Value::as_str).collect()
}

/// A CIF value token: quoted when it holds whitespace or a quote, or starts
/// with a character that would read as something else.
fn quote_value(value: &str) -> String {
    let plain = !value.is_empty()
        && !value
            .chars()
            .any(|c| c.is_whitespace() || c == '\'' || c == '"')
        && !value.starts_with(['_', '#', '$', ';', '[', ']']);
    if plain {
        value.to_string()
    } else if value.contains('\'') {
        format!("\"{value}\"")
    } else {
        format!("'{value}'")
    }
}

fn sanitise_data_name(s: &str) -> String {
    s.chars()
        .map(|c| if c.is_whitespace() { '_' } else { c })
        .collect()
}

fn angle_deg(u: &[F; 3], v: &[F; 3]) -> F {
    let dot = u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
    let nu = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt();
    let nv = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    let c = (dot / (nu * nv)).clamp(-1.0, 1.0);
    c.acos().to_degrees()
}

/// A CIF writer: one `data_` block per [`FrameWriter::write`], which
/// [`CifReader`] reads back block by block.
pub struct CifWriter<W: Write> {
    writer: W,
}

impl<'a> CifWriter<SinkWriter<'a>> {
    /// Create a CIF file, or fill a buffer, block by block.
    pub fn create(sink: impl Into<Sink<'a>>) -> Result<Self> {
        Ok(Self {
            writer: sink.into().writer()?,
        })
    }
}

impl<W: Write> Writer for CifWriter<W> {
    type W = W;
    fn new(writer: W) -> Self {
        Self { writer }
    }
}

impl<W: Write> FrameWriter for CifWriter<W> {
    fn write(&mut self, frame: &Frame) -> Result<()> {
        write_frame_to(&mut self.writer, frame)?;
        self.writer.flush()
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    const SMALL_CIF: &str = "\
data_test
_cell_length_a 5.0
_cell_length_b 5.0
_cell_length_c 5.0
_cell_angle_alpha 90.0
_cell_angle_beta  90.0
_cell_angle_gamma 90.0
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
C1 C 0.0 0.0 0.0
C2 C 0.5 0.5 0.5
";

    #[test]
    fn reads_small_cif() {
        let mut reader = CifReader::new(Cursor::new(SMALL_CIF.as_bytes()));
        let frame = reader.read().unwrap().unwrap();
        let atoms = frame.get("atoms").unwrap();
        assert_eq!(atoms.n_rows(), Some(2));
        let xs = atoms.get("x").and_then(|c| c.get::<f64>()).unwrap();
        assert!((xs[[1]] - 2.5).abs() < 1e-9, "got {}", xs[[1]]);
        assert!(frame.simbox.is_some());
    }

    #[test]
    fn round_trip_small_cif() {
        let frame = {
            let mut reader = CifReader::new(Cursor::new(SMALL_CIF.as_bytes()));
            reader.read().unwrap().unwrap()
        };
        let mut buf = Vec::new();
        write_frame_to(&mut buf, &frame).unwrap();
        let mut reader2 = CifReader::new(Cursor::new(&buf));
        let frame2 = reader2.read().unwrap().unwrap();
        let xs1 = frame
            .get("atoms")
            .unwrap()
            .get("x")
            .and_then(|c| c.get::<f64>())
            .unwrap();
        let xs2 = frame2
            .get("atoms")
            .unwrap()
            .get("x")
            .and_then(|c| c.get::<f64>())
            .unwrap();
        for i in 0..xs1.len() {
            assert!((xs1[[i]] - xs2[[i]]).abs() < 1e-4);
        }
    }

    /// A coordinate the file does not state, or cannot spell, is refused by
    /// name: the atom is not placed at the origin.
    #[test]
    fn an_unreadable_or_missing_coordinate_is_refused() {
        for (text, needle) in [
            (SMALL_CIF.replace("C2 C 0.5 0.5", "C2 C 0.5 abc"), "\"abc\""),
            (SMALL_CIF.replace("C2 C 0.5 0.5", "C2 C 0.5 ?"), "row 1"),
        ] {
            let err = CifReader::new(Cursor::new(text.as_bytes()))
                .read()
                .unwrap_err();
            assert!(err.to_string().contains(needle), "{err}");
        }
    }

    /// An occupancy or atom id of `?` is a null row; one that is no number is
    /// refused.
    #[test]
    fn optional_numeric_columns_keep_placeholders_null() {
        let text = SMALL_CIF
            .replace(
                "_atom_site_fract_z\n",
                "_atom_site_fract_z\n_atom_site_occupancy\n_atom_site_id\n",
            )
            .replace("C1 C 0.0 0.0 0.0", "C1 C 0.0 0.0 0.0 1.0 1")
            .replace("C2 C 0.5 0.5 0.5", "C2 C 0.5 0.5 0.5 ? ?");
        let frame = CifReader::new(Cursor::new(text.as_bytes()))
            .read()
            .unwrap()
            .unwrap();
        let atoms = frame.get("atoms").unwrap();
        for key in ["occupancy", "id"] {
            let valid = atoms.validity(key).expect("masked").to_vec();
            assert_eq!(valid, [true, false], "{key}");
        }
        let bad = text.replace("1.0 1", "high 1");
        let err = CifReader::new(Cursor::new(bad.as_bytes()))
            .read()
            .unwrap_err();
        assert!(err.to_string().contains("_atom_site_occupancy"), "{err}");
    }

    #[test]
    fn a_placeholder_type_symbol_is_a_null_row_and_writes_back_as_unknown() {
        let text = SMALL_CIF.replace("C2 C 0.5", "C2 ? 0.5");
        let frame = CifReader::new(Cursor::new(text.as_bytes()))
            .read()
            .unwrap()
            .unwrap();
        let atoms = frame.get("atoms").unwrap();
        let el = atoms
            .get("element")
            .and_then(|c| c.get::<String>())
            .unwrap();
        assert_eq!((el[[0]].as_str(), el[[1]].as_str()), ("C", ""));
        assert_eq!(atoms.validity("element"), Some(&[true, false][..]));

        let mut buf = Vec::new();
        write_frame_to(&mut buf, &frame).unwrap();
        let out = String::from_utf8(buf).unwrap();
        assert!(out.lines().any(|l| l.starts_with("C2 ? ")), "{out}");
    }

    #[test]
    fn writer_requires_an_element_column() {
        let mut frame = CifReader::new(Cursor::new(SMALL_CIF.as_bytes()))
            .read()
            .unwrap()
            .unwrap();
        let mut atoms = frame.get("atoms").unwrap().clone();
        atoms.remove("element");
        frame.insert("atoms", atoms);
        let err = write_frame_to(&mut Vec::new(), &frame).unwrap_err();
        assert!(err.to_string().contains("fill_symbols"), "{err}");
    }

    /// `CifReader::open` reads `data_` blocks by index; a `data_` line inside a
    /// `;` text field opens none.
    #[test]
    fn cif_reader_open_reads_blocks_by_index() {
        use crate::io::reader::TrajectoryReader;
        let text = format!(
            "{SMALL_CIF}\n_note\n;\ndata_not_a_block\n;\n{}",
            SMALL_CIF.replacen("data_", "data_second", 1)
        );
        let mut reader = CifReader::open(text.as_bytes()).unwrap();
        assert_eq!(reader.len().unwrap(), 2);
        assert!(reader.read_frame(1).unwrap().is_some());
        assert!(reader.read_frame(2).unwrap().is_none());
    }

    #[test]
    fn esd_strip() {
        assert_eq!(strip_esd("5.917(3)"), "5.917");
        assert_eq!(strip_esd("90.000"), "90.000");
    }

    const P21C_CIF: &str = "\
data_p21c
_symmetry_space_group_name_H-M   'P 21/c'
_cell_length_a 5.0
_cell_length_b 6.0
_cell_length_c 7.0
_cell_angle_alpha 90.0
_cell_angle_beta  100.0
_cell_angle_gamma 90.0
loop_
_symmetry_equiv_pos_site_id
_symmetry_equiv_pos_as_xyz
1 'x, y, z'
2 '-x, y+1/2, -z+1/2'
3 '-x, -y, -z'
4 'x, -y+1/2, z+1/2'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
C1 C 0.1 0.2 0.3
";

    const P21C_OPS: [&str; 4] = [
        "x, y, z",
        "-x, y+1/2, -z+1/2",
        "-x, -y, -z",
        "x, -y+1/2, z+1/2",
    ];

    fn symops(frame: &Frame) -> Vec<String> {
        let value = frame.meta.get(keys::SYMOPS).expect("symops meta");
        symop_strings(value)
            .expect("a JSON array of strings")
            .into_iter()
            .map(str::to_string)
            .collect()
    }

    const IDENTITY: [&str; 1] = ["x,y,z"];

    /// A crystal is read as its unit cell: the general position of P 21/c
    /// has four images, each a copy of the site's row, and the frame then
    /// states P1.
    #[test]
    fn a_crystal_is_read_as_its_unit_cell() {
        let frame = crate::io::read_cif((P21C_CIF).as_bytes()).unwrap();
        let atoms = frame.get("atoms").unwrap();
        assert_eq!(atoms.n_rows(), Some(4));
        let element = atoms.get("element").unwrap().get::<String>().unwrap();
        assert!(element.iter().all(|s| s == "C"));
        assert_eq!(symops(&frame), IDENTITY);
        assert_eq!(frame.meta.get(keys::SPACE_GROUP), None);
    }

    /// Rock salt with no operator loop: the four ways a file can name its
    /// group instead (name, Hall symbol, number, old unbarred name), each
    /// read as the 8-atom cell.
    fn salt_named(tag_and_value: &str) -> String {
        format!(
            "data_NaCl
_cell_length_a 5.64
_cell_length_b 5.64
_cell_length_c 5.64
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
{tag_and_value}
loop_
_atom_site_label
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Na1 0 0 0
Cl1 0.5 0.5 0.5
"
        )
    }

    #[test]
    fn a_crystal_that_only_names_its_group_is_read_as_its_unit_cell() {
        for stated in [
            "_symmetry_space_group_name_H-M 'F m -3 m'",
            "_space_group_name_H-M_alt 'F m 3 m'",
            "_space_group_name_Hall '-F 4 2 3'",
            "_space_group_IT_number 225",
            "_symmetry_space_group_name_H-M 'not a group'\n_symmetry_Int_Tables_number 225",
        ] {
            let text = salt_named(stated);
            let frame =
                crate::io::read_cif(text.as_bytes()).unwrap_or_else(|e| panic!("{stated}: {e}"));
            let atoms = frame.get("atoms").unwrap();
            assert_eq!(atoms.n_rows(), Some(8), "{stated}");
            let element = atoms.get("element").unwrap().get::<String>().unwrap();
            assert_eq!(element.iter().filter(|s| *s == "Na").count(), 4, "{stated}");
            assert_eq!(symops(&frame), IDENTITY, "{stated}");
        }
    }

    #[test]
    fn a_group_name_that_names_no_group_is_refused() {
        let text = salt_named("_symmetry_space_group_name_H-M 'Q 42'");
        let err = crate::io::read_cif(text.as_bytes()).unwrap_err();
        assert!(err.to_string().contains("Q 42"), "{err}");
    }

    /// The operator loop wins over a name that disagrees with it.
    #[test]
    fn the_operator_loop_wins_over_the_name() {
        let text = salt_named(
            "_symmetry_space_group_name_H-M 'P 1'\nloop_\n_symmetry_equiv_pos_as_xyz\nx,y,z\n-x,-y,-z",
        );
        let frame = crate::io::read_cif(text.as_bytes()).unwrap();
        assert_eq!(frame.get("atoms").unwrap().n_rows(), Some(2));
    }

    /// A Cartesian model (mmCIF) is the deposited model: its atoms and
    /// operators stay as the file states them.
    #[test]
    fn a_cartesian_model_keeps_its_atoms_and_operators() {
        let cartesian = P21C_CIF
            .replace("_atom_site_fract_", "_atom_site_Cartn_")
            .replace("C1 C 0.1 0.2 0.3", "C1 C 1.0 2.0 3.0");
        let frame = crate::io::read_cif(cartesian.as_bytes()).unwrap();
        assert_eq!(frame.get("atoms").unwrap().n_rows(), Some(1));
        assert_eq!(symops(&frame), P21C_OPS);
        assert_eq!(
            frame.meta.get(keys::SPACE_GROUP).and_then(|v| v.as_str()),
            Some("P 21/c")
        );
    }

    #[test]
    fn an_operator_that_does_not_parse_is_refused() {
        let bad = P21C_CIF.replace("'x, -y+1/2, z+1/2'", "'x, -y+1/2, q'");
        let err = crate::io::read_cif(bad.as_bytes()).unwrap_err();
        assert!(
            err.to_string().contains("data_p21c") || err.to_string().contains("p21c"),
            "{err}"
        );
    }

    fn small_molecule_cif(atom_loop: &str) -> String {
        format!(
            "data_x\n_cell_length_a 5\n_cell_length_b 5\n_cell_length_c 5\n\
             _cell_angle_alpha 90\n_cell_angle_beta 90\n_cell_angle_gamma 90\n\
             loop_\n_atom_site_label\n{atom_loop}"
        )
    }

    fn elements(frame: &Frame) -> Option<Vec<String>> {
        let col = frame.get("atoms").unwrap().get("element")?;
        Some(col.get::<String>().unwrap().iter().cloned().collect())
    }

    /// Without `_atom_site_type_symbol`, the species is read from the label,
    /// which by CIF convention starts with it: a two-letter symbol is
    /// written with its second letter lowercase.
    #[test]
    fn a_label_names_the_species_when_no_type_symbol_is_given() {
        let cif = small_molecule_cif(
            "_atom_site_fract_x\n_atom_site_fract_y\n_atom_site_fract_z\n\
             Si 0 0 0\nC12 0.1 0 0\nO1W 0.2 0 0\nCa2 0.3 0 0\nCl3 0.4 0 0\n",
        );
        let frame = crate::io::read_cif(cif.as_bytes()).unwrap();
        assert_eq!(
            elements(&frame).unwrap(),
            ["Si", "C", "O", "Ca", "Cl"].map(String::from)
        );
    }

    #[test]
    fn a_type_symbol_wins_over_the_label() {
        let cif = small_molecule_cif(
            "_atom_site_type_symbol\n_atom_site_fract_x\n_atom_site_fract_y\n\
             _atom_site_fract_z\nCa1 C 0 0 0\n",
        );
        let frame = crate::io::read_cif(cif.as_bytes()).unwrap();
        assert_eq!(elements(&frame).unwrap(), ["C".to_string()]);
    }

    /// A label that names no element leaves the species unstated rather
    /// than guessed: no `element` column, as before.
    #[test]
    fn labels_that_name_no_element_state_no_species() {
        let cif = small_molecule_cif(
            "_atom_site_fract_x\n_atom_site_fract_y\n_atom_site_fract_z\n\
             Si1 0 0 0\nQ1 0.5 0 0\n",
        );
        let frame = crate::io::read_cif(cif.as_bytes()).unwrap();
        assert_eq!(elements(&frame), None);
    }

    #[test]
    fn reads_the_modern_and_ddl2_symmetry_tags() {
        let modern = P21C_CIF
            .replace(
                "_symmetry_space_group_name_H-M",
                "_space_group_name_H-M_alt",
            )
            .replace("_symmetry_equiv_pos_site_id", "_space_group_symop_id")
            .replace(
                "_symmetry_equiv_pos_as_xyz",
                "_space_group_symop_operation_xyz",
            );
        let ddl2 = P21C_CIF
            .replace(
                "_symmetry_space_group_name_H-M",
                "_space_group.name_H-M_alt",
            )
            .replace("_symmetry_equiv_pos_site_id", "_space_group_symop.id")
            .replace(
                "_symmetry_equiv_pos_as_xyz",
                "_space_group_symop.operation_xyz",
            );
        // Each spelling's operators are read: the site expands into four.
        for text in [modern, ddl2] {
            let frame = crate::io::read_cif(text.as_bytes()).unwrap();
            assert_eq!(frame.get("atoms").unwrap().n_rows(), Some(4));
            assert_eq!(symops(&frame), IDENTITY);
        }
    }

    #[test]
    fn a_block_without_symmetry_has_no_symmetry_meta() {
        let frame = crate::io::read_cif((SMALL_CIF).as_bytes()).unwrap();
        assert!(frame.meta.get(keys::SYMOPS).is_none());
        assert!(frame.meta.get(keys::SPACE_GROUP).is_none());
        let unknown = SMALL_CIF.replace("data_test\n", "data_test\n_space_group_name_H-M_alt ?\n");
        let frame = crate::io::read_cif(unknown.as_bytes()).unwrap();
        assert!(frame.meta.get(keys::SPACE_GROUP).is_none());
    }

    #[test]
    fn symmetry_round_trips_through_the_writer() {
        let round_trip = |text: &str| {
            let frame = crate::io::read_cif(text.as_bytes()).unwrap();
            let text =
                crate::io::writer::capture(|sink| crate::io::write_cif(sink, &frame)).unwrap();
            (frame, crate::io::read_cif(text.as_bytes()).unwrap())
        };
        // A crystal comes back as the same P1 cell, not expanded twice.
        let (cell, back) = round_trip(P21C_CIF);
        assert_eq!(back.get("atoms").unwrap().n_rows(), Some(4));
        assert_eq!(symops(&back), IDENTITY);
        let (a, b) = (cell.coords().unwrap(), back.coords().unwrap());
        assert!((a - b).iter().all(|d| d.abs() < 1e-4));
        // A Cartesian model keeps its operators and symbol.
        let model = P21C_CIF
            .replace("_atom_site_fract_", "_atom_site_Cartn_")
            .replace("C1 C 0.1 0.2 0.3", "C1 C 1.0 2.0 3.0");
        let (_, back) = round_trip(&model);
        assert_eq!(symops(&back), P21C_OPS);
        assert_eq!(
            back.meta.get(keys::SPACE_GROUP).and_then(|v| v.as_str()),
            Some("P 21/c")
        );
        assert_eq!(back.get("atoms").unwrap().n_rows(), Some(1));
    }

    fn written(frame: &Frame) -> String {
        crate::io::writer::capture(|sink| crate::io::write_cif(sink, frame)).unwrap()
    }

    /// A crystal read as its unit cell states P1, and is written back as a
    /// crystal: fractional sites and the identity loop, which VESTA reads and
    /// this reader takes for the same cell again.
    #[test]
    fn a_unit_cell_is_written_with_fractional_sites() {
        let cell = crate::io::read_cif((P21C_CIF).as_bytes()).unwrap();
        let text = written(&cell);
        assert!(text.contains("_atom_site_fract_x"), "{text}");
        assert!(!text.contains("_atom_site_Cartn_"), "{text}");
        assert!(
            text.contains("_space_group_symop_operation_xyz\nx,y,z\n"),
            "{text}"
        );
        let back = crate::io::read_cif(text.as_bytes()).unwrap();
        assert_eq!(symops(&back), IDENTITY);
        assert_eq!(back.get("atoms").unwrap().n_rows(), Some(4));
        let (a, b) = (cell.coords().unwrap(), back.coords().unwrap());
        assert!((a - b).iter().all(|d| d.abs() < 1e-4));
    }

    /// Nothing is assumed: a block that states no symmetry is written as
    /// listed, in Cartesian sites and with no operator loop; so is a frame
    /// that states P1 on a box that is not periodic, and a Cartesian model
    /// with operators of its own.
    #[test]
    fn only_a_stated_p1_cell_is_written_as_a_crystal() {
        let unstated = crate::io::read_cif((SMALL_CIF).as_bytes()).unwrap();
        let text = written(&unstated);
        assert!(text.contains("_atom_site_Cartn_x"), "{text}");
        assert!(!text.contains("_space_group_symop_operation_xyz"), "{text}");

        let mut open = crate::io::read_cif((P21C_CIF).as_bytes()).unwrap();
        let simbox = open.simbox.take().unwrap();
        open.simbox = Some(
            SimBox::new(
                Cell::Matrix(simbox.matrix()),
                simbox.origin(),
                [true, true, false],
            )
            .unwrap(),
        );
        assert!(written(&open).contains("_atom_site_Cartn_x"));

        let model = P21C_CIF
            .replace("_atom_site_fract_", "_atom_site_Cartn_")
            .replace("C1 C 0.1 0.2 0.3", "C1 C 1.0 2.0 3.0");
        let model = crate::io::read_cif(model.as_bytes()).unwrap();
        assert!(written(&model).contains("_atom_site_Cartn_x"));
    }

    /// A Cartesian model stating P1 keeps its operator loop unexpanded, so it
    /// states P1 like a crystal; written as fractional sites, an atom outside
    /// the cell would be wrapped in and two alternate locations merged on
    /// reading. It is written as listed, and reads back as itself.
    #[test]
    fn a_p1_model_whose_sites_would_not_read_back_stays_cartesian() {
        let p1_model = |sites: &str| {
            let text = format!(
                "data_model\n_cell_length_a 10.0\n_cell_length_b 10.0\n_cell_length_c 10.0\n\
                 _cell_angle_alpha 90.0\n_cell_angle_beta 90.0\n_cell_angle_gamma 90.0\n\
                 loop_\n_symmetry_equiv_pos_as_xyz\n'x, y, z'\n\
                 loop_\n_atom_site_label\n_atom_site_type_symbol\n\
                 _atom_site_Cartn_x\n_atom_site_Cartn_y\n_atom_site_Cartn_z\n{sites}"
            );
            crate::io::read_cif(text.as_bytes()).unwrap()
        };
        let xs = |frame: &Frame| {
            frame
                .get("atoms")
                .unwrap()
                .get("x")
                .unwrap()
                .get::<f64>()
                .unwrap()
                .iter()
                .copied()
                .collect::<Vec<f64>>()
        };

        // outside the cell, and two alternate locations 0.005 Å apart
        let model = p1_model("CA C 12.0 3.0 -4.0\nCB C 12.005 3.0 -4.0\nN N 1.0 1.0 1.0\n");
        let text = written(&model);
        assert!(text.contains("_atom_site_Cartn_x"), "{text}");
        let back = crate::io::read_cif(text.as_bytes()).unwrap();
        assert_eq!(xs(&back), xs(&model));

        // the same atoms inside the cell and apart are a crystal's sites
        let cell = p1_model("CA C 2.0 3.0 6.0\nN N 1.0 1.0 1.0\n");
        let text = written(&cell);
        assert!(text.contains("_atom_site_fract_x"), "{text}");
        let back = crate::io::read_cif(text.as_bytes()).unwrap();
        for (a, b) in xs(&back).iter().zip(xs(&cell)) {
            assert!((a - b).abs() < 1e-9, "{a} != {b}");
        }
    }

    #[test]
    fn writer_refuses_malformed_symmetry_meta() {
        let mut frame = crate::io::read_cif((SMALL_CIF).as_bytes()).unwrap();
        frame.meta.insert(keys::SYMOPS, "x,y,z");
        assert!(crate::io::writer::capture(|sink| crate::io::write_cif(sink, &frame)).is_err());
        let mut frame = crate::io::read_cif((SMALL_CIF).as_bytes()).unwrap();
        frame.meta.insert(keys::SPACE_GROUP, 14_i64);
        assert!(crate::io::writer::capture(|sink| crate::io::write_cif(sink, &frame)).is_err());
    }

    #[test]
    fn quote_value_quotes_only_what_needs_it() {
        assert_eq!(quote_value("x,y,z"), "x,y,z");
        assert_eq!(quote_value("x, y, z"), "'x, y, z'");
        assert_eq!(quote_value("P 21/c"), "'P 21/c'");
        assert_eq!(quote_value("it's"), "\"it's\"");
        assert_eq!(quote_value(""), "''");
    }

    const MMCIF: &str = "\
data_prot
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
ATOM 1 N N A ALA A 1 B 1.0 2.0 3.0 0.5 10.5
HETATM 2 O O . HOH C . ? 4.0 5.0 6.0 1.0 20.0
";

    #[test]
    fn mmcif_atoms_take_the_canonical_topology_keys() {
        let frame = CifReader::new(Cursor::new(MMCIF.as_bytes()))
            .read()
            .unwrap()
            .unwrap();
        let atoms = frame.get("atoms").unwrap();
        let strings = |key: &str| -> Vec<String> {
            atoms
                .get(key)
                .and_then(|c| c.get::<String>())
                .unwrap()
                .iter()
                .cloned()
                .collect()
        };
        assert_eq!(strings("chain"), ["A", "C"]);
        assert_eq!(strings("altloc"), ["A", ""]);
        assert_eq!(strings("icode"), ["B", ""]);
        let res_id = atoms.get("res_id").and_then(|c| c.get::<u64>()).unwrap();
        assert_eq!(res_id[[0]], 1);
        assert_eq!(atoms.validity("res_id"), Some(&[true, false][..]));
        let b = atoms.get("b_factor").and_then(|c| c.get::<f64>()).unwrap();
        assert_eq!(b.iter().copied().collect::<Vec<_>>(), [10.5, 20.0]);
        for old in ["chain_id", "res_seq", "b_iso"] {
            assert!(atoms.get(old).is_none(), "{old}");
        }

        let negative = MMCIF.replace("ALA A 1 B", "ALA A -3 B");
        assert!(
            CifReader::new(Cursor::new(negative.as_bytes()))
                .read()
                .is_err()
        );
    }

    /// Residues 1-5 of chain A by label, 11, 12, 12A, 13, 14 of chain X by
    /// author, one CA each; `atom_names` picks which names the loop has.
    fn structure_of(names: &[&str], categories: &str) -> Option<Vec<String>> {
        let rows = [
            ("1", "11", "?"),
            ("2", "12", "?"),
            ("3", "12", "A"),
            ("4", "13", "?"),
            ("5", "14", "?"),
        ];
        let mut text = format!("data_t\n{categories}\nloop_\n");
        for name in ["label_atom_id", "Cartn_x", "Cartn_y", "Cartn_z"]
            .iter()
            .chain(names)
        {
            text.push_str(&format!("_atom_site.{name}\n"));
        }
        for (label, auth, icode) in rows {
            text.push_str("CA 0.0 0.0 0.0");
            for name in names {
                let cell = match *name {
                    "label_asym_id" => "A",
                    "auth_asym_id" => "X",
                    "label_seq_id" => label,
                    "auth_seq_id" => auth,
                    _ => icode,
                };
                text.push_str(&format!(" {cell}"));
            }
            text.push('\n');
        }
        let frame = read_cif(text.as_bytes()).unwrap();
        frame["atoms"]
            .get(keys::SECONDARY_STRUCTURE)
            .and_then(|c| c.get::<String>())
            .map(|c| c.iter().cloned().collect())
    }

    #[test]
    fn mmcif_structure_categories_label_their_residues() {
        // A loop of helices, and strands of one row as key-value pairs.
        let categories = "\
loop_
_struct_conf.conf_type_id
_struct_conf.id
_struct_conf.beg_label_asym_id
_struct_conf.beg_label_seq_id
_struct_conf.end_label_asym_id
_struct_conf.end_label_seq_id
_struct_conf.beg_auth_asym_id
_struct_conf.beg_auth_seq_id
_struct_conf.pdbx_beg_PDB_ins_code
_struct_conf.end_auth_asym_id
_struct_conf.end_auth_seq_id
_struct_conf.pdbx_end_PDB_ins_code
_struct_conf.pdbx_PDB_helix_class
HELX_P H1 A 1 A 2 X 11 ? X 12 ? 1
HELX_P H2 A 3 A 3 X 12 A X 12 A 5
HELX_LH_PP_P H3 A 5 A 5 X 14 ? X 14 ? ?
TURN_TY1_P T1 A ? A 5 X ? ? X 14 ? ?
#
_struct_conf_type.id HELX_P
_struct_sheet_range.sheet_id AA
_struct_sheet_range.beg_label_asym_id A
_struct_sheet_range.beg_label_seq_id 4
_struct_sheet_range.end_label_asym_id A
_struct_sheet_range.end_label_seq_id 4
_struct_sheet_range.beg_auth_asym_id X
_struct_sheet_range.beg_auth_seq_id 13
_struct_sheet_range.pdbx_beg_PDB_ins_code ?
_struct_sheet_range.end_auth_asym_id X
_struct_sheet_range.end_auth_seq_id 13
_struct_sheet_range.pdbx_end_PDB_ins_code ?
#";
        let expected = Some(["H", "H", "G", "E", ""].map(String::from).to_vec());
        let author = ["auth_asym_id", "auth_seq_id", "pdbx_PDB_ins_code"];
        let label = ["label_asym_id", "label_seq_id"];
        let both: Vec<&str> = label.iter().chain(&author).copied().collect();
        for names in [&label[..], &author[..], &both[..]] {
            assert_eq!(structure_of(names, categories), expected, "{names:?}");
            assert_eq!(structure_of(names, ""), None, "{names:?}");
        }
    }

    #[test]
    fn conformation_types_map_to_dssp_letters() {
        for (kind, class, letter) in [
            ("HELX_P", "?", Some('H')),
            ("HELX_P", "3", Some('I')),
            ("HELX_RH_AL_P", "", Some('H')),
            ("HELX_RH_3T_P", "", Some('G')),
            ("HELX_RH_PI_P", "", Some('I')),
            ("STRN", "", Some('E')),
            ("TURN_TY1_P", "", Some('T')),
            ("HELX_LH_PP_P", "", None),
            ("HELX_RH_A_N", "", None),
            ("BEND", "", None),
        ] {
            assert_eq!(
                conformation(kind, class).map(SecondaryStructure::letter),
                letter,
                "{kind} {class}"
            );
        }
    }

    /// A built crystal is written as one and read back as the same 16-atom cell.
    #[cfg(feature = "builder")]
    #[test]
    fn a_built_supercell_reads_back_as_the_same_cell() {
        let salt = crate::builder::Lattice::rocksalt(5.64, "Na", "Cl").unwrap();
        let crystal = salt.crystal([2, 1, 1]).unwrap();
        let text = crate::io::writer::capture(|sink| crate::io::write_cif(sink, &crystal)).unwrap();
        assert!(text.contains("_atom_site_fract_x"), "{text}");
        let back = crate::io::read_cif(text.as_bytes()).unwrap();
        assert_eq!(back.get("atoms").unwrap().n_rows(), Some(16));
        assert_eq!(SpaceGroup::from_frame(&back).unwrap().order(), 1);
    }
}
