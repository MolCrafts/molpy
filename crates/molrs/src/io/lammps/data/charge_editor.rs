//! A charge-only edit of an existing LAMMPS data stream.

use super::{
    AtomColumns, F, Frame, HashMap, HashSet, I, Idx, TopologyTerm, TypeRef, insert_topology_block,
    invalid_data, keys, layout_for_atom_style, parse_atoms_style_hint, parse_f, parse_i,
    push_atom_line, tokenize,
};
use std::io::Result;

#[derive(PartialEq)]
enum Section {
    Title,
    Header,
    Atoms,
    Bonds,
    Other,
}

/// A line-oriented charge edit for `Atoms # full` and `Atoms # amoeba`.
///
/// Supply one finite charge per explicit positive atom ID. Every byte
/// outside the charge tokens is copied, including comments and line endings.
/// The editor retains atom columns and bond connectivity, never the input
/// text. A separate `Charges` section would override the edit and is refused.
/// Keep the output private until [`Self::finish`] succeeds.
///
/// ```
/// use molrs::io::lammps::LammpsChargeEditor;
/// let mut edit = LammpsChargeEditor::new([(7, -0.5)].into(), "full").unwrap();
/// for line in [b"sample\n".as_slice(), b"1 atoms\n", b"Atoms # full\n"] {
///     edit.rewrite(line).unwrap();
/// }
/// assert_eq!(edit.rewrite(b"7 1 2 0 1 2 3 # O\n").unwrap(), b"7 1 2 -0.5 1 2 3 # O\n");
/// let original = edit.finish().unwrap();
/// ```
pub struct LammpsChargeEditor {
    section: Section,
    style: String,
    pending: HashMap<I, F>,
    atoms: AtomColumns,
    bonds: Vec<TopologyTerm>,
    bond_ids: HashSet<I>,
    n_atoms: Option<usize>,
    n_bonds: Option<usize>,
    seen_atoms: bool,
    seen_bonds: bool,
    failed: bool,
}

impl LammpsChargeEditor {
    /// Start a single stream. The expected atom style must be explicitly
    /// declared on the `Atoms` header. Atom and bond types must be numeric.
    ///
    /// # Errors
    /// Rejects unsupported styles, empty maps, nonpositive IDs and nonfinite charges.
    pub fn new(charges: HashMap<I, F>, atom_style: &str) -> Result<Self> {
        if !matches!(atom_style, "full" | "amoeba") {
            return Err(invalid_data("expected full or amoeba atom style"));
        }
        if charges.is_empty() || charges.iter().any(|(&id, q)| id <= 0 || !q.is_finite()) {
            return Err(invalid_data(
                "expected a finite charge per positive atom ID",
            ));
        }
        Ok(Self {
            section: Section::Title,
            style: atom_style.to_owned(),
            atoms: AtomColumns::with_capacity(charges.len()),
            pending: charges,
            bonds: Vec::new(),
            bond_ids: HashSet::new(),
            n_atoms: None,
            n_bonds: None,
            seen_atoms: false,
            seen_bonds: false,
            failed: false,
        })
    }

    /// Consume one original line, including its terminator if present.
    ///
    /// # Errors
    /// Rejects malformed, duplicate and unexpected records. An error invalidates the stream.
    pub fn rewrite(&mut self, line: &[u8]) -> Result<Vec<u8>> {
        if self.failed {
            return Err(invalid_data("failed charge edit"));
        }
        self.failed = true;
        let edited = self.process(line)?;
        self.failed = false;
        Ok(edited)
    }

    fn process(&mut self, line: &[u8]) -> Result<Vec<u8>> {
        let content = line.strip_suffix(b"\n").unwrap_or(line);
        let content = content.strip_suffix(b"\r").unwrap_or(content);
        if content.contains(&b'\n') || content.contains(&b'\r') {
            return Err(invalid_data("supply one data line at a time"));
        }
        if self.section == Section::Title {
            self.section = Section::Header;
            return Ok(line.to_vec());
        }
        let raw = std::str::from_utf8(content.split(|&b| b == b'#').next().unwrap_or_default())
            .map_err(invalid_data)?;
        let fields = tokenize(raw);
        let Some(first) = fields.first() else {
            return Ok(line.to_vec());
        };
        if first.as_bytes()[0].is_ascii_alphabetic() {
            self.section = match fields.as_slice() {
                ["Atoms"] => {
                    let header = String::from_utf8_lossy(content);
                    if self.seen_atoms
                        || parse_atoms_style_hint(&header).as_deref() != Some(self.style.as_str())
                    {
                        return Err(invalid_data("duplicate Atoms or wrong atom style"));
                    }
                    self.seen_atoms = true;
                    Section::Atoms
                }
                ["Bonds"] => {
                    if self.seen_bonds {
                        return Err(invalid_data("duplicate Bonds section"));
                    }
                    self.seen_bonds = true;
                    Section::Bonds
                }
                ["Charges"] => {
                    return Err(invalid_data("Charges overrides the Atoms charge column"));
                }
                _ => Section::Other,
            };
            return Ok(line.to_vec());
        }
        match self.section {
            Section::Header => {
                if let [v, kind @ ("atoms" | "bonds")] = fields.as_slice() {
                    let count = v.parse::<usize>().map_err(invalid_data)?;
                    let target = if *kind == "atoms" {
                        &mut self.n_atoms
                    } else {
                        &mut self.n_bonds
                    };
                    if target.replace(count).is_some() {
                        return Err(invalid_data(format!("duplicate {kind} count")));
                    }
                }
            }
            Section::Atoms => {
                let layout = layout_for_atom_style(&self.style).expect("checked atom style");
                push_atom_line(&mut self.atoms, &fields, layout)?;
                let id = parse_i(fields[0])?;
                let q = self
                    .pending
                    .remove(&id)
                    .ok_or_else(|| invalid_data("unknown or duplicate atom ID"))?;
                if parse_i(fields[1])? < 0 || parse_i(fields[2])? <= 0 {
                    return Err(invalid_data("invalid molecule or atom type ID"));
                }
                for v in &fields[3..7] {
                    if !parse_f(v)?.is_finite() {
                        return Err(invalid_data("nonfinite atom charge or coordinate"));
                    }
                }
                let start = fields[3].as_ptr() as usize - raw.as_ptr() as usize;
                let mut result = line[..start].to_vec();
                result.extend(q.to_string().as_bytes());
                result.extend(&line[start + fields[3].len()..]);
                return Ok(result);
            }
            Section::Bonds => {
                let [id, kind, a, b] = fields.as_slice() else {
                    return Err(invalid_data("invalid bond row"));
                };
                let id = parse_i(id)?;
                let kind = parse_i(kind)?;
                let a = parse_i(a)?;
                let b = parse_i(b)?;
                if id <= 0 || kind <= 0 || a <= 0 || b <= 0 || a == b || !self.bond_ids.insert(id) {
                    return Err(invalid_data("invalid bond or duplicate bond ID"));
                }
                self.bonds.push(TopologyTerm {
                    type_ref: TypeRef::Id(kind),
                    members: [a, b, 0, 0, 0],
                    n_members: 2,
                });
            }
            Section::Title | Section::Other => {}
        }
        Ok(line.to_vec())
    }

    /// Seal the stream and return the original `atoms` and `bonds` blocks.
    /// Bond endpoints are zero-based atom rows in input order. Sections
    /// outside this projection are passed through without interpretation.
    ///
    /// # Errors
    /// Rejects incomplete streams, count mismatches and unknown bond endpoints.
    pub fn finish(self) -> Result<Frame> {
        if self.failed
            || !self.pending.is_empty()
            || self.n_atoms != Some(self.atoms.len())
            || self.n_bonds.unwrap_or(0) != self.bonds.len()
        {
            return Err(invalid_data("incomplete or inconsistent charge edit"));
        }
        let rows = self
            .atoms
            .id
            .iter()
            .enumerate()
            .map(|(i, &id)| (id, i as Idx))
            .collect();
        let mut frame = Frame::new();
        frame.insert("atoms", self.atoms.into_block(&HashMap::new())?);
        insert_topology_block(
            &mut frame,
            "bonds",
            "Bond",
            &self.bonds,
            &[keys::ATOMI, keys::ATOMJ],
            &rows,
            &HashMap::new(),
        )?;
        Ok(frame)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::FrameAccess;

    const DATA: &str = "two sites\r\n2 atoms\r\n1 bonds\r\n\r\nAtoms # full\r\n\r\n\
                         7 3 2\t+3.000E-1 0 1 0 0 1 -1 # keep +3.000E-1\r\n\
                         5 3 1  -0.3 1 2 3 0 0 0\r\n\r\nBonds\r\n\r\n\
                         1 2 7 5\r\n\r\nVelocities\r\n\r\n7 -0.3 0 0\r\n5 0 0 0";

    fn edit(text: &str) -> std::io::Result<(Vec<u8>, Frame)> {
        let charges = HashMap::from([(5, -0.25), (7, 0.25)]);
        let mut writer = LammpsChargeEditor::new(charges, "full")?;
        let mut edited = Vec::new();
        for line in text.split_inclusive('\n') {
            edited.extend(writer.rewrite(line.as_bytes())?);
        }
        Ok((edited, writer.finish()?))
    }

    #[test]
    fn edit_uses_ids_and_preserves_every_other_byte() {
        let (edited, source) = edit(DATA).unwrap();
        let expected = DATA
            .replacen("+3.000E-1", "0.25", 1)
            .replacen("-0.3", "-0.25", 1);
        assert_eq!(edited, expected.as_bytes());
        assert_eq!(
            source
                .column("atoms", keys::ID)
                .unwrap()
                .get::<Idx>()
                .unwrap()
                .as_slice()
                .unwrap(),
            &[7, 5]
        );
        assert_eq!(
            source
                .column("atoms", keys::CHARGE)
                .unwrap()
                .get::<F>()
                .unwrap()
                .as_slice()
                .unwrap(),
            &[0.3, -0.3]
        );
        assert_eq!(
            source
                .column("bonds", keys::ATOMI)
                .unwrap()
                .get::<Idx>()
                .unwrap()
                .as_slice()
                .unwrap(),
            &[0]
        );
        assert_eq!(
            source
                .column("bonds", keys::ATOMJ)
                .unwrap()
                .get::<Idx>()
                .unwrap()
                .as_slice()
                .unwrap(),
            &[1]
        );
    }

    #[test]
    fn rejects_invalid_rows_counts_references_and_overrides() {
        for (old, new) in [
            ("2 atoms", "1 atoms"),
            ("2 atoms", "2 atoms\n2 atoms"),
            ("2 atoms", ""),
            ("1 bonds", ""),
            ("1 bonds", "2 bonds"),
            ("1 bonds", "1 bonds\n1 bonds"),
            ("Atoms # full", "Atoms # charge"),
            ("Atoms # full", "Atoms"),
            ("7 3 2", "5 3 2"),
            ("7 3 2", "8 3 2"),
            ("7 3 2", "7 3 0"),
            ("+3.000E-1", "NaN"),
            ("1 2 3 0 0 0", "1 inf 3 0 0 0"),
            ("0 1 -1", "0 1 1.2"),
            ("1 2 7 5", "1 2 7 6"),
            ("1 2 7 5", "1 2 7"),
            ("Velocities", "Bonds"),
            ("Velocities", "Charges"),
            ("Velocities", "Atoms # full"),
            ("1 2 7 5", "1 2 7 5\n2 2 7 5"),
        ] {
            assert!(edit(&DATA.replacen(old, new, 1)).is_err(), "{old} -> {new}");
        }
        let repeated = DATA
            .replace("1 bonds", "2 bonds")
            .replace("1 2 7 5", "1 2 7 5\n1 2 5 7");
        assert!(edit(&repeated).is_err());
        for charges in [
            HashMap::new(),
            HashMap::from([(0, 1.0)]),
            HashMap::from([(1, F::NAN)]),
        ] {
            assert!(LammpsChargeEditor::new(charges, "full").is_err());
        }
        let mut broken = LammpsChargeEditor::new(HashMap::from([(1, 0.0)]), "full").unwrap();
        assert!(broken.rewrite(b"title\n1 atoms\n").is_err());
        assert!(broken.rewrite(b"title\n").is_err());
        assert!(broken.finish().is_err());
    }
}
