use std::collections::HashMap;
use std::io::Result;

use super::TinkerMultipole;
use crate::io::lammps::fields::{parse_f, parse_i, tokenize};
use crate::io::{Sink, Source, invalid_data};

#[derive(Debug)]
struct Entry {
    first_line: usize,
    moment: TinkerMultipole,
}

/// Edit a PRM file with a single local frame per Tinker type. Unedited
/// sections and comments pass through byte for byte, including line endings.
/// Other force-field sections are opaque.
#[derive(Debug)]
pub struct TinkerMultipoles {
    lines: Vec<String>,
    entries: Vec<Entry>,
    index: HashMap<i32, usize>,
}

impl TinkerMultipoles {
    /// Index the five-line multipoles, including tagged frame extensions.
    ///
    /// # Errors
    ///
    /// Refuses missing, malformed, duplicate or incomplete records.
    pub fn read<'a>(source: impl Into<Source<'a>>) -> Result<Self> {
        let source = source.into();
        let lines: Vec<_> = source
            .text()?
            .split_inclusive('\n')
            .map(String::from)
            .collect();
        let mut entries = Vec::new();
        let mut index = HashMap::new();
        for (i, line) in lines.iter().enumerate() {
            let tokens = tokenize(line);
            let Some(&keyword) = tokens.first() else {
                continue;
            };
            if keyword != "multipole" && !keyword.starts_with("multipole-") {
                continue;
            }
            if !(3..=6).contains(&tokens.len()) || lines.len() - i < 5 {
                return Err(invalid_data(format!(
                    "incomplete multipole at line {}",
                    i + 1
                )));
            }
            let type_id = parse_i(tokens[1])?;
            let last = tokens.len() - 1;
            let axes = tokens[2..last]
                .iter()
                .map(|s| parse_i(s))
                .collect::<Result<_>>()?;
            let charge = parse_f(tokens[last])?;
            let mut dipole_au = [0.; 3];
            let mut quadrupole_au = [[0.; 3]; 3];
            for (offset, width) in [3, 1, 2, 3].into_iter().enumerate() {
                let fields = tokenize(&lines[i + 1 + offset]);
                if fields.len() != width {
                    return Err(invalid_data(format!(
                        "expected {width} multipole values at line {}",
                        i + 2 + offset
                    )));
                }
                for (j, token) in fields.into_iter().enumerate() {
                    let v = parse_f(token)?;
                    if offset == 0 {
                        dipole_au[j] = v;
                    } else {
                        quadrupole_au[offset - 1][j] = v;
                        quadrupole_au[j][offset - 1] = v;
                    }
                }
            }
            let moment = TinkerMultipole {
                type_id,
                axes,
                keyword: keyword.to_owned(),
                charge,
                dipole_au,
                quadrupole_au,
            }
            .checked()?;
            if index.insert(type_id, entries.len()).is_some() {
                return Err(invalid_data(format!("duplicate multipole type {type_id}")));
            }
            entries.push(Entry {
                first_line: i,
                moment,
            });
        }
        if entries.is_empty() {
            return Err(invalid_data("no multipoles in PRM"));
        }
        Ok(Self {
            lines,
            entries,
            index,
        })
    }

    /// Type identifiers in file order.
    pub fn type_ids(&self) -> impl Iterator<Item = i32> + '_ {
        self.entries.iter().map(|e| e.moment.type_id())
    }

    /// Look up a record by its central type.
    pub fn get(&self, type_id: i32) -> Option<&TinkerMultipole> {
        self.index.get(&type_id).map(|&i| &self.entries[i].moment)
    }

    /// Replace the record for an existing type, retaining inline comments.
    ///
    /// # Errors
    ///
    /// Refuses a missing type.
    pub fn replace(&mut self, moment: TinkerMultipole) -> Result<()> {
        let &i = self
            .index
            .get(&moment.type_id())
            .ok_or_else(|| invalid_data("unknown multipole type"))?;
        let entry = &mut self.entries[i];
        for (offset, text) in moment.record().lines().enumerate() {
            replace_fields(&mut self.lines[entry.first_line + offset], text);
        }
        entry.moment = moment;
        Ok(())
    }

    /// Zero all moments above `rank`. Keep charges, local axes and all
    /// retained lower-rank lines exactly as supplied.
    ///
    /// # Errors
    ///
    /// Accepts ranks zero (charge), one (dipole) and two (quadrupole).
    pub fn truncate(&mut self, rank: u8) -> Result<()> {
        if rank > 2 {
            return Err(invalid_data("Tinker angular rank must be 0, 1 or 2"));
        }
        for entry in &mut self.entries {
            let i = entry.first_line;
            if rank == 0 {
                entry.moment.dipole_au = [0.; 3];
                replace_fields(&mut self.lines[i + 1], " 0 0 0");
            }
            if rank < 2 {
                entry.moment.quadrupole_au = [[0.; 3]; 3];
                for (j, values) in [" 0", " 0 0", " 0 0 0"].into_iter().enumerate() {
                    replace_fields(&mut self.lines[i + j + 2], values);
                }
            }
        }
        Ok(())
    }

    /// Write the edited file to a path or byte buffer.
    ///
    /// # Errors
    ///
    /// Reports an inaccessible or unwritable sink.
    pub fn write<'a>(&self, sink: impl Into<Sink<'a>>) -> Result<()> {
        sink.into().put(self.lines.concat().as_bytes())
    }
}

fn replace_fields(line: &mut String, values: &str) {
    let data = line.split('#').next().expect("first segment").trim_end();
    line.replace_range(..data.len(), values);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_retained_ranks_and_unrelated_bytes() {
        let src = "# untouched\r\nmultipole 7 -3 -3 -0.10 # header\r\n 0 0 1.00\r\n 1\r\n 2 3\r\n 4 5 6 # last\r\npolarize 7 0 0";
        let mut d = TinkerMultipoles::read(src.as_bytes()).unwrap();
        let a = d.get(7).unwrap();
        assert_eq!(a.axes(), &[-3, -3]);
        assert_eq!(a.dipole()[2], 0.529_177_210_67);
        assert_eq!(a.quadrupole()[0][2], 4. * 0.529_177_210_67_f64.powi(2));
        let mut raw = Vec::new();
        d.truncate(1).unwrap();
        d.write(&mut raw).unwrap();
        assert_eq!(
            raw,
            src.replace(" 1\r\n 2 3\r\n 4 5 6", " 0\r\n 0 0\r\n 0 0 0")
                .as_bytes()
        );
        assert_eq!(d.get(7).unwrap().quadrupole(), [[0.; 3]; 3]);
        d.truncate(0).unwrap();
        assert_eq!(d.get(7).unwrap().dipole(), [0.; 3]);
        assert!(d.truncate(3).is_err());
    }

    #[test]
    fn rejects_corrupt_and_ambiguous_blocks() {
        let record = "multipole 1 0\n 0 0 0\n 0\n 0 0\n 0 0 0\n";
        for s in [
            record.repeat(2),
            record.replace(" 0\n", " nan\n"),
            record.replace(" 0 0\n", " 0\n"),
            record[..20].to_string(),
            record.replace("1 0", "1 0 0"),
            "multipole 2 3 x".into(),
        ] {
            assert!(TinkerMultipoles::read(s.as_bytes()).is_err());
        }
    }
}
