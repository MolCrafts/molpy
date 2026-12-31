//! Explicit-distance sections for LAMMPS `pair_style table`.
//!
//! A table uses the active LAMMPS unit style. The forces are radial forces
//! (`-dU/dr`). `FPRIME` gives derivatives of those forces at the endpoints.
//! Grids may be nonuniform. The `R`, `RSQ` and `BITMAP` flags change how
//! LAMMPS interprets the distance column, so this reader refuses them.

use std::collections::HashMap;
use std::fmt;
use std::io::Result;

use super::fields::{number, parse_f, tokenize};
use crate::io::{Sink, Source, invalid_data};
use crate::op::F;

/// One named explicit-distance table. The row indices written to the file
/// start at one, but row indices in the API start at zero.
#[derive(Debug, Clone, PartialEq)]
pub struct LammpsPairTable {
    name: String,
    distances: Vec<F>,
    energies: Vec<F>,
    forces: Vec<F>,
    fprime: Option<(F, F)>,
}

impl LammpsPairTable {
    /// Build a curve from three columns without interpolating its samples.
    ///
    /// # Errors
    ///
    /// Requires a single-word name, at least two rows, finite values, and
    /// positive, strictly increasing distances.
    pub fn new(
        name: String,
        distances: Vec<F>,
        energies: Vec<F>,
        forces: Vec<F>,
        fprime: Option<(F, F)>,
    ) -> Result<Self> {
        if name.is_empty() || name.bytes().any(|b| !b.is_ascii_graphic() || b == b'#') {
            return Err(invalid_data("expected one pair table keyword"));
        }
        let n = distances.len();
        if n < 2 || n > i32::MAX as usize || n != energies.len() || n != forces.len() {
            return Err(invalid_data("inconsistent LAMMPS table column lengths"));
        }
        if distances
            .iter()
            .chain(&energies)
            .chain(&forces)
            .any(|v| !v.is_finite())
            || fprime.is_some_and(|(a, b)| !a.is_finite() || !b.is_finite())
        {
            return Err(invalid_data("non-finite pair table value"));
        }
        if distances[0] <= 0. || distances.windows(2).any(|p| p[0] >= p[1]) {
            return Err(invalid_data(
                "expected positive, strictly increasing distances",
            ));
        }
        Ok(Self {
            name,
            distances,
            energies,
            forces,
            fprime,
        })
    }

    /// LAMMPS section keyword.
    pub fn name(&self) -> &str {
        &self.name
    }
    /// Tabulated distances in increasing order.
    pub fn distances(&self) -> &[F] {
        &self.distances
    }
    /// Potential energies.
    pub fn energies(&self) -> &[F] {
        &self.energies
    }
    /// Radial forces.
    pub fn forces(&self) -> &[F] {
        &self.forces
    }
    /// Optional `dF/dr` at the inner and outer radii.
    pub fn fprime(&self) -> Option<(F, F)> {
        self.fprime
    }

    /// Zero-based interior rows whose force falls outside the two adjacent
    /// negative energy secants. An extremum can trigger this diagnostic even
    /// for an analytic force. No values are altered.
    pub fn inconsistent(&self) -> Vec<usize> {
        let secant = |i: usize| {
            -(self.energies[i + 1] - self.energies[i]) / (self.distances[i + 1] - self.distances[i])
        };
        let mut bad = Vec::new();
        let mut left = secant(0);
        for (i, &f) in self
            .forces
            .iter()
            .enumerate()
            .take(self.forces.len() - 1)
            .skip(1)
        {
            let right = secant(i);
            if !left.is_finite() || !right.is_finite() || f < left.min(right) || f > left.max(right)
            {
                bad.push(i);
            }
            left = right;
        }
        bad
    }

    fn parse(input: &mut &str) -> Result<Self> {
        let name = next_line(input)?.trim().to_owned();
        let fields = tokenize(next_line(input)?);
        let (count, fprime) = match fields.as_slice() {
            ["N", n] => (n, None),
            ["N", n, "FPRIME", left, right] => (n, Some((parse_f(left)?, parse_f(right)?))),
            _ => {
                return Err(invalid_data(
                    "expected N and optional FPRIME in explicit pair table",
                ));
            }
        };
        let n = count.parse::<usize>().map_err(invalid_data)?;
        if n < 2
            || n > i32::MAX as usize
            || n > input.len() / 8
            || !next_line(input)?.trim().is_empty()
        {
            return Err(invalid_data(
                "invalid row count or missing pair table separator",
            ));
        }
        // Do not reserve a declared count until rows actually arrive.
        let (mut r, mut e, mut f) = (Vec::new(), Vec::new(), Vec::new());
        for row in 1..=n {
            let fields = tokenize(next_line(input)?);
            let [id, x, u, y] = fields.as_slice() else {
                return Err(invalid_data(format!("expected four columns at row {row}")));
            };
            if id.parse::<usize>().map_err(invalid_data)? != row {
                return Err(invalid_data(format!("wrong pair table index at row {row}")));
            }
            r.push(parse_f(x)?);
            e.push(parse_f(u)?);
            f.push(parse_f(y)?);
        }
        Self::new(name, r, e, f, fprime)
    }
}

fn next_line<'a>(input: &mut &'a str) -> Result<&'a str> {
    let (line, rest) = input
        .split_once('\n')
        .ok_or_else(|| invalid_data("incomplete LAMMPS pair table line"))?;
    *input = rest;
    Ok(line)
}

impl fmt::Display for LammpsPairTable {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        let decimal = |v| number(v).expect("finite pair table value");
        write!(out, "\n{}\nN {}", self.name, self.distances.len())?;
        if let Some((a, b)) = self.fprime {
            let right = if b == 0. {
                format!("{b:?}")
            } else {
                decimal(b)
            };
            write!(out, " FPRIME {} {right}", decimal(a))?;
        }
        out.write_str("\n\n")?;
        for (i, (&r, (&u, &f))) in self
            .distances
            .iter()
            .zip(self.energies.iter().zip(&self.forces))
            .enumerate()
        {
            writeln!(
                out,
                "{} {} {} {}",
                i + 1,
                decimal(r),
                decimal(u),
                decimal(f)
            )?;
        }
        Ok(())
    }
}

/// A sectioned explicit-distance file. Untouched sections retain their
/// spelling, comments, whitespace and line endings.
#[derive(Debug)]
pub struct LammpsPairTables {
    header: String,
    entries: Vec<(LammpsPairTable, String)>,
    index: HashMap<String, usize>,
}

impl LammpsPairTables {
    /// Read a table file or a standalone section.
    ///
    /// # Errors
    ///
    /// Refuses duplicate labels, unsupported distance flags, missing rows,
    /// invalid indices and invalid columns.
    pub fn read<'a>(source: impl Into<Source<'a>>) -> Result<Self> {
        let source = source.into();
        let text = source.text()?;
        let mut rest = text.as_ref();
        while rest.trim_start_matches([' ', '\t']).starts_with('#') {
            next_line(&mut rest)?;
        }
        let header = text[..text.len() - rest.len()].to_owned();
        let mut entries = vec![];
        let mut index = HashMap::new();
        while !rest.is_empty() {
            let raw = rest;
            while rest.starts_with('\n') || rest.starts_with("\r\n") {
                next_line(&mut rest)?;
            }
            let curve = LammpsPairTable::parse(&mut rest)?;
            if index.insert(curve.name.clone(), entries.len()).is_some() {
                return Err(invalid_data(format!(
                    "duplicate table keyword {}",
                    curve.name
                )));
            }
            entries.push((curve, raw[..raw.len() - rest.len()].to_owned()));
        }
        if entries.is_empty() {
            return Err(invalid_data("missing pair tables"));
        }
        Ok(Self {
            header,
            entries,
            index,
        })
    }

    /// Leading comment lines, including the optional units declaration.
    pub fn header(&self) -> &str {
        &self.header
    }
    /// Section keywords in file order.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.entries.iter().map(|(t, _)| t.name())
    }
    /// The validated numeric columns of one section.
    pub fn get(&self, name: &str) -> Option<&LammpsPairTable> {
        self.index.get(name).map(|&k| &self.entries[k].0)
    }
    /// Exact text of a section, including the separator before it.
    pub fn section(&self, name: &str) -> Option<&str> {
        self.index.get(name).map(|&k| self.entries[k].1.as_str())
    }
    /// Replace an existing section by keyword.
    ///
    /// # Errors
    ///
    /// Refuses an unknown section.
    pub fn replace(&mut self, curve: LammpsPairTable) -> Result<()> {
        let &i = self
            .index
            .get(curve.name())
            .ok_or_else(|| invalid_data("missing pair table section"))?;
        let text = curve.to_string();
        self.entries[i] = (curve, text);
        Ok(())
    }
    /// Write all sections in input order.
    ///
    /// # Errors
    ///
    /// Reports a failed write.
    pub fn write<'a>(&self, sink: impl Into<Sink<'a>>) -> Result<()> {
        let mut text = self.header.clone();
        for (_, raw) in &self.entries {
            text.push_str(raw);
        }
        sink.into().put(text.as_bytes())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const RECORD: &str = "\nC1\nN 3 FPRIME -2 0.0\n\n1 0.5 2.25 3\n2 1 1 2\n3 2 0 0\n";

    #[test]
    fn explicit_nonuniform_mesh_retains_endpoint_slopes() {
        let d = LammpsPairTables::read(RECORD.as_bytes()).unwrap();
        let table = d.get("C1").unwrap();
        assert!(table.inconsistent().is_empty());
        assert_eq!(table.fprime(), Some((-2., 0.)));
        assert_eq!(table.distances(), &[0.5, 1., 2.]);
        assert_eq!(table.to_string(), RECORD);
    }

    #[test]
    fn preserves_adjacent_sections_and_detects_bad_force() {
        let header = "# UNITS: real  COMMENT: demo\n";
        let b = RECORD
            .replace("C1", "X")
            .replace("1 1 2\n", "1 1 -2\n")
            .replace('\n', "\r\n");
        let text = format!("{header}{RECORD}{b}");
        let mut d = LammpsPairTables::read(text.as_bytes()).unwrap();
        assert_eq!(d.header(), header);
        assert_eq!(d.section("X"), Some(b.as_str()));
        assert_eq!(d.get("X").unwrap().inconsistent(), vec![1]);
        let mut out = Vec::new();
        d.write(&mut out).unwrap();
        assert_eq!(out, text.as_bytes());
        let mut fixed = d.get("C1").unwrap().clone();
        fixed.name = "X".into();
        d.replace(fixed).unwrap();
        assert_eq!(d.section("C1"), Some(RECORD));
        assert!(d.get("X").unwrap().inconsistent().is_empty());
    }

    #[test]
    fn rejects_bad_knots_and_unsupported_grid_flags() {
        for s in [
            RECORD.repeat(2),
            RECORD.replace("FPRIME", "RSQ"),
            RECORD.replace("0.5", "0"),
            RECORD.replace("0.5", "1"),
            RECORD.replace("0.5", "NaN"),
            RECORD.replace("3 2", "1 2"),
            RECORD.replace("N 3", "N 99999999999999"),
            RECORD[..RECORD.len() - 2].to_owned(),
        ] {
            assert!(LammpsPairTables::read(s.as_bytes()).is_err());
        }
    }
}
