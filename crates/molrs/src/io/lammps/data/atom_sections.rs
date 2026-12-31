//! Scalar atom columns owned by LAMMPS fixes.

use super::{F, FrameAccess, HashSet, I, Idx, SECTION_NAMES, SectionHeader, Write, invalid_data};
use crate::core::schema;
use std::collections::BTreeMap;
use std::io::Result;

#[derive(Default)]
pub(super) struct AtomSections(BTreeMap<String, Vec<String>>);

impl AtomSections {
    pub(super) fn insert(&mut self, name: &str, columns: &[&str]) -> Result<()> {
        if !name.starts_with(|c: char| c.is_ascii_alphabetic())
            || !name
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || " -_".contains(c))
            || SectionHeader::name_of(name) != name
            || name.ends_with(" Coeffs")
            || SECTION_NAMES.contains(&name)
            || self.0.contains_key(name)
            || columns.is_empty()
        {
            return Err(invalid_data(format!(
                "Invalid or duplicate custom atom section {name:?}"
            )));
        }
        let mut reserved: HashSet<&str> = self.0.values().flatten().map(String::as_str).collect();
        for &key in columns {
            if key.is_empty()
                || key.chars().any(|c| c.is_whitespace() || c.is_control())
                || schema::column(key).is_some()
                || !reserved.insert(key)
            {
                return Err(invalid_data(format!(
                    "Invalid or duplicate atom field {key:?} in {name}"
                )));
            }
        }
        self.0.insert(
            name.into(),
            columns.iter().map(|s| (*s).to_owned()).collect(),
        );
        Ok(())
    }

    pub(super) fn headers(&self) -> impl Iterator<Item = &String> {
        self.0.keys()
    }

    pub(super) fn columns(&self, name: &str) -> Option<&[String]> {
        self.0.get(name).map(Vec::as_slice)
    }

    pub(super) fn write<W: Write>(
        &self,
        writer: &mut W,
        frame: &impl FrameAccess,
        ids: &[Idx],
    ) -> Result<()> {
        if self.0.is_empty() {
            return Ok(());
        }
        let mut seen = HashSet::new();
        if ids
            .iter()
            .any(|&id| id == 0 || id > I::MAX as Idx || !seen.insert(id))
        {
            return Err(invalid_data(
                "Custom atom sections require unique positive atom IDs",
            ));
        }
        for (name, keys) in &self.0 {
            let names: Vec<_> = keys.iter().map(String::as_str).collect();
            crate::io::null_cells::refuse_null_cells(frame, "atoms", &names)?;
            let columns = keys
                .iter()
                .map(|key| {
                    frame
                        .column("atoms", key)
                        .and_then(|v| v.get::<F>())
                        .filter(|v| v.shape() == [ids.len()] && v.iter().all(|x| x.is_finite()))
                        .ok_or_else(|| {
                            invalid_data(format!("{name} needs one finite float per atom in {key}"))
                        })
                })
                .collect::<Result<Vec<_>>>()?;
            writeln!(writer, "\n{name}\n")?;
            for (row, id) in ids.iter().enumerate() {
                write!(writer, "{id}")?;
                for field in &columns {
                    // Use the round-trip representation even for very small values.
                    let value = field[[row]];
                    let text = value.to_string();
                    let scientific = format!("{value:e}");
                    let shortest = if text.len() <= scientific.len() {
                        text
                    } else {
                        scientific
                    };
                    write!(writer, " {shortest}")?;
                }
                writeln!(writer)?;
            }
        }
        Ok(())
    }
}
