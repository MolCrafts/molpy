//! Molecular V3000 CTAB. The external identifiers need not be row numbers.

use super::{AtomProperties, SdfAtom, SdfBond, invalid_data, unsigned};
use crate::op::{F, Idx};
use std::collections::{HashMap, HashSet};
use std::io::{BufRead, Result};

fn line(reader: &mut impl BufRead) -> Result<String> {
    let mut data = String::new();
    loop {
        let mut text = String::new();
        if reader.read_line(&mut text)? == 0 {
            return Err(invalid_data("unexpected end of V3000 CTAB"));
        }
        let text = text
            .trim_end()
            .strip_prefix("M  V30 ")
            .ok_or_else(|| invalid_data("expected M  V30 line"))?;
        if let Some(part) = text.strip_suffix('-') {
            data.push_str(part);
        } else {
            data.push_str(text);
            return Ok(data);
        }
    }
}

fn expect(reader: &mut impl BufRead, value: &str) -> Result<()> {
    let token = line(reader)?;
    if token != value {
        return Err(invalid_data(format!(
            "expected V3000 {value}, found {token}"
        )));
    }
    Ok(())
}

fn identifier(raw: &str) -> Result<Idx> {
    let value = raw.parse::<Idx>().map_err(invalid_data)?;
    if value == 0 {
        return Err(invalid_data("V3000 identifiers must be positive"));
    }
    Ok(value)
}

fn property(raw: &str) -> Result<(&str, i32)> {
    let (name, value) = raw
        .split_once('=')
        .ok_or_else(|| invalid_data("invalid V3000 property"))?;
    Ok((name, value.parse().map_err(invalid_data)?))
}

fn atom(fields: &[&str]) -> Result<SdfAtom> {
    let mut properties = AtomProperties {
        map: unsigned(
            fields[5].parse().map_err(invalid_data)?,
            i32::MAX,
            "atom map",
        )?,
        ..Default::default()
    };
    let mut names = HashSet::new();
    for item in &fields[6..] {
        let (key, v) = property(item)?;
        if !names.insert(key) {
            return Err(invalid_data("duplicate V3000 atom property"));
        }
        match key {
            "CHG" if (-15..=15).contains(&v) => properties.charge = i64::from(v),
            "MASS" if v > 0 => properties.isotope = unsigned(v, 999, "isotope")?,
            "RAD" if (1..=3).contains(&v) => properties.radical = v as Idx,
            "CFG" => properties.parity = unsigned(v, 3, "atom CFG")?,
            "VAL" => {
                properties.valence = if v == -1 {
                    15
                } else {
                    unsigned(v, 14, "valence")?
                }
            }
            _ => {
                return Err(invalid_data(format!(
                    "unsupported V3000 atom property {item}"
                )));
            }
        }
    }
    let xyz = |k: usize| fields[k].parse::<F>().map_err(invalid_data);
    Ok(SdfAtom {
        element: fields[1].to_string(),
        x: xyz(2)?,
        y: xyz(3)?,
        z: xyz(4)?,
        properties,
    })
}

pub(super) fn read(reader: &mut impl BufRead) -> Result<(Vec<SdfAtom>, Vec<SdfBond>)> {
    expect(reader, "BEGIN CTAB")?;
    let counts = line(reader)?;
    let words = counts.split_ascii_whitespace().collect::<Vec<_>>();
    let ["COUNTS", atoms, bonds, "0", "0", "0" | "1"] = words.as_slice() else {
        return Err(invalid_data(
            "expected molecular V3000 COUNTS without groups or constraints",
        ));
    };
    let n = atoms.parse::<usize>().map_err(invalid_data)?;
    let m = bonds.parse::<usize>().map_err(invalid_data)?;
    if n == 0 {
        return Err(invalid_data("SDF record has zero atoms"));
    }
    // Grow only as input is actually read. File counts are untrusted.
    let mut atoms = Vec::new();
    let mut ids = HashMap::new();
    expect(reader, "BEGIN ATOM")?;
    for _ in 0..n {
        let raw = line(reader)?;
        let fields = raw.split_ascii_whitespace().collect::<Vec<_>>();
        if fields.len() < 6 {
            return Err(invalid_data("short V3000 atom line"));
        }
        let id = identifier(fields[0])?;
        if ids.insert(id, atoms.len() as Idx + 1).is_some() {
            return Err(invalid_data("duplicate V3000 atom id"));
        }
        atoms.push(atom(&fields)?);
    }
    expect(reader, "END ATOM")?;
    let mut bonds = Vec::new();
    let mut seen = HashSet::new();
    let mut token = line(reader)?;
    if m > 0 || token == "BEGIN BOND" {
        if token != "BEGIN BOND" {
            return Err(invalid_data("expected V3000 BEGIN BOND"));
        }
        for _ in 0..m {
            let raw = line(reader)?;
            let fields = raw.split_ascii_whitespace().collect::<Vec<_>>();
            let [id, kind, begin, end, options @ ..] = fields.as_slice() else {
                return Err(invalid_data("short V3000 bond line"));
            };
            if !seen.insert(identifier(id)?) {
                return Err(invalid_data("duplicate V3000 bond id"));
            }
            let order = kind.parse().map_err(invalid_data)?;
            let stereo = match options {
                [] | ["CFG=0"] => 0,
                ["CFG=1"] => 1,
                ["CFG=2"] if order == 2 => 3,
                ["CFG=2"] => 4,
                ["CFG=3"] => 6,
                _ => return Err(invalid_data("unsupported V3000 bond properties")),
            };
            let row = |s| {
                ids.get(&identifier(s)?)
                    .copied()
                    .ok_or_else(|| invalid_data("unknown V3000 atom identifier"))
            };
            bonds.push(SdfBond {
                i: row(begin)?,
                j: row(end)?,
                order,
                stereo,
            });
        }
        expect(reader, "END BOND")?;
        token = line(reader)?;
    }
    if token != "END CTAB" {
        return Err(invalid_data(format!(
            "expected V3000 END CTAB, found {token}"
        )));
    }
    Ok((atoms, bonds))
}
