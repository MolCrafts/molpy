//! Single-record V2000 CTAB writer.

use crate::core::{Element, FrameAccess};
use crate::io::null_cells::refuse_null_cells;
use crate::io::{Sink, invalid_data};
use crate::op::{F, Idx};
use std::collections::HashSet;
use std::io::{Result, Write};

/// Write one molecular SDF record in V2000 (at most 999 atoms and bonds).
///
/// Coordinates are Å, rounded to the format's four fractional places.
/// Elements come from atomic numbers or the element column. Bonds need
/// zero-based endpoints and a bond class (1–4). A localized aromatic
/// bond is written in its stated Kekulé phase. Formal charges, isotopes
/// and radical codes are emitted as property lists. The title comes
/// from frame metadata. Geometry is preserved, with no projection of
/// SMILES chirality onto 2D wedges.
///
/// # Errors
///
/// A missing or malformed table, out-of-range value, a null required
/// field, an unsupported bond class, or a write error.
pub fn write_sdf<'a>(sink: impl Into<Sink<'a>>, frame: &impl FrameAccess) -> Result<()> {
    crate::io::writer::check_write_frame(frame)?;
    refuse_null_cells(
        frame,
        "atoms",
        &[
            "x",
            "y",
            "z",
            "element",
            "atomic_number",
            "formal_charge",
            "isotope",
            "atom_map",
            "sdf_radical",
            "sdf_parity",
            "sdf_valence",
        ],
    )?;
    refuse_null_cells(
        frame,
        "bonds",
        &["atomi", "atomj", "bond_type", "bond_number", "sdf_stereo"],
    )?;
    let n = frame
        .visit_block("atoms", |b| b.n_rows().unwrap_or(0))
        .unwrap_or(0);
    let m = frame
        .visit_block("bonds", |b| b.n_rows().unwrap_or(0))
        .unwrap_or(0);
    if !(1..=999).contains(&n) || m > 999 {
        return Err(invalid_data(
            "V2000 requires 1–999 atoms and at most 999 bonds",
        ));
    }
    let title = frame
        .meta_ref()
        .get("title")
        .and_then(|v| v.as_str())
        .unwrap_or("MolPy");
    if title.contains(['\r', '\n']) || title.trim_end() == "$$$$" {
        return Err(invalid_data("invalid SDF title"));
    }
    let dimension = frame
        .meta_ref()
        .get("sdf_dimension")
        .and_then(|v| v.as_str())
        .unwrap_or("3D");
    if !matches!(dimension, "2D" | "3D") {
        return Err(invalid_data("SDF dimension must be 2D or 3D"));
    }
    // Validate and encode before opening a path, so a bad field cannot
    // leave a plausible-looking, incomplete CTAB at the destination.
    let mut out = Vec::new();
    writeln!(out, "{title}\n  MolPy             {dimension}\n")?;
    writeln!(out, "{n:3}{m:3}  0  0  0  0            999 V2000")?;
    let positions = |k| {
        frame
            .column("atoms", k)
            .and_then(|c| c.get::<F>())
            .ok_or_else(|| invalid_data(format!("SDF requires atoms.{k}")))
    };
    let (x, y, z) = (positions("x")?, positions("y")?, positions("z")?);
    let number = frame
        .column("atoms", "atomic_number")
        .and_then(|c| c.get::<Idx>());
    let symbols = frame
        .column("atoms", "element")
        .and_then(|c| c.get::<String>());
    let uint = |block, name| frame.column(block, name).and_then(|c| c.get::<Idx>());
    let maps = uint("atoms", "atom_map");
    let isotopes = uint("atoms", "isotope");
    let charge = frame
        .column("atoms", "formal_charge")
        .and_then(|c| c.get::<i64>());
    let codes = |block, name, len| -> Result<Vec<i32>> {
        let Some(column) = frame.column(block, name) else {
            return Ok(vec![0; len]);
        };
        let values = column
            .get::<i32>()
            .ok_or_else(|| invalid_data(format!("{block}.{name} requires i32")))?;
        if values.shape() != [len] {
            return Err(invalid_data(format!("invalid {block}.{name} shape")));
        }
        Ok(values.iter().copied().collect())
    };
    let radicals = codes("atoms", "sdf_radical", n)?;
    let parities = codes("atoms", "sdf_parity", n)?;
    let valences = codes("atoms", "sdf_valence", n)?;
    let mut charges = Vec::new();
    let mut masses = Vec::new();
    let mut spins = Vec::new();
    for i in 0..n {
        let symbol = if let Some(nums) = &number {
            u8::try_from(nums[[i]])
                .ok()
                .and_then(Element::by_number)
                .map(Element::symbol)
        } else {
            symbols
                .as_ref()
                .and_then(|v| Element::by_symbol(&v[[i]]))
                .map(Element::symbol)
        }
        .ok_or_else(|| invalid_data(format!("missing or invalid element on SDF atom {}", i + 1)))?;
        if let Some(names) = &symbols
            && Element::by_symbol(&names[[i]]).map(Element::symbol) != Some(symbol)
        {
            return Err(invalid_data("inconsistent element and atomic number"));
        }
        let q = charge.as_ref().map_or(0, |a| a[[i]]);
        let map = maps.as_ref().map_or(0, |a| a[[i]]);
        let isotope = isotopes.as_ref().map_or(0, |a| a[[i]]);
        let (radical, parity, valence) = (radicals[i], parities[i], valences[i]);
        if !(-15..=15).contains(&q)
            || map > 999
            || isotope > 999
            || !(0..=3).contains(&radical)
            || !(0..=3).contains(&parity)
            || !(0..=15).contains(&valence)
        {
            return Err(invalid_data("unrepresentable V2000 atom property"));
        }
        if q != 0 {
            charges.push((i + 1, q));
        }
        if isotope != 0 {
            masses.push((i + 1, isotope as i64));
        }
        if radical != 0 {
            spins.push((i + 1, i64::from(radical)));
        }
        if dimension == "2D" && z[[i]] != 0. {
            return Err(invalid_data("non-planar coordinates in 2D SDF"));
        }
        for value in [x[[i]], y[[i]], z[[i]]] {
            let encoded = format!("{value:10.4}");
            if !value.is_finite() || encoded.len() != 10 {
                return Err(invalid_data("coordinate cannot fit V2000 field"));
            }
            write!(out, "{encoded}")?;
        }
        writeln!(
            out,
            " {symbol:<3} 0  0{parity:3}  0  0{valence:3}  0  0  0{map:3}  0  0"
        )?;
    }
    let endpoints =
        |name| uint("bonds", name).ok_or_else(|| invalid_data(format!("missing bonds.{name}")));
    if m > 0 {
        let (a, b, kind) = (
            endpoints("atomi")?,
            endpoints("atomj")?,
            endpoints("bond_type")?,
        );
        let localized = uint("bonds", "bond_number");
        let stereo = codes("bonds", "sdf_stereo", m)?;
        let mut seen = HashSet::new();
        for k in 0..m {
            let (i, j) = (a[[k]], b[[k]]);
            let class = kind[[k]];
            let order = localized.as_ref().map_or(0, |v| v[[k]]);
            let drawing = match (class, order) {
                (4, 1 | 2) => order,
                (1..=4, 0) => class,
                (1..=3, v) if v == class => class,
                _ => return Err(invalid_data("invalid V2000 bond class or order")),
            };
            if i >= n as Idx
                || j >= n as Idx
                || i == j
                || !seen.insert((i.min(j), i.max(j)))
                || !matches!(stereo[k], 0 | 1 | 3 | 4 | 6)
            {
                return Err(invalid_data("invalid V2000 bond reference or stereo code"));
            }
            writeln!(
                out,
                "{:3}{:3}{drawing:3}{:3}  0  0  0",
                i + 1,
                j + 1,
                stereo[k]
            )?;
        }
    }
    for (name, entries) in [("CHG", charges), ("ISO", masses), ("RAD", spins)] {
        for chunk in entries.chunks(8) {
            write!(out, "M  {name}{:3}", chunk.len())?;
            for (i, value) in chunk {
                write!(out, "{i:4}{value:4}")?;
            }
            writeln!(out)?;
        }
    }
    writeln!(out, "M  END\n$$$$")?;
    sink.into().put_with(|w| w.write_all(&out))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::read_sdf;

    const EXAMPLE: &str = "ion\n                    3D\n\n  2  1  0  0  0  0            999 V2000\n    0.0000    0.0000    0.1234 O   0  0  0  0  0  0  0  0  0  2  0  0\n    0.0000    0.0000   -0.9765 H   0  0  0  0  0  0  0  0  0  1  0  0\n  1  2  1\nM  ISO  1   2   2\nM  CHG  1   1  -1\nM  END\n";
    #[test]
    fn fixed_columns_and_properties_survive_an_ion_round_trip() {
        let f = read_sdf(EXAMPLE.as_bytes()).unwrap();
        let mut bytes = Vec::new();
        write_sdf(&mut bytes, &f).unwrap();
        let text = std::str::from_utf8(&bytes).unwrap();
        assert!(text.starts_with("ion\n"));
        assert_eq!(&text.lines().nth(4).unwrap()[60..63], "  2");
        assert!(text.ends_with("M  CHG  1   1  -1\nM  ISO  1   2   2\nM  END\n$$$$\n"));
        let g = read_sdf(bytes.as_slice()).unwrap();
        assert_eq!(
            g.column("atoms", "formal_charge")
                .unwrap()
                .get::<i64>()
                .unwrap()[[0]],
            -1
        );
        assert_eq!(
            g.column("atoms", "isotope").unwrap().get::<Idx>().unwrap()[[1]],
            2
        );
        assert_eq!(
            g.column("atoms", "z").unwrap().get::<F>().unwrap()[[1]],
            -0.9765
        );
    }

    #[test]
    fn invalid_titles_and_missing_coordinates_do_not_write_partial_records() {
        let mut frame = read_sdf(EXAMPLE.as_bytes()).unwrap();
        let mut bytes = Vec::new();
        frame.meta.insert("title", "one\ntwo");
        assert!(write_sdf(&mut bytes, &frame).is_err());
        assert!(write_sdf(&mut bytes, &crate::core::Frame::new()).is_err());
        assert!(bytes.is_empty());
    }
}
