//! A frame's periodic impropers, priced over the atoms in the order its rows
//! list them.
//!
//! OpenMM matches an `<Improper>` by atom type and orders outer atoms of one
//! type, or of one element, by its own rule, so a force-field row alone can
//! price another dihedral than the frame's. Where every atom of the frame has
//! its own type, a typed row under `ordering="amber"` (the centre third) or
//! `ordering="charmm"` (the centre first) leaves OpenMM no choice. Otherwise,
//! and for a row whose atoms are no star about one centre or that repeats
//! another's, a `<Script>` (`impropers.py`) adds each torsion on the frame's
//! own atoms; it refuses a topology that is not the frame's.
use std::collections::{HashMap, HashSet};
use std::ops::Range;

use super::{KCAL_TO_KJ, OpenmmXmlWriter, esc, need};
use crate::ff::forcefield::ForceField;
use crate::io::writer::ForceFieldWriteError;
use molrs::core::Frame;

#[derive(Default)]
pub(super) struct BoundImpropers {
    /// `<Improper>` rows of `<PeriodicTorsionForce ordering="amber">`.
    pub(super) amber: String,
    /// `<Improper>` rows of `<PeriodicTorsionForce ordering="charmm">`.
    pub(super) charmm: String,
    /// The script stating every torsion by its atoms, instead of the rows.
    pub(super) script: Option<String>,
}

impl BoundImpropers {
    /// The periodic impropers of `frame`, or `None` when the force field has
    /// no such style or the frame states no typed impropers: then the force
    /// field's rows are written for OpenMM to match.
    pub(super) fn of(
        writer: &OpenmmXmlWriter,
        ff: &ForceField,
        frame: &Frame,
        types: &[&str],
        bonds: &[(usize, usize)],
        residues: &[Range<usize>],
    ) -> Result<Option<Self>, ForceFieldWriteError> {
        let Some(style) = ff.get_style("improper", "periodic") else {
            return Ok(None);
        };
        let Some(block) = frame.get("impropers") else {
            return Ok(None);
        };
        let Some(names) = block.get("type").and_then(|c| c.get::<String>()) else {
            return Ok(None);
        };
        let columns = ["atomi", "atomj", "atomk", "atoml"].map(|key| {
            block
                .get(key)
                .and_then(|c| c.get::<u64>())
                .ok_or_else(|| format!("impropers has no index column {key}"))
        });
        let [i, j, k, l] = columns;
        let columns = [i?, j?, k?, l?];
        if columns.iter().any(|c| c.len() != names.len()) {
            return Err("improper labels and endpoints have different lengths".into());
        }
        let definitions: HashMap<_, _> = style
            .defs()
            .types()
            .iter()
            .map(|t| (t.name.as_str(), &t.params))
            .collect();
        let other: HashSet<_> = ff
            .get_styles("improper")
            .into_iter()
            .filter(|s| s.name() != "periodic")
            .flat_map(|s| s.defs().types().iter().map(|t| t.name.as_str()))
            .collect();
        let mut unique_types = HashSet::new();
        let mut explicit = !types.iter().all(|ty| unique_types.insert(ty));
        let edges: HashSet<_> = bonds.iter().copied().collect();
        let mut seen = HashSet::new();
        let mut output = Self::default();
        let mut terms = Vec::new();
        for (row, label) in names.iter().enumerate() {
            let Some(params) = definitions.get(label.as_str()) else {
                if other.contains(label.as_str()) {
                    continue;
                }
                return Err(format!("improper {row} references undefined type '{label}'").into());
            };
            if other.contains(label.as_str()) {
                return Err(format!("improper {row} has ambiguous type '{label}'").into());
            }
            let ids = columns.each_ref().map(|c| c[row] as usize);
            if ids.iter().any(|&i| i >= types.len())
                || ids.iter().copied().collect::<HashSet<_>>().len() != 4
            {
                return Err(format!("improper {row} has invalid atom references {ids:?}").into());
            }
            let amplitude = need(params, "k", label)?;
            let period = need(params, "periodicity", label)?;
            let phase = params.get("phase").and_then(|v| v.as_num()).unwrap_or(0.0);
            if period.fract() != 0.0
                || !(1.0..=f64::from(i32::MAX)).contains(&period)
                || !phase.is_finite()
                || !amplitude.is_finite()
            {
                return Err(format!("invalid periodic improper coefficients for '{label}'").into());
            }
            terms.push((
                ids,
                period as i32,
                writer.fmt_f(phase.to_radians()),
                writer.fmt_f(amplitude * KCAL_TO_KJ.get()),
            ));
            let mut key = ids;
            key.sort_unstable();
            let centers: Vec<_> = ids
                .iter()
                .enumerate()
                .filter_map(|(pos, &a)| {
                    ids.iter()
                        .copied()
                        .all(|b| a == b || edges.contains(&(a.min(b), a.max(b))))
                        .then_some(pos)
                })
                .collect();
            if centers.len() != 1 || !seen.insert(key) {
                explicit = true;
            }
            if explicit {
                continue;
            }
            let [a, b, c, d] = ids;
            // Full reversal leaves the signed dihedral unchanged. In OpenMM's
            // AMBER ordering the central atom is argument three of the evaluated
            // dihedral; CHARMM ordering leaves a non-wildcard tuple as written.
            let (section, order) = match centers[0] {
                0 => (&mut output.charmm, [a, b, c, d]),
                1 => (&mut output.amber, [b, d, c, a]),
                2 => (&mut output.amber, [c, a, b, d]),
                3 => (&mut output.charmm, [d, c, b, a]),
                _ => unreachable!(),
            };
            let attrs: String = order
                .iter()
                .enumerate()
                .map(|(i, &a)| format!(" type{}=\"{}\"", i + 1, esc(types[a])))
                .collect();
            section.push_str(&format!(
                "    <Improper{attrs}{}/>\n",
                writer.periodic_term(1, amplitude, period, phase)
            ));
        }
        if explicit && !terms.is_empty() {
            // A shared class can match multiple outer-atom permutations. Bind
            // each source atom through its matched template slot in createSystem.
            let sites: Vec<_> = residues
                .iter()
                .enumerate()
                .flat_map(|(r, range)| {
                    range
                        .clone()
                        .enumerate()
                        .map(move |(slot, a)| (r, slot, types[a]))
                })
                .collect();
            output = Self {
                script: Some(format!(
                    "{}\n_add_bound_impropers(sys, data, {}, {}, {})\n",
                    include_str!("impropers.py"),
                    serde_json::to_string(&sites).expect("template sites serialize"),
                    serde_json::to_string(bonds).expect("bond indices serialize"),
                    serde_json::to_string(&terms).expect("torsion parameters serialize")
                )),
                ..Self::default()
            };
        }
        Ok(Some(output))
    }
}

#[cfg(test)]
mod tests {
    use crate::ff::forcefield::ForceField;
    use crate::ff::ir::{Params, SpecialBonds};
    use crate::io::openmm_xml::OpenmmXmlWriter;
    use molrs::core::{Block, Frame};
    use molrs::op::Idx;
    use ndarray::Array1;

    /// Atom 0 bonded to 1, 2 and 3, and one improper of type `term` over
    /// each of `rows`.
    fn star(types: [&str; 4], rows: &[[usize; 4]]) -> (ForceField, Frame) {
        let mut ff = ForceField::new("star");
        ff.set_special_bonds(SpecialBonds::EXCLUDE_12_13);
        let atoms = ff.def_style("atom", "full", Params::new()).unwrap();
        for (i, name) in types.iter().enumerate() {
            if !types[..i].contains(name) {
                let row = Params::from_iter([("mass", 12.0), ("charge", 0.0)]);
                atoms.def_type(name, &[], row).unwrap();
            }
        }
        ff.def_style("improper", "periodic", Params::new())
            .unwrap()
            .def_type(
                "term",
                &rows[0].map(|i| types[i]),
                Params::from_iter([("k", 1.5), ("periodicity", 2.0), ("phase", 180.0)]),
            )
            .unwrap();
        let strings = |v: Vec<&str>| Array1::from_iter(v.into_iter().map(str::to_owned)).into_dyn();
        let indices = |v: Vec<usize>| Array1::from_iter(v.into_iter().map(|i| i as Idx)).into_dyn();
        let mut atoms = Block::new();
        atoms.insert("type", strings(types.to_vec()), None).unwrap();
        atoms
            .insert("element", strings(vec!["C"; 4]), None)
            .unwrap();
        let mut bonds = Block::new();
        bonds.insert("atomi", indices(vec![0; 3]), None).unwrap();
        bonds.insert("atomj", indices(vec![1, 2, 3]), None).unwrap();
        let mut impropers = Block::new();
        for (k, key) in ["atomi", "atomj", "atomk", "atoml"].into_iter().enumerate() {
            let ends = rows.iter().map(|row| row[k]).collect();
            impropers.insert(key, indices(ends), None).unwrap();
        }
        impropers
            .insert("type", strings(vec!["term"; rows.len()]), None)
            .unwrap();
        let mut frame = Frame::new();
        frame.insert("atoms", atoms);
        frame.insert("bonds", bonds);
        frame.insert("impropers", impropers);
        (ff, frame)
    }

    fn written(types: [&str; 4], rows: &[[usize; 4]]) -> Result<String, String> {
        let (ff, frame) = star(types, rows);
        crate::io::writer::capture(|sink| OpenmmXmlWriter::new().write_system(sink, &ff, &frame))
            .map_err(Into::into)
    }

    /// The atom types of the dihedral OpenMM prices for the document's one
    /// `<Improper>`, whose four types all differ.
    fn priced(xml: &str) -> [String; 4] {
        let doc = roxmltree::Document::parse(xml).unwrap();
        let rows: Vec<_> = doc
            .descendants()
            .filter(|n| n.has_tag_name("Improper"))
            .collect();
        assert_eq!(rows.len(), 1, "{xml}");
        let order = match rows[0].parent().unwrap().attribute("ordering") {
            Some("amber") => [2, 3, 1, 4],
            Some("charmm") => [1, 2, 3, 4],
            other => panic!("ordering {other:?}: {xml}"),
        };
        order.map(|n| {
            let key = format!("type{n}");
            rows[0].attribute(key.as_str()).unwrap().to_owned()
        })
    }

    #[test]
    fn a_periodic_improper_keeps_the_frame_order_wherever_its_centre_is() {
        let types = ["N", "CA", "O", "CB"];
        for ids in [[0, 1, 2, 3], [1, 0, 2, 3], [2, 1, 0, 3], [3, 1, 2, 0]] {
            let xml = written(types, &[ids]).unwrap();
            assert!(!xml.contains("<Script>"), "{xml}");
            let got = priced(&xml);
            let mut reversed = got.clone();
            reversed.reverse();
            // A dihedral is the same read from either end.
            let want = ids.map(|i| types[i]);
            assert!(got == want || reversed == want, "{ids:?}: {got:?}");
        }
    }

    /// Two outer atoms of one type, or a repeated row: the torsions are
    /// stated by atom, one per row.
    #[test]
    fn what_openmm_would_order_itself_is_stated_by_atom() {
        let term = "2,\"3.141592653589793\",\"6.276\"";
        for (types, rows) in [
            (["N", "CA", "O", "CA"], vec![[1, 2, 0, 3]]),
            (["N", "CA", "O", "CA"], vec![[3, 2, 0, 1]]),
            (["N", "CA", "O", "CB"], vec![[1, 2, 0, 3], [1, 2, 0, 3]]),
        ] {
            let xml = written(types, &rows).unwrap();
            assert!(!xml.contains("<Improper"), "{xml}");
            let doc = roxmltree::Document::parse(&xml).unwrap();
            let script = doc
                .descendants()
                .find(|n| n.has_tag_name("Script"))
                .and_then(|n| n.text())
                .unwrap();
            let terms: Vec<String> = rows
                .iter()
                .map(|[i, j, k, l]| format!("[[{i},{j},{k},{l}],{term}]"))
                .collect();
            assert!(
                script.contains(&format!(", [{}])", terms.join(","))),
                "{script}"
            );
        }
    }

    #[test]
    fn a_row_that_is_no_improper_of_the_force_field_is_refused() {
        let types = ["N", "CA", "O", "CB"];
        let err = written(types, &[[0, 1, 1, 2]]).unwrap_err();
        assert!(err.contains("invalid atom references"), "{err}");
        let (ff, mut frame) = star(types, &[[0, 1, 2, 3]]);
        let label = Array1::from_vec(vec!["other".to_owned()]).into_dyn();
        let block = frame.get_mut("impropers").unwrap();
        block.insert("type", label, None).unwrap();
        let err: String = crate::io::writer::capture(|sink| {
            OpenmmXmlWriter::new().write_system(sink, &ff, &frame)
        })
        .unwrap_err()
        .into();
        assert!(err.contains("undefined type 'other'"), "{err}");
    }
}
