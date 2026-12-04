//! Join data-file coefficient sections by the original type IDs before dispatching
//! the same primary and cross-line codecs used by an input-script include.

use super::{LammpsTypeLabelMaps, SectionStyleHint, strip_comment};
use crate::ff::ir::class2::{CROSS_GROUPS, groups};
use std::collections::{BTreeMap, BTreeSet};

pub(super) struct SourceRow {
    section: String,
    line: usize,
    pub id: u32,
    pub second: Option<u32>,
    pub label: Option<String>,
    pub command: String,
    pub cross: bool,
}

impl SourceRow {
    pub fn location(&self) -> String {
        format!("{} type {} line {}", self.section, self.id, self.line)
    }
}

pub(super) struct CoeffSections {
    pub hints: BTreeMap<&'static str, SectionStyleHint>,
    pub rows: Vec<SourceRow>,
}

const PRIMARY: [(&str, &str); 6] = [
    ("Pair Coeffs", "pair"),
    ("PairIJ Coeffs", "pair"),
    ("Bond Coeffs", "bond"),
    ("Angle Coeffs", "angle"),
    ("Dihedral Coeffs", "dihedral"),
    ("Improper Coeffs", "improper"),
];

impl CoeffSections {
    pub fn parse(text: &str, labels: &LammpsTypeLabelMaps) -> Result<Self, String> {
        let mut hints = BTreeMap::new();
        let mut rows = Vec::new();
        let mut seen = BTreeMap::new();
        let mut headers = BTreeMap::new();
        let mut section = None;
        for (index, raw) in text.lines().enumerate() {
            let line = index + 1;
            let body = strip_comment(raw).trim();
            if body.is_empty() {
                continue;
            }
            if body.ends_with("Coeffs") {
                if let Some(&(heading, category)) = PRIMARY.iter().find(|(h, _)| *h == body) {
                    if let Some(hint) = SectionStyleHint::parse(raw)
                        && let Some(previous) = hints.insert(category, hint)
                        && hints[category].style != previous.style
                    {
                        return Err(format!("{heading} line {line}: conflicting style hints"));
                    }
                    section = Some((heading, category, None));
                } else if let Some(g) = CROSS_GROUPS.iter().find(|g| g.section == body) {
                    section = Some((g.section, g.category, Some(g.keyword)));
                } else {
                    return Err(format!(
                        "unsupported coefficient section {body} line {line}"
                    ));
                }
                headers.insert(body, line);
                continue;
            }
            let (heading, category, keyword) =
                section.ok_or_else(|| format!("coefficient outside a section at line {line}"))?;
            let mut fields = body.split_whitespace();
            let id_for = |token: &str| {
                let id = labels.type_id(category, token).ok_or_else(|| {
                    format!("{heading} type {token} line {line}: invalid ID or undeclared label")
                })?;
                if id == 0 || labels.counts.get(category).is_some_and(|&n| id > n) {
                    return Err(format!(
                        "{heading} type {id} line {line}: outside declared type range"
                    ));
                }
                Ok(id)
            };
            let id = id_for(fields.next().unwrap())?;
            let pairij = heading == "PairIJ Coeffs";
            let second = if pairij {
                Some(id_for(fields.next().ok_or_else(|| {
                    format!("{heading} type {id} line {line}: missing second ID")
                })?)?)
            } else {
                None
            };
            let j = second.unwrap_or(id);
            if seen
                .insert((category, keyword, id.min(j), id.max(j)), line)
                .is_some()
            {
                return Err(format!(
                    "{heading} type {id} line {line}: duplicate coefficient row"
                ));
            }
            let map = match category {
                "bond" => &labels.bond,
                "angle" => &labels.angle,
                "dihedral" => &labels.dihedral,
                "improper" => &labels.improper,
                _ => &labels.atom,
            };
            let label = map.get(&id).cloned();
            let name = label.clone().unwrap_or_else(|| id.to_string());
            let mut args = vec![format!("{category}_coeff"), name];
            if category == "pair" {
                args.push(map.get(&j).cloned().unwrap_or_else(|| j.to_string()));
            }
            if let Some(k) = keyword {
                args.push(k.to_owned());
            }
            args.extend(fields.map(str::to_owned));
            rows.push(SourceRow {
                section: heading.to_owned(),
                line,
                id,
                second,
                label,
                command: args.join(" "),
                cross: keyword.is_some(),
            });
        }
        let full = hints
            .get("pair")
            .is_some_and(|h| h.style == "lj/class2/coul/long")
            || super::BONDED
                .iter()
                .all(|c| hints.get(c).is_some_and(|h| h.style == "class2"));
        for group in CROSS_GROUPS.iter() {
            if let Some(&line) = headers.get(group.section)
                && hints
                    .get(group.category)
                    .is_none_or(|h| h.style != "class2")
            {
                let location = rows
                    .iter()
                    .find(|r| r.section == group.section)
                    .map(SourceRow::location)
                    .unwrap_or_else(|| format!("{} line {line}", group.section));
                return Err(format!(
                    "{location}: requires {} class2 primary coefficients",
                    group.category
                ));
            }
        }
        for (heading, category) in PRIMARY {
            if heading == "PairIJ Coeffs" {
                continue;
            }
            let primary = headers.get(heading).or_else(|| {
                if category == "pair" {
                    headers.get("PairIJ Coeffs")
                } else {
                    None
                }
            });
            let declared = labels.counts.get(category).copied().unwrap_or(0);
            let class2 = hints
                .get(category)
                .is_some_and(|h| h.style.contains("class2"));
            if full && declared > 0 && primary.is_none() {
                return Err(format!(
                    "{heading} type 1 line {}: missing section for {declared} declared types",
                    headers
                        .values()
                        .min()
                        .expect("full PCFF requires a style header")
                ));
            }
            if full && declared > 0 && !hints.contains_key(category) {
                return Err(format!(
                    "{heading} type 1 line {}: full PCFF import requires an explicit style hint",
                    primary.unwrap()
                ));
            }
            if !class2 {
                continue;
            }
            let ids: BTreeSet<_> = seen
                .keys()
                .filter(|(cat, kw, i, j)| *cat == category && kw.is_none() && i == j)
                .map(|key| key.2)
                .collect();
            for id in 1..=declared {
                if !ids.contains(&id) {
                    return Err(format!(
                        "{heading} type {id} line {}: missing primary row",
                        primary.unwrap()
                    ));
                }
            }
            for group in groups(category) {
                for &id in &ids {
                    if (full || headers.contains_key(group.section))
                        && !seen.contains_key(&(category, Some(group.keyword), id, id))
                    {
                        return Err(format!(
                            "{} type {id} line {}: missing group for primary row",
                            group.section,
                            seen[&(category, None, id, id)]
                        ));
                    }
                }
            }
        }
        rows.sort_by_key(|r| r.cross);
        Ok(Self { hints, rows })
    }
}

#[cfg(test)]
mod tests {
    use crate::core::{Frame, TypeLabels};
    use crate::ff::compile::PotentialCompiler;
    use crate::ff::forcefield::ForceField;
    use crate::ff::ir::SpecialBonds;
    use crate::io::lammps::{LammpsForcefieldReader, LammpsForcefieldWriter};
    use crate::io::writer::{WrittenText, written_with};

    const HEADER: &str = "PCFF\n\n0 atoms\n2 atom types\n1 bond types\n1 angle types\n1 dihedral types\n1 improper types\n\n";
    // No instances. Non-monotone pair IDs, an opaque label, a cross section
    // before its parent, distinct constants and unpriced reference geometry.
    const TABLES: &str = "Angle Type Labels\n\n1 bend\n\n\
BondAngle Coeffs\n\nbend -11 12 1.3 1.4\n\n\
Pair Coeffs # lj/class2/coul/long\n\n2 1e-27 4.000000000000001\n1 0.1 3.2\n\n\
Bond Coeffs # class2\n\n1 1.5 2 3 4\n\n\
Angle Coeffs # class2\n\n1 103 20 -3 4\n\n\
BondBond Coeffs\n\n1 0 1.55 1.66\n\n\
Dihedral Coeffs # class2\n\n1 1 11 2 22 3 33\n\n\
MiddleBondTorsion Coeffs\n\n1 1 2 3 1.2\n\n\
EndBondTorsion Coeffs\n\n1 1 2 3 4 5 6 1.1 1.3\n\n\
AngleTorsion Coeffs\n\n1 -11 12 13 14 15 16 101 102\n\n\
AngleAngleTorsion Coeffs\n\n1 0 103 104\n\n\
BondBond13 Coeffs\n\n1 -1 1.5 1.7\n\n\
Improper Coeffs # class2\n\n1 1.2 7.5\n\n\
AngleAngle Coeffs\n\n1 -5 6 7 110 112 114\n";

    fn read(text: &str, tail: bool) -> Result<ForceField, String> {
        let frame = crate::io::read_lammps_data(text.as_bytes()).map_err(|e| e.to_string())?;
        LammpsForcefieldReader::new()
            .read_data_coeffs(&frame, Some("real"), 9.5, SpecialBonds::EXCLUDE_12_13, tail)
            .map_err(|e| e.to_string())
    }

    #[test]
    fn class2_all_sections_roundtrip() {
        let ff = read(&format!("{HEADER}{TABLES}"), true).unwrap();
        let labels = TypeLabels::from_frame(&Frame::new()).unwrap();
        let output =
            written_with(|b| LammpsForcefieldWriter::new(&labels).write_data_coeffs(b, &ff))
                .unwrap();
        assert_eq!(output.lines().filter(|l| l.contains(" Coeffs")).count(), 13);
        let back = read(
            &format!("{HEADER}Angle Type Labels\n\n1 bend\n\n{output}"),
            true,
        )
        .unwrap();
        for (cat, style, count) in [
            ("pair", "lj/class2", 2),
            ("bond", "class2", 1),
            ("angle", "class2", 1),
            ("dihedral", "class2", 1),
            ("improper", "class2", 1),
        ] {
            let lhs = ff.get_style(cat, style).unwrap();
            let rhs = back.get_style(cat, style).unwrap();
            assert_eq!(lhs.defs().types().len(), count);
            assert_eq!(rhs.defs().types().len(), count);
            for id in 1..=count as u32 {
                assert_eq!(
                    lhs.get_type_by_source_id(id).unwrap(),
                    rhs.get_type_by_source_id(id).unwrap()
                );
            }
        }
        let angle = back
            .get_style("angle", "class2")
            .unwrap()
            .get_type_by_source_id(1)
            .unwrap();
        assert_eq!(angle.name, "bend");
        assert_eq!(angle.params.get("ba_n1").unwrap().as_num(), Some(-11.0));
        assert_eq!(angle.params.get("bb_r2").unwrap().as_num(), Some(1.66));
        let p = back.get_style("pair", "lj/class2").unwrap();
        assert_eq!(
            p.params().get("mixing").unwrap().as_text(),
            Some("sixthpower")
        );
        assert_eq!(p.params().get("tail").unwrap().as_num(), Some(1.0));
        assert_eq!(
            *back.required_special_bonds().unwrap(),
            SpecialBonds::EXCLUDE_12_13
        );
        for style in ["lj/class2", "coul/long/pme"] {
            assert_eq!(
                back.get_style("pair", style)
                    .unwrap()
                    .params()
                    .get("cutoff")
                    .unwrap()
                    .as_num(),
                Some(9.5)
            );
        }
    }

    #[test]
    fn class2_pairij_preserves_explicit_cross_cutoff() {
        let header = "PCFF\n\n0 atoms\n2 atom types\n\n";
        let section = "PairIJ Coeffs # lj/class2/coul/long\n\n1 1 0.1 3.2\n1 2 0.13 3.4 8.750000000000002\n2 2 0.2 3.7\n";
        let ff = read(&format!("{header}{section}"), true).unwrap();
        let labels = TypeLabels::from_frame(&Frame::new()).unwrap();
        let output =
            written_with(|b| LammpsForcefieldWriter::new(&labels).write_data_coeffs(b, &ff))
                .unwrap();
        assert_eq!(output.trim(), section.trim());
        let back = read(&format!("{header}{output}"), true).unwrap();
        let style = back.get_style("pair", "lj/class2").unwrap();
        assert_eq!(style.defs().types().len(), 3);
        assert!(style.get_type_by_source_id(2).is_some());
    }

    #[test]
    fn class2_rejects_bad_group() {
        let input = format!("{HEADER}{TABLES}");
        let line = input
            .lines()
            .position(|l| l == "bend -11 12 1.3 1.4")
            .unwrap()
            + 1;
        for (replacement, reason, id, n) in [
            ("bend 1 2 3", "takes", "1", line),
            ("bend 1 NaN 3 4", "finite", "1", line),
            ("bend 1 2 3 inf", "finite", "1", line),
            ("2 1 2 3 4", "range", "2", line),
            ("0 1 2 3 4", "range", "0", line),
            ("bend 1 2 3 4\n1 1 2 3 4", "duplicate", "1", line + 1),
        ] {
            let err = read(&input.replace("bend -11 12 1.3 1.4", replacement), false).unwrap_err();
            assert!(
                err.contains(&format!("BondAngle Coeffs type {id} line {n}"))
                    && err.contains(reason),
                "{err}"
            );
        }
        let err = read(
            &input.replace("AngleAngle Coeffs\n\n1 -5 6 7 110 112 114\n", ""),
            false,
        )
        .unwrap_err();
        assert!(
            err.contains("AngleAngle Coeffs type 1 line") && err.contains("missing"),
            "{err}"
        );
    }

    #[test]
    fn class2_canonical_refuses_active_coupling() {
        // Only a dihedral, to exercise the primary torsion that several engines
        // normally can convert. Even a zero primary with active coupling costs energy.
        let text = b"special_bonds lj/coul 0 0 1\ndihedral_style class2\ndihedral_coeff A-B-C-D 0 0 0 0 0 0\ndihedral_coeff A-B-C-D mbt 0 2 0 1.5\n";
        use crate::io::reader::ForceFieldReader;
        let ff = LammpsForcefieldReader::new().read(&text[..]).unwrap();
        let compiler = PotentialCompiler::new(&ff);
        let frame = Frame::new();
        for err in [
            ff.canonical().unwrap_err().to_string(),
            ff.to_form("dihedral", "periodic").unwrap_err().to_string(),
            compiler.compile(&frame).unwrap_err().to_string(),
            compiler.compile_typed(&frame).err().unwrap().to_string(),
            crate::io::openmm_xml::OpenmmXmlWriter::new()
                .written(&ff)
                .unwrap_err()
                .to_string(),
            crate::io::gromacs::GromacsTopForcefieldWriter::new()
                .written(&ff)
                .unwrap_err()
                .to_string(),
            crate::io::amber::AmberFrcmodWriter::new()
                .written(&ff)
                .unwrap_err()
                .to_string(),
        ] {
            assert!(
                err.contains("MiddleBondTorsion") && err.contains("A-B-C-D"),
                "{err}"
            );
        }
    }
}
