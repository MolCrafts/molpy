//! OPLS-AA bonded-parameter matching (bonds / angles / dihedrals; impropers in
//! [`improper`](super::improper)).
//!
//! Given the `opls_NNN` type of every atom the atom typing assigned, this module
//! enumerates every bond / angle / dihedral and resolves the most specific
//! matching bonded type from the potential [`ForceField`]'s `bond` / `angle` /
//! `dihedral` style tables. The winner becomes the term's `type`
//! [`Annotation::Type`] (its name, endpoint pattern and params); nothing is
//! written onto the graph here — the typing base stamps and defines the match.
//!
//! # Why a bespoke matcher (not [`Style::get_bondtype`](crate::ff::forcefield::Style::get_bondtype))
//!
//! OPLS-AA keys its bonded forces on **class** names (`CT`, `HC`, …) and uses
//! wildcard end atoms heavily (`X-CT-CT-X`). The force field's
//! [`get_bondtype`](crate::ff::forcefield::Style::get_bondtype) is *exact-key +
//! symmetric only* — no wildcard, no specificity ordering — so it cannot pick
//! the best of several overlapping candidates. Keeping `get_bondtype` exact is
//! deliberate (see the spec's "Out of scope"); the specificity ranking is the
//! **typifier's** job and lives here.
//!
//! The ranking is `(score, layer)`: [`sequence_score`] over the better
//! orientation, ties broken by the candidate's overlay layer.
//!
//! # Wildcard
//!
//! The [`OpenmmXmlReader`](crate::io::openmm_xml::OpenmmXmlReader) transcribes
//! the `class*` attributes verbatim, so an OPLS wildcard end arrives here as the
//! **empty string** `""` — the one spelling the shipped tables use too.
//!
//! # No match
//!
//! A term that matches no candidate goes to the typifier's [`Missing`] policy.

use std::collections::HashMap;

use molrs::core::schema::block_names::{ANGLES, BONDS, DIHEDRALS};
use molrs::core::{Atomistic, NodeId, Relation, TypeName, keys};

use crate::ff::forcefield::{ForceField, TypeDef};
use crate::ff::ir::Params;
use crate::ff::typifier::estimate::{Estimate, Gap, Missing, TypedMolecule};
use crate::ff::typifier::specificity::{AtomKeys, AtomNames, is_wildcard, sequence_score};
use crate::ff::typifier::{Annotation, BondedTerm, TypeAssignment};

use super::typing_metadata::OplsTypingMetadata;

/// The bond style the candidate tables are read from.
const BOND_STYLE: &str = "harmonic";
/// The angle style the candidate tables are read from.
const ANGLE_STYLE: &str = "harmonic";
/// The improper style the candidate tables are read from: the one whose atom
/// order has the centre third.
const IMPROPER_STYLE: &str = "periodic";

/// A bonded-term candidate from the force field: its type name, endpoint class
/// pattern (length 2 / 3 / 4), the precomputed overlay layer, and the params to
/// write on a match.
pub(super) struct Candidate {
    /// Force-field type name (e.g. `"CT-CT"`), the term's `type`.
    name: String,
    /// Endpoint pattern (class names / wildcards), e.g. `["X", "CT", "CT", "X"]`.
    pub(super) pattern: Vec<String>,
    /// Overlay layer = max layer over the pattern's classes (CL&P / CL&Pol).
    /// A class belongs to the lowest layer that declares it.
    pub(super) layer: u32,
    /// The type's params (e.g. `k`/`r0`), defined and stamped for the term.
    params: Params,
    /// The style the type is defined under.
    style: String,
}

/// Per-arity candidate tables, built once from the force field.
///
/// Built from the `bond/harmonic`, `angle/harmonic` and `improper/periodic`
/// styles and every `dihedral` style of the force field (an OpenMM-XML read stores
/// `<RBTorsionForce>` rows as `multi/harmonic`).
pub struct CandidateTables {
    bonds: Vec<Candidate>,
    angles: Vec<Candidate>,
    dihedrals: Vec<Candidate>,
    pub(super) impropers: Vec<Candidate>,
    /// Every atom type and class the metadata declares.
    names: AtomNames,
}

impl CandidateTables {
    /// Build the candidate tables and the atom names from a force field +
    /// typing metadata.
    ///
    /// A candidate's overlay layer comes from the classes it names
    /// ([`class_layers`]).
    pub fn build(ff: &ForceField, meta: &OplsTypingMetadata) -> Self {
        let class_to_layer = class_layers(meta);

        let layer_of = |classes: &[&str]| -> u32 {
            classes
                .iter()
                .map(|c| class_to_layer.get(*c).copied().unwrap_or(0))
                .max()
                .unwrap_or(0)
        };

        let candidate = |t: &TypeDef, style: &str| {
            let classes: Vec<&str> = t.endpoints.iter().map(String::as_str).collect();
            Candidate {
                name: t.name.clone(),
                pattern: t.endpoints.to_vec(),
                layer: layer_of(&classes),
                params: t.params.clone(),
                style: style.to_owned(),
            }
        };
        let candidates = |category: &str, style: &str| -> Vec<Candidate> {
            ff.get_style(category, style)
                .map(|s| {
                    s.defs()
                        .types()
                        .iter()
                        .map(|t| candidate(t, style))
                        .collect()
                })
                .unwrap_or_default()
        };
        let bonds = candidates("bond", BOND_STYLE);
        let angles = candidates("angle", ANGLE_STYLE);
        let impropers = candidates("improper", IMPROPER_STYLE);
        let dihedrals = ff
            .get_styles("dihedral")
            .into_iter()
            .flat_map(|style| {
                style
                    .defs()
                    .types()
                    .iter()
                    .map(move |t| candidate(t, style.name()))
            })
            .collect();

        Self {
            bonds,
            angles,
            dihedrals,
            impropers,
            names: AtomNames::new(
                meta.iter()
                    .map(|(name, row)| (name.as_str(), row.class.as_str())),
            ),
        }
    }

    /// Every atom type and class of the force field.
    pub(super) fn names(&self) -> &AtomNames {
        &self.names
    }

    /// Pick the best-ranked candidate for `atoms` from `table`. Highest
    /// `(score, layer)` wins, the earlier on a tie; `None` if no candidate
    /// matches.
    fn best(table: &[Candidate], atoms: &[AtomKeys]) -> Option<usize> {
        let mut best_key: Option<(i64, u32)> = None;
        let mut best: Option<usize> = None;
        for (k, cand) in table.iter().enumerate() {
            let Some(score) = sequence_score(&cand.pattern, atoms) else {
                continue;
            };
            let key = (score, cand.layer);
            if best_key.is_none_or(|cur| key > cur) {
                best_key = Some(key);
                best = Some(k);
            }
        }
        best
    }

    /// How `table` answers a term over the atom types `names`: the winning
    /// candidate, or the term's place in `gaps`.
    fn rank(&self, names: &[&str], table: &[Candidate], gaps: &mut Vec<Gap>) -> Ranked {
        let atoms: Vec<AtomKeys> = names.iter().map(|t| self.names.keys(t)).collect();
        Self::best(table, &atoms).map_or_else(
            || {
                gaps.push(Gap {
                    term: BondedTerm::proper(names),
                    wildcard: false,
                });
                Ranked::Gap(gaps.len() - 1)
            },
            Ranked::Row,
        )
    }
}

/// What a candidate table says of one tuple of atom types.
#[derive(Debug, Clone, Copy)]
enum Ranked {
    /// The candidate that wins, by index.
    Row(usize),
    /// No candidate matches: the gap, by index.
    Gap(usize),
}

impl Candidate {
    pub(super) fn annotation(&self) -> Annotation {
        Annotation::Type {
            style: self.style.clone(),
            name: self.name.clone(),
            endpoints: self.pattern.clone(),
            params: self.params.clone(),
        }
    }
}

/// Each class's lowest overlay layer, from the [`OplsTypingMetadata`] rows
/// (each carries `class` + `layer`).
///
/// The lowest: an overlay type may reuse a class of the base (CL&P's alkyl
/// carbons are OPLS-AA's `CT`), and that must not lift the base's rows over one
/// another on a molecule the overlay does not touch.
fn class_layers(meta: &OplsTypingMetadata) -> HashMap<&str, u32> {
    let mut layers: HashMap<&str, u32> = HashMap::new();
    for (_, row) in meta.iter() {
        if !is_wildcard(&row.class) {
            layers
                .entry(row.class.as_str())
                .and_modify(|layer| *layer = row.layer.min(*layer))
                .or_insert(row.layer);
        }
    }
    layers
}

/// The bonded annotations of a graph whose atoms carry the OPLS `types`,
/// choosing each term's type by the OPLS specificity + layer ranking.
///
/// Every bond / angle / dihedral takes the candidate of the highest
/// `(score, layer)` for its atoms' `(type, class)`: `type` → that type's name,
/// endpoint pattern and params. The winner depends only on the endpoints'
/// types, read either way, so it is ranked once per such tuple: a molecule has
/// few distinct tuples and many terms, and a table thousands of rows. The
/// tuples no candidate matches go to `missing`, all at once.
///
/// Angles and dihedrals are enumerated onto `graph` from the bond graph via
/// the shared typifier topology helper (clearing any pre-existing generated
/// ones), mirroring the MMFF typifier; the returned [`TypeAssignment`] holds `bonds`,
/// `angles` and `dihedrals`, positional against `graph` after that
/// enumeration. Only atoms in `types` participate: a term with an untyped
/// endpoint gets no annotation under [`Missing::Skip`].
///
/// # Errors
///
/// A term with an untyped endpoint, unless `missing` is [`Missing::Skip`];
/// every term `missing` refuses, each named once; a topology that cannot be
/// enumerated.
pub(crate) fn typify_bonded_with(
    graph: &mut Atomistic,
    types: &HashMap<NodeId, String>,
    tables: &CandidateTables,
    missing: &Missing,
) -> Result<TypeAssignment, String> {
    graph
        .generate_topology(true, true, false, true, true)
        .map_err(|e| e.to_string())?;
    let blocks: [(&str, &[Candidate], Vec<Relation>); 3] = [
        (
            BONDS,
            &tables.bonds,
            graph.bonds().map(|(_, term)| term).collect(),
        ),
        (
            ANGLES,
            &tables.angles,
            graph.angles().map(|(_, term)| term).collect(),
        ),
        (
            DIHEDRALS,
            &tables.dihedrals,
            graph.dihedrals().map(|(_, term)| term).collect(),
        ),
    ];

    let mut gaps: Vec<Gap> = Vec::new();
    let mut ranked: HashMap<Vec<&str>, Ranked> = HashMap::new();
    let mut found: Vec<Vec<Option<Ranked>>> = Vec::with_capacity(blocks.len());
    for (_, table, terms) in &blocks {
        let mut block = Vec::with_capacity(terms.len());
        for Relation { nodes: ends, .. } in terms {
            let names: Option<Vec<&str>> = ends
                .iter()
                .map(|id| types.get(id).map(String::as_str))
                .collect();
            block.push(match names {
                Some(names) => {
                    let names = TypeName::orient(&names);
                    Some(match ranked.get(&names) {
                        Some(&won) => won,
                        None => {
                            let won = tables.rank(&names, table, &mut gaps);
                            ranked.insert(names, won);
                            won
                        }
                    })
                }
                None if matches!(missing, Missing::Skip) => None,
                None => return Err(untyped_endpoint(graph, types, ends)),
            });
        }
        found.push(block);
    }

    let type_of = types.iter().map(|(&id, t)| (id, t.as_str())).collect();
    let molecule = TypedMolecule {
        graph,
        type_of: &type_of,
    };
    let estimates = missing.resolve(&molecule, &gaps).map_err(|refused| {
        let terms: Vec<String> = refused
            .iter()
            .map(|r| format!("no bonded type for {r}"))
            .collect();
        format!("OPLS: {}", terms.join("; "))
    })?;
    let borrowed: Vec<Option<Annotation>> = estimates
        .into_iter()
        .map(|estimate| estimate.map(Estimate::annotation).transpose())
        .collect::<Result<_, _>>()?;

    let mut m = TypeAssignment::default();
    for ((block, table, _), rows) in blocks.iter().zip(&found) {
        *m.link_mut(block) = rows
            .iter()
            .map(|ranked| {
                let annotation = match ranked {
                    Some(Ranked::Row(k)) => Some(table[*k].annotation()),
                    Some(Ranked::Gap(k)) => borrowed[*k].clone(),
                    None => None,
                };
                annotation
                    .map(|a| (keys::TYPE.to_owned(), a))
                    .into_iter()
                    .collect()
            })
            .collect();
    }
    Ok(m)
}

/// The refusal of a bonded term whose endpoints `ends` include an untyped
/// atom, naming every untyped endpoint.
fn untyped_endpoint(mol: &Atomistic, types: &HashMap<NodeId, String>, ends: &[NodeId]) -> String {
    let untyped: Vec<NodeId> = ends
        .iter()
        .copied()
        .filter(|id| !types.contains_key(id))
        .collect();
    format!(
        "OPLS: bonded term has untyped endpoint {}",
        crate::ff::typifier::name_atoms(mol, &untyped)
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::props;
    use molrs::core::Element;

    // --- ranking: specificity beats wildcard; layer breaks ties ------------

    fn cand(pattern: &[&str], layer: u32, k: f64) -> Candidate {
        Candidate {
            name: pattern.join("-"),
            pattern: pattern.iter().map(|s| s.to_string()).collect(),
            layer,
            params: Params::from_iter([("k", k)]),
            style: BOND_STYLE.to_owned(),
        }
    }

    #[test]
    fn ranking_fully_resolved_beats_wildcard() {
        // Two bond candidates both match a CT-HC bond: the fully class-resolved
        // CT-HC (score 2) must beat the wildcard X-HC (score 0+1=1).
        let table = vec![cand(&["", "HC"], 0, 1.0), cand(&["CT", "HC"], 0, 2.0)];
        let atoms = [
            (Some("opls_135"), Some("CT")),
            (Some("opls_140"), Some("HC")),
        ];
        let best = &table[CandidateTables::best(&table, &atoms).expect("a match")];
        assert_eq!(
            best.params.get("k").and_then(|v| v.as_num()),
            Some(2.0),
            "fully-resolved candidate wins"
        );
    }

    #[test]
    fn ranking_equal_score_higher_layer_wins() {
        // Two CT-HC candidates with equal specificity; the higher overlay layer
        // (CL&P/CL&Pol) wins the tie.
        let table = vec![cand(&["CT", "HC"], 0, 1.0), cand(&["CT", "HC"], 2, 9.0)];
        let atoms = [
            (Some("opls_135"), Some("CT")),
            (Some("opls_140"), Some("HC")),
        ];
        let best = &table[CandidateTables::best(&table, &atoms).expect("a match")];
        assert_eq!(
            best.params.get("k").and_then(|v| v.as_num()),
            Some(9.0),
            "higher-layer candidate wins"
        );
    }

    #[test]
    fn ranking_no_candidate_matches_is_none() {
        let table = vec![cand(&["OH", "OH"], 0, 1.0)];
        let atoms = [
            (Some("opls_135"), Some("CT")),
            (Some("opls_140"), Some("HC")),
        ];
        assert!(CandidateTables::best(&table, &atoms).is_none());
    }

    // --- the overlay layer of a class, and a type spelled like a class ------

    /// Metadata of one base type and two overlay types: `CW` of the base is a
    /// class, `CW` of the overlay an atom type of class `CX`.
    fn overlay_meta() -> OplsTypingMetadata {
        use crate::ff::typifier::OplsTypeRow;
        let mut meta = OplsTypingMetadata::new();
        for (name, class, layer) in [
            ("opls_a", "CT", 0),
            ("opls_b", "CW", 0),
            ("C1", "CT", 1),
            ("CW", "CX", 1),
        ] {
            meta.insert(
                name,
                OplsTypeRow {
                    class: class.to_string(),
                    def: Some("[C]".into()),
                    overrides: Vec::new(),
                    priority: None,
                    layer,
                },
            );
        }
        meta
    }

    /// The name of the bond row `tables` rank first for two atom types.
    fn bond_row(rows: &[[&str; 2]], ends: [&str; 2]) -> Option<String> {
        let mut ff = ForceField::new("overlay");
        let style = ff.def_style("bond", "harmonic", Params::new()).unwrap();
        for (k, row) in rows.iter().enumerate() {
            style
                .def_type(&row.join("-"), row, Params::from_iter([("k", k as f64)]))
                .unwrap();
        }
        let tables = CandidateTables::build(&ff, &overlay_meta());
        let atoms: Vec<AtomKeys> = ends.iter().map(|t| tables.names.keys(t)).collect();
        CandidateTables::best(&tables.bonds, &atoms).map(|k| tables.bonds[k].name.clone())
    }

    /// `CT` is the base's class though an overlay type has it too, so the two
    /// rows tie and the earlier wins, as without the overlay.
    #[test]
    fn a_class_the_base_declares_does_not_rise_with_an_overlay_type() {
        let rows = [["", "CW"], ["CT", ""]];
        assert_eq!(
            bond_row(&rows, ["opls_a", "opls_b"]).as_deref(),
            Some("-CW")
        );
    }

    /// The base's `CT-CW` row is about its class `CW`, not about the overlay's
    /// atom type of that name.
    #[test]
    fn a_type_spelled_like_a_class_takes_no_row_of_that_class() {
        assert_eq!(bond_row(&[["CT", "CW"]], ["C1", "CW"]), None);
        assert_eq!(
            bond_row(&[["CT", "CW"], ["CT", "CX"]], ["C1", "CW"]).as_deref(),
            Some("CT-CX")
        );
    }

    // --- untyped endpoints vs the no-match policy ---------------------------

    /// A force field whose one bond row is the all-wildcard `X-X`.
    fn wildcard_bond_ff() -> ForceField {
        let mut ff = ForceField::new("OPLS-AA");
        ff.def_style("bond", "harmonic", Params::new())
            .unwrap()
            .def_type(
                "X-X",
                &["X", "X"],
                Params::from_iter([("k", 1.0), ("r0", 1.5)]),
            )
            .unwrap();
        ff
    }

    /// Tables over [`wildcard_bond_ff`] and metadata that knows `opls_135`
    /// (class `CT`): any bond whose two endpoints are typed matches, so a
    /// failure can only come from an untyped endpoint.
    fn wildcard_bond_tables() -> CandidateTables {
        use crate::ff::typifier::OplsTypeRow;
        let mut meta = OplsTypingMetadata::new();
        meta.insert(
            "opls_135",
            OplsTypeRow {
                class: "CT".to_string(),
                def: Some("[C;X4]".into()),
                overrides: Vec::new(),
                priority: None,
                layer: 0,
            },
        );
        CandidateTables::build(&wildcard_bond_ff(), &meta)
    }

    /// A C-O bond where only the carbon (atom 0) is typed `opls_135`; the
    /// oxygen (atom 1) is untyped. Returns the graph and the atom types.
    fn half_typed_bond() -> (Atomistic, HashMap<NodeId, String>) {
        let mut g = Atomistic::new();
        let c = g
            .add_atom(props! {
                keys::ATOMIC_NUMBER => Element::C,
                keys::X => 0.0,
                keys::Y => 0.0,
                keys::Z => 0.0,
            })
            .unwrap();
        let o = g
            .add_atom(props! {
                keys::ATOMIC_NUMBER => Element::O,
                keys::X => 1.4,
                keys::Y => 0.0,
                keys::Z => 0.0,
            })
            .unwrap();
        g.add_bond(c, o, props! {}).unwrap();
        (g, HashMap::from([(c, "opls_135".to_string())]))
    }

    /// The default policy refuses a bonded term with an untyped endpoint, naming the
    /// untyped atom (`atom {index} ({element})`, 0-based graph order).
    #[test]
    fn strict_policy_refuses_untyped_endpoint() {
        let (mut g, types) = half_typed_bond();
        let err = typify_bonded_with(&mut g, &types, &wildcard_bond_tables(), &Missing::Error)
            .expect_err("an untyped endpoint is refused");
        assert!(err.contains("atom 1 (O)"), "err names the untyped O: {err}");
    }

    /// Lenient policy keeps skipping the term: `Ok`, and the bond stays
    /// unlabelled even though a wildcard row would match any typed pair.
    #[test]
    fn skip_policy_leaves_untyped_endpoint_bond_unlabelled() {
        let (mut out, types) = half_typed_bond();
        let mut m = typify_bonded_with(&mut out, &types, &wildcard_bond_tables(), &Missing::Skip)
            .expect("lenient bonded typing accepts an untyped endpoint");
        m.declare_styles_of(&wildcard_bond_ff());
        m.apply_to(&mut out, &mut ForceField::new("out"))
            .expect("the match writes");
        let (_, bond) = out.bonds().next().expect("the one bond");
        assert_eq!(bond.props.get("type"), None, "bond stays untyped");
    }
}
