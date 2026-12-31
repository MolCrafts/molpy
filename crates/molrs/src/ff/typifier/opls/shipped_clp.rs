//! The shipped CL&P set: the published tables of [`crate::ff::params`]'s `clp`, laid
//! over the shipped OPLS-AA set.
//!
//! The rows go into the same styles as OPLS-AA's
//! ([`define_rows`](super::shipped_forcefield::define_rows)) and the rules
//! into the same metadata, one overlay layer up.

use crate::ff::forcefield::ForceField;
use crate::ff::params::{
    CLP_ANGLES, CLP_ATOMS, CLP_BONDS, CLP_DIHEDRALS, CLP_IMPROPERS, CLP_TYPING, OPLSAA_ATOMS,
};

use super::shipped_forcefield::{
    define_rows, try_force_field as try_oplsaa, try_typing_meta as try_oplsaa_meta,
    try_typing_meta_from,
};
use super::typing_metadata::{OplsTypeRow, OplsTypingMetadata};

/// The name of the shipped set.
const CLP_NAME: &str = "CL&P";
/// The overlay layer of the CL&P rules, above OPLS-AA's 0.
const CLP_LAYER: u32 = 1;

/// The shipped CL&P [`ForceField`]: OPLS-AA's rows, then CL&P's.
pub(super) fn force_field() -> ForceField {
    try_force_field().expect(
        "CL&P table defines without conflict — proved by \
         ff::typifier::opls::shipped_clp::tests::the_shipped_tables_build",
    )
}

/// The fallible body of [`force_field`].
fn try_force_field() -> Result<ForceField, String> {
    let mut ff = try_oplsaa().map_err(|e| e.to_string())?;
    ff.name = CLP_NAME.to_owned();
    define_rows(
        &mut ff,
        (CLP_BONDS, CLP_ANGLES, CLP_DIHEDRALS, CLP_IMPROPERS),
        CLP_ATOMS,
    )
    .map_err(|e| e.to_string())?;
    Ok(ff)
}

/// The shipped CL&P typing metadata.
pub(super) fn typing_meta() -> OplsTypingMetadata {
    try_typing_meta().expect(
        "CL&P typing rules join their atom rows — proved by \
         ff::typifier::opls::shipped_clp::tests::the_shipped_tables_build",
    )
}

/// The fallible body of [`typing_meta`]: OPLS-AA's rules, a rule-less row for
/// every other OPLS-AA type, and CL&P's rules on [`CLP_LAYER`].
///
/// The rule-less rows declare their classes: a CL&P type may be spelled like an
/// OPLS-AA class (`CW`, `P`), and the matcher tells them apart by the classes
/// it knows.
fn try_typing_meta() -> Result<OplsTypingMetadata, String> {
    let mut meta = try_oplsaa_meta()?;
    for row in OPLSAA_ATOMS {
        if meta.get(row.name).is_none() {
            meta.insert(
                row.name,
                OplsTypeRow {
                    class: row.class.to_owned(),
                    def: None,
                    overrides: Vec::new(),
                    priority: None,
                    layer: 0,
                },
            );
        }
    }
    for (name, row) in try_typing_meta_from(CLP_TYPING, CLP_ATOMS, CLP_LAYER)?.iter() {
        meta.insert(name.clone(), row.clone());
    }
    Ok(meta)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;
    use crate::ff::ir::Params;
    use crate::ff::typifier::{
        Analogy, MissingPolicy, OplsAaTypifier, Parmchk, Typing, TypingError,
    };
    use molrs::core::Atomistic;
    use molrs::core::unit_factors::KCAL_TO_KJ;

    /// The polymer unit of the polyzwitterion: an acrylate whose ammonium
    /// carries a propylsulfonylimide.
    const ZWITTERION: &str = "CC(C)C(=O)OCC[N+](C)(C)CCCS(=O)(=O)[N-]S(=O)(=O)C(F)(F)F";
    /// The polymer unit it is made from: the tertiary amine ester.
    const AMINE_ESTER: &str = "CC(C)C(=O)OCCN(C)C";
    const TFSI: &str = "FC(F)(F)S(=O)(=O)[N-]S(=O)(=O)C(F)(F)F";

    fn molecule(smiles: &str) -> Atomistic {
        let mol = crate::io::smiles::SmilesIr::parse(smiles)
            .unwrap()
            .to_atomistic()
            .unwrap();
        crate::perceive::add_hydrogens(&mol).unwrap()
    }

    fn typed(smiles: &str) -> Atomistic {
        typed_with(MissingPolicy::Error, smiles)
    }

    fn typed_with(missing: impl Into<MissingPolicy>, smiles: &str) -> Atomistic {
        Typing::new(OplsAaTypifier::clp().with_missing(missing).unwrap())
            .typify(&molecule(smiles))
            .unwrap_or_else(|e| panic!("{smiles}: {e}"))
    }

    fn refusal(smiles: &str) -> TypingError {
        Typing::new(OplsAaTypifier::clp())
            .typify(&molecule(smiles))
            .err()
            .unwrap_or_else(|| panic!("{smiles} must not type"))
    }

    fn atom_types(mol: &Atomistic) -> Vec<String> {
        mol.atoms()
            .map(|(_, a)| a.get_str("type").unwrap_or("-").to_owned())
            .collect()
    }

    fn net_charge(mol: &Atomistic) -> f64 {
        mol.atoms().map(|(_, a)| a.get_f64("charge").unwrap()).sum()
    }

    /// Every bonded term's type name, in graph order.
    fn bonded_types(mol: &Atomistic) -> Vec<String> {
        let name = |props: &molrs::core::Props| match props.get("type") {
            Some(molrs::core::PropValue::Str(s)) => s.clone(),
            _ => "-".to_owned(),
        };
        mol.bonds()
            .map(|(_, t)| name(&t.props))
            .chain(mol.angles().map(|(_, t)| name(&t.props)))
            .chain(mol.dihedrals().map(|(_, t)| name(&t.props)))
            .collect()
    }

    /// The numbers of the one row of `category` named `name` in either
    /// direction, in kJ/mol.
    fn row_kj(category: &str, style: &str, name: &str, keys: &[&str]) -> Vec<f64> {
        let ff = try_force_field().unwrap();
        let rows = ff.get_style(category, style).unwrap().defs().types();
        let params: &Params = &rows.iter().find(|t| t.name == name).unwrap().params;
        keys.iter()
            .map(|k| params.get(k).and_then(|v| v.as_num()).unwrap() * KCAL_TO_KJ.get())
            .collect()
    }

    fn assert_close(got: &[f64], want: &[f64], what: &str) {
        assert_eq!(got.len(), want.len(), "{what}");
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() < 1e-9, "{what}: got {got:?}, want {want:?}");
        }
    }

    /// `OplsAaTypifier::clp` `expect`s these results and names this test.
    #[test]
    fn the_shipped_tables_build() {
        assert_eq!(try_force_field().err(), None);
        let meta = try_typing_meta().unwrap();
        assert_eq!(
            super::super::layered::LayeredTypingEngine::build(&meta).err(),
            None
        );
    }

    /// Every covered ion types from published rows alone and carries its charge.
    /// The published charges are partitioned so; a rule that reaches one atom
    /// too many or too few shows here.
    #[test]
    fn every_ion_types_completely_and_sums_to_its_charge() {
        for (smiles, charge) in [
            ("[Li+]", 1.0),
            ("[Na+]", 1.0),
            ("CCCCn1cc[n+](C)c1", 1.0),
            ("CCN1C=C[N+](C)=C1", 1.0),
            ("C[N+](C)(C)C", 1.0),
            ("CCCC[N+](C)(C)CC", 1.0),
            ("CCCC[N+]1(C)CCCC1", 1.0),
            ("CC[NH+](CC)CC", 1.0),
            ("CC[NH3+]", 1.0),
            ("CC(C)[N+](C)(C)C", 1.0),
            (TFSI, -1.0),
            ("FC(F)(F)C(F)(F)S(=O)(=O)[N-]S(=O)(=O)C(F)(F)C(F)(F)F", -1.0),
            ("FS(=O)(=O)[N-]S(=O)(=O)F", -1.0),
            ("FC(F)(F)S(=O)(=O)[N-]S(=O)(=O)F", -1.0),
            ("[O-]S(=O)(=O)C(F)(F)F", -1.0),
            ("CS(=O)(=O)[O-]", -1.0),
            ("CCCCS(=O)(=O)[O-]", -1.0),
            ("COS(=O)(=O)[O-]", -1.0),
            ("CCCCOS(=O)(=O)[O-]", -1.0),
            ("N#C[N-]C#N", -1.0),
            ("F[B-](F)(F)F", -1.0),
        ] {
            let q = net_charge(&typed(smiles));
            assert!((q - charge).abs() < 1e-9, "{smiles}: {q}");
        }
    }

    /// A molecule with terms CL&P does not publish is refused with every one
    /// named, and types with its full charge once they are borrowed.
    #[test]
    fn unpublished_terms_are_refused_until_borrowed() {
        for (smiles, charge, terms) in [
            (
                "CCCS(=O)(=O)[N-]S(=O)(=O)C(F)(F)F",
                -1.0,
                ["CSB-SBT", "CSB-SBT-NBT"].as_slice(),
            ),
            (
                ZWITTERION,
                0.0,
                &[
                    "CSB-SBT",
                    "CSB-SBT-NBT",
                    "C1-C2-CSB-SBT",
                    "N4-C1-C2E-opls_467",
                ],
            ),
            (AMINE_ESTER, 0.0, &["opls_467"]),
        ] {
            let error = refusal(smiles).to_string();
            for term in terms {
                let reversed: Vec<&str> = term.rsplit('-').collect();
                assert!(
                    error.contains(term) || error.contains(&reversed.join("-")),
                    "{smiles} {term}: {error}"
                );
            }
            let q = net_charge(&typed_with(Analogy::clp(), smiles));
            assert!((q - charge).abs() < 1e-9, "{smiles}: {q}");
        }
    }

    /// A declared row must exist, its term must be one this force field can
    /// have, and parmchk2's table is about other atom types.
    #[test]
    fn an_estimator_that_cannot_serve_is_refused_at_once() {
        let refused = |typifier: OplsAaTypifier, missing: MissingPolicy| {
            typifier.with_missing(missing).err().unwrap().to_string()
        };
        let borrow = |term, row| Analogy::new([(term, row)]).unwrap().into();
        let error = refused(OplsAaTypifier::clp(), borrow("CT-SB_clp", "CT-XX"));
        assert!(error.contains("CT-XX"), "{error}");
        let error = refused(OplsAaTypifier::clp(), borrow("CT-SBX", "CT-SO_clp"));
        assert!(error.contains("SBX"), "{error}");
        refused(OplsAaTypifier::oplsaa(), Analogy::clp().into());
        let error = refused(OplsAaTypifier::oplsaa(), Parmchk::new().into());
        assert!(error.contains("GAFF"), "{error}");
    }

    /// The table's rows come first: a term one covers does not take a row
    /// declared for it.
    #[test]
    fn a_published_term_borrows_nothing() {
        let borrow = Analogy::new([("NB_clp-SB_clp", "CT-SO_clp")]).unwrap();
        let mol = typed_with(borrow, TFSI);
        assert!(mol.bonds().all(|(_, t)| t.props.get("estimated").is_none()));
    }

    /// The anion's S-N-S written with either resonance form, and a ring
    /// written aromatic or Kekulé, type alike.
    #[test]
    fn a_resonance_form_does_not_change_the_types() {
        assert_eq!(
            atom_types(&typed(TFSI)),
            [
                "F1", "CBT", "F1", "F1", "SBT", "OBT", "OBT", "NBT", "SBT", "OBT", "OBT", "CBT",
                "F1", "F1", "F1"
            ]
        );
        assert_eq!(
            atom_types(&typed("FC(F)(F)S(=O)([O-])=NS(=O)(=O)C(F)(F)F")),
            atom_types(&typed(TFSI))
        );
        let ring = ["C1", "NA", "CW", "CW", "NA", "C1", "CR"];
        for smiles in ["Cn1cc[n+](C)c1", "CN1C=C[N+](C)=C1", "C[N+]1=CN(C)C=C1"] {
            let types = atom_types(&typed(smiles));
            let count = |t: &str| types.iter().filter(|x| *x == t).count();
            for t in ring {
                assert_eq!(
                    count(t),
                    ring.iter().filter(|x| **x == t).count(),
                    "{smiles} {t}"
                );
            }
            assert_eq!(
                [count("HCR"), count("HCW"), count("H1")],
                [1, 2, 6],
                "{smiles}"
            );
        }
    }

    /// `il.ff` 2026/12/02, hand-copied (kJ/mol, Å, `k/2 x²`):
    ///
    /// ```text
    /// NB   SB    harm   1.570   3137.0
    /// SB   NB   SB    harm   125.6    671.0
    /// SB   NB   SB   CF   opls   32.7730  -10.4200   -3.1950    0.0000
    /// NBT   NB   14.000  -0.66  lj    3.25   0.71128
    /// ```
    #[test]
    fn rows_are_the_published_ones() {
        assert_close(
            &row_kj("bond", "harmonic", "NB_clp-SB_clp", &["k"]),
            &[3137.0 / 2.0],
            "NB-SB",
        );
        assert_close(
            &row_kj("angle", "harmonic", "SB_clp-NB_clp-SB_clp", &["k"]),
            &[671.0 / 2.0],
            "SB-NB-SB",
        );
        assert_close(
            &row_kj(
                "dihedral",
                "opls",
                "SB_clp-NB_clp-SB_clp-CF_clp",
                &["k1", "k2", "k3", "k4"],
            ),
            &[32.773, -10.42, -3.195, 0.0],
            "SB-NB-SB-CF",
        );
        assert_close(
            &row_kj("pair", "lj/cut", "NBT", &["epsilon"]),
            &[0.71128],
            "NBT",
        );
    }

    /// The zwitterion's groups meet as designed: the ammonium's second carbon
    /// is the ester's OCH2, the propyl's last carbon the sulfonylimide's.
    #[test]
    fn a_zwitterion_takes_each_group_from_its_own_table() {
        assert_eq!(
            atom_types(&typed_with(Analogy::clp(), ZWITTERION))[..24],
            [
                "opls_135", "opls_137", "opls_135", "opls_465", "opls_466", "opls_467", "C2E",
                "C1", "N4", "C1", "C1", "C1", "C2", "CSB", "SBT", "OBT", "OBT", "NBT", "SBT",
                "OBT", "OBT", "CBT", "F1", "F1"
            ]
        );
    }

    /// The terms of the zwitterion no table publishes, and no others, are
    /// marked estimated and unscored, with the numbers of the row they name.
    #[test]
    fn borrowed_terms_are_marked_and_equal_their_analog() {
        let mol = typed_with(Analogy::clp(), ZWITTERION);
        let marked: BTreeSet<(String, String)> = mol
            .bonds()
            .map(|(_, t)| t.props.clone())
            .chain(mol.angles().map(|(_, t)| t.props.clone()))
            .chain(mol.dihedrals().map(|(_, t)| t.props.clone()))
            .filter(|p| p.get("estimated").is_some())
            .map(|p| {
                let text = |k: &str| match p.get(k) {
                    Some(molrs::core::PropValue::Str(s)) => s.clone(),
                    other => panic!("{k}: {other:?}"),
                };
                assert_eq!(text("estimate_method"), "analogy");
                assert!(p.get("estimate_penalty").is_none());
                (text("type"), text("estimate_analog"))
            })
            .collect();
        let want = [
            ("CT-SB_clp", "CT-SO_clp"),
            ("CT-CT-SB_clp", "CT-CT-SO_clp"),
            ("HC-CT-SB_clp", "HC-CT-SO_clp"),
            ("CT-SB_clp-OB_clp", "CT-SO_clp-OS_clp"),
            ("NB_clp-SB_clp-CT", "NB_clp-SB_clp-CF_clp"),
            ("OB_clp-SB_clp-CT-HC", "OS_clp-SO_clp-CT-HC"),
            ("OB_clp-SB_clp-CT-CT", "OS_clp-SO_clp-CT-CT"),
            ("SB_clp-CT-CT-HC", "SO_clp-CT-CT-HC"),
            ("SB_clp-CT-CT-CT", "SO_clp-CT-CT-CT"),
            ("NB_clp-SB_clp-CT-HC", "NB_clp-SB_clp-CF_clp-FB_clp"),
            ("NB_clp-SB_clp-CT-CT", "NB_clp-SB_clp-CF_clp-CF_clp"),
            ("SB_clp-NB_clp-SB_clp-CT", "SB_clp-NB_clp-SB_clp-CF_clp"),
            ("NT_clp-CT-C2E-OS", "N3-CT-CT-OS"),
        ]
        .map(|(t, a)| (t.to_owned(), a.to_owned()));
        assert_eq!(marked, BTreeSet::from(want));
        // SO-CT 1970 kJ/mol/Å², `k/2 x²`.
        let k = mol
            .bonds()
            .find(|(_, t)| t.props.get("type") == Some(&"CT-SB_clp".into()))
            .and_then(|(_, t)| t.props.get_f64("k"))
            .unwrap();
        assert_close(&[k * KCAL_TO_KJ.get()], &[985.0], "CT-SB");
    }

    /// A molecule with no ion is typed as `oplsaa` types it, atom for atom and
    /// term for term.
    #[test]
    fn a_molecule_without_an_ion_is_typed_by_opls_alone() {
        for smiles in [
            "CC(C)NCC(O)COc1ccc(CC(N)=O)cc1",
            "COc1ccc2[nH]cc(CCN(C)C)c2c1",
            "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
            "CCOC(=O)C(C)CC(C)C(=O)OCC",
            "COCCOCCOC",
            "CS(=O)C",
            "CC#N",
            "Cn1ccnc1",
            "FC(F)(F)CC",
        ] {
            let mol = molecule(smiles);
            let by = |t: OplsAaTypifier| {
                Typing::new(t.with_missing(MissingPolicy::Skip).unwrap())
                    .typify(&mol)
                    .unwrap()
            };
            let (opls, clp) = (by(OplsAaTypifier::oplsaa()), by(OplsAaTypifier::clp()));
            assert_eq!(atom_types(&clp), atom_types(&opls), "{smiles}");
            assert_eq!(bonded_types(&clp), bonded_types(&opls), "{smiles}");
        }
    }

    /// Ions whose charges CL&P does not state are refused by name rather than
    /// typed with a fractional net charge: cholinium, a benzyl arm, a branched
    /// second carbon, an ammonioacetate ester, two ammoniums sharing a second
    /// carbon, hexafluorophosphate, perfluorobutyl.
    #[test]
    fn an_ion_outside_the_tables_is_refused() {
        for smiles in [
            "C[N+](C)(C)CCO",
            "C[N+](C)(C)Cc1ccccc1",
            "C[N+](C)(C)CC(C)C",
            "C[N+](C)(C)CC(=O)OC",
            "C[N+](C)(C)CCC[N+](C)(C)C",
            "C[N+](C)(C)CCS(=O)(=O)[O-]",
            "F[P-](F)(F)(F)(F)F",
            "FC(F)(F)C(F)(F)C(F)(F)C(F)(F)S(=O)(=O)[N-]S(=O)(=O)C(F)(F)F",
        ] {
            refusal(smiles);
        }
    }

    /// A phenyl sulfonylimide types atom by atom but has no published
    /// ring-to-sulfur terms: the error names every one, not the first.
    #[test]
    fn the_error_names_every_missing_term() {
        let err = refusal("c1ccccc1S(=O)(=O)[N-]S(=O)(=O)C(F)(F)F").to_string();
        for term in [
            "SBT-opls_145",
            "OBT-SBT-opls_145",
            "NBT-SBT-opls_145",
            "SBT-opls_145-opls_145",
        ] {
            assert!(err.contains(&format!("for {term}")), "{term}: {err}");
        }
    }
}
