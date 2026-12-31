//! The improper torsions of the trigonal centres.
//!
//! OPLS-AA keeps a planar centre planar with one `k(1 + cos(2φ − 180°))` whose
//! atoms are written with the centre third ([`OPLSAA_IMPROPERS`](crate::ff::params::OPLSAA_IMPROPERS)).
//! A row is read in that order only. φ turns about the j–k bond, so which
//! neighbour stands in slot j changes the energy of a bent centre, while i and l
//! may be exchanged. The row decides it where its classes tell the neighbours
//! apart, and [`Place`] where they do not.

use std::collections::HashMap;

use molrs::core::{Atomistic, NeighborKinds, NodeId};

use crate::ff::typifier::Annotation;
use crate::ff::typifier::specificity::{AtomKeys, ordered_score};
use crate::perceive::perceive_rings;

use super::assign::{Candidate, CandidateTables};

/// The orders of three neighbours in slots i, j, l.
const ORDERS: [[usize; 3]; 6] = [
    [0, 1, 2],
    [0, 2, 1],
    [1, 0, 2],
    [1, 2, 0],
    [2, 0, 1],
    [2, 1, 0],
];

/// Where a neighbour goes among those a row does not tell apart: ring
/// neighbours before substituents, hydrogens last, then the lower atomic number,
/// then the lower atom index.
type Place = (bool, bool, u8, usize);

/// A neighbour of a centre: its atom, the names a row may know it by, and its
/// [`Place`].
struct Neighbour<'a> {
    atom: NodeId,
    keys: AtomKeys<'a>,
    place: Place,
}

/// The improper of every centre with three neighbours that a row of `tables`
/// covers, in atom order: the atoms as the row orders them, and its type.
///
/// A centre no row covers has none. A centre is passed over when it or a
/// neighbour is not in `types`.
pub(super) fn impropers(
    graph: &Atomistic,
    types: &HashMap<NodeId, String>,
    tables: &CandidateTables,
) -> Vec<([NodeId; 4], Annotation)> {
    if tables.impropers.is_empty() {
        return Vec::new();
    }
    let rings = perceive_rings(graph);
    let index: HashMap<NodeId, usize> = graph
        .atoms()
        .enumerate()
        .map(|(at, (id, _))| (id, at))
        .collect();
    let neighbours_of = |centre: NodeId| -> Option<[Neighbour; 3]> {
        graph
            .neighbors(centre, NeighborKinds::BONDS)
            .map(|(atom, bond)| {
                let z = graph.get_atom(atom).ok()?.atomic_number()?;
                Some(Neighbour {
                    atom,
                    keys: tables.names().keys(types.get(&atom)?),
                    place: (!rings.is_bond_in_ring(bond), z == 1, z, index[&atom]),
                })
            })
            .collect::<Option<Vec<_>>>()?
            .try_into()
            .ok()
    };
    graph
        .atoms()
        .filter_map(|(centre, _)| {
            let keys = tables.names().keys(types.get(&centre)?);
            let neighbours = neighbours_of(centre)?;
            let (row, [i, j, l]) = best(&tables.impropers, keys, &neighbours)?;
            let atom = |n: usize| neighbours[n].atom;
            Some(([atom(i), atom(j), centre, atom(l)], row.annotation()))
        })
        .collect()
}

/// The row that fits `centre` and its `neighbours` best and the neighbours'
/// order in slots i, j, l: the highest `(score, layer)`, then the first by
/// [`Place`], then the earlier row.
fn best<'t>(
    rows: &'t [Candidate],
    centre: AtomKeys,
    neighbours: &[Neighbour; 3],
) -> Option<(&'t Candidate, [usize; 3])> {
    let fits = rows.iter().flat_map(|row| {
        ORDERS.iter().filter_map(move |&order| {
            let [i, j, l] = order.map(|n| neighbours[n].keys);
            let score = ordered_score(&row.pattern, &[i, j, centre, l])?;
            let places = order.map(|n| neighbours[n].place);
            Some(((score, row.layer), places, row, order))
        })
    });
    fits.reduce(|won, next| {
        if next.0 > won.0 || (next.0 == won.0 && next.1 < won.1) {
            next
        } else {
            won
        }
    })
    .map(|(_, _, row, order)| (row, order))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ff::compile::PotentialCompiler;
    use crate::ff::forcefield::ForceField;
    use crate::ff::potential::fixtures::OneShot;
    use crate::ff::typifier::{Analogy, MissingPolicy, OplsAaTypifier, Typing};
    use molrs::core::{Element, keys};

    /// kJ/mol → kcal/mol, the unit of the numbers below as GROMACS prints them.
    const KJ: f64 = 1.0 / 4.184;

    /// An improper: its atoms by index, in the stored order, and its `k`.
    type Term = ([usize; 4], f64);

    fn molecule(smiles: &str) -> Atomistic {
        let mol = crate::io::smiles::SmilesIr::parse(smiles)
            .unwrap()
            .to_atomistic()
            .unwrap();
        crate::perceive::add_hydrogens(&mol).unwrap()
    }

    /// Every improper: the atom indices in the stored order, and `k`.
    fn impropers_of(mol: &Atomistic) -> Vec<Term> {
        let index: HashMap<NodeId, usize> = mol
            .atoms()
            .enumerate()
            .map(|(n, (id, _))| (id, n))
            .collect();
        mol.impropers()
            .map(|(_, term)| {
                assert_eq!(term.props.get_f64("periodicity"), Some(2.0));
                assert_eq!(term.props.get_f64("phase"), Some(180.0));
                (
                    std::array::from_fn(|n| index[&term.nodes[n]]),
                    term.props.get_f64("k").unwrap(),
                )
            })
            .collect()
    }

    /// The impropers of `smiles`, whose every other term is published.
    fn typed(typifier: OplsAaTypifier, smiles: &str) -> Vec<Term> {
        let mol = Typing::new(typifier)
            .typify(&molecule(smiles))
            .unwrap_or_else(|e| panic!("{smiles}: {e}"));
        impropers_of(&mol)
    }

    fn assert_terms(smiles: &str, got: &[Term], want: &[Term]) {
        let atoms = |terms: &[Term]| terms.iter().map(|t| t.0).collect::<Vec<_>>();
        assert_eq!(atoms(got), atoms(want), "{smiles}");
        for (g, w) in got.iter().zip(want) {
            assert!((g.1 - w.1).abs() < 1e-9, "{smiles} {:?}: k {}", g.0, g.1);
        }
    }

    /// Atoms are the heavy atoms as written, then the hydrogens of each in
    /// turn. `ffbonded.itp` (kJ/mol): O_C_X_Y 43.932, Z_N_X_Y 4.184,
    /// Z_CM_X_Y 62.76, Z_CA_X_Y 4.6024, X_NO_ON_NO 43.932.
    #[test]
    fn each_trigonal_centre_takes_the_macro_of_its_class() {
        let (o_c, z_n, z_cm, z_ca) = (43.932 * KJ, 4.184 * KJ, 62.76 * KJ, 4.6024 * KJ);
        let ring: Vec<Term> = (0..6)
            .map(|c| {
                let (a, b) = ((c + 1) % 6, (c + 5) % 6);
                ([a.min(b), a.max(b), c, c + 6], z_ca)
            })
            .collect();
        let cases: [(&str, Vec<Term>); 8] = [
            // The ester carbon: alkyl C, ester O, C, carbonyl O.
            ("CCOC(=O)C", vec![([5, 2, 3, 4], o_c)]),
            // The amide carbon as ASN's CB ND2 CG OD1; its N as CG HD21 ND2 HD22.
            ("CC(=O)N", vec![([0, 3, 1, 2], o_c), ([1, 7, 3, 8], z_n)]),
            // The peptide N: -C CA N H.
            ("CC(=O)NC", vec![([0, 3, 1, 2], o_c), ([1, 4, 3, 8], z_n)]),
            // The carbonyl C goes first though the methyls come before it.
            (
                "CN(C)C(=O)C",
                vec![([3, 0, 1, 2], z_n), ([5, 1, 3, 4], o_c)],
            ),
            // The acid as GLUH's CG OE1 CD OE2, the hydroxyl O last.
            ("CC(=O)O", vec![([0, 2, 1, 3], o_c)]),
            ("CC(=O)C", vec![([0, 3, 1, 2], o_c)]),
            ("C=C", vec![([1, 2, 0, 3], z_cm), ([0, 4, 1, 5], z_cm)]),
            ("c1ccccc1", ring),
        ];
        for (smiles, want) in cases {
            assert_terms(smiles, &typed(OplsAaTypifier::oplsaa(), smiles), &want);
        }
    }

    /// Toluene's substituent is last, as PHE's `CD1 CD2 CG CB`, although the
    /// methyl carbon is atom 0.
    #[test]
    fn a_ring_substituent_stands_last() {
        let got = typed(OplsAaTypifier::oplsaa(), "Cc1ccccc1");
        assert_eq!(got[0].0, [2, 6, 1, 0]);
        assert_eq!(got.len(), 6);
    }

    /// Biphenyl's joining carbons see three carbons of one class: the two of
    /// their own ring come first, the other ring's last.
    #[test]
    fn the_neighbours_of_the_own_ring_stand_first() {
        let skip = OplsAaTypifier::oplsaa()
            .with_missing(MissingPolicy::Skip)
            .unwrap();
        let got = typed(skip, "c1ccccc1-c1ccccc1");
        assert_eq!(got.len(), 12);
        assert_eq!([got[5].0, got[6].0], [[0, 4, 5, 6], [7, 11, 6, 5]]);
    }

    /// Three neighbours alone do not make a term: an amine N has no row, and
    /// that is no error under the default policy.
    #[test]
    fn a_centre_without_a_row_has_no_improper_and_is_no_error() {
        for smiles in ["CN(C)C", "CCN", "CCO", "CC#N"] {
            assert_eq!(typed(OplsAaTypifier::oplsaa(), smiles), [], "{smiles}");
        }
        for smiles in [
            "[Li+]",
            "FC(F)(F)S(=O)(=O)[N-]S(=O)(=O)C(F)(F)F",
            "CCCC[N+](C)(C)CC",
        ] {
            assert_eq!(typed(OplsAaTypifier::clp(), smiles), [], "{smiles}");
        }
    }

    /// `il.ff` (kJ/mol, `V2/2`): CR CW NA CT 8.3680, NA NA CR HA and
    /// NA CW CW HA 9.2048. Atoms: C0 N1 C2 C3 N4 C5 C6, C6 between the N.
    #[test]
    fn the_imidazolium_ring_takes_the_rows_of_il_ff() {
        let (n, c) = (8.3680 / 2.0 * KJ, 9.2048 / 2.0 * KJ);
        let smiles = "Cn1cc[n+](C)c1";
        assert_terms(
            smiles,
            &typed(OplsAaTypifier::clp(), smiles),
            &[
                ([6, 2, 1, 0], n),
                ([1, 3, 2, 10], c),
                ([4, 2, 3, 11], c),
                ([6, 3, 4, 5], n),
                ([1, 4, 6, 15], c),
            ],
        );
    }

    /// One per ester, none at the amine, the ammonium or the sulfonylimide.
    #[test]
    fn a_polymer_unit_has_one_improper_per_ester() {
        for smiles in [
            "CC(C)C(=O)OCCN(C)C",
            "CC(C)C(=O)OCC[N+](C)(C)CCCS(=O)(=O)[N-]S(=O)(=O)C(F)(F)F",
        ] {
            let typifier = OplsAaTypifier::clp().with_missing(Analogy::clp()).unwrap();
            let got = typed(typifier, smiles);
            assert_terms(smiles, &got, &[([1, 5, 3, 4], 43.932 * KJ)]);
        }
    }

    /// An improper already on the molecule is replaced, and typing the typed
    /// molecule again adds none.
    #[test]
    fn typing_twice_leaves_one_improper() {
        let typifier = || Typing::new(OplsAaTypifier::oplsaa());
        let once = typifier().typify(&molecule("CC(=O)C")).unwrap();
        let twice = typifier().typify(&once).unwrap();
        assert_eq!(impropers_of(&twice), impropers_of(&once));
    }

    /// Under `Skip` a centre with an untyped neighbour is passed over.
    #[test]
    fn an_untyped_neighbour_leaves_the_centre_without_one() {
        let mut mol = molecule("CC(=O)C");
        let methyl = mol.atoms().next().unwrap().0;
        mol.set_atom(methyl, keys::ATOMIC_NUMBER, Element::Si)
            .unwrap();
        let skip = OplsAaTypifier::oplsaa()
            .with_missing(MissingPolicy::Skip)
            .unwrap();
        let typed = Typing::new(skip).typify(&mol).unwrap();
        assert_eq!(typed.impropers().count(), 0);
    }

    /// Acetone with its carbonyl O at height `z` over the plane of the three
    /// carbons; the hydrogens stay where they are put.
    fn acetone(z: f64) -> Atomistic {
        let mut mol = molecule("CC(=O)C");
        let xyz = [
            [-1.3, -0.75, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 1.2, z],
            [1.3, -0.75, 0.0],
            [-2.1, 0.0, 0.0],
            [-1.4, -1.4, 0.9],
            [-1.4, -1.4, -0.9],
            [2.1, 0.0, 0.0],
            [1.4, -1.4, 0.9],
            [1.4, -1.4, -0.9],
        ];
        let ids: Vec<NodeId> = mol.atoms().map(|(id, _)| id).collect();
        assert_eq!(ids.len(), xyz.len());
        for (id, at) in ids.into_iter().zip(xyz) {
            for (key, value) in [keys::X, keys::Y, keys::Z].into_iter().zip(at) {
                mol.set_atom(id, key, value).unwrap();
            }
        }
        mol
    }

    /// The energy of the improper style alone, kcal/mol.
    fn improper_energy(mol: &Atomistic) -> f64 {
        let mut typing = Typing::new(OplsAaTypifier::oplsaa());
        let typed = typing.typify(mol).unwrap();
        let mut only = ForceField::new("impropers");
        only.set_units("real");
        for style in typing.forcefield().get_styles("improper") {
            let target = only
                .def_style("improper", style.name(), style.params().clone())
                .unwrap();
            for (name, ends, params) in style.type_rows() {
                target.def_type(name, &ends, params.clone()).unwrap();
            }
        }
        let frame = typed.to_frame().unwrap();
        let potential = PotentialCompiler::new(&only).compile(&frame).unwrap();
        let coords: Vec<f64> = mol
            .atoms()
            .flat_map(|(_, a)| [keys::X, keys::Y, keys::Z].map(|k| a.get_f64(k).unwrap()))
            .collect();
        potential.energy_at(&coords)
    }

    /// φ of (C0, C3, C1, O2) turns about C3–C1. With n₁ = b₁×b₂ and n₂ = b₂×b₃
    /// from the coordinates of [`acetone`]:
    /// b₁ = (2.6, 0, 0), b₂ = (-1.3, 0.75, 0), b₃ = (0, 1.2, z), so
    /// n₁ = (0, 0, 1.95), n₂ = (0.75 z, 1.3 z, -1.56) and
    /// cos²φ = 1.56² / (1.56² + 2.2525 z²). E = k(1 − cos 2φ) = 2k sin²φ.
    #[test]
    fn a_carbonyl_pushed_out_of_plane_costs_two_k_sin_squared() {
        assert!(improper_energy(&acetone(0.0)).abs() < 1e-12);
        for z in [0.2, -0.5] {
            let bent = 2.2525 * z * z;
            let want = 2.0 * 43.932 * KJ * bent / (1.56 * 1.56 + bent);
            let got = improper_energy(&acetone(z));
            assert!((got - want).abs() < 1e-9, "z = {z}: {got} vs {want}");
        }
    }
}
