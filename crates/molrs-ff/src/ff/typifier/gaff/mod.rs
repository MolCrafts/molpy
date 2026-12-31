//! GAFF / GAFF2 — a [`Typifier`] over the compiled `parm` tables.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::OnceLock;

use molrs::core::TypeName;
use molrs::core::keys;
use molrs::core::schema::block_names::{ANGLES, BONDS, DIHEDRALS, IMPROPERS};
use molrs::core::{Atomistic, NodeId, Props, Relation};

use crate::core::NeighborKinds;
use crate::core::constants::AMBER_COULOMB;
use crate::core::constants::VACUUM_DIELECTRIC;
use crate::core::constants::{AMBER_SCEE, AMBER_SCNB};
use crate::ff::forcefield::{DefError, ForceField};
use crate::ff::ir::{CombiningRule, Params, SpecialBonds};
use crate::ff::params::{
    GAFF, GAFF2, PARMCHK, ParmAngleRow, ParmBondRow, ParmDihedralRow, ParmImproperRow,
    ParmNonbondedRow, ParmTable, ParmType,
};
use crate::ff::typifier::estimate::{Estimate, Gap, Missing, Refusal, TypedMolecule};
use crate::ff::typifier::specificity::AtomNames;
use crate::ff::typifier::{Annotation, Annotations, TypeAssignment, Typifier, TypingError};
use crate::ff::typifier::{BondedTerm, EmpiricalSet, Estimator, MissingPolicy, set_impropers};

/// The non-bonded cutoff [`GaffTypifier`]'s force field declares, Å: the
/// 10 Å `cut` AMBER's `sander` / `pmemd` runs are conventionally set at.
pub const GAFF_CUTOFF: f64 = 10.0;

mod analog;
mod improper;
mod parmchk;
mod torsion;

/// Which AMBER `parm` table a door matches against.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GaffSet {
    /// `gaff.dat` — GAFF 1.81.
    Gaff,
    /// `gaff2.dat` — GAFF 2.
    Gaff2,
}

impl GaffSet {
    /// The compile-time table this set names.
    fn table(self) -> ParmTable {
        match self {
            Self::Gaff => GAFF,
            Self::Gaff2 => GAFF2,
        }
    }

    /// The name of this set's library, and so of every typing output seeded
    /// from it.
    fn name(self) -> &'static str {
        match self {
            Self::Gaff => "gaff",
            Self::Gaff2 => "gaff2",
        }
    }

    /// The empirical bond / angle constants that pair with this table.
    fn empirical(self) -> EmpiricalSet {
        match self {
            Self::Gaff => EmpiricalSet::Gaff,
            Self::Gaff2 => EmpiricalSet::Gaff2,
        }
    }

    /// This set's candidate library, built on first use and shared after.
    ///
    /// `gaff.dat` transcribes to some 5,900 candidate rows, and it is the *same*
    /// 5,900 rows for every molecule ever parameterised; rebuilding them per call
    /// cost more than the whole rest of the typing put together. The library is
    /// named after the set ([`name`](Self::name)).
    fn forcefield(self) -> &'static ForceField {
        static GAFF_LIBRARY: OnceLock<ForceField> = OnceLock::new();
        static GAFF2_LIBRARY: OnceLock<ForceField> = OnceLock::new();

        let cell = match self {
            Self::Gaff => &GAFF_LIBRARY,
            Self::Gaff2 => &GAFF2_LIBRARY,
        };
        cell.get_or_init(|| {
            let mut ff = candidate_forcefield(self.table());
            ff.name = self.name().to_owned();
            ff
        })
    }
}

/// Transcribe a whole `parm` table into a [`ForceField`] of candidate rows.
///
/// An input-free constructor over a compiled `ff/params` table: the one
/// definition result it can meet is the table's own, and
/// `tests::candidate_forcefield_defines_without_conflict` proves it `Ok` for
/// GAFF and GAFF2.
fn candidate_forcefield(table: ParmTable) -> ForceField {
    try_candidate_forcefield(table).expect(
        "GAFF/GAFF2 parm table defines without conflict — proved by \
         ff::typifier::gaff::tests::candidate_forcefield_defines_without_conflict",
    )
}

/// Declare AMBER nonbonded styles, masses and pair rows in real units.
/// GAFF and the Joung-Cheatham ion sets share these conventions.
pub(super) fn amber_nonbonded(table: ParmTable) -> Result<ForceField, DefError> {
    let mut ff = ForceField::new(table.name);
    // The AMBER tables are kcal/mol and Å (parm*.dat).
    ff.set_units("real");
    ff.set_special_bonds(SpecialBonds {
        lj: [0.0, 0.0, 1.0 / AMBER_SCNB],
        coul: [0.0, 0.0, 1.0 / AMBER_SCEE],
    });

    let atoms = ff.def_style("atom", "full", Params::new())?;
    for row in table.masses {
        atoms.def_type(row.atom_type, &[], Params::from_iter([("mass", row.mass)]))?;
    }

    // AMBER mixes Lennard-Jones by Lorentz–Berthelot; the style states it, as
    // the prmtop reader's does, rather than lean on the kernel's default.
    let mut lj_style = Params::from_iter([("cutoff", GAFF_CUTOFF)]);
    lj_style.set("mixing", CombiningRule::Arithmetic.name());
    let lj = ff.def_style("pair", "lj/cut", lj_style)?;
    for row in table.nonbonded {
        let name = table.name_of(row.atom_type);
        lj.def_type(
            name,
            &[name],
            Params::from_iter(lj_params(row).iter().copied()),
        )?;
    }
    // GAFF/AMBER uses the unbuffered Coulomb form. The constant is force-field
    // data (and differs measurably from CODATA and MMFF), while `delta = 0`
    // explicitly selects the unbuffered branch of the shared `coul/cut` kernel.
    ff.def_style(
        "pair",
        "coul/cut",
        Params::from_iter([
            ("coulomb", AMBER_COULOMB),
            ("dielectric", VACUUM_DIELECTRIC),
            ("delta", 0.0),
            ("cutoff", GAFF_CUTOFF),
        ]),
    )?;

    Ok(ff)
}

/// The fallible body of [`candidate_forcefield`].
///
/// Every row, wildcards and all, `X` filling a wildcard slot: the library is
/// what [`Typifier::source_forcefield`] hands out, and the output declares its styles.
///
/// The library declares AMBER's 1-4 handling — 1-2 / 1-3 excluded outright, 1-4
/// scaled by 1/SCNB = 1/2 (LJ) and 1/SCEE = 1/1.2 (Coulomb) — so every typing
/// output seeded from it carries the weights.
fn try_candidate_forcefield(table: ParmTable) -> Result<ForceField, DefError> {
    let mut ff = amber_nonbonded(table)?;

    let bonds = ff.def_style("bond", "harmonic", Params::new())?;
    for row in table.bonds {
        let ends = [row.i, row.j].map(|ty| table.name_of(ty));
        bonds.def_type(
            TypeName::join(&ends).map_err(DefError::Name)?.as_str(),
            &ends,
            Params::from_iter(bond_params(row).iter().copied()),
        )?;
    }

    let angles = ff.def_style("angle", "harmonic", Params::new())?;
    for row in table.angles {
        let ends = [row.i, row.j, row.k].map(|ty| table.name_of(ty));
        angles.def_type(
            TypeName::join(&ends).map_err(DefError::Name)?.as_str(),
            &ends,
            Params::from_iter(angle_params(row).iter().copied()),
        )?;
    }

    // The DIHE section writes one row per cosine term; a torsion is the whole group
    // of rows sharing a quartet, so the group is ONE candidate.
    let dihedrals = ff.def_style("dihedral", "periodic", Params::new())?;
    let mut groups: Vec<([Option<ParmType>; 4], Vec<&ParmDihedralRow>)> = Vec::new();
    for row in table.dihedrals {
        let slots = [row.i, row.j, row.k, row.l];
        match groups.iter_mut().find(|(seen, _)| *seen == slots) {
            Some((_, rows)) => rows.push(row),
            None => groups.push((slots, vec![row])),
        }
    }
    for (slots, rows) in &groups {
        let ends = slots.map(|slot| slot_name(&table, &slot));
        let params = dihedral_params(rows);
        dihedrals.def_type(
            TypeName::join(&ends).map_err(DefError::Name)?.as_str(),
            &ends,
            Params::from_iter(params.iter().cloned()),
        )?;
    }

    let impropers = ff.def_style("improper", "periodic", Params::new())?;
    for row in table.impropers {
        let ends = [row.i, row.j, row.k, row.l].map(|slot| slot_name(&table, &slot));
        impropers.def_type(
            TypeName::join(&ends).map_err(DefError::Name)?.as_str(),
            &ends,
            Params::from_iter(improper_params(row).iter().copied()),
        )?;
    }

    Ok(ff)
}

/// A row slot's atom-type name, or `X` where the file wrote a wildcard.
fn slot_name(table: &ParmTable, slot: &Option<ParmType>) -> &'static str {
    slot.map_or("X", |ty| table.name_of(ty))
}

/// One `NONBON` row as `lj/cut` params: ε as written, σ = 2·R\*/2^(1/6).
///
/// R\* is **half** the separation at the Lennard-Jones minimum, so the minimum
/// itself is `2·R*` and σ — where the potential crosses zero — is that over the
/// sixth root of two. Reading R\* as σ would inflate every radius by 78%.
///
/// A row with no van der Waals term (`ho`: R\* and ε both zero) is the
/// non-interacting type molrs writes for one everywhere, `σ = 1, ε = 0`
/// ([`lj_ab_to_sigma_epsilon`](crate::ff::potential::pair::lj_ab_to_sigma_epsilon),
/// which reads it from a prmtop's zero `A`/`B`): ε = 0 prices nothing, and σ
/// is non-zero so no consumer divides by zero.
fn lj_params(row: &ParmNonbondedRow) -> [(&'static str, f64); 2] {
    if row.epsilon == 0.0 || row.r_min_half == 0.0 {
        return [("epsilon", 0.0), ("sigma", 1.0)];
    }
    [
        ("epsilon", row.epsilon),
        ("sigma", 2.0 * row.r_min_half / 2f64.powf(1.0 / 6.0)),
    ]
}

/// One `BOND` row as candidate params, in molrs's convention: AMBER's
/// `E = K(r−r₀)²` is LAMMPS's `bond harmonic`, so `k = K`.
fn bond_params(row: &ParmBondRow) -> [(&'static str, f64); 2] {
    [("k", row.force_constant), ("r0", row.length)]
}

/// One `ANGLE` row as candidate params: `k = K`, θ₀ in degrees, as written.
fn angle_params(row: &ParmAngleRow) -> [(&'static str, f64); 2] {
    [("k", row.force_constant), ("theta0", row.angle_deg)]
}

/// The cosine terms of one torsion, in the `k{m}` / `periodicity{m}` / `phase{m}` encoding
/// [`dihedral::Periodic`](crate::ff::potential::dihedral::Periodic)
/// scans upward from `m = 1`. `k = PK / IDIVF`; phases in degrees.
///
/// The terms are numbered in one canonical order — by periodicity, then
/// phase, then `k` — whatever order the `.dat` rows list them in
/// (`ho-oh-c3-c3` writes its `n = 3` term first): the order the prmtop reader
/// numbers a torsion's terms in (`io::amber`'s `canonical_terms`), so one
/// torsion has one encoding wherever it was read.
fn dihedral_params(rows: &[&ParmDihedralRow]) -> Vec<(String, f64)> {
    let mut terms: Vec<(f64, f64, f64)> = rows
        .iter()
        .map(|row| {
            (
                f64::from(row.periodicity),
                row.phase_deg,
                row.barrier / f64::from(row.divisor),
            )
        })
        .collect();
    terms.sort_by(|a, b| {
        a.0.total_cmp(&b.0)
            .then(a.1.total_cmp(&b.1))
            .then(a.2.total_cmp(&b.2))
    });
    let mut out = Vec::with_capacity(terms.len() * 3);
    for (m, (periodicity, phase, k)) in terms.into_iter().enumerate() {
        let m = m + 1;
        out.push((format!("k{m}"), k));
        out.push((format!("periodicity{m}"), periodicity));
        out.push((format!("phase{m}"), phase));
    }
    out
}

/// [`dihedral_params`] with each row's phase rewritten onto `stored`
/// ([`TypeName::phase_for_stored_order`]). `authored` is the row's own
/// spelling, wildcards included; every term of one torsion shares it.
fn dihedral_params_for(
    rows: &[&ParmDihedralRow],
    authored: &[&str],
    stored: &[impl AsRef<str>],
) -> Vec<(String, f64)> {
    let stored_ref: Vec<&str> = stored.iter().map(AsRef::as_ref).collect();
    let adjusted: Vec<ParmDihedralRow> = rows
        .iter()
        .map(|row| ParmDihedralRow {
            phase_deg: TypeName::phase_for_stored_order(authored, &stored_ref, row.phase_deg),
            ..**row
        })
        .collect();
    let refs: Vec<&ParmDihedralRow> = adjusted.iter().collect();
    dihedral_params(&refs)
}

/// One `IMPROPER` row as candidate params. An improper's barrier is never divided.
fn improper_params(row: &ParmImproperRow) -> [(&'static str, f64); 3] {
    [
        ("k", row.barrier),
        ("periodicity", f64::from(row.periodicity)),
        ("phase", row.phase_deg),
    ]
}

/// What the table lacks for a molecule.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum MissingTerm {
    /// The table declares no such atom type: it has no `MASS` row.
    Mass(String),
    /// No `NONBON` row for this atom type. `gaff2.dat` has none for `ow` / `hw`:
    /// the water types take their Lennard-Jones parameters from a water model,
    /// not from the force field.
    Nonbonded(String),
    /// A bonded term the [`MissingPolicy`] refuses.
    Bonded(Refusal),
}

/// The term under the name of its `.dat` section.
impl std::fmt::Display for MissingTerm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Mass(t) => write!(f, "MASS {t}"),
            Self::Nonbonded(t) => write!(f, "NONBON {t}"),
            Self::Bonded(refused) => {
                let section = match refused.term {
                    BondedTerm::Bond(_) => "BOND",
                    BondedTerm::Angle(_) => "ANGLE",
                    BondedTerm::Dihedral(_) => "DIHE",
                    BondedTerm::Improper(_) => "IMPROPER",
                };
                write!(f, "{section} {refused}")
            }
        }
    }
}

/// Why a molecule could not be matched against a GAFF table. Reaches callers
/// as its `Display` text, through [`Typifier::assign`].
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum GaffError {
    /// An atom carries no [`keys::TYPE`] label: the molecule was never typed.
    Untyped {
        /// The atom's 0-based index in graph atom order.
        atom: usize,
    },
    /// The table lacks one or more of the molecule's terms, and nothing the
    /// caller allows fills them in.
    ///
    /// An atom type the table does not declare at all ([`MissingTerm::Mass`])
    /// short-circuits: every term touching it would be missing too, and listing
    /// them would bury the one fact that matters.
    Missing {
        /// The upstream table that was searched, e.g. `gaff.dat`.
        table: &'static str,
        /// Every such term, once, in a stable order.
        terms: Vec<MissingTerm>,
    },
    /// The graph could not be walked — a defect in the input.
    Malformed {
        /// What the graph layer said.
        detail: String,
    },
}

impl From<GaffError> for TypingError {
    fn from(err: GaffError) -> Self {
        let detail = err.to_string();
        match err {
            GaffError::Untyped { .. } | GaffError::Malformed { .. } => {
                TypingError::Malformed { detail }
            }
            GaffError::Missing { .. } => TypingError::MissingTerms { detail },
        }
    }
}

impl std::fmt::Display for GaffError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Untyped { atom } => {
                write!(f, "atom {atom} carries no `{}` label", keys::TYPE)
            }
            Self::Missing { table, terms } => {
                let listed: Vec<String> = terms.iter().map(ToString::to_string).collect();
                write!(
                    f,
                    "{table} has no parameters for {} term(s): {}",
                    terms.len(),
                    listed.join(", ")
                )
            }
            Self::Malformed { detail } => write!(f, "{detail}"),
        }
    }
}

impl std::error::Error for GaffError {}

/// The shared body of [`GaffTypifier`] and [`Gaff2Typifier`].
#[derive(Debug)]
struct GaffEngine {
    set: GaffSet,
    missing: Missing,
}

impl GaffEngine {
    fn new(set: GaffSet) -> Self {
        Self {
            set,
            missing: Missing::Error,
        }
    }

    fn with_missing(self, policy: MissingPolicy) -> Result<Self, TypingError> {
        let missing = match policy {
            MissingPolicy::Error => Missing::Error,
            MissingPolicy::Skip => Missing::Skip,
            MissingPolicy::Estimate(Estimator::Parmchk(options)) => {
                Missing::Estimate(Box::new(parmchk::ParmchkOver {
                    set: self.set,
                    options,
                }))
            }
            MissingPolicy::Estimate(Estimator::Analogy(analogy)) => {
                let types = self.set.table().masses.iter().map(|m| (m.atom_type, ""));
                let rows = analogy
                    .bind(self.set.forcefield(), AtomNames::new(types))
                    .map_err(TypingError::malformed)?;
                Missing::Estimate(Box::new(rows))
            }
        };
        Ok(Self { missing, ..self })
    }

    /// The body of [`Typifier::assign`], with the typed error.
    fn match_terms(&self, graph: &mut Atomistic) -> Result<TypeAssignment, GaffError> {
        let index = TableIndex::new(self.set.table());
        let type_of = index.intern_atoms(graph)?;
        let names: HashMap<NodeId, &'static str> = type_of
            .iter()
            .map(|(&atom, &ty)| (atom, index.name_of(ty)))
            .collect();

        // Topology first, so every positional vector below is read off the
        // graph `TypeAssignment::apply_to` stamps: angles and dihedrals
        // regenerated from the bond graph, impropers rebuilt as tleap does.
        graph
            .generate_topology(true, true, false, true, true)
            .map_err(malformed)?;
        let (order, neighbours) = neighbours_of(graph);
        let walk = improper::Walk {
            order: &order,
            neighbours: &neighbours,
            type_of: &names,
        };

        // What the table answers, and the terms it has no row of their own for.
        let mut gaps = Gaps::default();
        let bonds = resolve_block(graph.bonds().map(|(_, term)| term), &names, |t| {
            index.bond_type(t, &mut gaps)
        });
        let angles = resolve_block(graph.angles().map(|(_, term)| term), &names, |t| {
            index.angle_type(t, &mut gaps)
        });
        let dihedrals = resolve_block(graph.dihedrals().map(|(_, term)| term), &names, |t| {
            index.dihedral_type(t, &mut gaps)
        });
        let impropers = gaps.list.len();
        gaps.list
            .extend(improper::gaps(&walk, index.table, &PARMCHK));

        // An absent NONBON row is no bonded term: no policy fills it in.
        let used: BTreeSet<ParmType> = type_of.values().copied().collect();
        let mut lacking: Vec<MissingTerm> = used
            .iter()
            .filter(|&&ty| !index.nonbonded.contains(&ty))
            .map(|&ty| MissingTerm::Nonbonded(index.name_of(ty).to_owned()))
            .collect();
        let molecule = TypedMolecule {
            graph,
            type_of: &names,
        };
        let estimates = match self.missing.resolve(&molecule, &gaps.list) {
            Ok(estimates) => estimates,
            Err(refused) => {
                lacking.extend(refused.into_iter().map(MissingTerm::Bonded));
                Vec::new()
            }
        };
        if !lacking.is_empty() {
            return Err(GaffError::Missing {
                table: index.table.name,
                terms: lacking,
            });
        }

        let nodes = graph
            .atoms()
            .map(|(id, _)| {
                let ty = type_of[&id];
                vec![(
                    keys::TYPE.to_owned(),
                    Annotation::Type {
                        style: "full".to_owned(),
                        name: index.name_of(ty).to_owned(),
                        endpoints: Vec::new(),
                        params: Params::from_iter([(
                            "mass",
                            index.table.masses[usize::from(ty.0)].mass,
                        )]),
                    },
                )]
            })
            .collect();
        let mut m = TypeAssignment {
            nodes,
            ..TypeAssignment::default()
        };
        for (block, found) in [(BONDS, bonds), (ANGLES, angles), (DIHEDRALS, dihedrals)] {
            *m.link_mut(block) = found
                .into_iter()
                .map(|answer| {
                    let bonded = match answer {
                        Answer::Row(row) => Some(row),
                        Answer::Gap { at, wildcard } => estimates[at].clone().or(wildcard),
                    };
                    annotations(bonded)
                })
                .collect::<Result<_, _>>()?;
        }

        // The estimated impropers are tleap's frcmod.
        let frcmod: Vec<improper::Row> = gaps.list[impropers..]
            .iter()
            .zip(&estimates[impropers..])
            .filter_map(|(gap, estimate)| match (&gap.term, estimate) {
                (BondedTerm::Improper(types), Some(estimate)) => {
                    Some(improper::Row::frcmod(types, estimate).map_err(malformed))
                }
                _ => None,
            })
            .collect::<Result<_, _>>()?;
        let terms: Vec<_> = improper::impropers(&walk, &frcmod, index.table)
            .into_iter()
            .map(improper_annotation)
            .collect::<Result<_, _>>()?;
        *m.link_mut(IMPROPERS) = set_impropers(graph, terms).map_err(malformed)?;

        // A proper's phase is the phase of the oriented type. Perception left
        // the quartet at `j < k`; store that same orientation or the kernel
        // prices φ with the wrong sign.
        store_propers_in_type_order(graph, &type_of, &index)?;

        let library = self.set.forcefield();
        let used: HashSet<&str> = used.iter().map(|&ty| index.name_of(ty)).collect();
        m.declare_styles_of(library);
        m.add_pairs_among(library, &used);
        Ok(m)
    }
}

/// The two doors, one per table.
///
/// The variant is the class, never a flag, as MMFF's is
/// ([`mmff`](crate::ff::typifier::mmff)).
macro_rules! gaff_front_door {
    (
        $(#[$doc:meta])*
        $name:ident, $set:expr, $file:literal
    ) => {
        $(#[$doc])*
        #[derive(Debug)]
        pub struct $name(GaffEngine);

        impl $name {
            #[doc = concat!("A typifier over `", $file, "` that refuses a molecule the table does not cover.")]
            ///
            /// The library it reads is shared, so construction is free.
            pub fn new() -> Self {
                Self(GaffEngine::new($set))
            }

            /// Set what is done with a bonded term the table lacks: any
            /// [`MissingPolicy`], or a
            /// [`Parmchk`](crate::ff::typifier::Parmchk) or
            /// [`Analogy`](crate::ff::typifier::Analogy) as they are.
            ///
            /// # Errors
            ///
            /// [`TypingError::Malformed`] for an
            /// [`Analogy`](crate::ff::typifier::Analogy) that borrows a row the
            /// table does not have, or names an atom type it does not declare.
            pub fn with_missing(self, missing: impl Into<MissingPolicy>) -> Result<Self, TypingError> {
                Ok(Self(self.0.with_missing(missing.into())?))
            }
        }

        impl Default for $name {
            fn default() -> Self {
                Self::new()
            }
        }

        impl Typifier for $name {
            /// Match the bonded terms of a molecule whose atoms carry GAFF types.
            ///
            /// Angles and dihedrals are regenerated from the bond graph onto
            /// `graph`; impropers are rebuilt as tleap builds them, in AMBER's
            /// central-atom-third order. Atom order and bond order are read as
            /// antechamber reads a mol2 file's: they decide tleap's atom order
            /// and parmchk2's estimates, as they do in AmberTools.
            ///
            /// Atoms get `type` as a type under `atom/full` with the table's
            /// `mass`; every bond, angle, dihedral and improper gets `type` as
            /// a type under `bond/harmonic`, `angle/harmonic`,
            /// `dihedral/periodic` or `improper/periodic`. A bond, angle or
            /// dihedral is named by its atom types in
            /// [`TypeName::orient`](molrs::core::TypeName::orient)'s
            /// orientation (`c3-c3-oh-ho`, however the covering `.dat` row is
            /// written). A proper is stored in that same atom order, and its
            /// phase is the phase of that order: the covering row's, negated
            /// when the row is written the other way; a half-turn stays `180`.
            /// An improper is named by its types in AMBER's order; a dihedral's
            /// cosine terms are numbered by periodicity, then phase, then `k`.
            ///
            /// An estimated term has the same name, its params carry the
            /// provenance keys ([`Provenance`](crate::ff::typifier::Provenance)),
            /// and parmchk2's numbers are the frcmod's, at the precision it
            /// prints them. These are the names and numbers the prmtop reader
            /// gives a prmtop tleap built for the molecule, so the two force
            /// fields merge ([`ForceField::merge`]). Styles: every library
            /// style, in library order; `lj/cut` states `mixing = arithmetic`.
            /// Pairs: the library's `lj/cut` rows of the atom types used.
            ///
            /// # The bond `type` is the force field's
            ///
            /// Perception keeps its answer in its own
            /// [`BCC_BOND_TYPE`](molrs::core::keys::BCC_BOND_TYPE) prop, so the
            /// bond's [`keys::TYPE`] is free for the force-field type *name*
            /// (`c3-hc`), which `to_frame` writes to the `bonds` block's `type`
            /// column and every bonded kernel resolves its parameters by.
            ///
            /// # Errors
            ///
            /// An atom that carries no [`keys::TYPE`]; an atom type the table
            /// does not declare or gives no Lennard-Jones row; a bonded term
            /// the [`MissingPolicy`] refuses, listing **every** such term; a
            /// graph that cannot be walked.
            fn assign(&self, graph: &mut Atomistic) -> Result<TypeAssignment, TypingError> {
                Ok(self.0.match_terms(graph)?)
            }

            /// The candidate library: every row of the table (wildcards
            /// included) in molrs's units, the `atom/full`, `pair/lj/cut`,
            /// `pair/coul/cut`, `bond/harmonic`, `angle/harmonic`,
            /// `dihedral/periodic` and `improper/periodic` styles, and AMBER's
            /// special_bonds. Built once per table.
            fn source_forcefield(&self) -> &ForceField {
                self.0.set.forcefield()
            }
        }
    };
}

gaff_front_door! {
    /// The GAFF typifier: matches a molecule whose atoms already carry GAFF atom
    /// types against `gaff.dat` (GAFF 1.81).
    ///
    /// The atom types are what [`AtdTypifier`](crate::ff::typifier::AtdTypifier)
    /// with [`AtdParameterSet::Gff`](crate::ff::typifier::AtdParameterSet::Gff)
    /// assigns, or labels written by any other means; typing atoms is not this
    /// typifier's job. Run it through [`Typing`](crate::ff::typifier::Typing); its
    /// output holds the types the molecules typed so far assigned, under the AMBER
    /// 1-4 weights its library declares.
    ///
    /// # Example
    ///
    /// Methane, end to end — perceive + type atoms, match terms, evaluate:
    ///
    /// ```
    /// use molrs::core::Atomistic;
    /// use molrs::ff::compile::PotentialCompiler;
    /// use molrs::ff::typifier::Typing;
    /// use molrs::ff::typifier::{AtdParameterSet, AtdTypifier};
    /// use molrs::ff::typifier::GaffTypifier;
    /// use molrs::core::{Element, PropValue, keys};
    /// use molrs::props;
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let mut mol = Atomistic::new();
    /// let c = mol.add_atom(props! {
    ///     keys::ATOMIC_NUMBER => Element::C,
    ///     keys::X => 0.000,
    ///     keys::Y => 0.000,
    ///     keys::Z => 0.000,
    /// })?;
    /// for (x, y, z) in [
    ///     (0.629, 0.629, 0.629),
    ///     (-0.629, -0.629, 0.629),
    ///     (-0.629, 0.629, -0.629),
    ///     (0.629, -0.629, -0.629),
    /// ] {
    ///     let h = mol.add_atom(props! {
    ///         keys::ATOMIC_NUMBER => Element::H,
    ///         keys::X => x,
    ///         keys::Y => y,
    ///         keys::Z => z,
    ///     })?;
    ///     mol.add_bond(c, h, props! {})?;
    /// }
    ///
    /// // ATD types the atoms (perceiving the BCC bond types on the way through) …
    /// let labelled = Typing::new(AtdTypifier::new(AtdParameterSet::Gff)).typify(&mol)?;
    /// // … and GAFF matches the bonded terms of the labelled molecule.
    /// let mut gaff = Typing::new(GaffTypifier::new());
    /// let typed = gaff.typify(&labelled)?;
    /// let ff = gaff.forcefield();
    ///
    /// // Every bond's `type` is now the force field's NAME, not a perceived integer.
    /// let name = PropValue::Str("c3-hc".to_owned());
    /// for (_, bond) in typed.bonds() {
    ///     assert_eq!(bond.props.get(keys::TYPE), Some(&name));
    /// }
    ///
    /// // Typing generated the angles, dihedrals and special pairs with the types.
    /// let frame = typed.to_frame()?;
    /// assert!(frame.get("pairs").is_some());
    /// let potentials = PotentialCompiler::new(ff).compile(&frame)?;
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Terms the table lacks
    ///
    /// A term takes the row of its own atom types, in either orientation, or else
    /// the wildcard row that covers it (`X-c3-c3-X`). What neither covers is
    /// missing, and [`with_missing`](Self::with_missing) says what is done with it.
    /// By default the molecule is refused and every missing term is named. With
    /// [`Parmchk`](crate::ff::typifier::Parmchk) the terms are estimated, and the
    /// result is what `antechamber` + `parmchk2` + `tleap` would build.
    ///
    /// An improper is missing where `PARMCHK.DAT` flags the central atom as planar
    /// and tleap would find no row for it. Elsewhere an improper exists where tleap
    /// finds a row, and nowhere else.
    ///
    /// The two answers differ on a few terms a wildcard row covers, because
    /// parmchk2 looks for a closer row first: an ester's `c3-o-c-os` improper is
    /// `X-X-c-o` (10.5 kcal/mol) from the table alone, and `c3-o-c-oh` (1.1) from
    /// parmchk2.
    ///
    /// # Units
    ///
    /// The table holds what `gaff.dat` says; the kernels want molrs's convention,
    /// which is LAMMPS's and, for every bonded term, AMBER's own: un-halved `K`,
    /// degrees. The candidate library ([`Typifier::source_forcefield`]) is the boundary
    /// between the two, and the only place a value changes:
    ///
    /// | upstream | molrs |
    /// |---|---|
    /// | `E = K(r−r₀)²` | `bond harmonic`, `k = K` |
    /// | `E = K(θ−θ₀)²`, θ₀ in degrees | `angle harmonic`, `k = K`, `theta0` in degrees |
    /// | phases in degrees | degrees |
    /// | one `PK` shared by `IDIVF` torsions | one `k` per torsion: `k = PK/IDIVF` |
    /// | R\*, half the LJ minimum separation | σ = 2·R\*/2^(1/6) |
    /// | an improper in AMBER's atom order, centre third | the same order (see [`improper::Periodic`](crate::ff::potential::improper::Periodic)) |
    GaffTypifier, GaffSet::Gaff, "gaff.dat"
}

gaff_front_door! {
    /// The GAFF 2 typifier: `gaff2.dat`, for the atom types
    /// [`AtdParameterSet::Gff2`](crate::ff::typifier::AtdParameterSet::Gff2)
    /// assigns.
    ///
    /// Everything but the table is as in [`GaffTypifier`]. The two tables do
    /// not share their atom types: `gaff2.dat` declares some (`cs`, `sq`, …)
    /// that `gaff.dat` has no row for at all.
    ///
    /// ```
    /// use molrs::ff::typifier::{Gaff2Typifier, Parmchk, Typifier};
    ///
    /// let typifier = Gaff2Typifier::new().with_missing(Parmchk::new()).unwrap();
    /// assert_eq!(typifier.source_forcefield().name, "gaff2");
    /// ```
    Gaff2Typifier, GaffSet::Gaff2, "gaff2.dat"
}

/// The atoms of `graph` in order, and each one's neighbours in bond order.
fn neighbours_of(graph: &Atomistic) -> (Vec<NodeId>, Vec<Vec<NodeId>>) {
    let order: Vec<NodeId> = graph.atoms().map(|(id, _)| id).collect();
    let neighbours = order
        .iter()
        .map(|&atom| {
            graph
                .neighbors(atom, NeighborKinds::BONDS)
                .map(|(n, _)| n)
                .collect()
        })
        .collect();
    (order, neighbours)
}

/// How the table answers one bonded term.
#[derive(Debug, Clone)]
enum Answer {
    /// The row of the term's own types.
    Row(Estimate),
    /// No such row: the term's place among the gaps, and the type a wildcard
    /// row gives it.
    Gap {
        at: usize,
        wildcard: Option<Estimate>,
    },
}

/// The terms of a molecule with no row of their own types, each once.
#[derive(Default)]
struct Gaps {
    list: Vec<Gap>,
}

impl Gaps {
    fn answer(&mut self, term: BondedTerm, wildcard: Option<Estimate>) -> Answer {
        self.list.push(Gap {
            term,
            wildcard: wildcard.is_some(),
        });
        Answer::Gap {
            at: self.list.len() - 1,
            wildcard,
        }
    }
}

/// The answer for every term of a block, in block order. Terms of the same
/// types, read either way, share one.
fn resolve_block(
    terms: impl Iterator<Item = Relation>,
    names: &HashMap<NodeId, &'static str>,
    mut answer: impl FnMut(&[&'static str]) -> Answer,
) -> Vec<Answer> {
    let mut known: HashMap<Vec<&'static str>, Answer> = HashMap::new();
    terms
        .map(|term| {
            let types: Vec<&'static str> = term.nodes.iter().map(|id| names[id]).collect();
            let types = TypeName::orient(&types);
            match known.get(&types) {
                Some(found) => found.clone(),
                None => {
                    let found = answer(&types);
                    known.insert(types, found.clone());
                    found
                }
            }
        })
        .collect()
}

/// The annotations of one term: `type`, or nothing for a term left without one.
fn annotations(bonded: Option<Estimate>) -> Result<Annotations, GaffError> {
    bonded
        .map(|bonded| {
            Ok((
                keys::TYPE.to_owned(),
                bonded.annotation().map_err(malformed)?,
            ))
        })
        .into_iter()
        .collect()
}

/// Store each proper in the orientation its type name uses
/// ([`TypeName::orient`] of the query types). Perception emits `j < k`; a
/// quartet whose types read reversed is stored reversed, so the signed φ
/// the kernel prices is the φ of the type's phase. The relation sequence is
/// unchanged, which is the sequence the assignment's dihedral rows follow.
fn store_propers_in_type_order(
    graph: &mut Atomistic,
    type_of: &HashMap<NodeId, ParmType>,
    index: &TableIndex,
) -> Result<(), GaffError> {
    let ids: Vec<_> = graph.dihedral_ids().collect();
    let stored = graph.del_dihedrals(&ids).map_err(malformed)?;
    for rel in stored {
        let mut nodes = rel.nodes;
        let names: Vec<&str> = nodes.iter().map(|id| index.name_of(type_of[id])).collect();
        if TypeName::reads_reversed(&names) {
            nodes.reverse();
        }
        graph
            .add_dihedral(nodes[0], nodes[1], nodes[2], nodes[3], Props::new())
            .map_err(malformed)?;
    }
    Ok(())
}

/// One improper as the graph takes it: named by its four types in AMBER's
/// order, centre third.
fn improper_annotation(
    term: improper::ImproperTerm,
) -> Result<([NodeId; 4], Annotation), GaffError> {
    let bonded = Estimate {
        style: "periodic".to_owned(),
        ends: term.types.to_vec(),
        params: term.params,
        provenance: term.estimate,
    };
    Ok((term.atoms, bonded.annotation().map_err(malformed)?))
}

fn malformed(e: impl std::fmt::Display) -> GaffError {
    GaffError::Malformed {
        detail: e.to_string(),
    }
}

// ---------------------------------------------------------------------------
// The exact-match index
// ---------------------------------------------------------------------------

/// Exact-match lookups over one [`ParmTable`], built once per call.
///
/// Only rows with no wildcard slot are indexed. Keys are the table's own
/// [`ParmType`] indices — one byte each, so a bond key is two bytes and a
/// dihedral key four. They are stored in the row's own orientation and looked up
/// in both, which is sound precisely because the generator rejects a table that
/// holds both a term and its reverse.
struct TableIndex {
    table: ParmTable,
    /// Atom-type name -> its index. The only string keying in the whole path.
    names: HashMap<&'static str, ParmType>,
    /// The types with a `NONBON` row.
    nonbonded: HashSet<ParmType>,
    bonds: HashMap<[ParmType; 2], &'static ParmBondRow>,
    angles: HashMap<[ParmType; 3], &'static ParmAngleRow>,
    /// Every cosine term of a quartet, in file order.
    dihedrals: HashMap<[ParmType; 4], Vec<&'static ParmDihedralRow>>,
    /// The first row of each wildcard torsion `X-j-k-X`, by its inner pair.
    wildcards: HashMap<[ParmType; 2], usize>,
}

impl TableIndex {
    fn new(table: ParmTable) -> Self {
        let mut dihedrals: HashMap<[ParmType; 4], Vec<&'static ParmDihedralRow>> = HashMap::new();
        let mut wildcards = HashMap::new();
        for (at, row) in table.dihedrals.iter().enumerate() {
            match (row.i, row.j, row.k, row.l) {
                (Some(i), Some(j), Some(k), Some(l)) => {
                    dihedrals.entry([i, j, k, l]).or_default().push(row);
                }
                (None, Some(j), Some(k), None) => {
                    wildcards.entry([j, k]).or_insert(at);
                }
                _ => {}
            }
        }

        Self {
            table,
            names: table
                .masses
                .iter()
                .enumerate()
                .map(|(idx, row)| (row.atom_type, ParmType(idx as u8)))
                .collect(),
            nonbonded: table.nonbonded.iter().map(|r| r.atom_type).collect(),
            bonds: table.bonds.iter().map(|r| ([r.i, r.j], r)).collect(),
            angles: table.angles.iter().map(|r| ([r.i, r.j, r.k], r)).collect(),
            dihedrals,
            wildcards,
        }
    }

    /// Resolve every atom's label of `typed` to the table's [`ParmType`].
    ///
    /// Interning up front is what lets every later lookup key on a one-byte index
    /// rather than on a string. It is also the one check that short-circuits: an
    /// atom type the table never declares makes every term touching it missing,
    /// so reporting those terms as well would bury the actual fault.
    fn intern_atoms(&self, typed: &Atomistic) -> Result<HashMap<NodeId, ParmType>, GaffError> {
        let mut type_of = HashMap::new();
        let mut undeclared: BTreeSet<String> = BTreeSet::new();

        for (position, (id, atom)) in typed.atoms().enumerate() {
            let label = atom
                .get_str(keys::TYPE)
                .ok_or(GaffError::Untyped { atom: position })?;
            match self.names.get(label) {
                Some(&interned) => {
                    type_of.insert(id, interned);
                }
                None => {
                    undeclared.insert(label.to_owned());
                }
            }
        }

        if !undeclared.is_empty() {
            return Err(GaffError::Missing {
                table: self.table.name,
                terms: undeclared.into_iter().map(MissingTerm::Mass).collect(),
            });
        }
        Ok(type_of)
    }

    fn name_of(&self, ty: ParmType) -> &'static str {
        self.table.name_of(ty)
    }

    /// The bond type of the atom types `t`, as the table answers it.
    fn bond_type(&self, t: &[&'static str], gaps: &mut Gaps) -> Answer {
        let [i, j] = self.types(t);
        let row = self.bonds.get(&[i, j]).or_else(|| self.bonds.get(&[j, i]));
        match row {
            Some(row) => Answer::Row(from_row("harmonic", t, bond_params(row))),
            None => gaps.answer(BondedTerm::proper(t), None),
        }
    }

    /// The angle type of the atom types `t`, vertex in the middle.
    fn angle_type(&self, t: &[&'static str], gaps: &mut Gaps) -> Answer {
        let [i, j, k] = self.types(t);
        let row = self
            .angles
            .get(&[i, j, k])
            .or_else(|| self.angles.get(&[k, j, i]));
        match row {
            Some(row) => Answer::Row(from_row("harmonic", t, angle_params(row))),
            None => gaps.answer(BondedTerm::proper(t), None),
        }
    }

    /// The dihedral type of the atom types `t`: the row of all four, or the
    /// wildcard row of the inner pair, either with its phases those of `t`.
    fn dihedral_type(&self, t: &[&'static str], gaps: &mut Gaps) -> Answer {
        let [i, j, k, l] = self.types(t);
        let from_rows = |rows: &[&ParmDihedralRow]| {
            let authored = [&rows[0].i, &rows[0].j, &rows[0].k, &rows[0].l]
                .map(|slot| slot_name(&self.table, slot));
            from_row("periodic", t, dihedral_params_for(rows, &authored, t))
        };
        let own = self
            .dihedrals
            .get(&[i, j, k, l])
            .or_else(|| self.dihedrals.get(&[l, k, j, i]));
        if let Some(rows) = own {
            return Answer::Row(from_rows(rows));
        }
        let wildcard = self
            .wildcards
            .get(&[j, k])
            .or_else(|| self.wildcards.get(&[k, j]))
            .map(|&first| from_rows(&torsion::chain(self.table, first)));
        gaps.answer(BondedTerm::proper(t), wildcard)
    }

    /// The table's indices of `N` atom types it declares.
    fn types<const N: usize>(&self, names: &[&'static str]) -> [ParmType; N] {
        std::array::from_fn(|n| self.names[names[n]])
    }
}

/// The type a table row gives the atom types `ends`.
fn from_row<K: Into<String>>(
    style: &str,
    ends: &[&'static str],
    params: impl IntoIterator<Item = (K, f64)>,
) -> Estimate {
    Estimate {
        style: style.to_owned(),
        ends: ends.iter().map(|&e| e.to_owned()).collect(),
        params: Params::from_iter(params),
        provenance: None,
    }
}

#[cfg(test)]
mod tests {
    //! `Typing::typify` with a `GaffTypifier`, on hand-built molecules whose atom
    //! `type`s are stamped by hand. No ATD runs here: typing atoms is ATD's job,
    //! and this typifier starts from labels however they were written. Every
    //! expectation is read off the table by hand (`ff/params/gaff.rs`,
    //! `ff/params/gaff2.rs`), never captured from another program.

    use crate::props;
    use molrs::core::Element;
    use std::collections::{BTreeMap, BTreeSet};
    use std::sync::Arc;

    use molrs::core::Atomistic;
    use molrs::core::keys;

    use super::{
        Gaff2Typifier, GaffSet, GaffTypifier, angle_params, bond_params, try_candidate_forcefield,
    };
    use crate::ff::forcefield::ForceField;
    use crate::ff::ir::SpecialBonds;
    use crate::ff::typifier::{Analogy, MissingPolicy, Parmchk, Typifier, Typing};

    // -- fixtures ----------------------------------------------------------------

    /// Methane, `C` + 4 `H`, four C-H bonds and nothing else: no angle is
    /// written, so every angle the output holds was enumerated by the typifier.
    /// `h_types` are stamped on the hydrogens in order; `None` leaves that
    /// hydrogen without a `type`.
    fn methane(h_types: [Option<&str>; 4]) -> Atomistic {
        let mut mol = Atomistic::new();
        let c = mol
            .add_atom(props! { keys::ATOMIC_NUMBER => Element::C })
            .unwrap();
        mol.set_atom(c, keys::TYPE, "c3").expect("stamp c3");
        for h_type in h_types {
            let h = mol
                .add_atom(props! { keys::ATOMIC_NUMBER => Element::H })
                .unwrap();
            if let Some(label) = h_type {
                mol.set_atom(h, keys::TYPE, label).expect("stamp hc");
            }
            mol.add_bond(c, h, props! {}).expect("C-H bond");
        }
        mol
    }

    /// A two-atom molecule `a-b`, each atom stamped with its given type.
    fn diatomic((sym_a, type_a): (&str, &str), (sym_b, type_b): (&str, &str)) -> Atomistic {
        let mut mol = Atomistic::new();
        let a = mol
            .add_atom(props! { keys::ATOMIC_NUMBER => Element::by_symbol(sym_a).unwrap() })
            .unwrap();
        mol.set_atom(a, keys::TYPE, type_a).expect("stamp a");
        let b = mol
            .add_atom(props! { keys::ATOMIC_NUMBER => Element::by_symbol(sym_b).unwrap() })
            .unwrap();
        mol.set_atom(b, keys::TYPE, type_b).expect("stamp b");
        mol.add_bond(a, b, props! {}).expect("a-b bond");
        mol
    }

    /// Water `hw-ow-hw`: two O-H bonds, no angle written.
    fn water() -> Atomistic {
        let mut mol = Atomistic::new();
        let o = mol
            .add_atom(props! { keys::ATOMIC_NUMBER => Element::O })
            .unwrap();
        mol.set_atom(o, keys::TYPE, "ow").expect("stamp ow");
        for _ in 0..2 {
            let h = mol
                .add_atom(props! { keys::ATOMIC_NUMBER => Element::H })
                .unwrap();
            mol.set_atom(h, keys::TYPE, "hw").expect("stamp hw");
            mol.add_bond(o, h, props! {}).expect("O-H bond");
        }
        mol
    }

    /// GAFF with parmchk2's estimates.
    fn gaff_parmchk() -> Typing<GaffTypifier> {
        Typing::new(GaffTypifier::new().with_missing(Parmchk::new()).unwrap())
    }

    /// Per `(category, style)` of `ff`, the set of type names it defines;
    /// styles holding no type are left out.
    fn output_names(ff: &ForceField) -> BTreeMap<(String, String), BTreeSet<String>> {
        ff.styles()
            .iter()
            .filter_map(|s| {
                let names: BTreeSet<String> = s
                    .defs()
                    .collect_type_params()
                    .into_iter()
                    .map(|(name, _)| name)
                    .collect();
                (!names.is_empty()).then(|| ((s.category().to_owned(), s.name().to_owned()), names))
            })
            .collect()
    }

    fn names(list: &[&str]) -> BTreeSet<String> {
        list.iter().map(|s| (*s).to_owned()).collect()
    }

    // -- tests -------------------------------------------------------------------

    /// Hand-stamped methane (`c3`, 4 x `hc`) is covered by exact `gaff.dat`
    /// rows: MASS/NONBON `c3` and `hc`, BOND `c3-hc`, ANGLE `hc-c3-hc`. It has
    /// no torsion, and `c3` is sp3 with four neighbours, so no improper. The
    /// output holds exactly those types, each in the style GAFF defines it
    /// under, and nothing else.
    #[test]
    fn gaff_typing_hand_stamped_methane_outputs_exactly_its_types() {
        let mut typing = Typing::new(GaffTypifier::new());
        typing
            .typify(&methane([Some("hc"); 4]))
            .expect("hand-stamped methane is fully covered by gaff.dat");

        let key = |c: &str, s: &str| (c.to_owned(), s.to_owned());
        let expected = BTreeMap::from([
            (key("atom", "full"), names(&["c3", "hc"])),
            (key("pair", "lj/cut"), names(&["c3", "hc"])),
            (key("bond", "harmonic"), names(&["c3-hc"])),
            (key("angle", "harmonic"), names(&["hc-c3-hc"])),
        ]);
        assert_eq!(output_names(typing.forcefield()), expected);
    }

    /// The typifier types terms from atom labels it is handed; an atom that
    /// carries none cannot be matched and is an error, not a guess.
    #[test]
    fn gaff_typing_an_atom_without_a_type_is_an_error() {
        let mut typing = Typing::new(GaffTypifier::new());
        let result = typing.typify(&methane([Some("hc"), Some("hc"), Some("hc"), None]));
        assert!(
            result.is_err(),
            "an atom with no `type` must fail, got {result:?}"
        );
    }

    /// AMBER excludes 1-2 / 1-3 and scales 1-4 by 1/SCNB = 1/2 (LJ) and
    /// 1/SCEE = 1/1.2 (Coulomb). The library declares them, so the output a
    /// fresh `Typing` seeds from it carries them before any molecule is typed.
    #[test]
    fn gaff_typing_output_declares_the_amber_special_bonds() {
        let typing = Typing::new(GaffTypifier::new());
        let amber = SpecialBonds {
            lj: [0.0, 0.0, 0.5],
            coul: [0.0, 0.0, 1.0 / 1.2],
        };
        assert_eq!(typing.forcefield().special_bonds(), Some(&amber));
    }

    /// GAFF's pair styles are at AMBER's conventional 10 Å.
    #[test]
    fn gaff_declares_the_amber_cutoff() {
        let gaff = Gaff2Typifier::new();
        for name in ["lj/cut", "coul/cut"] {
            let style = crate::ff::typifier::Typifier::source_forcefield(&gaff)
                .get_style("pair", name)
                .unwrap();
            let cutoff = style.params().get("cutoff").and_then(|v| v.as_num());
            assert_eq!(cutoff, Some(super::GAFF_CUTOFF), "{name}");
        }
    }

    /// `gaff2.dat` declares `ow` and `hw` (MASS rows) but gives neither a NONBON
    /// row — the water types take their Lennard-Jones terms from a water model.
    /// Its BOND `ow-hw` and ANGLE `hw-ow-hw` rows exist. Both nonbonded misses
    /// are reported together, not just the first.
    #[test]
    fn gaff_typing_a_table_miss_lists_every_missing_term() {
        let mut typing = Typing::new(Gaff2Typifier::new());
        let err = typing
            .typify(&water())
            .expect_err("gaff2.dat has no NONBON row for ow or hw")
            .to_string();
        for term in ["NONBON ow", "NONBON hw"] {
            assert!(
                err.contains(term),
                "the error must list `{term}`, got: {err}"
            );
        }
    }

    /// `gaff.dat` has no BOND row for `hc-br` (no GAFF-typed molecule bonds H to
    /// Br), and parmchk2 finds no analog for one: it writes the bond with a zero
    /// length, `ATTN, need revision`. molrs reports it missing instead.
    #[test]
    fn a_bond_parmchk2_cannot_estimate_is_missing() {
        let mut typing = gaff_parmchk();
        let err = typing
            .typify(&diatomic(("H", "hc"), ("Br", "br")))
            .expect_err("parmchk2 has no analog for hc-br")
            .to_string();
        assert!(err.contains("BOND br-hc"), "{err}");
    }

    /// Caffeine under GAFF (antechamber's types, its bond order): parmchk2
    /// (AmberTools 26.1) writes `c -cc-na   68.700  123.270   same as
    /// c2-cc-na, penalty score=  2.6` — `c` → `c2` at an angle end costs
    /// `0.5·ba + 0.5·baf` of its `CORR` row (2.9, 2.3). The estimate says so.
    #[test]
    fn caffeines_c_cc_na_angle_is_parmchk2s_estimate() {
        let caffeine = molecule(
            &[
                ("C", "c3"),
                ("N", "na"),
                ("C", "cc"),
                ("N", "nd"),
                ("C", "cd"),
                ("C", "cc"),
                ("C", "c"),
                ("O", "o"),
                ("N", "n"),
                ("C", "c3"),
                ("C", "c"),
                ("O", "o"),
                ("N", "n"),
                ("C", "c3"),
                ("H", "h1"),
                ("H", "h1"),
                ("H", "h1"),
                ("H", "h5"),
                ("H", "h1"),
                ("H", "h1"),
                ("H", "h1"),
                ("H", "h1"),
                ("H", "h1"),
                ("H", "h1"),
            ],
            &[
                (0, 1),
                (1, 2),
                (2, 3),
                (3, 4),
                (4, 5),
                (1, 5),
                (5, 6),
                (6, 7),
                (6, 8),
                (8, 9),
                (8, 10),
                (10, 11),
                (10, 12),
                (4, 12),
                (12, 13),
                (0, 14),
                (0, 15),
                (0, 16),
                (2, 17),
                (9, 18),
                (9, 19),
                (9, 20),
                (13, 21),
                (13, 22),
                (13, 23),
            ],
        );
        let mut typing = gaff_parmchk();
        typing.typify(&caffeine).expect("caffeine types");
        let angles = params_of(typing.forcefield(), "angle");
        let estimated: Vec<_> = angles
            .iter()
            .filter(|(_, p)| p.get("estimated").and_then(|v| v.as_num()).is_some())
            .collect();
        assert_eq!(estimated.len(), 1, "{angles:?}");
        let (name, params) = estimated[0];
        // Named by its types alone; the estimate says so in its params.
        assert_eq!(name, "c-cc-na");
        assert_eq!(params.get("k").and_then(|v| v.as_num()), Some(68.7));
        assert_eq!(params.get("theta0").and_then(|v| v.as_num()), Some(123.27));
        assert_eq!(
            params.get("estimate_method").and_then(|v| v.as_text()),
            Some("analogy")
        );
        assert_eq!(
            params.get("estimate_analog").and_then(|v| v.as_text()),
            Some("c2-cc-na")
        );
        let penalty = params
            .get("estimate_penalty")
            .and_then(|v| v.as_num())
            .unwrap();
        assert!((penalty - 2.6).abs() < 1e-12, "{penalty}");
    }

    // -- the candidate library and its estimator ---------------------------------

    /// AMBER writes `E = K(r−r₀)²`; molrs's kernel writes `E = ½k(r−r₀)²`. The
    /// doubling belongs at this boundary, so a candidate row and an estimate
    /// drawn from it reach every consumer in one convention.
    #[test]
    fn bond_params_keep_ambers_force_constant() {
        let row = &GaffSet::Gaff.table().bonds[0];
        let params = bond_params(row);
        assert_eq!(params[0].0, "k", "the canonical key is `k`, not `k0`");
        assert_eq!(params[0].1, row.force_constant);
        assert!((params[1].1 - row.length).abs() < 1e-12);
    }

    /// Both shipped `parm` tables (GAFF, GAFF2) transcribe into a candidate
    /// force field without a conflict. `candidate_forcefield` `expect`s this
    /// result and names this test.
    #[test]
    fn candidate_forcefield_defines_without_conflict() {
        for set in [GaffSet::Gaff, GaffSet::Gaff2] {
            assert_eq!(
                try_candidate_forcefield(set.table()).err(),
                None,
                "{}",
                set.name()
            );
        }
    }

    #[test]
    fn angle_params_keep_the_constant_and_the_degrees() {
        let row = &GaffSet::Gaff.table().angles[0];
        let params = angle_params(row);
        assert_eq!(params[0].0, "k");
        assert_eq!(params[0].1, row.force_constant);
        assert_eq!(params[1].1, row.angle_deg);
    }

    // -- impropers and torsions as AmberTools builds them ----------------------

    /// A molecule of `(element, type)` atoms and `bonds` (in this order).
    fn molecule(atoms: &[(&str, &str)], bonds: &[(usize, usize)]) -> Atomistic {
        let mut mol = Atomistic::new();
        let ids: Vec<_> = atoms
            .iter()
            .map(|&(el, ty)| {
                let id = mol
                    .add_atom(props! { keys::ATOMIC_NUMBER => Element::by_symbol(el).unwrap() })
                    .unwrap();
                mol.set_atom(id, keys::TYPE, ty).expect("stamp type");
                id
            })
            .collect();
        for &(a, b) in bonds {
            mol.add_bond(ids[a], ids[b], props! {}).expect("bond");
        }
        mol
    }

    /// The params of every `category` type of `ff`, by name.
    fn params_of(ff: &ForceField, category: &str) -> BTreeMap<String, crate::ff::ir::Params> {
        ff.get_styles(category)
            .into_iter()
            .flat_map(|s| s.defs().collect_type_params())
            .collect()
    }

    fn ethylene() -> Atomistic {
        molecule(
            &[
                ("C", "c2"),
                ("C", "c2"),
                ("H", "ha"),
                ("H", "ha"),
                ("H", "ha"),
                ("H", "ha"),
            ],
            &[(0, 1), (0, 2), (0, 3), (1, 4), (1, 5)],
        )
    }

    /// Ethylene's two sp2 carbons: parmchk2 (AmberTools 26.1) writes
    /// `c2-ha-c2-ha 1.1 Same as X -X -ca-ha, penalty score= 47.1` under GAFF and
    /// `c2-ha-c2-ha 10.5 Same as X -X -cc-X , penalty score= 40.3` under GAFF2,
    /// whose 2.2.30 table added the `X -X -cc-X` row; tleap gives each carbon
    /// that improper.
    #[test]
    fn ethylene_impropers_are_parmchk2s_estimates() {
        let gaff = GaffTypifier::new().with_missing(Parmchk::new()).unwrap();
        let gaff2 = Gaff2Typifier::new().with_missing(Parmchk::new()).unwrap();
        for (typifier, k, analog, penalty) in [
            (
                Arc::new(gaff) as Arc<dyn Typifier + Send + Sync>,
                1.1,
                "X-X-ca-ha",
                47.1,
            ),
            (Arc::new(gaff2), 10.5, "X-X-cc-X", 40.3),
        ] {
            let mut typing = Typing::new(typifier);
            let typed = typing.typify(&ethylene()).expect("ethylene types");
            let set = &typing.forcefield().name;
            assert_eq!(typed.impropers().count(), 2, "{set}");
            let impropers = params_of(typing.forcefield(), "improper");
            assert_eq!(impropers.len(), 1, "{set}: {impropers:?}");
            let params = impropers.values().next().unwrap();
            assert_eq!(params.get("k").and_then(|v| v.as_num()), Some(k), "{set}");
            assert_eq!(
                params.get("estimate_analog").and_then(|v| v.as_text()),
                Some(analog)
            );
            let got = params
                .get("estimate_penalty")
                .and_then(|v| v.as_num())
                .unwrap();
            assert!((got - penalty).abs() < 1e-9, "{set}: {got}");
        }
    }

    /// `gaff.dat` writes `ho-oh-c3-c3`. Perception stores it with `j < k`, which
    /// is that spelling when the atoms are added in that order, and the reverse
    /// spelling when they are added as `c3-c3-oh-ho`. Both are stored as
    /// `c3-c3-oh-ho`: the type name's order, which is the order its phase
    /// belongs to.
    #[test]
    fn a_proper_is_stored_in_its_type_name_order() {
        let reversed = molecule(
            &[("H", "ho"), ("O", "oh"), ("C", "c3"), ("C", "c3")],
            &[(0, 1), (1, 2), (2, 3)],
        );
        let forward = molecule(
            &[("C", "c3"), ("C", "c3"), ("O", "oh"), ("H", "ho")],
            &[(0, 1), (1, 2), (2, 3)],
        );
        for mol in [reversed, forward] {
            let mut typing = Typing::new(GaffTypifier::new());
            let typed = typing
                .typify(&mol)
                .expect("ho-oh-c3-c3 is a gaff.dat torsion");
            let dihedrals: Vec<_> = typed.dihedrals().collect();
            assert_eq!(dihedrals.len(), 1);
            let labels: Vec<String> = dihedrals[0]
                .1
                .nodes
                .iter()
                .map(|&id| {
                    typed
                        .get_atom(id)
                        .unwrap()
                        .get_str(keys::TYPE)
                        .unwrap()
                        .to_owned()
                })
                .collect();
            assert_eq!(labels, ["c3", "c3", "oh", "ho"]);
        }
    }

    /// A covering row written the other way from the stored quartet negates a
    /// phase that is not a half-turn. `180` stays `180`, so a merge with a
    /// table that spells the half-turn positive still compares equal.
    #[test]
    fn dihedral_params_for_negates_a_phase_onto_the_stored_order() {
        let row = crate::ff::params::ParmDihedralRow {
            i: None,
            j: None,
            k: None,
            l: None,
            divisor: 1,
            barrier: 1.0,
            phase_deg: 60.0,
            periodicity: 1,
            more_terms: false,
        };
        let stored = ["c3", "c3", "oh", "ho"].map(str::to_owned);
        let phase = |row: &crate::ff::params::ParmDihedralRow| {
            super::dihedral_params_for(&[row], &["ho", "oh", "c3", "c3"], &stored)
                .into_iter()
                .find(|(key, _)| key == "phase1")
                .unwrap()
                .1
        };
        assert_eq!(phase(&row), -60.0);
        assert_eq!(
            phase(&crate::ff::params::ParmDihedralRow {
                phase_deg: 180.0,
                ..row
            }),
            180.0
        );
    }

    fn guanidinium() -> Atomistic {
        molecule(
            &[
                ("C", "cz"),
                ("N", "nh"),
                ("N", "nh"),
                ("N", "nh"),
                ("H", "hn"),
                ("H", "hn"),
                ("H", "hn"),
                ("H", "hn"),
                ("H", "hn"),
                ("H", "hn"),
            ],
            &[
                (0, 1),
                (0, 2),
                (0, 3),
                (1, 4),
                (1, 5),
                (2, 6),
                (2, 7),
                (3, 8),
                (3, 9),
            ],
        )
    }

    /// Guanidinium: parmchk2 writes `nh-cz-nh-hn 4 2.700 180.000 2.000 same as
    /// X -c2-nh-X , penalty score=462.5` — `cz` stands in for the `c2` of a
    /// wildcard row through `cz`'s own `CORR c2` line.
    #[test]
    fn guanidinium_torsion_is_parmchk2s_corresponding_wildcard_row() {
        let mut typing = gaff_parmchk();
        typing.typify(&guanidinium()).expect("guanidinium types");
        let dihedrals = params_of(typing.forcefield(), "dihedral");
        let estimated: Vec<_> = dihedrals
            .iter()
            .filter(|(_, p)| p.get("estimated").and_then(|v| v.as_num()).is_some())
            .collect();
        assert_eq!(estimated.len(), 1, "{dihedrals:?}");
        let (name, params) = estimated[0];
        assert_eq!(name, "hn-nh-cz-nh");
        assert_eq!(
            params.get("estimate_analog").and_then(|v| v.as_text()),
            Some("X-c2-nh-X")
        );
        assert_eq!(
            params.get("estimate_penalty").and_then(|v| v.as_num()),
            Some(462.5)
        );
        assert_eq!(params.get("k1").and_then(|v| v.as_num()), Some(2.7 / 4.0));
        assert_eq!(
            params.get("periodicity1").and_then(|v| v.as_num()),
            Some(2.0)
        );
        assert_eq!(params.get("phase1").and_then(|v| v.as_num()), Some(180.0));
    }

    // -- what is done with a missing term ---------------------------------------

    /// `gaff.dat` alone lacks two things of guanidinium: the `cz-nh` torsion and
    /// the impropers at its planar atoms. All are named, none is guessed.
    #[test]
    fn missing_terms_are_all_named_and_none_is_estimated_by_default() {
        let error = Typing::new(GaffTypifier::new())
            .typify(&guanidinium())
            .unwrap_err()
            .to_string();
        for term in [
            "DIHE hn-nh-cz-nh",
            "IMPROPER nh-nh-cz-nh",
            "IMPROPER cz-hn-nh-hn",
        ] {
            assert!(error.contains(term), "{term}: {error}");
        }
    }

    /// The torsion's penalty is 462.5, the impropers' lower: a limit of 462.5
    /// accepts the molecule, one just below refuses the torsion only, naming
    /// what it cost and what it was copied from.
    #[test]
    fn max_penalty_refuses_what_is_above_it() {
        let typify = |limit: f64| {
            let parmchk = Parmchk::with_max_penalty(limit).unwrap();
            Typing::new(GaffTypifier::new().with_missing(parmchk).unwrap()).typify(&guanidinium())
        };
        assert!(typify(462.5).is_ok());
        let error = typify(462.4).unwrap_err().to_string();
        for part in ["DIHE hn-nh-cz-nh", "462.5", "X-c2-nh-X"] {
            assert!(error.contains(part), "{part}: {error}");
        }
        assert!(!error.contains("IMPROPER"), "{error}");
        assert!(Parmchk::with_max_penalty(f64::NAN).is_err());
        assert!(Parmchk::with_max_penalty(-1.0).is_err());
    }

    /// Benzene's torsions and impropers have only wildcard rows (`X-ca-ca-X`,
    /// `X-X-ca-ha`). Those are parameters: the table covers the molecule, and
    /// nothing is marked, with or without an estimator.
    #[test]
    fn a_wildcard_row_is_a_parameter() {
        let ring = (0..6).map(|i| (i, (i + 1) % 6));
        let bonds: Vec<_> = ring.chain((0..6).map(|i| (i, i + 6))).collect();
        let benzene = molecule(&[[("C", "ca"); 6], [("H", "ha"); 6]].concat(), &bonds);
        for mut typing in [Typing::new(GaffTypifier::new()), gaff_parmchk()] {
            let typed = typing.typify(&benzene).unwrap();
            assert_eq!(typed.impropers().count(), 6);
            for (category, name, key, value) in [
                ("dihedral", "ca-ca-ca-ca", "k1", 14.5 / 4.0),
                ("improper", "ca-ca-ca-ha", "k", 1.1),
            ] {
                let params = params_of(typing.forcefield(), category);
                assert_eq!(
                    params[name].get(key).and_then(|v| v.as_num()),
                    Some(value),
                    "{name}"
                );
                assert!(params.values().all(|p| p.get("estimated").is_none()));
            }
        }
    }

    /// A skipped term has no type; the molecule is typed around it.
    #[test]
    fn a_skipped_term_has_no_type() {
        let gaff = GaffTypifier::new()
            .with_missing(MissingPolicy::Skip)
            .unwrap();
        let typed = Typing::new(gaff)
            .typify(&diatomic(("H", "hc"), ("Br", "br")))
            .unwrap();
        assert!(
            typed
                .bonds()
                .all(|(_, b)| b.props.get(keys::TYPE).is_none())
        );
        assert!(typed.atoms().all(|(_, a)| a.get_str(keys::TYPE).is_some()));
    }

    /// `gaff.dat` writes `c3-br` as `209.0 1.978`. Declared for `br-hc`, it is
    /// that bond's row, marked, unscored, and under the bond's own name.
    #[test]
    fn a_declared_row_is_borrowed_whichever_way_it_is_written() {
        let row = params_of(GaffTypifier::new().source_forcefield(), "bond")["br-c3"].clone();
        for pair in [("br-hc", "c3-br"), ("hc-br", "br-c3")] {
            let borrow = Analogy::new([pair]).unwrap();
            let mut typing = Typing::new(GaffTypifier::new().with_missing(borrow).unwrap());
            typing.typify(&diatomic(("H", "hc"), ("Br", "br"))).unwrap();
            let bonds = params_of(typing.forcefield(), "bond");
            let params = bonds.values().next().unwrap();
            for key in ["k", "r0"] {
                assert_eq!(params.get(key), row.get(key), "{pair:?} {key}");
            }
            assert_eq!(
                params.get("estimate_analog").and_then(|v| v.as_text()),
                Some("br-c3")
            );
            assert!(params.get("estimate_penalty").is_none());
        }
        let absent = Analogy::new([("hc-br", "hc-cl")]).unwrap();
        assert!(GaffTypifier::new().with_missing(absent).is_err());
    }

    /// An improper borrows by its centre, third, and its peripherals in any
    /// order.
    #[test]
    fn an_improper_borrows_an_improper_row() {
        let borrow = Analogy::new([("ha-ha-c2-c2", "X-X-ca-ha")]).unwrap();
        let mut typing = Typing::new(GaffTypifier::new().with_missing(borrow).unwrap());
        let typed = typing.typify(&ethylene()).unwrap();
        assert_eq!(typed.impropers().count(), 2);
        let impropers = params_of(typing.forcefield(), "improper");
        let params = impropers.values().next().unwrap();
        assert_eq!(params.get("k").and_then(|v| v.as_num()), Some(1.1));
        assert_eq!(
            params.get("estimate_analog").and_then(|v| v.as_text()),
            Some("X-X-ca-ha")
        );
    }
}
