//! Bonded parameters borrowed by name.

use molrs::core::TypeName;

use super::{BondedTerm, Estimate, EstimateTerms, Gap, Provenance, TypedMolecule};
use crate::ff::forcefield::ForceField;
use crate::ff::ir::Params;
use crate::ff::params::CLP_ANALOGS;
use crate::ff::typifier::specificity::{AtomKeys, AtomNames, sequence_score};

/// Give a missing term the parameters of another row of the same force field,
/// named by the caller.
///
/// Nothing is searched and nothing is scored: a term takes the row declared for
/// it, and its type says so (`estimated`, `estimate_method` and
/// `estimate_analog`, no `estimate_penalty`). Names are type names of the force
/// field, by atom class or by atom type, and read the same from either end. A
/// name of four is a dihedral or an improper (centre third), whichever its row
/// is.
#[derive(Debug, Clone, PartialEq)]
pub struct Analogy {
    declared: Vec<Declared>,
}

/// One declaration: the term's endpoints, and the endpoints of the row it
/// borrows.
#[derive(Debug, Clone, PartialEq)]
struct Declared {
    ends: Vec<String>,
    analog: Vec<String>,
}

impl Analogy {
    /// Borrow, for each `(missing, borrowed)` pair of type names, the row
    /// `borrowed` for the term `missing`: `("CT-SB_clp", "CT-SO_clp")`.
    ///
    /// Whether the rows exist is checked where the force field is known, by the
    /// typifier's `with_missing`.
    ///
    /// # Errors
    ///
    /// A name of fewer than two or more than four endpoints, a pair of unlike
    /// length, or a term declared twice.
    pub fn new<M, B>(pairs: impl IntoIterator<Item = (M, B)>) -> Result<Self, String>
    where
        M: AsRef<str>,
        B: AsRef<str>,
    {
        let mut declared: Vec<Declared> = Vec::new();
        for (missing, borrowed) in pairs {
            let (missing, borrowed) = (missing.as_ref(), borrowed.as_ref());
            let row = Declared {
                ends: endpoints(missing)?,
                analog: endpoints(borrowed)?,
            };
            if row.ends.len() != row.analog.len() {
                return Err(format!(
                    "{missing} cannot borrow {borrowed}: {} endpoints against {}",
                    row.ends.len(),
                    row.analog.len()
                ));
            }
            if declared
                .iter()
                .any(|seen| same_chain(&seen.ends, &row.ends))
            {
                return Err(format!("{missing} is declared twice"));
            }
            declared.push(row);
        }
        Ok(Self { declared })
    }

    /// The rows [`CLP_ANALOGS`](crate::ff::params::CLP_ANALOGS) lends to the
    /// terms CL&P does not publish: an alkyl group on a sulfonylimide sulfur,
    /// and an ester oxygen two carbons from a nitrogen.
    pub fn clp() -> Self {
        let own = |ends: &[&str]| ends.iter().map(|&e| e.to_owned()).collect();
        Self {
            declared: CLP_ANALOGS
                .iter()
                .map(|row| Declared {
                    ends: own(row.ends),
                    analog: own(row.analog),
                })
                .collect(),
        }
    }

    /// The `(missing, borrowed)` type names, as declared.
    pub fn pairs(&self) -> impl Iterator<Item = (String, String)> + '_ {
        self.declared
            .iter()
            .map(|row| (row.ends.join("-"), row.analog.join("-")))
    }

    /// Find every borrowed row in `ff`, whose atoms go by `names`.
    ///
    /// # Errors
    ///
    /// Every declaration whose row `ff` does not have, or whose term names an
    /// atom type or class it does not know.
    pub(crate) fn bind(&self, ff: &ForceField, names: AtomNames) -> Result<BorrowedRows, String> {
        let mut rows = Vec::new();
        let mut faults = Vec::new();
        for declared in &self.declared {
            let (term, analog) = (declared.ends.join("-"), declared.analog.join("-"));
            let unknown: Vec<&str> = declared
                .ends
                .iter()
                .map(String::as_str)
                .filter(|end| !names.contains(end))
                .collect();
            if !unknown.is_empty() {
                faults.push(format!("{term} names no atom type: {}", unknown.join(", ")));
            }
            let found = borrowed_rows(ff, declared);
            if found.is_empty() {
                faults.push(format!("{term} borrows {analog}, which has no row"));
            }
            rows.extend(found);
        }
        if faults.is_empty() {
            Ok(BorrowedRows { rows, names })
        } else {
            Err(format!("Analogy over {}: {}", ff.name, faults.join("; ")))
        }
    }
}

/// The endpoints of the type name `name`, two to four of them.
fn endpoints(name: &str) -> Result<Vec<String>, String> {
    (2..=4)
        .find_map(|arity| TypeName::infer_endpoints(name, arity).ok())
        .map(|ends| ends.into_iter().map(str::to_owned).collect())
        .ok_or_else(|| format!("{name:?} is not the name of a bond, angle, dihedral or improper"))
}

/// Whether two chains name one term, read from either end.
fn same_chain(a: &[String], b: &[String]) -> bool {
    a.len() == b.len() && (a == b || a.iter().eq(b.iter().rev()))
}

/// Whether two impropers are one: the same centre, third, and the same
/// peripherals in any order.
fn same_improper(a: &[String], b: &[String]) -> bool {
    let peripherals = |t: &[String]| {
        let mut set = [t[0].clone(), t[1].clone(), t[3].clone()];
        set.sort_unstable();
        set
    };
    a.len() == 4 && b.len() == 4 && a[2] == b[2] && peripherals(a) == peripherals(b)
}

/// The rows of `ff` that `declared` borrows, one per category that has one.
fn borrowed_rows(ff: &ForceField, declared: &Declared) -> Vec<BorrowedRow> {
    let categories: &[&'static str] = match declared.ends.len() {
        2 => &["bond"],
        3 => &["angle"],
        _ => &["dihedral", "improper"],
    };
    categories
        .iter()
        .filter_map(|&category| {
            let same = if category == "improper" {
                same_improper
            } else {
                same_chain
            };
            ff.get_styles(category).into_iter().find_map(|style| {
                let row = style
                    .defs()
                    .types()
                    .iter()
                    .find(|t| same(&t.endpoints, &declared.analog))?;
                Some(BorrowedRow {
                    category,
                    style: style.name().to_owned(),
                    ends: declared.ends.clone(),
                    params: row.params.clone(),
                    provenance: Provenance::declared(row.name.as_str()),
                })
            })
        })
        .collect()
}

/// An [`Analogy`] bound to one force field.
#[derive(Debug)]
pub(crate) struct BorrowedRows {
    rows: Vec<BorrowedRow>,
    names: AtomNames,
}

/// The parameters one declared term borrows.
#[derive(Debug)]
struct BorrowedRow {
    category: &'static str,
    style: String,
    ends: Vec<String>,
    params: Params,
    provenance: Provenance,
}

impl BorrowedRows {
    /// The row declared most specifically for `term`, the first on a tie.
    fn of(&self, term: &BondedTerm) -> Option<&BorrowedRow> {
        let (category, types): (&str, &[String]) = match term {
            BondedTerm::Bond(t) => ("bond", t),
            BondedTerm::Angle(t) => ("angle", t),
            BondedTerm::Dihedral(t) => ("dihedral", t),
            BondedTerm::Improper(t) => ("improper", t),
        };
        let atoms: Vec<AtomKeys> = types.iter().map(|t| self.names.keys(t)).collect();
        let mut best: Option<(i64, &BorrowedRow)> = None;
        for row in self.rows.iter().filter(|row| row.category == category) {
            let score = match term {
                BondedTerm::Improper(_) => improper_score(&row.ends, &atoms),
                _ => sequence_score(&row.ends, &atoms),
            };
            if let Some(score) = score
                && best.is_none_or(|(held, _)| score > held)
            {
                best = Some((score, row));
            }
        }
        best.map(|(_, row)| row)
    }
}

/// [`sequence_score`] of an improper: its centre stays third, its peripherals
/// are a set.
fn improper_score(ends: &[String], atoms: &[AtomKeys]) -> Option<i64> {
    [
        [0, 1, 3],
        [0, 3, 1],
        [1, 0, 3],
        [1, 3, 0],
        [3, 0, 1],
        [3, 1, 0],
    ]
    .into_iter()
    .filter_map(|[i, j, l]| {
        ends.iter()
            .zip([atoms[i], atoms[j], atoms[2], atoms[l]])
            .map(|(end, atom)| sequence_score(&[end], &[atom]))
            .sum()
    })
    .max()
}

impl EstimateTerms for BorrowedRows {
    /// A wildcard row that covers a term is the table's answer: only a term no
    /// row covers borrows.
    fn estimate(&self, _molecule: &TypedMolecule, gaps: &[Gap]) -> Vec<Option<Estimate>> {
        gaps.iter()
            .map(|gap| {
                let row = (!gap.wildcard).then(|| self.of(&gap.term)).flatten()?;
                Some(Estimate {
                    style: row.style.clone(),
                    ends: row.ends.clone(),
                    params: row.params.clone(),
                    provenance: Some(row.provenance.clone()),
                })
            })
            .collect()
    }
}
