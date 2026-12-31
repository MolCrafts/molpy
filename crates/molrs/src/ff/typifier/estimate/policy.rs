//! What a typifier does with a bonded term its table has no row for.

use std::collections::HashMap;
use std::fmt;

use molrs::core::{Atomistic, NodeId};

use super::{Analogy, BondedTerm, Estimate, Provenance};

/// What a typifier does with a bond, angle, dihedral or improper its table
/// lacks.
///
/// A row that covers a term, exact or wildcard, answers it under every policy;
/// only what no row covers is missing. The policy governs bonded terms: an atom
/// no rule types is an error, except that [`Skip`](Self::Skip) lets an OPLS-AA
/// atom go untyped.
///
/// ```
/// use molrs::ff::typifier::{Analogy, OplsAaTypifier, Parmchk};
///
/// // The terms CL&P does not publish, borrowed from the ones it does.
/// assert!(OplsAaTypifier::clp().with_missing(Analogy::clp()).is_ok());
/// // PARMCHK.DAT knows GAFF atom types only.
/// assert!(OplsAaTypifier::clp().with_missing(Parmchk::new()).is_err());
/// ```
#[derive(Debug, Clone, Default, PartialEq)]
pub enum MissingPolicy {
    /// Refuse the molecule, naming every missing term at once.
    #[default]
    Error,
    /// Leave the term without a type.
    Skip,
    /// Estimate the term, and refuse the molecule if any cannot be.
    Estimate(Estimator),
}

/// Where the parameters of a missing term come from.
#[derive(Debug, Clone, PartialEq)]
pub enum Estimator {
    /// AmberTools' parmchk2, for GAFF.
    Parmchk(Parmchk),
    /// Rows borrowed by name.
    Analogy(Analogy),
}

impl From<Parmchk> for MissingPolicy {
    fn from(parmchk: Parmchk) -> Self {
        Self::Estimate(Estimator::Parmchk(parmchk))
    }
}

impl From<Analogy> for MissingPolicy {
    fn from(analogy: Analogy) -> Self {
        Self::Estimate(Estimator::Analogy(analogy))
    }
}

/// Estimate what GAFF lacks as AmberTools' parmchk2 does: by the analogies and
/// penalties of `PARMCHK.DAT`, and Wang's empirical angle formula.
///
/// The result is what `antechamber` + `parmchk2` + `tleap` would build for the
/// molecule. parmchk2 looks for a row over equivalent atom types before it
/// accepts a wildcard torsion row, and for some impropers a row more specific
/// than the wildcard tleap would fall back on; those terms are estimates too,
/// and are marked.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Parmchk {
    max_penalty: Option<f64>,
}

impl Parmchk {
    /// Accept an estimate of any penalty.
    pub fn new() -> Self {
        Self::default()
    }

    /// Refuse a molecule with an estimate above `max_penalty`; one equal to it
    /// is accepted. CGenFF's bands ([`PenaltyTier`](super::PenaltyTier)) call
    /// a penalty up to 50 usable with caution.
    ///
    /// # Errors
    ///
    /// `max_penalty` is negative or not a number.
    pub fn with_max_penalty(max_penalty: f64) -> Result<Self, String> {
        if max_penalty.is_nan() || max_penalty < 0.0 {
            return Err(format!(
                "max_penalty must be zero or more, got {max_penalty}"
            ));
        }
        Ok(Self {
            max_penalty: Some(max_penalty),
        })
    }

    /// The highest penalty accepted; `None` for no limit.
    pub fn max_penalty(&self) -> Option<f64> {
        self.max_penalty
    }
}

/// A bonded term of a molecule that no specific row covers.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Gap {
    pub term: BondedTerm,
    /// A wildcard row covers it: a term with parameters, unless the estimator
    /// has better.
    pub wildcard: bool,
}

/// A molecule and the type of each of its atoms.
pub(crate) struct TypedMolecule<'a> {
    pub graph: &'a Atomistic,
    pub type_of: &'a HashMap<NodeId, &'a str>,
}

/// An estimator bound to one force field.
///
/// It is asked about a whole molecule, not a term at a time: parmchk2 walks the
/// atoms in order and reuses what it estimated earlier in the same molecule.
pub(crate) trait EstimateTerms: fmt::Debug + Send + Sync {
    /// The estimate of each of `gaps`, in order; `None` for one it cannot
    /// estimate, or leaves to the wildcard row that covers it.
    fn estimate(&self, molecule: &TypedMolecule, gaps: &[Gap]) -> Vec<Option<Estimate>>;

    /// The highest penalty accepted.
    fn max_penalty(&self) -> Option<f64> {
        None
    }
}

/// A [`MissingPolicy`] bound to one force field.
#[derive(Debug)]
pub(crate) enum Missing {
    Error,
    Skip,
    Estimate(Box<dyn EstimateTerms>),
}

impl Missing {
    /// The estimate of each of `gaps`, in order; `None` leaves the term to its
    /// wildcard row, or without a type if it has none.
    ///
    /// # Errors
    ///
    /// Every gap with neither row nor estimate, and every estimate above the
    /// penalty accepted.
    pub(crate) fn resolve(
        &self,
        molecule: &TypedMolecule,
        gaps: &[Gap],
    ) -> Result<Vec<Option<Estimate>>, Vec<Refusal>> {
        let (estimates, limit) = match self {
            Self::Skip => return Ok(vec![None; gaps.len()]),
            Self::Error => (vec![None; gaps.len()], None),
            Self::Estimate(estimator) => {
                (estimator.estimate(molecule, gaps), estimator.max_penalty())
            }
        };
        let refused: Vec<Refusal> = gaps
            .iter()
            .zip(&estimates)
            .filter_map(|(gap, estimate)| Refusal::of(gap, estimate.as_ref(), limit))
            .collect();
        if refused.is_empty() {
            Ok(estimates)
        } else {
            Err(refused)
        }
    }
}

/// A bonded term the policy refuses.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Refusal {
    pub term: BondedTerm,
    /// The estimate that costs too much, its penalty and the limit; `None` for
    /// a term with no estimate.
    over: Option<(Provenance, f64, f64)>,
}

impl Refusal {
    fn of(gap: &Gap, estimate: Option<&Estimate>, limit: Option<f64>) -> Option<Self> {
        let over = match estimate {
            None if gap.wildcard => return None,
            None => None,
            Some(estimate) => {
                let provenance = estimate.provenance.as_ref()?;
                let (penalty, limit) = (provenance.penalty?, limit?);
                if penalty <= limit {
                    return None;
                }
                Some((provenance.clone(), penalty, limit))
            }
        };
        Some(Self {
            term: gap.term.clone(),
            over,
        })
    }
}

/// `c-cc-na`, or `c-cc-na (penalty 2.6 above max_penalty 2.5, from c2-cc-na)`.
impl fmt::Display for Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.term)?;
        match &self.over {
            None => Ok(()),
            Some((provenance, penalty, limit)) => {
                let source = match provenance.analog.as_str() {
                    "" => provenance.method.as_str(),
                    analog => analog,
                };
                write!(
                    f,
                    " (penalty {penalty} above max_penalty {limit}, from {source})"
                )
            }
        }
    }
}
