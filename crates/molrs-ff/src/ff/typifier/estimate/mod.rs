//! Bonded terms a force field's table lacks: what a typifier does with them
//! ([`MissingPolicy`]), and the estimators that can fill them in.
//!
//! An estimator answers for one molecule at once ([`EstimateTerms`]), and says
//! of every number it gives how it got it ([`Provenance`]). There are two:
//!
//! - [`Parmchk`], AmberTools' parmchk2 for GAFF's atom types. The search is
//!   `gaff::{analog, torsion, improper}`; the empirical formulas and constants
//!   it uses are here ([`empirical`], [`EmpiricalSet`]).
//! - [`Analogy`], rows borrowed by name for any force field.

mod analogy;
pub(crate) mod empirical;
mod policy;
mod provenance;
mod tables;
mod term;

pub use analogy::Analogy;
pub(crate) use policy::{EstimateTerms, Gap, Missing, Refusal, TypedMolecule};
pub use policy::{Estimator, MissingPolicy, Parmchk};
pub(crate) use provenance::Estimate;
pub use provenance::{EstimateMethod, PenaltyTier, Provenance};
pub use tables::EmpiricalSet;
pub use term::BondedTerm;
