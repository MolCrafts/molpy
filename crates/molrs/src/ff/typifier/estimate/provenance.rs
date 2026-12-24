//! What an estimate cost, and how it was reached.

use molrs::core::TypeName;

use crate::ff::ir::Params;
use crate::ff::typifier::Annotation;

/// Penalty tier for an estimate, following the CGenFF confidence bands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PenaltyTier {
    /// `penalty < 10`: reliable.
    Reliable,
    /// `10 ≤ penalty ≤ 50`: use with caution, manual review advised.
    Caution,
    /// `penalty > 50`: poor, needs optimization.
    Poor,
}

impl PenaltyTier {
    /// Classify a total penalty into the CGenFF bands (`<10` / `10–50` / `>50`).
    /// The boundaries are inclusive on the lower band edge (`10.0 → Caution`,
    /// `50.0 → Caution`).
    pub fn of(penalty: f64) -> Self {
        if penalty < 10.0 {
            Self::Reliable
        } else if penalty <= 50.0 {
            Self::Caution
        } else {
            Self::Poor
        }
    }
}

/// How a missing parameter was produced.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EstimateMethod {
    /// Copied verbatim from the nearest analog in the parameter table, reached by
    /// substituting an atom type for an equivalent or corresponding one.
    Analogy,
    /// Computed from an empirical formula (Badger bond `k`, mean-of-neighbours
    /// θ₀, the Wang2004 Eq. 5 angle `K_θ`).
    Empirical,
    /// Copied from a generic wildcard term (`X -c3-c3-X `).
    GenericWildcard,
}

impl EstimateMethod {
    /// The provenance string written onto the term (`estimate_method`).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Analogy => "analogy",
            Self::Empirical => "empirical",
            Self::GenericWildcard => "generic-wildcard",
        }
    }

    /// The method an `estimate_method` string names, or `None`.
    pub fn parse(text: &str) -> Option<Self> {
        [Self::Analogy, Self::Empirical, Self::GenericWildcard]
            .into_iter()
            .find(|method| method.as_str() == text)
    }
}

/// How an estimated term was produced, and what it cost.
///
/// An estimated parameter that does not say it *is* one cannot be audited, so
/// every estimate an estimator produces carries a [`Provenance`]: how it was
/// reached ([`EstimateMethod`]), the analog it was copied from, and — where the
/// estimator scores its substitutions, as parmchk2's weight table does — the
/// penalty and the [`PenaltyTier`] that lands it in. An
/// [`Analogy`](crate::ff::typifier::Analogy) is declared, not scored: it has
/// no penalty, which is not a penalty of zero.
///
/// # The provenance convention
///
/// [`Provenance::apply_to`] writes four keys onto an estimated term's
/// [`Params`], whichever estimator produced it:
///
/// | key | type | meaning |
/// |---|---|---|
/// | `estimated` | numeric `1.0` | flag: this term was estimated, not matched |
/// | `estimate_penalty` | numeric | total additive penalty (f64); absent when unscored |
/// | `estimate_method` | string | `"analogy"`, `"empirical"`, or `"generic-wildcard"` |
/// | `estimate_analog` | string | source type name copied from, or `""` |
///
/// A term a row of the table covers, wildcard or not, carries **none** of them.
#[derive(Debug, Clone, PartialEq)]
pub struct Provenance {
    /// The additive penalty score charged for the substitutions made; `None`
    /// when nothing scored them.
    pub penalty: Option<f64>,
    /// How the value was produced.
    pub method: EstimateMethod,
    /// The table row it was copied from (`X-X-ca-ha`), or empty for a formula or
    /// a default.
    pub analog: String,
}

impl Provenance {
    /// An estimate reached by a scored analogy: a row copied after substituting
    /// a type.
    pub fn analogy(penalty: f64, analog: impl Into<String>) -> Self {
        Self {
            penalty: Some(penalty),
            method: EstimateMethod::Analogy,
            analog: analog.into(),
        }
    }

    /// An estimate copied from a row someone named, with no score.
    pub fn declared(analog: impl Into<String>) -> Self {
        Self {
            penalty: None,
            method: EstimateMethod::Analogy,
            analog: analog.into(),
        }
    }

    /// An estimate copied from a generic wildcard term.
    pub fn wildcard(penalty: f64, analog: impl Into<String>) -> Self {
        Self {
            penalty: Some(penalty),
            method: EstimateMethod::GenericWildcard,
            analog: analog.into(),
        }
    }

    /// An estimate computed from an empirical formula: no analog to name.
    pub fn empirical(penalty: f64) -> Self {
        Self {
            penalty: Some(penalty),
            method: EstimateMethod::Empirical,
            analog: String::new(),
        }
    }

    /// The confidence band the penalty lands in; `None` for an unscored
    /// estimate, about which no penalty says anything.
    pub fn tier(&self) -> Option<PenaltyTier> {
        self.penalty.map(PenaltyTier::of)
    }

    /// The four provenance keys, in the order the module doc lists them:
    /// the style table's [`PROVENANCE_COLUMNS`]. Metadata, not parameters:
    /// they price nothing ([`is_unpriced_column`]), so every writer skips
    /// them and [`ForceField::merge`] ignores them.
    ///
    /// [`PROVENANCE_COLUMNS`]: crate::ff::ir::PROVENANCE_COLUMNS
    /// [`is_unpriced_column`]: crate::ff::ir::is_unpriced_column
    /// [`ForceField::merge`]: crate::ff::forcefield::ForceField::merge
    pub const KEYS: [&'static str; 4] = crate::ff::ir::PROVENANCE_COLUMNS;

    /// Write the provenance keys onto an estimated term's params; no
    /// `estimate_penalty` for an unscored one.
    pub fn apply_to(&self, params: &mut Params) {
        params.set(Self::KEYS[0], 1.0);
        if let Some(penalty) = self.penalty {
            params.set(Self::KEYS[1], penalty);
        }
        params.set(Self::KEYS[2], self.method.as_str());
        params.set(Self::KEYS[3], self.analog.as_str());
    }

    /// The provenance `params` carry: the inverse of
    /// [`apply_to`](Self::apply_to). `None` for a term that was matched,
    /// not estimated (no `estimated` key), or whose `estimate_method` is not
    /// one this module writes.
    pub fn from_params(params: &Params) -> Option<Self> {
        params.get(Self::KEYS[0]).and_then(|v| v.as_num())?;
        let method = EstimateMethod::parse(params.get(Self::KEYS[2]).and_then(|v| v.as_text())?)?;
        Some(Self {
            penalty: params.get(Self::KEYS[1]).and_then(|v| v.as_num()),
            method,
            analog: params
                .get(Self::KEYS[3])
                .and_then(|v| v.as_text())
                .unwrap_or_default()
                .to_owned(),
        })
    }
}

/// The bonded type an estimator gives one term.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Estimate {
    /// The style it is defined under (`harmonic`).
    pub style: String,
    /// The endpoints it is defined on: the term's atom types, or the classes
    /// an analogy was declared for.
    pub ends: Vec<String>,
    /// The parameters, in the force field's own units and key names.
    pub params: Params,
    /// How they were reached; `None` where the estimator copied a wildcard row
    /// that covers the term, whose numbers are parameters.
    pub provenance: Option<Provenance>,
}

impl Estimate {
    /// The type annotation of the term, named by its endpoints, with the
    /// provenance keys among its params.
    ///
    /// The name says nothing of the estimate: a term has the name every other
    /// source of the force field gives it (a prmtop of the same molecule names
    /// `f-c3-sy` `f-c3-sy`). Where a later molecule estimates a name
    /// differently, the output names that one `<name>@<n>`
    /// ([`TypeAssignment::apply_to`](crate::ff::typifier::TypeAssignment::apply_to)).
    pub(crate) fn annotation(self) -> Result<Annotation, String> {
        let ends: Vec<&str> = self.ends.iter().map(String::as_str).collect();
        let name = TypeName::join(&ends)?.to_string();
        let mut params = self.params;
        if let Some(provenance) = &self.provenance {
            provenance.apply_to(&mut params);
        }
        Ok(Annotation::Type {
            style: self.style,
            name,
            endpoints: self.ends,
            params,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn penalty_tiers_classify_at_boundaries() {
        assert_eq!(PenaltyTier::of(0.0), PenaltyTier::Reliable);
        assert_eq!(PenaltyTier::of(9.999), PenaltyTier::Reliable);
        assert_eq!(PenaltyTier::of(10.0), PenaltyTier::Caution);
        assert_eq!(PenaltyTier::of(50.0), PenaltyTier::Caution);
        assert_eq!(PenaltyTier::of(50.0001), PenaltyTier::Poor);
        assert_eq!(PenaltyTier::of(100.0), PenaltyTier::Poor);
    }

    #[test]
    fn from_params_inverts_apply_to() {
        for written in [
            Provenance::analogy(2.5, "c3-oh"),
            Provenance::declared("CT-SO_clp"),
        ] {
            let mut params = Params::from_iter([("k", 300.9)]);
            written.apply_to(&mut params);
            assert_eq!(Provenance::from_params(&params), Some(written));
        }
    }

    /// Not scored is not a score of zero, which would be `Reliable`.
    #[test]
    fn an_unscored_estimate_has_no_penalty_and_no_tier() {
        let mut params = Params::new();
        Provenance::declared("CT-SO_clp").apply_to(&mut params);
        assert!(params.get("estimate_penalty").is_none());
        let read = Provenance::from_params(&params).unwrap();
        assert_eq!((read.penalty, read.tier()), (None, None));
        assert_eq!(
            Provenance::analogy(0.0, "c3-oh").tier(),
            Some(PenaltyTier::Reliable)
        );
    }

    #[test]
    fn a_matched_term_reads_as_no_provenance() {
        let params = Params::from_iter([("k", 300.9)]);
        assert_eq!(Provenance::from_params(&params), None);
    }

    #[test]
    fn provenance_writes_the_four_keys() {
        let mut params = Params::from_iter([("k", 300.9)]);
        Provenance::analogy(2.5, "c3-oh").apply_to(&mut params);
        assert_eq!(params.get("estimated").and_then(|v| v.as_num()), Some(1.0));
        assert_eq!(
            params.get("estimate_penalty").and_then(|v| v.as_num()),
            Some(2.5)
        );
        let strings: Vec<(&str, &str)> = params
            .iter()
            .filter_map(|(k, v)| v.as_text().map(|s| (k, s)))
            .collect();
        assert!(strings.contains(&("estimate_method", "analogy")));
        assert!(strings.contains(&("estimate_analog", "c3-oh")));
    }
}
