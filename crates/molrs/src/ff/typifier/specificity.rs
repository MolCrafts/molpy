//! How well a bonded row's endpoint pattern fits the atoms of a term: by atom
//! type, by atom class, or by wildcard.

use std::collections::{HashMap, HashSet};

/// What a bonded row's endpoint may name an atom by: its type, its class.
pub(crate) type AtomKeys<'a> = (Option<&'a str>, Option<&'a str>);

/// The names a force field's bonded rows know its atoms by.
#[derive(Debug, Clone, Default)]
pub(crate) struct AtomNames {
    /// Atom type → its class, `None` for a type without one.
    class_of: HashMap<String, Option<String>>,
    classes: HashSet<String>,
}

impl AtomNames {
    /// The names of `(atom type, class)` pairs; an empty class is none.
    pub(crate) fn new<'a>(types: impl IntoIterator<Item = (&'a str, &'a str)>) -> Self {
        let class_of: HashMap<String, Option<String>> = types
            .into_iter()
            .map(|(name, class)| {
                (
                    name.to_owned(),
                    (!class.is_empty()).then(|| class.to_owned()),
                )
            })
            .collect();
        Self {
            classes: class_of.values().flatten().cloned().collect(),
            class_of,
        }
    }

    /// Resolve an atom's `(type, class)` pair from its type name.
    ///
    /// Bonded rows are written in classes, so a name some type declares as its
    /// class is that class wherever a row uses it. An atom type spelled alike
    /// (CL&P's type `CW` beside OPLS-AA's class `CW`) is another atom, and is
    /// matched by its class only.
    pub(crate) fn keys<'a>(&'a self, atom_type: &'a str) -> AtomKeys<'a> {
        (
            (!self.classes.contains(atom_type)).then_some(atom_type),
            self.class_of.get(atom_type).and_then(Option::as_deref),
        )
    }

    /// Whether `name` is an atom type or a class.
    pub(crate) fn contains(&self, name: &str) -> bool {
        self.class_of.contains_key(name) || self.classes.contains(name)
    }
}

/// Specificity of one bonded-type *end pattern* against one atom.
///
/// - exact `opls_NNN` type match → `3`;
/// - class match → `1`;
/// - wildcard (`""`) → `0`;
/// - no match → `None`.
///
/// `pattern` is the bonded-type endpoint name (a class name, a wildcard, or a
/// type name). `atom_type` is the atom's type name, `None` when a class goes by
/// the same name ([`AtomNames::keys`]); `atom_class` is its resolved
/// class (`None` if the type has no class mapping).
fn end_score(pattern: &str, atom_type: Option<&str>, atom_class: Option<&str>) -> Option<i64> {
    if is_wildcard(pattern) {
        return Some(0);
    }
    if atom_type == Some(pattern) {
        return Some(3);
    }
    if let Some(cls) = atom_class
        && pattern == cls
    {
        return Some(1);
    }
    None
}

/// Best specificity of an ordered bonded-term pattern against an ordered atom
/// list, trying forward and end-for-end-reversed orientations.
///
/// Bonded terms are symmetric under reversal, so both orientations are scored
/// and the larger total returned. An orientation in which any end scores `None` is rejected; the whole call
/// returns `None` only if *both* orientations have a non-matching end.
///
/// `atoms` is `[(type, class), ...]`, the same length as `pattern`.
pub(crate) fn sequence_score<P: AsRef<str>>(pattern: &[P], atoms: &[AtomKeys]) -> Option<i64> {
    debug_assert_eq!(pattern.len(), atoms.len());
    ordered_score(pattern, atoms.iter()).max(ordered_score(pattern, atoms.iter().rev()))
}

/// Specificity of an ordered bonded-term pattern against atoms in one order:
/// the sum over the ends, `None` when an end does not match.
///
/// An improper's row is read this way only: its centre is a position.
pub(crate) fn ordered_score<'a, P: AsRef<str>>(
    pattern: &[P],
    atoms: impl IntoIterator<Item = &'a AtomKeys<'a>>,
) -> Option<i64> {
    pattern
        .iter()
        .zip(atoms)
        .map(|(pat, (at_type, at_class))| end_score(pat.as_ref(), *at_type, *at_class))
        .sum()
}

/// Whether an endpoint pattern is the IR's wildcard, `""`: what the OpenMM
/// reader transcribes an absent class as and what the OPLS tables are
/// generated with.
pub(crate) fn is_wildcard(pattern: &str) -> bool {
    pattern.is_empty()
}

#[cfg(test)]
mod tests {
    use super::*;

    // --- end_score: 3 / 1 / 0 / None ---------------------------------------

    #[test]
    fn end_score_exact_type_is_3() {
        assert_eq!(end_score("opls_135", Some("opls_135"), Some("CT")), Some(3));
    }

    #[test]
    fn end_score_class_is_1() {
        // Pattern is the class name (OPLS bonded forces key on class).
        assert_eq!(end_score("CT", Some("opls_135"), Some("CT")), Some(1));
    }

    #[test]
    fn end_score_wildcard_is_0() {
        // The empty string is the wildcard; `*` and `X` are names like any other.
        assert_eq!(end_score("", Some("opls_135"), Some("CT")), Some(0));
        assert_eq!(end_score("*", Some("opls_135"), Some("CT")), None);
        assert_eq!(end_score("X", Some("opls_135"), Some("CT")), None);
    }

    #[test]
    fn end_score_no_match_is_none() {
        assert_eq!(end_score("OH", Some("opls_135"), Some("CT")), None);
        // Class given but does not equal the pattern, and no type match either.
        assert_eq!(end_score("HC", Some("opls_140"), Some("CT")), None);
    }

    #[test]
    fn end_score_no_class_falls_through_to_none() {
        // No class resolved, pattern is neither the type nor a wildcard => None.
        assert_eq!(end_score("CT", Some("opls_135"), None), None);
    }

    // --- sequence_score: additive, symmetric, None-propagating -------------

    #[test]
    fn sequence_score_sums_per_end() {
        // CT-CT bond against two CT atoms: 1 + 1 = 2.
        let atoms = [
            (Some("opls_135"), Some("CT")),
            (Some("opls_136"), Some("CT")),
        ];
        assert_eq!(sequence_score(&["CT", "CT"], &atoms), Some(2));
    }

    #[test]
    fn sequence_score_is_reversal_symmetric() {
        // Pattern CT-OH matched against atoms (OH, CT) only works reversed.
        let atoms = [
            (Some("opls_154"), Some("OH")),
            (Some("opls_135"), Some("CT")),
        ];
        assert_eq!(sequence_score(&["CT", "OH"], &atoms), Some(2));
        // Forward-only would fail (CT vs OH-class, OH vs CT-class) -> reversed wins.
    }

    #[test]
    fn sequence_score_returns_best_orientation() {
        // Forward: exact(3) + wildcard(0) = 3; reversed: wildcard(0)+class(1)=1.
        // Best = 3.
        let atoms = [
            (Some("opls_135"), Some("CT")),
            (Some("opls_140"), Some("HC")),
        ];
        assert_eq!(sequence_score(&["opls_135", ""], &atoms), Some(3));
    }

    #[test]
    fn sequence_score_none_when_no_orientation_matches() {
        let atoms = [
            (Some("opls_135"), Some("CT")),
            (Some("opls_140"), Some("HC")),
        ];
        // Pattern OH-OH matches neither end in either orientation.
        assert_eq!(sequence_score(&["OH", "OH"], &atoms), None);
    }
}
