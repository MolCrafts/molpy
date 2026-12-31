//! Ordered SMARTS atom typing.

use crate::core::{Atomistic, TypeName};
use crate::ff::forcefield::ForceField;
use crate::perceive::smarts::{SmartsPattern, SmartsTarget};

use super::{TypeAssignment, Typifier, TypingError, type_value};

#[derive(Debug, Clone)]
struct Rule {
    label: String,
    pattern: SmartsPattern,
    elements: Option<Vec<u8>>,
}

/// Label each atom with the first matching SMARTS rule. Query atom zero is
/// the candidate atom. All other query atoms constrain its environment.
/// Rules see the same graph and do not depend on each other's assignments.
/// The typifier leaves links, charges and force-field parameters alone.
///
/// ```
/// use molrs::core::{Atomistic, Element, keys};
/// use molrs::ff::typifier::{SmartsTypifier, Typing};
/// use molrs::props;
///
/// let mut mol = Atomistic::new();
/// let o = mol.add_atom(props! {keys::ATOMIC_NUMBER => Element::O}).unwrap();
/// let h = mol.add_atom(props! {keys::ATOMIC_NUMBER => Element::H}).unwrap();
/// mol.add_bond(o, h, props! {}).unwrap();
/// let rules = SmartsTypifier::new([("H.O", "[#1]~[#8]"), ("O", "[#8]")]).unwrap();
/// let typed = Typing::new(rules).typify(&mol).unwrap();
/// assert_eq!(typed.atoms().last().unwrap().1.get_str("type"), Some("H.O"));
/// ```
#[derive(Debug, Clone)]
pub struct SmartsTypifier {
    rules: Vec<Rule>,
    library: ForceField,
}

impl SmartsTypifier {
    /// Compile ordered `(label, SMARTS)` pairs once for reuse on many graphs.
    ///
    /// # Errors
    ///
    /// An empty table, an empty label, whitespace, control characters or
    /// `@` in a label, invalid SMARTS or a context predicate (`%LABEL`).
    pub fn new<L: AsRef<str>, S: AsRef<str>>(
        rules: impl IntoIterator<Item = (L, S)>,
    ) -> Result<Self, TypingError> {
        let mut compiled = Vec::new();
        for (i, (label, smarts)) in rules.into_iter().enumerate() {
            let label = label.as_ref();
            if label.is_empty() || label.chars().any(|c| c.is_whitespace() || c.is_control()) {
                return Err(TypingError::malformed(format!(
                    "SMARTS rule {i} has an invalid label {label:?}"
                )));
            }
            TypeName::join(&[label]).map_err(|e| {
                TypingError::malformed(format!("SMARTS rule {i} has an invalid label: {e}"))
            })?;
            let pattern = SmartsPattern::parse(smarts.as_ref())
                .map_err(|e| TypingError::malformed(format!("SMARTS rule {i} ({label}): {e}")))?;
            if !pattern.context_labels().is_empty() {
                return Err(TypingError::malformed(format!(
                    "SMARTS rule {i} ({label}) requires context labels"
                )));
            }
            compiled.push(Rule {
                label: label.to_owned(),
                elements: pattern.root_atomic_numbers(),
                pattern,
            });
        }
        if compiled.is_empty() {
            return Err(TypingError::malformed("expected at least one SMARTS rule"));
        }
        let mut library = ForceField::new("smarts");
        library.set_units("real");
        Ok(Self {
            rules: compiled,
            library,
        })
    }
}

impl Typifier for SmartsTypifier {
    fn assign(&self, graph: &mut Atomistic) -> Result<TypeAssignment, TypingError> {
        let target = SmartsTarget::new(graph);
        let mut nodes = Vec::with_capacity(graph.n_atoms());
        for (row, id) in graph.atom_ids().enumerate() {
            let z = target.atomic_number(id).ok_or_else(|| {
                TypingError::malformed(format!("atom {row} has no valid atomic number"))
            })?;
            let rule = self
                .rules
                .iter()
                .find(|rule| {
                    rule.elements.as_ref().is_none_or(|set| set.contains(&z))
                        && rule.pattern.matches_at(&target, id)
                })
                .ok_or_else(|| TypingError::missing_atom("SMARTS", row, z))?;
            nodes.push(type_value(&rule.label));
        }
        Ok(TypeAssignment {
            nodes,
            ..TypeAssignment::default()
        })
    }

    fn source_forcefield(&self) -> &ForceField {
        &self.library
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{Element, keys};
    use crate::ff::typifier::Typing;
    use crate::props;

    fn water() -> Atomistic {
        let mut mol = Atomistic::new();
        let o = mol
            .add_atom(props! {keys::ATOMIC_NUMBER => Element::O})
            .unwrap();
        for _ in 0..2 {
            let h = mol
                .add_atom(props! {keys::ATOMIC_NUMBER => Element::H})
                .unwrap();
            mol.add_bond(o, h, props! {"type" => "OH"}).unwrap();
        }
        mol
    }

    #[test]
    fn only_the_root_gets_the_first_matching_label() {
        let graph = water();
        let rules = SmartsTypifier::new([
            ("O.water", "[#8;D2](~[#1])~[#1]"),
            ("O.H", "[#8]~[#1]"),
            ("polar", "[#1]~[#7,#8]"),
            ("any", "*"),
        ])
        .unwrap();
        let mut typing = Typing::new(rules);
        let typed = typing.typify(&graph).unwrap();
        let labels: Vec<_> = typed
            .atoms()
            .map(|(_, a)| a.get_str("type").unwrap().to_string())
            .collect();
        assert_eq!(labels, ["O.water", "polar", "polar"]);
        assert!(
            typed
                .bonds()
                .all(|(_, b)| b.props.get_str("type") == Some("OH"))
        );
        assert!(graph.atoms().all(|(_, a)| a.get("type").is_none()));
        assert!(typing.forcefield().styles().is_empty());
    }

    #[test]
    fn missing_rule_reports_the_first_uncovered_row() {
        let rules = SmartsTypifier::new([("oxygen", "[#8]")]).unwrap();
        let error = Typing::new(rules).typify(&water()).unwrap_err();
        assert_eq!(error, TypingError::missing_atom("SMARTS", 1, 1));
    }

    #[test]
    fn rejects_ambiguous_labels_and_context_dependent_queries() {
        for label in ["", " ", "B@1", "A\tB", "A\0"] {
            assert!(SmartsTypifier::new([(label, "*")]).is_err());
        }
        for query in ["", "[", "[%label]", "[$([#1]~[%label])]"] {
            assert!(SmartsTypifier::new([("O", query)]).is_err(), "{query:?}");
        }
        assert!(SmartsTypifier::new(Vec::<(&str, &str)>::new()).is_err());
    }
}
