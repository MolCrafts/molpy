//! Monatomic ions parameterized for a specific water model.

use super::{Annotation, TypeAssignment, Typifier, TypingError, gaff::amber_nonbonded};
use crate::ff::forcefield::ForceField;
use crate::ff::ir::Params;
use crate::ff::params::{ParmTable, joung_cheatham};
use molrs::core::{Atomistic, Element, PropValue, keys};
use std::collections::HashSet;

/// The water model used to fit the Joung–Cheatham ion parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JoungCheathamWater {
    /// Three-site TIP3P.
    Tip3p,
    /// Extended simple point charge.
    Spce,
    /// Four-site TIP4P-Ew.
    Tip4pew,
}

impl JoungCheathamWater {
    /// Look up a model by its AMBER filename suffix.
    pub fn from_name(name: &str) -> Result<Self, String> {
        match name {
            "tip3p" => Ok(Self::Tip3p),
            "spce" => Ok(Self::Spce),
            "tip4pew" => Ok(Self::Tip4pew),
            _ => Err(format!(
                "unknown water model {name:?}, expected tip3p, spce or tip4pew"
            )),
        }
    }

    /// Water model suffix.
    pub fn name(self) -> &'static str {
        match self {
            Self::Tip3p => "tip3p",
            Self::Spce => "spce",
            Self::Tip4pew => "tip4pew",
        }
    }

    fn table(self) -> ParmTable {
        match self {
            Self::Tip3p => joung_cheatham::TIP3P,
            Self::Spce => joung_cheatham::SPCE,
            Self::Tip4pew => joung_cheatham::TIP4PEW,
        }
    }
}

/// Assign the mass, unit charge and Lennard-Jones parameters of free
/// alkali-metal cations and halide anions. Supply ions as a disconnected
/// graph, separately from the solvent. Each formal charge must be explicit.
///
/// These parameters were fitted for Ewald electrostatics. The output uses
/// AMBER units and mixing rules. Choose the long-range solver in the engine.
///
/// ```
/// use molrs::core::{Atomistic, Element, keys};
/// use molrs::ff::typifier::{JoungCheathamTypifier, JoungCheathamWater, Typing};
/// use molrs::props;
/// let mut ions = Atomistic::new();
/// ions.add_atom(props! {keys::ATOMIC_NUMBER => Element::Cl, keys::FORMAL_CHARGE => -1.0})?;
/// let mut typing = Typing::new(JoungCheathamTypifier::new(JoungCheathamWater::Tip3p));
/// let typed = typing.typify(&ions)?;
/// assert_eq!(typed.atoms().next().unwrap().1.get_str(keys::TYPE), Some("Cl-"));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone)]
pub struct JoungCheathamTypifier {
    water: JoungCheathamWater,
    library: ForceField,
}

impl JoungCheathamTypifier {
    /// Use the table fitted for this water model.
    pub fn new(water: JoungCheathamWater) -> Self {
        let library = amber_nonbonded(water.table())
            .expect("the three compiled Joung-Cheatham ion tables are conflict-free");
        Self { water, library }
    }
}

impl Typifier for JoungCheathamTypifier {
    fn source_forcefield(&self) -> &ForceField {
        &self.library
    }

    fn assign(&self, graph: &mut Atomistic) -> Result<TypeAssignment, TypingError> {
        let mut constrained = graph.n_bonds()
            + graph.n_angles()
            + graph.n_dihedrals()
            + graph.n_impropers()
            + graph.n_ports()
            != 0;
        for block in graph.term_blocks() {
            constrained |= graph.n_terms(block).map_err(TypingError::malformed)? != 0;
        }
        if constrained || graph.n_atoms() == 0 {
            return Err(TypingError::malformed(
                "expected disconnected monatomic ions",
            ));
        }
        let mut assignment = TypeAssignment::default();
        let table = self.water.table();
        let mut used = HashSet::new();
        for (i, (_, atom)) in graph.atoms().enumerate() {
            let element = atom
                .atomic_number()
                .and_then(Element::by_number)
                .ok_or_else(|| TypingError::malformed(format!("missing element on ion {i}")))?;
            let charge = atom.get(keys::FORMAL_CHARGE).and_then(PropValue::as_f64);
            let sign = match charge {
                Some(1.0) => '+',
                Some(-1.0) => '-',
                _ => {
                    return Err(TypingError::malformed(format!(
                        "ion {i} requires formal charge +1 or -1"
                    )));
                }
            };
            if atom
                .get(keys::H_COUNT)
                .is_some_and(|q| q.as_f64() != Some(0.0))
            {
                return Err(TypingError::malformed(format!(
                    "ion {i} has attached hydrogens"
                )));
            }
            let label = format!("{}{sign}", element.symbol());
            let row = table
                .masses
                .iter()
                .find(|row| row.atom_type == label)
                .ok_or_else(|| TypingError::MissingAtomType {
                    table: table.name.to_owned(),
                    detail: format!("ion {i} ({label})"),
                })?;
            used.insert(row.atom_type);
            assignment.nodes.push(vec![
                (
                    keys::TYPE.to_owned(),
                    Annotation::Type {
                        style: "full".to_owned(),
                        name: label,
                        endpoints: Vec::new(),
                        params: Params::from_iter([("mass", row.mass)]),
                    },
                ),
                (
                    keys::CHARGE.to_owned(),
                    Annotation::Value(f64::from(atom.formal_charge()).into()),
                ),
            ]);
        }
        assignment.declare_styles_of(&self.library);
        assignment.add_pairs_among(&self.library, &used);
        Ok(assignment)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ff::typifier::Typing;
    use molrs::props;

    #[test]
    fn every_ion_has_a_positive_self_row_and_an_integer_charge() {
        use JoungCheathamWater::*;
        for model in [Tip3p, Spce, Tip4pew] {
            let mut ions = Atomistic::new();
            for row in model.table().masses {
                let (symbol, sign) = row.atom_type.split_at(row.atom_type.len() - 1);
                let element = Element::by_symbol(symbol).unwrap();
                let q = if sign == "+" { 1.0 } else { -1.0 };
                ions.add_atom(props! {keys::ATOMIC_NUMBER => element, keys::FORMAL_CHARGE => q})
                    .unwrap();
            }
            let typifier = JoungCheathamTypifier::new(model);
            let terms = typifier.assign(&mut ions).unwrap();
            assert_eq!(terms.pairs.len(), 9);
            for (i, (_, name, ends, params)) in terms.pairs.iter().enumerate() {
                let row = model.table().nonbonded[i];
                assert_eq!(name, model.table().name_of(row.atom_type));
                assert_eq!(ends.as_slice(), [name.as_str(), name.as_str()]);
                let radius =
                    params.get("sigma").unwrap().as_num().unwrap() * 2f64.powf(1.0 / 6.0) / 2.0;
                assert!((radius - row.r_min_half).abs() < 1e-14);
                assert!(params.get("epsilon").unwrap().as_num().unwrap() > 0.0);
            }
            let typed = Typing::new(typifier).typify(&ions).unwrap();
            for (_, ion) in typed.atoms() {
                assert_eq!(
                    ion.get_f64(keys::CHARGE),
                    Some(f64::from(ion.formal_charge()))
                );
            }
        }
    }

    #[test]
    fn neutral_fractional_or_bound_atoms_are_refused() {
        let mut typing = Typing::new(JoungCheathamTypifier::new(JoungCheathamWater::Spce));
        let mut malformed = Atomistic::new();
        assert!(
            malformed
                .add_atom(props! {keys::ATOMIC_NUMBER => Element::Cl, keys::FORMAL_CHARGE => -0.99})
                .is_err()
        );
        for charge in [0.0, -2.0, 1.0] {
            let mut ions = Atomistic::new();
            ions.add_atom(
                props! {keys::ATOMIC_NUMBER => Element::Cl, keys::FORMAL_CHARGE => charge},
            )
            .unwrap();
            assert!(typing.typify(&ions).is_err());
        }
        let mut pair = Atomistic::new();
        let a = pair
            .add_atom(props! {keys::ATOMIC_NUMBER => Element::Cl, keys::FORMAL_CHARGE => -1.0})
            .unwrap();
        let b = pair
            .add_atom(props! {keys::ATOMIC_NUMBER => Element::Na, keys::FORMAL_CHARGE => 1.0})
            .unwrap();
        pair.add_bond(a, b, props! {}).unwrap();
        assert!(typing.typify(&pair).is_err());
        assert!(typing.forcefield().styles().is_empty());
    }
}
