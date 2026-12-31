//! A LAMMPS bonded coefficient belongs to a type. A valid scalar parameter
//! in a typed frame row takes precedence in the MolPy kernel, so the type
//! alone must reproduce that cell before its coefficient can be exported.

use std::collections::{HashMap, HashSet};

use crate::core::Frame;
use crate::ff::forcefield::ForceField;
use crate::ff::ir::{ParamKind, ParamSource};
use crate::ff::potential::form_kernel::{columns, numeric_column, retain_form_inputs, row_num};
use crate::ff::style_registry::{Kernel, Registry};
use crate::io::writer::ForceFieldWriteError;

pub(super) fn check(
    frame: &Frame,
    ff: &ForceField,
    reg: &Registry,
) -> Result<(), ForceFieldWriteError> {
    for style in ff.styles() {
        let category = style.category();
        let Some(cat) = reg.category(category) else {
            continue;
        };
        if cat.is_pair_driven() || category == "atom" {
            continue;
        }
        let Some(block) = frame.get(cat.block.as_ref()) else {
            continue;
        };
        let Some(types) = block.get("type").and_then(|c| c.get::<String>()) else {
            continue;
        };
        let Some((spec, Some(kernel))) = reg.style(category, style.name()) else {
            continue;
        };
        // Most typed frames have no inline coefficient columns.
        let has_scalar = block.keys().any(|key| {
            matches!(spec.declaration(key, false), Some((Some(p), false)) if p.kind == ParamKind::Scalar)
        });
        if spec.source != ParamSource::TypeRows || !has_scalar {
            continue;
        }
        let reads = match kernel {
            Kernel::Scalar(form) => form.inputs(),
            Kernel::Compound(form) => form.inputs(),
            Kernel::Expression(expr) => expr.variables(),
            Kernel::Constructor { .. } => continue,
        };
        let used: HashSet<&str> = types.iter().map(String::as_str).collect();
        let rows = style
            .defs()
            .types()
            .iter()
            .filter(|row| used.contains(row.name.as_str()))
            .map(|row| Ok((row.name.as_str(), spec.priced_row(&row.name, &row.params)?)))
            .collect::<Result<HashMap<_, _>, crate::ff::ir::IrError>>()?;
        if rows.is_empty() {
            continue;
        }
        let table = rows
            .iter()
            .map(|(&label, params)| (label, params))
            .collect::<Vec<_>>();
        let cols = retain_form_inputs(spec, columns(spec, &spec.params, &table)?, &reads);
        for col in cols {
            let Some(values) = numeric_column(block, &col.name) else {
                continue;
            };
            let valid = block.validity(&col.name);
            for (i, (label, value)) in types.iter().zip(values).enumerate() {
                if valid.is_some_and(|m| !m[i]) {
                    continue;
                }
                let Some(row) = rows.get(label.as_str()) else {
                    continue;
                };
                if let Some(expected) = row_num(spec, &col, row)
                    && value != expected
                {
                    let name = style.name();
                    let (block, key) = (&cat.block, &col.name);
                    return Err(format!(
                        "{block}.{key} row {i} is {value}, but {category} {name} type '{label}' \
                         specifies {expected}; a LAMMPS coefficient is shared by type"
                    )
                    .into());
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::Block;
    use crate::ff::ir::Params;
    use ndarray::array;

    #[test]
    fn only_an_effective_bonded_override_conflicts_with_the_written_coefficients() {
        let mut ff = ForceField::new("two torsions");
        let torsions = ff.def_style("dihedral", "periodic", Params::new()).unwrap();
        for (name, coeffs) in [
            (
                "bare",
                Params::from_iter([("k", 0.2), ("periodicity", 2.0)]),
            ),
            (
                "multi",
                Params::from_iter([
                    ("k1", 0.3),
                    ("periodicity1", 2.0),
                    ("k2", 0.8),
                    ("periodicity2", 3.0),
                ]),
            ),
        ] {
            torsions.def_type(name, &["C"; 4], coeffs).unwrap();
        }
        let mut block = Block::new();
        block
            .insert(
                "type",
                array!["bare".to_owned(), "multi".to_owned()].into_dyn(),
                None,
            )
            .unwrap();
        // The evaluator pads the one-term row at zero, and reads its bare k as k1.
        block
            .insert("k1", array![0.2, 0.3].into_dyn(), None)
            .unwrap();
        block
            .insert("k2", array![0.0, 0.8].into_dyn(), None)
            .unwrap();
        // A hole inherits the type value, a missing phase defaults to zero.
        block
            .insert(
                "phase1",
                array![90.0, 0.0].into_dyn(),
                Some(vec![false, true]),
            )
            .unwrap();
        let mut frame = Frame::new();
        frame.insert("dihedrals", block);
        ff.registry().with(|r| check(&frame, &ff, r)).unwrap();
        frame
            .get_mut("dihedrals")
            .unwrap()
            .insert("k2", array![0.7, 0.8].into_dyn(), None)
            .unwrap();
        let err = ff
            .registry()
            .with(|r| check(&frame, &ff, r))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("dihedrals.k2 row 0") && err.contains("'bare'"),
            "{err}"
        );
    }
}
