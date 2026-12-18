//! The fields of a LAMMPS data / dump line: tokens, numbers, and type
//! references (a numeric type or a type label) with their label maps.

use crate::io::invalid_data;
use molrs::op::{F, I};
use std::collections::HashMap;

// General-format decimals with the exponent chosen after rounding. Use the
// same significant digits for both fixed and exponential presentation.
pub(super) fn number(value: F) -> std::io::Result<String> {
    if !value.is_finite() {
        return Err(invalid_data("expected a finite LAMMPS value"));
    }
    let decimal = format!("{value:.16e}");
    let (mantissa, exponent) = decimal.split_once('e').expect("exponential format");
    let exponent = exponent.parse::<i32>().expect("integer exponent");
    if !(-4..17).contains(&exponent) {
        let short = mantissa.trim_end_matches('0').trim_end_matches('.');
        return Ok(format!("{short}e{exponent:+03}"));
    }
    let precision = (16 - exponent) as usize;
    let fixed = format!("{value:.precision$}");
    if precision == 0 {
        Ok(fixed)
    } else {
        Ok(fixed.trim_end_matches('0').trim_end_matches('.').to_owned())
    }
}

/// Split a line on whitespace. Token count is small (≤ ~20); float parsing
/// dominates cost on large files, not the token `Vec`.
///
/// Inline comments (``# …``) are stripped first — LAMMPS data files from
/// VMD/TopoTools routinely write ``# element RES`` after atom rows and
/// ``# type-name`` after Masses; those must not pollute the column layout.
pub(crate) fn tokenize(line: &str) -> Vec<&str> {
    let code = line.split('#').next().unwrap_or(line);
    code.split_whitespace().collect()
}

pub(crate) fn parse_i(token: &str) -> std::io::Result<I> {
    token.parse::<I>().map_err(invalid_data)
}

pub(crate) fn parse_f(token: &str) -> std::io::Result<F> {
    token.parse::<F>().map_err(invalid_data)
}

/// Atom / bond / angle / … type as written in a data file.
#[derive(Debug, Clone)]
pub(crate) enum TypeRef {
    Id(I),
    Label(String),
}

impl TypeRef {
    pub(crate) fn parse(token: &str) -> Self {
        match token.parse::<I>() {
            Ok(id) => TypeRef::Id(id),
            Err(_) => TypeRef::Label(token.to_string()),
        }
    }

    /// The numeric type: the id as written, or the id a `* Type Labels`
    /// section declared for the label. An undeclared label is refused by
    /// name, as LAMMPS refuses it — never read as type 1.
    pub(crate) fn resolve(&self, label_to_id: &HashMap<String, I>) -> std::io::Result<I> {
        match self {
            TypeRef::Id(id) => Ok(*id),
            TypeRef::Label(label) => label_to_id.get(label).copied().ok_or_else(|| {
                invalid_data(format!(
                    "type label `{label}` is declared in no `* Type Labels` section"
                ))
            }),
        }
    }
}

pub(crate) fn invert_type_labels(id_to_label: &HashMap<String, String>) -> HashMap<String, I> {
    let mut out = HashMap::with_capacity(id_to_label.len());
    for (id_str, label) in id_to_label {
        if let Ok(id) = id_str.parse::<I>() {
            out.insert(label.clone(), id);
        }
    }
    out
}

pub(crate) fn labels_to_meta(id_to_label: &HashMap<String, String>) -> Option<String> {
    if id_to_label.is_empty() {
        return None;
    }
    Some(
        id_to_label
            .iter()
            .map(|(id, label)| format!("{id}:{label}"))
            .collect::<Vec<_>>()
            .join(","),
    )
}
