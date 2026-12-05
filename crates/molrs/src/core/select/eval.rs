//! Evaluating a parsed expression over a frame's atoms, column at a time.

use std::collections::HashMap;
use std::ops::Range;

use super::SelectError;
use super::parser::{Expr, Kind, Value};
use crate::core::{Block, Column, Element, Frame, NeighborQuery, Points, keys};
use crate::op::F;

/// What a node evaluates to, one entry per atom (or a constant).
pub(super) enum Val<'a> {
    Mask(Vec<bool>),
    /// Numbers; a null cell is NaN, which no comparison matches.
    Nums(Vec<F>),
    Scalar(F),
    /// A string column and its validity.
    Texts(&'a [String], Option<&'a [bool]>),
    Text(String),
}

/// The atoms an expression is evaluated over.
pub(super) struct Scope<'a> {
    pub frame: &'a Frame,
    pub atoms: &'a Block,
    pub n: usize,
    pub named: &'a HashMap<String, Vec<bool>>,
}

fn err(message: impl Into<String>, span: &Range<usize>) -> SelectError {
    SelectError::new(message, span.clone())
}

/// `pattern` (with `*` any run, `?` one character) matches all of `text`.
fn glob(pattern: &[u8], text: &[u8]) -> bool {
    let (mut p, mut t) = (0, 0);
    let (mut star, mut mark) = (None, 0);
    while t < text.len() {
        if p < pattern.len() && (pattern[p] == b'?' || pattern[p] == text[t]) {
            p += 1;
            t += 1;
        } else if p < pattern.len() && pattern[p] == b'*' {
            star = Some(p);
            mark = t;
            p += 1;
        } else if let Some(s) = star {
            p = s + 1;
            mark += 1;
            t = mark;
        } else {
            return false;
        }
    }
    pattern[p..].iter().all(|&c| c == b'*')
}

/// A one-value-per-row numeric column as `F`, nulls as NaN; `None` for a
/// string, boolean or complex column.
fn numbers(column: &Column, validity: Option<&[bool]>) -> Option<Vec<F>> {
    macro_rules! cast {
        ($arc:expr) => {
            $arc.iter().map(|&v| v as F).collect::<Vec<F>>()
        };
    }
    let mut values = match column {
        Column::Float(a) => a.iter().copied().collect(),
        Column::I8(a) => cast!(a),
        Column::I16(a) => cast!(a),
        Column::Int(a) => cast!(a),
        Column::I64(a) => cast!(a),
        Column::Uint(a) => cast!(a),
        Column::U8(a) => cast!(a),
        Column::U16(a) => cast!(a),
        Column::U32(a) => cast!(a),
        Column::Bool(_) | Column::String(_) | Column::C64(_) | Column::C128(_) => return None,
    };
    if let Some(valid) = validity {
        for (v, &ok) in values.iter_mut().zip(valid) {
            if !ok {
                *v = F::NAN;
            }
        }
    }
    Some(values)
}

impl<'a> Scope<'a> {
    pub fn eval(&self, expr: &Expr) -> Result<Val<'a>, SelectError> {
        let span = &expr.span;
        Ok(match &expr.kind {
            Kind::All => Val::Mask(vec![true; self.n]),
            Kind::None => Val::Mask(vec![false; self.n]),
            Kind::Num(v) => Val::Scalar(*v),
            Kind::Str(s) => Val::Text(s.clone()),
            Kind::Column(name) => self.column(name, span)?,
            Kind::Member { column, values } => Val::Mask(self.member(column, values, span)?),
            Kind::Compare(op, lhs, rhs) => {
                Val::Mask(self.compare(op, self.eval(lhs)?, self.eval(rhs)?, span)?)
            }
            Kind::Arith(op, lhs, rhs) => {
                let (a, b) = (self.number(lhs)?, self.number(rhs)?);
                let f = |x: F, y: F| match op {
                    '+' => x + y,
                    '-' => x - y,
                    '*' => x * y,
                    '/' => x / y,
                    '%' => x % y,
                    _ => x.powf(y),
                };
                zip_num(a, b, f)
            }
            Kind::Neg(inner) => map_num(self.number(inner)?, |x| -x),
            Kind::Call(name, args) => {
                let mut values = Vec::with_capacity(args.len());
                for arg in args {
                    values.push(self.number(arg)?);
                }
                call(name, values)
            }
            Kind::Not(inner) => Val::Mask(self.mask(inner)?.into_iter().map(|b| !b).collect()),
            Kind::And(lhs, rhs) => {
                let (a, b) = (self.mask(lhs)?, self.mask(rhs)?);
                Val::Mask(a.iter().zip(&b).map(|(x, y)| *x && *y).collect())
            }
            Kind::Or(lhs, rhs) => {
                let (a, b) = (self.mask(lhs)?, self.mask(rhs)?);
                Val::Mask(a.iter().zip(&b).map(|(x, y)| *x || *y).collect())
            }
            Kind::Within(radius, inner) => {
                Val::Mask(self.within(*radius, self.mask(inner)?, span)?)
            }
            Kind::Bonded(inner) => Val::Mask(self.bonded(self.mask(inner)?, span)?),
            Kind::ByRes(inner) => Val::Mask(self.by_residue(self.mask(inner)?, span)?),
            Kind::ByMol(inner) => {
                let molecule = self.key_column(keys::MOL_ID, "bymol", span)?;
                Val::Mask(spread_over_groups(self.mask(inner)?, |i| {
                    molecule[i].to_bits()
                }))
            }
            Kind::Named(name) => {
                let Some(mask) = self.named.get(name) else {
                    let mut known: Vec<&String> = self.named.keys().collect();
                    known.sort();
                    return Err(err(
                        format!("no selection named '{name}' (known: {known:?})"),
                        span,
                    ));
                };
                if mask.len() != self.n {
                    return Err(err(
                        format!(
                            "selection '{name}' has {} entries for {} atoms",
                            mask.len(),
                            self.n
                        ),
                        span,
                    ));
                }
                Val::Mask(mask.clone())
            }
        })
    }

    /// Evaluate `expr` as a condition.
    pub fn mask(&self, expr: &Expr) -> Result<Vec<bool>, SelectError> {
        match self.eval(expr)? {
            Val::Mask(mask) => Ok(mask),
            _ => Err(err(
                "expected a condition here, not a value (compare it: x > 0)",
                &expr.span,
            )),
        }
    }

    /// Evaluate `expr` as a number per atom (or a constant).
    pub fn number(&self, expr: &Expr) -> Result<Val<'a>, SelectError> {
        match self.eval(expr)? {
            v @ (Val::Nums(_) | Val::Scalar(_)) => Ok(v),
            _ => Err(err("expected a number here", &expr.span)),
        }
    }

    fn column(&self, name: &str, span: &Range<usize>) -> Result<Val<'a>, SelectError> {
        if name == "index" {
            return Ok(Val::Nums((0..self.n).map(|i| i as F).collect()));
        }
        let Some(column) = self.atoms.get(name) else {
            let mut known: Vec<&str> = self.atoms.keys().collect();
            known.sort_unstable();
            return Err(err(
                format!("no atom column '{name}' (columns: {known:?}); quote a text value"),
                span,
            ));
        };
        if column.shape().len() != 1 {
            return Err(err(
                format!("column '{name}' holds more than one value per atom"),
                span,
            ));
        }
        let validity = self.atoms.validity(name);
        if let Some(values) = numbers(column, validity) {
            return Ok(Val::Nums(values));
        }
        match column {
            Column::Bool(a) => Ok(Val::Mask(match validity {
                Some(valid) => a.iter().zip(valid).map(|(&v, &ok)| v && ok).collect(),
                None => a.iter().copied().collect(),
            })),
            Column::String(a) => a
                .as_slice()
                .map(|s| Val::Texts(s, validity))
                .ok_or_else(|| err(format!("column '{name}' is not contiguous"), span)),
            _ => Err(err(format!("column '{name}' holds complex numbers"), span)),
        }
    }

    /// A one-value-per-row numeric column used to group rows, required by
    /// `op`.
    fn key_column(&self, name: &str, op: &str, span: &Range<usize>) -> Result<Vec<F>, SelectError> {
        let column = self
            .atoms
            .get(name)
            .ok_or_else(|| err(format!("{op} needs an atom column '{name}'"), span))?;
        numbers(column, self.atoms.validity(name))
            .ok_or_else(|| err(format!("{op}: column '{name}' is not numeric"), span))
    }

    fn member(
        &self,
        column: &str,
        values: &[Value],
        span: &Range<usize>,
    ) -> Result<Vec<bool>, SelectError> {
        if column == keys::ELEMENT {
            return self.species(values, span);
        }
        match self.column(column, span)? {
            Val::Texts(texts, validity) => {
                let mut patterns = Vec::with_capacity(values.len());
                for value in values {
                    match value {
                        Value::Lit {
                            text, quoted, span, ..
                        } => {
                            if !quoted && self.atoms.get(text).is_some() {
                                return Err(err(
                                    format!(
                                        "'{text}' is an atom column: join conditions with 'and' \
                                         (quote it to match the text)"
                                    ),
                                    span,
                                ));
                            }
                            patterns.push((text.as_str(), !quoted && text.contains(['*', '?'])));
                        }
                        Value::Range { span, .. } => {
                            return Err(err(
                                format!("column '{column}' holds text; a range needs numbers"),
                                span,
                            ));
                        }
                    }
                }
                Ok(texts
                    .iter()
                    .enumerate()
                    .map(|(i, cell)| {
                        validity.is_none_or(|v| v[i])
                            && patterns.iter().any(|&(p, is_glob)| {
                                if is_glob {
                                    glob(p.as_bytes(), cell.as_bytes())
                                } else {
                                    p == cell
                                }
                            })
                    })
                    .collect())
            }
            Val::Nums(nums) => {
                let mut ranges = Vec::with_capacity(values.len());
                for value in values {
                    match value {
                        Value::Lit {
                            num: Some(v),
                            quoted: false,
                            ..
                        } => ranges.push((*v, *v)),
                        Value::Range { lo, hi, .. } => ranges.push((*lo, *hi)),
                        Value::Lit { text, span, .. } => {
                            return Err(err(
                                format!("column '{column}' holds numbers, not '{text}'"),
                                span,
                            ));
                        }
                    }
                }
                Ok(nums
                    .iter()
                    .map(|&v| ranges.iter().any(|&(lo, hi)| lo <= v && v <= hi))
                    .collect())
            }
            Val::Mask(flags) => {
                let mut wanted = [false; 2];
                for value in values {
                    match value {
                        Value::Lit {
                            num: Some(v),
                            quoted: false,
                            ..
                        } if *v == 0.0 || *v == 1.0 => {
                            wanted[*v as usize] = true;
                        }
                        Value::Lit { span, .. } | Value::Range { span, .. } => {
                            return Err(err(
                                format!("column '{column}' is boolean; list 0 or 1"),
                                span,
                            ));
                        }
                    }
                }
                Ok(flags.iter().map(|&f| wanted[usize::from(f)]).collect())
            }
            Val::Scalar(_) | Val::Text(_) => unreachable!("a column evaluates per atom"),
        }
    }

    /// `element C N …`: by species, read from `element` symbols or, without
    /// them, `atomic_number`. Symbols compare case-insensitively (`CL` is Cl).
    fn species(&self, values: &[Value], span: &Range<usize>) -> Result<Vec<bool>, SelectError> {
        let mut wanted = Vec::with_capacity(values.len());
        for value in values {
            let (text, span) = match value {
                Value::Lit { text, span, .. } => (text, span),
                Value::Range { span, .. } => {
                    return Err(err("element takes symbols, not a range", span));
                }
            };
            let element = Element::by_symbol(text)
                .ok_or_else(|| err(format!("unknown element '{text}'"), span))?;
            wanted.push(element.z());
        }
        let z: Vec<Option<u8>> =
            if let Some(Column::String(symbols)) = self.atoms.get(keys::ELEMENT) {
                let validity = self.atoms.validity(keys::ELEMENT);
                symbols
                    .iter()
                    .enumerate()
                    .map(|(i, s)| {
                        validity
                            .is_none_or(|v| v[i])
                            .then(|| Element::by_symbol(s).map(Element::z))
                            .flatten()
                    })
                    .collect()
            } else if let Some(column) = self.atoms.get(keys::ATOMIC_NUMBER) {
                numbers(column, self.atoms.validity(keys::ATOMIC_NUMBER))
                    .ok_or_else(|| err("atomic_number is not numeric", span))?
                    .into_iter()
                    .map(|v| (v.is_finite() && (0.0..=255.0).contains(&v)).then_some(v as u8))
                    .collect()
            } else {
                return Err(err(
                    "element needs an 'element' or 'atomic_number' atom column",
                    span,
                ));
            };
        Ok(z.iter()
            .map(|z| z.is_some_and(|z| wanted.contains(&z)))
            .collect())
    }

    fn compare(
        &self,
        op: &str,
        lhs: Val<'a>,
        rhs: Val<'a>,
        span: &Range<usize>,
    ) -> Result<Vec<bool>, SelectError> {
        let n = self.n;
        let test = |a: F, b: F| match op {
            "==" => a == b,
            "!=" => a != b && !a.is_nan() && !b.is_nan(),
            "<" => a < b,
            "<=" => a <= b,
            ">" => a > b,
            _ => a >= b,
        };
        let text_test = |a: &str, b: &str| -> Result<bool, SelectError> {
            match op {
                "==" => Ok(a == b),
                "!=" => Ok(a != b),
                _ => Err(err("text compares with == and != only", span)),
            }
        };
        let at = |v: &Val<'a>, i: usize| -> Option<F> {
            match v {
                Val::Nums(x) => Some(x[i]),
                Val::Scalar(x) => Some(*x),
                _ => None,
            }
        };
        match (&lhs, &rhs) {
            (Val::Nums(_) | Val::Scalar(_), Val::Nums(_) | Val::Scalar(_)) => Ok((0..n)
                .map(|i| test(at(&lhs, i).unwrap(), at(&rhs, i).unwrap()))
                .collect()),
            (Val::Texts(texts, valid), Val::Text(t)) | (Val::Text(t), Val::Texts(texts, valid)) => {
                let mut out = Vec::with_capacity(n);
                for (i, cell) in texts.iter().enumerate() {
                    out.push(valid.is_none_or(|v| v[i]) && text_test(cell, t)?);
                }
                Ok(out)
            }
            (Val::Texts(a, va), Val::Texts(b, vb)) => {
                let mut out = Vec::with_capacity(n);
                for i in 0..n {
                    let valid = va.is_none_or(|v| v[i]) && vb.is_none_or(|v| v[i]);
                    out.push(valid && text_test(&a[i], &b[i])?);
                }
                Ok(out)
            }
            (Val::Text(a), Val::Text(b)) => Ok(vec![text_test(a, b)?; n]),
            (Val::Mask(_), _) | (_, Val::Mask(_)) => {
                Err(err("a condition cannot be compared; use and / or", span))
            }
            _ => Err(err("cannot compare text with a number", span)),
        }
    }

    fn within(
        &self,
        radius: F,
        inner: Vec<bool>,
        span: &Range<usize>,
    ) -> Result<Vec<bool>, SelectError> {
        let selected: Vec<usize> = (0..self.n).filter(|&i| inner[i]).collect();
        if selected.is_empty() || radius == 0.0 {
            return Ok(inner);
        }
        let coord = |key: &str| -> Result<&'a [F], SelectError> {
            match self.atoms.get(key) {
                Some(Column::Float(a)) => a
                    .as_slice()
                    .ok_or_else(|| err(format!("column '{key}' is not contiguous"), span)),
                _ => Err(err("within needs float x / y / z atom columns", span)),
            }
        };
        let (x, y, z) = (coord(keys::X)?, coord(keys::Y)?, coord(keys::Z)?);
        let reference = ndarray::Array2::from_shape_fn((selected.len(), 3), |(k, axis)| {
            [x, y, z][axis][selected[k]]
        });
        let periodic = self
            .frame
            .simbox
            .as_ref()
            .is_some_and(|b| b.pbc().iter().any(|&p| p));
        let query = match &self.frame.simbox {
            Some(simbox) => NeighborQuery::new(simbox, reference.view(), radius),
            None => NeighborQuery::unbounded(reference.view(), radius),
        }
        .map_err(|e| err(e.to_string(), span))?;
        let mut out = inner;
        if periodic {
            for &i in query
                .query(Points::Columns([x, y, z]))
                .query_point_indices()
            {
                out[i as usize] = true;
            }
            return Ok(out);
        }
        // Without periodic axes the cell index spans only the reference
        // atoms' padded bounds, and a point beyond them is clamped into an
        // edge cell whose atoms it then scans: over a large system that is
        // every point times the reference set. A point more than `radius`
        // outside those bounds on any axis cannot be within `radius`, so
        // only the rest are queried.
        let mut lo = [F::INFINITY; 3];
        let mut hi = [F::NEG_INFINITY; 3];
        for &i in &selected {
            for (axis, c) in [x, y, z].into_iter().enumerate() {
                lo[axis] = lo[axis].min(c[i] - radius);
                hi[axis] = hi[axis].max(c[i] + radius);
            }
        }
        let candidates: Vec<usize> = (0..self.n)
            .filter(|&i| {
                !out[i]
                    && [x, y, z]
                        .into_iter()
                        .enumerate()
                        .all(|(axis, c)| (lo[axis]..=hi[axis]).contains(&c[i]))
            })
            .collect();
        let gather = |c: &[F]| candidates.iter().map(|&i| c[i]).collect::<Vec<F>>();
        let (cx, cy, cz) = (gather(x), gather(y), gather(z));
        for &k in query
            .query(Points::Columns([&cx, &cy, &cz]))
            .query_point_indices()
        {
            out[candidates[k as usize]] = true;
        }
        Ok(out)
    }

    fn bonded(&self, inner: Vec<bool>, span: &Range<usize>) -> Result<Vec<bool>, SelectError> {
        let mut out = vec![false; self.n];
        let Some(bonds) = self.frame.get("bonds") else {
            return Ok(out);
        };
        let ends = |key: &str| {
            bonds
                .get(key)
                .and_then(|c| numbers(c, None))
                .ok_or_else(|| err(format!("bonded needs a numeric bonds column '{key}'"), span))
        };
        let (from, to) = (ends(keys::ATOMI)?, ends(keys::ATOMJ)?);
        for (&a, &b) in from.iter().zip(&to) {
            let (i, j) = (a as usize, b as usize);
            if i >= self.n || j >= self.n {
                return Err(err(
                    format!("bond ({i}, {j}) names an atom past {}", self.n),
                    span,
                ));
            }
            out[j] |= inner[i];
            out[i] |= inner[j];
        }
        Ok(out)
    }

    /// Residues are told apart by `res_id`, within a `chain` and with an
    /// insertion code `icode` when the frame has those columns.
    fn by_residue(&self, inner: Vec<bool>, span: &Range<usize>) -> Result<Vec<bool>, SelectError> {
        let res_id = self.key_column(keys::RES_ID, "byres", span)?;
        let text = |key: &str| match self.atoms.get(key) {
            Some(Column::String(a)) => a.as_slice(),
            _ => None,
        };
        let (chain, icode) = (text(keys::CHAIN), text(keys::ICODE));
        Ok(spread_over_groups(inner, |i| {
            (
                chain.map(|c| c[i].as_str()),
                res_id[i].to_bits(),
                icode.map(|c| c[i].as_str()),
            )
        }))
    }
}

/// Every row whose group (by `key`) holds a selected row.
fn spread_over_groups<K: std::hash::Hash + Eq>(
    inner: Vec<bool>,
    key: impl Fn(usize) -> K,
) -> Vec<bool> {
    let mut hit: HashMap<K, bool> = HashMap::new();
    for (i, &selected) in inner.iter().enumerate() {
        *hit.entry(key(i)).or_insert(false) |= selected;
    }
    (0..inner.len()).map(|i| hit[&key(i)]).collect()
}

fn map_num<'a>(v: Val<'a>, f: impl Fn(F) -> F) -> Val<'a> {
    match v {
        Val::Scalar(x) => Val::Scalar(f(x)),
        Val::Nums(x) => Val::Nums(x.into_iter().map(f).collect()),
        other => other,
    }
}

fn zip_num<'a>(a: Val<'a>, b: Val<'a>, f: impl Fn(F, F) -> F) -> Val<'a> {
    match (a, b) {
        (Val::Scalar(x), Val::Scalar(y)) => Val::Scalar(f(x, y)),
        (Val::Nums(x), Val::Scalar(y)) => Val::Nums(x.into_iter().map(|v| f(v, y)).collect()),
        (Val::Scalar(x), Val::Nums(y)) => Val::Nums(y.into_iter().map(|v| f(x, v)).collect()),
        (Val::Nums(x), Val::Nums(y)) => {
            Val::Nums(x.into_iter().zip(y).map(|(u, v)| f(u, v)).collect())
        }
        _ => unreachable!("arguments are checked numeric"),
    }
}

fn call<'a>(name: &str, mut args: Vec<Val<'a>>) -> Val<'a> {
    if args.len() == 2 {
        let b = args.pop().unwrap();
        let a = args.pop().unwrap();
        return zip_num(a, b, if name == "min" { F::min } else { F::max });
    }
    let f: fn(F) -> F = match name {
        "abs" => F::abs,
        "sqrt" => F::sqrt,
        "exp" => F::exp,
        "log" => F::ln,
        "sin" => F::sin,
        "cos" => F::cos,
        "tan" => F::tan,
        "floor" => F::floor,
        _ => F::ceil,
    };
    map_num(args.pop().unwrap(), f)
}

#[cfg(test)]
mod tests {
    use super::glob;

    #[test]
    fn glob_matches_runs_and_single_characters() {
        assert!(glob(b"C*", b"CA"));
        assert!(glob(b"C*", b"C"));
        assert!(glob(b"H?1", b"HB1"));
        assert!(!glob(b"H?1", b"H1"));
        assert!(glob(b"*'", b"C1'"));
        assert!(!glob(b"C*", b"NC"));
    }
}
