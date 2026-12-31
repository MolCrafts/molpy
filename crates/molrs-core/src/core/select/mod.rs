//! Atom selection: a small expression language evaluated over a frame's
//! atoms.
//!
//! A [`Selection`] turns text such as `within 5 of (res_name LIG) and not
//! element H` into a boolean mask, one entry per row of the frame's `atoms`
//! block. A [`Formula`] evaluates the same language to one number per atom
//! (`sqrt(x^2 + y^2)`), for a computed column. Every binding — Python, the
//! browser, C — parses and evaluates through this module, so one expression
//! means the same atoms everywhere.
//!
//! # The language
//!
//! Column names are the frame's own (`res_name`, `res_id`, `chain`,
//! `mol_id`, `charge`, `x` …, as [`keys`](crate::core::keys) spells them);
//! there is no second vocabulary of keywords for them.
//!
//! | Form | Selects |
//! |---|---|
//! | `name CA CB`, `res_name ALA GLY` | rows whose column holds one of the listed values |
//! | `name C*`, `name H?1` | text values with `*` / `?` wildcards (quote to match literally) |
//! | `res_id 1:10 15` | numeric values, `lo:hi` inclusive |
//! | `element C Cl` | species, from `element` symbols or `atomic_number`; case-insensitive |
//! | `index 0:99` | row positions |
//! | `charge < 0`, `x + y >= 2`, `name == "CA"` | comparisons (`== != < <= > >=`) of arithmetic (`+ - * / % ^`, `abs sqrt exp log sin cos tan floor ceil min max`) |
//! | `a and b`, `a or b`, `not a`, `( … )`, `all`, `none` | logic; `and` binds tighter than `or` |
//! | `within 5 of a` | rows within 5 Å of any row of `a` (minimum image in a periodic box), `a` included |
//! | `bonded a` | rows sharing a bond (`bonds.atomi` / `atomj`) with a row of `a` |
//! | `byres a`, `bymol a` | whole residues (`chain`, `res_id`, `icode`) / molecules (`mol_id`) that hold a row of `a` |
//! | `$name` | a mask the caller supplies under that name |
//!
//! `within`, `bonded`, `byres` and `bymol` bind like `not`: `within 5 of
//! res_name LIG and name CA` is `(within 5 of res_name LIG) and name CA`.
//! A null cell never matches. A bare word in an expression is a column; quote
//! a text value there (`res_name == "LIG"`), as membership lists need not.
//!
//! # Example
//!
//! ```
//! use std::collections::HashMap;
//! use molrs::core::{Block, Frame, Selection};
//! use ndarray::Array1;
//!
//! let mut atoms = Block::new();
//! let names: Vec<String> = ["N", "CA", "C"].map(String::from).to_vec();
//! atoms.insert("name", Array1::from_vec(names).into_dyn(), None)?;
//! atoms.insert("x", Array1::from_vec(vec![0.0, 1.5, 2.5]).into_dyn(), None)?;
//! let mut frame = Frame::new();
//! frame.insert("atoms", atoms);
//!
//! let picked = Selection::parse("name C* and x > 2")?.mask(&frame, &HashMap::new())?;
//! assert_eq!(picked, [false, false, true]);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use std::collections::HashMap;
use std::ops::Range;

use crate::core::Frame;
use crate::op::F;

mod eval;
mod lexer;
mod parser;

use eval::{Scope, Val};
use parser::{Expr, Kind, parse};

/// Why an expression was refused: a message and the byte range of the
/// expression text it is about.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SelectError {
    /// What is wrong.
    pub message: String,
    /// Byte range of the offending part of the expression text.
    pub span: Range<usize>,
}

impl SelectError {
    fn new(message: impl Into<String>, span: Range<usize>) -> Self {
        Self {
            message: message.into(),
            span,
        }
    }
}

impl std::fmt::Display for SelectError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} (at {}..{})",
            self.message, self.span.start, self.span.end
        )
    }
}

impl std::error::Error for SelectError {}

/// Evaluate `root` over `frame`'s atoms; a frame without an `atoms` block
/// has no rows.
fn evaluate<'a>(
    root: &Expr,
    frame: &'a Frame,
    named: &'a HashMap<String, Vec<bool>>,
) -> Option<Result<Val<'a>, SelectError>> {
    let atoms = frame.get("atoms")?;
    let scope = Scope {
        frame,
        atoms,
        n: atoms.n_rows().unwrap_or(0),
        named,
    };
    Some(scope.eval(root))
}

/// A parsed selection expression: a condition over atoms.
#[derive(Debug, Clone, PartialEq)]
pub struct Selection {
    text: String,
    root: Expr,
}

impl Selection {
    /// Parse `text`.
    ///
    /// # Errors
    ///
    /// [`SelectError`] for text that does not parse, or that is a value
    /// rather than a condition (`x + 1`).
    pub fn parse(text: &str) -> Result<Self, SelectError> {
        let root = parse(text)?;
        if !(root.kind.is_boolean() || matches!(root.kind, Kind::Column(_))) {
            return Err(SelectError::new(
                "a selection is a condition, not a value (compare it: x > 0)",
                root.span,
            ));
        }
        Ok(Self {
            text: text.to_string(),
            root,
        })
    }

    /// The expression text.
    pub fn text(&self) -> &str {
        &self.text
    }

    /// One flag per row of `frame`'s `atoms` block (empty without one).
    /// `named` supplies the masks `$name` refers to.
    ///
    /// # Errors
    ///
    /// [`SelectError`] naming the part of the expression that cannot be
    /// evaluated on this frame: a column it lacks, a type mismatch (a text
    /// value for a numeric column), `within` without coordinates, an unknown
    /// `$name`.
    pub fn mask(
        &self,
        frame: &Frame,
        named: &HashMap<String, Vec<bool>>,
    ) -> Result<Vec<bool>, SelectError> {
        match evaluate(&self.root, frame, named) {
            None => Ok(Vec::new()),
            Some(Ok(Val::Mask(mask))) => Ok(mask),
            Some(Ok(_)) => Err(SelectError::new(
                "a selection is a condition: this column is not boolean",
                self.root.span.clone(),
            )),
            Some(Err(e)) => Err(e),
        }
    }
}

/// A parsed formula: one number per atom, for a computed column.
#[derive(Debug, Clone, PartialEq)]
pub struct Formula {
    text: String,
    root: Expr,
}

impl Formula {
    /// Parse `text`.
    ///
    /// # Errors
    ///
    /// [`SelectError`] for text that does not parse.
    pub fn parse(text: &str) -> Result<Self, SelectError> {
        Ok(Self {
            text: text.to_string(),
            root: parse(text)?,
        })
    }

    /// The expression text.
    pub fn text(&self) -> &str {
        &self.text
    }

    /// One value per row of `frame`'s `atoms` block (empty without one); a
    /// condition counts 1 where it holds and 0 elsewhere, a null cell
    /// yields NaN.
    ///
    /// # Errors
    ///
    /// [`SelectError`] naming the part of the expression that cannot be
    /// evaluated on this frame, or a formula that is text.
    pub fn values(&self, frame: &Frame) -> Result<Vec<F>, SelectError> {
        let named = HashMap::new();
        let Some(result) = evaluate(&self.root, frame, &named) else {
            return Ok(Vec::new());
        };
        let n = frame.get("atoms").and_then(|a| a.n_rows()).unwrap_or(0);
        match result? {
            Val::Nums(values) => Ok(values),
            Val::Scalar(v) => Ok(vec![v; n]),
            Val::Mask(mask) => Ok(mask
                .into_iter()
                .map(|b| if b { 1.0 } else { 0.0 })
                .collect()),
            Val::Texts(..) | Val::Text(_) => Err(SelectError::new(
                "a formula is a number, not text",
                self.root.span.clone(),
            )),
        }
    }
}

#[cfg(test)]
mod tests;
