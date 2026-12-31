//! Recursive-descent parser of the selection language.
//!
//! ```text
//! or      := and ("or" and)*
//! and     := not ("and" not)*
//! not     := "not" not | "within" NUM "of" not | "bonded" not
//!          | "byres" not | "bymol" not | compare
//! compare := sum (CMP sum)?
//! sum     := product (("+" | "-") product)*
//! product := unary (("*" | "/" | "%") unary)*
//! unary   := "-" unary | power
//! power   := primary ("^" unary)?
//! primary := NUM | STR | "(" or ")" | "$" WORD | "all" | "none"
//!          | WORD "(" (or ("," or)*)? ")"      -- a function
//!          | WORD value*                       -- a column, or a membership test
//! value   := NUM (":" NUM)? | WORD | STR
//! ```

use std::ops::Range;

use super::SelectError;
use super::lexer::{Tok, Token, lex};

/// Words with a meaning of their own; never a column name or a bare value.
const KEYWORDS: &[&str] = &[
    "and", "or", "not", "all", "none", "within", "of", "bonded", "byres", "bymol",
];

/// The unary and binary functions a formula may call.
pub(super) const FUNCTIONS: &[(&str, usize)] = &[
    ("abs", 1),
    ("sqrt", 1),
    ("exp", 1),
    ("log", 1),
    ("sin", 1),
    ("cos", 1),
    ("tan", 1),
    ("floor", 1),
    ("ceil", 1),
    ("min", 2),
    ("max", 2),
];

/// A node of the expression tree and the source range it was parsed from.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Expr {
    pub kind: Kind,
    pub span: Range<usize>,
}

#[derive(Debug, Clone, PartialEq)]
pub(super) enum Kind {
    All,
    None,
    Num(f64),
    Str(String),
    /// A column by name (`index` is the row position).
    Column(String),
    /// `column v1 v2 lo:hi …`: the row's value is one of the listed ones.
    Member {
        column: String,
        values: Vec<Value>,
    },
    Compare(&'static str, Box<Expr>, Box<Expr>),
    Arith(char, Box<Expr>, Box<Expr>),
    Neg(Box<Expr>),
    Call(String, Vec<Expr>),
    Not(Box<Expr>),
    And(Box<Expr>, Box<Expr>),
    Or(Box<Expr>, Box<Expr>),
    Within(f64, Box<Expr>),
    Bonded(Box<Expr>),
    ByRes(Box<Expr>),
    ByMol(Box<Expr>),
    /// `$name`: a mask the caller supplies.
    Named(String),
}

impl Kind {
    /// Whether this node always yields a mask (independent of column types).
    pub fn is_boolean(&self) -> bool {
        matches!(
            self,
            Kind::All
                | Kind::None
                | Kind::Member { .. }
                | Kind::Compare(..)
                | Kind::Not(_)
                | Kind::And(..)
                | Kind::Or(..)
                | Kind::Within(..)
                | Kind::Bonded(_)
                | Kind::ByRes(_)
                | Kind::ByMol(_)
                | Kind::Named(_)
        )
    }
}

/// One entry of a membership list.
#[derive(Debug, Clone, PartialEq)]
pub(super) enum Value {
    /// A literal; `num` is set when the text reads as a number.
    Lit {
        text: String,
        num: Option<f64>,
        quoted: bool,
        span: Range<usize>,
    },
    /// `lo:hi`, inclusive at both ends.
    Range {
        lo: f64,
        hi: f64,
        span: Range<usize>,
    },
}

/// Parse `text` into an expression tree.
pub(super) fn parse(text: &str) -> Result<Expr, SelectError> {
    let tokens = lex(text)?;
    if tokens.is_empty() {
        return Err(SelectError::new("empty expression", 0..text.len()));
    }
    let mut p = Parser {
        tokens,
        at: 0,
        len: text.len(),
    };
    let expr = p.or()?;
    if let Some(extra) = p.peek() {
        return Err(SelectError::new(
            "unexpected text after the expression (missing 'and' / 'or'?)",
            extra.span.clone(),
        ));
    }
    Ok(expr)
}

struct Parser {
    tokens: Vec<Token>,
    at: usize,
    len: usize,
}

fn keyword(tok: &Tok, word: &str) -> bool {
    matches!(tok, Tok::Word(w) if w == word)
}

impl Parser {
    fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.at)
    }

    fn peek_kind(&self) -> Option<&Tok> {
        self.peek().map(|t| &t.kind)
    }

    fn next(&mut self) -> Result<Token, SelectError> {
        let token =
            self.tokens.get(self.at).cloned().ok_or_else(|| {
                SelectError::new("unexpected end of expression", self.len..self.len)
            })?;
        self.at += 1;
        Ok(token)
    }

    fn eat_keyword(&mut self, word: &str) -> bool {
        let hit = self.peek_kind().is_some_and(|t| keyword(t, word));
        if hit {
            self.at += 1;
        }
        hit
    }

    fn join(start: &Range<usize>, end: &Range<usize>) -> Range<usize> {
        start.start..end.end
    }

    fn binary(
        &mut self,
        lower: fn(&mut Self) -> Result<Expr, SelectError>,
        word: &str,
        build: fn(Box<Expr>, Box<Expr>) -> Kind,
    ) -> Result<Expr, SelectError> {
        let mut lhs = lower(self)?;
        while self.eat_keyword(word) {
            let rhs = lower(self)?;
            let span = Self::join(&lhs.span, &rhs.span);
            lhs = Expr {
                kind: build(Box::new(lhs), Box::new(rhs)),
                span,
            };
        }
        Ok(lhs)
    }

    fn or(&mut self) -> Result<Expr, SelectError> {
        self.binary(Self::and, "or", Kind::Or)
    }

    fn and(&mut self) -> Result<Expr, SelectError> {
        self.binary(Self::not, "and", Kind::And)
    }

    fn prefix(
        &mut self,
        start: Range<usize>,
        build: fn(Box<Expr>) -> Kind,
    ) -> Result<Expr, SelectError> {
        let inner = self.not()?;
        let span = Self::join(&start, &inner.span);
        Ok(Expr {
            kind: build(Box::new(inner)),
            span,
        })
    }

    fn not(&mut self) -> Result<Expr, SelectError> {
        let Some(token) = self.peek().cloned() else {
            return Err(SelectError::new(
                "unexpected end of expression",
                self.len..self.len,
            ));
        };
        let Tok::Word(word) = &token.kind else {
            return self.compare();
        };
        match word.as_str() {
            "not" => {
                self.at += 1;
                self.prefix(token.span, Kind::Not)
            }
            "bonded" => {
                self.at += 1;
                self.prefix(token.span, Kind::Bonded)
            }
            "byres" => {
                self.at += 1;
                self.prefix(token.span, Kind::ByRes)
            }
            "bymol" => {
                self.at += 1;
                self.prefix(token.span, Kind::ByMol)
            }
            "within" => {
                self.at += 1;
                let radius = self.next()?;
                let Tok::Num(r, _) = radius.kind else {
                    return Err(SelectError::new(
                        "within needs a distance: within 5 of …",
                        radius.span,
                    ));
                };
                if !(r.is_finite() && r >= 0.0) {
                    return Err(SelectError::new(
                        "within distance must be finite and non-negative",
                        radius.span,
                    ));
                }
                let of = self.next()?;
                if !keyword(&of.kind, "of") {
                    return Err(SelectError::new(
                        "expected 'of' after the within distance",
                        of.span,
                    ));
                }
                let inner = self.not()?;
                let span = Self::join(&token.span, &inner.span);
                Ok(Expr {
                    kind: Kind::Within(r, Box::new(inner)),
                    span,
                })
            }
            _ => self.compare(),
        }
    }

    fn compare(&mut self) -> Result<Expr, SelectError> {
        let lhs = self.sum()?;
        let Some(Tok::Cmp(op)) = self.peek_kind().cloned() else {
            return Ok(lhs);
        };
        self.at += 1;
        let rhs = self.sum()?;
        let span = Self::join(&lhs.span, &rhs.span);
        Ok(Expr {
            kind: Kind::Compare(op, Box::new(lhs), Box::new(rhs)),
            span,
        })
    }

    fn arith(
        &mut self,
        lower: fn(&mut Self) -> Result<Expr, SelectError>,
        ops: &[char],
    ) -> Result<Expr, SelectError> {
        let mut lhs = lower(self)?;
        while let Some(Tok::Arith(op)) = self.peek_kind().cloned() {
            if !ops.contains(&op) {
                break;
            }
            self.at += 1;
            let rhs = lower(self)?;
            let span = Self::join(&lhs.span, &rhs.span);
            lhs = Expr {
                kind: Kind::Arith(op, Box::new(lhs), Box::new(rhs)),
                span,
            };
        }
        Ok(lhs)
    }

    fn sum(&mut self) -> Result<Expr, SelectError> {
        self.arith(Self::product, &['+', '-'])
    }

    fn product(&mut self) -> Result<Expr, SelectError> {
        self.arith(Self::unary, &['*', '/', '%'])
    }

    fn unary(&mut self) -> Result<Expr, SelectError> {
        if let Some(token) = self.peek().cloned()
            && token.kind == Tok::Arith('-')
        {
            self.at += 1;
            let inner = self.unary()?;
            let span = Self::join(&token.span, &inner.span);
            return Ok(Expr {
                kind: Kind::Neg(Box::new(inner)),
                span,
            });
        }
        self.power()
    }

    fn power(&mut self) -> Result<Expr, SelectError> {
        let base = self.primary()?;
        if self.peek_kind() != Some(&Tok::Arith('^')) {
            return Ok(base);
        }
        self.at += 1;
        let exponent = self.unary()?;
        let span = Self::join(&base.span, &exponent.span);
        Ok(Expr {
            kind: Kind::Arith('^', Box::new(base), Box::new(exponent)),
            span,
        })
    }

    fn primary(&mut self) -> Result<Expr, SelectError> {
        let token = self.next()?;
        let leaf = |kind| Expr {
            kind,
            span: token.span.clone(),
        };
        match &token.kind {
            Tok::Num(value, _) => Ok(leaf(Kind::Num(*value))),
            Tok::Str(text) => Ok(leaf(Kind::Str(text.clone()))),
            Tok::LParen => {
                let inner = self.or()?;
                let close = self.next()?;
                if close.kind != Tok::RParen {
                    return Err(SelectError::new("expected ')'", close.span));
                }
                Ok(Expr {
                    kind: inner.kind,
                    span: Self::join(&token.span, &close.span),
                })
            }
            Tok::Dollar => {
                let name = self.next()?;
                let Tok::Word(word) = name.kind else {
                    return Err(SelectError::new(
                        "expected a selection name after '$'",
                        name.span,
                    ));
                };
                Ok(Expr {
                    kind: Kind::Named(word),
                    span: Self::join(&token.span, &name.span),
                })
            }
            Tok::Word(word) if word == "all" => Ok(leaf(Kind::All)),
            Tok::Word(word) if word == "none" => Ok(leaf(Kind::None)),
            Tok::Word(word) if KEYWORDS.contains(&word.as_str()) => Err(SelectError::new(
                format!("'{word}' cannot start an operand"),
                token.span,
            )),
            Tok::Word(word) if self.peek_kind() == Some(&Tok::LParen) => {
                self.call(word.clone(), token.span)
            }
            Tok::Word(word) => self.column(word.clone(), token.span),
            _ => Err(SelectError::new(
                "expected a value, a column or '('",
                token.span,
            )),
        }
    }

    fn call(&mut self, name: String, start: Range<usize>) -> Result<Expr, SelectError> {
        let Some(&(_, arity)) = FUNCTIONS.iter().find(|(f, _)| *f == name) else {
            let known: Vec<&str> = FUNCTIONS.iter().map(|(f, _)| *f).collect();
            return Err(SelectError::new(
                format!("unknown function '{name}' (known: {})", known.join(", ")),
                start,
            ));
        };
        self.at += 1; // '('
        let mut args = Vec::new();
        if self.peek_kind() != Some(&Tok::RParen) {
            loop {
                args.push(self.or()?);
                if self.peek_kind() != Some(&Tok::Comma) {
                    break;
                }
                self.at += 1;
            }
        }
        let close = self.next()?;
        if close.kind != Tok::RParen {
            return Err(SelectError::new("expected ')' or ','", close.span));
        }
        let span = Self::join(&start, &close.span);
        if args.len() != arity {
            return Err(SelectError::new(
                format!("{name} takes {arity} argument(s), got {}", args.len()),
                span,
            ));
        }
        Ok(Expr {
            kind: Kind::Call(name, args),
            span,
        })
    }

    /// A column reference, or — when values follow — a membership test.
    fn column(&mut self, column: String, start: Range<usize>) -> Result<Expr, SelectError> {
        let mut values = Vec::new();
        let mut end = start.clone();
        while let Some(token) = self.peek().cloned() {
            let value = match token.kind {
                Tok::Num(lo, text) => {
                    self.at += 1;
                    if self.peek_kind() == Some(&Tok::Colon) {
                        self.at += 1;
                        let upper = self.next()?;
                        let Tok::Num(hi, _) = upper.kind else {
                            return Err(SelectError::new(
                                "a range needs a number after ':'",
                                upper.span,
                            ));
                        };
                        Value::Range {
                            lo,
                            hi,
                            span: Self::join(&token.span, &upper.span),
                        }
                    } else {
                        Value::Lit {
                            text,
                            num: Some(lo),
                            quoted: false,
                            span: token.span,
                        }
                    }
                }
                Tok::Word(word) if !KEYWORDS.contains(&word.as_str()) => {
                    self.at += 1;
                    Value::Lit {
                        text: word,
                        num: None,
                        quoted: false,
                        span: token.span,
                    }
                }
                Tok::Str(text) => {
                    self.at += 1;
                    Value::Lit {
                        text,
                        num: None,
                        quoted: true,
                        span: token.span,
                    }
                }
                _ => break,
            };
            end = match &value {
                Value::Lit { span, .. } | Value::Range { span, .. } => span.clone(),
            };
            values.push(value);
        }
        let span = Self::join(&start, &end);
        Ok(Expr {
            kind: if values.is_empty() {
                Kind::Column(column)
            } else {
                Kind::Member { column, values }
            },
            span,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kind(text: &str) -> Kind {
        parse(text).unwrap().kind
    }

    #[test]
    fn and_binds_tighter_than_or() {
        let Kind::Or(_, rhs) = kind("all or none and all") else {
            panic!("or at the root");
        };
        assert!(matches!(rhs.kind, Kind::And(..)));
    }

    #[test]
    fn a_column_followed_by_values_is_a_membership_test() {
        let Kind::Member { column, values } = kind("res_id 1:10 15") else {
            panic!("membership");
        };
        assert_eq!(column, "res_id");
        assert!(matches!(
            values[0],
            Value::Range {
                lo: 1.0,
                hi: 10.0,
                ..
            }
        ));
        assert!(matches!(
            &values[1],
            Value::Lit {
                num: Some(15.0),
                ..
            }
        ));
        assert!(matches!(kind("x > 1"), Kind::Compare(">", ..)));
        assert!(matches!(kind("x"), Kind::Column(_)));
    }

    #[test]
    fn within_takes_a_distance_and_binds_like_not() {
        let Kind::And(lhs, _) = kind("within 5 of res_name LIG and name CA") else {
            panic!("and at the root");
        };
        assert!(matches!(lhs.kind, Kind::Within(5.0, _)));
    }

    #[test]
    fn arithmetic_precedence() {
        // 1 + 2 * 3 ^ 2 = 1 + (2 * (3 ^ 2))
        let Kind::Arith('+', _, rhs) = kind("1 + 2 * 3 ^ 2") else {
            panic!("sum at the root");
        };
        let Kind::Arith('*', _, pow) = &rhs.kind else {
            panic!("product");
        };
        assert!(matches!(pow.kind, Kind::Arith('^', ..)));
    }

    #[test]
    fn errors_name_the_offending_span() {
        let text = "name CA and";
        assert_eq!(parse(text).unwrap_err().span, text.len()..text.len());
        assert!(parse("within x of all").is_err());
        assert!(parse("sqrt(1, 2)").is_err());
        assert!(parse("frobnicate(x)").is_err());
        assert!(parse("(all").is_err());
        assert!(parse("").is_err());
    }
}
