//! Tokens of the selection language.

use std::ops::Range;

use super::SelectError;

/// One token and the byte range of the source text it was read from.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Token {
    pub kind: Tok,
    pub span: Range<usize>,
}

#[derive(Debug, Clone, PartialEq)]
pub(super) enum Tok {
    /// A number literal; the source text is kept so it can also match a
    /// string column textually (`chain 1`).
    Num(f64, String),
    /// A bare word: a keyword, a column name, a function name or, in a value
    /// list, a string value.
    Word(String),
    /// A quoted string (`"C1'"`, `'N A'`).
    Str(String),
    LParen,
    RParen,
    Comma,
    Colon,
    Dollar,
    /// `+ - * / % ^`
    Arith(char),
    /// `== != < <= > >=`
    Cmp(&'static str),
}

/// Characters a bare word or number is made of. A prime belongs to words
/// (`C1'`, `O5'`), so a quote opens a string only at the start of a token.
fn is_word(c: char) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, '_' | '\'' | '*' | '?' | '.')
}

/// Split `text` into tokens.
pub(super) fn lex(text: &str) -> Result<Vec<Token>, SelectError> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let end_of = |k: usize| chars.get(k).map_or(text.len(), |&(at, _)| at);
    let mut out = Vec::new();
    let mut k = 0;
    while k < chars.len() {
        let (start, c) = chars[k];
        if c.is_whitespace() {
            k += 1;
            continue;
        }
        let single = |kind: Tok| Token {
            kind,
            span: start..start + c.len_utf8(),
        };
        match c {
            '(' => out.push(single(Tok::LParen)),
            ')' => out.push(single(Tok::RParen)),
            ',' => out.push(single(Tok::Comma)),
            ':' => out.push(single(Tok::Colon)),
            '$' => out.push(single(Tok::Dollar)),
            '+' | '-' | '*' | '/' | '%' | '^' => out.push(single(Tok::Arith(c))),
            '=' | '!' | '<' | '>' => {
                let next = chars.get(k + 1).map(|&(_, n)| n);
                let (op, len) = match (c, next) {
                    ('=', Some('=')) => ("==", 2),
                    ('!', Some('=')) => ("!=", 2),
                    ('<', Some('=')) => ("<=", 2),
                    ('>', Some('=')) => (">=", 2),
                    ('<', _) => ("<", 1),
                    ('>', _) => (">", 1),
                    _ => {
                        return Err(SelectError::new(
                            format!("unexpected '{c}' (comparisons are == != < <= > >=)"),
                            start..start + 1,
                        ));
                    }
                };
                out.push(Token {
                    kind: Tok::Cmp(op),
                    span: start..start + len,
                });
                k += len;
                continue;
            }
            '"' | '\'' => {
                let close = chars[k + 1..].iter().position(|&(_, q)| q == c);
                let Some(offset) = close else {
                    return Err(SelectError::new("unterminated string", start..text.len()));
                };
                let stop = k + 1 + offset;
                out.push(Token {
                    kind: Tok::Str(text[start + 1..chars[stop].0].to_string()),
                    span: start..end_of(stop + 1),
                });
                k = stop + 1;
                continue;
            }
            _ if is_word(c) => {
                let mut stop = k;
                while stop < chars.len() && is_word(chars[stop].1) {
                    stop += 1;
                }
                // An exponent sign continues a number: `1e-3`.
                let numeric_start = c.is_ascii_digit() || c == '.';
                if numeric_start
                    && matches!(chars.get(stop - 1), Some((_, 'e' | 'E')))
                    && matches!(chars.get(stop), Some((_, '+' | '-')))
                    && chars.get(stop + 1).is_some_and(|(_, d)| d.is_ascii_digit())
                {
                    stop += 1;
                    while stop < chars.len() && is_word(chars[stop].1) {
                        stop += 1;
                    }
                }
                let span = start..end_of(stop);
                let word = &text[span.clone()];
                let kind = match word.parse::<f64>() {
                    Ok(value) if numeric_start => Tok::Num(value, word.to_string()),
                    _ => Tok::Word(word.to_string()),
                };
                out.push(Token { kind, span });
                k = stop;
                continue;
            }
            _ => {
                return Err(SelectError::new(
                    format!("unexpected character '{c}'"),
                    start..start + c.len_utf8(),
                ));
            }
        }
        k += 1;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kinds(text: &str) -> Vec<Tok> {
        lex(text).unwrap().into_iter().map(|t| t.kind).collect()
    }

    #[test]
    fn words_numbers_and_operators() {
        assert_eq!(
            kinds("name C1' and x<=-1e-3"),
            vec![
                Tok::Word("name".into()),
                Tok::Word("C1'".into()),
                Tok::Word("and".into()),
                Tok::Word("x".into()),
                Tok::Cmp("<="),
                Tok::Arith('-'),
                Tok::Num(1e-3, "1e-3".into()),
            ]
        );
    }

    #[test]
    fn a_word_that_starts_with_a_digit_is_a_word() {
        assert_eq!(
            kinds("1HB 2.5"),
            vec![Tok::Word("1HB".into()), Tok::Num(2.5, "2.5".into()),]
        );
    }

    #[test]
    fn quotes_and_ranges() {
        assert_eq!(
            kinds("chain 'A B' res_id 1:10"),
            vec![
                Tok::Word("chain".into()),
                Tok::Str("A B".into()),
                Tok::Word("res_id".into()),
                Tok::Num(1.0, "1".into()),
                Tok::Colon,
                Tok::Num(10.0, "10".into()),
            ]
        );
    }

    #[test]
    fn errors_point_at_the_offending_text() {
        let err = lex("name \"CA").unwrap_err();
        assert_eq!(err.span, 5..8);
        let err = lex("x = 1").unwrap_err();
        assert_eq!(err.span, 2..3);
        assert!(lex("x & y").is_err());
    }
}
