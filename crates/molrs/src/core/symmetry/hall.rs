//! Hall symbols: a space group's generators in one short string.
//!
//! A Hall symbol (S. R. Hall, *Acta Cryst.* A37, 517 (1981); the notation of
//! *International Tables* Vol. B §1.4) names the lattice centring, whether the
//! group holds the inversion, the rotation generators with their
//! translations, and an origin shift:
//!
//! ```text
//! -P 2ybc          P2_1/c: centrosymmetric, primitive, 2_1 along y + c glide
//! F 4d 2 3 -1d     Fd-3m, origin choice 1
//! P 31 2 (0 0 4)   P3_112, origin shifted by (0, 0, 4/12)
//! ```
//!
//! [`generators`] turns one into the affine operators it lists; the group is
//! their closure ([`SpaceGroup::from_hall`](super::SpaceGroup::from_hall)).

use super::SymOp;
use crate::op::F;

type Mat = [[F; 3]; 3];

const IDENTITY: Mat = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

/// The operators a Hall symbol lists: the centring translations, the
/// inversion when the lattice symbol carries `-`, and one operator per
/// matrix symbol — each moved to the stated origin.
///
/// # Errors
///
/// An unknown lattice symbol, a matrix symbol that names no rotation
/// (`5`, `2q`), an axis the rotation has no matrix for (`4'`), or an origin
/// shift that is not three integers in parentheses — the part named.
pub fn generators(symbol: &str) -> Result<Vec<SymOp>, String> {
    let fail = |what: String| format!("Hall symbol {symbol:?}: {what}");
    let (body, shift) = match symbol.split_once('(') {
        Some((body, rest)) => {
            let inner = rest
                .strip_suffix(')')
                .ok_or_else(|| fail("the origin shift has no closing ')'".into()))?;
            (body, Some(origin_shift(inner).map_err(fail)?))
        }
        None => (symbol, None),
    };
    let mut words = body.split_whitespace();
    let lattice = words
        .next()
        .ok_or_else(|| fail("no lattice symbol".into()))?;
    let mut ops = centring(lattice).map_err(fail)?;

    let mut previous: Option<(u8, char)> = None;
    for (position, word) in words.enumerate() {
        let matrix = MatrixSymbol::parse(word).map_err(fail)?;
        let axis = matrix
            .axis
            .or_else(|| default_axis(position, matrix.order, previous))
            .ok_or_else(|| fail(format!("matrix symbol {word:?} needs an axis")))?;
        let reference = previous.map_or('z', |(_, axis)| axis);
        ops.push(matrix.operator(axis, reference).map_err(fail)?);
        // A face- or body-diagonal axis is no reference for the next symbol.
        if matches!(axis, 'x' | 'y' | 'z') {
            previous = Some((matrix.order, axis));
        } else {
            previous = Some((matrix.order, reference));
        }
    }

    Ok(match shift {
        Some(v) => ops.iter().map(|op| shifted(op, v)).collect(),
        None => ops,
    })
}

/// The identity, the lattice's centring translations, and the inversion when
/// `-` leads the symbol.
fn centring(lattice: &str) -> Result<Vec<SymOp>, String> {
    let (centric, letter) = match lattice.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, lattice),
    };
    const H: F = 0.5;
    const T1: F = 1.0 / 3.0;
    const T2: F = 2.0 / 3.0;
    let translations: &[[F; 3]] = match letter.to_ascii_uppercase().as_str() {
        "P" => &[],
        "A" => &[[0.0, H, H]],
        "B" => &[[H, 0.0, H]],
        "C" => &[[H, H, 0.0]],
        "I" => &[[H, H, H]],
        "R" => &[[T2, T1, T1], [T1, T2, T2]],
        "S" => &[[T1, T1, T2], [T2, T2, T1]],
        "T" => &[[T1, T2, T1], [T2, T1, T2]],
        "F" => &[[0.0, H, H], [H, 0.0, H], [H, H, 0.0]],
        _ => return Err(format!("unknown lattice symbol {lattice:?}")),
    };
    let mut ops = vec![SymOp::IDENTITY];
    ops.extend(translations.iter().map(|&t| SymOp::new(IDENTITY, t)));
    if centric {
        ops.push(SymOp::new(scaled(IDENTITY, -1.0), [0.0; 3]));
    }
    Ok(ops)
}

/// The axis Hall's rules give a matrix symbol that states none: the first
/// rotation is about c; a second 2-fold about a after a 2- or 4-fold, about
/// a − b after a 3- or 6-fold; a third 3-fold about the body diagonal.
fn default_axis(position: usize, order: u8, previous: Option<(u8, char)>) -> Option<char> {
    match (position, order, previous) {
        (_, 1, _) => Some('z'),
        (0, _, _) => Some('z'),
        (1, 2, Some((2 | 4, _))) => Some('x'),
        (1, 2, Some((3 | 6, _))) => Some('\''),
        (2, 3, _) => Some('*'),
        _ => None,
    }
}

/// One matrix symbol: `[-]N[screw][axis][translations]`.
struct MatrixSymbol {
    improper: bool,
    order: u8,
    screw: u8,
    axis: Option<char>,
    translation: [F; 3],
}

impl MatrixSymbol {
    fn parse(word: &str) -> Result<Self, String> {
        let mut chars = word.chars().peekable();
        let improper = chars.next_if_eq(&'-').is_some();
        let order = match chars.next() {
            Some(c @ ('1' | '2' | '3' | '4' | '6')) => c as u8 - b'0',
            _ => return Err(format!("matrix symbol {word:?} names no rotation order")),
        };
        let screw = chars
            .next_if(|c| ('1'..='5').contains(c))
            .map_or(0, |c| c as u8 - b'0');
        let axis = chars.next_if(|c| matches!(c, 'x' | 'y' | 'z' | '\'' | '"' | '*'));
        let mut translation = [0.0; 3];
        for c in chars {
            let t: [F; 3] = match c {
                'a' => [0.5, 0.0, 0.0],
                'b' => [0.0, 0.5, 0.0],
                'c' => [0.0, 0.0, 0.5],
                'n' => [0.5, 0.5, 0.5],
                'u' => [0.25, 0.0, 0.0],
                'v' => [0.0, 0.25, 0.0],
                'w' => [0.0, 0.0, 0.25],
                'd' => [0.25, 0.25, 0.25],
                _ => return Err(format!("matrix symbol {word:?}: unknown translation {c:?}")),
            };
            translation = std::array::from_fn(|k| translation[k] + t[k]);
        }
        Ok(Self {
            improper,
            order,
            screw,
            axis,
            translation,
        })
    }

    /// The operator, its axis resolved; `reference` is the principal axis a
    /// face-diagonal (`'`, `"`) 2-fold is perpendicular to.
    fn operator(&self, axis: char, reference: char) -> Result<SymOp, String> {
        let rotation = rotation(self.order, axis, reference)
            .ok_or_else(|| format!("no {}-fold rotation about axis {axis:?}", self.order))?;
        let mut t = self.translation;
        if self.screw > 0 {
            let along = match axis {
                'x' => 0,
                'y' => 1,
                'z' => 2,
                _ => return Err(format!("a screw needs a principal axis, not {axis:?}")),
            };
            t[along] += F::from(self.screw) / F::from(self.order);
        }
        let sign = if self.improper { -1.0 } else { 1.0 };
        Ok(SymOp::new(scaled(rotation, sign), t))
    }
}

/// Hall's rotation matrices (fractional basis, row-major).
fn rotation(order: u8, axis: char, reference: char) -> Option<Mat> {
    let m = |rows: [[i8; 3]; 3]| rows.map(|row| row.map(F::from));
    Some(match (order, axis, reference) {
        (1, _, _) => IDENTITY,
        (2, 'x', _) => m([[1, 0, 0], [0, -1, 0], [0, 0, -1]]),
        (2, 'y', _) => m([[-1, 0, 0], [0, 1, 0], [0, 0, -1]]),
        (2, 'z', _) => m([[-1, 0, 0], [0, -1, 0], [0, 0, 1]]),
        (3, 'x', _) => m([[1, 0, 0], [0, 0, -1], [0, 1, -1]]),
        (3, 'y', _) => m([[-1, 0, 1], [0, 1, 0], [-1, 0, 0]]),
        (3, 'z', _) => m([[0, -1, 0], [1, -1, 0], [0, 0, 1]]),
        (4, 'x', _) => m([[1, 0, 0], [0, 0, -1], [0, 1, 0]]),
        (4, 'y', _) => m([[0, 0, 1], [0, 1, 0], [-1, 0, 0]]),
        (4, 'z', _) => m([[0, -1, 0], [1, 0, 0], [0, 0, 1]]),
        (6, 'x', _) => m([[1, 0, 0], [0, 1, -1], [0, 1, 0]]),
        (6, 'y', _) => m([[0, 0, 1], [0, 1, 0], [-1, 0, 1]]),
        (6, 'z', _) => m([[1, -1, 0], [1, 0, 0], [0, 0, 1]]),
        (2, '\'', 'x') => m([[-1, 0, 0], [0, 0, -1], [0, -1, 0]]),
        (2, '\'', 'y') => m([[0, 0, -1], [0, -1, 0], [-1, 0, 0]]),
        (2, '\'', 'z') => m([[0, -1, 0], [-1, 0, 0], [0, 0, -1]]),
        (2, '"', 'x') => m([[-1, 0, 0], [0, 0, 1], [0, 1, 0]]),
        (2, '"', 'y') => m([[0, 0, 1], [0, -1, 0], [1, 0, 0]]),
        (2, '"', 'z') => m([[0, 1, 0], [1, 0, 0], [0, 0, -1]]),
        (3, '*', _) => m([[0, 0, 1], [1, 0, 0], [0, 1, 0]]),
        _ => return None,
    })
}

/// `(0 0 4)`: the origin shift, in twelfths of the cell.
fn origin_shift(inner: &str) -> Result<[F; 3], String> {
    let parts: Vec<&str> = inner.split_whitespace().collect();
    let [a, b, c] = parts.as_slice() else {
        return Err(format!("origin shift ({inner}) is not three integers"));
    };
    let twelfths = |s: &str| {
        s.parse::<i32>()
            .map(|v| F::from(v) / 12.0)
            .map_err(|_| format!("origin shift ({inner}): {s:?} is not an integer"))
    };
    Ok([twelfths(a)?, twelfths(b)?, twelfths(c)?])
}

/// `op` with the origin moved by `v`: `(R, t + v − R v)`.
fn shifted(op: &SymOp, v: [F; 3]) -> SymOp {
    let t = std::array::from_fn(|i| {
        op.translation[i] + v[i] - (0..3).map(|k| op.rotation[i][k] * v[k]).sum::<F>()
    });
    SymOp::new(op.rotation, t)
}

fn scaled(m: Mat, s: F) -> Mat {
    m.map(|row| row.map(|v| v * s))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn triplets(symbol: &str) -> Vec<[[F; 3]; 3]> {
        generators(symbol)
            .unwrap()
            .iter()
            .map(|op| op.rotation)
            .collect()
    }

    #[test]
    fn the_lattice_symbol_gives_the_centring_and_the_inversion() {
        assert_eq!(generators("P 1").unwrap().len(), 2);
        let f = generators("-F 1").unwrap();
        // identity, three centrings, inversion, and `1` itself
        assert_eq!(f.len(), 6);
        assert_eq!(f[4].rotation, scaled(IDENTITY, -1.0));
    }

    #[test]
    fn default_axes_follow_halls_rules() {
        // P 4 2: the 2-fold after a 4-fold is about a.
        assert_eq!(triplets("P 4 2")[2], rotation(2, 'x', 'z').unwrap());
        // P 3 2: after a 3-fold it is about a − b.
        assert_eq!(triplets("P 3 2")[2], rotation(2, '\'', 'z').unwrap());
        // F 4 2 3: the third, a 3-fold, is about the body diagonal.
        let cubic = triplets("P 4 2 3");
        assert_eq!(cubic[3], rotation(3, '*', 'z').unwrap());
    }

    #[test]
    fn screws_translations_and_the_origin_shift_are_applied() {
        // 2_1 about y with a c glide part: (−x, y + 1/2, −z + 1/2).
        let p21c = generators("-P 2ybc").unwrap();
        assert_eq!(p21c[2].translation, [0.0, 0.5, 0.5]);
        // 3_1 along z: translation 1/3.
        let screw = generators("P 31").unwrap();
        assert!((screw[1].translation[2] - 1.0 / 3.0).abs() < 1e-12);
        // Origin shifted by v = (3/12, 0, 0): the 4-fold about c gains
        // t = v − R v = (1/4, 0, 0) − (0, 1/4, 0); the identity is unmoved.
        let moved = generators("P 4 (3 0 0)").unwrap();
        assert_eq!(moved[0], SymOp::IDENTITY);
        assert_eq!(moved[1].translation, [0.25, 0.75, 0.0]);
    }

    #[test]
    fn a_malformed_symbol_is_refused_with_its_part_named() {
        for (bad, part) in [
            ("Q 1", "lattice"),
            ("P 5", "rotation order"),
            ("P 2q", "translation"),
            ("P 4'", "axis"),
            ("P 2 (0 0", "closing"),
            ("P 2 (0 0 x)", "integer"),
            ("", "no lattice"),
        ] {
            let err = generators(bad).unwrap_err();
            assert!(err.contains(part), "{bad:?}: {err}");
        }
    }
}
