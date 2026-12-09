//! A space group's setting from the name a file states: a Hermann–Mauguin
//! symbol (`P 21/c`, `F d -3 m :2`, `R -3 H`) or an *International Tables*
//! number (`227`), resolved against the [`SETTINGS`] table.

use super::table::{SETTINGS, Setting};
use crate::core::SimBox;
use crate::op::F;

/// The setting `name` states.
///
/// The name is compared without spaces, `_` and case against each setting's
/// short and full symbols (and, for a monoclinic setting, its full symbol
/// with the `1`s dropped: `P 1 21/n 1` is `P 21/n`); a number names its
/// group. An appended choice — `:1`/`:2` or ICSD's `S`/`Z` for the origin,
/// `:H`/`:R` (or ` H`/` R`) for the axes of an R lattice — selects among a
/// group's settings. Without one, the first setting matching is taken
/// (*International Tables*' standard: origin choice 1), except that an R
/// lattice takes its axes from `cell`: rhombohedral when the cell's three
/// angles are equal and not 120°, hexagonal otherwise.
///
/// # Errors
///
/// A name no setting has, or a choice the named group does not offer.
pub fn find(name: &str, cell: Option<&SimBox>) -> Result<&'static Setting, String> {
    let (symbol, choice) = split_choice(name);
    let candidates = matching(&symbol);
    if candidates.is_empty() {
        return Err(format!("no space group is named {name:?}"));
    }
    let chosen: Vec<&Setting> = match &choice {
        Some(c) => candidates
            .into_iter()
            .filter(|s| choice_matches(s.choice, c))
            .collect(),
        None => {
            let axes_differ = candidates.iter().any(|s| s.choice == "R");
            if axes_differ {
                let axes = if cell.is_some_and(is_rhombohedral) {
                    "R"
                } else {
                    "H"
                };
                candidates
                    .into_iter()
                    .filter(|s| s.choice == axes)
                    .collect()
            } else {
                candidates
            }
        }
    };
    chosen.first().copied().ok_or_else(|| {
        format!(
            "space group {name:?} has no setting {:?}",
            choice.unwrap_or_default()
        )
    })
}

/// The settings `symbol` names, in table order.
fn matching(symbol: &str) -> Vec<&'static Setting> {
    if let Ok(number) = symbol.parse::<u16>() {
        return SETTINGS.iter().filter(|s| s.number == number).collect();
    }
    let wanted = normalize(symbol);
    let exact: Vec<&Setting> = SETTINGS
        .iter()
        .filter(|s| names(s).any(|n| n == wanted))
        .collect();
    if !exact.is_empty() {
        return exact;
    }
    // Old notation drops the bar (`Fm3m`): accepted when it names one group.
    let unbarred = wanted.replace('-', "");
    let loose: Vec<&Setting> = SETTINGS
        .iter()
        .filter(|s| names(s).any(|n| n.replace('-', "") == unbarred))
        .collect();
    match loose.first() {
        Some(first) if loose.iter().all(|s| s.number == first.number) => loose,
        _ => Vec::new(),
    }
}

/// A setting's names, normalized.
fn names(s: &Setting) -> impl Iterator<Item = String> {
    let tokens: Vec<&str> = s.full.split_whitespace().collect();
    // Monoclinic: `P 1 2_1/n 1` → `P 2_1/n`.
    let reduced = match tokens.as_slice() {
        [lattice, rest @ ..]
            if rest.len() == 3 && rest.iter().filter(|t| **t == "1").count() == 2 =>
        {
            rest.iter()
                .find(|t| **t != "1")
                .map(|axis| normalize(&format!("{lattice}{axis}")))
        }
        _ => None,
    };
    [Some(normalize(s.short)), Some(normalize(s.full)), reduced]
        .into_iter()
        .flatten()
}

fn normalize(name: &str) -> String {
    name.chars()
        .filter(|c| !c.is_whitespace() && *c != '_')
        .flat_map(char::to_lowercase)
        .collect()
}

/// `"F d -3 m :2"` → (`"F d -3 m"`, `Some("2")`); `"F d -3 m Z"` →
/// (`"F d -3 m"`, `Some("2")`); `"R -3 H"` → (`"R -3"`, `Some("H")`).
fn split_choice(name: &str) -> (String, Option<String>) {
    let name = name.trim();
    if let Some((symbol, choice)) = name.rsplit_once(':') {
        return (symbol.trim().to_owned(), Some(choice.trim().to_uppercase()));
    }
    if let Some((symbol, last)) = name.rsplit_once(char::is_whitespace) {
        let choice = match last {
            "S" | "s" => Some("1"),
            "Z" | "z" => Some("2"),
            "H" | "h" => Some("H"),
            "R" | "r" => Some("R"),
            _ => None,
        };
        if let Some(choice) = choice {
            return (symbol.trim().to_owned(), Some(choice.to_owned()));
        }
    }
    (name.to_owned(), None)
}

/// An origin choice (`1`, `2`) also selects a setting whose code leads
/// with it (`1ba-c`).
fn choice_matches(setting: &str, wanted: &str) -> bool {
    setting.eq_ignore_ascii_case(wanted)
        || (matches!(wanted, "1" | "2") && setting.starts_with(wanted))
}

/// Equal cell angles, not 120°: an R lattice on rhombohedral axes.
fn is_rhombohedral(cell: &SimBox) -> bool {
    let angles = cell.angles();
    let (alpha, beta, gamma) = (angles[0], angles[1], angles[2]);
    const TOL: F = 1e-3;
    (alpha - beta).abs() < TOL && (beta - gamma).abs() < TOL && (gamma - 120.0).abs() > TOL
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::Cell;

    fn hall(name: &str) -> &'static str {
        find(name, None).unwrap().hall
    }

    #[test]
    fn names_resolve_to_their_settings() {
        assert_eq!(hall("P 21/c"), "-P 2ybc");
        assert_eq!(hall("P 1 21/c 1"), "-P 2ybc");
        assert_eq!(hall("P21/n"), "-P 2yn");
        assert_eq!(hall("P 21 21 21"), "P 2ac 2ab");
        assert_eq!(hall("P n m a"), "-P 2ac 2n");
        assert_eq!(hall("P b n m"), find("Pbnm", None).unwrap().hall);
        assert_eq!(hall("P 63/m m c"), "-P 6c 2c");
        assert_eq!(hall("Fm3m"), "-F 4 2 3");
        assert_eq!(hall("14"), "-P 2ybc");
    }

    #[test]
    fn the_origin_choice_defaults_to_the_first() {
        assert_eq!(hall("F d -3 m"), "F 4d 2 3 -1d");
        assert_eq!(hall("F d -3 m :1"), "F 4d 2 3 -1d");
        assert_eq!(hall("F d -3 m :2"), "-F 4vw 2vw 3");
        assert_eq!(hall("F d -3 m Z"), "-F 4vw 2vw 3");
        assert_eq!(hall("F d -3 m S"), "F 4d 2 3 -1d");
        assert_eq!(hall("227:2"), "-F 4vw 2vw 3");
    }

    #[test]
    fn an_r_lattice_takes_its_axes_from_the_choice_or_the_cell() {
        assert_eq!(hall("R -3 :H"), "-R 3");
        assert_eq!(hall("R -3 R"), "-P 3*");
        assert_eq!(hall("R -3"), "-R 3");
        let rhombohedral = SimBox::new(
            Cell::LengthsAngles {
                lengths: [5.0; 3],
                angles: [80.0; 3],
            },
            [0.0; 3],
            [true; 3],
        )
        .unwrap();
        assert_eq!(find("R -3", Some(&rhombohedral)).unwrap().hall, "-P 3*");
        let hexagonal = SimBox::new(
            Cell::LengthsAngles {
                lengths: [5.0, 5.0, 12.0],
                angles: [90.0, 90.0, 120.0],
            },
            [0.0; 3],
            [true; 3],
        )
        .unwrap();
        assert_eq!(find("R -3", Some(&hexagonal)).unwrap().hall, "-R 3");
    }

    #[test]
    fn an_unknown_name_or_choice_is_refused() {
        assert!(find("Q 42", None).unwrap_err().contains("no space group"));
        assert!(find("P 21/c :2", None).unwrap_err().contains("no setting"));
        assert!(find("231", None).is_err());
    }
}
