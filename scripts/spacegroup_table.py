# /// script
# requires-python = ">=3.10"
# dependencies = ["spglib==2.8.0"]
# ///
"""Regenerate molrs's space-group settings table and its operator fingerprints.

Writes ``crates/molrs-core/src/core/symmetry/table.rs`` (the 530 Hall settings:
number, setting code, Hall symbol, short and full Hermann–Mauguin symbols)
and ``settings_spglib.txt`` next to it (per setting, the order and an
FNV-1a fingerprint of spglib's operator set, which the molrs test
``every_hall_setting_closes_into_the_spglib_operators`` checks each Hall
symbol's closure against). Run from the repository root::

    uv run scripts/spacegroup_table.py
"""

import json
from pathlib import Path

import spglib

SYMMETRY = Path("crates/molrs-core/src/core/symmetry")
COMMAND = "uv run scripts/spacegroup_table.py"


def fnv(ints: list[int]) -> int:
    """FNV-1a over each value's 8 little-endian bytes, as the molrs test hashes."""
    h = 0xCBF29CE484222325
    for v in ints:
        for b in (v & 0xFFFFFFFFFFFFFFFF).to_bytes(8, "little"):
            h ^= b
            h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def fingerprint(hall_number: int) -> tuple[int, int]:
    """The order and fingerprint of a setting's operators: each operator is its
    rotation row-major then its translation in 24ths, the list sorted."""
    sym = spglib.get_symmetry_from_database(hall_number)
    keys = sorted(
        tuple(int(v) for v in r.flatten())
        + tuple(round((x % 1.0) * 24) % 24 for x in t)
        for r, t in zip(sym["rotations"], sym["translations"])
    )
    return len(keys), fnv([v for k in keys for v in k])


def main() -> None:
    q = json.dumps  # a Rust string literal for these ASCII symbols (`2"` → `2\"`)
    rows, prints = [], []
    for h in range(1, 531):
        t = spglib.get_spacegroup_type(h)
        rows.append(
            f"    Setting {{ number: {t.number}, choice: {q(t.choice)}, "
            f"hall: {q(t.hall_symbol)}, short: {q(t.international_short)}, "
            f"full: {q(t.international_full)} }},"
        )
        order, print_ = fingerprint(h)
        prints.append(f"{h} {order} {print_:016x}")

    header = f"""//! The 530 Hall settings of the 230 space groups, in Hall-number order.
//!
//! Generated from spglib {spglib.__version__} (`spg_get_spacegroup_type`;
//! BSD-3-Clause). The symbols are the standard data of *International
//! Tables* Vol. A and B; the first setting of a group number is its
//! standard one (origin choice 1, hexagonal axes for an R lattice).
//! Do not edit by hand: regenerate with `{COMMAND}`.

/// One setting: its group number, spglib's setting code (`"1"`, `"2"`,
/// `"H"`, `"R"`, `"b1"`, `"ba-c"`, …, empty for the only one), its Hall
/// symbol, and its short and full Hermann–Mauguin symbols (`_` marks a screw
/// subscript: `P2_1/c`).
#[derive(Debug)]
pub struct Setting {{
    pub number: u16,
    pub choice: &'static str,
    pub hall: &'static str,
    pub short: &'static str,
    pub full: &'static str,
}}

#[rustfmt::skip]
pub static SETTINGS: &[Setting] = &[
"""
    (SYMMETRY / "table.rs").write_text(header + "\n".join(rows) + "\n];\n")
    (SYMMETRY / "settings_spglib.txt").write_text(
        "# hall_number order fnv1a64(sorted (R row-major, 24*t mod 24)) — spglib "
        f"{spglib.__version__}; regenerate with `{COMMAND}`\n"
        + "\n".join(prints)
        + "\n"
    )


if __name__ == "__main__":
    main()
