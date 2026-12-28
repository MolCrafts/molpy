//! The secondary structure a file states, as the `secondary_structure` column
//! of `atoms` ([`keys::SECONDARY_STRUCTURE`](crate::core::keys::SECONDARY_STRUCTURE)).
//!
//! PDB (`HELIX`, `SHEET`) and mmCIF (`_struct_conf`, `_struct_sheet_range`)
//! state it as residue ranges. A range names a chain, and two structures in
//! one frame may both have a chain `A`; so the readers resolve the ranges
//! against the atoms of their own file and keep the answer per atom.

use crate::perceive::SecondaryStructure;

/// A residue's place in its chain: its number, then its insertion code
/// (`""`, none, comes first).
pub(crate) type Position = (i64, String);

/// The residue an atom belongs to: chain, number (`None` for a null one) and
/// insertion code.
pub(crate) type AtomResidue<'a> = (&'a str, Option<i64>, &'a str);

/// One stated stretch of a chain, both ends included.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct StructureRange {
    pub chain: String,
    pub start: Position,
    pub end: Position,
    pub structure: SecondaryStructure,
}

impl StructureRange {
    fn holds(&self, chain: &str, number: i64, icode: &str) -> bool {
        let at = (number, icode);
        self.chain == chain
            && (self.start.0, self.start.1.as_str()) <= at
            && at <= (self.end.0, self.end.1.as_str())
    }
}

/// The helix a PDB helix class names (`HELIX` columns 39-40, mmCIF
/// `pdbx_PDB_helix_class`): 3 is π, 5 is 3₁₀, 10 is polyproline — an extended
/// strand of residues with no DSSP helix letter, so `None` — and the others,
/// a blank included, read as an α helix.
pub(crate) fn helix_of_class(class: &str) -> Option<SecondaryStructure> {
    match class.trim() {
        "3" => Some(SecondaryStructure::HelixPi),
        "5" => Some(SecondaryStructure::Helix310),
        "10" => None,
        _ => Some(SecondaryStructure::Helix),
    }
}

/// The DSSP letter of every atom, `""` outside the ranges, from each
/// atom's residue. Where ranges overlap the last
/// one stated wins. `None` when the file states no range.
pub(crate) fn letters<'a>(
    ranges: &[StructureRange],
    atoms: impl Iterator<Item = AtomResidue<'a>>,
) -> Option<Vec<String>> {
    if ranges.is_empty() {
        return None;
    }
    // The atoms of a residue are consecutive: look each residue up once.
    let mut last: Option<(AtomResidue, String)> = None;
    let column = atoms
        .map(|residue| {
            if let Some((seen, letter)) = &last
                && *seen == residue
            {
                return letter.clone();
            }
            let (chain, number, icode) = residue;
            let letter = number
                .and_then(|n| ranges.iter().rev().find(|r| r.holds(chain, n, icode)))
                .map_or_else(String::new, |r| r.structure.letter().to_string());
            last = Some((residue, letter.clone()));
            letter
        })
        .collect();
    Some(column)
}
