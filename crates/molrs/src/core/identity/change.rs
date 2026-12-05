//! What changed between two frames, as a viewer must react to it.

use crate::core::{Block, Element, Frame, keys};

/// How much of a frame's drawing a change invalidates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChangeKind {
    /// Only positions moved: update coordinates in place.
    Positions,
    /// The bonds were rewired with their count kept: rebuild bonds.
    Bonds,
    /// Anything else: rebuild everything.
    Full,
}

/// The comparison that decided a [`FrameChange`], in the order they run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChangeStage {
    /// The box appeared, vanished, or changed periodicity, matrix or origin.
    Cell,
    /// An `atoms` block is missing, or the atom count changed.
    Atoms,
    /// The species changed.
    Species,
    /// The bonds appeared, vanished, changed count or were rewired.
    Bonds,
    /// Nothing but positions differ.
    Unchanged,
}

/// The verdict on the step from one frame to the next.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrameChange {
    /// What the step invalidates.
    pub kind: ChangeKind,
    /// Which comparison decided it.
    pub stage: ChangeStage,
    /// A sentence saying why.
    pub reason: String,
}

impl FrameChange {
    fn new(kind: ChangeKind, stage: ChangeStage, reason: impl Into<String>) -> Self {
        Self {
            kind,
            stage,
            reason: reason.into(),
        }
    }

    /// The verdict of the box alone: `Some` (a full rebuild) when the box
    /// appeared, vanished, or changed periodicity, matrix or origin; `None`
    /// when it is the same. A caller that knows the blocks' fate from
    /// elsewhere (a store's update ids) still needs this.
    pub fn between_cells(previous: &Frame, next: &Frame) -> Option<Self> {
        let full = |reason: &str| Some(Self::new(ChangeKind::Full, ChangeStage::Cell, reason));
        match (&previous.simbox, &next.simbox) {
            (None, None) => None,
            (Some(_), None) | (None, Some(_)) => full("box presence changed"),
            (Some(a), Some(b)) if a.pbc() != b.pbc() => full("box periodicity changed"),
            (Some(a), Some(b)) if a.matrix() != b.matrix() => full("box matrix changed"),
            (Some(a), Some(b)) if a.origin() != b.origin() => full("box origin changed"),
            (Some(_), Some(_)) => None,
        }
    }

    /// Compare `previous` with `next`: the box, then the atoms block and its
    /// count, then the species (`atomic_number`, else `element`; neither on
    /// both sides is no change), then the bonds (`atomi` / `atomj`, and
    /// `bond_type` / `bond_number` where either side has them). The first
    /// difference decides; coordinates are never compared.
    pub fn between(previous: &Frame, next: &Frame) -> Self {
        use ChangeKind::{Bonds, Full, Positions};
        use ChangeStage as S;
        if let Some(cell) = Self::between_cells(previous, next) {
            return cell;
        }
        let (Some(atoms_a), Some(atoms_b)) = (previous.get("atoms"), next.get("atoms")) else {
            return Self::new(Full, S::Atoms, "an atoms block is missing");
        };
        let (n_a, n_b) = (atoms_a.n_rows().unwrap_or(0), atoms_b.n_rows().unwrap_or(0));
        if n_a != n_b {
            return Self::new(
                Full,
                S::Atoms,
                format!("atom count changed: {n_a} -> {n_b}"),
            );
        }
        if !same_species(atoms_a, atoms_b) {
            return Self::new(Full, S::Species, "species changed");
        }
        match (nonempty_bonds(previous), nonempty_bonds(next)) {
            (None, None) => Self::new(Positions, S::Unchanged, "no bonds; only positions change"),
            (Some(_), None) | (None, Some(_)) => {
                Self::new(Full, S::Bonds, "bond block presence changed")
            }
            (Some(a), Some(b)) => {
                let (m_a, m_b) = (a.n_rows().unwrap_or(0), b.n_rows().unwrap_or(0));
                if m_a != m_b {
                    Self::new(
                        Full,
                        S::Bonds,
                        format!("bond count changed: {m_a} -> {m_b}"),
                    )
                } else if !same_bonds(a, b) {
                    Self::new(Bonds, S::Bonds, "bonds rewired with their count kept")
                } else {
                    Self::new(
                        Positions,
                        S::Unchanged,
                        "topology unchanged; only positions change",
                    )
                }
            }
        }
    }
}

/// The frame's bond block when it has rows.
fn nonempty_bonds(frame: &Frame) -> Option<&Block> {
    frame.get("bonds").filter(|b| b.n_rows().unwrap_or(0) > 0)
}

/// Whether two atom blocks of one count hold the same species: atomic
/// numbers compared directly when both carry them, symbols otherwise.
fn same_species(a: &Block, b: &Block) -> bool {
    let numbers = |block: &Block| block.get(keys::ATOMIC_NUMBER).and_then(|c| c.to_numbers());
    match (numbers(a), numbers(b)) {
        (Some(x), Some(y)) => x == y,
        _ => species(a) == species(b),
    }
}

/// Each atom's species symbol: from `atomic_number` (0 is `*`), else the
/// `element` column, else `None`.
fn species(atoms: &Block) -> Option<Vec<String>> {
    if let Some(numbers) = atoms.get(keys::ATOMIC_NUMBER).and_then(|c| c.to_numbers()) {
        return Some(
            numbers
                .iter()
                .map(|&z| match Element::by_number(z as u8) {
                    Some(e) if z >= 1.0 => e.symbol().to_string(),
                    _ => "*".to_string(),
                })
                .collect(),
        );
    }
    match atoms.get(keys::ELEMENT) {
        Some(crate::core::Column::String(s)) => Some(s.iter().cloned().collect()),
        _ => None,
    }
}

/// Whether two bond blocks of one count join the same atoms in the same
/// order, with the same types and numbers.
fn same_bonds(a: &Block, b: &Block) -> bool {
    let numbers = |block: &Block, key: &str| block.get(key).and_then(|c| c.to_numbers());
    [keys::ATOMI, keys::ATOMJ, keys::BOND_TYPE, keys::BOND_NUMBER]
        .iter()
        .all(|key| numbers(a, key) == numbers(b, key))
}
