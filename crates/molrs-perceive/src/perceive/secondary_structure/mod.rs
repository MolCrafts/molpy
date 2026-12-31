//! Protein secondary structure from backbone geometry.
//!
//! - [`dssp`] — Kabsch & Sander (1983): backbone H-bonds by electrostatic
//!   energy, then n-turns → helices (G / H / I) → bridges → ladders →
//!   sheets (E / B). Needs N, CA, C and O; the logic follows Mol\*'s port
//!   (`mol-model-props/computed/secondary-structure/dssp`, old definition
//!   and ordering).
//! - [`zhang_skolnick`] — Zhang & Skolnick (TM-align, 2005): helix or strand
//!   from CA–CA distances alone, for models without full backbones.
//!
//! Residues come in chain order; `chain[k]` labels residue `k`'s chain, and
//! a run of equal labels is one segment — structure never spans two.
//!
//! # Example
//!
//! ```
//! use molrs::perceive::{SecondaryStructure, zhang_skolnick};
//!
//! // An ideal α helix: radius 2.3 Å, rise 1.5 Å, 100° per residue.
//! let ca: Vec<Option<[f64; 3]>> = (0..12)
//!     .map(|i| {
//!         let phi = (i as f64) * 100_f64.to_radians();
//!         Some([2.3 * phi.cos(), 2.3 * phi.sin(), 1.5 * i as f64])
//!     })
//!     .collect();
//! let ss = zhang_skolnick(&ca, &[0; 12]);
//! assert_eq!(ss[0], SecondaryStructure::Helix);
//! assert_eq!(ss[11], SecondaryStructure::Coil); // past the window
//! ```

use crate::op::F;

mod dssp;
mod zhang_skolnick;

pub use dssp::dssp;
pub use zhang_skolnick::zhang_skolnick;

/// One residue's backbone atoms; `None` for an atom the model lacks.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Backbone {
    /// Amide nitrogen.
    pub n: Option<[F; 3]>,
    /// Alpha carbon.
    pub ca: Option<[F; 3]>,
    /// Carbonyl carbon.
    pub c: Option<[F; 3]>,
    /// Carbonyl oxygen.
    pub o: Option<[F; 3]>,
}

/// A residue's secondary structure, by DSSP letter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SecondaryStructure {
    /// None of the below (DSSP blank).
    Coil = 0,
    /// α helix (H).
    Helix = 1,
    /// 3₁₀ helix (G).
    Helix310 = 2,
    /// π helix (I).
    HelixPi = 3,
    /// Extended strand in a ladder (E).
    Strand = 4,
    /// Isolated β bridge (B).
    Bridge = 5,
    /// H-bonded turn (T).
    Turn = 6,
}

impl SecondaryStructure {
    /// The DSSP letter (`' '` for coil).
    pub fn letter(self) -> char {
        match self {
            Self::Coil => ' ',
            Self::Helix => 'H',
            Self::Helix310 => 'G',
            Self::HelixPi => 'I',
            Self::Strand => 'E',
            Self::Bridge => 'B',
            Self::Turn => 'T',
        }
    }
}

/// `[start, end)` of each run of equal `chain` labels.
fn segments(chain: &[usize]) -> impl Iterator<Item = (usize, usize)> + '_ {
    let mut start = 0;
    std::iter::from_fn(move || {
        if start >= chain.len() {
            return None;
        }
        let end = start
            + chain[start..]
                .iter()
                .take_while(|&&c| c == chain[start])
                .count();
        let run = (start, end);
        start = end;
        Some(run)
    })
}

fn dist(a: [F; 3], b: [F; 3]) -> F {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

#[cfg(test)]
mod tests;
