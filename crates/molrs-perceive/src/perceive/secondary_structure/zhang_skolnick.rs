//! Zhang–Skolnick secondary structure from CA–CA distances (TM-align,
//! Nucleic Acids Res. 2005; constants as in Mol\*'s `zhang-skolnik.ts`).

use super::{SecondaryStructure, dist, segments};
use crate::op::F;

const HELIX_DISTANCES: [F; 3] = [5.45, 5.18, 6.37];
const HELIX_DELTA: F = 2.1;
const SHEET_DISTANCES: [F; 3] = [6.1, 10.4, 13.0];
const SHEET_DELTA: F = 1.42;

/// Helix, strand or coil per residue from its CA position (`None` when the
/// residue has none); `chain[k]` labels residue `k`'s chain.
///
/// Residue `i` is a helix (strand) when, for every `j` in `[i − 2, i]` of
/// its segment, the distances CA(j)–CA(j + 2, 3, 4) are each within the
/// helix (strand) tolerance of the ideal ones. A window that runs past the
/// segment, or meets a missing CA, matches neither: the last four residues
/// of a segment are coil.
///
/// # Panics
///
/// When `chain` and `ca` differ in length.
pub fn zhang_skolnick(ca: &[Option<[F; 3]>], chain: &[usize]) -> Vec<SecondaryStructure> {
    assert_eq!(ca.len(), chain.len(), "one chain label per residue");
    let mut out = vec![SecondaryStructure::Coil; ca.len()];
    for (start, end) in segments(chain) {
        let segment = &ca[start..end];
        for i in 0..segment.len() {
            out[start + i] = if matches(segment, i, &HELIX_DISTANCES, HELIX_DELTA) {
                SecondaryStructure::Helix
            } else if matches(segment, i, &SHEET_DISTANCES, SHEET_DELTA) {
                SecondaryStructure::Strand
            } else {
                SecondaryStructure::Coil
            };
        }
    }
    out
}

fn matches(ca: &[Option<[F; 3]>], i: usize, distances: &[F; 3], delta: F) -> bool {
    (i.saturating_sub(2)..=i).all(|j| {
        (2..5).all(|k| {
            match (
                ca.get(j).copied().flatten(),
                ca.get(j + k).copied().flatten(),
            ) {
                (Some(a), Some(b)) => (dist(a, b) - distances[k - 2]).abs() < delta,
                _ => false,
            }
        })
    })
}
