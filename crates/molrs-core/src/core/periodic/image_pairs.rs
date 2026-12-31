//! Pairs within a cutoff across a periodic cell, every lattice image listed.
//!
//! A minimum-image search keeps one image per atom pair. That finds every
//! partner while each periodic plane spacing exceeds twice the cutoff; in a
//! thinner cell one atom can be within the cutoff of another through two
//! images (cubic SrTiO₃, a = 3.9 Å: each O is 1.95 Å from the Ti on both
//! sides of it), and the minimum image drops one. [`image_pairs`] lists them
//! all: it searches the atoms together with their [ghosts](super::GhostSet)
//! in a shell of the cutoff around the cell, free-boundary.

use std::collections::HashSet;

use super::{GhostError, GhostSet};
use crate::core::{NeighborQuery, SimBox};
use crate::op::{F, Fnx3View};

/// One pair within the cutoff, through one lattice image.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImagePair {
    /// Row of the first atom.
    pub i: usize,
    /// Row of the second atom; `i <= j`.
    pub j: usize,
    /// The lattice translation, in cell vectors, that carries atom `j`'s
    /// given position to the image this pair reaches: the pair runs from
    /// `r_i` to `r_j + H·image`.
    pub image: [i32; 3],
    /// `r_j + H·image − r_i` in Å.
    pub disp: [F; 3],
    /// Distance in Å.
    pub distance: F,
}

/// Whether a minimum-image search of `cutoff` (Å) can miss a partner in
/// `bx`: a periodic axis whose plane spacing is at most twice the cutoff.
pub fn needs_images(bx: &SimBox, cutoff: F) -> bool {
    let spacing = bx.nearest_plane_distance();
    let pbc = bx.pbc();
    (0..3).any(|k| pbc[k] && spacing[k] <= 2.0 * cutoff)
}

/// Every pair of rows of `positions` (`N × 3`, Å) within `cutoff` (Å) in
/// the periodic `bx`, through every lattice image: two rows for an atom pair
/// within the cutoff through two images, and a row for an atom near its own
/// image. A periodic pair is listed once (`(i, j, n)` and `(j, i, −n)` are
/// the same pair), with `i <= j`, and for `i == j` with the first nonzero
/// component of `image` positive. Positions need not be wrapped into the
/// cell; images are relative to the positions as given.
///
/// # Errors
///
/// [`GhostError`] when the cell has no usable lattice or the cutoff is not a
/// non-negative length.
pub fn image_pairs(
    bx: &SimBox,
    positions: Fnx3View<'_>,
    cutoff: F,
) -> Result<Vec<ImagePair>, GhostError> {
    let n = positions.nrows();
    let pbc = bx.pbc();
    // Wrap into [0, 1) on periodic axes; `wrap` is the translation removed.
    let mut frac = bx.to_frac(positions);
    let mut wrap = vec![[0_i32; 3]; n];
    for (i, w) in wrap.iter_mut().enumerate() {
        for k in 0..3 {
            if pbc[k] {
                let cells = frac[[i, k]].floor();
                w[k] = cells as i32;
                frac[[i, k]] -= cells;
            }
        }
    }
    let wrapped = bx.to_cart(frac.view());
    let ghosts = GhostSet::borders(bx, wrapped.view(), cutoff)?;
    let points = ghosts.combined(wrapped.view())?;
    if points.nrows() < 2 || cutoff <= 0.0 {
        return Ok(Vec::new());
    }
    let pairs = NeighborQuery::unbounded(points.view(), cutoff)
        .map_err(|_| GhostError::InvalidReach(cutoff))?
        .query_self();
    let dist_sq = pairs
        .dist_sq()
        .expect("a neighbour query keeps its distances");
    let source = |p: usize| -> (usize, [i32; 3]) {
        if p < n {
            (p, [0; 3])
        } else {
            let g = p - n;
            (ghosts.owner()[g] as usize, ghosts.shift()[g])
        }
    };

    let mut seen: HashSet<(usize, usize, [i32; 3])> = HashSet::new();
    let mut out = Vec::new();
    for ((&p, &q), &d2) in pairs
        .query_point_indices()
        .iter()
        .zip(pairs.point_indices())
        .zip(dist_sq)
    {
        let (p, q) = (p as usize, q as usize);
        if p >= n && q >= n {
            continue; // two images: the pair is listed from an owned atom
        }
        let (from, to) = if p < n { (p, q) } else { (q, p) };
        let (mut i, _) = source(from);
        let (mut j, mut shift) = source(to);
        let mut disp: [F; 3] = std::array::from_fn(|k| points[[to, k]] - points[[from, k]]);
        if i > j || (i == j && first_nonzero(shift) < 0) {
            std::mem::swap(&mut i, &mut j);
            shift = shift.map(|s| -s);
            disp = disp.map(|v| -v);
        }
        // Translation from j's given position, not its wrapped one.
        let image = std::array::from_fn(|k| shift[k] - wrap[j][k] + wrap[i][k]);
        if seen.insert((i, j, image)) {
            out.push(ImagePair {
                i,
                j,
                image,
                disp,
                distance: d2.sqrt(),
            });
        }
    }
    Ok(out)
}

fn first_nonzero(s: [i32; 3]) -> i32 {
    s.into_iter().find(|&v| v != 0).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::Cell;
    use ndarray::Array2;

    fn rows_array(rows: &[[F; 3]]) -> Array2<F> {
        Array2::from_shape_fn((rows.len(), 3), |(i, k)| rows[i][k])
    }

    fn cubic(a: F) -> SimBox {
        SimBox::new(Cell::Lengths([a; 3]), [0.0; 3], [true; 3]).unwrap()
    }

    fn summary(pairs: &[ImagePair]) -> Vec<(usize, usize, [i32; 3], F)> {
        let mut rows: Vec<_> = pairs
            .iter()
            .map(|p| (p.i, p.j, p.image, (p.distance * 1e6).round() / 1e6))
            .collect();
        rows.sort_by(|a, b| a.partial_cmp(b).unwrap());
        rows
    }

    #[test]
    fn a_pair_within_the_cutoff_through_two_images_is_listed_twice() {
        // Ti at the cell centre, O on the bottom face: 1.95 Å below and,
        // through the image one cell up, 1.95 Å above.
        let positions = rows_array(&[[1.95, 1.95, 1.95], [1.95, 1.95, 0.0]]);
        let pairs = image_pairs(&cubic(3.9), positions.view(), 2.0).unwrap();
        assert_eq!(
            summary(&pairs),
            [(0, 1, [0, 0, 0], 1.95), (0, 1, [0, 0, 1], 1.95)]
        );
        // The displacement points from the Ti to the O image the pair reaches.
        let mut dz: Vec<F> = pairs
            .iter()
            .map(|p| (p.disp[2] * 1e6).round() / 1e6)
            .collect();
        dz.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert_eq!(dz, [-1.95, 1.95]);
        assert!(needs_images(&cubic(3.9), 2.0));
        assert!(!needs_images(&cubic(4.1), 2.0));
    }

    #[test]
    fn an_atom_near_its_own_image_pairs_with_it_once() {
        let bx = SimBox::new(Cell::Lengths([10.0, 10.0, 1.5]), [0.0; 3], [true; 3]).unwrap();
        let positions = rows_array(&[[5.0, 5.0, 0.7]]);
        let pairs = image_pairs(&bx, positions.view(), 2.0).unwrap();
        assert_eq!(summary(&pairs), [(0, 0, [0, 0, 1], 1.5)]);
    }

    #[test]
    fn images_are_relative_to_the_positions_as_given() {
        // The O one cell up (unwrapped): it is 1.95 Å above the Ti as given,
        // and its image one cell down is the one 1.95 Å below.
        let positions = rows_array(&[[1.95, 1.95, 1.95], [1.95, 1.95, 3.9]]);
        let pairs = image_pairs(&cubic(3.9), positions.view(), 2.0).unwrap();
        assert_eq!(
            summary(&pairs),
            [(0, 1, [0, 0, -1], 1.95), (0, 1, [0, 0, 0], 1.95)]
        );
    }

    #[test]
    fn a_free_axis_is_never_crossed() {
        let bx = SimBox::new(Cell::Lengths([3.9; 3]), [0.0; 3], [true, true, false]).unwrap();
        let positions = rows_array(&[[1.95, 1.95, 1.95], [1.95, 1.95, 0.0]]);
        let pairs = image_pairs(&bx, positions.view(), 2.0).unwrap();
        assert_eq!(summary(&pairs), [(0, 1, [0, 0, 0], 1.95)]);
    }
}
