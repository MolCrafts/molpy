//! Signed field of a union of balls, deposited by per-atom splatting.
//!
//! `f(p) = maxᵢ (rᵢ − |p − xᵢ|)`: positive inside, zero on the surface.
//! Each ball writes only into its own voxel window, its radius plus a
//! margin, so the cost is `O(N·(r/h)³)` rather than a full sweep per atom.
//! Outside every window the field holds `−margin`, exactly the value a
//! window writes at its own edge, so the field stays continuous across the
//! window boundary and no spurious crossing appears there.

use super::VoxelGrid;
use crate::op::{F, Fnx3View};

/// Window overshoot past each radius, in voxels; two gives smooth normals.
const MARGIN_VOXELS: F = 2.0;

/// The union-of-balls field of `positions` with per-atom `radii` (Å) on
/// `grid`; a ball with a non-positive radius writes nothing. A periodic grid
/// folds every ball across the faces. The caller guarantees one radius per
/// position.
pub(super) fn ball_field(grid: &VoxelGrid, positions: Fnx3View<'_>, radii: &[F]) -> Vec<F> {
    let margin = MARGIN_VOXELS * grid.spacing();
    let shape = grid.shape();
    let (origin, steps, periodic) = (grid.origin(), grid.steps(), grid.periodic());
    let mut values = vec![-margin; grid.voxel_count()];

    for (row, &r) in positions.rows().into_iter().zip(radii) {
        if r.is_nan() || r <= 0.0 {
            continue;
        }
        let reach = r + margin;
        let reach2 = reach * reach;
        let centre = [row[0], row[1], row[2]];
        let window =
            |a: usize| axis_window(centre[a], reach, origin[a], steps[a], shape[a], periodic);
        let ((i0, i1), (j0, j1), (k0, k1)) = (window(0), window(1), window(2));
        if i0 > i1 || j0 > j1 || k0 > k1 {
            continue;
        }
        let fold = |i: i64, a: usize| i.rem_euclid(shape[a] as i64) as usize;
        for i in i0..=i1 {
            let dx = origin[0] + i as F * steps[0] - centre[0];
            let dx2 = dx * dx;
            if dx2 > reach2 {
                continue;
            }
            let ii = fold(i, 0);
            for j in j0..=j1 {
                let dy = origin[1] + j as F * steps[1] - centre[1];
                let dxy2 = dx2 + dy * dy;
                if dxy2 > reach2 {
                    continue;
                }
                let base = (ii * shape[1] + fold(j, 1)) * shape[2];
                for k in k0..=k1 {
                    let dz = origin[2] + k as F * steps[2] - centre[2];
                    let d2 = dxy2 + dz * dz;
                    if d2 > reach2 {
                        continue;
                    }
                    let idx = base + fold(k, 2);
                    let v = r - d2.sqrt();
                    if v > values[idx] {
                        values[idx] = v;
                    }
                }
            }
        }
    }
    values
}

/// Voxel window of one ball along one axis: first and last index, unwrapped.
/// A periodic window keeps unwrapped indices (folded on write) but never
/// covers more than one period; a free one is clipped to the grid.
fn axis_window(centre: F, reach: F, origin: F, step: F, n: usize, periodic: bool) -> (i64, i64) {
    let lo = ((centre - reach - origin) / step).ceil() as i64;
    let hi = ((centre + reach - origin) / step).floor() as i64;
    let last = n as i64 - 1;
    if periodic {
        (lo, hi.min(lo.saturating_add(last)))
    } else {
        (lo.max(0), hi.min(last))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn a_ball_writes_its_signed_distance_and_the_floor_elsewhere() {
        // Atom at the origin, r = 1 Å, on a 0.5 Å grid around it padded by
        // 3 Å: voxel origin (−3, −3, −3). Voxel (6, 6, 6) is the centre
        // (f = 1), (8, 6, 6) is 1 Å away (f = 0), (10, 6, 6) is 2 Å away
        // (f = −1 = −margin, the window edge), and (12, 6, 6), 3 Å away, is
        // past the window and holds the floor −2·0.5 = −1.
        let positions = array![[0.0, 0.0, 0.0]];
        let grid = VoxelGrid::around(positions.view(), 3.0, 0.5);
        let f = ball_field(&grid, positions.view(), &[1.0]);
        let at = |i, j, k| f[grid.index(i, j, k)];
        assert_eq!(at(6, 6, 6), 1.0);
        assert_eq!(at(8, 6, 6), 0.0);
        assert_eq!(at(10, 6, 6), -1.0);
        assert_eq!(at(12, 6, 6), -1.0);
        assert_eq!(at(7, 6, 6), 0.5);
    }
}
