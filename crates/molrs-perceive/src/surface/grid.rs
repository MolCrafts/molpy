//! The voxel grid a surface's scalar field lives on.

use crate::core::MolRsError;
use crate::op::{F, Fnx3View};

/// Ceiling on voxels, so a fine spacing cannot exhaust memory; past it the
/// spacing is raised and [`VoxelGrid::clamped`] says so.
pub const MAX_VOXELS: usize = 4_000_000;

/// Fewest voxels per axis: marching cubes needs one cell (two voxels), a
/// periodic surface four.
const MIN_AXIS_FREE: usize = 2;
const MIN_AXIS_PERIODIC: usize = 4;

/// A uniform voxel grid: voxel `(i, j, k)` sits at
/// `origin + (i·steps[0], j·steps[1], k·steps[2])`, and a field over it is
/// stored row-major with `i` outermost (see [`index`](Self::index)).
///
/// A periodic grid wraps: voxel `n` is voxel `0`, so a kernel folds across
/// the faces and marching cubes meshes the cells between the last voxel and
/// the first. [`cell`](Self::cell) spans `n · step` per axis — the whole
/// domain, which is exactly the periodic cell of a periodic grid.
#[derive(Debug, Clone, PartialEq)]
pub struct VoxelGrid {
    origin: [F; 3],
    steps: [F; 3],
    shape: [usize; 3],
    periodic: bool,
    clamped: bool,
}

impl VoxelGrid {
    /// A free grid over `points`' bounding box grown by `pad` (Å) on every
    /// side, with voxels `spacing` (Å) apart — or wider, when the grid would
    /// pass [`MAX_VOXELS`]. Each edge is at least `max(2·pad, 1)` Å, so a
    /// lone atom still gets a box; no points is a box at the origin.
    pub fn around(points: Fnx3View<'_>, pad: F, spacing: F) -> Self {
        let pad = pad.max(0.0);
        let mut lo = [F::INFINITY; 3];
        let mut hi = [F::NEG_INFINITY; 3];
        for row in points.rows() {
            for k in 0..3 {
                lo[k] = lo[k].min(row[k]);
                hi[k] = hi[k].max(row[k]);
            }
        }
        if !lo[0].is_finite() {
            (lo, hi) = ([0.0; 3], [0.0; 3]);
        }
        let min_edge = (2.0 * pad).max(1.0);
        let lengths: [F; 3] = std::array::from_fn(|k| (hi[k] - lo[k] + 2.0 * pad).max(min_edge));
        let count = |s: F| -> [usize; 3] {
            lengths.map(|l| MIN_AXIS_FREE.max((l / s).ceil() as usize + 1))
        };
        let (spacing, clamped) = fit(spacing.max(1e-3), count);
        Self {
            origin: std::array::from_fn(|k| lo[k] - pad),
            steps: [spacing; 3],
            shape: count(spacing),
            periodic: false,
            clamped,
        }
    }

    /// A periodic grid on the orthorhombic cell at `origin` with edge
    /// `lengths` (Å): each axis takes the voxel count nearest
    /// `length / spacing` (at least four), so its own step is
    /// `length / count`; raised together when the grid would pass
    /// [`MAX_VOXELS`].
    ///
    /// # Errors
    ///
    /// [`MolRsError::Validation`] when a length is not positive and finite.
    pub fn on_cell(origin: [F; 3], lengths: [F; 3], spacing: F) -> Result<Self, MolRsError> {
        if !lengths.iter().all(|l| l.is_finite() && *l > 0.0) {
            return Err(MolRsError::validation(format!(
                "cell lengths must be positive, got {lengths:?}"
            )));
        }
        let count = |s: F| -> [usize; 3] {
            lengths.map(|l| MIN_AXIS_PERIODIC.max((l / s).round() as usize))
        };
        let (spacing, clamped) = fit(spacing.max(1e-3), count);
        let shape = count(spacing);
        Ok(Self {
            origin,
            steps: std::array::from_fn(|k| lengths[k] / shape[k] as F),
            shape,
            periodic: true,
            clamped,
        })
    }

    /// Voxels per axis.
    pub fn shape(&self) -> [usize; 3] {
        self.shape
    }

    /// Position of voxel `(0, 0, 0)` (Å).
    pub fn origin(&self) -> [F; 3] {
        self.origin
    }

    /// Voxel spacing per axis (Å).
    pub fn steps(&self) -> [F; 3] {
        self.steps
    }

    /// The largest step: the resolution a report quotes.
    pub fn spacing(&self) -> F {
        self.steps.iter().copied().fold(0.0, F::max)
    }

    /// Whether the grid wraps on every axis.
    pub fn periodic(&self) -> bool {
        self.periodic
    }

    /// Whether the requested spacing was raised to stay under
    /// [`MAX_VOXELS`].
    pub fn clamped(&self) -> bool {
        self.clamped
    }

    /// Number of voxels.
    pub fn voxel_count(&self) -> usize {
        self.shape.iter().product()
    }

    /// Flat index of voxel `(i, j, k)` in a field over the grid.
    pub fn index(&self, i: usize, j: usize, k: usize) -> usize {
        (i * self.shape[1] + j) * self.shape[2] + k
    }

    /// Position of voxel `(i, j, k)` (Å).
    pub fn position(&self, i: usize, j: usize, k: usize) -> [F; 3] {
        let ijk = [i, j, k];
        std::array::from_fn(|a| self.origin[a] + ijk[a] as F * self.steps[a])
    }

    /// The cell the grid spans, as columns: `n · step` along each axis.
    pub fn cell(&self) -> [[F; 3]; 3] {
        std::array::from_fn(|a| {
            let mut column = [0.0; 3];
            column[a] = self.shape[a] as F * self.steps[a];
            column
        })
    }
}

/// `requested`, or the smallest isotropic scale-up of it whose grid fits
/// under [`MAX_VOXELS`], and whether it had to be raised.
fn fit(requested: F, count: impl Fn(F) -> [usize; 3]) -> (F, bool) {
    let voxels = |s: F| count(s).iter().product::<usize>();
    if voxels(requested) <= MAX_VOXELS {
        return (requested, false);
    }
    // The voxel count falls as s⁻³: start from the cube root of the
    // overshoot and creep up until it fits.
    let mut s = requested * (voxels(requested) as F / MAX_VOXELS as F).cbrt();
    while voxels(s) > MAX_VOXELS {
        s *= 1.05;
    }
    (s, true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn a_free_grid_pads_the_bounding_box() {
        // Points span 4 × 2 × 0 Å; pad 1 Å makes 6 × 4 × 2; at 0.5 Å that is
        // 13, 9 and 5 voxels (n − 1 steps cover the edge).
        let points = array![[0.0, 0.0, 0.0], [4.0, 2.0, 0.0]];
        let grid = VoxelGrid::around(points.view(), 1.0, 0.5);
        assert_eq!(grid.shape(), [13, 9, 5]);
        assert_eq!(grid.origin(), [-1.0, -1.0, -1.0]);
        assert_eq!(grid.position(12, 8, 4), [5.0, 3.0, 1.0]);
        assert_eq!(grid.cell()[0], [6.5, 0.0, 0.0]);
        assert!(!grid.periodic() && !grid.clamped());
        assert_eq!(grid.index(1, 0, 0), 45);
    }

    #[test]
    fn a_lone_atom_gets_a_box_and_a_huge_request_is_clamped() {
        let one = array![[2.0, 2.0, 2.0]];
        let grid = VoxelGrid::around(one.view(), 0.0, 0.25);
        // Edge max(2·0, 1) = 1 Å: 5 voxels per axis.
        assert_eq!(grid.shape(), [5, 5, 5]);
        let wide = array![[0.0, 0.0, 0.0], [1000.0, 1000.0, 1000.0]];
        let grid = VoxelGrid::around(wide.view(), 0.0, 0.1);
        assert!(grid.clamped() && grid.voxel_count() <= MAX_VOXELS);
        assert!(grid.spacing() > 6.0);
    }

    #[test]
    fn a_periodic_grid_divides_each_edge_evenly() {
        // 10 / 0.9 ≈ 11.1 → 11 voxels of 0.909 Å; 2 / 0.9 → 2, raised to 4.
        let grid = VoxelGrid::on_cell([0.0; 3], [10.0, 2.0, 9.0], 0.9).unwrap();
        assert_eq!(grid.shape(), [11, 4, 10]);
        assert_eq!(grid.steps(), [10.0 / 11.0, 0.5, 0.9]);
        assert_eq!(grid.cell()[1], [0.0, 2.0, 0.0]);
        assert!(grid.periodic());
        assert!(VoxelGrid::on_cell([0.0; 3], [1.0, 0.0, 1.0], 0.5).is_err());
    }
}
