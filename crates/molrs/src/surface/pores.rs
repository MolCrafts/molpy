//! Connected pores of a field on a periodic cell.
//!
//! A pore is a connected set of void voxels (`value <= isovalue`, the
//! outside of a positive-inside envelope), with face (6-) connectivity and
//! the cell's periodicity: a pore that leaves through one face and comes
//! back through the opposite one is one pore, not two.
//!
//! Union-find carries, for every voxel, its lattice offset to its root —
//! how many cells over it sits from the root's image. Joining two voxels
//! already in one set with offsets that disagree closes a loop around the
//! torus: the pore wraps onto its own periodic image along that difference.
//! The rank of all such wrap vectors ([`lattice_rank`]) is the pore's
//! spanning dimension: 0 for a closed cavity, 1 for a channel, 2 for a
//! sheet, 3 for a network through the cell.
//!
//! # Example
//!
//! ```
//! use molrs::surface::{VoxelGrid, label_pores};
//!
//! // A 4 × 4 × 4 cell, solid everywhere but one row of voxels along x,
//! // which runs out through the +x face and back in through −x.
//! let grid = VoxelGrid::on_cell([0.0; 3], [4.0; 3], 1.0)?;
//! let mut values = vec![1.0; grid.voxel_count()];
//! for i in 0..4 {
//!     values[grid.index(i, 1, 1)] = -1.0;
//! }
//! let pores = label_pores(&grid, &values, 0.0)?;
//! assert_eq!(pores.pores.len(), 1);
//! assert_eq!((pores.pores[0].voxels, pores.pores[0].dimension), (4, 1));
//! # Ok::<(), molrs::core::MolRsError>(())
//! ```

use std::collections::HashMap;

use super::VoxelGrid;
use crate::core::MolRsError;
use crate::op::F;

/// One connected pore.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pore {
    /// Voxel count.
    pub voxels: usize,
    /// Volume (Å³): the voxel count times one voxel's volume.
    pub volume: F,
    /// Spanning dimension, 0..=3: the [`lattice_rank`] of the pore's wrap
    /// vectors.
    pub dimension: usize,
}

/// The void of a field split into pores.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct PoreLabels {
    /// Pore index per voxel (into [`pores`](Self::pores)); −1 for solid.
    pub labels: Vec<i32>,
    /// Pores by decreasing voxel count; equal counts keep the order of
    /// their first voxel in the field.
    pub pores: Vec<Pore>,
    /// Void voxels over all voxels.
    pub void_fraction: F,
}

/// Rank of a set of integer 3-vectors: 0 when all are zero, up to 3 when
/// three of them are linearly independent. Exact (integer arithmetic).
pub fn lattice_rank(vectors: &[[i32; 3]]) -> usize {
    let wide = |v: &[i32; 3]| v.map(i128::from);
    let Some(a) = vectors.iter().map(wide).find(|v| *v != [0; 3]) else {
        return 0;
    };
    let Some(b) = vectors.iter().map(wide).find(|v| cross(a, *v) != [0; 3]) else {
        return 1;
    };
    let normal = cross(a, b);
    let off_plane = vectors.iter().map(wide).any(|v| dot(normal, v) != 0);
    if off_plane { 3 } else { 2 }
}

/// Label the void of `values` on the periodic `grid` into pores.
///
/// `values` is a field over `grid` in its [`index`](VoxelGrid::index)
/// order; a voxel is void when its value is at most `isovalue`.
///
/// # Errors
///
/// [`MolRsError::Validation`] when `grid` is not periodic or `values` does
/// not hold one value per voxel.
pub fn label_pores(grid: &VoxelGrid, values: &[F], isovalue: F) -> Result<PoreLabels, MolRsError> {
    check_field(grid, values.len(), "field")?;
    let [nx, ny, nz] = grid.shape();
    let n = grid.voxel_count();
    let is_void = |i: usize| values[i] <= isovalue;
    let mut uf = OffsetUnionFind::new(n);
    let mut void_count = 0usize;
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                let a = grid.index(i, j, k);
                if !is_void(a) {
                    continue;
                }
                void_count += 1;
                // +x, +y, +z neighbours; the wrap carries a one-cell shift.
                let steps = [
                    (
                        grid.index((i + 1) % nx, j, k),
                        [i32::from(i + 1 == nx), 0, 0],
                    ),
                    (
                        grid.index(i, (j + 1) % ny, k),
                        [0, i32::from(j + 1 == ny), 0],
                    ),
                    (
                        grid.index(i, j, (k + 1) % nz),
                        [0, 0, i32::from(k + 1 == nz)],
                    ),
                ];
                for (b, shift) in steps {
                    if is_void(b) {
                        uf.union(a, b, shift);
                    }
                }
            }
        }
    }

    // Roots in the order of their first voxel, with their sizes.
    let mut roots: Vec<usize> = Vec::new();
    let mut sizes: HashMap<usize, usize> = HashMap::new();
    let mut root_of = vec![usize::MAX; n];
    for (i, root) in root_of.iter_mut().enumerate() {
        if !is_void(i) {
            continue;
        }
        let (r, _) = uf.find(i);
        *root = r;
        let size = sizes.entry(r).or_insert(0);
        if *size == 0 {
            roots.push(r);
        }
        *size += 1;
    }
    // Stable: equal sizes keep first-voxel order.
    roots.sort_by(|a, b| sizes[b].cmp(&sizes[a]));
    let rank: HashMap<usize, i32> = roots
        .iter()
        .enumerate()
        .map(|(k, &r)| (r, k as i32))
        .collect();
    let labels = root_of
        .iter()
        .map(|r| if *r == usize::MAX { -1 } else { rank[r] })
        .collect();
    let voxel_volume: F = grid.steps().iter().product();
    let pores = roots
        .iter()
        .map(|r| {
            let voxels = sizes[r];
            Pore {
                voxels,
                volume: voxels as F * voxel_volume,
                dimension: lattice_rank(uf.wraps.get(r).map_or(&[], Vec::as_slice)),
            }
        })
        .collect();
    Ok(PoreLabels {
        labels,
        pores,
        void_fraction: void_count as F / n as F,
    })
}

/// Fails unless `grid` is periodic and a field of `len` values covers it.
pub(super) fn check_field(grid: &VoxelGrid, len: usize, what: &str) -> Result<(), MolRsError> {
    if !grid.periodic() {
        return Err(MolRsError::validation(
            "pore analysis needs a periodic grid (VoxelGrid::on_cell)",
        ));
    }
    if len != grid.voxel_count() {
        return Err(MolRsError::validation(format!(
            "{what} has {len} values for a grid of {} voxels",
            grid.voxel_count()
        )));
    }
    Ok(())
}

/// Union-find whose every voxel also knows its lattice offset to its root.
struct OffsetUnionFind {
    parent: Vec<usize>,
    /// Lattice offset of each voxel relative to its parent.
    offset: Vec<[i32; 3]>,
    /// Wrap vectors closed so far, per root.
    wraps: HashMap<usize, Vec<[i32; 3]>>,
    /// Scratch for [`find`](Self::find).
    path: Vec<usize>,
}

impl OffsetUnionFind {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
            offset: vec![[0; 3]; n],
            wraps: HashMap::new(),
            path: Vec::new(),
        }
    }

    /// Root of `i`, with `i`'s offset to it; compresses the path.
    fn find(&mut self, i: usize) -> (usize, [i32; 3]) {
        self.path.clear();
        let mut r = i;
        while self.parent[r] != r {
            self.path.push(r);
            r = self.parent[r];
        }
        // Walk back from the node nearest the root, accumulating offsets.
        let mut acc = [0; 3];
        for &v in self.path.iter().rev() {
            acc = add(acc, self.offset[v]);
            self.parent[v] = r;
            self.offset[v] = acc;
        }
        // A root's own offset is always zero.
        (r, self.offset[i])
    }

    /// Join `a` and `b`, where `b`'s image sits at `a` + `shift` cells.
    fn union(&mut self, a: usize, b: usize, shift: [i32; 3]) {
        let (ra, oa) = self.find(a);
        let (rb, ob) = self.find(b);
        // Position of b's root image relative to a's root: oa + shift − ob.
        let d: [i32; 3] = std::array::from_fn(|k| oa[k] + shift[k] - ob[k]);
        if ra == rb {
            if d != [0; 3] {
                self.wraps.entry(ra).or_default().push(d);
            }
            return;
        }
        self.parent[rb] = ra;
        self.offset[rb] = d;
        if let Some(moved) = self.wraps.remove(&rb) {
            self.wraps.entry(ra).or_default().extend(moved);
        }
    }
}

fn add(a: [i32; 3], b: [i32; 3]) -> [i32; 3] {
    std::array::from_fn(|k| a[k] + b[k])
}

fn cross(a: [i128; 3], b: [i128; 3]) -> [i128; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot(a: [i128; 3], b: [i128; 3]) -> i128 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[cfg(test)]
mod tests {
    use super::*;

    const SOLID: F = 1.0;
    const VOID: F = -1.0;

    /// A 4 × 4 × 4 periodic cell of 2 Å voxels (8 Å³ each), all solid but
    /// the listed voxels.
    fn cell_with_void(void: &[[usize; 3]]) -> (VoxelGrid, Vec<F>) {
        let grid = VoxelGrid::on_cell([0.0; 3], [8.0; 3], 2.0).unwrap();
        let mut values = vec![SOLID; grid.voxel_count()];
        for &[i, j, k] in void {
            values[grid.index(i, j, k)] = VOID;
        }
        (grid, values)
    }

    #[test]
    fn lattice_rank_counts_independent_vectors() {
        assert_eq!(lattice_rank(&[]), 0);
        assert_eq!(lattice_rank(&[[0, 0, 0]]), 0);
        assert_eq!(lattice_rank(&[[0, 0, 0], [0, -2, 0]]), 1);
        assert_eq!(lattice_rank(&[[1, 0, 0], [0, 1, 0]]), 2);
        assert_eq!(lattice_rank(&[[1, 0, 0], [0, 1, 0], [0, 0, 1]]), 3);
    }

    #[test]
    fn lattice_rank_ignores_dependent_vectors() {
        // Multiples of one vector span a line.
        assert_eq!(lattice_rank(&[[1, 0, 0], [2, 0, 0], [-3, 0, 0]]), 1);
        // (1,1,0) + (1,−1,0) = (2,0,0): three vectors in the z = 0 plane.
        assert_eq!(lattice_rank(&[[1, 1, 0], [1, -1, 0], [2, 0, 0]]), 2);
        // Rows of the classic singular matrix: (7,8,9) = 2·(4,5,6) − (1,2,3).
        assert_eq!(lattice_rank(&[[1, 2, 3], [4, 5, 6], [7, 8, 9]]), 2);
        // Changing one entry breaks the dependence (det = −3).
        assert_eq!(lattice_rank(&[[1, 2, 3], [4, 5, 6], [7, 8, 10]]), 3);
    }

    #[test]
    fn two_separate_cavities_are_two_closed_pores_largest_first() {
        // A lone voxel at the corner and a two-voxel cavity in the middle;
        // the corner voxel's periodic neighbours (3,0,0), (0,3,0), (0,0,3)
        // are solid, so nothing joins them.
        let (grid, values) = cell_with_void(&[[0, 0, 0], [2, 2, 1], [2, 2, 2]]);
        let pores = label_pores(&grid, &values, 0.0).unwrap();
        assert_eq!(
            pores.pores,
            [
                Pore {
                    voxels: 2,
                    volume: 16.0,
                    dimension: 0
                },
                Pore {
                    voxels: 1,
                    volume: 8.0,
                    dimension: 0
                },
            ]
        );
        assert_eq!(pores.labels[grid.index(2, 2, 1)], 0);
        assert_eq!(pores.labels[grid.index(2, 2, 2)], 0);
        assert_eq!(pores.labels[grid.index(0, 0, 0)], 1);
        assert_eq!(pores.labels.iter().filter(|l| **l == -1).count(), 61);
        assert_eq!(pores.void_fraction, 3.0 / 64.0);
    }

    #[test]
    fn a_pore_cut_by_a_face_is_one_closed_pore() {
        // (3,0,0) and (0,0,0) touch through the x face but do not wrap.
        let (grid, values) = cell_with_void(&[[3, 0, 0], [0, 0, 0]]);
        let pores = label_pores(&grid, &values, 0.0).unwrap();
        assert_eq!(
            pores.pores,
            [Pore {
                voxels: 2,
                volume: 16.0,
                dimension: 0
            }]
        );
    }

    #[test]
    fn a_channel_through_the_cell_wraps_onto_itself_and_a_segment_does_not() {
        // A full row along x at (j, k) = (1, 1): four voxels, rank 1. A row
        // of three at (3, 3) stops short of the face: rank 0. The two rows
        // are two voxels apart in y and z, and (i,3,3)'s periodic
        // neighbours (i,0,3), (i,3,0) are solid.
        let channel: Vec<_> = (0..4).map(|i| [i, 1, 1]).collect();
        let segment: Vec<_> = (0..3).map(|i| [i, 3, 3]).collect();
        let (grid, values) = cell_with_void(&[channel, segment].concat());
        let pores = label_pores(&grid, &values, 0.0).unwrap();
        assert_eq!(
            pores.pores,
            [
                Pore {
                    voxels: 4,
                    volume: 32.0,
                    dimension: 1
                },
                Pore {
                    voxels: 3,
                    volume: 24.0,
                    dimension: 0
                },
            ]
        );
        assert_eq!(pores.labels[grid.index(3, 1, 1)], 0);
        assert_eq!(pores.labels[grid.index(0, 3, 3)], 1);
    }

    #[test]
    fn a_slab_is_rank_two_and_an_empty_cell_rank_three() {
        let slab: Vec<_> = (0..16).map(|n| [n / 4, n % 4, 0]).collect();
        let (grid, values) = cell_with_void(&slab);
        let pores = label_pores(&grid, &values, 0.0).unwrap();
        assert_eq!(
            pores.pores,
            [Pore {
                voxels: 16,
                volume: 128.0,
                dimension: 2
            }]
        );
        assert_eq!(pores.void_fraction, 0.25);

        let open = vec![VOID; grid.voxel_count()];
        let pores = label_pores(&grid, &open, 0.0).unwrap();
        assert_eq!(
            pores.pores,
            [Pore {
                voxels: 64,
                volume: 512.0,
                dimension: 3
            }]
        );
        assert_eq!(pores.void_fraction, 1.0);
        assert!(pores.labels.iter().all(|l| *l == 0));
    }

    #[test]
    fn a_value_at_the_isovalue_is_void_and_a_solid_cell_has_no_pores() {
        let grid = VoxelGrid::on_cell([0.0; 3], [8.0; 3], 2.0).unwrap();
        let level = vec![0.5; grid.voxel_count()];
        assert_eq!(label_pores(&grid, &level, 0.5).unwrap().pores.len(), 1);
        let pores = label_pores(&grid, &level, 0.4).unwrap();
        assert!(pores.pores.is_empty() && pores.void_fraction == 0.0);
        assert!(pores.labels.iter().all(|l| *l == -1));
    }

    #[test]
    fn a_short_field_or_a_free_grid_is_rejected() {
        let grid = VoxelGrid::on_cell([0.0; 3], [8.0; 3], 2.0).unwrap();
        assert!(matches!(
            label_pores(&grid, &[0.0; 63], 0.0),
            Err(MolRsError::Validation { .. })
        ));
        let free = VoxelGrid::around(ndarray::array![[0.0, 0.0, 0.0]].view(), 1.0, 0.5);
        let values = vec![0.0; free.voxel_count()];
        assert!(matches!(
            label_pores(&free, &values, 0.0),
            Err(MolRsError::Validation { .. })
        ));
    }
}
