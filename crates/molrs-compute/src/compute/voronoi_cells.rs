//! Cell geometry shared by imported faces and native tessellations.

use crate::compute::ComputeError;
use molrs::op::F;
use ndarray::ArrayView1;

/// One bounding face of a cell: its area and the index of the neighbour cell
/// across it. `neighbor < 0` ([`VORONOI_BOUNDARY`]) marks a residual
/// initial-box face; a `RadicalVoronoi`
/// tessellation never leaves one, because every periodic cell is bounded by
/// real neighbours — its own images at the least.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct VoronoiFace {
    /// Face area (Å²), or edge length (Å) in 2D.
    pub area: F,
    /// Signed volume from generator to face (Å³), or triangle area (Å²) in 2D.
    pub pyramid_volume: F,
    /// Index of the generator across this face (an atom/probe index), or a
    /// negative sentinel for an unclipped initial-box face.
    pub neighbor: i64,
    /// Displacement to the neighboring image (Å), unavailable for imported faces.
    pub vector: Option<[F; 3]>,
}

/// Boundary sentinel for an initial-box face that was never clipped away.
pub const VORONOI_BOUNDARY: i64 = -1;

/// One cell per generator, imported or computed by `RadicalVoronoi`.
///
/// The native tessellation builds a cell by *successive half-space clipping* of an initially
/// box-sized convex polyhedron against the radical plane of each candidate
/// neighbour — the same plane-cut semantics as voro++'s
/// `voronoicell_base::nplane` (`src/v_cell.cpp`), with the radical (power)
/// offset from `radius_poly` (`src/v_rad_option.h`). voro++ maintains an
/// incremental vertex/edge structure for speed; molrs uses a direct
/// convex-polyhedron clip (deliberate deviation, documented on
/// `RadicalVoronoi`) — slower but numerically identical: the cut plane,
/// the kept half-space, and the resulting face/area/neighbour relations match.
///
/// # References
/// - Rycroft, *Chaos* **2009**, 19, 041111 (voro++ cell-by-cell algorithm).
/// - Aurenhammer, *SIAM J. Comput.* **1987**, 16, 78 (power diagrams).
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct VoronoiCells {
    /// Spatial dimension of the tessellation (2 or 3).
    pub dimension: usize,
    /// Cell volume (Å³), or area (Å²) in 2D.
    pub volumes: Vec<F>,
    /// Vertices in the original generator image (Å), unavailable for imported faces.
    pub vertices: Option<Vec<Vec<[F; 3]>>>,
    /// Bounding faces per generator.
    pub faces: Vec<Vec<VoronoiFace>>,
}

impl VoronoiCells {
    /// Import ordinary Voronoi faces grouped by generator. Offsets delimit
    /// directed faces, including separate images of the same neighbor.
    /// In dimension d, volumes have units Å^d, weights Å^(d−1), distances Å.
    ///
    /// # Errors
    /// Refuses inconsistent offsets, lengths, indices or dimensions and
    /// nonpositive or nonfinite geometry.
    pub fn from_faces(
        volumes: ArrayView1<'_, F>,
        offsets: ArrayView1<'_, usize>,
        neighbors: ArrayView1<'_, usize>,
        weights: ArrayView1<'_, F>,
        distances: ArrayView1<'_, F>,
        dimension: usize,
    ) -> Result<Self, ComputeError> {
        if !matches!(dimension, 2 | 3) {
            return Err(ComputeError::OutOfRange {
                field: "dimension",
                value: dimension.to_string(),
            });
        }
        let n = volumes.len();
        let m = neighbors.len();
        for (what, expected, got) in [
            ("offsets", n + 1, offsets.len()),
            ("weights", m, weights.len()),
            ("distances", m, distances.len()),
        ] {
            if got != expected {
                return Err(ComputeError::DimensionMismatch {
                    what,
                    expected,
                    got,
                });
            }
        }
        if offsets[0] != 0 || offsets[n] != m || !offsets.iter().is_sorted() {
            return Err(ComputeError::BadShape {
                expected: format!("nondecreasing offsets from 0 to {m}"),
                got: offsets.to_string(),
            });
        }
        let mut faces = Vec::with_capacity(n);
        for (i, &volume) in volumes.iter().enumerate() {
            if !volume.is_finite() || volume <= 0.0 {
                return Err(ComputeError::OutOfRange {
                    field: "volumes",
                    value: volume.to_string(),
                });
            }
            let range = offsets[i]..offsets[i + 1];
            let mut row = Vec::with_capacity(range.len());
            for j in range {
                let neighbor = neighbors[j];
                if neighbor >= n {
                    return Err(ComputeError::OutOfRange {
                        field: "neighbors",
                        value: neighbor.to_string(),
                    });
                }
                let area = weights[j];
                let distance = distances[j];
                let pyramid_volume = area * distance / (2 * dimension) as F;
                if area <= 0.0
                    || distance <= 0.0
                    || !pyramid_volume.is_finite()
                    || pyramid_volume <= 0.0
                {
                    return Err(ComputeError::OutOfRange {
                        field: "face weights and distances",
                        value: format!("face {j}: {area}, {distance}"),
                    });
                }
                row.push(VoronoiFace {
                    neighbor: neighbor as i64,
                    vector: None,
                    area,
                    pyramid_volume,
                });
            }
            faces.push(row);
        }
        Ok(Self {
            dimension,
            volumes: volumes.to_vec(),
            vertices: None,
            faces,
        })
    }

    /// Sum of all cell volumes — equals the box volume for a correct periodic
    /// tessellation (the headline invariant).
    pub fn total_volume(&self) -> F {
        self.volumes.iter().sum()
    }

    /// Number of generators (cells).
    pub fn len(&self) -> usize {
        self.volumes.len()
    }

    /// Whether the tessellation is empty.
    pub fn is_empty(&self) -> bool {
        self.volumes.is_empty()
    }

    /// Sorted, de-duplicated neighbour generator indices of cell `i`
    /// (negative box sentinels dropped).
    pub fn neighbors(&self, i: usize) -> Vec<i64> {
        let mut v: Vec<i64> = self.faces[i]
            .iter()
            .map(|f| f.neighbor)
            .filter(|&n| n >= 0)
            .collect();
        v.sort_unstable();
        v.dedup();
        v
    }
}
