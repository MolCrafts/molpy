//! Unsmeared number density in fixed laboratory coordinates.

use crate::compute::{Accumulate, Axis, Compute, ComputeError, RegularGrid, Stream};
use crate::op::F;
use ndarray::{Array3, ArrayView2};

/// Count visits on a nonperiodic Cartesian grid, including its upper faces.
/// Internal faces at `origin + i * spacing` belong to voxel `i`.
/// Each frame supplies selected positions in Å without alignment or wrapping.
///
/// ```
/// use molrs::compute::{Compute, LabDensity, RegularGrid};
/// use ndarray::array;
///
/// let grid = RegularGrid::centered([2.0; 3], [2; 3])?;
/// let points = array![[1.0, 0.0, 0.0]];
/// let result = LabDensity::new(grid)?.compute(&[points.view()])?;
/// assert_eq!(result.counts[[1, 1, 1]], 1);
/// # Ok::<(), molrs::compute::ComputeError>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct LabDensity {
    grid: RegularGrid,
    axes: [Axis; 3],
}

impl LabDensity {
    /// Configure a fixed grid with positive, axis-aligned voxel edges.
    ///
    /// # Errors
    /// Refuses periodic, skewed or reversed grids, unrepresentable bounds,
    /// invalid voxel volumes and shapes too large for an array.
    pub fn new(grid: RegularGrid) -> Result<Self, ComputeError> {
        let dims = grid.dims();
        let basis = grid.basis();
        let cartesian = matches!(
            basis,
            [[dx, 0., 0.], [0., dy, 0.], [0., 0., dz]] if dx > 0. && dy > 0. && dz > 0.
        );
        let volume = grid.voxel_volume();
        let size = dims
            .into_iter()
            .try_fold(size_of::<u64>(), usize::checked_mul);
        if size.is_none_or(|bytes| bytes > isize::MAX as usize)
            || !volume.is_finite()
            || volume <= 0.0
            || grid.pbc().contains(&true)
            || !cartesian
        {
            return Err(ComputeError::OutOfRange {
                field: "LabDensity requires a representable nonperiodic positive Cartesian grid",
                value: format!("{grid:?}"),
            });
        }
        let lower = grid.origin();
        let axis = |i: usize| {
            let a = Axis::from_spacing(lower[i], basis[i][i], dims[i])?;
            // Rounding the upper face can shrink the effective voxel width.
            let effective = (a.max() - a.min()) / a.n_bins() as F;
            for width in [a.width(), effective] {
                if !width.is_finite() || a.min() + width <= a.min() || a.max() - width >= a.max() {
                    return Err(ComputeError::OutOfRange {
                        field: "LabDensity voxel width",
                        value: width.to_string(),
                    });
                }
            }
            Ok(a)
        };
        Ok(Self {
            grid,
            axes: [axis(0)?, axis(1)?, axis(2)?],
        })
    }
}

impl Compute for LabDensity {
    type Input<'a> = &'a [ArrayView2<'a, F>];
    type Output = LabDensityResult;

    fn compute(&self, frames: Self::Input<'_>) -> Result<Self::Output, ComputeError> {
        self.accumulator().fold(frames.iter().copied())
    }
}

impl Stream for LabDensity {
    type Accumulator = LabDensityAccumulator;

    fn accumulator(&self) -> Self::Accumulator {
        LabDensityAccumulator {
            config: self.clone(),
            counts: Array3::zeros(self.grid.dims()),
            n_frames: 0,
            n_samples: 0,
        }
    }
}

/// Running visit counts for a [`LabDensity`].
#[derive(Debug, Clone)]
pub struct LabDensityAccumulator {
    config: LabDensity,
    counts: Array3<u64>,
    n_frames: usize,
    n_samples: u64,
}

impl Accumulate for LabDensityAccumulator {
    type Item<'a> = ArrayView2<'a, F>;
    type Output = LabDensityResult;

    fn push(&mut self, positions: Self::Item<'_>) -> Result<(), ComputeError> {
        if positions.ncols() != 3 {
            return Err(ComputeError::BadShape {
                expected: "positions N × 3".into(),
                got: format!("N × {}", positions.ncols()),
            });
        }
        if let Some(index) = positions.iter().position(|x| !x.is_finite()) {
            return Err(ComputeError::NonFinite {
                where_: "positions",
                index,
            });
        }
        // Total input rows bound every voxel count, even when all rows hit
        // one voxel. Check both counters before changing any bins.
        let n_samples = self.n_samples.checked_add(positions.nrows() as u64);
        let (Some(n_samples), Some(n_frames)) = (n_samples, self.n_frames.checked_add(1)) else {
            return Err(ComputeError::OutOfRange {
                field: "LabDensity counters",
                value: "overflow".into(),
            });
        };
        let [x, y, z] = self.config.axes;
        let (_, ny, nz) = self.counts.dim();
        let counts = self.counts.as_slice_mut().expect("row-major histogram");
        for row in positions.rows() {
            // A miss on any axis excludes the point from the entire grid.
            if let Some(i) = x.index_closed(row[0])?
                && let Some(j) = y.index_closed(row[1])?
                && let Some(k) = z.index_closed(row[2])?
            {
                counts[(i * ny + j) * nz + k] += 1;
            }
        }
        self.n_frames = n_frames;
        self.n_samples = n_samples;
        Ok(())
    }

    fn finish(&self) -> Result<Self::Output, ComputeError> {
        if self.n_frames == 0 {
            return Err(ComputeError::EmptyInput);
        }
        let voxel_volume = self.config.grid.voxel_volume();
        let density = self
            .counts
            .mapv(|c| c as F / self.n_frames as F / voxel_volume);
        Ok(LabDensityResult {
            counts: self.counts.clone(),
            density,
            grid: self.config.grid.clone(),
            voxel_volume,
            n_frames: self.n_frames,
        })
    }
}

/// A snapshot of the laboratory-frame histogram.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct LabDensityResult {
    /// Visits summed over all frames, indexed by x, y, z.
    pub counts: Array3<u64>,
    /// Mean visits per unit volume (Å⁻³).
    pub density: Array3<F>,
    /// Fixed laboratory grid.
    pub grid: RegularGrid,
    /// Volume per voxel in Å³.
    pub voxel_volume: F,
    /// Frames including those with empty selections.
    pub n_frames: usize,
}

crate::compute::spec::compute_spec! {
    LabDensity as "LabDensity", Frames;
    params |_s| { grid: Grid; }
    inputs { positions: Positions; }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{Array2, array};

    #[test]
    fn decimal_faces_use_the_supplied_spacing() -> Result<(), ComputeError> {
        let grid = RegularGrid::new(
            [0., -1., 2.],
            [[0.1, 0., 0.], [0., 0.5, 0.], [0., 0., 2.]],
            [3, 1, 1],
            [false; 3],
        )?;
        let lab = LabDensity::new(grid)?;
        let face: F = 0.1;
        let upper = 3. * face;
        for (x, visits) in [
            (face.next_down(), [1, 0, 0]),
            (face, [0, 1, 0]),
            (face.next_up(), [0, 1, 0]),
            (upper, [0, 0, 1]),
            (upper.next_up(), [0, 0, 0]),
        ] {
            let frame = array![[x, -0.5, 4.]];
            let result = lab.compute(&[frame.view(), Array2::zeros((0, 3)).view()])?;
            let expected = Array3::from_shape_vec([3, 1, 1], visits.to_vec()).unwrap();
            assert_eq!(result.counts, expected, "x = {x}");
            assert_eq!(result.density, expected.mapv(|n| n as F * 5.));
        }
        Ok(())
    }

    #[test]
    fn shifted_unequal_voxels_include_all_upper_faces() -> Result<(), ComputeError> {
        let grid = RegularGrid::new(
            [-1., 2., 0.],
            [[0.5, 0., 0.], [0., 2., 0.], [0., 0., 0.25]],
            [2, 3, 4],
            [false; 3],
        )?;
        let points = array![
            [-1., 2., 0.],
            [-0.5, 4., 0.25],
            [0., 2., 0.],
            [-1., 8., 0.],
            [-1., 2., 1.],
            [0., 8., 1.],
            [0., 8., 1.],
            [0_f64.next_up(), 8., 1.],
            [(-1_f64).next_down(), 2., 0.]
        ];
        let result =
            LabDensity::new(grid)?.compute(&[points.view(), Array2::zeros((0, 3)).view()])?;
        let mut expected = Array3::zeros([2, 3, 4]);
        for index in [[0, 0, 0], [1, 1, 1], [1, 0, 0], [0, 2, 0], [0, 0, 3]] {
            expected[index] = 1_u64;
        }
        expected[[1, 2, 3]] = 2;
        assert_eq!(result.counts, expected);
        assert_eq!(result.density[[1, 2, 3]], 4.);
        assert_eq!(result.density.sum() * result.voxel_volume, 3.5);
        Ok(())
    }

    #[test]
    fn invalid_frames_and_overflow_do_not_change_counts() -> Result<(), ComputeError> {
        let mut acc = LabDensity::new(RegularGrid::centered([1.; 3], [1; 3])?)?.accumulator();
        assert!(matches!(acc.finish(), Err(ComputeError::EmptyInput)));
        acc.push(Array2::zeros((0, 3)).view())?;
        let empty = acc.finish()?;
        assert_eq!(empty.counts.sum(), 0);
        assert!(acc.push(Array2::zeros((1, 2)).view()).is_err());
        assert!(
            acc.push(array![[0., 0., 0.], [2., 0., F::NAN]].view())
                .is_err()
        );
        acc.n_samples = u64::MAX;
        assert!(acc.push(Array2::zeros((1, 3)).view()).is_err());
        assert_eq!(acc.finish()?, empty);
        Ok(())
    }

    #[test]
    fn impossible_shapes_and_bounds_are_refused_before_allocation() -> Result<(), ComputeError> {
        let mut basis = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
        for (origin, dims) in [([0.; 3], [usize::MAX, 2, 2]), ([F::MAX; 3], [2; 3])] {
            assert!(LabDensity::new(RegularGrid::new(origin, basis, dims, [false; 3])?).is_err());
        }
        // At 2^53 the face offsets round to 0, 2, 2, 4, 4.
        basis[0][0] = 1.125;
        let grid = RegularGrid::new([2_f64.powi(53), 0., 0.], basis, [4, 1, 1], [false; 3])?;
        assert!(LabDensity::new(grid).is_err());
        Ok(())
    }
}
