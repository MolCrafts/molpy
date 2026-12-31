//! Distinct displacement dot products by initial radial or chain separation.
use crate::compute::{Compute, ComputeError};
use crate::op::F;
use crate::op::vec3::{dot, norm};
use ndarray::{Array1, Array2};
/// Distinct displacement dot products by initial radial or chain separation.
/// Use chain_length = 0 for radial bins. Positive chain lengths select
/// within-chain pairs only. Self queries count both orders and exclude the
/// diagonal. Radial bins use the origin cell, separately from the unwrapped
/// trajectories, so box dilation never changes shell membership mid-lag.
/// Fit cumulative and complement curves with [`crate::compute::LinearFit`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DisplacementShells {
    n_bins: usize,
    stride: usize,
    self_query: bool,
    chain_length: usize,
}

/// Borrowed data for [`DisplacementShells`].
#[derive(Clone, Copy)]
pub struct DisplacementShellsInput<'a> {
    /// Unwrapped first population in a common frame.
    pub a: ndarray::ArrayView3<'a, F>,
    /// Unwrapped second population in that frame.
    pub b: ndarray::ArrayView3<'a, F>,
    /// Physical first-population coordinates for initial distances.
    pub initial_a: ndarray::ArrayView3<'a, F>,
    /// Physical second-population coordinates for initial distances.
    pub initial_b: ndarray::ArrayView3<'a, F>,
    /// One periodic cell per sample.
    pub boxes: &'a [crate::core::SimBox],
    /// Lags in frames.
    pub lags: &'a [usize],
}

/// Measurements from [`DisplacementShells`].
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct DisplacementShellsResult {
    /// Upper bin edges in units of the instantaneous half-box, or backbone steps.
    pub edges: ndarray::Array1<F>,
    /// Half the shortest cell height in each frame.
    pub half_box: ndarray::Array1<F>,
    /// Ordered pairs per lag and shell, summed over origins.
    pub counts: ndarray::Array2<F>,
    /// Mean dot product per pair in each shell. Zero in empty bins.
    pub correlation: ndarray::Array2<F>,
    /// Cumulative sum of pair products per origin.
    pub cumulative: ndarray::Array2<F>,
    /// Complement of the cumulative sum, including all pairs beyond half the cell.
    pub tail: ndarray::Array2<F>,
    /// Number of complementary pairs per origin at each lag and cutoff.
    pub tail_pairs: Array2<F>,
    /// Mean dot product per complementary pair. Check tail_pairs before using empty bins.
    pub tail_mean: Array2<F>,
    /// Sum of all distinct pair products per origin.
    pub full: ndarray::Array1<F>,
    /// Number of time origins at each lag.
    pub origins: ndarray::Array1<F>,
}

impl DisplacementShellsResult {
    /// Expected sum outside each cutoff for a spatially uniform per-pair
    /// correlation. Use the actual pair exposure at each lag, including
    /// pairs in the box corners.
    pub fn uniform_tail(
        &self,
        background: ndarray::ArrayView1<'_, F>,
    ) -> Result<Array2<F>, ComputeError> {
        if background.len() != self.tail.nrows() {
            return Err(ComputeError::BadShape {
                expected: format!("{} lags", self.tail.nrows()),
                got: background.len().to_string(),
            });
        }
        if let Some(index) = background.iter().position(|v| !v.is_finite()) {
            return Err(ComputeError::NonFinite {
                where_: "background",
                index,
            });
        }
        Ok(&self.tail_pairs * &background.insert_axis(ndarray::Axis(1)))
    }
}

impl DisplacementShells {
    /// Configure distinct displacement dot products by initial radial or chain separation.
    pub fn new(
        n_bins: usize,
        stride: usize,
        self_query: bool,
        chain_length: usize,
    ) -> Result<Self, ComputeError> {
        if n_bins == 0
            || stride == 0
            || (chain_length > 0 && (!self_query || n_bins != chain_length - 1))
        {
            return Err(ComputeError::OutOfRange {
                field: "shell configuration",
                value: format!("{n_bins}, {stride}, {self_query}, {chain_length}"),
            });
        }

        Ok(Self {
            n_bins,
            stride,
            self_query,
            chain_length,
        })
    }
}
impl Compute for DisplacementShells {
    type Input<'a> = DisplacementShellsInput<'a>;
    type Output = DisplacementShellsResult;
    fn compute(&self, input: DisplacementShellsInput<'_>) -> Result<Self::Output, ComputeError> {
        let DisplacementShellsInput {
            a,
            b,
            initial_a,
            initial_b,
            boxes,
            lags,
        } = input;
        let Self {
            n_bins,
            stride,
            self_query,
            chain_length,
        } = *self;

        let (t, n, d) = a.dim();
        let m = b.dim().1;
        if n == 0
            || m == 0
            || d != 3
            || t != boxes.len()
            || b.dim() != (t, m, 3)
            || initial_a.dim() != a.dim()
            || initial_b.dim() != b.dim()
            || (self_query && n != m)
            || (chain_length > 0 && !n.is_multiple_of(chain_length))
            || lags.is_empty()
            || lags.iter().any(|&v| v >= t)
        {
            return Err(ComputeError::BadShape {
                expected: "compatible vector series, boxes and available lags".into(),
                got: format!("{:?}, {:?}", a.dim(), b.dim()),
            });
        }
        for data in [a, b, initial_a, initial_b] {
            if let Some(index) = data.iter().position(|v| !v.is_finite()) {
                return Err(ComputeError::NonFinite {
                    where_: "coordinates",
                    index,
                });
            }
        }
        let half_box = Array1::from_iter(boxes.iter().map(|cell| {
            cell.nearest_plane_distance()
                .iter()
                .copied()
                .fold(F::INFINITY, F::min)
                / 2.
        }));
        if half_box.iter().any(|&x| !x.is_finite() || x <= 0.) {
            return Err(ComputeError::OutOfRange {
                field: "cell height",
                value: "expected positive heights".into(),
            });
        }
        let radial = crate::compute::Axis::new(0., 1., n_bins)?;
        let edges = if chain_length == 0 {
            radial.edges().slice(ndarray::s![1..]).to_owned()
        } else {
            Array1::from_shape_fn(n_bins, |i| (i + 1) as F)
        };
        let k = lags.len();
        let mut counts = Array2::<F>::zeros((k, n_bins));
        let mut sums = Array2::<F>::zeros((k, n_bins));
        let mut full = Array1::<F>::zeros(k);
        let mut origins = Array1::<F>::zeros(k);
        let mut da = vec![[0.; 3]; n * k];
        let mut db = vec![[0.; 3]; m * k];
        for origin in (0..t).step_by(stride) {
            let mic = boxes[origin].mic();
            let active: Vec<_> = lags
                .iter()
                .enumerate()
                .filter(|&(_, &lag)| lag < t - origin)
                .collect();
            for &(h, &lag) in &active {
                origins[h] += 1.;
                for (x, buffer) in [(a, &mut da), (b, &mut db)] {
                    for i in 0..x.dim().1 {
                        buffer[i * k + h] = std::array::from_fn(|axis| {
                            x[[origin + lag, i, axis]] - x[[origin, i, axis]]
                        });
                    }
                }
            }
            for i in 0..n {
                let range = match i.checked_div(chain_length) {
                    Some(chain) => chain * chain_length..(chain + 1) * chain_length,
                    None => 0..m,
                };
                for j in range {
                    if self_query && i == j {
                        continue;
                    }
                    let bin = if chain_length == 0 {
                        let dr = mic.apply(std::array::from_fn(|axis| {
                            initial_b[[origin, j, axis]] - initial_a[[origin, i, axis]]
                        }));
                        radial.index_closed(norm(dr) / half_box[origin])?
                    } else {
                        Some(i.abs_diff(j) - 1)
                    };
                    for &(h, _) in &active {
                        let value = dot(da[i * k + h], db[j * k + h]);
                        full[h] += value;
                        if let Some(bin) = bin {
                            counts[[h, bin]] += 1.;
                            sums[[h, bin]] += value;
                        }
                    }
                }
            }
        }
        let mut correlation = Array2::zeros((k, n_bins));
        let mut cumulative = Array2::zeros((k, n_bins));
        let mut tail = Array2::zeros((k, n_bins));
        let mut tail_pairs = Array2::zeros((k, n_bins));
        let mut tail_mean = Array2::zeros((k, n_bins));
        let partners = if chain_length == 0 {
            m - usize::from(self_query)
        } else {
            chain_length - 1
        };
        for h in 0..k {
            let mut remaining = n as F * partners as F * origins[h];
            full[h] /= origins[h];
            let mut total = 0.;
            for j in 0..n_bins {
                let cell = [h, j];
                if counts[cell] > 0. {
                    correlation[cell] = sums[cell] / counts[cell];
                }
                total += sums[cell];
                cumulative[cell] = total / origins[h];
                tail[cell] = full[h] - cumulative[cell];
                remaining -= counts[cell];
                tail_pairs[cell] = remaining / origins[h];
                if remaining > 0. {
                    tail_mean[cell] = tail[cell] / tail_pairs[cell];
                }
            }
        }
        Ok(DisplacementShellsResult {
            edges,
            half_box,
            counts,
            correlation,
            cumulative,
            tail,
            tail_pairs,
            tail_mean,
            full,
            origins,
        })
    }
}

crate::compute::spec::compute_spec! {
    DisplacementShells as "DisplacementShells";
    params |s| {n_bins: Int; stride: Int; self_query: Bool; chain_length: Int; }
    inputs {a: Trajectory; b: Trajectory; initial_a: Trajectory; initial_b: Trajectory; boxes: Boxes; lags: Indices; }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn signed_ordered_pairs_and_tail() {
        let a = array![[[0., 0., 0.], [3., 0., 0.]], [[1., 0., 0.], [1., 0., 0.]]];
        let cells =
            vec![
                crate::core::SimBox::new(crate::core::Cell::Lengths([10.; 3]), [0.; 3], [true; 3])
                    .unwrap();
                2
            ];
        let data = DisplacementShellsInput {
            a: a.view(),
            b: a.view(),
            initial_a: a.view(),
            initial_b: a.view(),
            boxes: &cells,
            lags: &[1],
        };
        let r = DisplacementShells::new(2, 1, true, 0)
            .unwrap()
            .compute(data)
            .unwrap();
        assert_eq!(r.full, array![-4.]);
        assert_eq!(r.cumulative, array![[0., -4.]]);
        assert_eq!(r.tail, array![[-4., 0.]]);
        assert_eq!(r.tail_pairs, array![[2., 0.]]);
        assert_eq!(r.tail_mean, array![[-2., 0.]]);
        assert_eq!(r.uniform_tail(array![-2.].view()).unwrap(), r.tail);
        assert!(r.uniform_tail(array![1., 2.].view()).is_err());
        let c = DisplacementShells::new(1, 1, true, 2)
            .unwrap()
            .compute(data)
            .unwrap();
        assert_eq!(c.correlation, array![[-2.]]);
    }
}
