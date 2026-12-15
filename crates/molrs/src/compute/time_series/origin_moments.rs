//! Lagged vector moments grouped by the label at each time origin.
use crate::compute::{Compute, ComputeError};
use crate::op::F;
use ndarray::Array2;
/// Lagged vector moments grouped by the label at each time origin.
/// Reuses the two linear kernels of [`crate::compute::Correlator`].
/// Each lag has its own eligible origins. The endpoint label is unrestricted.
/// Results are (lag, group). Inspect counts before using empty bins.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OriginMoments {
    n_groups: usize,
    stride: usize,
}

/// Borrowed data for [`OriginMoments`].
#[derive(Clone, Copy)]
pub struct OriginMomentsInput<'a> {
    /// Frames × items × components, unwrapped for displacements.
    pub vectors: ndarray::ArrayView3<'a, F>,
    /// Frame-by-item integer labels starting at zero.
    pub groups: ndarray::ArrayView2<'a, F>,
    /// Requested lags in frames.
    pub lags: &'a [usize],
}

/// Measurements from [`OriginMoments`].
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct OriginMomentsResult {
    /// Number of item origins per lag and group. Zero marks an empty bin.
    pub counts: ndarray::Array2<F>,
    /// Mean vector dot product.
    pub product: ndarray::Array2<F>,
    /// Dot sum divided by the origin squared norm sum, zero for zero norm.
    pub normalized: ndarray::Array2<F>,
    /// Mean squared vector change.
    pub msd: ndarray::Array2<F>,
    /// Mean fourth power of the change in norm.
    pub fourth: ndarray::Array2<F>,
    /// Non-Gaussian parameter, zero for zero MSD.
    pub alpha2: ndarray::Array2<F>,
}

impl OriginMoments {
    /// Configure lagged vector moments grouped by the label at each time origin.
    pub fn new(n_groups: usize, stride: usize) -> Result<Self, ComputeError> {
        if n_groups == 0 || stride == 0 {
            return Err(ComputeError::OutOfRange {
                field: "groups or stride",
                value: format!("{n_groups}, {stride}"),
            });
        }

        Ok(Self { n_groups, stride })
    }
}
impl Compute for OriginMoments {
    type Input<'a> = OriginMomentsInput<'a>;
    type Output = OriginMomentsResult;
    fn compute(&self, input: OriginMomentsInput<'_>) -> Result<Self::Output, ComputeError> {
        let OriginMomentsInput {
            vectors,
            groups,
            lags,
        } = input;
        let Self { n_groups, stride } = *self;

        use super::LagKernel;
        use super::correlator::linear_term;
        let (frames, n, d) = vectors.dim();
        if vectors.is_empty()
            || groups.dim() != (frames, n)
            || lags.is_empty()
            || lags.iter().any(|&v| v >= frames)
        {
            return Err(ComputeError::BadShape {
                expected: "labels matching a nonempty series and available lags".into(),
                got: format!("{:?}, {:?}", vectors.dim(), groups.dim()),
            });
        }
        if let Some(index) = vectors.iter().position(|v| !v.is_finite()) {
            return Err(ComputeError::NonFinite {
                where_: "vectors",
                index,
            });
        }
        if let Some(v) = groups
            .iter()
            .find(|&&x| x.fract() != 0. || x < 0. || x >= n_groups as F)
        {
            return Err(ComputeError::OutOfRange {
                field: "group",
                value: v.to_string(),
            });
        }
        let shape = (lags.len(), n_groups);
        let mut counts = Array2::<F>::zeros(shape);
        let mut norm = Array2::<F>::zeros(shape);
        let mut product = Array2::<F>::zeros(shape);
        let mut msd = Array2::<F>::zeros(shape);
        let mut fourth = Array2::<F>::zeros(shape);
        for (k, &lag) in lags.iter().enumerate() {
            for t in (0..frames - lag).step_by(stride) {
                for i in 0..n {
                    let cell = [k, groups[[t, i]] as usize];
                    let mut r2 = 0.;
                    for j in 0..d {
                        let x = [vectors[[t, i, j]], vectors[[t + lag, i, j]]];
                        product[cell] += linear_term(LagKernel::Product, x, x);
                        norm[cell] += x[0] * x[0];
                        r2 += linear_term(LagKernel::SquaredDisplacement, x, x);
                    }
                    counts[cell] += 1.;
                    msd[cell] += r2;
                    fourth[cell] += r2 * r2;
                }
            }
        }
        let mut normalized = Array2::zeros(shape);
        let mut alpha2 = Array2::zeros(shape);
        for (cell, &count) in counts.indexed_iter() {
            if count > 0. {
                if norm[cell] > 0. {
                    normalized[cell] = product[cell] / norm[cell];
                }
                product[cell] /= count;
                msd[cell] /= count;
                fourth[cell] /= count;
                if msd[cell] > 0. {
                    alpha2[cell] = d as F / (d as F + 2.) * fourth[cell] / msd[cell].powi(2) - 1.;
                }
            }
        }
        Ok(OriginMomentsResult {
            counts,
            product,
            normalized,
            msd,
            fourth,
            alpha2,
        })
    }
}

crate::compute::spec::compute_spec! {
    OriginMoments as "OriginMoments";
    params |s| {n_groups: Int; stride: Int; }
    inputs {vectors: Trajectory; groups: Series; lags: Indices; }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn label_is_read_at_origin() {
        let x = array![[[1.]], [[3.]], [[4.]]];
        let g = array![[1.], [0.], [1.]];
        let out = OriginMoments::new(2, 1)
            .unwrap()
            .compute(OriginMomentsInput {
                vectors: x.view(),
                groups: g.view(),
                lags: &[1],
            })
            .unwrap();
        assert_eq!(out.msd, array![[1., 4.]]);
        assert_eq!(out.product, array![[12., 3.]]);
        assert!((out.alpha2[[0, 0]] + 2. / 3.).abs() < 1e-12);
    }
}
