//! Principal component analysis of a feature matrix.

use molrs::op::F;
use ndarray::{Array1, Array2, ArrayView1};

use crate::compute::{Compute, ComputeError, FeatureMatrix};
use crate::op::linalg::eigh_sym_leading;

/// Principal component analysis: the projection of every sample onto the
/// `n_components` leading principal axes of the centered, optionally standardized features.
///
/// Configuration: the number of components. Data: any [`FeatureMatrix`] — an
/// `Array2`, or a descriptor result such as
/// [`SteinhardtResult`](crate::compute::SteinhardtResult) or
/// [`LocalDescriptorsResult`](crate::compute::LocalDescriptorsResult) — one
/// row per sample. The result is itself a [`FeatureMatrix`], so it feeds
/// [`Kmeans`](crate::compute::Kmeans) directly.
///
/// # Algorithm
///
/// 1. Center each column. By default also divide by its sample standard
///    deviation. Use [`Pca::with_standardize`] with `false` for Cartesian
///    coordinates, where stationary columns are valid.
/// 2. Compute the sample covariance `C = Zᵀ Z / (n_rows − 1)` of these rows.
/// 3. Symmetric eigendecomposition of `C` (the crate's one cyclic-Jacobi
///    solver); the `n_components` largest eigenpairs are the axes and their
///    explained variances. The eigenvalues are reported as computed, never
///    clamped. Each axis's sign is fixed so its largest-magnitude loading is
///    positive, so the projection does not depend on the solver's sign
///    choice.
/// 4. Project each row of Z onto the axes.
#[derive(Debug, Clone, Copy)]
pub struct Pca {
    n_components: usize,
    standardize: bool,
}

/// The data a [`Pca`] decomposes.
#[derive(Clone, Copy)]
pub struct PcaInput<'a> {
    /// The samples, one row each.
    pub features: &'a (dyn FeatureMatrix + Sync),
}

/// A PCA projection.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct PcaResult {
    /// The scores, `n_rows × n_components`.
    pub coords: Array2<F>,
    /// Explained variance of each component, descending.
    pub variance: Array1<F>,
    /// Trace of the full sample covariance before component selection.
    pub total_variance: F,
    /// Principal axes as columns, `n_features × n_components`.
    pub axes: Array2<F>,
    /// Training means, one per input feature.
    pub mean: Array1<F>,
    /// Sample standard deviations, or ones for covariance PCA.
    pub scale: Array1<F>,
}

impl PcaInput<'_> {
    fn matrix(self) -> Result<Array2<F>, ComputeError> {
        let mut x = Array2::zeros((self.features.n_rows(), self.features.n_cols()));
        if x.nrows() == 0 {
            return Err(ComputeError::EmptyInput);
        }
        for (i, mut row) in x.rows_mut().into_iter().enumerate() {
            row.assign(&self.features.row(i));
        }
        if let Some(index) = x.iter().position(|v| !v.is_finite()) {
            return Err(ComputeError::NonFinite {
                where_: "Pca features",
                index,
            });
        }
        Ok(x)
    }
}

impl PcaResult {
    /// Project new rows in training feature order without refitting.
    ///
    /// # Errors
    /// Refuses empty input, a different feature count or nonfinite values.
    pub fn transform(&self, input: PcaInput<'_>) -> Result<Array2<F>, ComputeError> {
        let width = input.features.n_cols();
        if width != self.mean.len() {
            return Err(ComputeError::OutOfRange {
                field: "Pca::n_cols",
                value: format!("{width} features, expected {}", self.mean.len()),
            });
        }
        let mut z = input.matrix()?;
        z -= &self.mean;
        z /= &self.scale;
        Ok(z.dot(&self.axes))
    }
}

impl FeatureMatrix for PcaResult {
    fn n_rows(&self) -> usize {
        self.coords.nrows()
    }

    fn n_cols(&self) -> usize {
        self.coords.ncols()
    }

    fn row(&self, row: usize) -> ArrayView1<'_, F> {
        self.coords.row(row)
    }
}

/// Below this sample standard deviation a column is treated as constant.
const STD_FLOOR: F = 1e-12;

impl Pca {
    /// Standardize features by default.
    pub const DEFAULT_STANDARDIZE: bool = true;

    /// Keep the `n_components` leading components.
    ///
    /// # Errors
    /// [`ComputeError::OutOfRange`] for 0.
    pub fn new(n_components: usize) -> Result<Self, ComputeError> {
        if n_components == 0 {
            return Err(ComputeError::OutOfRange {
                field: "Pca::n_components",
                value: "0".into(),
            });
        }
        Ok(Self {
            n_components,
            standardize: Self::DEFAULT_STANDARDIZE,
        })
    }

    /// The number of components kept.
    pub fn n_components(&self) -> usize {
        self.n_components
    }

    /// Divide centered features by their sample standard deviations when enabled.
    pub fn with_standardize(mut self, standardize: bool) -> Self {
        self.standardize = standardize;
        self
    }
}

impl Compute for Pca {
    type Input<'a> = PcaInput<'a>;
    type Output = PcaResult;

    /// # Errors
    /// [`ComputeError::EmptyInput`] for no rows; [`ComputeError::OutOfRange`]
    /// for fewer than two rows, fewer columns than components, or in standardized
    /// mode fewer than three rows or a constant column; [`ComputeError::NonFinite`] for a non-finite
    /// feature.
    fn compute(&self, input: PcaInput<'_>) -> Result<PcaResult, ComputeError> {
        let features = input.features;
        let (n_rows, n_cols) = (features.n_rows(), features.n_cols());
        if n_rows == 0 {
            return Err(ComputeError::EmptyInput);
        }
        let minimum = if self.standardize { 3 } else { 2 };
        if n_rows < minimum {
            return Err(ComputeError::OutOfRange {
                field: "Pca::n_rows",
                value: format!("{n_rows} (at least {minimum} samples)"),
            });
        }
        if n_cols < self.n_components {
            return Err(ComputeError::OutOfRange {
                field: "Pca::n_cols",
                value: format!("{n_cols} features for {} components", self.n_components),
            });
        }
        let mut z = input.matrix()?;
        // Sum offsets so even a non-binary constant centers to exactly zero.
        let origin = z.row(0);
        let mut mean = Array1::<F>::zeros(n_cols);
        for row in z.rows() {
            ndarray::Zip::from(&mut mean)
                .and(row)
                .and(origin)
                .for_each(|sum, &x, &x0| *sum += x - x0);
        }
        mean /= n_rows as F;
        mean += &origin;
        z -= &mean;

        let n_minus_1 = (n_rows - 1) as F;
        let mut scale = Array1::ones(n_cols);
        if self.standardize {
            for (j, column) in z.columns().into_iter().enumerate() {
                let std = (column.dot(&column) / n_minus_1).sqrt();
                if std < STD_FLOOR {
                    return Err(ComputeError::OutOfRange {
                        field: "Pca::column_std",
                        value: format!("column {j} stddev {std:e} below floor {STD_FLOOR:e}"),
                    });
                }
                scale[j] = std;
            }
            z /= &scale;
        }

        let cov = z.t().dot(&z) / n_minus_1;
        let total_variance = cov.diag().sum();
        let k = self.n_components;
        let (values, vectors) =
            eigh_sym_leading(cov.as_slice().expect("contiguous Gram matrix"), n_cols, k);
        let mut axes = Array2::from_shape_vec((n_cols, k), vectors).expect("n_cols × k axes");
        for mut axis in axes.columns_mut() {
            let largest = axis
                .iter()
                .copied()
                .fold(0.0, |m: F, v| if v.abs() > m.abs() { v } else { m });
            if largest < 0.0 {
                axis.mapv_inplace(|v| -v);
            }
        }

        Ok(PcaResult {
            coords: z.dot(&axes),
            axes,
            mean,
            scale,
            total_variance,
            variance: Array1::from_vec(values),
        })
    }
}

crate::compute::spec::compute_spec! {
    Pca as "Pca";
    params |s| {
        n_components: Int;
        standardize: Bool = Pca::DEFAULT_STANDARDIZE => s.standardize;
    }
    inputs {
        features: FeatureMatrix;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::op::standard_normal;
    use ndarray::array;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    fn three_blobs_rows(n_per_cluster: usize, seed: u64) -> Array2<F> {
        let centers = [(0.0, 0.0), (10.0, 0.0), (5.0, 10.0)];
        let sigma: F = 0.5;
        let mut rng = StdRng::seed_from_u64(seed);
        let mut rows = Vec::with_capacity(6 * n_per_cluster);
        for (cx, cy) in centers.iter().copied() {
            for _ in 0..n_per_cluster {
                rows.push(cx + sigma * standard_normal(&mut rng));
                rows.push(cy + sigma * standard_normal(&mut rng));
            }
        }
        Array2::from_shape_vec((3 * n_per_cluster, 2), rows).unwrap()
    }

    fn pca(n_components: usize, rows: &Array2<F>) -> Result<PcaResult, ComputeError> {
        Pca::new(n_components)?.compute(PcaInput { features: rows })
    }

    #[test]
    fn fit_transform_on_three_blobs() {
        let rows = three_blobs_rows(20, 42);
        let result = pca(2, &rows).unwrap();
        assert_eq!(result.coords.dim(), (rows.nrows(), 2));
        assert!(result.variance[0] > 0.0);
        assert!(result.variance[1] > 0.0);
        assert!(result.variance[0] >= result.variance[1]);
    }

    #[test]
    fn err_on_too_few_rows() {
        let rows = array![[1.0, 2.0], [3.0, 4.0]];
        let err = pca(2, &rows).unwrap_err();
        assert!(matches!(err, ComputeError::OutOfRange { .. }));
    }

    #[test]
    fn err_on_too_few_cols() {
        let rows = Array2::<F>::ones((5, 1));
        let err = pca(2, &rows).unwrap_err();
        assert!(matches!(err, ComputeError::OutOfRange { .. }));
    }

    #[test]
    fn err_on_nan_input() {
        let mut rows = Array2::<F>::zeros((5, 4));
        rows[[1, 2]] = F::NAN;
        let err = pca(2, &rows).unwrap_err();
        assert!(matches!(err, ComputeError::NonFinite { .. }));
    }

    #[test]
    fn err_on_zero_variance_column() {
        // column 1 constant across 5 rows
        let rows = Array2::from_shape_fn((5, 2), |(i, j)| if j == 0 { i as F } else { 1.0 });
        let err = pca(2, &rows).unwrap_err();
        assert!(matches!(err, ComputeError::OutOfRange { .. }));
    }

    #[test]
    fn variance_sum_tracks_trace() {
        let rows = three_blobs_rows(40, 7);
        let result = pca(2, &rows).unwrap();
        let sum = result.variance[0] + result.variance[1];
        assert!(
            (sum - 2.0).abs() < 1e-6,
            "variance sum {sum} should be ~2.0 (trace of standardized cov)"
        );
    }

    #[test]
    fn zero_components_is_out_of_range() {
        assert!(matches!(
            Pca::new(0),
            Err(ComputeError::OutOfRange {
                field: "Pca::n_components",
                ..
            })
        ));
    }

    #[test]
    fn no_rows_is_empty_input() {
        assert!(matches!(
            pca(1, &Array2::<F>::zeros((0, 2))),
            Err(ComputeError::EmptyInput)
        ));
    }

    /// Two perfectly correlated columns: the correlation matrix is
    /// `[[1, 1], [1, 1]]`, eigenvalues 2 and 0, the first axis `(1, 1)/√2`.
    /// The second eigenvalue is reported as the solver returns it (spec §5:
    /// no `max(0.0)` clamp) — zero to round-off, of either sign.
    #[test]
    fn a_rank_one_matrix_has_one_axis() {
        let rows = array![[0.0, 1.0], [1.0, 3.0], [2.0, 5.0], [3.0, 7.0]];
        let result = pca(2, &rows).unwrap();
        assert!((result.variance[0] - 2.0).abs() < 1e-12);
        assert!(result.variance[1].abs() < 1e-12);
        // Scores on axis 1 are (z₀ + z₁)/√2 = √2 z₀, z₀ ∝ (−1.5, −0.5, 0.5, 1.5).
        let std = (5.0_f64 / 3.0).sqrt();
        for (i, &x0) in [-1.5, -0.5, 0.5, 1.5].iter().enumerate() {
            let expected = std::f64::consts::SQRT_2 * x0 / std;
            assert!((result.coords[[i, 0]] - expected).abs() < 1e-12);
        }
    }

    #[test]
    fn covariance_recovers_rotated_axes_and_sample_variances() {
        let rows = array![[3., 4.], [-1., 0.], [2., 1.], [0., 3.]];
        let fit = Pca::new(2)
            .unwrap()
            .with_standardize(false)
            .compute(PcaInput { features: &rows })
            .unwrap();
        assert_eq!(fit.mean, array![1., 2.]);
        assert_eq!(fit.scale, array![1., 1.]);
        assert!((&fit.variance - array![16. / 3., 4. / 3.]).abs().sum() < 1e-12);
        let v = &fit.axes;
        assert!((v.t().dot(v) - Array2::<F>::eye(2)).abs().sum() < 1e-12);
        let cov = (v * &fit.variance).dot(&v.t());
        assert!((cov - array![[10. / 3., 2.], [2., 10. / 3.]]).abs().sum() < 1e-12);
        assert_eq!(
            fit.transform(PcaInput { features: &rows }).unwrap(),
            fit.coords
        );
    }

    #[test]
    fn a_large_variance_does_not_hide_a_weak_rotation() {
        // In units of 2a²/5 the yz covariance block is [[4, 2b], [2b, 1+b²]].
        let a = 2.0_f64.powi(-13);
        let b = 2.0_f64.powi(-20);
        let rows = array![
            [8., 0., 0.],
            [0., 2. * a, a * b],
            [0., 0., a],
            [-8., 0., 0.],
            [0., -2. * a, -a * b],
            [0., 0., -a],
        ];
        let fit = Pca::new(3)
            .unwrap()
            .with_standardize(false)
            .compute(PcaInput { features: &rows })
            .unwrap();
        let held = Array2::<F>::eye(3);
        let scores = fit.transform(PcaInput { features: &held }).unwrap();
        let angle = 0.5 * (4. * b).atan2(3. - b * b);
        assert!((scores[[2, 1]] / angle.sin() - 1.).abs() < 1e-12);
        assert!((scores[[1, 2]] / angle.sin() + 1.).abs() < 1e-12);
    }

    #[test]
    fn truncated_fit_keeps_the_full_trace() {
        let rows = array![[2., 0.], [-2., 0.], [0., 1.], [0., -1.]];
        let fit = Pca::new(1)
            .unwrap()
            .with_standardize(false)
            .compute(PcaInput { features: &rows })
            .unwrap();
        assert!((fit.total_variance - 10. / 3.).abs() < 1e-12);
        assert!((fit.variance[0] / fit.total_variance - 0.8).abs() < 1e-12);
    }

    #[test]
    fn stationary_coordinates_and_two_frames_keep_the_null_space() {
        let pca = Pca::new(2).unwrap().with_standardize(false);
        let rows = array![[1., 7.], [5., 7.]];
        let fit = pca.compute(PcaInput { features: &rows }).unwrap();
        assert_eq!(fit.variance, array![8., 0.]);
        assert_eq!(fit.coords, array![[-2., 0.], [2., 0.]]);
        let held = array![[8., 9.]];
        assert_eq!(
            fit.transform(PcaInput { features: &held }).unwrap(),
            array![[5., 2.]]
        );
        assert!(pca.compute(PcaInput { features: &held }).is_err());
        for bad in [array![[1.]], array![[1., F::NAN]]] {
            assert!(fit.transform(PcaInput { features: &bad }).is_err());
        }
        let still = Array2::from_elem((3, 2), 0.1);
        let fixed = pca.compute(PcaInput { features: &still }).unwrap();
        assert_eq!(fixed.total_variance, 0.);
        assert_eq!(fixed.variance, array![0., 0.]);
        assert_eq!(fixed.coords, Array2::<F>::zeros((3, 2)));
        assert_eq!(fixed.axes, Array2::<F>::eye(2));
    }

    #[test]
    fn repeated_variances_preserve_the_plane() {
        let rows = array![[1., 0., 0.], [-1., 0., 0.], [0., 1., 0.], [0., -1., 0.]];
        let fit = Pca::new(2)
            .unwrap()
            .with_standardize(false)
            .compute(PcaInput { features: &rows })
            .unwrap();
        assert_eq!(fit.variance, array![2. / 3., 2. / 3.]);
        assert_eq!(
            fit.axes.dot(&fit.axes.t()),
            Array2::from_diag(&array![1., 1., 0.])
        );
    }

    #[test]
    fn standardized_transform_uses_training_deviations() {
        let fit = pca(1, &array![[0., 1.], [1., 3.], [2., 5.]]).unwrap();
        assert_eq!(fit.scale, array![1., 2.]);
        assert_eq!(fit.total_variance, 2.);
        let held = array![[3., 7.]];
        let scores = fit.transform(PcaInput { features: &held }).unwrap();
        assert!((scores[[0, 0]] - 2. * std::f64::consts::SQRT_2).abs() < 1e-12);
    }

    #[test]
    fn the_projection_is_a_feature_matrix() {
        let rows = three_blobs_rows(5, 1);
        let result = pca(1, &rows).unwrap();
        let f: &dyn FeatureMatrix = &result;
        assert_eq!((f.n_rows(), f.n_cols()), (15, 1));
        assert_eq!(f.row(3)[0], result.coords[[3, 0]]);
    }
}
