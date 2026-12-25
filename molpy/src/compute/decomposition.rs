//! Decomposition of a feature matrix (`molrs::compute::Pca`): `Pca` and its
//! output `PcaResult`, itself a feature matrix.

use molrs::compute::{Compute, Pca, PcaInput, PcaResult};
use numpy::{IntoPyArray, PyArray2};
use pyo3::prelude::*;

use super::args;
use super::error::Result;
use super::output::py_result;
use super::spec::described;

py_result! {
    /// Fitted PCA with training scores (coords), per-component and total variance, axes, mean and scale.
    PyPcaResult(PcaResult) as "PcaResult" { coords, variance, total_variance, axes, mean, scale }
}

#[pymethods]
impl PyPcaResult {
    /// Project new rows using the fitted mean, scale and axes.
    ///
    /// Args:
    ///     features: Feature matrix with the training columns in the same order.
    ///
    /// Returns:
    ///     One row of component scores per sample.
    #[pyo3(signature = (*, features))]
    fn transform<'py>(
        &self,
        py: Python<'py>,
        features: &Bound<'py, PyAny>,
    ) -> Result<Bound<'py, PyArray2<f64>>> {
        let features = args::FeatureArg::extract(features)?;
        let input = PcaInput {
            features: features.features(),
        };
        Ok(py.detach(|| self.inner.transform(input))?.into_pyarray(py))
    }
}

/// Principal component analysis of the rows of a feature matrix.
///
/// Args:
///     n_components: Number of principal axes to keep.
///     standardize: Divide centered columns by their sample deviations.
///         Defaults to True. Set to False for Cartesian covariance PCA.
#[pyclass(module = "molpy.compute", name = "Pca", frozen)]
pub(crate) struct PyPca {
    inner: Pca,
}

#[pymethods]
impl PyPca {
    #[new]
    #[pyo3(signature = (n_components, *, standardize=None))]
    fn new(n_components: usize, standardize: Option<bool>) -> Result<Self> {
        let mut inner = Pca::new(n_components)?;
        if let Some(standardize) = standardize {
            inner = inner.with_standardize(standardize);
        }
        Ok(Self { inner })
    }

    #[pyo3(signature = (*, features))]
    fn compute<'py>(&self, py: Python<'py>, features: &Bound<'py, PyAny>) -> Result<PyPcaResult> {
        let features = args::FeatureArg::extract(features)?;
        let out = {
            let input = PcaInput {
                features: features.features(),
            };
            py.detach(|| self.inner.compute(input))
        }?;
        Ok(out.into())
    }
}

described!(PyPca, Pca);

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyPcaResult>()?;
    m.add_class::<PyPca>()?;
    Ok(())
}
