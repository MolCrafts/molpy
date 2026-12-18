//! Python binding for grouping equivalent atom rows.

use molrs::core::AtomPartition;
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::prelude::*;

use super::integers;
use crate::array::ArrayArg1;
use crate::error::molrs_error_to_pyerr;

fn rows<'py>(py: Python<'py>, values: &[usize]) -> Bound<'py, PyArray1<i64>> {
    values
        .iter()
        .map(|&i| i as i64)
        .collect::<Vec<_>>()
        .into_pyarray(py)
}

/// Atom classes indexed in ascending label order.
///
/// Args:
///     labels: One nonnegative integer label per atom. Repeated and sparse
///         labels are allowed. The input order defines the atom rows.
///
/// Raises:
///     ValueError: A class label is negative.
///     TypeError: A class label is a boolean or is not an integer.
#[pyclass(
    module = "molpy.core",
    name = "AtomPartition",
    frozen,
    skip_from_py_object
)]
pub struct PyAtomPartition {
    inner: AtomPartition,
}

#[pymethods]
impl PyAtomPartition {
    #[new]
    fn new(labels: &Bound<'_, PyAny>) -> PyResult<Self> {
        let input = integers(labels, "atom class labels")?;
        Ok(Self {
            inner: AtomPartition::new(&input).map_err(molrs_error_to_pyerr)?,
        })
    }

    /// Number of input rows.
    #[getter]
    fn n_atoms(&self) -> usize {
        self.inner.n_atoms()
    }

    /// Number of distinct class labels.
    #[getter]
    fn n_classes(&self) -> usize {
        self.inner.n_classes()
    }

    /// Distinct labels in ascending order.
    #[getter]
    fn labels<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        self.inner.labels().to_vec().into_pyarray(py)
    }

    /// Zero-based class index of each input row.
    #[getter]
    fn indices<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        rows(py, self.inner.indices())
    }

    /// First input row of each class.
    #[getter]
    fn first_rows<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        rows(py, self.inner.first_rows())
    }

    /// Number of atoms in each class.
    #[getter]
    fn counts<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        rows(py, self.inner.counts())
    }

    /// Return a dense (n_atoms, n_classes) matrix of class indicators.
    fn membership_matrix<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.inner.membership_matrix().into_pyarray(py)
    }

    /// Return a symmetric (n_atoms, n_atoms) matrix for within-class averaging.
    /// Use means and indices for a scalar per atom to avoid quadratic storage.
    fn averaging_matrix<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.inner.averaging_matrix().into_pyarray(py)
    }

    /// Average a scalar property over the atoms of each class.
    ///
    /// Args:
    ///     values: One finite float64 value per input row.
    ///
    /// Returns:
    ///     One mean per class in ascending label order.
    ///
    /// Raises:
    ///     ValueError: The length differs from the atom count or a sum is nonfinite.
    fn means<'py>(
        &self,
        py: Python<'py>,
        values: ArrayArg1<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let values = values.as_array();
        let result = match values.as_slice() {
            Some(slice) => self.inner.means(slice),
            None => self.inner.means(&values.to_vec()),
        };
        Ok(result.map_err(molrs_error_to_pyerr)?.into_pyarray(py))
    }
}
