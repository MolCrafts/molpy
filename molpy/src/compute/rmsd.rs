//! Trajectory RMSD after a common fit.
use molrs::compute::{Compute, Rmsd, RmsdInput, RmsdResult};
use pyo3::prelude::*;

use super::error::Result;
use super::output::py_result;
use super::spec::described;
use crate::array::{ArrayArg1, ArrayArg2, ArrayArg3};

py_result! {
    /// Per-frame fitted RMSD and frame-by-group reporting RMSDs.
    PyRmsdResult(RmsdResult) as "RmsdResult" {fitted, groups}
}

/// Fit each frame once and measure ordered reporting groups.
#[pyclass(module = "molpy.compute", name = "Rmsd", frozen)]
struct PyRmsd {
    inner: Rmsd,
}

#[pymethods]
impl PyRmsd {
    #[new]
    fn new() -> Self {
        Self { inner: Rmsd::new() }
    }

    /// Measure RMSDs without modifying the input coordinates.
    ///
    /// Args:
    ///     positions: Whole, consistently imaged coordinates (T, N, 3).
    ///     reference: Corresponding reference coordinates (N, 3).
    ///     fit: Ordered atom indices defining a unique fit.
    ///     groups: Nonempty reporting index lists. Overlap is allowed.
    ///     weights: Optional nonnegative weights in fit order.
    ///     group_weights: Optional nonnegative weights in flattened group order.
    ///
    /// Returns:
    ///     RmsdResult with fitted (T,) and groups (T, G) in input length units.
    ///
    /// Raises:
    ///     ValueError: Invalid data or an undetermined rotation.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (*, positions, reference, fit, groups, weights=None, group_weights=None))]
    fn compute(
        &self,
        py: Python<'_>,
        positions: ArrayArg3<'_, f64>,
        reference: ArrayArg2<'_, f64>,
        fit: Vec<usize>,
        groups: Vec<Vec<usize>>,
        weights: Option<ArrayArg1<'_, f64>>,
        group_weights: Option<ArrayArg1<'_, f64>>,
    ) -> Result<PyRmsdResult> {
        let input = RmsdInput {
            positions: positions.as_array(),
            reference: reference.as_array(),
            fit: &fit,
            groups: &groups,
            weights: weights.as_ref().map(|w| w.as_array()),
            group_weights: group_weights.as_ref().map(|w| w.as_array()),
        };
        Ok(py.detach(|| self.inner.compute(input))?.into())
    }
}

described!(PyRmsd, Rmsd);

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyRmsd>()?;
    m.add_class::<PyRmsdResult>()
}
