//! Streaming Cartesian fluctuations.

use molrs::compute::{Accumulate, Rmsf, RmsfAccumulator, RmsfFrame, RmsfResult, Stream};
use numpy::{IntoPyArray, PyArray1};
use pyo3::prelude::*;

use super::error::Result;
use super::output::py_result;
use super::spec::described;
use crate::array::{ArrayArg1, ArrayArg2};

/// Population RMSF about each selected atom's time mean.
#[pyclass(module = "molpy.compute", name = "Rmsf", frozen)]
pub(crate) struct PyRmsf {
    inner: Rmsf,
}

#[pymethods]
impl PyRmsf {
    #[new]
    fn new() -> Self {
        Self { inner: Rmsf }
    }

    /// Start an independent trajectory.
    fn accumulator(&self) -> PyRmsfAccumulator {
        PyRmsfAccumulator {
            inner: self.inner.accumulator(),
        }
    }
}

described!(PyRmsf, Rmsf);

/// Running moments for one selection in fixed row order.
#[pyclass(module = "molpy.compute", name = "RmsfAccumulator")]
pub(crate) struct PyRmsfAccumulator {
    inner: RmsfAccumulator,
}

#[pymethods]
impl PyRmsfAccumulator {
    /// Add one frame without periodic correction.
    ///
    /// Args:
    ///     positions: Selected float64 coordinates of shape (N, 3).
    ///     reference: Matching rows for a rigid fit of every frame. Supply
    ///         only on the first push. Omit for prealigned coordinates.
    #[pyo3(signature = (*, positions, reference=None))]
    fn push(
        &mut self,
        positions: ArrayArg2<'_, f64>,
        reference: Option<ArrayArg2<'_, f64>>,
    ) -> Result<()> {
        self.inner.push(RmsfFrame {
            positions: positions.as_array(),
            reference: reference.as_ref().map(|r| r.as_array()),
        })?;
        Ok(())
    }

    /// Read the current fluctuations without consuming the stream.
    fn finish(&self) -> Result<PyRmsfResult> {
        Ok(self.inner.finish()?.into())
    }
}

py_result! {
    /// Per-atom RMSF in input length units and number of accepted frames.
    PyRmsfResult(RmsfResult) as "RmsfResult" { rmsf, n_frames }
}

#[pymethods]
impl PyRmsfResult {
    /// Return the root mass-weighted mean variance, or -1 for zero mass.
    ///
    /// Args:
    ///     residue_indices: Zero-based topology indices in selected row order.
    ///     masses: Nonnegative float64 masses in the same order.
    ///     n_residues: Total topology size including omitted residues.
    #[pyo3(signature = (*, residue_indices, masses, n_residues))]
    fn residues<'py>(
        &self,
        py: Python<'py>,
        residue_indices: Vec<usize>,
        masses: ArrayArg1<'_, f64>,
        n_residues: usize,
    ) -> Result<Bound<'py, PyArray1<f64>>> {
        Ok(self
            .inner
            .residues(&residue_indices, masses.as_array(), n_residues)?
            .into_pyarray(py))
    }
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyRmsf>()?;
    m.add_class::<PyRmsfAccumulator>()?;
    m.add_class::<PyRmsfResult>()
}
