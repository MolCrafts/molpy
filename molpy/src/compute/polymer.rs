//! Ordered backbone tangent correlations.

use molrs::compute::{
    Accumulate, PersistenceLength, PersistenceLengthAccumulator, PersistenceLengthFrame,
    PersistenceLengthResult, Stream,
};
use numpy::{IntoPyArray, PyArray1};
use pyo3::prelude::*;

use super::error::Result;
use super::output::py_result;
use super::spec::described;
use crate::array::ArrayArg2;

py_result! {
    /// Mean tangent correlation, origin counts, first-frame spacing and contour distances (Å).
    PyPersistenceLengthResult(PersistenceLengthResult) as "PersistenceLengthResult" {
        correlation, counts, spacing, distances
    }
}

#[pymethods]
impl PyPersistenceLengthResult {
    /// Fit a unit-amplitude exponential to all lags with equal weights.
    ///
    /// Returns:
    ///     The persistence length in Å and the fitted values.
    ///
    /// Raises:
    ///     ValueError: No finite positive decay can be identified.
    fn fit<'py>(&self, py: Python<'py>) -> Result<(f64, Bound<'py, PyArray1<f64>>)> {
        let (length, curve) = self.inner.fit()?;
        Ok((length, curve.into_pyarray(py)))
    }
}

/// Measure tangent correlations along equal-length open polymer backbones.
#[pyclass(module = "molpy.compute", name = "PersistenceLength", frozen)]
struct PyPersistenceLength {
    inner: PersistenceLength,
}

#[pymethods]
impl PyPersistenceLength {
    #[new]
    fn new() -> Self {
        Self {
            inner: PersistenceLength,
        }
    }

    /// Start a fresh trajectory.
    fn accumulator(&self) -> PyPersistenceLengthAccumulator {
        PyPersistenceLengthAccumulator {
            inner: self.inner.accumulator(),
        }
    }
}

described!(PyPersistenceLength, PersistenceLength);

/// Running tangent correlation at each contour separation.
#[pyclass(module = "molpy.compute", name = "PersistenceLengthAccumulator")]
struct PyPersistenceLengthAccumulator {
    inner: PersistenceLengthAccumulator,
}

#[pymethods]
impl PyPersistenceLengthAccumulator {
    /// Add one frame. Supply both topology fields initially, then omit both or repeat them.
    ///
    /// Args:
    ///     positions: Whole-chain coordinates in Å with shape (N, 3).
    ///     chains: Disjoint ordered lists of at least three atom indices.
    ///     bonds: Undirected pairs of atom indices, including any side groups.
    #[pyo3(signature=(*,positions,chains=None,bonds=None))]
    fn push<'py>(
        &mut self,
        py: Python<'py>,
        positions: ArrayArg2<'py, f64>,
        chains: Option<Vec<Vec<usize>>>,
        bonds: Option<Vec<[usize; 2]>>,
    ) -> Result<()> {
        let frame = PersistenceLengthFrame {
            positions: positions.as_array(),
            chains: chains.as_deref(),
            bonds: bonds.as_deref(),
        };
        py.detach(|| self.inner.push(frame))?;
        Ok(())
    }

    /// Read the pooled correlations without consuming the accumulator.
    fn finish(&self) -> Result<PyPersistenceLengthResult> {
        Ok(self.inner.finish()?.into())
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyPersistenceLength>()?;
    m.add_class::<PyPersistenceLengthAccumulator>()?;
    m.add_class::<PyPersistenceLengthResult>()?;
    Ok(())
}
