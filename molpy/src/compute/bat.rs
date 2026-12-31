//! Bond-angle-torsion coordinates.
use molrs::compute::{
    Bat, BatCartesian, BatCartesianInput, BatCartesianResult, BatInput, BatOrder, BatOrderInput,
    BatOrderResult, BatResult, Compute,
};
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::prelude::*;

use super::args;
use super::error::Result;
use super::output::py_result;
use super::spec::described;
use crate::array::{ArrayArg1, ArrayArg2, ArrayArg3};
use crate::core::simbox::PyBox;

/// Reusable topology with root indices, placement quadruplets and primary indices.
#[pyclass(module = "molpy.compute", name = "BatOrderResult", frozen)]
struct PyBatOrderResult {
    inner: BatOrderResult,
}

#[pymethods]
impl PyBatOrderResult {
    #[getter]
    fn root<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<usize>> {
        PyArray1::from_slice(py, &self.inner.root())
    }
    #[getter]
    fn placements<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<usize>> {
        ndarray::Array2::from(self.inner.placements().to_vec()).into_pyarray(py)
    }
    #[getter]
    fn primary<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<usize>> {
        PyArray1::from_slice(py, self.inner.primary())
    }
}

py_result! {
    /// BAT coordinates, one row per frame.
    PyBatResult(BatResult) as "BatResult" {coordinates}
}
py_result! {
    /// Whole Cartesian frames in the original atom order.
    PyBatCartesianResult(BatCartesianResult) as "BatCartesianResult" {positions}
}

/// Select a root and order the atoms of one molecule for BAT.
#[pyclass(module = "molpy.compute", name = "BatOrder", frozen)]
struct PyBatOrder {
    inner: BatOrder,
}

#[pymethods]
impl PyBatOrder {
    #[new]
    fn new() -> Self {
        Self { inner: BatOrder }
    }

    /// Determine the placement order.
    ///
    /// Args:
    ///     bonds: Pairs of zero-based atom rows.
    ///     masses: One mass per atom in molecular index order.
    ///     initial_atom: Terminal row, defaulting to the heaviest terminal
    ///         with ties resolved by highest row.
    ///
    /// Returns:
    ///     BatOrderResult shared by both transforms.
    #[pyo3(signature=(*, bonds, masses, initial_atom=None))]
    fn compute(
        &self,
        bonds: Vec<[usize; 2]>,
        masses: ArrayArg1<'_, f64>,
        initial_atom: Option<usize>,
    ) -> Result<PyBatOrderResult> {
        Ok(PyBatOrderResult {
            inner: self.inner.compute(BatOrderInput {
                bonds: &bonds,
                masses: masses.as_array(),
                initial_atom,
            })?,
        })
    }
}
described!(PyBatOrder, BatOrder);

/// Convert Cartesian frames to bond-angle-torsion coordinates.
#[pyclass(module = "molpy.compute", name = "Bat", frozen)]
struct PyBat {
    inner: Bat,
}

#[pymethods]
impl PyBat {
    #[new]
    fn new() -> Self {
        Self { inner: Bat }
    }

    /// Encode each frame independently.
    ///
    /// Args:
    ///     order: BatOrderResult for this molecule.
    ///     positions: (T, N, 3) atom coordinates in Å.
    ///     boxes: Optional periodic cell per frame.
    ///
    /// Returns:
    ///     BatResult with (T, 3N) coordinates in Å and radians.
    #[pyo3(signature=(*, order, positions, boxes=None))]
    fn compute(
        &self,
        py: Python<'_>,
        order: &PyBatOrderResult,
        positions: ArrayArg3<'_, f64>,
        boxes: Option<Vec<PyRef<'_, PyBox>>>,
    ) -> Result<PyBatResult> {
        let boxes = boxes.as_deref().map(args::boxes);
        let input = BatInput {
            order: &order.inner,
            positions: positions.as_array(),
            boxes: boxes.as_deref(),
        };
        Ok(py.detach(|| self.inner.compute(input))?.into())
    }
}
described!(PyBat, Bat);

/// Reconstruct Cartesian frames from BAT coordinates.
#[pyclass(module = "molpy.compute", name = "BatCartesian", frozen)]
struct PyBatCartesian {
    inner: BatCartesian,
}

#[pymethods]
impl PyBatCartesian {
    #[new]
    fn new() -> Self {
        Self {
            inner: BatCartesian,
        }
    }

    /// Decode BAT rows without modifying them.
    ///
    /// Args:
    ///     order: BatOrderResult used to encode the molecule.
    ///     coordinates: (T, 3N) BAT array in Å and radians.
    ///
    /// Returns:
    ///     BatCartesianResult with (T, N, 3) whole positions in Å.
    #[pyo3(signature=(*, order, coordinates))]
    fn compute(
        &self,
        py: Python<'_>,
        order: &PyBatOrderResult,
        coordinates: ArrayArg2<'_, f64>,
    ) -> Result<PyBatCartesianResult> {
        let input = BatCartesianInput {
            order: &order.inner,
            coordinates: coordinates.as_array(),
        };
        Ok(py.detach(|| self.inner.compute(input))?.into())
    }
}
described!(PyBatCartesian, BatCartesian);

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyBatOrder>()?;
    m.add_class::<PyBatOrderResult>()?;
    m.add_class::<PyBat>()?;
    m.add_class::<PyBatResult>()?;
    m.add_class::<PyBatCartesian>()?;
    m.add_class::<PyBatCartesianResult>()
}
