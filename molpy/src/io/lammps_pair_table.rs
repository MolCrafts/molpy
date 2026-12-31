//! LAMMPS explicit-distance table sections.

use super::{PySink, PySource};
use crate::error::io_error_to_pyerr;
use molrs::io::lammps::{LammpsPairTable, LammpsPairTables};
use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyKeyError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

/// An explicit grid in the active engine units. Forces are -dU/dr.
#[pyclass(module = "molpy.io.lammps", name = "LammpsPairTable", frozen)]
struct PyLammpsPairTable(LammpsPairTable);

#[pymethods]
impl PyLammpsPairTable {
    #[new]
    #[pyo3(signature=(name, distances, energies, forces, *, fprime=None))]
    fn new(
        name: String,
        distances: PyReadonlyArray1<'_, f64>,
        energies: PyReadonlyArray1<'_, f64>,
        forces: PyReadonlyArray1<'_, f64>,
        fprime: Option<(f64, f64)>,
    ) -> PyResult<Self> {
        LammpsPairTable::new(
            name,
            distances.as_array().to_vec(),
            energies.as_array().to_vec(),
            forces.as_array().to_vec(),
            fprime,
        )
        .map(Self)
        .map_err(io_error_to_pyerr)
    }
    fn __len__(&self) -> usize {
        self.0.distances().len()
    }
    fn __str__(&self, py: Python<'_>) -> String {
        py.detach(|| self.0.to_string())
    }
    #[getter]
    fn name(&self) -> &str {
        self.0.name()
    }
    #[getter]
    fn distances<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, self.0.distances())
    }
    #[getter]
    fn energies<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, self.0.energies())
    }
    #[getter]
    fn forces<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, self.0.forces())
    }
    #[getter]
    fn fprime(&self) -> Option<(f64, f64)> {
        self.0.fprime()
    }
    #[getter]
    fn inconsistent<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<usize>> {
        PyArray1::from_vec(py, self.0.inconsistent())
    }
}

/// A lossless editor for explicit-distance LAMMPS pair tables.
#[pyclass(module = "molpy.io.lammps", name = "LammpsPairTables")]
struct PyLammpsPairTables(LammpsPairTables);

#[pymethods]
impl PyLammpsPairTables {
    #[staticmethod]
    fn read(source: PySource<'_>) -> PyResult<Self> {
        source
            .read(LammpsPairTables::read)
            .map(Self)
            .map_err(io_error_to_pyerr)
    }
    #[getter]
    fn header<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, self.0.header().as_bytes())
    }
    #[getter]
    fn names(&self) -> Vec<&str> {
        self.0.names().collect()
    }
    fn __getitem__(&self, name: &str) -> PyResult<PyLammpsPairTable> {
        self.0
            .get(name)
            .cloned()
            .map(PyLammpsPairTable)
            .ok_or_else(|| PyKeyError::new_err(name.to_owned()))
    }
    fn section<'py>(&self, py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyBytes>> {
        self.0
            .section(name)
            .map(|v| PyBytes::new(py, v.as_bytes()))
            .ok_or_else(|| PyKeyError::new_err(name.to_owned()))
    }
    fn replace(&mut self, table: &PyLammpsPairTable) -> PyResult<()> {
        self.0.replace(table.0.clone()).map_err(io_error_to_pyerr)
    }
    fn write(&self, sink: PySink<'_>) -> PyResult<()> {
        sink.put(|s| self.0.write(s), io_error_to_pyerr)
    }
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyLammpsPairTable>()?;
    m.add_class::<PyLammpsPairTables>()
}
