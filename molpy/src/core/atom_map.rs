//! Atom identities and map-ordered geometry.

use molrs::core::AtomMap;
use numpy::PyArray2;
use pyo3::prelude::*;
use pyo3::types::PyType;

use super::integers;
use super::molgraph::PyAtomistic;
use crate::array::ArrayArgDyn;
use crate::error::molrs_error_to_pyerr;
use crate::op::{points_from_array, points_to_py};

/// Dense map labels linking molecule or coordinate rows to a template.
///
/// Args:
///     labels: One integer map ID per input row, covering 1 through N once.
///
/// Raises:
///     ValueError: Empty, duplicate, missing or out-of-range map IDs.
///     TypeError: A label is a boolean or is not an integer.
#[pyclass(module = "molpy.core", name = "AtomMap", frozen, skip_from_py_object)]
pub struct PyAtomMap {
    inner: AtomMap,
}

#[pymethods]
impl PyAtomMap {
    #[new]
    fn new(labels: &Bound<'_, PyAny>) -> PyResult<Self> {
        let labels = integers(labels, "atom maps")?;
        Ok(Self {
            inner: AtomMap::new(&labels).map_err(molrs_error_to_pyerr)?,
        })
    }

    /// Build consecutive map labels starting at one.
    ///
    /// Args:
    ///     n_atoms: Positive number of input rows.
    ///
    /// Raises:
    ///     ValueError: The count is zero or exceeds the map label range.
    #[classmethod]
    fn identity(_cls: &Bound<'_, PyType>, n_atoms: usize) -> PyResult<Self> {
        Ok(Self {
            inner: AtomMap::identity(n_atoms).map_err(molrs_error_to_pyerr)?,
        })
    }

    /// Read the molecule's integer ``atom_map`` properties in atom-table order.
    ///
    /// Args:
    ///     mol: A molecule with all atoms mapped.
    ///
    /// Returns:
    ///     An independent map for this input order.
    #[classmethod]
    fn from_molecule(_cls: &Bound<'_, PyType>, mol: &PyAtomistic) -> PyResult<Self> {
        Ok(Self {
            inner: AtomMap::from_molecule(mol.core()).map_err(molrs_error_to_pyerr)?,
        })
    }

    /// Read a permutation given in the direction from map order to input rows.
    ///
    /// Args:
    ///     rows: The zero-based input row of map 1, map 2 and so on.
    #[classmethod]
    fn from_rows(_cls: &Bound<'_, PyType>, rows: &Bound<'_, PyAny>) -> PyResult<Self> {
        let order = integers(rows, "atom rows")?;
        Ok(Self {
            inner: AtomMap::from_rows(&order).map_err(molrs_error_to_pyerr)?,
        })
    }

    /// One-based map numbers in input order.
    #[getter]
    fn labels(&self) -> Vec<i32> {
        self.inner.labels()
    }

    /// Zero-based input rows in ascending map order.
    #[getter]
    fn rows(&self) -> Vec<usize> {
        self.inner.rows().to_vec()
    }

    /// Replace atom map numbers in place without changing the atom order.
    ///
    /// Args:
    ///     mol: A graph in this map's input row order.
    ///
    /// Raises:
    ///     ValueError: Atom and label counts differ.
    fn assign(&self, mol: &mut PyAtomistic) -> PyResult<()> {
        self.inner
            .assign(mol.core_mut())
            .map_err(molrs_error_to_pyerr)
    }

    /// Copy a molecule from input order to ascending map order.
    ///
    /// Args:
    ///     mol: A graph whose atoms are in this map's input order.
    ///
    /// Returns:
    ///     A new graph with stereochemical references rebased.
    fn reorder(&self, py: Python<'_>, mol: &PyAtomistic) -> PyResult<Py<PyAtomistic>> {
        let ordered = self
            .inner
            .reorder(mol.core())
            .map_err(molrs_error_to_pyerr)?;
        mol.derive(py, ordered)
    }

    /// Check and copy Cartesian coordinates into map order.
    ///
    /// Args:
    ///     atomic_numbers: Elements in input order.
    ///     positions: Cartesian array of shape ``(N, 3)`` in input order.
    ///     expected: Template elements in ascending map order.
    ///
    /// Returns:
    ///     An independent ``float64`` array in the template's order.
    ///
    /// Raises:
    ///     ValueError: Wrong dimensions, mismatched elements or nonfinite positions.
    fn coordinates<'py>(
        &self,
        py: Python<'py>,
        atomic_numbers: &Bound<'_, PyAny>,
        positions: ArrayArgDyn<'py, f64>,
        expected: &Bound<'_, PyAny>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let z = integers(atomic_numbers, "atomic numbers")?;
        let positions = points_from_array(&positions, "positions")?;
        let expected = integers(expected, "template elements")?;
        let ordered = self
            .inner
            .coordinates(&z, &positions, &expected)
            .map_err(molrs_error_to_pyerr)?;
        Ok(points_to_py(py, &ordered))
    }
}
