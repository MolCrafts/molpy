//! Types for LAMMPS's Tinker parameter files.

use super::{PySink, PySource};
use crate::error::io_error_to_pyerr;
use molrs::core::Element;
use molrs::io::lammps::{TinkerMultipole, TinkerMultipoles, TinkerPrm, TinkerSite};
use molrs::op::{Mat3, Vec3};
use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// One local frame in a Tinker PRM. Moments use e, e·Å and e·Å².
#[pyclass(module = "molpy.io.lammps", name = "TinkerMultipole", frozen, eq)]
#[derive(PartialEq)]
struct PyTinkerMultipole(TinkerMultipole);

#[pymethods]
impl PyTinkerMultipole {
    #[new]
    #[pyo3(signature=(type_id, axes, charge, dipole=None, quadrupole=None, *, keyword="multipole"))]
    fn new(
        type_id: i32,
        axes: Vec<i32>,
        charge: f64,
        dipole: Option<Vec3>,
        quadrupole: Option<Mat3>,
        keyword: &str,
    ) -> PyResult<Self> {
        TinkerMultipole::new(
            type_id,
            axes,
            charge,
            dipole.unwrap_or_default(),
            quadrupole.unwrap_or_default(),
            keyword.into(),
        )
        .map(Self)
        .map_err(io_error_to_pyerr)
    }

    #[getter]
    fn type_id(&self) -> i32 {
        self.0.type_id()
    }
    #[getter]
    fn axes(&self) -> Vec<i32> {
        self.0.axes().to_vec()
    }
    #[getter]
    fn keyword(&self) -> &str {
        self.0.keyword()
    }
    #[getter]
    fn charge(&self) -> f64 {
        self.0.charge()
    }
    #[getter]
    fn dipole(&self) -> Vec3 {
        self.0.dipole()
    }
    #[getter]
    fn quadrupole(&self) -> Mat3 {
        self.0.quadrupole()
    }
    fn __str__(&self) -> String {
        self.0.record()
    }
}

/// The five-line multipole records of a PRM file, indexed by type.
#[pyclass(module = "molpy.io.lammps", name = "TinkerMultipoles")]
struct PyTinkerMultipoles(TinkerMultipoles);

#[pymethods]
impl PyTinkerMultipoles {
    #[staticmethod]
    fn read(source: PySource<'_>) -> PyResult<Self> {
        source
            .read(TinkerMultipoles::read)
            .map(Self)
            .map_err(io_error_to_pyerr)
    }

    #[getter]
    fn type_ids(&self) -> Vec<i32> {
        self.0.type_ids().collect()
    }

    fn __getitem__(&self, type_id: i32) -> PyResult<PyTinkerMultipole> {
        self.0
            .get(type_id)
            .cloned()
            .map(PyTinkerMultipole)
            .ok_or_else(|| PyKeyError::new_err(type_id))
    }

    fn replace(&mut self, multipole: &PyTinkerMultipole) -> PyResult<()> {
        self.0
            .replace(multipole.0.clone())
            .map_err(io_error_to_pyerr)
    }

    fn truncate(&mut self, rank: u8) -> PyResult<()> {
        self.0.truncate(rank).map_err(io_error_to_pyerr)
    }

    fn write(&self, sink: PySink<'_>) -> PyResult<()> {
        sink.put(|out| self.0.write(out), io_error_to_pyerr)
    }
}

/// Tinker PRM writer for LAMMPS AMOEBA or HIPPO electrostatic sites.
#[pyclass(module = "molpy.io.lammps", name = "TinkerPrm")]
struct PyTinkerPrm(TinkerPrm);

#[pymethods]
impl PyTinkerPrm {
    #[new]
    fn new(name: String, settings: &Bound<'_, PyDict>) -> PyResult<Self> {
        let options = settings
            .iter()
            .map(|(k, v)| Ok((k.extract()?, v.extract()?)))
            .collect::<PyResult<_>>()?;
        TinkerPrm::new(name, options)
            .map(Self)
            .map_err(io_error_to_pyerr)
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(multipole, atomic_number, mass, valence, *, description, polarizability, thole, group, vdw=None, penetration=None))]
    fn add_site(
        &mut self,
        multipole: &PyTinkerMultipole,
        atomic_number: u8,
        mass: f64,
        valence: u8,
        description: String,
        polarizability: f64,
        thole: Option<f64>,
        group: Vec<i32>,
        vdw: Option<(f64, f64)>,
        penetration: Option<(f64, f64)>,
    ) -> PyResult<()> {
        let element = Element::by_number(atomic_number)
            .ok_or_else(|| PyValueError::new_err("unknown element"))?;
        self.0
            .add_site(TinkerSite {
                element,
                description,
                mass,
                valence,
                multipole: multipole.0.clone(),
                polarizability,
                thole,
                group,
                vdw,
                penetration,
            })
            .map_err(io_error_to_pyerr)
    }

    fn write(&self, sink: PySink<'_>) -> PyResult<()> {
        sink.put(|out| self.0.write(out), io_error_to_pyerr)
    }
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyTinkerMultipole>()?;
    m.add_class::<PyTinkerMultipoles>()?;
    m.add_class::<PyTinkerPrm>()
}
