//! The thermo-table doors of `molrs::io`: an engine's thermodynamic output
//! read into one `Block` whose columns are named by `molpy.core.keys`
//! (`step`, `temperature`, `potential_energy`, …) whichever engine printed
//! them, in the unit preset the caller names. A LAMMPS run's table is
//! `LammpsRun.thermo_block`.

use crate::error::io_error_to_pyerr;
use pyo3::prelude::*;

use super::PySource;
use crate::core::block::PyBlock;

/// Read OpenMM ``StateDataReporter`` output into the thermo table
/// (``molrs::io::read_openmm_state_data``).
///
/// Each quantity the reporter names (``Step``, ``Time (ps)``, ``Potential
/// Energy (kJ/mole)``, ``Kinetic Energy (kJ/mole)``, ``Total Energy
/// (kJ/mole)``, ``Temperature (K)``, ``Box Volume (nm^3)``, ``Density
/// (g/mL)``) is the column of its :mod:`molpy.core.keys` name, converted
/// from OpenMM's units to ``units``. Every other column keeps OpenMM's name:
/// numbers where its cells are numbers (a ``--`` cell is null), OpenMM's
/// text otherwise (``Progress (%)``, ``Time Remaining``).
///
/// Parameters
/// ----------
/// source : os.PathLike | bytes | molpy.io.Text
///     The reporter's file, or its whole content.
/// units : str
///     The unit preset to state the quantities in (``"openmm"`` keeps
///     OpenMM's numbers).
///
/// Returns
/// -------
/// molpy.core.Block
///     A row per report.
///
/// Raises
/// ------
/// ValueError
///     ``units`` is no unit preset or one OpenMM's cannot be converted to
///     (``lj``), or the content is not the reporter's: no ``#"…"`` header
///     first, a second header, a ragged row, a quantity that is no number.
/// OSError
///     The file cannot be read.
#[pyfunction]
pub fn read_openmm_state_data(source: PySource<'_>, units: &str) -> PyResult<PyBlock> {
    let block = source
        .read(|s| molrs::io::read_openmm_state_data(s, units))
        .map_err(io_error_to_pyerr)?;
    PyBlock::from_core_block(block)
}

/// Instantaneous GROMACS samples in header order.
#[pyclass(module = "molpy.io.gromacs", name = "Edr", frozen)]
pub struct PyEdr {
    inner: molrs::io::Edr,
}

#[pymethods]
impl PyEdr {
    /// Each original term name mapped to its header unit.
    #[getter]
    fn units<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        let units = pyo3::types::PyDict::new(py);
        for (name, unit) in self.inner.units() {
            units.set_item(name, unit)?;
        }
        Ok(units)
    }

    /// A fresh block with step, time in ps and each term in its file units.
    #[getter]
    fn block(&self) -> PyResult<PyBlock> {
        PyBlock::from_core_block(self.inner.block().map_err(io_error_to_pyerr)?)
    }

    /// Convert known terms to thermo keys in the requested unit preset.
    ///
    /// Args:
    ///     units: A unit preset such as "real" or "openmm".
    fn thermo_block(&self, units: &str) -> PyResult<PyBlock> {
        PyBlock::from_core_block(self.inner.thermo_block(units).map_err(io_error_to_pyerr)?)
    }
}

/// Read instantaneous samples from a single- or double-precision GROMACS energy file.
///
/// Args:
///     source: Path or bytes of a version-5 EDR file.
///
/// Returns:
///     An Edr with the original term units and one row per energy frame.
///
/// Raises:
///     ValueError: The file is malformed or its format is unsupported.
///     OSError: The source cannot be read.
#[pyfunction]
pub fn read_edr(source: PySource<'_>) -> PyResult<PyEdr> {
    let inner = source
        .read(molrs::io::read_edr)
        .map_err(io_error_to_pyerr)?;
    Ok(PyEdr { inner })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyEdr>()?;
    m.add_class::<PyEdrReader>()?;
    crate::add_function(m, "molpy.io", wrap_pyfunction!(read_openmm_state_data, m)?)?;
    crate::add_function(m, "molpy.io", wrap_pyfunction!(read_edr, m)?)
}

/// A streaming energy file. Read bounded chunks in file order.
#[pyclass(module = "molpy.io.gromacs", name = "EdrReader", unsendable)]
struct PyEdrReader {
    inner: molrs::io::EdrReader<Box<dyn molrs::io::reader::ReadSeek>>,
}
#[pymethods]
impl PyEdrReader {
    #[new]
    fn new(source: PySource<'_>) -> PyResult<Self> {
        Ok(Self {
            inner: source
                .open(molrs::io::EdrReader::open)
                .map_err(io_error_to_pyerr)?,
        })
    }
    /// Read up to n samples. An empty block indicates EOF.
    fn read_chunk(&mut self, n: usize) -> PyResult<PyEdr> {
        Ok(PyEdr {
            inner: self.inner.read_chunk(n).map_err(io_error_to_pyerr)?,
        })
    }
}
