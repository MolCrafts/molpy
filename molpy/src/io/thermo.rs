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

/// Read a GROMACS ``.edr`` energy file into the thermo table
/// (``molrs::io::read_edr``).
///
/// A row per frame: its ``step`` and ``time``, each term GROMACS names
/// (``Potential``, ``Kinetic En.``, ``Total Energy``, ``Conserved En.``,
/// ``Enthalpy``, ``Temperature``, ``Pressure``, ``Volume``, ``Density``)
/// under its :mod:`molpy.core.keys` name, converted to ``units``, and every
/// other term (``LJ (SR)``, ``Box-X``, …) under GROMACS's name with
/// GROMACS's numbers. Single- and double-precision files read alike.
///
/// Parameters
/// ----------
/// source : os.PathLike | bytes
///     The ``.edr`` file, or its bytes.
/// units : str
///     The unit preset to state the quantities in (``"openmm"`` keeps
///     GROMACS's nm, ps, kJ/mol and bar; its density is g/cm³).
///
/// Returns
/// -------
/// molpy.core.Block
///     A row per energy frame.
///
/// Raises
/// ------
/// ValueError
///     ``units`` is no unit preset or one GROMACS's cannot be converted to
///     (``lj``), or the content is no version-5 ``.edr`` this reader reads:
///     a wrong magic number or version, a truncated frame, a frame that
///     disagrees with the names, a named term in another unit, a block of
///     characters or strings.
/// OSError
///     The file cannot be read.
#[pyfunction]
pub fn read_edr(source: PySource<'_>, units: &str) -> PyResult<PyBlock> {
    let block = source
        .read(|s| molrs::io::read_edr(s, units))
        .map_err(io_error_to_pyerr)?;
    PyBlock::from_core_block(block)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    crate::add_function(m, "molpy.io", wrap_pyfunction!(read_openmm_state_data, m)?)?;
    crate::add_function(m, "molpy.io", wrap_pyfunction!(read_edr, m)?)
}
