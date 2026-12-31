//! The LAMMPS log door (`molpy.io.read_lammps_log`) and the records
//! they hand out (`molpy.io.lammps.LammpsLog`, …).
//!
//! Each class is a read-only view over the corresponding
//! `molrs::io::lammps` struct; nested values are handed out as the
//! matching Python class, thermo tables as NumPy arrays.

use super::PySource;
use crate::error::io_error_to_pyerr;
use molrs::io::lammps::{LammpsLog, LammpsRun, is_lammps_log as is_lammps_log_rs};
use molrs::io::read_lammps_log as read_lammps_log_rs;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::core::block::PyBlock;
use crate::core::frame::json_map_to_plain_dict;
use pyo3::types::PyDict;
use serde_json::Value as JsonValue;

mod records;

use records::*;

/// One ``run`` command: its setup lines, thermo table, timing and warnings.
#[pyclass(
    module = "molpy.io.lammps",
    name = "LammpsRun",
    frozen,
    skip_from_py_object
)]
#[derive(Clone)]
pub struct PyLammpsRun {
    inner: LammpsRun,
}

#[pymethods]
impl PyLammpsRun {
    /// Position of the run in the log, from 0.
    #[getter]
    fn index(&self) -> usize {
        self.inner.index
    }
    /// Lines between the previous run and this run's thermo header.
    #[getter]
    fn setup_log(&self) -> Vec<String> {
        self.inner.setup_log.clone()
    }
    #[getter]
    fn memory(&self) -> Option<PyLammpsMemoryUsage> {
        self.inner
            .memory
            .clone()
            .map(|inner| PyLammpsMemoryUsage { inner })
    }
    #[getter]
    fn thermo(&self) -> Option<PyLammpsThermo> {
        self.inner
            .thermo
            .clone()
            .map(|inner| PyLammpsThermo { inner })
    }
    #[getter]
    fn loop_time(&self) -> Option<PyLammpsLoopTime> {
        self.inner
            .loop_time
            .clone()
            .map(|inner| PyLammpsLoopTime { inner })
    }
    /// The ``Minimization stats:`` block; ``None`` for a dynamics ``run``.
    #[getter]
    fn minimization(&self) -> Option<PyLammpsMinimization> {
        self.inner
            .minimization
            .clone()
            .map(|inner| PyLammpsMinimization { inner })
    }
    #[getter]
    fn performance(&self) -> Option<PyLammpsPerformance> {
        self.inner
            .performance
            .clone()
            .map(|inner| PyLammpsPerformance { inner })
    }
    #[getter]
    fn cpu_use(&self) -> Option<PyLammpsCpuUse> {
        self.inner
            .cpu_use
            .clone()
            .map(|inner| PyLammpsCpuUse { inner })
    }
    #[getter]
    fn mpi_task_timing(&self) -> Option<PyLammpsTimingBreakdown> {
        self.inner
            .mpi_task_timing
            .clone()
            .map(|inner| PyLammpsTimingBreakdown { inner })
    }
    #[getter]
    fn thread_timing(&self) -> Option<PyLammpsTimingBreakdown> {
        self.inner
            .thread_timing
            .clone()
            .map(|inner| PyLammpsTimingBreakdown { inner })
    }
    #[getter]
    fn load_balance(&self) -> Vec<PyLammpsLoadBalance> {
        self.inner
            .load_balance
            .iter()
            .map(|lb| PyLammpsLoadBalance { inner: lb.clone() })
            .collect()
    }
    #[getter]
    fn neighbor_statistics(&self) -> Option<PyLammpsNeighborStatistics> {
        self.inner
            .neighbor_statistics
            .clone()
            .map(|inner| PyLammpsNeighborStatistics { inner })
    }
    #[getter]
    fn warnings(&self) -> Vec<PyLammpsWarning> {
        self.inner
            .warnings
            .iter()
            .map(|w| PyLammpsWarning { inner: w.clone() })
            .collect()
    }
    /// Lines of this run the parser did not classify.
    #[getter]
    fn unparsed_log(&self) -> Vec<String> {
        self.inner.unparsed_log.clone()
    }
    #[getter]
    fn raw_text(&self) -> String {
        self.inner.raw_text.clone()
    }
    /// The LAMMPS unit style of the run: the last ``units`` command the log
    /// echoes before it, ``None`` when it echoes none.
    #[getter]
    fn units(&self) -> Option<String> {
        self.inner.units.clone()
    }
    /// The run's thermo table in the thermo schema every engine reader
    /// returns (``molrs::io::lammps::LammpsRun::thermo_block``).
    ///
    /// Each quantity LAMMPS names (``Step``, ``Temp``, ``PotEng``, ``Press``,
    /// …) is the column of its :mod:`molpy.core.keys` name (``step``,
    /// ``temperature``, ``potential_energy``, ``pressure``, …), converted to
    /// the unit preset ``units``; every other column (``E_pair``, ``CPU``,
    /// ``c_myTemp``) keeps LAMMPS's name and numbers.
    ///
    /// Parameters
    /// ----------
    /// units : str
    ///     The unit preset to state the quantities in (``"real"``,
    ///     ``"openmm"``, …).
    /// deck_units : str, optional
    ///     The deck's LAMMPS unit style, for a log that echoes no ``units``
    ///     command; it must agree with an echoed one.
    ///
    /// Returns
    /// -------
    /// Block | None
    ///     A row per output step; ``None`` for a run that printed no table.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If the run's units are unknown or contradicted, a preset is
    ///     unknown, a quantity cannot be converted (``lj`` to any other), or
    ///     the table names a column twice.
    #[pyo3(signature = (units, *, deck_units = None))]
    fn thermo_block(&self, units: &str, deck_units: Option<&str>) -> PyResult<Option<PyBlock>> {
        self.inner
            .thermo_block(deck_units, units)
            .map_err(io_error_to_pyerr)?
            .map(PyBlock::from_core_block)
            .transpose()
    }
    fn __repr__(&self) -> String {
        format!(
            "LammpsRun(index={}, thermo={})",
            self.inner.index,
            match &self.inner.thermo {
                Some(t) => format!("{} rows", t.n_rows()),
                None => "None".to_string(),
            }
        )
    }
}

/// A parsed LAMMPS log: header, one `LammpsRun` per ``run``, and warnings.
#[pyclass(
    module = "molpy.io.lammps",
    name = "LammpsLog",
    frozen,
    skip_from_py_object
)]
#[derive(Clone)]
pub struct PyLammpsLog {
    inner: LammpsLog,
}

impl PyLammpsLog {
    pub(crate) fn new(inner: LammpsLog) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyLammpsLog {
    /// The path the log was read from (``"<string>"`` when parsed from text).
    #[getter]
    fn path(&self) -> String {
        self.inner.path.clone()
    }
    /// The ``LAMMPS (...)`` banner, when present.
    #[getter]
    fn version(&self) -> Option<String> {
        self.inner.version.clone()
    }
    #[getter]
    fn header(&self) -> PyLammpsLogHeader {
        PyLammpsLogHeader {
            inner: self.inner.header.clone(),
        }
    }
    /// One entry per ``run``, in file order.
    #[getter]
    fn runs(&self) -> Vec<PyLammpsRun> {
        self.inner
            .runs
            .iter()
            .map(|run| PyLammpsRun { inner: run.clone() })
            .collect()
    }
    /// The ``Total wall time:`` value, when present.
    #[getter]
    fn total_wall_time(&self) -> Option<String> {
        self.inner.total_wall_time.clone()
    }
    /// Warnings outside any run.
    #[getter]
    fn warnings(&self) -> Vec<PyLammpsWarning> {
        self.inner
            .warnings
            .iter()
            .map(|w| PyLammpsWarning { inner: w.clone() })
            .collect()
    }
    #[getter]
    fn raw_text(&self) -> String {
        self.inner.raw_text.clone()
    }
    /// Thermo style the log was parsed with.
    #[getter]
    fn style(&self) -> String {
        self.inner.style.clone()
    }

    /// The whole log as nested plain Python values (JSON-friendly).
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        lammps_log_to_pydict(py, &self.inner)
    }

    fn __len__(&self) -> usize {
        self.inner.runs.len()
    }

    fn __repr__(&self) -> String {
        format!(
            "LammpsLog(path={:?}, runs={}, version={:?})",
            self.inner.path,
            self.inner.runs.len(),
            self.inner.version
        )
    }
}

/// Read a LAMMPS log into a :class:`LammpsLog` record
/// (``molrs::io::read_lammps_log``).
///
/// Parameters
/// ----------
/// source : os.PathLike | bytes | molpy.io.Text
///     The log file (e.g. ``log.lammps``), or its whole content. The record's
///     ``path`` is the file's path, ``""`` for content in memory.
/// style : str, optional
///     The thermo style the runs printed: ``"default"`` (a column per
///     quantity, LAMMPS's ``one`` and ``custom``) or ``"multi"`` (a block
///     per step, read into the same table: ``Step``, ``CPU``, then the
///     quantities). Warnings and constraint statistics between rows are no
///     rows; the table goes on after them.
///
/// Returns
/// -------
/// LammpsLog
///     Structured log: ``header``, one ``LammpsRun`` per ``run`` (thermo
///     table, timing, warnings), ``total_wall_time`` and ``warnings``.
///
/// Raises
/// ------
/// FileNotFoundError
///     If the file does not exist.
/// ValueError
///     If the content is not UTF-8 text, ``style`` is neither, or a thermo
///     table cannot be read without guessing (a ``multi`` block naming other
///     quantities than the first).
/// OSError
///     On other I/O failures.
#[pyfunction]
#[pyo3(signature = (source, style = "default"))]
pub fn read_lammps_log(source: PySource<'_>, style: &str) -> PyResult<PyLammpsLog> {
    let log = source
        .read(|s| read_lammps_log_rs(s, style))
        .map_err(io_error_to_pyerr)?;
    Ok(PyLammpsLog::new(log))
}

/// Whether ``text`` holds a LAMMPS run (``molrs::io::lammps::is_lammps_log``).
///
/// True when a ``Per MPI rank memory allocation`` line is present — the line
/// :func:`molpy.io.read_lammps_log` opens each run at. A banner alone (a
/// run that died in setup) is not a log with anything to read. Cheap enough
/// to run on a file's first bytes.
///
/// Parameters
/// ----------
/// text : str
///     The log text, or its first bytes.
///
/// Returns
/// -------
/// bool
#[pyfunction]
pub fn is_lammps_log(text: &str) -> bool {
    is_lammps_log_rs(text)
}

pub(crate) fn lammps_log_to_pydict<'py>(
    py: Python<'py>,
    log: &molrs::io::lammps::LammpsLog,
) -> PyResult<Bound<'py, PyDict>> {
    let value = serde_json::to_value(log)
        .map_err(|e| PyValueError::new_err(format!("failed to serialize LAMMPS log: {e}")))?;
    match value {
        JsonValue::Object(map) => json_map_to_plain_dict(py, &map),
        _ => Err(PyValueError::new_err(
            "internal error: LAMMPS log did not serialize to an object",
        )),
    }
}

/// Register the LAMMPS log doors and the views they hand out.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    crate::add_function(m, "molpy.io", wrap_pyfunction!(read_lammps_log, m)?)?;
    crate::add_function(m, "molpy.io.lammps", wrap_pyfunction!(is_lammps_log, m)?)?;
    m.add_class::<PyLammpsLog>()?;
    m.add_class::<PyLammpsRun>()?;
    m.add_class::<PyLammpsThermo>()?;
    m.add_class::<PyLammpsLogHeader>()?;
    m.add_class::<PyLammpsMemoryUsage>()?;
    m.add_class::<PyLammpsLoopTime>()?;
    m.add_class::<PyLammpsMinimization>()?;
    m.add_class::<PyLammpsPerformance>()?;
    m.add_class::<PyLammpsCpuUse>()?;
    m.add_class::<PyLammpsTimingRow>()?;
    m.add_class::<PyLammpsTimingBreakdown>()?;
    m.add_class::<PyLammpsLoadBalance>()?;
    m.add_class::<PyLammpsNeighborStatistics>()?;
    m.add_class::<PyLammpsWarning>()?;
    Ok(())
}
