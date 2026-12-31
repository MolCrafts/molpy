//! The leaf records of a parsed LAMMPS log (`molpy.io.lammps.Lammps*`):
//! read-only views over the `molrs::io::lammps` structs a `LammpsRun` and a
//! `LammpsLog` hand out.

use molrs::io::lammps::{
    LammpsCpuUse, LammpsLoadBalance, LammpsLogHeader, LammpsLoopTime, LammpsMemoryUsage,
    LammpsMinimization, LammpsNeighborStatistics, LammpsPerformance, LammpsThermo,
    LammpsTimingBreakdown, LammpsTimingRow, LammpsWarning,
};
use numpy::{PyArray1, PyArray2};
use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;

/// Header lines that precede the first run.
#[pyclass(
    module = "molpy.io.lammps",
    name = "LammpsLogHeader",
    frozen,
    skip_from_py_object
)]
#[derive(Clone)]
pub struct PyLammpsLogHeader {
    pub(super) inner: LammpsLogHeader,
}

#[pymethods]
impl PyLammpsLogHeader {
    /// Header lines, verbatim.
    #[getter]
    fn lines(&self) -> Vec<String> {
        self.inner.lines.clone()
    }

    /// The header joined back into one string.
    fn raw_text(&self) -> String {
        self.inner.raw_text()
    }

    fn __repr__(&self) -> String {
        format!("LammpsLogHeader(lines={})", self.inner.lines.len())
    }
}

/// The ``Per MPI rank memory allocation`` line of a run.
#[pyclass(
    module = "molpy.io.lammps",
    name = "LammpsMemoryUsage",
    frozen,
    skip_from_py_object
)]
#[derive(Clone)]
pub struct PyLammpsMemoryUsage {
    pub(super) inner: LammpsMemoryUsage,
}

#[pymethods]
impl PyLammpsMemoryUsage {
    #[getter]
    fn minimum(&self) -> f64 {
        self.inner.minimum
    }
    #[getter]
    fn average(&self) -> f64 {
        self.inner.average
    }
    #[getter]
    fn maximum(&self) -> f64 {
        self.inner.maximum
    }
    #[getter]
    fn units(&self) -> String {
        self.inner.units.clone()
    }
    #[getter]
    fn raw_line(&self) -> String {
        self.inner.raw_line.clone()
    }
    fn __repr__(&self) -> String {
        format!(
            "LammpsMemoryUsage(min={}, avg={}, max={} {})",
            self.inner.minimum, self.inner.average, self.inner.maximum, self.inner.units
        )
    }
}

/// One run's thermo table: ``columns`` names the fields, ``rows`` is the
/// ``(n_rows, n_columns)`` float64 array, and ``thermo["Step"]`` is a column.
#[pyclass(
    module = "molpy.io.lammps",
    name = "LammpsThermo",
    frozen,
    skip_from_py_object
)]
#[derive(Clone)]
pub struct PyLammpsThermo {
    pub(super) inner: LammpsThermo,
}

#[pymethods]
impl PyLammpsThermo {
    /// Column names in file order.
    #[getter]
    fn columns(&self) -> Vec<String> {
        self.inner.columns.clone()
    }

    /// The whole table as an ``(n_rows, n_columns)`` float64 array.
    #[getter]
    fn rows<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let n_cols = self.inner.columns.len();
        if self.inner.rows.is_empty() {
            return Ok(PyArray2::zeros(py, [0, n_cols], false));
        }
        PyArray2::from_vec2(py, &self.inner.rows)
            .map_err(|e| PyValueError::new_err(format!("ragged thermo table: {e}")))
    }

    /// Number of thermo rows.
    #[getter]
    fn n_rows(&self) -> usize {
        self.inner.n_rows()
    }

    /// The thermo lines as they appeared in the file.
    #[getter]
    fn raw_lines(&self) -> Vec<String> {
        self.inner.raw_lines.clone()
    }

    /// One column by name as a float64 array; ``KeyError`` for an unknown name.
    fn __getitem__<'py>(&self, py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let Some(index) = self.inner.columns.iter().position(|c| c == name) else {
            return Err(PyKeyError::new_err(format!(
                "no thermo column {name:?}; columns are {:?}",
                self.inner.columns
            )));
        };
        let column: Vec<f64> = self.inner.rows.iter().map(|row| row[index]).collect();
        Ok(PyArray1::from_vec(py, column))
    }

    fn __contains__(&self, name: &str) -> bool {
        self.inner.columns.iter().any(|c| c == name)
    }

    fn __len__(&self) -> usize {
        self.inner.n_rows()
    }

    fn __repr__(&self) -> String {
        format!(
            "LammpsThermo(columns={:?}, n_rows={})",
            self.inner.columns,
            self.inner.n_rows()
        )
    }
}

/// The ``Loop time of ...`` line of a run.
#[pyclass(
    module = "molpy.io.lammps",
    name = "LammpsLoopTime",
    frozen,
    skip_from_py_object
)]
#[derive(Clone)]
pub struct PyLammpsLoopTime {
    pub(super) inner: LammpsLoopTime,
}

#[pymethods]
impl PyLammpsLoopTime {
    #[getter]
    fn seconds(&self) -> f64 {
        self.inner.seconds
    }
    #[getter]
    fn procs(&self) -> i64 {
        self.inner.procs
    }
    #[getter]
    fn steps(&self) -> Option<i64> {
        self.inner.steps
    }
    #[getter]
    fn atoms(&self) -> Option<i64> {
        self.inner.atoms
    }
    #[getter]
    fn raw_line(&self) -> String {
        self.inner.raw_line.clone()
    }
    fn __repr__(&self) -> String {
        format!(
            "LammpsLoopTime(seconds={}, procs={}, steps={:?}, atoms={:?})",
            self.inner.seconds, self.inner.procs, self.inner.steps, self.inner.atoms
        )
    }
}

/// The ``Minimization stats:`` block of a ``minimize`` run, in the run's units.
#[pyclass(
    module = "molpy.io.lammps",
    name = "LammpsMinimization",
    frozen,
    skip_from_py_object
)]
#[derive(Clone)]
pub struct PyLammpsMinimization {
    pub(super) inner: LammpsMinimization,
}

#[pymethods]
impl PyLammpsMinimization {
    /// Why the minimizer stopped, as LAMMPS words it.
    #[getter]
    fn stopping_criterion(&self) -> String {
        self.inner.stopping_criterion.clone()
    }
    /// Energy at the first, the next-to-last and the last iteration.
    #[getter]
    fn energy(&self) -> (f64, f64, f64) {
        let [a, b, c] = self.inner.energy;
        (a, b, c)
    }
    /// Two-norm of the global force vector, first and last.
    #[getter]
    fn force_two_norm(&self) -> (f64, f64) {
        let [a, b] = self.inner.force_two_norm;
        (a, b)
    }
    /// Largest force component on any atom, first and last.
    #[getter]
    fn force_max_component(&self) -> (f64, f64) {
        let [a, b] = self.inner.force_max_component;
        (a, b)
    }
    /// Step length of the last line search.
    #[getter]
    fn line_search_alpha(&self) -> f64 {
        self.inner.line_search_alpha
    }
    /// Largest atom displacement of the last line search.
    #[getter]
    fn max_atom_move(&self) -> f64 {
        self.inner.max_atom_move
    }
    #[getter]
    fn iterations(&self) -> i64 {
        self.inner.iterations
    }
    #[getter]
    fn force_evaluations(&self) -> i64 {
        self.inner.force_evaluations
    }
    #[getter]
    fn raw_lines(&self) -> Vec<String> {
        self.inner.raw_lines.clone()
    }
    fn __repr__(&self) -> String {
        format!(
            "LammpsMinimization(stopping_criterion={:?}, iterations={}, force_evaluations={})",
            self.inner.stopping_criterion, self.inner.iterations, self.inner.force_evaluations
        )
    }
}

/// The ``Performance: ...`` line of a run.
#[pyclass(
    module = "molpy.io.lammps",
    name = "LammpsPerformance",
    frozen,
    skip_from_py_object
)]
#[derive(Clone)]
pub struct PyLammpsPerformance {
    pub(super) inner: LammpsPerformance,
}

#[pymethods]
impl PyLammpsPerformance {
    #[getter]
    fn ns_per_day(&self) -> f64 {
        self.inner.ns_per_day
    }
    #[getter]
    fn hours_per_ns(&self) -> f64 {
        self.inner.hours_per_ns
    }
    #[getter]
    fn timesteps_per_second(&self) -> f64 {
        self.inner.timesteps_per_second
    }
    #[getter]
    fn atom_steps_per_second(&self) -> Option<f64> {
        self.inner.atom_steps_per_second
    }
    #[getter]
    fn atom_steps_units(&self) -> Option<String> {
        self.inner.atom_steps_units.clone()
    }
    #[getter]
    fn raw_line(&self) -> String {
        self.inner.raw_line.clone()
    }
    fn __repr__(&self) -> String {
        format!(
            "LammpsPerformance(ns_per_day={}, timesteps_per_second={})",
            self.inner.ns_per_day, self.inner.timesteps_per_second
        )
    }
}

/// The ``... % CPU use with N MPI tasks x M OpenMP threads`` line of a run.
#[pyclass(
    module = "molpy.io.lammps",
    name = "LammpsCpuUse",
    frozen,
    skip_from_py_object
)]
#[derive(Clone)]
pub struct PyLammpsCpuUse {
    pub(super) inner: LammpsCpuUse,
}

#[pymethods]
impl PyLammpsCpuUse {
    #[getter]
    fn percent(&self) -> f64 {
        self.inner.percent
    }
    #[getter]
    fn mpi_tasks(&self) -> i64 {
        self.inner.mpi_tasks
    }
    #[getter]
    fn omp_threads(&self) -> Option<i64> {
        self.inner.omp_threads
    }
    #[getter]
    fn raw_line(&self) -> String {
        self.inner.raw_line.clone()
    }
    fn __repr__(&self) -> String {
        format!(
            "LammpsCpuUse(percent={}, mpi_tasks={}, omp_threads={:?})",
            self.inner.percent, self.inner.mpi_tasks, self.inner.omp_threads
        )
    }
}

/// One row of an MPI-task or thread timing breakdown.
#[pyclass(
    module = "molpy.io.lammps",
    name = "LammpsTimingRow",
    frozen,
    skip_from_py_object
)]
#[derive(Clone)]
pub struct PyLammpsTimingRow {
    pub(super) inner: LammpsTimingRow,
}

#[pymethods]
impl PyLammpsTimingRow {
    #[getter]
    fn section(&self) -> String {
        self.inner.section.clone()
    }
    #[getter]
    fn min_time(&self) -> f64 {
        self.inner.min_time
    }
    #[getter]
    fn avg_time(&self) -> f64 {
        self.inner.avg_time
    }
    #[getter]
    fn max_time(&self) -> f64 {
        self.inner.max_time
    }
    #[getter]
    fn percent_varavg(&self) -> f64 {
        self.inner.percent_varavg
    }
    #[getter]
    fn percent_total(&self) -> f64 {
        self.inner.percent_total
    }
    #[getter]
    fn raw_line(&self) -> String {
        self.inner.raw_line.clone()
    }
    fn __repr__(&self) -> String {
        format!(
            "LammpsTimingRow(section={:?}, avg_time={}, percent_total={})",
            self.inner.section, self.inner.avg_time, self.inner.percent_total
        )
    }
}

/// A timing breakdown table (``MPI task timing breakdown`` or thread timing).
#[pyclass(
    module = "molpy.io.lammps",
    name = "LammpsTimingBreakdown",
    frozen,
    skip_from_py_object
)]
#[derive(Clone)]
pub struct PyLammpsTimingBreakdown {
    pub(super) inner: LammpsTimingBreakdown,
}

#[pymethods]
impl PyLammpsTimingBreakdown {
    #[getter]
    fn title(&self) -> String {
        self.inner.title.clone()
    }
    #[getter]
    fn rows(&self) -> Vec<PyLammpsTimingRow> {
        self.inner
            .rows
            .iter()
            .map(|row| PyLammpsTimingRow { inner: row.clone() })
            .collect()
    }
    #[getter]
    fn raw_lines(&self) -> Vec<String> {
        self.inner.raw_lines.clone()
    }
    fn __len__(&self) -> usize {
        self.inner.rows.len()
    }
    fn __repr__(&self) -> String {
        format!(
            "LammpsTimingBreakdown(title={:?}, rows={})",
            self.inner.title,
            self.inner.rows.len()
        )
    }
}

/// One ``Nlocal`` / ``Nghost`` / ``Neighs`` load-balance block.
#[pyclass(
    module = "molpy.io.lammps",
    name = "LammpsLoadBalance",
    frozen,
    skip_from_py_object
)]
#[derive(Clone)]
pub struct PyLammpsLoadBalance {
    pub(super) inner: LammpsLoadBalance,
}

#[pymethods]
impl PyLammpsLoadBalance {
    #[getter]
    fn name(&self) -> String {
        self.inner.name.clone()
    }
    #[getter]
    fn average(&self) -> f64 {
        self.inner.average
    }
    #[getter]
    fn maximum(&self) -> f64 {
        self.inner.maximum
    }
    #[getter]
    fn minimum(&self) -> f64 {
        self.inner.minimum
    }
    #[getter]
    fn histogram(&self) -> Vec<i64> {
        self.inner.histogram.clone()
    }
    #[getter]
    fn raw_lines(&self) -> Vec<String> {
        self.inner.raw_lines.clone()
    }
    fn __repr__(&self) -> String {
        format!(
            "LammpsLoadBalance(name={:?}, average={}, min={}, max={})",
            self.inner.name, self.inner.average, self.inner.minimum, self.inner.maximum
        )
    }
}

/// The neighbor-list statistics block of a run.
#[pyclass(
    module = "molpy.io.lammps",
    name = "LammpsNeighborStatistics",
    frozen,
    skip_from_py_object
)]
#[derive(Clone)]
pub struct PyLammpsNeighborStatistics {
    pub(super) inner: LammpsNeighborStatistics,
}

#[pymethods]
impl PyLammpsNeighborStatistics {
    #[getter]
    fn total_neighbors(&self) -> Option<i64> {
        self.inner.total_neighbors
    }
    #[getter]
    fn ave_neighs_per_atom(&self) -> Option<f64> {
        self.inner.ave_neighs_per_atom
    }
    #[getter]
    fn ave_special_neighs_per_atom(&self) -> Option<f64> {
        self.inner.ave_special_neighs_per_atom
    }
    #[getter]
    fn neighbor_list_builds(&self) -> Option<i64> {
        self.inner.neighbor_list_builds
    }
    #[getter]
    fn dangerous_builds(&self) -> Option<i64> {
        self.inner.dangerous_builds
    }
    #[getter]
    fn raw_lines(&self) -> Vec<String> {
        self.inner.raw_lines.clone()
    }
    fn __repr__(&self) -> String {
        format!(
            "LammpsNeighborStatistics(total_neighbors={:?}, neighbor_list_builds={:?}, dangerous_builds={:?})",
            self.inner.total_neighbors,
            self.inner.neighbor_list_builds,
            self.inner.dangerous_builds
        )
    }
}

/// A ``WARNING:`` line, with where it appeared.
#[pyclass(
    module = "molpy.io.lammps",
    name = "LammpsWarning",
    frozen,
    skip_from_py_object
)]
#[derive(Clone)]
pub struct PyLammpsWarning {
    pub(super) inner: LammpsWarning,
}

#[pymethods]
impl PyLammpsWarning {
    #[getter]
    fn message(&self) -> String {
        self.inner.message.clone()
    }
    #[getter]
    fn raw_line(&self) -> String {
        self.inner.raw_line.clone()
    }
    #[getter]
    fn line_number(&self) -> Option<usize> {
        self.inner.line_number
    }
    #[getter]
    fn run_index(&self) -> Option<usize> {
        self.inner.run_index
    }
    fn __repr__(&self) -> String {
        format!(
            "LammpsWarning(message={:?}, line_number={:?}, run_index={:?})",
            self.inner.message, self.inner.line_number, self.inner.run_index
        )
    }
}
