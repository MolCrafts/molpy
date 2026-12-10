//! Python bindings for `molrs::simulation` (`molpy.simulation`): what to
//! simulate, stated once and independent of the engine that runs it.
//!
//! The thermostat, the barostat and the force tolerance are enums of named
//! algorithms (`Thermostat.Langevin(...)`); the minimiser and the
//! constraints are their names (`"lbfgs"`, `"h-bonds"`). A stage is a
//! [`PyMinimize`] or a [`PyDynamics`], and a [`PySimulation`] checks the
//! stages it is built from. The engine input writers that translate it are
//! `molpy.io`'s ([`crate::io`]).

use molrs::simulation::{
    Barostat, Constraints, Dynamics, ForceTolerance, Minimize, Minimizer, Simulation, Stage,
    Thermostat, Velocities,
};
use pyo3::exceptions::{PyKeyError, PyTypeError, PyValueError};
use pyo3::prelude::*;

/// A thermostat, named by its algorithm. Every value is in the
/// simulation's units.
///
/// ``Thermostat.Langevin(temperature, friction, seed)`` — a Langevin bath
/// of friction ``γ`` (inverse time). ``Thermostat.NoseHoover(temperature,
/// tau, chain_length)`` — a Nosé–Hoover chain whose first thermostat has the
/// mass ``Q = N_f·k·T·tau²``. ``Thermostat.VRescale(temperature, tau,
/// seed)`` — stochastic velocity rescaling (Bussi, Donadio & Parrinello,
/// 2007) of relaxation time ``tau``.
#[pyclass(
    module = "molpy.simulation",
    name = "Thermostat",
    frozen,
    from_py_object,
    eq
)]
#[derive(Clone, PartialEq)]
pub enum PyThermostat {
    /// A Langevin bath.
    Langevin {
        temperature: f64,
        friction: f64,
        seed: u64,
    },
    /// A Nosé–Hoover chain.
    NoseHoover {
        temperature: f64,
        tau: f64,
        chain_length: u32,
    },
    /// Stochastic velocity rescaling.
    VRescale {
        temperature: f64,
        tau: f64,
        seed: u64,
    },
}

impl From<PyThermostat> for Thermostat {
    fn from(t: PyThermostat) -> Self {
        match t {
            PyThermostat::Langevin {
                temperature,
                friction,
                seed,
            } => Thermostat::Langevin {
                temperature,
                friction,
                seed,
            },
            PyThermostat::NoseHoover {
                temperature,
                tau,
                chain_length,
            } => Thermostat::NoseHoover {
                temperature,
                tau,
                chain_length,
            },
            PyThermostat::VRescale {
                temperature,
                tau,
                seed,
            } => Thermostat::VRescale {
                temperature,
                tau,
                seed,
            },
        }
    }
}

impl From<Thermostat> for PyThermostat {
    fn from(t: Thermostat) -> Self {
        match t {
            Thermostat::Langevin {
                temperature,
                friction,
                seed,
            } => PyThermostat::Langevin {
                temperature,
                friction,
                seed,
            },
            Thermostat::NoseHoover {
                temperature,
                tau,
                chain_length,
            } => PyThermostat::NoseHoover {
                temperature,
                tau,
                chain_length,
            },
            Thermostat::VRescale {
                temperature,
                tau,
                seed,
            } => PyThermostat::VRescale {
                temperature,
                tau,
                seed,
            },
        }
    }
}

/// A barostat, named by its algorithm; isotropic. Every value is in the
/// simulation's units.
///
/// ``Barostat.Berendsen(pressure, tau, bulk_modulus)`` — Berendsen's
/// first-order relaxation. ``Barostat.CRescale(pressure, tau,
/// bulk_modulus)`` — stochastic cell rescaling (Bernetti & Bussi, 2020),
/// which needs a thermostat. ``Barostat.MonteCarlo(pressure, frequency,
/// seed)`` — Monte Carlo volume moves every ``frequency`` steps, which need
/// a thermostat. ``Barostat.Mtk(pressure, tau)`` — the
/// Martyna–Tobias–Klein equations of motion.
#[pyclass(
    module = "molpy.simulation",
    name = "Barostat",
    frozen,
    from_py_object,
    eq
)]
#[derive(Clone, PartialEq)]
pub enum PyBarostat {
    /// Berendsen's relaxation.
    Berendsen {
        pressure: f64,
        tau: f64,
        bulk_modulus: f64,
    },
    /// Stochastic cell rescaling.
    CRescale {
        pressure: f64,
        tau: f64,
        bulk_modulus: f64,
    },
    /// Monte Carlo volume moves.
    MonteCarlo {
        pressure: f64,
        frequency: u64,
        seed: u64,
    },
    /// Martyna–Tobias–Klein.
    Mtk { pressure: f64, tau: f64 },
}

impl From<PyBarostat> for Barostat {
    fn from(b: PyBarostat) -> Self {
        match b {
            PyBarostat::Berendsen {
                pressure,
                tau,
                bulk_modulus,
            } => Barostat::Berendsen {
                pressure,
                tau,
                bulk_modulus,
            },
            PyBarostat::CRescale {
                pressure,
                tau,
                bulk_modulus,
            } => Barostat::CRescale {
                pressure,
                tau,
                bulk_modulus,
            },
            PyBarostat::MonteCarlo {
                pressure,
                frequency,
                seed,
            } => Barostat::MonteCarlo {
                pressure,
                frequency,
                seed,
            },
            PyBarostat::Mtk { pressure, tau } => Barostat::Mtk { pressure, tau },
        }
    }
}

impl From<Barostat> for PyBarostat {
    fn from(b: Barostat) -> Self {
        match b {
            Barostat::Berendsen {
                pressure,
                tau,
                bulk_modulus,
            } => PyBarostat::Berendsen {
                pressure,
                tau,
                bulk_modulus,
            },
            Barostat::CRescale {
                pressure,
                tau,
                bulk_modulus,
            } => PyBarostat::CRescale {
                pressure,
                tau,
                bulk_modulus,
            },
            Barostat::MonteCarlo {
                pressure,
                frequency,
                seed,
            } => PyBarostat::MonteCarlo {
                pressure,
                frequency,
                seed,
            },
            Barostat::Mtk { pressure, tau } => PyBarostat::Mtk { pressure, tau },
        }
    }
}

/// When a minimisation has converged on the force, in force units, named by
/// its norm: ``ForceTolerance.MaxAtom(value)`` — the largest force on one
/// atom; ``ForceTolerance.Rms(value)`` — the root mean square of the ``3N``
/// force components; ``ForceTolerance.Norm(value)`` — the length of the
/// ``3N`` force vector.
#[pyclass(
    module = "molpy.simulation",
    name = "ForceTolerance",
    frozen,
    from_py_object,
    eq
)]
#[derive(Clone, PartialEq)]
pub enum PyForceTolerance {
    /// The largest force on one atom.
    MaxAtom { value: f64 },
    /// The root mean square of the force components.
    Rms { value: f64 },
    /// The length of the force vector.
    Norm { value: f64 },
}

impl From<PyForceTolerance> for ForceTolerance {
    fn from(t: PyForceTolerance) -> Self {
        match t {
            PyForceTolerance::MaxAtom { value } => ForceTolerance::MaxAtom(value),
            PyForceTolerance::Rms { value } => ForceTolerance::Rms(value),
            PyForceTolerance::Norm { value } => ForceTolerance::Norm(value),
        }
    }
}

impl From<ForceTolerance> for PyForceTolerance {
    fn from(t: ForceTolerance) -> Self {
        match t {
            ForceTolerance::MaxAtom(value) => PyForceTolerance::MaxAtom { value },
            ForceTolerance::Rms(value) => PyForceTolerance::Rms { value },
            ForceTolerance::Norm(value) => PyForceTolerance::Norm { value },
        }
    }
}

/// Velocities drawn from the Maxwell–Boltzmann distribution at
/// ``temperature`` with ``seed``, at the start of a stage.
#[pyclass(
    module = "molpy.simulation",
    name = "Velocities",
    frozen,
    from_py_object,
    eq,
    get_all
)]
#[derive(Clone, PartialEq)]
pub struct PyVelocities {
    /// The temperature drawn at.
    temperature: f64,
    /// The random seed.
    seed: u64,
}

#[pymethods]
impl PyVelocities {
    #[new]
    fn new(temperature: f64, seed: u64) -> Self {
        Self { temperature, seed }
    }
}

impl From<PyVelocities> for Velocities {
    fn from(v: PyVelocities) -> Self {
        Velocities {
            temperature: v.temperature,
            seed: v.seed,
        }
    }
}

impl From<Velocities> for PyVelocities {
    fn from(v: Velocities) -> Self {
        Self {
            temperature: v.temperature,
            seed: v.seed,
        }
    }
}

/// An energy minimisation stage.
///
/// Parameters
/// ----------
/// name : str
///     The stage's name, unique in its simulation (``[A-Za-z0-9_-]+``; it
///     names the stage's files).
/// minimizer : str
///     ``"steepest-descent"``, ``"conjugate-gradient"`` or ``"lbfgs"``.
/// tolerance : ForceTolerance
///     Converged when the force, in the named norm, is below it.
/// max_iterations : int
///     At most this many iterations.
/// energy_tolerance : float, optional
///     Converged also when the relative energy change of an iteration is
///     below it.
/// max_evaluations : int, optional
///     At most this many force evaluations.
///
/// Raises
/// ------
/// ValueError
///     An unknown minimiser.
#[pyclass(
    module = "molpy.simulation",
    name = "Minimize",
    frozen,
    skip_from_py_object
)]
pub struct PyMinimize {
    pub(crate) inner: Minimize,
}

#[pymethods]
impl PyMinimize {
    #[new]
    #[pyo3(signature = (
        name,
        minimizer,
        tolerance,
        max_iterations,
        *,
        energy_tolerance = None,
        max_evaluations = None,
    ))]
    fn new(
        name: String,
        minimizer: &str,
        tolerance: PyForceTolerance,
        max_iterations: u64,
        energy_tolerance: Option<f64>,
        max_evaluations: Option<u64>,
    ) -> PyResult<Self> {
        let minimizer = Minimizer::parse(minimizer).map_err(PyValueError::new_err)?;
        let mut inner = Minimize::new(name, minimizer, tolerance.into(), max_iterations);
        inner.energy_tolerance = energy_tolerance;
        inner.max_evaluations = max_evaluations;
        Ok(Self { inner })
    }

    /// The stage's name.
    #[getter]
    fn name(&self) -> &str {
        &self.inner.name
    }

    /// The minimiser's name.
    #[getter]
    fn minimizer(&self) -> &'static str {
        self.inner.minimizer.name()
    }

    /// The force tolerance.
    #[getter]
    fn tolerance(&self) -> PyForceTolerance {
        self.inner.tolerance.into()
    }

    /// The largest number of iterations.
    #[getter]
    fn max_iterations(&self) -> u64 {
        self.inner.max_iterations
    }

    /// The relative energy change converged at, or ``None``.
    #[getter]
    fn energy_tolerance(&self) -> Option<f64> {
        self.inner.energy_tolerance
    }

    /// The largest number of force evaluations, or ``None``.
    #[getter]
    fn max_evaluations(&self) -> Option<u64> {
        self.inner.max_evaluations
    }
}

/// A stretch of molecular dynamics.
///
/// Parameters
/// ----------
/// name : str
///     The stage's name, unique in its simulation (``[A-Za-z0-9_-]+``; it
///     names the stage's files).
/// n_steps : int
///     The number of time steps.
/// timestep : float
///     The time step.
/// thermostat : Thermostat, optional
///     The thermostat; none integrates at constant energy.
/// barostat : Barostat, optional
///     The barostat; none keeps the volume.
/// constraints : str
///     What is held rigid: ``"none"``, ``"h-bonds"``, ``"all-bonds"`` or
///     ``"h-angles"``.
/// velocities : Velocities, optional
///     Velocities drawn at the start of the stage; none keeps those the
///     stage before it left (zero for the first).
/// trajectory_every : int, optional
///     Write the coordinates every this many steps.
/// thermo_every : int, optional
///     Write the thermodynamic quantities every this many steps.
///
/// Raises
/// ------
/// ValueError
///     Unknown constraints.
#[pyclass(
    module = "molpy.simulation",
    name = "Dynamics",
    frozen,
    skip_from_py_object
)]
pub struct PyDynamics {
    pub(crate) inner: Dynamics,
}

#[pymethods]
impl PyDynamics {
    #[new]
    #[pyo3(signature = (
        name,
        n_steps,
        timestep,
        *,
        thermostat = None,
        barostat = None,
        constraints = "none",
        velocities = None,
        trajectory_every = None,
        thermo_every = None,
    ))]
    #[allow(clippy::too_many_arguments, reason = "Public Python keyword arguments")]
    fn new(
        name: String,
        n_steps: u64,
        timestep: f64,
        thermostat: Option<PyThermostat>,
        barostat: Option<PyBarostat>,
        constraints: &str,
        velocities: Option<PyVelocities>,
        trajectory_every: Option<u64>,
        thermo_every: Option<u64>,
    ) -> PyResult<Self> {
        let mut inner = Dynamics::new(name, n_steps, timestep);
        inner.thermostat = thermostat.map(Into::into);
        inner.barostat = barostat.map(Into::into);
        inner.constraints = Constraints::parse(constraints).map_err(PyValueError::new_err)?;
        inner.velocities = velocities.map(Into::into);
        inner.trajectory_every = trajectory_every;
        inner.thermo_every = thermo_every;
        Ok(Self { inner })
    }

    /// The stage's name.
    #[getter]
    fn name(&self) -> &str {
        &self.inner.name
    }

    /// The number of time steps.
    #[getter]
    fn n_steps(&self) -> u64 {
        self.inner.n_steps
    }

    /// The time step.
    #[getter]
    fn timestep(&self) -> f64 {
        self.inner.timestep
    }

    /// The thermostat, or ``None``.
    #[getter]
    fn thermostat(&self) -> Option<PyThermostat> {
        self.inner.thermostat.map(Into::into)
    }

    /// The barostat, or ``None``.
    #[getter]
    fn barostat(&self) -> Option<PyBarostat> {
        self.inner.barostat.map(Into::into)
    }

    /// What is held rigid.
    #[getter]
    fn constraints(&self) -> &'static str {
        self.inner.constraints.name()
    }

    /// The velocities drawn at the start, or ``None``.
    #[getter]
    fn velocities(&self) -> Option<PyVelocities> {
        self.inner.velocities.map(Into::into)
    }

    /// The trajectory interval in steps, or ``None``.
    #[getter]
    fn trajectory_every(&self) -> Option<u64> {
        self.inner.trajectory_every
    }

    /// The thermodynamic output interval in steps, or ``None``.
    #[getter]
    fn thermo_every(&self) -> Option<u64> {
        self.inner.thermo_every
    }
}

/// What to simulate: stages run in order, every value in one unit preset.
///
/// Parameters
/// ----------
/// units : str
///     The unit preset every value is in: ``"real"``, ``"metal"``,
///     ``"si"``, ``"cgs"``, ``"electron"``, ``"lj"``, ``"micro"``,
///     ``"nano"`` or ``"openmm"``.
/// stages : list[Minimize | Dynamics]
///     At least one stage, uniquely named.
///
/// Raises
/// ------
/// ValueError
///     An unknown preset, no stage, a repeated or malformed stage name, or a
///     value out of its domain (a non-positive time step, a Monte Carlo or
///     C-rescale barostat without a thermostat, …).
/// TypeError
///     A stage that is neither :class:`Minimize` nor :class:`Dynamics`.
#[pyclass(module = "molpy.simulation", name = "Simulation", frozen)]
pub struct PySimulation {
    pub(crate) inner: Simulation,
}

#[pymethods]
impl PySimulation {
    #[new]
    fn new(units: &str, stages: Vec<Bound<'_, PyAny>>) -> PyResult<Self> {
        let stages = stages
            .iter()
            .map(stage_from_py)
            .collect::<PyResult<Vec<_>>>()?;
        Simulation::new(units, stages)
            .map(|inner| Self { inner })
            .map_err(PyValueError::new_err)
    }

    /// The unit preset.
    #[getter]
    fn units(&self) -> &str {
        self.inner.units()
    }

    /// The stages, in order.
    #[getter]
    fn stages(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        self.inner
            .stages()
            .iter()
            .map(|s| stage_to_py(py, s))
            .collect()
    }

    /// The stage named ``name``.
    ///
    /// Raises
    /// ------
    /// KeyError
    ///     No stage has that name.
    fn stage(&self, py: Python<'_>, name: &str) -> PyResult<Py<PyAny>> {
        let stage = self
            .inner
            .stage(name)
            .ok_or_else(|| PyKeyError::new_err(format!("the simulation has no stage `{name}`")))?;
        stage_to_py(py, stage)
    }
}

fn stage_from_py(stage: &Bound<'_, PyAny>) -> PyResult<Stage> {
    if let Ok(m) = stage.cast::<PyMinimize>() {
        return Ok(m.get().inner.clone().into());
    }
    if let Ok(d) = stage.cast::<PyDynamics>() {
        return Ok(d.get().inner.clone().into());
    }
    Err(PyTypeError::new_err(format!(
        "a stage is a Minimize or a Dynamics, got {}",
        stage.get_type().name()?
    )))
}

fn stage_to_py(py: Python<'_>, stage: &Stage) -> PyResult<Py<PyAny>> {
    Ok(match stage {
        Stage::Minimize(m) => Py::new(py, PyMinimize { inner: m.clone() })?.into_any(),
        Stage::Dynamics(d) => Py::new(py, PyDynamics { inner: d.clone() })?.into_any(),
    })
}

/// Register the `molrs::simulation` classes on the native module.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyThermostat>()?;
    m.add_class::<PyBarostat>()?;
    m.add_class::<PyForceTolerance>()?;
    m.add_class::<PyVelocities>()?;
    m.add_class::<PyMinimize>()?;
    m.add_class::<PyDynamics>()?;
    m.add_class::<PySimulation>()?;
    Ok(())
}
