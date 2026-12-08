//! The engine input writers of `molpy.io`, each `molrs::io`'s class of the
//! same name: a [`molpy.simulation.Simulation`](crate::simulation) written in
//! one engine's spelling, for one frame under one force field.
//!
//! | class | Python module |
//! |---|---|
//! | `LammpsInputWriter` | `molpy.io.lammps` |
//! | `GromacsMdpWriter` | `molpy.io.gromacs` |
//! | `OpenmmScriptWriter` | `molpy.io.openmm_script` |
//!
//! What an engine cannot state is refused before anything is written, as the
//! typed IR refusal's subclass ([`crate::ff::ir::writer_err`]).

use molrs::io::writer::ForceFieldWriteError;
use pyo3::exceptions::{PyIOError, PyValueError};
use pyo3::prelude::*;

use super::PySink;
use crate::core::frame::PyFrame;
use crate::ff::forcefield::PyForceField;
use crate::simulation::PySimulation;

/// A simulation writer's error: a refusal as the typed IR refusal's
/// subclass (else ``ValueError``), the sink's OS failure as ``OSError``.
fn write_error(e: ForceFieldWriteError) -> PyErr {
    match e.kind() {
        std::io::ErrorKind::InvalidData | std::io::ErrorKind::InvalidInput => {
            crate::ff::ir::writer_err(e)
        }
        _ if e.ir().is_some() => crate::ff::ir::writer_err(e),
        _ => PyIOError::new_err(e.to_string()),
    }
}

/// The LAMMPS input script of a simulation —
/// ``molrs::io::lammps::LammpsInputWriter``.
///
/// The script reads ``data_file`` (:func:`molpy.io.write_lammps_data`) and
/// includes ``settings_file`` (:class:`LammpsForcefieldWriter` with
/// ``skip_units=True``), runs every stage, and writes the final state to
/// ``final_data``. Write the three with the same ``units`` and atom style.
///
/// Parameters
/// ----------
/// data_file : str
///     The data file's name, as LAMMPS will find it.
/// settings_file : str
///     The force-field include's name, as LAMMPS will find it.
/// units : str
///     The script's unit style: ``"real"``, ``"metal"`` or ``"lj"``.
/// atom_style : str, optional
///     The ``atom_style``; the one the frame's columns hold when omitted.
/// kspace_style : str, optional
///     The long-range solver line without the command (default
///     ``"pppm 1.0e-4"``), for a force field whose Coulomb is long-range.
/// final_data : str
///     The data file the final state is written to.
///
/// Raises
/// ------
/// ValueError
///     If ``units`` is no LAMMPS unit style.
#[pyclass(module = "molpy.io.lammps", name = "LammpsInputWriter", frozen)]
pub struct PyLammpsInputWriter {
    inner: molrs::io::lammps::LammpsInputWriter,
}

#[pymethods]
impl PyLammpsInputWriter {
    #[new]
    #[pyo3(signature = (
        data_file,
        settings_file,
        *,
        units = "real",
        atom_style = None,
        kspace_style = None,
        final_data = "final.data",
    ))]
    fn new(
        data_file: String,
        settings_file: String,
        units: &str,
        atom_style: Option<String>,
        kspace_style: Option<String>,
        final_data: &str,
    ) -> PyResult<Self> {
        let units =
            molrs::io::lammps::parse_lammps_units_style(units).map_err(PyValueError::new_err)?;
        let mut inner = molrs::io::lammps::LammpsInputWriter::new(data_file, settings_file)
            .with_units(units)
            .with_final_data(final_data);
        if let Some(style) = atom_style {
            inner = inner.with_atom_style(style);
        }
        if let Some(line) = kspace_style {
            inner = inner.with_kspace_style(line);
        }
        Ok(Self { inner })
    }

    /// Write the script of ``simulation`` for ``frame`` under ``forcefield``.
    ///
    /// Parameters
    /// ----------
    /// sink : os.PathLike | bytearray
    ///     The file, or a buffer that then holds exactly its bytes.
    /// simulation : molpy.simulation.Simulation
    ///     What to run.
    /// forcefield : ForceField
    ///     The force field (its pair styles' Coulomb range and cutoffs).
    /// frame : Frame
    ///     The system (its box and atom columns).
    ///
    /// Raises
    /// ------
    /// molpy.ff.ir.NoEngineFormError
    ///     What LAMMPS cannot state, by name; nothing is written then.
    /// ValueError
    ///     Units that cannot be converted, an atom style the frame does not
    ///     hold, a frame without atoms, a value out of LAMMPS's range.
    /// OSError
    ///     If the file cannot be written.
    fn write(
        &self,
        sink: PySink<'_>,
        simulation: &PySimulation,
        forcefield: &PyForceField,
        frame: &PyFrame,
    ) -> PyResult<()> {
        frame.with_frame(|f| {
            sink.put(
                |s| self.inner.write(s, &simulation.inner, &forcefield.inner, f),
                write_error,
            )
        })?
    }
}

/// The GROMACS run parameters (``.mdp``) of one stage of a simulation —
/// ``molrs::io::gromacs::GromacsMdpWriter``.
///
/// GROMACS runs a stage per ``grompp`` + ``mdrun``; each stage's ``.mdp``
/// is written alone. The nonbonded settings are the force field's.
#[pyclass(module = "molpy.io.gromacs", name = "GromacsMdpWriter", frozen)]
pub struct PyGromacsMdpWriter {
    inner: molrs::io::gromacs::GromacsMdpWriter,
}

#[pymethods]
impl PyGromacsMdpWriter {
    #[new]
    fn new() -> Self {
        Self {
            inner: molrs::io::gromacs::GromacsMdpWriter::new(),
        }
    }

    /// Write the ``.mdp`` of ``simulation``'s stage ``stage`` for ``frame``
    /// under ``forcefield``.
    ///
    /// Parameters
    /// ----------
    /// sink : os.PathLike | bytearray
    ///     The file, or a buffer that then holds exactly its bytes.
    /// simulation : molpy.simulation.Simulation
    ///     What to run.
    /// stage : str
    ///     The stage's name.
    /// forcefield : ForceField
    ///     The force field (its pair styles' Coulomb range and cutoffs).
    /// frame : Frame
    ///     The system (its box and charges).
    ///
    /// Raises
    /// ------
    /// molpy.ff.ir.NoEngineFormError
    ///     What GROMACS cannot state, by name; nothing is written then.
    /// ValueError
    ///     No stage of that name, units that cannot be converted.
    /// OSError
    ///     If the file cannot be written.
    fn write(
        &self,
        sink: PySink<'_>,
        simulation: &PySimulation,
        stage: &str,
        forcefield: &PyForceField,
        frame: &PyFrame,
    ) -> PyResult<()> {
        frame.with_frame(|f| {
            sink.put(
                |s| {
                    self.inner
                        .write(s, &simulation.inner, stage, &forcefield.inner, f)
                },
                write_error,
            )
        })?
    }

    fn __repr__(&self) -> &'static str {
        "GromacsMdpWriter()"
    }
}

/// The OpenMM Python script of a simulation —
/// ``molrs::io::openmm_script::OpenmmScriptWriter``.
///
/// The script reads the structure from ``pdb_file``
/// (:func:`molpy.io.write_pdb`) and the force field from ``forcefield_file``
/// (:meth:`OpenmmXmlWriter.write_system`), runs every stage, and writes the
/// final structure to ``final_pdb``.
///
/// Parameters
/// ----------
/// pdb_file : str
///     The structure's name, as the script will find it.
/// forcefield_file : str
///     The force-field XML's name, as the script will find it.
/// platform : str, optional
///     The OpenMM platform (``"CUDA"``, ``"OpenCL"``, ``"CPU"``,
///     ``"Reference"``); OpenMM chooses when omitted.
/// final_pdb : str
///     The PDB the final structure is written to.
#[pyclass(module = "molpy.io.openmm_script", name = "OpenmmScriptWriter", frozen)]
pub struct PyOpenmmScriptWriter {
    inner: molrs::io::openmm_script::OpenmmScriptWriter,
}

#[pymethods]
impl PyOpenmmScriptWriter {
    #[new]
    #[pyo3(signature = (pdb_file, forcefield_file, *, platform = None, final_pdb = "final.pdb"))]
    fn new(
        pdb_file: String,
        forcefield_file: String,
        platform: Option<String>,
        final_pdb: &str,
    ) -> Self {
        let mut inner =
            molrs::io::openmm_script::OpenmmScriptWriter::new(pdb_file, forcefield_file)
                .with_final_pdb(final_pdb);
        if let Some(platform) = platform {
            inner = inner.with_platform(platform);
        }
        Self { inner }
    }

    /// Write the script of ``simulation`` for ``frame`` under ``forcefield``.
    ///
    /// Parameters
    /// ----------
    /// sink : os.PathLike | bytearray
    ///     The file, or a buffer that then holds exactly its bytes.
    /// simulation : molpy.simulation.Simulation
    ///     What to run.
    /// forcefield : ForceField
    ///     The force field (its pair styles' Coulomb range and cutoffs).
    /// frame : Frame
    ///     The system (its box and atoms).
    ///
    /// Raises
    /// ------
    /// molpy.ff.ir.NoEngineFormError
    ///     What OpenMM cannot state, by name; nothing is written then.
    /// ValueError
    ///     Units that cannot be converted, a frame without atoms, a value
    ///     out of OpenMM's range.
    /// OSError
    ///     If the file cannot be written.
    fn write(
        &self,
        sink: PySink<'_>,
        simulation: &PySimulation,
        forcefield: &PyForceField,
        frame: &PyFrame,
    ) -> PyResult<()> {
        frame.with_frame(|f| {
            sink.put(
                |s| self.inner.write(s, &simulation.inner, &forcefield.inner, f),
                write_error,
            )
        })?
    }
}

/// Register the engine input writers on the native module.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyLammpsInputWriter>()?;
    m.add_class::<PyGromacsMdpWriter>()?;
    m.add_class::<PyOpenmmScriptWriter>()?;
    Ok(())
}
