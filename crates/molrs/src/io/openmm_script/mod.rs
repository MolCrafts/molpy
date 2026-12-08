//! The OpenMM Python script of a [`Simulation`]: the simulation codec for
//! OpenMM.
//!
//! OpenMM has no input file of its own: a simulation is a Python program
//! against its API. [`OpenmmScriptWriter`] writes that program — it reads the
//! structure (PDB, [`write_pdb`](crate::io::write_pdb)) and the force field
//! ([`OpenmmXmlWriter`](crate::io::openmm_xml::OpenmmXmlWriter)'s
//! `write_system`), runs every stage, and writes the final structure as PDB.

use std::fmt::Write as _;

use crate::core::{Frame, PresetDim, UnitPreset};
use crate::ff::forcefield::ForceField;
use crate::ff::ir::CoulombRange;
use crate::io::Sink;
use crate::io::simulation_codec::{
    Periodicity, as_norm, n_atoms, periodicity, refuse, refuse_switched_pairs,
};
use crate::io::writer::{ForceFieldWriteError, put_text};
use crate::op::F;
use crate::simulation::{
    Barostat, Constraints, Dynamics, Minimize, Minimizer, Simulation, Stage, Thermostat,
};

const ENGINE: &str = "OpenMM";

/// The time step of the integrator a minimisation's `Simulation` needs and
/// never steps.
const MINIMIZE_TIMESTEP_PS: F = 0.001;

/// Writes the OpenMM Python script of a [`Simulation`].
///
/// Each stage builds its own `System` (its constraints and barostat are the
/// stage's) and `Simulation`, starts from the positions, velocities and box
/// the stage before it left, and leaves its own; the last state is written to
/// the final PDB. Every number is converted from the simulation's units into
/// OpenMM's (nm, ps, K, bar, kJ/mol) and written with its unit.
///
/// The nonbonded method is the force field's: `PME` for a long-range Coulomb
/// style, `CutoffPeriodic` for a cut-off one (`CutoffNonPeriodic` without a
/// periodic box, `NoCutoff` for an infinite cutoff), at the cutoff its pair
/// styles state. OpenMM's cut-off Coulomb is a reaction field; the script
/// sets its dielectric to 1, which leaves the force a plain truncated
/// Coulomb (the potential shifted to zero at the cutoff).
///
/// What OpenMM cannot state is refused by name
/// ([`IrError::NoEngineForm`](crate::ff::ir::IrError::NoEngineForm)) before
/// anything is written:
///
/// | simulation | OpenMM |
/// |---|---|
/// | [`Minimizer`] `lbfgs` | `minimizeEnergy`; the others are refused |
/// | [`ForceTolerance`](crate::simulation::ForceTolerance) `norm` / `rms` | `tolerance = norm/√N` (`rms·√3`); `max-atom` is refused |
/// | an energy tolerance, an evaluation budget | refused |
/// | no thermostat | `VerletIntegrator` |
/// | [`Thermostat::Langevin`] | `LangevinMiddleIntegrator(T, γ, dt)` |
/// | [`Thermostat::NoseHoover`] | `NoseHooverIntegrator(T, 1/τ, dt, n)` |
/// | [`Thermostat::VRescale`] | refused |
/// | [`Barostat::MonteCarlo`] | `MonteCarloBarostat(P, T, f)` (it scales molecules as rigid bodies, OpenMM's default) |
/// | [`Barostat::Berendsen`], [`Barostat::CRescale`], [`Barostat::Mtk`] | refused |
/// | [`Constraints`] | `constraints = None` / `HBonds` / `AllBonds` / `HAngles`, `rigidWater = False`, then the constraints applied to the starting state |
///
/// OpenMM's `minimizeEnergy` stops when `|F|/√N` — the root mean square of
/// the per-atom force lengths over its `N` particles — falls below its
/// tolerance (its source, `CommonMinimizeKernel`, tests `|F| ≤ tol·√N`; its
/// documentation's "RMS of all force components" is `√3` stricter), so a
/// 2-norm `ν` is written as `ν/√N` and an RMS component `r` as `r·√3`.
/// `setVelocitiesToTemperature` draws velocities at the temperature without
/// rescaling them to it or removing the centre-of-mass motion, unlike LAMMPS
/// and GROMACS. A CHARMM-switched pair style (`inner`) is refused: OpenMM's
/// switch is another polynomial.
///
/// ```
/// use molrs::core::{Block, Cell, Frame, SimBox};
/// use molrs::ff::forcefield::ForceField;
/// use molrs::ff::ir::Params;
/// use molrs::op::F;
/// use ndarray::array;
///
/// // Two argon atoms in a 30 Å periodic cube, under a 10 Å Lennard-Jones.
/// let mut atoms = Block::new();
/// for (key, values) in [("x", array![0.0 as F, 3.8]), ("y", array![0.0, 0.0]), ("z", array![0.0, 0.0])] {
///     atoms.insert(key, values.into_dyn(), None).unwrap();
/// }
/// atoms.insert("type", array!["Ar".to_string(), "Ar".into()].into_dyn(), None).unwrap();
/// let mut frame = Frame::new();
/// frame.insert("atoms", atoms);
/// frame.simbox = Some(SimBox::new(Cell::Lengths([30.0; 3]), [0.0; 3], [true; 3]).unwrap());
/// let mut ff = ForceField::new("argon");
/// ff.set_units("real");
/// ff.def_style("pair", "lj/cut", Params::from_iter([("cutoff", 10.0)])).unwrap();
///
/// use molrs::io::openmm_script::OpenmmScriptWriter;
/// use molrs::simulation::{Dynamics, Simulation, Thermostat};
///
/// // In OpenMM's own units: ps, K, ps⁻¹.
/// let mut bath = Dynamics::new("bath", 1000, 0.002);
/// bath.thermostat = Some(Thermostat::Langevin { temperature: 85.0, friction: 1.0, seed: 7 });
/// let simulation = Simulation::new("openmm", vec![bath.into()])?;
///
/// let mut script = Vec::new();
/// OpenmmScriptWriter::new("argon.pdb", "argon.xml").write(&mut script, &simulation, &ff, &frame)?;
/// let script = String::from_utf8(script)?;
/// assert!(script.contains(
///     "openmm.LangevinMiddleIntegrator(85*unit.kelvin, 1/unit.picosecond, 0.002*unit.picoseconds)"
/// ));
/// assert!(script.contains("nonbondedMethod=app.CutoffPeriodic, nonbondedCutoff=1*unit.nanometers"));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Debug)]
pub struct OpenmmScriptWriter {
    pdb_file: String,
    forcefield_file: String,
    final_file: String,
    platform: Option<String>,
}

impl OpenmmScriptWriter {
    /// A script that reads `pdb_file` and `forcefield_file` (file names
    /// relative to where it runs), lets OpenMM choose the platform, and
    /// writes the final structure to `final.pdb`.
    pub fn new(pdb_file: impl Into<String>, forcefield_file: impl Into<String>) -> Self {
        Self {
            pdb_file: pdb_file.into(),
            forcefield_file: forcefield_file.into(),
            final_file: "final.pdb".to_owned(),
            platform: None,
        }
    }

    /// The OpenMM platform to run on (`"CUDA"`, `"OpenCL"`, `"CPU"`,
    /// `"Reference"`); by default OpenMM chooses the fastest available.
    pub fn with_platform(mut self, platform: impl Into<String>) -> Self {
        self.platform = Some(platform.into());
        self
    }

    /// The PDB the final structure is written to (default `final.pdb`).
    pub fn with_final_pdb(mut self, file: impl Into<String>) -> Self {
        self.final_file = file.into();
        self
    }

    /// Write the script of `simulation` for `frame` under `ff` into `sink`.
    ///
    /// # Errors
    ///
    /// What OpenMM cannot state, by name (see the type's table); a force
    /// field without a cutoff, with different Coulomb and dispersion
    /// cutoffs, or whose units cannot be converted to nanometres; a frame
    /// without atoms; and the sink's OS error. Nothing is written on an
    /// error.
    pub fn write<'a>(
        &self,
        sink: impl Into<Sink<'a>>,
        simulation: &Simulation,
        ff: &ForceField,
        frame: &Frame,
    ) -> Result<(), ForceFieldWriteError> {
        put_text(sink.into(), &self.text(simulation, ff, frame)?)
    }

    fn text(
        &self,
        simulation: &Simulation,
        ff: &ForceField,
        frame: &Frame,
    ) -> Result<String, ForceFieldWriteError> {
        let periodicity = periodicity(frame, ENGINE)?;
        let script = Script {
            simulation,
            to: UnitPreset::openmm(),
            periodicity,
            n_atoms: n_atoms(frame)?,
            nonbonded: nonbonded_method(ff, periodicity)?,
            with_platform: self.platform.is_some(),
        };
        let mut stages = Vec::new();
        for stage in simulation.stages() {
            let block = match stage {
                Stage::Minimize(stage) => script.minimize(stage),
                Stage::Dynamics(stage) => script.dynamics(stage),
            }
            .map_err(|e| e.context(format!("stage `{}`", stage.name())))?;
            stages.push(block);
        }

        let names: Vec<&str> = simulation.stages().iter().map(Stage::name).collect();
        let mut out = String::new();
        writeln!(
            out,
            "\"\"\"OpenMM simulation written by molrs: stages {}.\"\"\"",
            names.join(", ")
        )
        .ok();
        writeln!(out, "import openmm").ok();
        writeln!(out, "from openmm import unit").ok();
        writeln!(out, "from openmm import app").ok();
        writeln!(out).ok();
        writeln!(out, "pdb = app.PDBFile({})", py_str(&self.pdb_file)).ok();
        writeln!(
            out,
            "forcefield = app.ForceField({})",
            py_str(&self.forcefield_file)
        )
        .ok();
        if let Some(platform) = &self.platform {
            writeln!(
                out,
                "platform = openmm.Platform.getPlatformByName({})",
                py_str(platform)
            )
            .ok();
        }
        for block in stages {
            out.push('\n');
            out.push_str(&block);
        }
        writeln!(out).ok();
        writeln!(out, "# the final structure").ok();
        writeln!(out, "topology = pdb.topology").ok();
        if script.periodicity == Periodicity::Periodic {
            writeln!(
                out,
                "topology.setPeriodicBoxVectors(state.getPeriodicBoxVectors())"
            )
            .ok();
        }
        writeln!(
            out,
            "with open({}, \"w\", encoding=\"utf-8\") as handle:",
            py_str(&self.final_file)
        )
        .ok();
        writeln!(
            out,
            "    app.PDBFile.writeFile(topology, state.getPositions(), handle)"
        )
        .ok();
        Ok(out)
    }
}

/// The `createSystem` nonbonded arguments the force field states.
struct Nonbonded {
    /// `app.PME`, `app.CutoffPeriodic`, …
    method: &'static str,
    /// The cutoff (nm), `None` for `NoCutoff`.
    cutoff_nm: Option<F>,
    /// Whether the cut-off Coulomb's reaction-field dielectric is set to 1.
    plain_cutoff: bool,
}

fn nonbonded_method(
    ff: &ForceField,
    periodicity: Periodicity,
) -> Result<Nonbonded, ForceFieldWriteError> {
    refuse_switched_pairs(ff, ENGINE)?;
    let stated = ff.nonbonded(Some("nanometer"))?;
    let cutoff = match (stated.coulomb_cutoff, stated.vdw_cutoff) {
        (None, None) => {
            return Err(refuse(
                ENGINE,
                "cutoff",
                "unstated",
                "the force field's pair styles state no cutoff: set `cutoff` on them",
            ));
        }
        (Some(c), Some(v)) if c != v => {
            return Err(refuse(
                ENGINE,
                "cutoff",
                "unequal",
                format!(
                    "OpenMM's createSystem takes one nonbonded cutoff, and the force field states \
                     {c} nm for Coulomb and {v} nm for dispersion"
                ),
            ));
        }
        (c, v) => c.or(v).expect("one is stated"),
    };
    if !cutoff.is_finite() {
        if periodicity == Periodicity::Periodic {
            return Err(refuse(
                ENGINE,
                "cutoff",
                "infinite",
                "the force field prices every pair, which a periodic system cannot (it has \
                 infinitely many images); state a finite cutoff",
            ));
        }
        if stated.coulomb == Some(CoulombRange::Long) {
            return Err(refuse(
                ENGINE,
                "coulomb",
                "long-range",
                "a long-range Coulomb solver needs a periodic box, and the frame has none",
            ));
        }
        return Ok(Nonbonded {
            method: "app.NoCutoff",
            cutoff_nm: None,
            plain_cutoff: false,
        });
    }
    let (method, plain_cutoff) = match (stated.coulomb, periodicity) {
        (Some(CoulombRange::Long), Periodicity::Periodic) => ("app.PME", false),
        (Some(CoulombRange::Long), Periodicity::Free) => {
            return Err(refuse(
                ENGINE,
                "coulomb",
                "long-range",
                "a long-range Coulomb solver needs a periodic box, and the frame has none",
            ));
        }
        (_, Periodicity::Periodic) => ("app.CutoffPeriodic", true),
        (_, Periodicity::Free) => ("app.CutoffNonPeriodic", true),
    };
    Ok(Nonbonded {
        method,
        cutoff_nm: Some(cutoff),
        plain_cutoff,
    })
}

/// What every stage of one script is written against.
struct Script<'s> {
    simulation: &'s Simulation,
    to: UnitPreset,
    periodicity: Periodicity,
    n_atoms: usize,
    nonbonded: Nonbonded,
    with_platform: bool,
}

impl Script<'_> {
    fn factor(&self, dim: PresetDim) -> Result<F, ForceFieldWriteError> {
        Ok(self.simulation.factor_to(&self.to, dim)?)
    }

    /// The lines that build the stage's `System` under `constraints`.
    fn system(&self, constraints: Constraints) -> String {
        let constraints = match constraints {
            Constraints::None => "None",
            Constraints::HBonds => "app.HBonds",
            Constraints::AllBonds => "app.AllBonds",
            Constraints::HAngles => "app.HAngles",
        };
        let cutoff = match self.nonbonded.cutoff_nm {
            Some(r) => format!(" nonbondedCutoff={r}*unit.nanometers,"),
            None => String::new(),
        };
        let mut out = format!(
            "system = forcefield.createSystem(pdb.topology, nonbondedMethod={},{cutoff} \
             constraints={constraints}, rigidWater=False)\n",
            self.nonbonded.method
        );
        if self.nonbonded.plain_cutoff {
            out.push_str(
                "for force in system.getForces():\n    \
                 if isinstance(force, openmm.NonbondedForce):\n        \
                 force.setReactionFieldDielectric(1.0)\n",
            );
        }
        out
    }

    /// The lines that build the `Simulation` and give it the state the stage
    /// before it left (the PDB's positions for the first), constrained when
    /// the stage holds anything rigid.
    fn simulation(&self, first: bool, constraints: Constraints) -> String {
        let platform = if self.with_platform { ", platform" } else { "" };
        let mut out =
            format!("simulation = app.Simulation(pdb.topology, system, integrator{platform})\n");
        if first {
            out.push_str("simulation.context.setPositions(pdb.positions)\n");
        } else {
            if self.periodicity == Periodicity::Periodic {
                out.push_str(
                    "simulation.context.setPeriodicBoxVectors(*state.getPeriodicBoxVectors())\n",
                );
            }
            out.push_str("simulation.context.setPositions(state.getPositions())\n");
            out.push_str("simulation.context.setVelocities(state.getVelocities())\n");
        }
        if constraints != Constraints::None {
            out.push_str(
                "simulation.context.applyConstraints(integrator.getConstraintTolerance())\n\
                 simulation.context.applyVelocityConstraints(integrator.getConstraintTolerance())\n",
            );
        }
        out
    }

    fn is_first(&self, name: &str) -> bool {
        self.simulation.stages().first().map(Stage::name) == Some(name)
    }

    fn minimize(&self, stage: &Minimize) -> Result<String, ForceFieldWriteError> {
        if stage.minimizer != Minimizer::Lbfgs {
            return Err(refuse(
                ENGINE,
                "minimizer",
                stage.minimizer.name(),
                "OpenMM's one minimiser is L-BFGS",
            ));
        }
        let Some(norm) = as_norm(stage.tolerance, self.n_atoms) else {
            return Err(refuse(
                ENGINE,
                "force tolerance",
                stage.tolerance.name(),
                "OpenMM's minimizeEnergy stops on the 2-norm of the force (norm or rms)",
            ));
        };
        if stage.energy_tolerance.is_some() {
            return Err(refuse(
                ENGINE,
                "energy tolerance",
                "relative energy change",
                "OpenMM's minimizeEnergy stops on the force and the iteration count alone",
            ));
        }
        if stage.max_evaluations.is_some() {
            return Err(refuse(
                ENGINE,
                "evaluation budget",
                "max_evaluations",
                "OpenMM's minimizeEnergy has no budget of force evaluations",
            ));
        }
        let max_iterations = i32::try_from(stage.max_iterations).map_err(|_| {
            format!(
                "max_iterations {} exceeds OpenMM's largest, {}",
                stage.max_iterations,
                i32::MAX
            )
        })?;
        // OpenMM tests |F| <= tolerance·√N.
        let tolerance = norm / (self.n_atoms as F).sqrt() * self.factor(PresetDim::Force)?;
        let mut out = format!(
            "# stage {}: minimisation ({})\n",
            stage.name,
            stage.minimizer.name()
        );
        out.push_str(&self.system(Constraints::None));
        writeln!(
            out,
            "integrator = openmm.VerletIntegrator({MINIMIZE_TIMESTEP_PS}*unit.picoseconds)"
        )
        .ok();
        out.push_str(&self.simulation(self.is_first(&stage.name), Constraints::None));
        writeln!(
            out,
            "simulation.minimizeEnergy(tolerance={tolerance}*unit.kilojoules_per_mole/unit.nanometer, \
             maxIterations={max_iterations})"
        )
        .ok();
        out.push_str(
            "state = simulation.context.getState(getPositions=True, getVelocities=True)\n",
        );
        Ok(out)
    }

    fn dynamics(&self, stage: &Dynamics) -> Result<String, ForceFieldWriteError> {
        let time = self.factor(PresetDim::Time)?;
        let temperature = self.factor(PresetDim::Temperature)?;
        let pressure = self.factor(PresetDim::Pressure)?;
        let dt = stage.timestep * time;

        let integrator = match stage.thermostat {
            None => format!("integrator = openmm.VerletIntegrator({dt}*unit.picoseconds)\n"),
            Some(Thermostat::Langevin {
                temperature: t,
                friction,
                seed,
            }) => format!(
                "integrator = openmm.LangevinMiddleIntegrator({}*unit.kelvin, {}/unit.picosecond, \
                 {dt}*unit.picoseconds)\nintegrator.setRandomNumberSeed({})\n",
                t * temperature,
                friction / time,
                openmm_seed("seed", seed)?
            ),
            Some(Thermostat::NoseHoover {
                temperature: t,
                tau,
                chain_length,
            }) => format!(
                "integrator = openmm.NoseHooverIntegrator({}*unit.kelvin, {}/unit.picosecond, \
                 {dt}*unit.picoseconds, {chain_length})\n",
                t * temperature,
                1.0 / (tau * time)
            ),
            Some(thermostat @ Thermostat::VRescale { .. }) => {
                return Err(refuse(
                    ENGINE,
                    "thermostat",
                    thermostat.name(),
                    "OpenMM has no stochastic velocity-rescaling integrator",
                ));
            }
        };
        let barostat = match stage.barostat {
            None => String::new(),
            Some(Barostat::MonteCarlo {
                pressure: p,
                frequency,
                seed,
            }) => {
                if self.periodicity == Periodicity::Free {
                    return Err(refuse(
                        ENGINE,
                        "barostat",
                        "monte-carlo",
                        "pressure coupling needs a periodic box, and the frame has none",
                    ));
                }
                let t = stage
                    .thermostat
                    .as_ref()
                    .expect("a Simulation gives a Monte Carlo barostat a thermostat")
                    .temperature();
                let frequency = i32::try_from(frequency)
                    .map_err(|_| format!("barostat frequency {frequency} exceeds {}", i32::MAX))?;
                format!(
                    "barostat = openmm.MonteCarloBarostat({}*unit.bar, {}*unit.kelvin, {frequency})\n\
                     barostat.setRandomNumberSeed({})\nsystem.addForce(barostat)\n",
                    p * pressure,
                    t * temperature,
                    openmm_seed("seed", seed)?
                )
            }
            Some(barostat) => {
                return Err(refuse(
                    ENGINE,
                    "barostat",
                    barostat.name(),
                    "OpenMM's barostats are Monte Carlo ones",
                ));
            }
        };

        let mut out = format!("# stage {}: dynamics\n", stage.name);
        out.push_str(&self.system(stage.constraints));
        out.push_str(&barostat);
        out.push_str(&integrator);
        out.push_str(&self.simulation(self.is_first(&stage.name), stage.constraints));
        if let Some(velocities) = stage.velocities {
            writeln!(
                out,
                "simulation.context.setVelocitiesToTemperature({}*unit.kelvin, {})",
                velocities.temperature * temperature,
                openmm_seed("velocities.seed", velocities.seed)?
            )
            .ok();
        }
        if let Some(every) = stage.trajectory_every {
            writeln!(
                out,
                "simulation.reporters.append(app.DCDReporter({}, {every}))",
                py_str(&format!("{}.dcd", stage.name))
            )
            .ok();
        }
        if let Some(every) = stage.thermo_every {
            writeln!(
                out,
                "simulation.reporters.append(app.StateDataReporter({}, {every}, step=True, \
                 time=True, potentialEnergy=True, kineticEnergy=True, totalEnergy=True, \
                 temperature=True, volume=True, density=True))",
                py_str(&format!("{}.csv", stage.name))
            )
            .ok();
        }
        writeln!(out, "simulation.step({})", stage.n_steps).ok();
        out.push_str(
            "state = simulation.context.getState(getPositions=True, getVelocities=True)\n",
        );
        Ok(out)
    }
}

/// `s` as a Python string literal.
fn py_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// `seed` when OpenMM takes it as a fixed seed: a positive 32-bit `int`
/// (OpenMM reads `0` as "choose a seed", which no reproducible run asks).
fn openmm_seed(field: &str, seed: u64) -> Result<u64, ForceFieldWriteError> {
    if (1..=i32::MAX as u64).contains(&seed) {
        Ok(seed)
    } else {
        Err(format!(
            "{field} {seed}: OpenMM takes a fixed seed from 1 to {}",
            i32::MAX
        )
        .into())
    }
}

#[cfg(test)]
mod tests;
