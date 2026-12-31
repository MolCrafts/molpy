//! The LAMMPS input script of a [`Simulation`]: the simulation codec for
//! LAMMPS.

use std::fmt::Write as _;

use crate::core::{Frame, PresetDim, UnitPreset, UnitStyle};
use crate::ff::forcefield::ForceField;
use crate::ff::ir::CoulombRange;
use crate::io::Sink;
use crate::io::lammps::data_options::resolve_write_style;
use crate::io::lammps::units::parse_lammps_units_style;
use crate::io::simulation_codec::{Periodicity, as_norm, n_atoms, periodicity, refuse};
use crate::io::writer::{ForceFieldWriteError, put_text};
use crate::op::F;
use crate::simulation::{
    Barostat, Constraints, Dynamics, ForceTolerance, Minimize, Minimizer, Simulation, Stage,
    Thermostat,
};

const ENGINE: &str = "LAMMPS";

/// The long-range solver written when the force field's Coulomb style is
/// long-range and no other is named: PPPM to a relative force accuracy of
/// 10⁻⁴, LAMMPS's usual choice.
const DEFAULT_KSPACE_STYLE: &str = "pppm 1.0e-4";

/// The thermo columns every stage prints: the ones the thermo readers map
/// onto the canonical thermodynamic keys.
const THERMO_STYLE: &str = "thermo_style custom step time temp pe ke etotal press vol density";

/// The largest integer LAMMPS reads where it takes a count (its
/// `utils::inumeric` is a 32-bit `int`).
const LAMMPS_INT_MAX: u64 = i32::MAX as u64;

/// The largest seed of LAMMPS's Marsaglia generator (`RanMars`), which
/// `fix langevin` and `fix temp/csvr` seed with `seed + MPI rank`.
const RAN_MARS_MAX: u64 = 900_000_000;

/// Writes the LAMMPS input script of a [`Simulation`]: the init, the data
/// file and the force-field include, then one block of commands per stage,
/// then a `write_data` of the final state.
///
/// The script names the files it reads — the data file
/// ([`write_lammps_data`](crate::io::write_lammps_data)) and the force-field
/// include ([`LammpsForcefieldWriter`](crate::io::lammps::LammpsForcefieldWriter),
/// written with `skip_units`, since `units` is the script's) — so a caller
/// writes the three with the same units and atom style.
///
/// What is written is the simulation's, translated exactly; what LAMMPS
/// cannot state is refused by name ([`IrError::NoEngineForm`](crate::ff::ir::IrError::NoEngineForm))
/// before anything is written:
///
/// | simulation | LAMMPS |
/// |---|---|
/// | [`Minimizer`] `steepest-descent` / `conjugate-gradient` | `min_style sd` / `cg`; `lbfgs` is refused |
/// | [`ForceTolerance`] `norm` / `rms` | `min_modify norm two`, `ftol` = the 2-norm (`rms·√(3N)`) |
/// | [`ForceTolerance`] `max-atom` | `min_modify norm max` |
/// | no thermostat, no barostat | `fix nve` |
/// | [`Thermostat::Langevin`] | `fix nve` + `fix langevin T T 1/γ seed` |
/// | [`Thermostat::NoseHoover`] | `fix nvt temp T T τ tchain n` |
/// | [`Thermostat::VRescale`] | `fix nve` + `fix temp/csvr T T τ seed` |
/// | [`Barostat::Berendsen`] | `fix press/berendsen iso P P τ modulus B` beside the integrator |
/// | [`Barostat::Mtk`] | `fix npt … iso P P τ` with a Nosé–Hoover thermostat, else `fix nph iso P P τ` |
/// | [`Barostat::CRescale`], [`Barostat::MonteCarlo`] | refused |
/// | [`Constraints`] other than `none` | refused |
///
/// A frame without a periodic box is written shrink-wrapped
/// (`boundary s s s`, all-pairs neighbour search); a barostat or a
/// long-range Coulomb style is refused for it.
///
/// Seeds: `velocity` takes any positive 32-bit integer; `fix langevin` and
/// `fix temp/csvr` seed each MPI rank with `seed + rank`, which LAMMPS caps at
/// 900000000, so a seed above that is refused here and one within the number
/// of ranks of it fails in LAMMPS. `velocity … dist gaussian` rescales the
/// drawn velocities to exactly the temperature after removing the
/// centre-of-mass motion.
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
/// use molrs::io::lammps::LammpsInputWriter;
/// use molrs::simulation::{Dynamics, Simulation, Thermostat};
///
/// let mut bath = Dynamics::new("bath", 1000, 2.0);
/// bath.thermostat = Some(Thermostat::Langevin { temperature: 85.0, friction: 0.01, seed: 7 });
/// let simulation = Simulation::new("real", vec![bath.into()])?;
///
/// let mut script = Vec::new();
/// LammpsInputWriter::new("argon.data", "argon.in.settings")
///     .write(&mut script, &simulation, &ff, &frame)?;
/// let script = String::from_utf8(script)?;
/// // damp = 1/γ = 100 fs.
/// assert!(script.contains("\nfix thermostat all langevin 85 85 100 7\n"));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Debug)]
pub struct LammpsInputWriter {
    data_file: String,
    settings_file: String,
    final_file: String,
    units: &'static str,
    atom_style: Option<String>,
    kspace_style: Option<String>,
}

impl LammpsInputWriter {
    /// A script that reads `data_file` and includes `settings_file` (file
    /// names relative to where LAMMPS runs), in `real` units, the atom style
    /// the frame's columns hold, and writes the final state to `final.data`.
    pub fn new(data_file: impl Into<String>, settings_file: impl Into<String>) -> Self {
        Self {
            data_file: data_file.into(),
            settings_file: settings_file.into(),
            final_file: "final.data".to_owned(),
            units: "real",
            atom_style: None,
            kspace_style: None,
        }
    }

    /// The LAMMPS `units` style of the script (default `"real"`): `real`,
    /// `metal` or `lj`, the styles the data and force-field writers write.
    pub fn with_units(mut self, units: &'static str) -> Self {
        self.units = units;
        self
    }

    /// The `atom_style` (default: the one the frame's atom columns hold,
    /// [`infer_lammps_atom_style`](crate::io::lammps::infer_lammps_atom_style)).
    pub fn with_atom_style(mut self, style: impl Into<String>) -> Self {
        self.atom_style = Some(style.into());
        self
    }

    /// The long-range solver (the `kspace_style` line without the command,
    /// e.g. `"ewald 1.0e-5"`) for a force field whose Coulomb style is
    /// long-range (default `pppm 1.0e-4`). Refused when the force field's
    /// Coulomb is not long-range, where no solver is written.
    pub fn with_kspace_style(mut self, line: impl Into<String>) -> Self {
        self.kspace_style = Some(line.into());
        self
    }

    /// The data file the final state is written to (default `final.data`).
    pub fn with_final_data(mut self, file: impl Into<String>) -> Self {
        self.final_file = file.into();
        self
    }

    /// Write the script of `simulation` for `frame` under `ff` into `sink`.
    ///
    /// # Errors
    ///
    /// What LAMMPS cannot state, by name (see the type's table); units that
    /// are no LAMMPS style or cannot be reached from the simulation's; an
    /// atom style the frame does not hold; a frame without atoms; and the
    /// sink's OS error. Nothing is written on an error.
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
        let units = parse_lammps_units_style(self.units)?;
        let deck = Deck {
            simulation,
            to: UnitPreset::builtin(units)
                .ok_or_else(|| format!("LAMMPS units `{units}` are no unit preset"))?,
            periodicity: periodicity(frame, ENGINE)?,
            n_atoms: n_atoms(frame)?,
        };
        let (atom_style, _) = resolve_write_style(frame, self.atom_style.as_deref())?;
        let kspace = self.kspace_line(ff, deck.periodicity)?;
        let skin = units
            .parse::<UnitStyle>()
            .map_err(|e| e.to_string())?
            .constants()
            .skin;

        let mut out = String::new();
        let names: Vec<&str> = simulation.stages().iter().map(Stage::name).collect();
        writeln!(
            out,
            "# LAMMPS input written by molrs: stages {}",
            names.join(", ")
        )
        .ok();
        writeln!(out, "units {units}").ok();
        writeln!(out, "atom_style {atom_style}").ok();
        let (boundary, binning) = match deck.periodicity {
            Periodicity::Periodic => ("p p p", "bin"),
            // Binning needs a box wider than the cutoff; a shrink-wrapped
            // box around a molecule may not be, so search all pairs.
            Periodicity::Free => ("s s s", "nsq"),
        };
        writeln!(out, "boundary {boundary}").ok();
        writeln!(out, "read_data {}", self.data_file).ok();
        writeln!(out, "include {}", self.settings_file).ok();
        if let Some(line) = kspace {
            writeln!(out, "kspace_style {line}").ok();
        }
        writeln!(out, "neighbor {skin} {binning}").ok();
        writeln!(out, "neigh_modify every 1 delay 0 check yes").ok();
        writeln!(out, "{THERMO_STYLE}").ok();
        for stage in simulation.stages() {
            out.push('\n');
            let lines = match stage {
                Stage::Minimize(stage) => deck.minimize(stage),
                Stage::Dynamics(stage) => deck.dynamics(stage),
            }
            .map_err(|e| e.context(format!("stage `{}`", stage.name())))?;
            for line in lines {
                writeln!(out, "{line}").ok();
            }
        }
        writeln!(out, "\nwrite_data {} nocoeff", self.final_file).ok();
        Ok(out)
    }

    /// The `kspace_style` line, when the force field's Coulomb style is
    /// long-range: the named solver, else [`DEFAULT_KSPACE_STYLE`].
    fn kspace_line(
        &self,
        ff: &ForceField,
        periodicity: Periodicity,
    ) -> Result<Option<String>, ForceFieldWriteError> {
        let long_range = ff.nonbonded(None)?.coulomb == Some(CoulombRange::Long);
        if let Some(line) = &self.kspace_style {
            if line.trim().is_empty() || line.contains(['\n', '\r']) {
                return Err(
                    format!("kspace_style must be one non-empty line, got {line:?}").into(),
                );
            }
            if !long_range {
                return Err(format!(
                    "kspace_style {line:?} would not be written: the force field's Coulomb style \
                     is not long-range"
                )
                .into());
            }
        }
        if !long_range {
            return Ok(None);
        }
        if periodicity == Periodicity::Free {
            return Err(refuse(
                ENGINE,
                "kspace",
                "long-range Coulomb",
                "a long-range solver needs a periodic box, and the frame has none",
            ));
        }
        Ok(Some(
            self.kspace_style
                .as_deref()
                .unwrap_or(DEFAULT_KSPACE_STYLE)
                .trim()
                .to_owned(),
        ))
    }
}

/// What every stage of one script is written against.
struct Deck<'s> {
    simulation: &'s Simulation,
    to: UnitPreset,
    periodicity: Periodicity,
    n_atoms: usize,
}

impl Deck<'_> {
    /// The factor of `dim` from the simulation's units into the script's.
    fn factor(&self, dim: PresetDim) -> Result<F, ForceFieldWriteError> {
        Ok(self.simulation.factor_to(&self.to, dim)?)
    }

    fn minimize(&self, stage: &Minimize) -> Result<Vec<String>, ForceFieldWriteError> {
        let style = match stage.minimizer {
            Minimizer::SteepestDescent => "sd",
            Minimizer::ConjugateGradient => "cg",
            Minimizer::Lbfgs => {
                return Err(refuse(
                    ENGINE,
                    "minimizer",
                    stage.minimizer.name(),
                    "LAMMPS's min_style has no L-BFGS minimizer",
                ));
            }
        };
        let force = self.factor(PresetDim::Force)?;
        let (norm, ftol) = match stage.tolerance {
            ForceTolerance::MaxAtom(f) => ("max", f),
            tolerance => (
                "two",
                as_norm(tolerance, self.n_atoms).expect("a norm or rms tolerance has a 2-norm"),
            ),
        };
        let etol = stage.energy_tolerance.unwrap_or(0.0);
        let maxiter = lammps_int("max_iterations", stage.max_iterations)?;
        let maxeval = lammps_int(
            "max_evaluations",
            stage.max_evaluations.unwrap_or(LAMMPS_INT_MAX),
        )?;
        Ok(vec![
            format!(
                "# stage {}: minimisation ({})",
                stage.name,
                stage.minimizer.name()
            ),
            format!("min_style {style}"),
            format!("min_modify norm {norm}"),
            "thermo 0".to_owned(),
            format!("minimize {etol} {} {maxiter} {maxeval}", ftol * force),
        ])
    }

    fn dynamics(&self, stage: &Dynamics) -> Result<Vec<String>, ForceFieldWriteError> {
        if stage.constraints != Constraints::None {
            return Err(refuse(
                ENGINE,
                "constraints",
                stage.constraints.name(),
                "the LAMMPS codec writes no fix shake / fix rattle yet",
            ));
        }
        if let (Some(barostat), Periodicity::Free) = (&stage.barostat, self.periodicity) {
            return Err(refuse(
                ENGINE,
                "barostat",
                barostat.name(),
                "pressure coupling needs a periodic box, and the frame has none",
            ));
        }
        let time = self.factor(PresetDim::Time)?;
        let temperature = self.factor(PresetDim::Temperature)?;
        let pressure = self.factor(PresetDim::Pressure)?;

        let mut lines = vec![format!("# stage {}: dynamics", stage.name)];
        if let Some(velocities) = &stage.velocities {
            lines.push(format!(
                "velocity all create {} {} dist gaussian",
                velocities.temperature * temperature,
                lammps_seed("velocities.seed", velocities.seed, LAMMPS_INT_MAX)?
            ));
        }

        // The integrator fix, and the fixes beside it, in the order they are
        // written; each is unfixed after the run, in reverse.
        let mut fixes: Vec<(&str, String)> = Vec::new();
        let barostat_args = |p: F, tau: F| {
            let (p, tau) = (p * pressure, tau * time);
            format!("iso {p} {p} {tau}")
        };
        let integrate = match (&stage.thermostat, &stage.barostat) {
            (
                Some(Thermostat::NoseHoover {
                    temperature: t,
                    tau,
                    chain_length,
                }),
                barostat,
            ) => {
                let thermostat = format!(
                    "temp {t} {t} {tau} tchain {chain_length}",
                    t = t * temperature,
                    tau = tau * time
                );
                match barostat {
                    Some(Barostat::Mtk {
                        pressure: p,
                        tau: tau_p,
                    }) => format!("npt {thermostat} {}", barostat_args(*p, *tau_p)),
                    _ => format!("nvt {thermostat}"),
                }
            }
            (_, Some(Barostat::Mtk { pressure: p, tau })) => {
                format!("nph {}", barostat_args(*p, *tau))
            }
            _ => "nve".to_owned(),
        };
        fixes.push(("integrate", format!("all {integrate}")));
        match &stage.thermostat {
            Some(Thermostat::Langevin {
                temperature: t,
                friction,
                seed,
            }) => {
                let t = t * temperature;
                // LAMMPS's damp is the relaxation time of the velocity,
                // the inverse of the friction coefficient.
                let damp = time / friction;
                let seed = lammps_seed("seed", *seed, RAN_MARS_MAX)?;
                fixes.push(("thermostat", format!("all langevin {t} {t} {damp} {seed}")));
            }
            Some(Thermostat::VRescale {
                temperature: t,
                tau,
                seed,
            }) => {
                let (t, tau) = (t * temperature, tau * time);
                let seed = lammps_seed("seed", *seed, RAN_MARS_MAX)?;
                fixes.push(("thermostat", format!("all temp/csvr {t} {t} {tau} {seed}")));
            }
            Some(Thermostat::NoseHoover { .. }) | None => {}
        }
        match &stage.barostat {
            Some(Barostat::Berendsen {
                pressure: p,
                tau,
                bulk_modulus,
            }) => fixes.push((
                "barostat",
                format!(
                    "all press/berendsen {} modulus {}",
                    barostat_args(*p, *tau),
                    bulk_modulus * pressure
                ),
            )),
            Some(barostat @ (Barostat::CRescale { .. } | Barostat::MonteCarlo { .. })) => {
                return Err(refuse(
                    ENGINE,
                    "barostat",
                    barostat.name(),
                    "LAMMPS has no such barostat fix",
                ));
            }
            Some(Barostat::Mtk { .. }) | None => {}
        }
        for (id, args) in &fixes {
            lines.push(format!("fix {id} {args}"));
        }
        lines.push(format!("timestep {}", stage.timestep * time));
        lines.push(format!("thermo {}", stage.thermo_every.unwrap_or(0)));
        if let Some(every) = stage.trajectory_every {
            lines.push(format!(
                "dump trajectory all custom {every} {}.lammpstrj id type x y z",
                stage.name
            ));
        }
        lines.push(format!("run {}", lammps_int("n_steps", stage.n_steps)?));
        if stage.trajectory_every.is_some() {
            lines.push("undump trajectory".to_owned());
        }
        for (id, _) in fixes.iter().rev() {
            lines.push(format!("unfix {id}"));
        }
        Ok(lines)
    }
}

/// `value` when LAMMPS can read it as a count (a 32-bit `int`).
fn lammps_int(field: &str, value: u64) -> Result<u64, ForceFieldWriteError> {
    if value <= LAMMPS_INT_MAX {
        Ok(value)
    } else {
        Err(format!("{field} {value} exceeds LAMMPS's largest count, {LAMMPS_INT_MAX}").into())
    }
}

/// `seed` when LAMMPS accepts it as a random seed: from 1 to `max`.
fn lammps_seed(field: &str, seed: u64, max: u64) -> Result<u64, ForceFieldWriteError> {
    if (1..=max).contains(&seed) {
        Ok(seed)
    } else {
        Err(format!("{field} {seed}: LAMMPS takes a seed from 1 to {max} here").into())
    }
}

#[cfg(test)]
mod tests;
