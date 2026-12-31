//! The GROMACS run parameters (`.mdp`) of a [`Simulation`]'s stage: the
//! simulation codec for GROMACS.

use std::fmt::Write as _;

use crate::core::constants::GAS_CONSTANT;
use crate::core::{Frame, PresetDim, UnitPreset};
use crate::ff::forcefield::ForceField;
use crate::ff::ir::CoulombRange;
use crate::io::Sink;
use crate::io::simulation_codec::{Periodicity, periodicity, refuse, refuse_switched_pairs};
use crate::io::writer::{ForceFieldWriteError, put_text};
use crate::op::F;
use crate::simulation::{
    Barostat, Constraints, Dynamics, ForceTolerance, Minimize, Minimizer, Simulation, Stage,
    Thermostat,
};

const ENGINE: &str = "GROMACS";

/// grompp's floor on a Nosé–Hoover period, in steps
/// (`c_minimumStepsPerPeriodNoseHoover`): below it, it warns, and a warning
/// stops it.
const NOSE_HOOVER_MIN_STEPS: F = 20.0;

/// grompp's floor on a first-order barostat's `tau-p`, in steps
/// (`c_minimumStepsPerTauFirstOrderPressureCoupling`).
const FIRST_ORDER_BAROSTAT_MIN_STEPS: F = 25.0;

/// grompp's default `verlet-buffer-tolerance` (kJ mol⁻¹ ps⁻¹ per atom), which
/// the written `.mdp` leaves at its default.
const VERLET_BUFFER_TOLERANCE: F = 0.005;

/// The fraction of the temperature by which, grompp estimates, the energy
/// drift a first-order thermostat leaves in the Verlet buffer may shift it;
/// above it, it warns.
const VERLET_BUFFER_TEMPERATURE_ERROR: F = 0.002;

/// Writes the `.mdp` of one stage of a [`Simulation`]: GROMACS runs a stage
/// per `grompp` + `mdrun`, each from the structure (and, after dynamics,
/// the checkpoint) the stage before it wrote.
///
/// Every number is converted from the simulation's units into GROMACS's
/// (nm, ps, K, bar, kJ/mol). The nonbonded settings are the force field's
/// own, which the topology (`.top`) leaves to the run: `coulombtype` from its
/// Coulomb style's range, `rcoulomb` and `rvdw` from its pair styles'
/// `cutoff`s, and the potentials unshifted unless a style shifts them.
///
/// What GROMACS cannot state is refused by name
/// ([`IrError::NoEngineForm`](crate::ff::ir::IrError::NoEngineForm)) before
/// anything is written:
///
/// | simulation | `.mdp` |
/// |---|---|
/// | [`Minimizer`] `steepest-descent` / `conjugate-gradient` | `integrator = steep` / `cg`; `lbfgs` is refused |
/// | [`ForceTolerance::MaxAtom`] | `emtol`; `rms` and `norm` are refused |
/// | an energy tolerance, an evaluation budget | refused |
/// | no thermostat | `integrator = md`, `tcoupl = no` |
/// | [`Thermostat::Langevin`] | `integrator = sd`, `tau-t = 1/γ`, `ld-seed` |
/// | [`Thermostat::NoseHoover`] | `tcoupl = nose-hoover`, `tau-t = 2πτ`; a chain longer than 1 is refused |
/// | [`Thermostat::VRescale`] | `tcoupl = v-rescale`, `tau-t = τ` |
/// | a long-range Coulomb style | `coulombtype = PME`; refused for a frame without charges |
/// | [`Barostat::CRescale`] | `pcoupl = C-rescale`, `pcoupltype = isotropic`, `compressibility = 1/B` |
/// | [`Barostat::Berendsen`] | refused: grompp stops on its warning that it samples no ensemble |
/// | [`Barostat::MonteCarlo`], [`Barostat::Mtk`] | refused |
/// | [`Constraints`] | `constraints = none` / `h-bonds` / `all-bonds` / `h-angles` |
///
/// A frame without a periodic box is refused: GROMACS's Verlet cutoff scheme
/// simulates periodic systems only. So is what grompp would stop on with a
/// warning: L-BFGS (it warns against a plain dispersion cut-off, which the
/// Verlet scheme's `vdwtype = Cut-off` is), a Nosé–Hoover period (`2πτ`)
/// shorter than 20 steps, a V-rescale `τ` long enough for the Verlet buffer's
/// drift to shift the temperature by more than 0.2 %, a C-rescale `tau-p`
/// shorter than 25 steps, PME without charges, unequal Coulomb and dispersion
/// cutoffs except a longer Coulomb one under PME, and a CHARMM-switched pair
/// style (GROMACS's switch is another polynomial).
///
/// `gen-vel` draws velocities and rescales them to exactly `gen-temp`.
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
/// use molrs::io::gromacs::GromacsMdpWriter;
/// use molrs::simulation::{ForceTolerance, Minimize, Minimizer, Simulation};
///
/// // In real units: a largest atomic force of 2.39 kcal/(mol·Å).
/// let relax = Minimize::new("relax", Minimizer::SteepestDescent, ForceTolerance::MaxAtom(2.39), 5000);
/// let simulation = Simulation::new("real", vec![relax.into()])?;
///
/// let mut mdp = Vec::new();
/// GromacsMdpWriter::new().write(&mut mdp, &simulation, "relax", &ff, &frame)?;
/// let mdp = String::from_utf8(mdp)?;
/// let value = |key: &str| {
///     mdp.lines()
///         .find_map(|l| l.split_once(" = ").filter(|(k, _)| k.trim_end() == key))
///         .map(|(_, v)| v.to_owned())
/// };
/// assert_eq!(value("integrator").as_deref(), Some("steep"));
/// let emtol: f64 = value("emtol").unwrap().parse()?; // kJ/(mol·nm)
/// assert!((emtol - 2.39 * 41.84).abs() < 1e-9);
/// assert_eq!(value("rvdw").as_deref(), Some("1"));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Copy, Debug, Default)]
pub struct GromacsMdpWriter;

impl GromacsMdpWriter {
    /// The writer.
    pub fn new() -> Self {
        Self
    }

    /// Write the `.mdp` of `simulation`'s stage `stage` for `frame` under
    /// `ff` into `sink`.
    ///
    /// # Errors
    ///
    /// No stage of that name; what GROMACS cannot state, by name (see the
    /// type's table); a frame without a periodic box; a force field without
    /// a cutoff, or whose units cannot be converted to nanometres; and the
    /// sink's OS error. Nothing is written on an error.
    pub fn write<'a>(
        &self,
        sink: impl Into<Sink<'a>>,
        simulation: &Simulation,
        stage: &str,
        ff: &ForceField,
        frame: &Frame,
    ) -> Result<(), ForceFieldWriteError> {
        let text = self
            .text(simulation, stage, ff, frame)
            .map_err(|e| e.context(format!("stage `{stage}`")))?;
        put_text(sink.into(), &text)
    }

    fn text(
        &self,
        simulation: &Simulation,
        stage: &str,
        ff: &ForceField,
        frame: &Frame,
    ) -> Result<String, ForceFieldWriteError> {
        let index = simulation
            .stages()
            .iter()
            .position(|s| s.name() == stage)
            .ok_or_else(|| format!("the simulation has no stage named `{stage}`"))?;
        if periodicity(frame, ENGINE)? == Periodicity::Free {
            return Err(refuse(
                ENGINE,
                "box",
                "free",
                "GROMACS's Verlet cutoff scheme simulates periodic systems only; give the frame \
                 a periodic box larger than the molecule plus twice the cutoff",
            ));
        }
        let mdp = Mdp {
            simulation,
            to: UnitPreset::openmm(),
        };
        let mut out = String::new();
        let lines = match &simulation.stages()[index] {
            Stage::Minimize(stage) => mdp.minimize(stage)?,
            Stage::Dynamics(stage) => {
                let previous = index.checked_sub(1).map(|i| &simulation.stages()[i]);
                mdp.dynamics(stage, previous)?
            }
        };
        for (key, value) in lines.into_iter().chain(nonbonded(ff, frame)?) {
            if key.starts_with(';') {
                writeln!(out, "{key}").ok();
            } else {
                writeln!(out, "{key:<24} = {value}").ok();
            }
        }
        Ok(out)
    }
}

/// One `key = value` line; a key starting with `;` is a comment, written
/// alone.
type Line = (String, String);

fn line(key: &str, value: impl ToString) -> Line {
    (key.to_owned(), value.to_string())
}

/// What every stage of one simulation is written against.
struct Mdp<'s> {
    simulation: &'s Simulation,
    to: UnitPreset,
}

impl Mdp<'_> {
    fn factor(&self, dim: PresetDim) -> Result<F, ForceFieldWriteError> {
        Ok(self.simulation.factor_to(&self.to, dim)?)
    }

    fn minimize(&self, stage: &Minimize) -> Result<Vec<Line>, ForceFieldWriteError> {
        let integrator = match stage.minimizer {
            Minimizer::SteepestDescent => "steep",
            Minimizer::ConjugateGradient => "cg",
            Minimizer::Lbfgs => {
                return Err(refuse(
                    ENGINE,
                    "minimizer",
                    stage.minimizer.name(),
                    "grompp stops on its warning that L-BFGS needs switched, shifted or PME \
                     interactions, and the Verlet scheme's dispersion is a plain cut-off",
                ));
            }
        };
        let ForceTolerance::MaxAtom(emtol) = stage.tolerance else {
            return Err(refuse(
                ENGINE,
                "force tolerance",
                stage.tolerance.name(),
                "GROMACS's emtol is the largest force on one atom (max-atom)",
            ));
        };
        if stage.energy_tolerance.is_some() {
            return Err(refuse(
                ENGINE,
                "energy tolerance",
                "relative energy change",
                "GROMACS's minimisers stop on the force (emtol) and the step count alone",
            ));
        }
        if stage.max_evaluations.is_some() {
            return Err(refuse(
                ENGINE,
                "evaluation budget",
                "max_evaluations",
                "GROMACS's minimisers have no budget of force evaluations",
            ));
        }
        Ok(vec![
            line(
                &format!(
                    "; GROMACS run parameters written by molrs: stage {} (minimisation)",
                    stage.name
                ),
                "",
            ),
            line("integrator", integrator),
            line("emtol", emtol * self.factor(PresetDim::Force)?),
            line(
                "nsteps",
                gromacs_int("max_iterations", stage.max_iterations)?,
            ),
        ])
    }

    fn dynamics(
        &self,
        stage: &Dynamics,
        previous: Option<&Stage>,
    ) -> Result<Vec<Line>, ForceFieldWriteError> {
        let time = self.factor(PresetDim::Time)?;
        let temperature = self.factor(PresetDim::Temperature)?;
        let pressure = self.factor(PresetDim::Pressure)?;

        let integrator = match stage.thermostat {
            Some(Thermostat::Langevin { .. }) => "sd",
            _ => "md",
        };
        let mut lines = vec![
            line(
                &format!(
                    "; GROMACS run parameters written by molrs: stage {} (dynamics)",
                    stage.name
                ),
                "",
            ),
            line("integrator", integrator),
            line("dt", stage.timestep * time),
            line("nsteps", gromacs_int("n_steps", stage.n_steps)?),
        ];
        match stage.thermostat {
            None => lines.push(line("tcoupl", "no")),
            Some(Thermostat::Langevin {
                temperature: t,
                friction,
                seed,
            }) => {
                // The stochastic-dynamics integrator is the thermostat; its
                // tau-t is the inverse friction.
                lines.extend([
                    line("tc-grps", "System"),
                    line("tau-t", time / friction),
                    line("ref-t", t * temperature),
                    line("ld-seed", gromacs_seed("seed", seed)?),
                ]);
            }
            Some(Thermostat::NoseHoover {
                temperature: t,
                tau,
                chain_length,
            }) => {
                if chain_length != 1 {
                    return Err(refuse(
                        ENGINE,
                        "thermostat",
                        "nose-hoover",
                        format!(
                            "GROMACS's leap-frog integrator runs a Nosé–Hoover chain of length 1 \
                             only; the stage asks for {chain_length}"
                        ),
                    ));
                }
                // GROMACS's tau-t is the period of the oscillation between
                // system and bath, 2π times the relaxation time
                // (Q = τ_T²·N_f·k·T₀/4π² against Q = N_f·k·T·τ²).
                let period = 2.0 * std::f64::consts::PI * tau * time;
                let dt = stage.timestep * time;
                if period < NOSE_HOOVER_MIN_STEPS * dt {
                    return Err(refuse(
                        ENGINE,
                        "thermostat",
                        "nose-hoover",
                        format!(
                            "its period 2πτ = {period} ps is shorter than the {NOSE_HOOVER_MIN_STEPS} \
                             steps of {dt} ps grompp requires"
                        ),
                    ));
                }
                lines.extend([
                    line("tcoupl", "nose-hoover"),
                    line("nh-chain-length", 1),
                    line("tc-grps", "System"),
                    line("tau-t", period),
                    line("ref-t", t * temperature),
                ]);
            }
            Some(Thermostat::VRescale {
                temperature: t,
                tau,
                seed,
            }) => {
                // grompp's worst case of the temperature error the Verlet
                // buffer's drift leaves (2 degrees of freedom per atom).
                let (tau_t, ref_t) = (tau * time, t * temperature);
                let k_t = GAS_CONSTANT / 1000.0 * ref_t;
                let error = 0.5 * tau_t * VERLET_BUFFER_TOLERANCE / (2.0 * k_t);
                if error > VERLET_BUFFER_TEMPERATURE_ERROR {
                    return Err(refuse(
                        ENGINE,
                        "thermostat",
                        "v-rescale",
                        format!(
                            "grompp stops on its warning that with tau = {tau_t} ps at {ref_t} K \
                             the Verlet buffer's drift may shift the temperature by {:.1} %; \
                             shorten tau",
                            100.0 * error
                        ),
                    ));
                }
                lines.extend([
                    line("tcoupl", "v-rescale"),
                    line("tc-grps", "System"),
                    line("tau-t", tau_t),
                    line("ref-t", ref_t),
                    line("ld-seed", gromacs_seed("seed", seed)?),
                ]);
            }
        }
        match stage.barostat {
            None => lines.push(line("pcoupl", "no")),
            Some(Barostat::CRescale {
                pressure: p,
                tau,
                bulk_modulus,
            }) => {
                let (tau_p, dt) = (tau * time, stage.timestep * time);
                if tau_p < FIRST_ORDER_BAROSTAT_MIN_STEPS * dt {
                    return Err(refuse(
                        ENGINE,
                        "barostat",
                        "c-rescale",
                        format!(
                            "its tau = {tau_p} ps is shorter than the \
                             {FIRST_ORDER_BAROSTAT_MIN_STEPS} steps of {dt} ps grompp requires"
                        ),
                    ));
                }
                lines.extend([
                    line("pcoupl", "C-rescale"),
                    line("pcoupltype", "isotropic"),
                    line("tau-p", tau_p),
                    line("ref-p", p * pressure),
                    line("compressibility", 1.0 / (bulk_modulus * pressure)),
                ]);
            }
            Some(Barostat::Berendsen { .. }) => {
                return Err(refuse(
                    ENGINE,
                    "barostat",
                    "berendsen",
                    "grompp stops on its warning that the Berendsen barostat samples no ensemble; \
                     use c-rescale",
                ));
            }
            Some(barostat @ (Barostat::MonteCarlo { .. } | Barostat::Mtk { .. })) => {
                return Err(refuse(
                    ENGINE,
                    "barostat",
                    barostat.name(),
                    "GROMACS's leap-frog integrator has no such pressure coupling",
                ));
            }
        }
        lines.push(line("constraints", stage.constraints.name()));
        if stage.constraints != Constraints::None {
            lines.push(line("constraint-algorithm", "lincs"));
        }
        // A stage that follows dynamics under the same constraints starts
        // from a constrained state, which GROMACS must not constrain again.
        let continuation = matches!(
            previous,
            Some(Stage::Dynamics(before)) if before.constraints == stage.constraints
        );
        lines.push(line(
            "continuation",
            if continuation { "yes" } else { "no" },
        ));
        match stage.velocities {
            Some(velocities) => lines.extend([
                line("gen-vel", "yes"),
                line("gen-temp", velocities.temperature * temperature),
                line(
                    "gen-seed",
                    gromacs_seed("velocities.seed", velocities.seed)?,
                ),
            ]),
            None => lines.push(line("gen-vel", "no")),
        }
        lines.push(line(
            "nstxout-compressed",
            stage.trajectory_every.unwrap_or(0),
        ));
        match stage.thermo_every {
            // nstenergy must be a multiple of nstcalcenergy (default 100),
            // which grompp otherwise rounds up with a warning.
            Some(every) => lines.extend([
                line("nstcalcenergy", every),
                line("nstenergy", every),
                line("nstlog", every),
            ]),
            None => lines.extend([line("nstenergy", 0), line("nstlog", 0)]),
        }
        Ok(lines)
    }
}

/// The nonbonded settings of `ff`: the Coulomb method, the cutoffs (nm) and
/// whether each potential is shifted to zero at its cutoff.
fn nonbonded(ff: &ForceField, frame: &Frame) -> Result<Vec<Line>, ForceFieldWriteError> {
    refuse_switched_pairs(ff, ENGINE)?;
    let stated = ff.nonbonded(Some("nanometer"))?;
    let (rcoulomb, rvdw) = match (stated.coulomb_cutoff, stated.vdw_cutoff) {
        (None, None) => {
            return Err(refuse(
                ENGINE,
                "cutoff",
                "unstated",
                "the force field's pair styles state no cutoff, and GROMACS's Verlet scheme \
                 needs one: set `cutoff` on its pair styles",
            ));
        }
        (c, v) => (
            c.or(v).expect("one is stated"),
            v.or(c).expect("one is stated"),
        ),
    };
    for (key, r) in [("rcoulomb", rcoulomb), ("rvdw", rvdw)] {
        if !r.is_finite() {
            return Err(refuse(
                ENGINE,
                "cutoff",
                "infinite",
                format!(
                    "{key} would be {r}: the force field prices every pair, and GROMACS's Verlet \
                     scheme needs a finite cutoff"
                ),
            ));
        }
    }
    let coulombtype = match stated.coulomb {
        Some(CoulombRange::Long) => {
            if !has_charges(frame) {
                return Err(refuse(
                    ENGINE,
                    "coulomb",
                    "long-range",
                    "grompp stops on its warning that PME on a frame without charges sums zeros; \
                     drop the Coulomb style",
                ));
            }
            "PME"
        }
        Some(CoulombRange::Cut) => "Cut-off",
        None => {
            if has_charges(frame) {
                return Err(refuse(
                    ENGINE,
                    "coulomb",
                    "unstated",
                    "the force field states no Coulomb style, and the frame's atoms carry \
                     charges GROMACS would sum; add a coul/cut or coul/long/pme pair style",
                ));
            }
            // No charges: the method prices nothing.
            "Cut-off"
        }
    };
    // The Verlet scheme takes one cutoff, except a longer Coulomb one under
    // PME.
    let unequal_allowed = coulombtype == "PME" && rcoulomb > rvdw;
    if rcoulomb != rvdw && !unequal_allowed {
        return Err(refuse(
            ENGINE,
            "cutoff",
            "unequal",
            format!(
                "the force field states {rcoulomb} nm for Coulomb and {rvdw} nm for dispersion, \
                 and GROMACS's Verlet scheme takes one cutoff (a longer Coulomb one only under PME)"
            ),
        ));
    }
    let shifted = ff.get_styles("pair").iter().any(|s| {
        s.params()
            .get("shift")
            .and_then(|v| v.as_num())
            .is_some_and(|v| v != 0.0)
    });
    Ok(vec![
        line("cutoff-scheme", "Verlet"),
        line("pbc", "xyz"),
        line("coulombtype", coulombtype),
        line("coulomb-modifier", "None"),
        line("rcoulomb", rcoulomb),
        line("vdwtype", "Cut-off"),
        line(
            "vdw-modifier",
            if shifted { "Potential-shift" } else { "None" },
        ),
        line("rvdw", rvdw),
    ])
}

/// Whether any atom of `frame` carries a non-zero charge.
fn has_charges(frame: &Frame) -> bool {
    frame
        .get("atoms")
        .and_then(|atoms| atoms.get("charge"))
        .and_then(|c| c.get::<F>())
        .is_some_and(|q| q.iter().any(|&q| q != 0.0))
}

/// `value` when GROMACS can read it as a step count (a signed 64-bit
/// integer).
fn gromacs_int(field: &str, value: u64) -> Result<u64, ForceFieldWriteError> {
    if i64::try_from(value).is_ok() {
        Ok(value)
    } else {
        Err(format!(
            "{field} {value} exceeds GROMACS's largest step count, {}",
            i64::MAX
        )
        .into())
    }
}

/// `seed` when GROMACS takes it as a seed: a non-negative 32-bit integer
/// (`-1` asks GROMACS for a random one, which a reproducible run never does).
fn gromacs_seed(field: &str, seed: u64) -> Result<u64, ForceFieldWriteError> {
    if seed <= i32::MAX as u64 {
        Ok(seed)
    } else {
        Err(format!(
            "{field} {seed}: GROMACS takes a seed from 0 to {}",
            i32::MAX
        )
        .into())
    }
}

#[cfg(test)]
mod tests;
