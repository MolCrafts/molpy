//! The stages of a [`Simulation`](super::Simulation): an energy minimisation
//! or a stretch of dynamics.

use crate::op::F;

use super::check::{at_least_one, non_negative, positive};
use super::{Barostat, Thermostat};

/// One step of a [`Simulation`](super::Simulation), run after the stage
/// before it from the state that stage left.
#[derive(Clone, Debug, PartialEq)]
pub enum Stage {
    /// An energy minimisation.
    Minimize(Minimize),
    /// A stretch of molecular dynamics.
    Dynamics(Dynamics),
}

impl Stage {
    /// The stage's name: unique in its simulation, and the stem of the files
    /// an engine writes for it.
    pub fn name(&self) -> &str {
        match self {
            Stage::Minimize(stage) => &stage.name,
            Stage::Dynamics(stage) => &stage.name,
        }
    }

    pub(super) fn check(&self) -> Result<(), String> {
        let name = self.name();
        if name.is_empty()
            || !name
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
        {
            return Err(format!(
                "stage name {name:?}: letters, digits, `_` and `-` only (it names the stage's files)"
            ));
        }
        match self {
            Stage::Minimize(stage) => stage.check(),
            Stage::Dynamics(stage) => stage.check(),
        }
    }
}

impl From<Minimize> for Stage {
    fn from(stage: Minimize) -> Self {
        Stage::Minimize(stage)
    }
}

impl From<Dynamics> for Stage {
    fn from(stage: Dynamics) -> Self {
        Stage::Dynamics(stage)
    }
}

/// The minimisation algorithm. An engine that lacks the named one refuses
/// the stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Minimizer {
    /// Steepest descent.
    SteepestDescent,
    /// Nonlinear conjugate gradient.
    ConjugateGradient,
    /// Limited-memory BFGS.
    Lbfgs,
}

impl Minimizer {
    /// Every minimiser, in declaration order.
    pub const ALL: [Minimizer; 3] = [
        Minimizer::SteepestDescent,
        Minimizer::ConjugateGradient,
        Minimizer::Lbfgs,
    ];

    /// `steepest-descent`, `conjugate-gradient`, `lbfgs`.
    pub fn name(self) -> &'static str {
        match self {
            Minimizer::SteepestDescent => "steepest-descent",
            Minimizer::ConjugateGradient => "conjugate-gradient",
            Minimizer::Lbfgs => "lbfgs",
        }
    }

    /// The minimiser [`name`](Self::name) spells.
    ///
    /// # Errors
    ///
    /// Any other string, with the names it could have been.
    pub fn parse(name: &str) -> Result<Minimizer, String> {
        Minimizer::ALL
            .into_iter()
            .find(|m| m.name() == name)
            .ok_or_else(|| {
                format!("minimizer {name:?}: one of steepest-descent, conjugate-gradient, lbfgs")
            })
    }
}

/// The force criterion that ends a minimisation, with the norm it is
/// measured in. Engines measure different norms; a codec translates only
/// where the translation is exact (`Rms` and `Norm` differ by `√(3N)`) and
/// refuses the rest.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ForceTolerance {
    /// The largest force on any one atom (its vector length) is below the
    /// value.
    MaxAtom(F),
    /// The root mean square of the `3N` force components is below the value.
    Rms(F),
    /// The 2-norm of the whole `3N` force vector is below the value.
    Norm(F),
}

impl ForceTolerance {
    /// `max-atom`, `rms`, `norm`.
    pub fn name(&self) -> &'static str {
        match self {
            ForceTolerance::MaxAtom(_) => "max-atom",
            ForceTolerance::Rms(_) => "rms",
            ForceTolerance::Norm(_) => "norm",
        }
    }

    /// The tolerance, in the simulation's force unit.
    pub fn value(&self) -> F {
        match *self {
            ForceTolerance::MaxAtom(v) | ForceTolerance::Rms(v) | ForceTolerance::Norm(v) => v,
        }
    }
}

/// An energy minimisation: an algorithm, the criteria that end it and the
/// budgets that cut it short.
#[derive(Clone, Debug, PartialEq)]
pub struct Minimize {
    /// The stage's name.
    pub name: String,
    /// The algorithm.
    pub minimizer: Minimizer,
    /// The force criterion (the simulation's force unit).
    pub tolerance: ForceTolerance,
    /// The relative energy change between iterations that also ends the
    /// run (unitless); `None` for no energy criterion.
    pub energy_tolerance: Option<F>,
    /// The most iterations to take.
    pub max_iterations: u64,
    /// The most force evaluations to make; `None` for no such budget.
    pub max_evaluations: Option<u64>,
}

impl Minimize {
    /// A minimisation with no energy criterion and no evaluation budget.
    pub fn new(
        name: impl Into<String>,
        minimizer: Minimizer,
        tolerance: ForceTolerance,
        max_iterations: u64,
    ) -> Self {
        Self {
            name: name.into(),
            minimizer,
            tolerance,
            energy_tolerance: None,
            max_iterations,
            max_evaluations: None,
        }
    }

    fn check(&self) -> Result<(), String> {
        let owner = format!("stage `{}`", self.name);
        positive(&owner, "tolerance", self.tolerance.value())?;
        if let Some(etol) = self.energy_tolerance {
            positive(&owner, "energy_tolerance", etol)?;
        }
        at_least_one(&owner, "max_iterations", self.max_iterations)?;
        if let Some(evals) = self.max_evaluations {
            at_least_one(&owner, "max_evaluations", evals)?;
        }
        Ok(())
    }
}

/// The bonds and angles a dynamics stage holds rigid.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Constraints {
    /// Nothing is constrained.
    #[default]
    None,
    /// Every bond to a hydrogen.
    HBonds,
    /// Every bond.
    AllBonds,
    /// Every bond, and every angle that involves a hydrogen.
    HAngles,
}

impl Constraints {
    /// Every constraint set, in declaration order.
    pub const ALL: [Constraints; 4] = [
        Constraints::None,
        Constraints::HBonds,
        Constraints::AllBonds,
        Constraints::HAngles,
    ];

    /// `none`, `h-bonds`, `all-bonds`, `h-angles`.
    pub fn name(self) -> &'static str {
        match self {
            Constraints::None => "none",
            Constraints::HBonds => "h-bonds",
            Constraints::AllBonds => "all-bonds",
            Constraints::HAngles => "h-angles",
        }
    }

    /// The constraint set [`name`](Self::name) spells.
    ///
    /// # Errors
    ///
    /// Any other string, with the names it could have been.
    pub fn parse(name: &str) -> Result<Constraints, String> {
        Constraints::ALL
            .into_iter()
            .find(|c| c.name() == name)
            .ok_or_else(|| {
                format!("constraints {name:?}: one of none, h-bonds, all-bonds, h-angles")
            })
    }
}

/// Initial velocities drawn from the Maxwell–Boltzmann distribution.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Velocities {
    /// Temperature of the distribution (the simulation's temperature unit).
    pub temperature: F,
    /// Seed of the draw.
    pub seed: u64,
}

/// A stretch of molecular dynamics. With no thermostat and no barostat it
/// integrates Newton's equations (velocity Verlet or leap-frog, as the
/// engine does).
#[derive(Clone, Debug, PartialEq)]
pub struct Dynamics {
    /// The stage's name.
    pub name: String,
    /// Number of steps.
    pub n_steps: u64,
    /// Timestep (the simulation's time unit).
    pub timestep: F,
    /// Temperature coupling; `None` for none.
    pub thermostat: Option<Thermostat>,
    /// Pressure coupling; `None` for a fixed cell.
    pub barostat: Option<Barostat>,
    /// What is held rigid.
    pub constraints: Constraints,
    /// Velocities drawn at the start of the stage; `None` keeps the ones the
    /// stage starts with (zero for the first stage of a frame without any).
    pub velocities: Option<Velocities>,
    /// Steps between trajectory frames; `None` writes no trajectory.
    pub trajectory_every: Option<u64>,
    /// Steps between thermodynamic records; `None` writes none.
    pub thermo_every: Option<u64>,
}

impl Dynamics {
    /// `n_steps` of `timestep` with no coupling, no constraints, the
    /// velocities the stage starts with and no output.
    pub fn new(name: impl Into<String>, n_steps: u64, timestep: F) -> Self {
        Self {
            name: name.into(),
            n_steps,
            timestep,
            thermostat: None,
            barostat: None,
            constraints: Constraints::None,
            velocities: None,
            trajectory_every: None,
            thermo_every: None,
        }
    }

    fn check(&self) -> Result<(), String> {
        let owner = format!("stage `{}`", self.name);
        at_least_one(&owner, "n_steps", self.n_steps)?;
        positive(&owner, "timestep", self.timestep)?;
        let nested = |e: String| format!("{owner}: {e}");
        if let Some(thermostat) = &self.thermostat {
            thermostat.check().map_err(nested)?;
        }
        if let Some(barostat) = &self.barostat {
            barostat.check().map_err(nested)?;
            let needs_temperature = match barostat {
                Barostat::MonteCarlo { .. } => Some("accepts its moves"),
                Barostat::CRescale { .. } => Some("draws its noise"),
                Barostat::Berendsen { .. } | Barostat::Mtk { .. } => None,
            };
            if let (Some(what), None) = (needs_temperature, &self.thermostat) {
                return Err(format!(
                    "{owner}: a {} barostat {what} at the thermostat's temperature, and the stage \
                     has no thermostat",
                    barostat.name()
                ));
            }
        }
        if let Some(velocities) = &self.velocities {
            non_negative(&owner, "velocities.temperature", velocities.temperature)?;
        }
        if let Some(every) = self.trajectory_every {
            at_least_one(&owner, "trajectory_every", every)?;
        }
        if let Some(every) = self.thermo_every {
            at_least_one(&owner, "thermo_every", every)?;
        }
        Ok(())
    }
}
