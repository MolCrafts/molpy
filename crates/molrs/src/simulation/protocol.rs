//! [`Simulation`]: the stages of a run and the unit system they are stated in.

use std::collections::HashSet;

use crate::core::{PresetDim, UnitPreset, UnitRegistry};
use crate::op::F;

use super::Stage;

/// The reduced unit system, which converts to no other.
const LJ: &str = "lj";

/// What to simulate, independent of the engine that runs it: an ordered list
/// of [`Stage`]s and the unit system their numbers are in.
///
/// A simulation is checked when it is built and immutable after, so a codec
/// that receives one never re-validates it.
#[derive(Clone, Debug, PartialEq)]
pub struct Simulation {
    units: String,
    stages: Vec<Stage>,
}

impl Simulation {
    /// The simulation of `stages`, in order, with every quantity in the unit
    /// preset `units` (a [`UnitPreset::builtin`] name: `real`, `metal`,
    /// `lj`, `openmm`, …). The units are stated, never assumed.
    ///
    /// # Errors
    ///
    /// `units` is no built-in preset; there is no stage; a stage name is
    /// empty, is not letters, digits, `_` and `-`, or repeats; or a stage
    /// holds a value outside its domain (a non-positive timestep, a
    /// Monte Carlo barostat without a thermostat, …). The message names the
    /// stage and the field.
    pub fn new(units: &str, stages: Vec<Stage>) -> Result<Self, String> {
        if UnitPreset::builtin(units).is_none() {
            return Err(format!(
                "simulation units {units:?}: one of {}",
                UnitPreset::BUILTIN.join(", ")
            ));
        }
        if stages.is_empty() {
            return Err("a simulation needs at least one stage".to_owned());
        }
        let mut seen = HashSet::new();
        for stage in &stages {
            stage.check()?;
            if !seen.insert(stage.name()) {
                return Err(format!(
                    "stage name `{}` is used twice (a name is the stem of its stage's files)",
                    stage.name()
                ));
            }
        }
        Ok(Self {
            units: units.to_owned(),
            stages,
        })
    }

    /// The unit preset every quantity is stated in.
    pub fn units(&self) -> &str {
        &self.units
    }

    /// The stages, in the order they run.
    pub fn stages(&self) -> &[Stage] {
        &self.stages
    }

    /// The stage named `name`.
    pub fn stage(&self, name: &str) -> Option<&Stage> {
        self.stages.iter().find(|s| s.name() == name)
    }

    /// The factor that takes a quantity of dimension `dim` from this
    /// simulation's units to `to`'s: `value_in_to = value * factor`. The
    /// same preset is exactly `1.0`.
    ///
    /// # Errors
    ///
    /// One side is the reduced `lj` system and the other is not (reduced
    /// units convert to nothing without the reference scales), or the unit
    /// registry cannot convert between the two unit names.
    pub fn factor_to(&self, to: &UnitPreset, dim: PresetDim) -> Result<F, String> {
        if self.units == to.name() {
            return Ok(1.0);
        }
        if (self.units == LJ) != (to.name() == LJ) {
            return Err(format!(
                "a simulation in `{}` units cannot be written in `{}` units: reduced lj units \
                 convert to no other system",
                self.units,
                to.name()
            ));
        }
        let from = UnitPreset::builtin(&self.units)
            .ok_or_else(|| format!("simulation units {:?} are no unit preset", self.units))?;
        let unit_of = |preset: &UnitPreset| {
            preset.unit(dim.name()).map(str::to_owned).ok_or_else(|| {
                format!("unit preset `{}` has no {} unit", preset.name(), dim.name())
            })
        };
        let (source, target) = (unit_of(&from)?, unit_of(to)?);
        UnitRegistry::global()
            .factor(&source, &target)
            .map_err(|e| format!("{} from {source} to {target}: {e}", dim.name()))
    }
}
