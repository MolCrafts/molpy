//! Temperature and pressure coupling of a [`Dynamics`](super::Dynamics) stage.

use crate::op::F;

use super::check::{at_least_one, non_negative, positive};

/// The algorithm that holds a dynamics stage at a temperature.
///
/// A variant names the algorithm, not the ensemble: two thermostats at one
/// temperature are two different dynamics, so an engine that lacks the named
/// one refuses the stage instead of running another.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Thermostat {
    /// Langevin dynamics: a friction force `-γ·m·v` and the matching random
    /// force. Engines differ in how they split the step; the stochastic
    /// equation, its temperature and its friction are the same.
    Langevin {
        /// Bath temperature (the simulation's temperature unit).
        temperature: F,
        /// Friction coefficient `γ` (1 / the simulation's time unit).
        friction: F,
        /// Seed of the random force.
        seed: u64,
    },
    /// A Nosé–Hoover chain.
    NoseHoover {
        /// Target temperature.
        temperature: F,
        /// Relaxation time `τ` of the first thermostat, defined by its mass
        /// `Q = N_f·k_B·T·τ²` (LAMMPS's `Tdamp`); the period of the
        /// temperature oscillation it drives is `2π·τ`.
        tau: F,
        /// Number of thermostats in the chain (≥ 1).
        chain_length: u32,
    },
    /// Stochastic velocity rescaling (Bussi, Donadio & Parrinello, 2007).
    VRescale {
        /// Target temperature.
        temperature: F,
        /// Relaxation time of the kinetic energy.
        tau: F,
        /// Seed of the stochastic term.
        seed: u64,
    },
}

impl Thermostat {
    /// The name refusals and bindings spell: `langevin`, `nose-hoover`,
    /// `v-rescale`.
    pub fn name(&self) -> &'static str {
        match self {
            Thermostat::Langevin { .. } => "langevin",
            Thermostat::NoseHoover { .. } => "nose-hoover",
            Thermostat::VRescale { .. } => "v-rescale",
        }
    }

    /// The temperature it holds.
    pub fn temperature(&self) -> F {
        match *self {
            Thermostat::Langevin { temperature, .. }
            | Thermostat::NoseHoover { temperature, .. }
            | Thermostat::VRescale { temperature, .. } => temperature,
        }
    }

    pub(super) fn check(&self) -> Result<(), String> {
        let name = self.name();
        match *self {
            Thermostat::Langevin {
                temperature,
                friction,
                ..
            } => {
                non_negative(name, "temperature", temperature)?;
                positive(name, "friction", friction)
            }
            Thermostat::NoseHoover {
                temperature,
                tau,
                chain_length,
            } => {
                positive(name, "temperature", temperature)?;
                positive(name, "tau", tau)?;
                at_least_one(name, "chain_length", u64::from(chain_length))
            }
            Thermostat::VRescale {
                temperature, tau, ..
            } => {
                positive(name, "temperature", temperature)?;
                positive(name, "tau", tau)
            }
        }
    }
}

/// The algorithm that holds a dynamics stage at a pressure. Every variant is
/// isotropic: one pressure, one scale factor for the three cell lengths.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Barostat {
    /// Berendsen weak coupling: the cell relaxes toward the pressure with
    /// time constant `tau`. It does not sample the isothermal–isobaric
    /// ensemble.
    Berendsen {
        /// Target pressure (the simulation's pressure unit).
        pressure: F,
        /// Relaxation time (its time unit).
        tau: F,
        /// Bulk modulus of the system (its pressure unit); the reciprocal of
        /// the compressibility.
        bulk_modulus: F,
    },
    /// Stochastic cell rescaling (Bernetti & Bussi, 2020): Berendsen's
    /// relaxation plus the noise that makes it sample the ensemble. The noise
    /// is drawn at the thermostat's temperature; the stage must have a
    /// thermostat.
    CRescale {
        /// Target pressure.
        pressure: F,
        /// Relaxation time.
        tau: F,
        /// Bulk modulus of the system.
        bulk_modulus: F,
    },
    /// Monte Carlo volume moves, accepted at the thermostat's temperature;
    /// the stage must have a thermostat.
    MonteCarlo {
        /// Target pressure.
        pressure: F,
        /// Steps between attempted volume moves (≥ 1).
        frequency: u64,
        /// Seed of the moves.
        seed: u64,
    },
    /// The Martyna–Tobias–Klein extended-system barostat (Martyna, Tobias &
    /// Klein, 1994; LAMMPS `fix nph` / `fix npt`).
    Mtk {
        /// Target pressure.
        pressure: F,
        /// Relaxation time of the cell (LAMMPS's `Pdamp`).
        tau: F,
    },
}

impl Barostat {
    /// The name refusals and bindings spell: `berendsen`, `c-rescale`,
    /// `monte-carlo`, `mtk`.
    pub fn name(&self) -> &'static str {
        match self {
            Barostat::Berendsen { .. } => "berendsen",
            Barostat::CRescale { .. } => "c-rescale",
            Barostat::MonteCarlo { .. } => "monte-carlo",
            Barostat::Mtk { .. } => "mtk",
        }
    }

    /// The pressure it holds.
    pub fn pressure(&self) -> F {
        match *self {
            Barostat::Berendsen { pressure, .. }
            | Barostat::CRescale { pressure, .. }
            | Barostat::MonteCarlo { pressure, .. }
            | Barostat::Mtk { pressure, .. } => pressure,
        }
    }

    pub(super) fn check(&self) -> Result<(), String> {
        let name = self.name();
        if !self.pressure().is_finite() {
            return Err(format!(
                "{name}: pressure must be finite, got {}",
                self.pressure()
            ));
        }
        match *self {
            Barostat::Berendsen {
                tau, bulk_modulus, ..
            }
            | Barostat::CRescale {
                tau, bulk_modulus, ..
            } => {
                positive(name, "tau", tau)?;
                positive(name, "bulk_modulus", bulk_modulus)
            }
            Barostat::MonteCarlo { frequency, .. } => at_least_one(name, "frequency", frequency),
            Barostat::Mtk { tau, .. } => positive(name, "tau", tau),
        }
    }
}
