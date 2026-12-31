//! What to simulate, stated once and independent of the engine that runs it.
//!
//! A [`Simulation`] is an ordered list of [`Stage`]s — an energy
//! minimisation ([`Minimize`]) or a stretch of dynamics ([`Dynamics`]) — in
//! one declared unit system. It is the intermediate representation the
//! engine codecs translate: `io::lammps::LammpsInputWriter`,
//! `io::gromacs::GromacsMdpWriter` and `io::openmm_script::OpenmmScriptWriter`
//! each write one engine's spelling of it.
//!
//! The representation names **algorithms, never ensembles**. "NVT" is three
//! different dynamics under a Nosé–Hoover chain, stochastic velocity
//! rescaling and a Langevin bath, so a stage states its [`Thermostat`], its
//! [`Barostat`] and its [`Minimizer`] by name, and a minimisation states the
//! norm its force tolerance is measured in ([`ForceTolerance`]). A codec
//! writes what its engine has and refuses the rest by name; it never runs a
//! neighbouring algorithm instead.
//!
//! Every number is in the simulation's unit preset
//! ([`Simulation::units`]): in `real`, a timestep is femtoseconds, a
//! temperature kelvin, a pressure atmospheres and a force tolerance
//! kcal/(mol·Å). Codecs convert with [`Simulation::factor_to`].
//!
//! This module holds data only. It names no engine, reads no file and
//! depends on nothing above `core`.
//!
//! ```
//! use molrs::simulation::{
//!     Dynamics, ForceTolerance, Minimize, Minimizer, Simulation, Thermostat, Velocities,
//! };
//!
//! let relax = Minimize::new(
//!     "relax",
//!     Minimizer::ConjugateGradient,
//!     ForceTolerance::MaxAtom(1.0),
//!     1000,
//! );
//! let mut bath = Dynamics::new("bath", 50_000, 1.0);
//! bath.thermostat = Some(Thermostat::Langevin { temperature: 300.0, friction: 0.001, seed: 7 });
//! bath.velocities = Some(Velocities { temperature: 300.0, seed: 11 });
//!
//! let simulation = Simulation::new("real", vec![relax.into(), bath.into()])?;
//! assert_eq!(simulation.stages().len(), 2);
//! assert_eq!(simulation.stage("bath").unwrap().name(), "bath");
//! # Ok::<(), String>(())
//! ```

mod check;
mod coupling;
mod protocol;
mod stage;

#[cfg(test)]
mod tests;

pub use coupling::{Barostat, Thermostat};
pub use protocol::Simulation;
pub use stage::{Constraints, Dynamics, ForceTolerance, Minimize, Minimizer, Stage, Velocities};
