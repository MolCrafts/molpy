# Simulation

An engine-independent simulation protocol: a unit system and the stages to
run, each naming its algorithms rather than an ensemble. The engines
([`molpy.engine`](engine.md)) and the engine input writers
([`molpy.io`](io.md)) translate it, or refuse what an engine cannot run
exactly.

## Quick reference

| Symbol | Summary | Preferred for |
|--------|---------|---------------|
| `Simulation` | `Simulation(units, stages)`: a unit preset name and its stages; `stage(name)` | What an engine runs |
| `Minimize` | A minimisation: `minimizer` (`"steepest-descent"`, `"conjugate-gradient"`, `"lbfgs"`), a `ForceTolerance`, `max_iterations`; optionally `energy_tolerance`, `max_evaluations` | Relaxing a structure |
| `Dynamics` | Molecular dynamics: `n_steps`, `timestep`; optionally a `thermostat`, a `barostat`, `constraints` (`"none"`, `"h-bonds"`, `"all-bonds"`, `"h-angles"`), `velocities`, `trajectory_every`, `thermo_every` | Equilibration and production |
| `Thermostat` | `Langevin(temperature, friction, seed)`, `NoseHoover(temperature, tau, chain_length)`, `VRescale(temperature, tau, seed)` | Temperature coupling |
| `Barostat` | `Berendsen(pressure, tau, bulk_modulus)`, `CRescale(pressure, tau, bulk_modulus)`, `MonteCarlo(pressure, frequency, seed)`, `Mtk(pressure, tau)` | Pressure coupling |
| `ForceTolerance` | `MaxAtom(value)`, `Rms(value)`, `Norm(value)`: the force measure a minimiser stops on | Stating a minimisation criterion |
| `Velocities` | `Velocities(temperature, seed)`: Maxwell–Boltzmann initial velocities | Starting dynamics |

## Key behavior

- Every number is in the `units` preset the simulation declares (`"real"`,
  `"metal"`, `"openmm"`, …, the presets a force field declares); each writer
  converts to its engine's units
- A `Simulation` is checked when it is built: at least one stage, unique
  stage names of letters, digits, `-` and `_` (they become file names),
  positive steps, timesteps and tolerances, and a thermostat beside a Monte
  Carlo or C-rescale barostat; a violation is `ValueError`
- `NoseHoover.tau` is the relaxation time of the thermostat mass
  (Q = N_f k T τ²); `Langevin.friction` is a rate, per time unit
- The variants of `Thermostat`, `Barostat` and `ForceTolerance` compare by
  value and match by position (`case Thermostat.Langevin(t, friction, seed)`)

## Related

- [Guide: Simulation Engines](../user-guide/12_engine.md)
- [API: Engine](engine.md)

---

## Full API

::: molpy.simulation.Simulation

::: molpy.simulation.Minimize

::: molpy.simulation.Dynamics

::: molpy.simulation.Thermostat

::: molpy.simulation.Barostat

::: molpy.simulation.ForceTolerance

::: molpy.simulation.Velocities
