# Engine

MD / simulation engines for LAMMPS, GROMACS, OpenMM and CP2K. Every engine
has `run`. LAMMPS, GROMACS and OpenMM also run a
[`molpy.simulation.Simulation`](simulation.md) with one signature each:
`generate_inputs(frame, forcefield, simulation, output_dir)` returns the
written paths by name, `"input"` always the runnable input `run` takes, and
`simulate(frame, forcefield, simulation, *, workdir, capture_output)` runs
every stage and returns the final state. CP2K runs a CP2K input you write;
it generates no inputs.

## Quick reference

| Symbol | Summary | Preferred for |
|--------|---------|---------------|
| `LammpsEngine` | `generate_inputs` → `input` (the input script), `data`, `settings`; the constructor holds the deck's `units`, `atom_style`, `kspace_style` | LAMMPS decks and runs |
| `GromacsEngine` | `generate_inputs` → `input` (the first stage's `.mdp`), `gro`, `top`, `<stage>.mdp` per stage; `run` grompp's and mdrun's one `.mdp`; `simulate` chains the stages | GROMACS input sets and runs |
| `OpenmmEngine` | `generate_inputs` → `input` (the Python script), `pdb`, `forcefield` (XML with residue templates); the constructor holds the `platform` | OpenMM input sets and runs |
| `Cp2kEngine` | Runs a CP2K input you write (no `generate_inputs`) | Running CP2K simulations |
| `Script` | An immutable (name, text, path) value; what `run` takes | Writing or loading an input script |

## Key behavior

- An engine's executable, environment (`env` + `env_manager`), `launcher`,
  `env_vars` and `timeout` are its `[engine.<name>]` settings in molpy's
  configuration, falling back to `[engine]` ([`molpy.config`](config.md));
  the constructor takes `config`, `workdir` and `check_executable`, plus the
  engine's own deck settings; they are resolved by the shared
  [`mp.tool.Tool`](tool.md) core
- The translation of a simulation is molrs's
  (`mp.io.lammps.LammpsInputWriter`, `mp.io.gromacs.GromacsMdpWriter`,
  `mp.io.openmm_script.OpenmmScriptWriter`): what an engine cannot run
  exactly is refused by name as `molpy.ff.ir.NoEngineFormError` before any
  file is written
- `simulate` returns a copy of the frame with the final coordinates (LAMMPS
  matches them by atom `id`, GROMACS and OpenMM by row) and, for a periodic
  frame, the final box; the frame passed in is not changed. GROMACS starts
  each stage from the previous stage's `.gro`, and after a dynamics stage
  from its `.cpt` too
- `run(scripts, *, workdir, capture_output, check)` writes the scripts (the
  first is the input) and runs the engine; it keeps no state and does not
  change the scripts. `check=True` is the default. GROMACS's `run` also takes
  `structure=` and `checkpoint=`, what `grompp -c` / `-t` read
- Every failure is an [`mp.tool.ToolError`](tool.md) carrying `tool`
  (`"engine.lammps"`), `returncode` and `tail` — the program's stderr or, when
  nothing was captured, its log (`log.lammps`, `cp2k.out`, GROMACS's
  `<stem>.log`); a run that exits cleanly without its final structure is one
  too
- Every subprocess is logged to `molpy.engine.<name>` (`lammps`, `gromacs`,
  `openmm`, `cp2k`) as mollog records carrying the `command`, `cwd`,
  `returncode` and `elapsed_s` (GROMACS adds `step`: `grompp` / `mdrun`);
  `generate_inputs` logs `inputs written` with the files
- The nonbonded settings are the force field's own (each pair style's
  `cutoff`; `coul/long/pme` long-range, `coul/cut` cut off); a cutoff it does
  not state is refused
- A frame without a periodic box is a non-periodic system in every engine:
  LAMMPS shrink-wraps it, OpenMM uses `NoCutoff` / `CutoffNonPeriodic`; a
  long-range solver or a barostat is refused for it, and GROMACS, periodic
  only, refuses it

## Related

- [Guide: Simulation Engines](../user-guide/12_engine.md)
- [API: Simulation](simulation.md)
- [Guide: Configure and Log a Run](../user-guide/14_configure_and_log.md)
- [API: Config](config.md)
- [Guide: File I/O](../user-guide/11_io.md) (the data and force-field files the script reads)

---

## Full API

### Base

::: molpy.engine.Engine

### CP2K

::: molpy.engine.Cp2kEngine

### LAMMPS

::: molpy.engine.LammpsEngine

### GROMACS

::: molpy.engine.GromacsEngine

### Script

::: molpy.engine.Script

### OpenMM

::: molpy.engine.OpenmmEngine
