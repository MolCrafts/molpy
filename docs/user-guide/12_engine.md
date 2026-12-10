# One Simulation, Translated for Each Engine

An `Engine` runs your typed system in LAMMPS, GROMACS, OpenMM or CP2K. What
to run is one engine-independent value, a `Simulation`; each engine
translates it into its own input files, or refuses what it cannot run
exactly.

---

## The same physics has three spellings

You have built a molecular system and typed its atoms. Running it means
writing the control files of an MD program, and each program spells the same
physics its own way. LAMMPS damps a Langevin thermostat with `damp`, the
relaxation time of a velocity; GROMACS's stochastic dynamics integrator reads
the same time as `tau-t`; OpenMM's `LangevinMiddleIntegrator` takes its
inverse, a friction coefficient. A Nosé–Hoover period is the relaxation time
itself in LAMMPS but 2π times it in GROMACS. And "NVT" names no algorithm at
all: written by hand into three programs, it easily becomes Nosé–Hoover in one,
velocity rescaling in the second and Langevin in the third — three different
dynamics under one label.

molpy therefore separates *what* is simulated from *how one program spells
it*. The what is `mp.simulation.Simulation`, a plain value that names
algorithms, never ensembles. The how is one writer per engine, in molrs:
`mp.io.lammps.LammpsInputWriter`, `mp.io.gromacs.GromacsMdpWriter` and
`mp.io.openmm_script.OpenmmScriptWriter`. An engine object composes those
writers with the structure and force-field writers of `mp.io`, and runs the
program.

---

## A simulation names its algorithms

A `Simulation` is a unit system and a list of stages. A `Minimize` stage
names its minimiser (`"steepest-descent"`, `"conjugate-gradient"` or
`"lbfgs"`) and its force tolerance; a `Dynamics` stage names its timestep and
step count, and optionally a thermostat, a barostat, constraints, initial
velocities and output intervals. Every number is in the declared units, the
same unit presets a force field declares (`"real"`: Å, fs, kcal/mol, K, atm);
each writer converts them to its engine's.

```python
import molpy as mp

sim = mp.simulation

bath = sim.Dynamics(
    "nvt",
    10_000,  # steps
    1.0,  # fs
    thermostat=sim.Thermostat.Langevin(temperature=300.0, friction=0.01, seed=42),
    velocities=sim.Velocities(300.0, seed=7),
    thermo_every=100,
)
simulation = sim.Simulation("real", [bath])
print([stage.name for stage in simulation.stages])  # ['nvt']
```

The thermostats are `Langevin` (a friction coefficient, per time unit),
`NoseHoover` (a relaxation time and a chain length) and `VRescale`
(Bussi's stochastic velocity rescaling, a relaxation time); the barostats are
`Berendsen`, `CRescale`, `MonteCarlo` and `Mtk`. A barostat whose moves are
drawn at a temperature — Monte Carlo, C-rescale — is refused in a stage
without a thermostat, and so are a non-positive timestep, two stages of one
name, or unknown units: the `Simulation` is checked when it is built, before
any engine sees it.

A minimiser's force tolerance names the quantity it bounds. LAMMPS stops on
the two-norm of the whole force vector by default, GROMACS on the largest
force on one atom, OpenMM on a root-mean-square; a tolerance of "10" means
three different things. So the tolerance is one of
`ForceTolerance.MaxAtom`, `ForceTolerance.Rms` or `ForceTolerance.Norm`, and
a writer translates only where the translation is exact (`Rms` and `Norm`
differ by √(3N)).

---

## An engine runs it exactly, or refuses by name

No engine has every algorithm. LAMMPS has no L-BFGS for atoms; GROMACS
measures its minimisation tolerance only as the largest atomic force;
OpenMM has no velocity-rescaling thermostat. When a stage asks for something
the engine cannot run exactly, the writer refuses it by name — engine,
category, the algorithm, and why — before any file is written. It never
substitutes the nearest thing it has:

| | LAMMPS | GROMACS | OpenMM |
|---|---|---|---|
| minimisers | steepest descent, conjugate gradient | steepest descent, conjugate gradient | L-BFGS |
| force tolerances | max-atom, RMS, norm | max-atom | RMS, norm |
| thermostats | Langevin, Nosé–Hoover, V-rescale | Langevin (`sd`), Nosé–Hoover (one chain), V-rescale | Langevin, Nosé–Hoover |
| barostats | Berendsen, MTK (with Nosé–Hoover) | C-rescale | Monte Carlo |
| constraints | none | none, h-bonds, all-bonds, h-angles | none, h-bonds, all-bonds, h-angles |

GROMACS also refuses values its preprocessor `grompp` would stop on: a
Nosé–Hoover period shorter than twenty coupling intervals, a Berendsen
barostat, a first-order barostat faster than its coupling interval allows.
A single `Minimize` stage is therefore not portable between GROMACS and
OpenMM — they share no minimiser — while the Langevin bath above runs
everywhere.

---

## Generating files costs nothing; running does

Every engine has the same two methods. `generate_inputs(frame, forcefield,
simulation, output_dir)` writes the input files and returns their paths by
name, `"input"` always being the one the program runs; it needs no program
installed, so it is also the way to prepare a job for a cluster.
`simulate(frame, forcefield, simulation, *, workdir)` writes the same files,
runs every stage, and returns the final state: a copy of the frame with the
final coordinates and, for a periodic frame, the final box, which a barostat
changed.

The examples below share this water molecule and force field. The force
field states its nonbonded treatment on its pair styles: the 10 Å cutoff and
a cut-off Coulomb style for the charges.

```python
water = mp.Frame(
    blocks={
        "atoms": {
            "type": ["OW", "HW", "HW"],
            "atomic_number": [8, 1, 1],
            "charge": [-0.834, 0.417, 0.417],
            "mol_id": [1, 1, 1],
            "x": [0.0, 0.9572, -0.24],
            "y": [0.0, 0.0, 0.927],
            "z": [0.0, 0.0, 0.0],
        },
        "bonds": {"atomi": [0, 0], "atomj": [1, 2], "type": ["OW-HW"] * 2},
        "angles": {"atomi": [1], "atomj": [0], "atomk": [2], "type": ["HW-OW-HW"]},
        # The special pairs: two O-H (1-2) and the H-H (1-3).
        "pairs": {"atomi": [0, 0, 1], "atomj": [1, 2, 2], "n_bonds": [1, 1, 2]},
    }
)
water.box = mp.Box(mp.core.Cell.lengths([30.0] * 3))

ff = mp.ff.forcefield.ForceField("tip3p", units="real")
# A rigid water has no 1-4 pairs: every 1-2 / 1-3 pair is excluded.
ff.set_special_bonds([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
atoms = ff.def_style("atom", "full")
ow = atoms.def_type("OW", mass=15.999, charge=-0.834, element="O")
hw = atoms.def_type("HW", mass=1.008, charge=0.417, element="H")
ff.def_style("bond", "harmonic").def_type("OW-HW", ow, hw, k=450.0, r0=0.9572)
ff.def_style("angle", "harmonic").def_type("HW-OW-HW", hw, ow, hw, k=55.0, theta0=104.52)
pairs = ff.def_style("pair", "lj/cut", {"cutoff": 10.0, "mixing": "arithmetic"})
pairs.def_type("OW", ow, epsilon=0.1521, sigma=3.1507)
pairs.def_type("HW", hw, epsilon=0.0, sigma=0.0)
ff.def_style("pair", "coul/cut", {"cutoff": 10.0})
```

### LAMMPS: data, settings and one input script

The LAMMPS deck is three files: the data file (`mp.io.write_lammps_data`),
the force-field settings (`mp.io.lammps.LammpsForcefieldWriter`: every
`*_style` line the frame's types use, their coefficients, `special_bonds`,
`pair_modify`) and the input script, which reads them, runs every stage and
writes the final state to `final.data`. The engine's constructor holds what
only a LAMMPS deck has: its `units` style (`real`, `metal` or `lj`), which
the data file, the coefficients and the simulation are all converted to, its
`atom_style` (by default the one the frame's columns hold), and the
long-range solver line for a long-range Coulomb style (`pppm 1.0e-4` by
default).

```python
lammps = mp.engine.LammpsEngine(units="real", check_executable=False)
deck = lammps.generate_inputs(water, ff, simulation, "./lammps_run")
print(sorted(deck))  # ['data', 'input', 'settings']
print(deck["input"].read_text().splitlines()[-4:])
```

The Langevin stage becomes `fix integrate all nve` plus `fix thermostat all
langevin 300 300 100 42`: LAMMPS's damping time is the inverse of the
friction, 1/0.01 fs⁻¹ = 100 fs.

### GROMACS: one run-parameter file per stage

GROMACS runs each stage as its own `grompp` + `mdrun`, so its input set is the
structure (`.gro`), the whole topology (`.top`, from
`mp.io.gromacs.GromacsTopForcefieldWriter().write_system`) and one `.mdp`
per stage, keyed by its file name. The topology writer checks GROMACS's
exclusions (every pair within three bonds) against the frame's special
`pairs`, which a typifier or `Atomistic.generate_topology` writes.

```python
gmx = mp.engine.GromacsEngine(check_executable=False)
files = gmx.generate_inputs(water, ff, simulation, "./gromacs_run")
print(sorted(files))  # ['gro', 'input', 'nvt.mdp', 'top']
```

`simulate` chains the stages: the first starts from the initial `.gro`, each
later one from the `.gro` the stage before it wrote, and after a dynamics
stage from its checkpoint too (`-t nvt.cpt`), which carries the velocities.
An energy minimisation writes no checkpoint, so the stage after it starts
from coordinates alone.

### OpenMM: a structure, a force field and a script

OpenMM reads a PDB, an XML force field and a Python script. `createSystem`
matches every residue of the PDB against a `<Residue>` template of the XML by
its atom names, so the engine writes the two together
(`mp.io.write_pdb`, `mp.io.openmm_xml.OpenmmXmlWriter().write_system`). The
script builds one OpenMM `System` per stage — constraints and integrators
differ between stages — carries the box, positions and velocities from one
to the next, and writes the final structure to `final.pdb`. The platform
(`"CUDA"`, `"CPU"`, …) is the engine's; without one OpenMM picks the fastest
it has.

```python
openmm = mp.engine.OpenmmEngine(platform="CPU", check_executable=False)
paths = openmm.generate_inputs(water, ff, simulation, "./omm_run")
print(sorted(paths))  # ['forcefield', 'input', 'pdb']
```

A stage OpenMM cannot run is refused before any of the three files exists:

```python
from molpy.ff.ir import NoEngineFormError

rescaled = sim.Simulation(
    "real",
    [
        sim.Dynamics(
            "nvt",
            1000,
            1.0,
            thermostat=sim.Thermostat.VRescale(temperature=300.0, tau=100.0, seed=1),
        )
    ],
)
try:
    openmm.generate_inputs(water, ff, rescaled, "./omm_refused")
except NoEngineFormError as refused:
    print(refused.engine, refused.category, refused.style)  # OpenMM thermostat v-rescale
```

### Running a simulation and reading its final state

With the program installed, `simulate` does all of it: writes, runs, reads
back. The frame you pass in is not changed.

```python
# docs: skip — runs LAMMPS
final = mp.engine.LammpsEngine().simulate(water, ff, simulation, workdir="./md")
print(final["atoms"]["x"], final.box)
```

A run that exits cleanly but leaves its final structure unwritten raises
`molpy.tool.ToolError` with the tail of the program's log.

---

## Nonbonded settings are the force field's

No engine chooses a nonbonded treatment of its own. The force field states
it on its pair styles: each style's `cutoff`, and its Coulomb style —
`coul/long/pme` is long-range (Ewald / PME / PPPM), `coul/cut` is cut off.
Each writer states exactly that: LAMMPS writes the force field's own
`pair_style` line and a `kspace_style` for a long-range Coulomb, GROMACS
`coulombtype` (`PME` or `Cut-off`) with `rcoulomb` and `rvdw`, OpenMM
`nonbondedMethod` with `nonbondedCutoff`. A cutoff the force field does not
state is refused, not filled in with an engine's habit, and so is a Coulomb
style missing for charged atoms. OpenMM's cut-off method adds a reaction
field by default; the script sets its dielectric to 1, which leaves a plain
truncation (OpenMM still shifts the energy to zero at the cutoff, which
changes energies, not forces).

What the simulation does not state is left to each engine, and they differ:
GROMACS removes the centre-of-mass motion every 100 steps and OpenMM's
`createSystem` adds a remover, while LAMMPS removes none unless asked.

---

## A frame without a box is a non-periodic system

Every engine follows one periodicity policy. A frame with a periodic box is a
periodic system; a frame without one (an `Atomistic.to_frame()` carries
none) is a non-periodic, vacuum system. LAMMPS shrink-wraps it
(`boundary s s s`, an all-pairs neighbour search), and OpenMM computes it
without periodic images (`NoCutoff`, or `CutoffNonPeriodic` for a cut-off
Coulomb). Whatever needs a periodic cell is refused for it, by name, before
any file is written: a long-range Coulomb solver and any barostat. GROMACS
refuses a box-free frame altogether: its Verlet cutoff scheme simulates
periodic systems only, so a molecule in vacuum needs a box larger than
itself plus twice the cutoff. `simulate` returns a box-free frame without a
box, whatever box LAMMPS wrapped around it.

---

## Writing a control script by hand

A `Simulation` covers the protocols every engine shares. A workflow that
needs one program's own commands — a LAMMPS `fix bond/react`, a CP2K input —
writes its control script by hand and runs it with `run()`.

A `Script` is an immutable value: a name, the text of an input file and,
optionally, the path it came from. `Script.from_text` creates one from a
string literal (dedented, ending in one newline); `script.save(path)` writes
it and `script.preview()` shows its first lines. Neither changes the script.

```python
from molpy.engine import LammpsEngine, Script

lammps_input = """\
units           real
atom_style      full
read_data       system.data
include         system.ff   # styles, mixing, special_bonds, coefficients

timestep        1.0
fix             integrate all nve
thermo          1000
run             500000
"""

script = Script.from_text("input", lammps_input)
print(script.preview())  # inspect before saving

script.save("./submit/input.lmp")
```

The include written by `mp.io.lammps.LammpsForcefieldWriter` already declares
every style, so the script does not repeat them. Because the script states
`units` before `read_data`, build the writer with `skip_units=True`: LAMMPS
refuses a `units` line once the box exists. The control script, the
`system.data` of `mp.io.write_lammps_data` and the `system.ff` of the
force-field writer are a complete LAMMPS job; a cluster needs nothing from
molpy to run them.

`Script.from_path` is the mirror image — it reads an existing file as is, to
save elsewhere or pass to `run()`.

```python
script = Script.from_path("./submit/input.lmp")
```

---

## Running a program directly

`engine.run()` writes the script(s) to a working directory and launches the
program; the first script is the input. Every call names what it runs: the
engine keeps no state between calls, and the script is not changed. The
return value is a standard `subprocess.CompletedProcess`.

```python
# docs: skip — engine.run launches an MD binary; engines unit-tested with mocks / script literals
engine = LammpsEngine()  # the first of lmp, lmp_serial, lmp_mpi found

result = engine.run(script, workdir="./calc", capture_output=True, check=True)
print(result.returncode)  # 0 on success
```

`check=True` (the default) makes `run()` raise `molpy.tool.ToolError` on a non-zero exit code. The error carries the tool (`error.tool == "engine.lammps"`), the exit code (`error.returncode`) and the tail of the program's stderr or, when nothing was captured, its log file (`error.tail` — `log.lammps` for LAMMPS, `cp2k.out` for CP2K). A missing executable, a program that cannot start and a timeout raise the same error. Set `check=False` during automated parameter scans where you want to continue after a failed run and inspect the log file yourself.

### Executables, launchers and environments are configuration

Which binary runs, under which MPI or scheduler launcher, in which conda or
venv environment, with which variables and time limit, is not an argument of
the engine: it is the engine's table in molpy's configuration, read when the
engine is constructed. A `molpy.toml` in the project directory:

```toml
[engine.lammps]
executable = "lmp"
launcher = ["mpirun", "-np", "16"]   # or ["srun", "--ntasks=16"] under Slurm
timeout = 7200                       # seconds
```

```python
# docs: skip — engine.run launches an MD binary; engines unit-tested with mocks / script literals
engine = LammpsEngine()  # reads [engine.lammps] from ./molpy.toml
result = engine.run(script, workdir="./calc")
```

The command that runs is `mpirun -np 16 lmp -in input.lmp -log log.lammps -screen none`. The `-screen none` flag is added automatically to prevent LAMMPS from writing per-timestep data to stdout, which avoids pipe-buffer deadlocks when `capture_output=True`. GROMACS runs only `mdrun` under the launcher; `grompp` is a serial preprocessor.

For one run that differs from the file — a short test without the launcher,
say — pass the exception to `load_config`; it is the last layer and wins:

```python
# docs: skip — engine.run launches an MD binary; engines unit-tested with mocks / script literals
from molpy.config import load_config

config = load_config({"engine": {"lammps": {"launcher": [], "timeout": 300}}})
result = LammpsEngine(config=config).run(script, workdir="./smoke")
```

[Configure and Log a Run](14_configure_and_log.md) has the four layers
(package defaults, `~/.molcrafts/molpy/config/config.toml`, `molpy.toml`,
the run), the keys every engine and AmberTools program reads, and the log records each
run leaves.

### Conda environment activation

Some HPC workflows install LAMMPS or OpenMM inside a Conda environment that
is not active in the submission environment. Setting `env` and
`env_manager` in the engine's table wraps the subprocess call with
`conda run`:

```toml
[engine.openmm]
env = "openmm-env"
env_manager = "conda"
```

```python
# docs: skip — needs conda env `openmm-env` with OpenMM
final = mp.engine.OpenmmEngine().simulate(water, ff, simulation, workdir="./omm_md")
# runs: conda run --no-capture-output -n openmm-env python simulate.py
```

`env` and `env_manager` are set together or not at all — the engine raises
`ValueError` if only one is given. Put them in `[engine]` instead and every
engine runs in that environment.

---

## Adding a new engine takes a table and two methods

Every engine subclasses `Engine`, names its configuration table in `tool`, and implements two methods: `_get_default_extension()`, the file extension of an unpathed input script, and `_execute(run_dir, input_file, *, capture_output, check)`, which builds the command with `self.command(...)` and starts it with `self.run_command(...)`. The shared tool core (`molpy.tool.Tool`) resolves the settings, environment, executable, launcher, environment variables, time limit and logger; `Engine.run` writes the scripts. An engine that runs a `Simulation` adds `generate_inputs` and `simulate` with the signatures above, its translation a molrs writer beside the three existing ones. Its settings are the `[engine.<tool>]` table of any configuration layer — molpy accepts a table for any engine name — and its default executable is `_default_executable()` (the built-in engines state theirs in `molpy.config.DEFAULTS`).

```python
from pathlib import Path

from molpy.engine import Engine


class NamdEngine(Engine):
    tool = "namd"  # reads [engine.namd], logs to molpy.engine.namd

    def _default_executable(self) -> str:
        return "namd3"  # unless [engine.namd] executable says otherwise

    def _get_default_extension(self) -> str:
        return ".namd"

    def _execute(self, run_dir: Path, input_file: Path, *, capture_output, check):
        return self.run_command(
            self.command([input_file.name]),
            cwd=run_dir,
            capture_output=capture_output,
            check=check,
            log=run_dir / "namd.log",  # a failure carries its tail
        )
```

`command` prepends the conda prefix and the launcher; `run_command` applies the environment variables and the time limit, logs the run, and raises `ToolError` on failure.

---

## See also

- [I/O Subsystem](11_io.md) — the structure and force-field writers the engines compose, and the engine input writers on their own.
- [Configure and Log a Run](14_configure_and_log.md) — the configuration every engine reads and the log records every run leaves.
- [PEO–LiTFSI Electrolyte via AmberTools](13_ambertools_integration.md) — an end-to-end workflow that writes AMBER input files and invokes external tools.
- API Reference: [`molpy.simulation`](../api/simulation.md), [`molpy.engine`](../api/engine.md).
