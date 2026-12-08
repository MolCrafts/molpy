"""External simulation engines.

:class:`Engine` is the abstract base for running an external program
(command construction, working directory, launcher and environment). Every
engine has ``run``, which runs scripts as given.

What to simulate is one engine-independent value, a
:class:`molpy.simulation.Simulation`: its stages name their algorithms
(a Langevin thermostat, a Monte Carlo barostat, an L-BFGS minimiser), not
ensembles. The LAMMPS, GROMACS and OpenMM engines translate it with one
signature each:

* ``generate_inputs(frame, forcefield, simulation, output_dir)`` writes the
  engine's input files and returns their paths by name; ``"input"`` is
  always the runnable input ``run`` takes.
* ``simulate(frame, forcefield, simulation, *, workdir, capture_output)``
  writes them, runs every stage, and returns the final state: a copy of the
  frame with the final coordinates and, for a periodic frame, the final box.

The translation is molrs's (:class:`molpy.io.lammps.LammpsInputWriter`,
:class:`molpy.io.gromacs.GromacsMdpWriter`,
:class:`molpy.io.openmm_script.OpenmmScriptWriter`): what an engine cannot
run exactly — an algorithm it lacks, a tolerance it measures differently, a
periodic method for a frame without a periodic box — is refused by name
(:class:`molpy.ff.ir.NoEngineFormError`) before any file is written, never
replaced by something close. The nonbonded settings (cutoffs,
electrostatics) are the force field's own, stated on its pair styles.

* :class:`LammpsEngine` — ``"input"`` (the input script), ``"data"``,
  ``"settings"``.
* :class:`GromacsEngine` — ``"input"`` (the first stage's ``.mdp``),
  ``"gro"``, ``"top"`` and ``"<stage>.mdp"`` for every stage.
* :class:`OpenmmEngine` — ``"input"`` (the Python script), ``"pdb"``,
  ``"forcefield"``.
* :class:`Cp2kEngine` — runs a CP2K input you write; it generates no inputs.

Scripts are :class:`Script` values (a name, its text and an optional path)::

    import molpy as mp
    engine = mp.engine.LammpsEngine()
    paths = engine.generate_inputs(frame, ff, simulation, "./calc")
    result = engine.run(mp.engine.Script.from_path(paths["input"]), workdir="./calc")

Each engine's executable, environment, launcher, environment variables and
time limit are its ``engine.<name>`` settings in molpy's configuration
(:mod:`molpy.config`), and each logs to ``molpy.engine.<name>``
(:mod:`mollog`): ``lammps``, ``gromacs``, ``openmm``, ``cp2k``. Every
failure is a :class:`molpy.tool.ToolError`, the one failure of every
external program molpy runs (:mod:`molpy.tool`).
"""

from molpy.engine.cp2k import Cp2kEngine
from molpy.engine.engine import Engine
from molpy.engine.gromacs import GromacsEngine
from molpy.engine.lammps import LammpsEngine
from molpy.engine.openmm import OpenmmEngine
from molpy.engine.script import Script

__all__ = [
    "Cp2kEngine",
    "Engine",
    "GromacsEngine",
    "LammpsEngine",
    "OpenmmEngine",
    "Script",
]
