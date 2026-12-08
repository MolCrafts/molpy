"""What to simulate, stated once — ``molrs::simulation``.

A :class:`Simulation` is an ordered list of stages — an energy minimisation
(:class:`Minimize`) or a stretch of dynamics (:class:`Dynamics`) — in one
declared unit preset. It names algorithms, never ensembles: a stage states
its :class:`Thermostat`, its :class:`Barostat` and its minimiser by name, and
a minimisation states the norm of its :class:`ForceTolerance`. The engine
input writers translate it — :class:`molpy.io.lammps.LammpsInputWriter`,
:class:`molpy.io.gromacs.GromacsMdpWriter`,
:class:`molpy.io.openmm_script.OpenmmScriptWriter` — and refuse by name what
their engine cannot run.
"""

from molpy._core import (
    Barostat,
    Dynamics,
    ForceTolerance,
    Minimize,
    Simulation,
    Thermostat,
    Velocities,
)

__all__ = [
    "Barostat",
    "Dynamics",
    "ForceTolerance",
    "Minimize",
    "Simulation",
    "Thermostat",
    "Velocities",
]
