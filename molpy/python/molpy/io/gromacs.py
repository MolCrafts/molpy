"""GROMACS topologies (``.top`` / ``.itp``) — ``molrs::io::gromacs``.

:class:`GromacsTopForcefieldReader` reads a topology's force-field
directives (``read``) or the whole system (``read_system``);
:class:`GromacsTopForcefieldWriter` is the inverse (``write`` /
``write_system``). Structures are :func:`molpy.io.read_gro`'s.
:class:`GromacsMdpWriter` writes the run parameters (``.mdp``) of one stage
of a :class:`molpy.simulation.Simulation`.
"""

from molpy._core import (
    Edr,
    EdrReader,
    GromacsMdpWriter,
    GromacsTopForcefieldReader,
    GromacsTopForcefieldWriter,
)

__all__ = [
    "Edr",
    "EdrReader",
    "GromacsMdpWriter",
    "GromacsTopForcefieldReader",
    "GromacsTopForcefieldWriter",
]
