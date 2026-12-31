"""In-process MD. One driver, :class:`MD`, walks the LAMMPS phase list.

The pieces are mounted on it. A potential is not an integrator argument::

    import molpy as mp
    from molpy import md
    from molpy.ff.potential import PairLjCut

    sim = md.MD(units="real")
    sim.set_timestep(2.0)
    sim.set_integrator(md.VelocityVerlet())
    sim.set_neighbor(mp.core.NeighborList(7.3), skin=0.5)
    sim.set_evaluator(PairLjCut(0.238, 3.405, 6.8))
    sim.run(frame, 1000)

A run is in one LAMMPS units style, given when ``MD`` is constructed
(``units="lj"`` by default, as in LAMMPS), and means what LAMMPS ``units``
means: the same constants, and the same default timestep (1 fs in ``real``,
0.001 ps in ``metal``). Every input is in it — masses, positions, the
timestep, force-field parameters, temperatures and pressures — and nothing
is converted: a potential, force field or frame stating another style is
refused. The neighbour list is the one
:class:`molpy.core.NeighborList`: it knows only its cutoff, and the frame box
supplies the periodicity. ``run`` writes the same frame: coordinates,
velocities, forces, image flags, ``meta["potential_energy"]`` and
``meta["kinetic_energy"]`` (:data:`molpy.core.keys.POTENTIAL_ENERGY`,
:data:`molpy.core.keys.KINETIC_ENERGY`).
The timestep lives on the run; mass and velocities live on the frame. A
potential of your own, such as a neural network, is a
:class:`molpy.ff.potential.Potential` mounted with :meth:`MD.set_evaluator`.
"""

from molpy import _core

BerendsenBarostat = _core.md.BerendsenBarostat

FixLangevin = _core.md.FixLangevin

MD = _core.md.MD

MaxwellBoltzmann = _core.md.MaxwellBoltzmann

Phase = _core.md.Phase

VelocityVerlet = _core.md.VelocityVerlet

__all__ = [
    "BerendsenBarostat",
    "FixLangevin",
    "MD",
    "MaxwellBoltzmann",
    "Phase",
    "VelocityVerlet",
]
