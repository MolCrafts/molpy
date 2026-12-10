"""A three-atom water, a force field every engine can write, and the
simulations the engine tests run."""

import pytest

import molpy as mp


@pytest.fixture
def water() -> mp.Atomistic:
    mol = mp.Atomistic()
    o = mol.add_atom(
        name="O",
        atomic_number=8,
        type="OW",
        charge=-0.834,
        mass=15.999,
        x=0.0,
        y=0.0,
        z=0.0,
        mol_id=1,
    )
    h1 = mol.add_atom(
        name="H1",
        atomic_number=1,
        type="HW",
        charge=0.417,
        mass=1.008,
        x=0.96,
        y=0.0,
        z=0.0,
        mol_id=1,
    )
    h2 = mol.add_atom(
        name="H2",
        atomic_number=1,
        type="HW",
        charge=0.417,
        mass=1.008,
        x=-0.24,
        y=0.93,
        z=0.0,
        mol_id=1,
    )
    mol.add_bond(o, h1, type="OW-HW")
    mol.add_bond(o, h2, type="OW-HW")
    return mol


def _tip3p(coulomb: str) -> mp.ff.forcefield.ForceField:
    ff = mp.ff.forcefield.ForceField(name="tip3p", units="real")
    ff.set_special_bonds([0.0, 0.0, 1.0], [0.0, 0.0, 1.0])
    atoms = ff.def_style("atom", "full")
    ow = atoms.def_type("OW", mass=15.999, charge=-0.834, element="O")
    hw = atoms.def_type("HW", mass=1.008, charge=0.417, element="H")
    ff.def_style("bond", "harmonic").def_type("OW-HW", ow, hw, k=450.0, r0=0.9572)
    ff.def_style("angle", "harmonic").def_type(
        "HW-OW-HW", hw, ow, hw, k=55.0, theta0=104.52
    )
    # The cutoffs are the force field's, stated on its pair styles; every
    # engine writes them (GROMACS as rvdw / rcoulomb, OpenMM as
    # nonbondedCutoff). The charges need a Coulomb style.
    pairs = ff.def_style("pair", "lj/cut", {"mixing": "arithmetic", "cutoff": 10.0})
    pairs.def_type("OW-OW", ow, ow, epsilon=0.1521, sigma=3.1507)
    pairs.def_type("HW-HW", hw, hw, epsilon=0.046, sigma=0.4)
    ff.def_style("pair", coulomb, {"cutoff": 10.0})
    return ff


@pytest.fixture
def tip3p() -> mp.ff.forcefield.ForceField:
    """TIP3P-like water with a cut-off Coulomb."""
    return _tip3p("coul/cut")


@pytest.fixture
def tip3p_pme() -> mp.ff.forcefield.ForceField:
    """The same water with a long-range (PME) Coulomb."""
    return _tip3p("coul/long/pme")


@pytest.fixture
def system(water) -> mp.Frame:
    """The water typed for every engine, in a 30 Å periodic box.

    It carries its H-O-H angle and its special pairs: GROMACS excludes every
    pair within three bonds, and the topology writer checks that against the
    frame's ``pairs``.
    """
    o, h1, h2 = list(water.atoms)
    water.add_angle(h1, o, h2, type="HW-OW-HW")
    water.generate_topology(gen_angle=False, gen_dihedral=False)
    frame = water.to_frame()
    frame.box = mp.Box(mp.core.Cell.lengths([30.0] * 3))
    return frame


@pytest.fixture
def relax_then_bath() -> mp.simulation.Simulation:
    """A minimisation every engine runs (L-BFGS is OpenMM's only one, so a
    LAMMPS or GROMACS test names its own), then Langevin dynamics."""
    return mp.simulation.Simulation(
        "real",
        [
            mp.simulation.Minimize(
                "em",
                "steepest-descent",
                mp.simulation.ForceTolerance.MaxAtom(10.0),
                500,
            ),
            _bath("nvt"),
        ],
    )


def _bath(name: str) -> mp.simulation.Dynamics:
    return mp.simulation.Dynamics(
        name,
        100,
        1.0,
        thermostat=mp.simulation.Thermostat.Langevin(
            temperature=300.0, friction=0.01, seed=42
        ),
        velocities=mp.simulation.Velocities(300.0, 7),
    )


@pytest.fixture
def bath() -> mp.simulation.Simulation:
    """Langevin dynamics alone, which all three engines run."""
    return mp.simulation.Simulation("real", [_bath("nvt")])
