"""The seam of ``molpy.simulation`` and the engine input writers.

The Rust tests (``crates/molrs-core/src/simulation/tests.rs`` and each codec's
``tests.rs`` under ``crates/molrs-io/src/io``) own the translations and the
refusals; these prove the values cross, the writers write, and the errors
map: a refusal to ``molpy.ff.ir.NoEngineFormError`` with its fields, a domain
error to ``ValueError``.
"""

from __future__ import annotations

from conftest import capture

from pathlib import Path

import molpy as mp
import numpy as np
import pytest
from molpy.ff import ir

sim = mp.simulation


def _water(periodic: bool = True) -> mp.core.Frame:
    atoms = mp.core.Block()
    atoms.insert("x", np.array([0.0, 0.9572, -0.24]))
    atoms.insert("y", np.array([0.0, 0.0, 0.9266]))
    atoms.insert("z", np.zeros(3))
    atoms.insert("charge", np.array([-0.8, 0.4, 0.4]))
    atoms.insert("type", ["OW", "HW", "HW"])
    atoms.insert("mol_id", np.array([1, 1, 1], dtype=np.uint64))
    frame = mp.core.Frame()
    frame["atoms"] = atoms
    if periodic:
        frame.box = mp.core.Box.cube(30.0)
    return frame


def _forcefield() -> mp.ff.forcefield.ForceField:
    ff = mp.ff.forcefield.ForceField("water", units="real")
    ff.def_style("pair", "lj/cut", {"cutoff": 10.0})
    ff.def_style("pair", "coul/long/pme", {"cutoff": 10.0})
    return ff


def _bath() -> sim.Dynamics:
    return sim.Dynamics(
        "bath",
        1000,
        1.0,
        thermostat=sim.Thermostat.Langevin(temperature=300.0, friction=0.01, seed=42),
        velocities=sim.Velocities(300.0, 7),
        thermo_every=10,
    )


def test_a_simulation_hands_back_the_stages_it_was_built_from() -> None:
    relax = sim.Minimize(
        "relax",
        "conjugate-gradient",
        sim.ForceTolerance.MaxAtom(1.0),
        500,
        energy_tolerance=1e-6,
    )
    simulation = sim.Simulation("real", [relax, _bath()])

    assert simulation.units == "real"
    first, second = simulation.stages
    assert isinstance(first, sim.Minimize) and isinstance(second, sim.Dynamics)
    assert (first.name, first.minimizer, first.max_iterations) == (
        "relax",
        "conjugate-gradient",
        500,
    )
    assert first.tolerance == sim.ForceTolerance.MaxAtom(1.0)
    assert (first.energy_tolerance, first.max_evaluations) == (1e-6, None)

    bath = simulation.stage("bath")
    assert bath.thermostat == sim.Thermostat.Langevin(
        temperature=300.0, friction=0.01, seed=42
    )
    assert bath.barostat is None
    assert bath.constraints == "none"
    assert (bath.velocities.temperature, bath.velocities.seed) == (300.0, 7)
    assert (bath.trajectory_every, bath.thermo_every) == (None, 10)
    match bath.thermostat:
        case sim.Thermostat.Langevin(temperature, friction, seed):
            assert (temperature, friction, seed) == (300.0, 0.01, 42)
        case _:
            pytest.fail("a Langevin thermostat matches its variant")


def test_a_missing_stage_is_a_key_error() -> None:
    with pytest.raises(KeyError, match="no stage `prod`"):
        sim.Simulation("real", [_bath()]).stage("prod")


def test_what_the_simulation_refuses_is_a_value_error() -> None:
    with pytest.raises(ValueError, match="timestep must be > 0"):
        sim.Simulation("real", [sim.Dynamics("md", 10, 0.0)])
    npt = sim.Dynamics(
        "npt",
        10,
        1.0,
        barostat=sim.Barostat.MonteCarlo(pressure=1.0, frequency=25, seed=1),
    )
    with pytest.raises(ValueError, match="has no thermostat"):
        sim.Simulation("real", [npt])
    with pytest.raises(ValueError, match="furlongs"):
        sim.Simulation("furlongs", [_bath()])
    with pytest.raises(ValueError):
        sim.Minimize("em", "newton", sim.ForceTolerance.Rms(1.0), 10)
    with pytest.raises(ValueError):
        sim.Dynamics("md", 10, 1.0, constraints="h-bond")
    with pytest.raises(TypeError, match="Minimize or a Dynamics"):
        sim.Simulation("real", ["bath"])


def test_each_engine_writes_the_simulation() -> None:
    simulation = sim.Simulation("real", [_bath()])
    ff, frame = _forcefield(), _water()

    lammps = capture(
        mp.io.lammps.LammpsInputWriter("system.data", "system.in.settings").write,
        simulation,
        ff,
        frame,
    )
    # damp = 1/γ = 100 fs.
    assert "\nfix thermostat all langevin 300 300 100 42\n" in lammps
    assert lammps.endswith("write_data final.data nocoeff\n")

    mdp = capture(mp.io.gromacs.GromacsMdpWriter().write, simulation, "bath", ff, frame)
    assert "\nintegrator               = sd\n" in mdp
    assert "\ncoulombtype              = PME\n" in mdp

    openmm = capture(
        mp.io.openmm_script.OpenmmScriptWriter(
            "system.pdb", "forcefield.xml", platform="CPU"
        ).write,
        simulation,
        ff,
        frame,
    )
    assert 'platform = openmm.Platform.getPlatformByName("CPU")' in openmm
    assert "openmm.LangevinMiddleIntegrator(300*unit.kelvin, " in openmm


def test_a_writer_writes_a_file_at_a_path(tmp_path: Path) -> None:
    path = tmp_path / "bath.mdp"
    simulation = sim.Simulation("real", [_bath()])
    mp.io.gromacs.GromacsMdpWriter().write(
        path, simulation, "bath", _forcefield(), _water()
    )
    assert path.read_text(encoding="utf-8").startswith(
        "; GROMACS run parameters written by molrs: stage bath (dynamics)\n"
    )


def test_a_refusal_is_a_no_engine_form_error_and_writes_nothing() -> None:
    relax = sim.Minimize("relax", "lbfgs", sim.ForceTolerance.Norm(1.0), 10)
    simulation = sim.Simulation("real", [relax])
    buffer = bytearray()
    with pytest.raises(ir.NoEngineFormError) as refused:
        mp.io.lammps.LammpsInputWriter("a.data", "a.in").write(
            buffer, simulation, _forcefield(), _water()
        )
    assert (refused.value.engine, refused.value.category, refused.value.style) == (
        "LAMMPS",
        "minimizer",
        "lbfgs",
    )
    assert buffer == bytearray()

    with pytest.raises(ir.NoEngineFormError) as refused:
        capture(
            mp.io.gromacs.GromacsMdpWriter().write,
            sim.Simulation("real", [_bath()]),
            "bath",
            _forcefield(),
            _water(periodic=False),
        )
    assert (refused.value.category, refused.value.style) == ("box", "free")


def test_a_writer_error_that_is_no_refusal_is_a_value_error() -> None:
    simulation = sim.Simulation("real", [_bath()])
    with pytest.raises(ValueError, match="no stage named `prod`"):
        capture(
            mp.io.gromacs.GromacsMdpWriter().write,
            simulation,
            "prod",
            _forcefield(),
            _water(),
        )
    with pytest.raises(ValueError):
        mp.io.lammps.LammpsInputWriter("a.data", "a.in", units="furlongs")
