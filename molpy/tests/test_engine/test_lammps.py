"""``LammpsEngine``: the deck of a simulation, and its run read back.

What the input script and the settings say is molrs's (the writers' own
tests); these check what the engine composes: the three files agree on
their names, units and atom style, nothing is written on a refusal, and
``simulate`` returns the state LAMMPS wrote.
"""

from __future__ import annotations

import subprocess
from unittest.mock import patch

import numpy as np
import pytest

import molpy as mp
from molpy.ff import ir
from tests.conftest import capture


def _engine(**kw) -> mp.engine.LammpsEngine:
    config = mp.config.load_config({"engine": {"lammps": {"executable": "lmp"}}})
    return mp.engine.LammpsEngine(config=config, check_executable=False, **kw)


def _data_style(path) -> str:
    (header,) = [
        line
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.startswith("Atoms")
    ]
    return header.split("#")[1].strip()


def test_init_autodetects_executable() -> None:
    """``LammpsEngine()`` resolves a binary name without requiring it on PATH."""
    engine = mp.engine.LammpsEngine(check_executable=False)
    assert engine.executable in {"lmp", "lmp_serial", "lmp_mpi"}


def test_the_deck_is_the_three_writers_output(tmp_path, system, tip3p, bath):
    paths = _engine(prefix="w").generate_inputs(system, tip3p, bath, tmp_path)
    assert {key: p.name for key, p in paths.items()} == {
        "input": "w.in",
        "data": "w.data",
        "settings": "w.in.settings",
    }
    assert paths["input"].read_text(encoding="utf-8") == capture(
        mp.io.lammps.LammpsInputWriter(
            "w.data", "w.in.settings", atom_style="full"
        ).write,
        bath,
        tip3p,
        system,
    )
    assert paths["settings"].read_text(encoding="utf-8") == capture(
        mp.io.lammps.LammpsForcefieldWriter(
            system, skip_units=True, units="real"
        ).write,
        tip3p,
    )
    assert _data_style(paths["data"]) == "full"
    assert "3 atoms" in paths["data"].read_text(encoding="utf-8")


def test_units_reach_all_three_files(tmp_path, system, tip3p, bath):
    paths = _engine(units="metal").generate_inputs(system, tip3p, bath, tmp_path)
    assert "units metal" in paths["input"].read_text(encoding="utf-8").splitlines()
    title = paths["data"].read_text(encoding="utf-8").splitlines()[0]
    assert title.endswith("units = metal")
    assert paths["settings"].read_text(encoding="utf-8") == capture(
        mp.io.lammps.LammpsForcefieldWriter(
            system, skip_units=True, units="metal"
        ).write,
        tip3p,
    )
    # 1 fs is 0.001 ps.
    assert "timestep 0.001" in paths["input"].read_text(encoding="utf-8").splitlines()


def test_the_atom_style_is_the_frames_unless_named(tmp_path, tip3p, bath):
    """An argon pair (no charge, no mol_id) is ``atomic`` in the data file
    and the script alike; a named style (``charge``, a column ``atomic``
    leaves out) is both files'."""
    ff = mp.ff.forcefield.ForceField("ar", units="real")
    ff.set_special_bonds([0.0, 0.0, 1.0], [0.0, 0.0, 1.0])
    ar = ff.def_style("atom", "full").def_type("AR", mass=39.948)
    ff.def_style("pair", "lj/cut", {"cutoff": 8.0, "mixing": "arithmetic"}).def_type(
        "AR", ar, epsilon=0.238, sigma=3.405
    )
    frame = mp.Frame(
        blocks={
            "atoms": {
                "type": ["AR", "AR"],
                "x": [0.0, 4.0],
                "y": [0.0, 0.0],
                "z": [0.0, 0.0],
            }
        }
    )
    frame.box = mp.Box(mp.core.Cell.lengths([20.0] * 3))
    paths = _engine().generate_inputs(frame, ff, bath, tmp_path / "a")
    assert "atom_style atomic" in paths["input"].read_text(encoding="utf-8")
    assert _data_style(paths["data"]) == "atomic"

    charged = frame.copy()
    charged["atoms"]["charge"] = [0.5, -0.5]
    paths = _engine(atom_style="charge").generate_inputs(
        charged, ff, bath, tmp_path / "b"
    )
    assert "atom_style charge" in paths["input"].read_text(encoding="utf-8")
    assert _data_style(paths["data"]) == "charge"


def test_masses_come_from_the_force_field(tmp_path, water, tip3p, bath):
    """A frame without a ``mass`` column gets its atom types' masses."""
    frame = water.to_frame()
    del frame["atoms"]["mass"]
    frame.box = mp.Box(mp.core.Cell.lengths([30.0] * 3))
    paths = _engine().generate_inputs(frame, tip3p, bath, tmp_path)
    data = paths["data"].read_text(encoding="utf-8")
    masses = data[data.index("Masses") : data.index("Atoms")].split()
    assert "15.999" in masses and "1.008" in masses
    assert "mass" not in frame["atoms"]


def test_the_long_range_solver_is_the_engines_to_choose(
    tmp_path, system, tip3p_pme, bath
):
    script = (
        _engine(kspace_style="ewald 1.0e-5")
        .generate_inputs(system, tip3p_pme, bath, tmp_path)["input"]
        .read_text(encoding="utf-8")
        .splitlines()
    )
    assert [line for line in script if line.startswith("kspace_style")] == [
        "kspace_style ewald 1.0e-5"
    ]


def test_a_refusal_writes_no_file(tmp_path, system, tip3p):
    """LAMMPS has no atomic L-BFGS: refused by name, the directory untouched."""
    simulation = mp.simulation.Simulation(
        "real",
        [
            mp.simulation.Minimize(
                "em", "lbfgs", mp.simulation.ForceTolerance.MaxAtom(1.0), 10
            )
        ],
    )
    with pytest.raises(ir.NoEngineFormError) as refused:
        _engine().generate_inputs(system, tip3p, simulation, tmp_path / "deck")
    assert (refused.value.engine, refused.value.style) == ("LAMMPS", "lbfgs")
    assert not (tmp_path / "deck").exists()


def _final_data(cwd, frame: mp.Frame, *, order, shift, box) -> None:
    """What ``write_data final.data`` leaves: *frame*'s atoms in *order*,
    moved by *shift*, in *box*."""
    final = frame.copy()
    atoms = final["atoms"]
    for key in atoms.keys():
        atoms[key] = np.asarray(atoms[key])[order]
    atoms["x"] = atoms["x"] + shift
    final.box = box
    mp.io.write_lammps_data(cwd / "final.data", final, atom_style="full")


def test_simulate_returns_the_final_state_by_atom_id(tmp_path, system, tip3p, bath):
    """LAMMPS writes the atoms in any order: they are matched by ``id``, and a
    periodic frame takes the final box (a barostat changes it)."""
    system["atoms"]["id"] = np.array([1, 2, 3], dtype=np.uint64)
    before = np.array(system["atoms"]["x"])
    box = mp.Box(mp.core.Cell.lengths([31.0] * 3))

    def lammps(argv, *, cwd, **_):
        assert argv[:3] == ["lmp", "-in", "system.in"]
        _final_data(cwd, system, order=[2, 0, 1], shift=0.5, box=box)
        return subprocess.CompletedProcess(argv, 0, None, None)

    with patch("subprocess.run", side_effect=lammps):
        final = _engine().simulate(system, tip3p, bath, workdir=tmp_path)
    np.testing.assert_allclose(final["atoms"]["x"], before + 0.5, atol=1e-6)
    np.testing.assert_allclose(final.box.matrix, box.matrix)
    assert list(final["atoms"]["type"]) == ["OW", "HW", "HW"]
    np.testing.assert_array_equal(system["atoms"]["x"], before)


def test_a_box_free_frame_comes_back_box_free(tmp_path, water, tip3p, bath):
    """LAMMPS shrink-wraps a box-free frame (``boundary s s s``) and writes the
    wrapped box; the frame stays a non-periodic system."""
    frame = water.to_frame()

    def lammps(argv, *, cwd, **_):
        _final_data(cwd, frame, order=[0, 1, 2], shift=0.0, box=None)
        return subprocess.CompletedProcess(argv, 0, None, None)

    with patch("subprocess.run", side_effect=lammps):
        final = _engine().simulate(frame, tip3p, bath, workdir=tmp_path)
    assert "boundary s s s" in (tmp_path / "system.in").read_text(encoding="utf-8")
    assert final.box is None


def test_a_run_that_writes_no_final_state_raises_with_the_log_tail(
    tmp_path, system, tip3p, bath
):
    def lammps(argv, *, cwd, **_):
        (cwd / "log.lammps").write_text(
            "run 100\nERROR: Lost atoms\n", encoding="utf-8"
        )
        return subprocess.CompletedProcess(argv, 0, None, None)

    with (
        patch("subprocess.run", side_effect=lammps),
        pytest.raises(mp.tool.ToolError, match="ERROR: Lost atoms") as raised,
    ):
        _engine().simulate(system, tip3p, bath, workdir=tmp_path)
    assert raised.value.tool == "engine.lammps"
    assert "final.data" in raised.value.reason
