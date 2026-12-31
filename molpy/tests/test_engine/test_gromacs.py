"""``GromacsEngine``: one ``.mdp`` per stage, and the stages chained.

What an ``.mdp`` says is molrs's (the writer's own tests); these check what
the engine composes: the files and their names, nothing written on a
refusal, the ``grompp`` / ``mdrun`` commands, each stage started from the
previous one's structure (and, after dynamics, its checkpoint), and the last
structure read back.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest

import molpy as mp
from molpy.ff import ir
from tests.conftest import capture


def _gmx(**settings) -> mp.engine.GromacsEngine:
    config = mp.config.load_config({"engine": {"gromacs": settings}})
    return mp.engine.GromacsEngine(config=config, check_executable=False)


def _three_stages() -> mp.simulation.Simulation:
    """Minimise, then two dynamics stages: the chain's three cases."""

    def bath(name: str) -> mp.simulation.Dynamics:
        return mp.simulation.Dynamics(
            name,
            100,
            1.0,
            thermostat=mp.simulation.Thermostat.Langevin(
                temperature=300.0, friction=0.01, seed=42
            ),
        )

    return mp.simulation.Simulation(
        "real",
        [
            mp.simulation.Minimize(
                "em", "steepest-descent", mp.simulation.ForceTolerance.MaxAtom(10.0), 50
            ),
            bath("nvt"),
            bath("prod"),
        ],
    )


def test_writes_the_structure_the_topology_and_an_mdp_per_stage(
    tmp_path, system, tip3p
):
    simulation = _three_stages()
    engine = mp.engine.GromacsEngine(prefix="w", check_executable=False)
    paths = engine.generate_inputs(system, tip3p, simulation, tmp_path)
    assert {key: p.name for key, p in paths.items()} == {
        "input": "em.mdp",
        "gro": "w.gro",
        "top": "w.top",
        "em.mdp": "em.mdp",
        "nvt.mdp": "nvt.mdp",
        "prod.mdp": "prod.mdp",
    }
    for stage in ("em", "nvt", "prod"):
        assert paths[f"{stage}.mdp"].read_text(encoding="utf-8") == capture(
            mp.io.gromacs.GromacsMdpWriter().write, simulation, stage, tip3p, system
        )
    assert paths["gro"].read_text(encoding="utf-8").splitlines()[1].strip() == "3"
    top = paths["top"].read_text(encoding="utf-8")
    for directive in ("[ moleculetype ]", "[ angles ]", "[ molecules ]"):
        assert directive in top


def test_a_box_free_frame_is_refused_before_any_file(tmp_path, system, tip3p, bath):
    """GROMACS's Verlet scheme is periodic only."""
    system.box = None
    with pytest.raises(ir.NoEngineFormError) as refused:
        _gmx().generate_inputs(system, tip3p, bath, tmp_path / "out")
    assert (refused.value.engine, refused.value.category) == ("GROMACS", "box")
    assert not (tmp_path / "out").exists()


def test_run_grompps_then_mdruns_the_input_mdp(tmp_path, system, tip3p, monkeypatch):
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    engine = _gmx(launcher=["mpirun", "-np", "4"])
    paths = engine.generate_inputs(system, tip3p, _three_stages(), tmp_path)
    engine.run(mp.engine.Script.from_path(paths["input"]), workdir=tmp_path)
    assert calls == [
        ["gmx", "grompp", "-f", "em.mdp", "-c", "system.gro"]
        + ["-p", "system.top", "-o", "em.tpr"],
        ["mpirun", "-np", "4", "gmx", "mdrun", "-deffnm", "em"],
    ]


def _fake_gromacs(system: mp.Frame, calls: list[list[str]], box: mp.Box):
    """``subprocess.run`` as GROMACS: ``mdrun -deffnm <stem>`` writes
    ``<stem>.gro`` (the atoms moved 0.1 Å per stage, in *box*), and a
    checkpoint unless the stage minimises."""

    def run(cmd, *, cwd, **_):
        calls.append(cmd)
        if cmd[1] == "mdrun":
            stem = cmd[-1]
            moved = system.copy()
            moved["atoms"]["x"] = moved["atoms"]["x"] + 0.1 * (
                sum(c[1] == "mdrun" for c in calls)
            )
            moved.box = box
            mp.io.write_gro(Path(cwd) / f"{stem}.gro", moved)
            mdp = (Path(cwd) / f"{stem}.mdp").read_text(encoding="utf-8")
            if "= steep" not in mdp:
                (Path(cwd) / f"{stem}.cpt").write_bytes(b"checkpoint")
        return subprocess.CompletedProcess(cmd, 0)

    return run


def test_simulate_starts_each_stage_from_the_one_before(
    tmp_path, system, tip3p, monkeypatch
):
    """A stage after a minimisation reads its structure only (EM writes no
    checkpoint); a stage after dynamics reads its checkpoint too, which
    carries the velocities."""
    calls: list[list[str]] = []
    box = mp.Box(mp.core.Cell.lengths([31.0] * 3))
    monkeypatch.setattr(subprocess, "run", _fake_gromacs(system, calls, box))
    before = np.array(system["atoms"]["x"])
    final = _gmx().simulate(system, tip3p, _three_stages(), workdir=tmp_path)

    grompps = [cmd for cmd in calls if cmd[1] == "grompp"]
    assert [cmd[cmd.index("-f") + 1] for cmd in grompps] == [
        "em.mdp",
        "nvt.mdp",
        "prod.mdp",
    ]
    assert [cmd[cmd.index("-c") + 1] for cmd in grompps] == [
        "system.gro",
        "em.gro",
        "nvt.gro",
    ]
    assert [cmd[cmd.index("-t") + 1] if "-t" in cmd else None for cmd in grompps] == [
        None,
        None,
        "nvt.cpt",
    ]
    # The last stage's structure, three stages of 0.1 Å each, in its box.
    np.testing.assert_allclose(final["atoms"]["x"], before + 0.3, atol=1e-3)
    np.testing.assert_allclose(final.box.matrix, box.matrix, atol=1e-3)
    assert list(final["atoms"]["type"]) == ["OW", "HW", "HW"]
    np.testing.assert_array_equal(system["atoms"]["x"], before)


def test_a_dynamics_stage_that_leaves_no_checkpoint_raises(
    tmp_path, system, tip3p, bath, monkeypatch
):
    def run(cmd, *, cwd, **_):
        if cmd[1] == "mdrun":
            mp.io.write_gro(Path(cwd) / "nvt.gro", system)
            (Path(cwd) / "nvt.log").write_text("Fatal error: disk full\n", "utf-8")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(mp.tool.ToolError, match="disk full") as raised:
        _gmx().simulate(system, tip3p, bath, workdir=tmp_path)
    assert "nvt.cpt" in raised.value.reason
