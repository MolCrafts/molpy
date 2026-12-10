"""``OpenmmEngine``: the structure, force field and script of a simulation,
and its run read back.

What the script says is molrs's (the writer's own tests); these check what
the engine composes: the three files, the PDB and the XML agreeing on
residue atom names, nothing written on a refusal, and ``simulate``
returning the structure the script wrote. OpenMM is never imported.
"""

from __future__ import annotations

import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

import molpy as mp
from molpy.ff import ir
from tests.conftest import capture


@pytest.fixture
def engine() -> mp.engine.OpenmmEngine:
    return mp.engine.OpenmmEngine(check_executable=False)


class TestOpenmmEngineInit:
    def test_key(self, engine):
        assert engine.key == "engine.openmm"

    def test_extension(self, engine):
        assert engine._get_default_extension() == ".py"

    def test_default_executable(self, engine):
        assert engine.executable == "python"

    def test_check_executable_false_does_not_raise(self):
        config = mp.config.load_config(
            {"engine": {"openmm": {"executable": "no_such_xyz"}}}
        )
        mp.engine.OpenmmEngine(config=config, check_executable=False)


def _pdb_atom_names(path: Path) -> list[str]:
    return [
        line[12:16].strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.startswith(("ATOM", "HETATM"))
    ]


def test_writes_the_structure_the_force_field_and_the_script(
    tmp_path, system, tip3p, bath
):
    engine = mp.engine.OpenmmEngine(platform="CPU", check_executable=False)
    paths = engine.generate_inputs(system, tip3p, bath, tmp_path)
    assert {key: p.name for key, p in paths.items()} == {
        "input": "simulate.py",
        "pdb": "system.pdb",
        "forcefield": "forcefield.xml",
    }
    assert paths["input"].read_text(encoding="utf-8") == capture(
        mp.io.openmm_script.OpenmmScriptWriter(
            "system.pdb", "forcefield.xml", platform="CPU", final_pdb="final.pdb"
        ).write,
        bath,
        tip3p,
        system,
    )


def test_the_force_field_carries_the_pdb_residue_templates(
    engine, tmp_path, system, tip3p, bath
):
    """createSystem matches every PDB residue against a <Residue> template
    by its atom names: the XML has one per residue, named as the PDB names
    its atoms."""
    paths = engine.generate_inputs(system, tip3p, bath, tmp_path)
    residues = ET.parse(paths["forcefield"]).getroot().find("Residues")
    assert residues is not None
    (template,) = residues.findall("Residue")
    atoms = template.findall("Atom")
    assert [atom.get("name") for atom in atoms] == _pdb_atom_names(paths["pdb"])
    assert [atom.get("type") for atom in atoms] == ["OW", "HW", "HW"]


def test_a_refusal_writes_no_file(engine, tmp_path, system, tip3p):
    """OpenMM has no V-rescale thermostat: refused by name, nothing written."""
    simulation = mp.simulation.Simulation(
        "real",
        [
            mp.simulation.Dynamics(
                "nvt",
                10,
                1.0,
                thermostat=mp.simulation.Thermostat.VRescale(
                    temperature=300.0, tau=100.0, seed=1
                ),
            )
        ],
    )
    with pytest.raises(ir.NoEngineFormError) as refused:
        engine.generate_inputs(system, tip3p, simulation, tmp_path / "out")
    assert (refused.value.engine, refused.value.style) == ("OpenMM", "v-rescale")
    assert not (tmp_path / "out").exists()


def test_simulate_returns_the_structure_the_script_wrote(
    engine, tmp_path, system, tip3p, bath, monkeypatch
):
    box = mp.Box(mp.core.Cell.lengths([29.0] * 3))
    before = np.array(system["atoms"]["x"])
    calls = []

    def openmm(cmd, *, cwd, **_):
        calls.append(cmd)
        moved = system.copy()
        moved["atoms"]["x"] = moved["atoms"]["x"] + 0.25
        moved.box = box
        mp.io.write_pdb(Path(cwd) / "final.pdb", moved)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", openmm)
    final = engine.simulate(system, tip3p, bath, workdir=tmp_path)
    assert calls == [["python", "simulate.py"]]
    np.testing.assert_allclose(final["atoms"]["x"], before + 0.25, atol=1e-3)
    np.testing.assert_allclose(final.box.matrix, box.matrix, atol=1e-3)
    np.testing.assert_array_equal(system["atoms"]["x"], before)


def test_a_script_that_writes_no_structure_raises(
    engine, tmp_path, system, tip3p, bath, monkeypatch
):
    monkeypatch.setattr(
        subprocess, "run", lambda cmd, **_: subprocess.CompletedProcess(cmd, 0)
    )
    with pytest.raises(mp.tool.ToolError, match="did not write final.pdb"):
        engine.simulate(system, tip3p, bath, workdir=tmp_path)
