"""Per-atom LAMMPS command values and validation."""

import pytest

import molpy as mp


def test_position_and_charge_retain_precision() -> None:
    atom = mp.io.lammps.LammpsAtomSet(21)
    assert atom.charge(1.25) == "set atom 21 charge 1.25"
    xyz = (1.2345678901234567, -1e-7, 3.5)
    parts = atom.position(xyz).split()
    assert parts[:3] == ["set", "atom", "21"]
    assert parts[3::2] == ["x", "y", "z"]
    assert tuple(map(float, parts[4::2])) == xyz


def test_invalid_atom_command() -> None:
    with pytest.raises(ValueError, match="ID"):
        mp.io.lammps.LammpsAtomSet(0)
    atom = mp.io.lammps.LammpsAtomSet(1)
    with pytest.raises(ValueError, match="finite"):
        atom.charge(float("inf"))
    with pytest.raises(ValueError, match="finite"):
        atom.position([0, float("nan"), 0])
