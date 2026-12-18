"""Physical parameters that a complete LAMMPS deck must carry into its script."""

import pytest

import molpy as mp


def test_deck_preserves_the_electrostatic_prefactor_and_bond_precision(tmp_path):
    k = 120.1234567890123
    r0 = 1.501234567890123
    ff = mp.ff.forcefield.ForceField("charged-dimer", units="real")
    ff.set_special_bonds([0.0, 0.0, 0.5], [0.0, 0.0, 0.5])
    atom = ff.def_style("atom", "full").def_type("C", mass=12.011)
    ff.def_style("bond", "harmonic").def_type("stretch", atom, atom, k=k, r0=r0)
    ff.def_style("pair", "lj/cut", {"cutoff": 10.0, "mixing": "geometric"}).def_type(
        "C", atom, sigma=3.4, epsilon=0.1
    )
    prefactor = 18.2223**2
    coul = ff.def_style(
        "pair", "coul/cut", {"coulomb": prefactor, "dielectric": 2.0, "cutoff": 10.0}
    )
    frame = mp.Frame(
        blocks={
            "atoms": {
                "type": ["C", "C", "C"],
                "charge": [1.0, -1.0, 0.0],
                "x": [0.0, 1.5, 4.0],
                "y": [0.0] * 3,
                "z": [0.0] * 3,
            },
            "bonds": {"atomi": [0], "atomj": [1], "type": ["stretch"]},
            "pairs": {"atomi": [0], "atomj": [1], "n_bonds": [1]},
        }
    )

    class FieldOwner:
        def __molpy_forcefield__(self):
            return ff

    owner = FieldOwner()
    mp.io.write_mrec(tmp_path / "chain.mrec", frame=frame, forcefield=owner)
    saved = mp.io.mrec.MrecFile(tmp_path / "chain.mrec").forcefield().to_forcefield()
    assert (
        saved.get_style("bond", "harmonic").get_type_by_name("stretch").params["k"] == k
    )
    paths = mp.io.write_lammps_inputs(
        tmp_path, frame=frame, forcefield=owner, body="run 0"
    )
    input_lines = paths["input"].read_text(encoding="utf-8").splitlines()
    dielectric = float(
        next(line.split()[1] for line in input_lines if line.startswith("dielectric "))
    )
    assert mp.core.constants.COULOMB_REAL / dielectric == pytest.approx(
        prefactor / 2.0, rel=1e-14
    )
    settings = paths["settings"].read_text(encoding="utf-8").splitlines()
    bond = next(line.split() for line in settings if line.startswith("bond_coeff "))
    assert tuple(map(float, bond[-2:])) == (k, r0)
    written_atoms = mp.io.read_lammps_data(paths["data"])["atoms"]
    assert list(written_atoms["mol_id"]) == [1, 1, 2]
    assert "mol_id" not in frame["atoms"]
    assert coul.params["dielectric"] == 2.0


def test_inline_box_and_in_memory_bytes_match_written_files(tmp_path):
    ff = mp.ff.forcefield.ForceField("gas", units="real")
    ff.set_special_bonds([0.0, 0.0, 0.5], [0.0, 0.0, 0.5])
    atom = ff.def_style("atom", "full").def_type("C", mass=12.0)
    ff.def_style("pair", "lj/cut", {"cutoff": 10.0, "mixing": "arithmetic"}).def_type(
        "C", atom, sigma=3.4, epsilon=0.1
    )
    frame = mp.Frame(
        blocks={
            "atoms": {"type": ["C"], "x": [0.0], "y": [0.0], "z": [0.0]},
        }
    )
    kwargs = dict(
        frame=frame,
        forcefield=ff,
        inline=True,
        fixed_boundary=True,
        prefix="gas",
        body="include gas.in.settings\nrun 0",
    )
    with pytest.raises(ValueError, match="box"):
        mp.io.write_lammps_inputs(None, **kwargs)
    frame.box = mp.Box.ortho([10.0] * 3, origin=[-5.0] * 3, pbc=[False, True, False])
    deck = mp.io.write_lammps_inputs(None, **kwargs)
    assert set(deck) == {"input", "data"}
    assert all(isinstance(data, bytes) for data in deck.values())
    script = deck["input"].decode("utf-8")
    assert "boundary f p f\n" in script
    assert (
        script.index("units real")
        < script.index("read_data gas.data")
        < script.index("pair_coeff ")
    )
    assert [line for line in script.splitlines() if line.startswith("include ")] == [
        "include gas.in.settings"
    ]
    paths = mp.io.write_lammps_inputs(tmp_path, **kwargs)
    assert {k: v.read_bytes() for k, v in paths.items()} == deck
    assert {p.name for p in tmp_path.iterdir()} == {"gas.in", "gas.data"}
    frame.box = mp.Box.ortho([10.0] * 3, origin=[1.0] * 3, pbc=[False] * 3)
    with pytest.raises(ValueError, match="outside"):
        mp.io.write_lammps_inputs(tmp_path / "bad", **kwargs)
    assert not (tmp_path / "bad").exists()
