"""The LAMMPS deck of a force field with induced dipoles, at the binding's seam."""

import numpy as np
import pytest

import molpy as mp


def _water_ion(polarizability):
    return mp.Frame(
        blocks={
            "atoms": {
                "type": ["OW", "HW", "HW", "NA"],
                "charge": [-0.8, 0.4, 0.4, 1.0],
                "polarizability": polarizability,
                "thole": [0.39] * 4,
                "x": [0.0, 0.9572, -0.24, -1.8],
                "y": [0.0, 0.0, 0.9266, -1.9],
                "z": [0.0, 0.0, 0.0, 0.5],
            },
            "bonds": {"atomi": [0, 0], "atomj": [1, 2], "type": ["OW-HW"] * 2},
        }
    )


def _forcefield(scheme):
    ff = mp.ff.forcefield.ForceField("water-ion", units="real")
    ff.set_special_bonds([0.0, 0.0, 0.5], [0.0, 0.0, 0.8])
    atom = ff.def_style("atom", "full")
    lj = ff.def_style("pair", "lj/cut", {"cutoff": 9.0, "mixing": "arithmetic"})
    types = {}
    for name, mass, epsilon, sigma in [
        ("OW", 15.999, 0.16, 3.0),
        ("HW", 1.008, 0.04, 1.0),
        ("NA", 22.99, 0.09, 2.5),
    ]:
        types[name] = atom.def_type(name, mass=mass)
        lj.def_type(name, types[name], epsilon=epsilon, sigma=sigma)
    ff.def_style(
        "pair",
        "coul/cut",
        {
            "coulomb": mp.core.constants.COULOMB_REAL,
            "dielectric": 1.0,
            "cutoff": 10.0,
        },
    )
    ff.def_style("bond", "harmonic").def_type(
        "OW-HW", types["OW"], types["HW"], k=450.0, r0=0.9572
    )
    if scheme is not None:
        ff.def_style("polarization", "thole", {"scheme": scheme})
    return ff


def test_a_thole_field_returns_the_two_tinker_files_beside_the_deck(tmp_path):
    frame = _water_ion([0.84, 0.5, 0.5, 0.25])
    paths = mp.io.write_lammps_inputs(
        tmp_path / "polar", frame=frame, forcefield=_forcefield("direct"), body="run 0"
    )
    assert sorted(paths) == ["data", "init", "input", "key", "prm", "settings"]
    assert paths["prm"].name == "system.prm" and paths["key"].name == "system.key"
    prm = paths["prm"].read_text(encoding="utf-8").splitlines()
    assert "polarization DIRECT" in prm
    assert "polarize 1 0.84 0.39 2 3" in prm
    assert paths["key"].read_text(encoding="utf-8").splitlines()[0] == "cutoff 10"
    assert (
        "pair_coeff * * amoeba system.prm system.key"
        in paths["settings"].read_text(encoding="utf-8").splitlines()
    )

    plain = mp.io.write_lammps_inputs(
        tmp_path / "plain", frame=frame, forcefield=_forcefield(None), body="run 0"
    )
    assert sorted(plain) == ["data", "init", "input", "settings"]


def test_a_thole_field_lammps_cannot_run_is_a_value_error(tmp_path):
    ff = _forcefield("mutual")
    frame = _water_ion([0.84, 0.5, 0.5, 0.25])
    with pytest.raises(ValueError, match="requires real units, not 'metal'"):
        mp.io.write_lammps_inputs(tmp_path, frame=frame, forcefield=ff, units="metal")
    with pytest.raises(ValueError, match="polarizability is 0 at row 3"):
        mp.io.write_lammps_inputs(
            tmp_path, frame=_water_ion([0.84, 0.5, 0.5, 0.0]), forcefield=ff
        )
    assert not list(tmp_path.iterdir())


def test_inline_thole_settings_keep_the_two_external_type_files():
    frame = _water_ion([0.84, 0.5, 0.5, 0.25])
    deck = mp.io.write_lammps_inputs(
        None,
        frame=frame,
        forcefield=_forcefield("direct"),
        inline=True,
        prefix="ion",
        body="run 0",
    )
    assert set(deck) == {"input", "data", "prm", "key"}
    assert b"pair_coeff * * amoeba ion.prm ion.key\n" in deck["input"]
    assert b"polarization DIRECT\n" in deck["prm"]
    assert deck["key"].startswith(b"cutoff 10\n")


def test_tinker_types_survive_data_io_and_must_match_a_deck():
    frame = _water_ion([0.84, 0.5, 0.5, 0.25])
    frame["atoms"]["id"] = np.array([7, 4, 2, 8], dtype=np.uint64)
    frame["atoms"]["tinker_type"] = frame["atoms"]["id"]
    ff = _forcefield("direct")
    data = mp.io.write_lammps_inputs(None, frame=frame, forcefield=ff)["data"]
    assert data.count(b"Tinker Types") == 1
    restored = mp.io.read_lammps_data(data, atom_style="full")
    assert restored["atoms"]["tinker_type"].tolist() == [7, 4, 2, 8]
    restored["atoms"]["tinker_type"] = np.array([4, 4, 2, 4], dtype=np.uint64)
    buf = bytearray()
    mp.io.write_lammps_data(buf, restored, atom_style="full")
    assert buf.endswith(b"\nTinker Types\n\n7 4\n4 4\n2 2\n8 4\n")
    frame["atoms"]["tinker_type"] = restored["atoms"]["tinker_type"]
    with pytest.raises(ValueError, match="Tinker Types"):
        mp.io.write_lammps_inputs(None, frame=frame, forcefield=ff)
    with pytest.raises(ValueError, match="Tinker Types"):
        mp.io.write_lammps_inputs(None, frame=frame, forcefield=_forcefield(None))
    restored["atoms"]["tinker_type"] = np.array([1, 0, 2, 3], dtype=np.uint64)
    with pytest.raises(ValueError, match="Tinker Types"):
        mp.io.write_lammps_data(bytearray(), restored, atom_style="full")
