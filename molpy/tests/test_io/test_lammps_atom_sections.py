"""Atom arrays belonging to LAMMPS fixes are mapped by ID."""

import numpy as np
import pytest

import molpy as mp

SOURCE = (
    b"test\n2 atoms\n2 atom types\n0 8 xlo xhi\n0 8 ylo yhi\n0 8 zlo zhi\n"
    b"\nMasses\n\n1 12.01\n2 1.008\n\nAtoms # full\n\n"
    b"9 1 1 0.2 4 4 4\n3 1 2 -0.2 5 4 4\n\n"
    b"Response tensor\n\n3 1.2e-12 -2.2\n9 3.25 4.125 # C\n\n"
    b"Strengths\n\n9 1\n3 0.12345678901234566\n\n"
    b"Velocities\n\n3 1 0 0\n9 0 -1 0\n"
)
SECTIONS = {"Response tensor": ["probe_ax", "probe_ay"], "Strengths": ["probe_k"]}


def test_declared_atom_arrays_use_ids_and_preserve_values():
    f = mp.io.read_lammps_data(SOURCE, atom_sections=SECTIONS)
    a = f["atoms"]
    np.testing.assert_array_equal(a["probe_ax"], [3.25, 1.2e-12])
    np.testing.assert_array_equal(a["probe_ay"], [4.125, -2.2])
    np.testing.assert_array_equal(a["probe_k"], [1.0, 0.12345678901234566])
    np.testing.assert_array_equal(a["vx"], [0.0, 1.0])
    output = bytearray()
    mp.io.write_lammps_data(output, f, atom_sections=SECTIONS)
    assert b"Response tensor\n\n9 3.25 4.125\n" in output
    again = mp.io.read_lammps_data(bytes(output), atom_sections=SECTIONS)
    for key in a.keys():
        np.testing.assert_array_equal(again["atoms"][key], a[key])


@pytest.mark.parametrize(
    "bad",
    [
        {"Atoms": ["alpha_site"]},
        {"Charges": ["alpha_site"]},
        {"# extra": ["alpha_site"]},
        {"Header\nAtoms": ["alpha_site"]},
        {"Pair Coeffs": ["alpha_site"]},
        {"Fields": []},
        {"Fields": ["x"]},
        {"Fields": ["extra", "extra"]},
        {"A": ["extra"], "B": ["extra"]},
        {"Missing": ["absent"]},
    ],
)
def test_reject_unavailable_or_conflicting_fields(bad):
    f = mp.io.read_lammps_data(SOURCE, atom_sections=SECTIONS)
    with pytest.raises(ValueError):
        mp.io.write_lammps_data(bytearray(), f, atom_sections=bad)
    with pytest.raises(ValueError):
        mp.io.read_lammps_data(SOURCE, atom_sections=bad)


def test_refuse_nonfinite_output():
    f = mp.io.read_lammps_data(SOURCE, atom_sections=SECTIONS)
    f["atoms"]["probe_k"] = np.array([0.0, np.inf])
    with pytest.raises(ValueError):
        mp.io.write_lammps_data(bytearray(), f, atom_sections=SECTIONS)


def test_fixed_type_numbers_keep_ordered_labels():
    labels = [f"site{i}" for i in range(1, 12)]
    ids = np.array([11, 10, 2, 4, 1, 6, 5, 3, 7, 9, 8], dtype=np.uint64)
    x = np.arange(11, dtype=float)
    frame = mp.Frame(
        blocks={
            "atoms": dict(
                id=np.arange(1, 12),
                type_id=ids,
                mass=ids.astype(float) + 1.0,
                x=x,
                y=x,
                z=x,
            )
        }
    )
    frame.box = mp.Box.ortho([12.0] * 3)
    data = bytearray()
    mp.io.write_lammps_data(
        data, frame, type_labels={"atoms": labels}, atom_style="atomic"
    )
    restored = mp.io.read_lammps_data(bytes(data))["atoms"]
    np.testing.assert_array_equal(restored["type_id"], ids)
    np.testing.assert_array_equal(restored["type"], [f"site{i}" for i in ids])
    np.testing.assert_array_equal(restored["mass"], ids + 1.0)
    for invalid in [labels[:-1], labels[:-1] + labels[:1]]:
        with pytest.raises(ValueError):
            mp.io.write_lammps_data(bytearray(), frame, type_labels={"atoms": invalid})
