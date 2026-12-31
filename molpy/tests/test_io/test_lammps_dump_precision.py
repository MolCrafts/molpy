"""Dump snapshots can retain small displacements and forces."""

import numpy as np
import pytest

import molpy as mp


def test_dump_lossless_mode_applies_to_subsequent_frames():
    x = np.array([7.5e-13, np.nextafter(1.0, 2.0), -1.2345678901234567])
    frame = mp.Frame(blocks={"atoms": dict(id=[1, 2, 3], x=x, y=x, z=x, fx=-x)})
    frame.box = mp.Box.ortho([5.0] * 3)
    buf = bytearray()
    with mp.io.lammps.LammpsDumpWriter(buf) as writer:
        writer.set_columns(["id", "x", "y", "z", "fx"])
        writer.write(frame)
        writer.set_lossless(True)
        writer.write(frame)
        writer.set_lossless(False)
        writer.write(frame)
    with mp.io.lammps.LammpsDumpReader(bytes(buf)) as reader:
        assert len(reader) == 3
        np.testing.assert_array_equal(reader[1]["atoms"]["x"], x)
        np.testing.assert_array_equal(reader[1]["atoms"]["fx"], -x)
        for idx in (0, 2):
            np.testing.assert_array_equal(
                reader[idx]["atoms"]["x"], [0.0, 1.0, -1.234568]
            )
    with pytest.raises(ValueError):
        writer.set_lossless(True)


def test_indexed_dump_rejects_orphan_records_and_extra_columns():
    data = (
        b"ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n1\nITEM: BOX BOUNDS pp pp pp\n"
        b"0 10\n0 10\n0 10\nITEM: ATOMS id x y z\n1 1 2 3\n"
    )
    for invalid in (
        b"extra\n" + data,
        data + b"2 4 5 6\n",
        data + b"stray\n" + data,
        data.replace(b"1 1 2 3", b"1 1 2 3 4"),
        data.replace(b"id x y z", b"id x x z"),
    ):
        with (
            mp.io.lammps.LammpsDumpReader(invalid) as reader,
            pytest.raises(ValueError),
        ):
            list(reader)
