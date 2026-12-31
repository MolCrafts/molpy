"""Explicit-distance tables and exact copies of unedited sections."""

import numpy as np
import pytest

import molpy as mp


def test_explicit_table_and_nonuniform_secants():
    api = mp.io.lammps
    x = np.array([0.5, 1.0, 1.125, 2.0])
    table = api.LammpsPairTable("AA", x, x * x, -2 * x, fprime=(-2.0, -2.0))
    assert len(table) == 4 and len(table.inconsistent) == 0
    y = -2 * x
    y[1] = 3
    bad = api.LammpsPairTable("BB", x, x * x, y)
    np.testing.assert_array_equal(bad.inconsistent, [1])
    prefix = b"# UNITS: real  COMMENT: example\n"
    data = prefix + str(table).encode() + str(bad).encode()
    doc = api.LammpsPairTables.read(data)
    assert doc.names == ["AA", "BB"] and doc.header == prefix
    np.testing.assert_array_equal(doc["AA"].distances, x)
    np.testing.assert_array_equal(doc["AA"].energies, x * x)
    np.testing.assert_array_equal(doc["AA"].forces, -2 * x)
    assert doc["AA"].fprime == (-2.0, -2.0) and doc["BB"].fprime is None
    fixed = api.LammpsPairTable("BB", x, x * x, -2 * x)
    doc.replace(fixed)
    out = bytearray()
    doc.write(out)
    assert out == prefix + str(table).encode() + str(fixed).encode()
    assert doc.section("AA") == str(table).encode()
    with pytest.raises(KeyError):
        _ = doc["AB"]
    with pytest.raises(ValueError):
        doc.replace(api.LammpsPairTable("new", x, x, x))


def test_invalid_table_knots_and_header():
    api = mp.io.lammps
    x = np.array([0.5, 1.0, 2.0])
    for r in ([0, 1, 2], [1, 1, 2], [1, 2, 1], [1, 2], [1, 2, float("nan")]):
        with pytest.raises(ValueError):
            api.LammpsPairTable("Z", np.array(r, float), x, x)
    for tag in ("a b", "#", "", "z\n"):
        with pytest.raises(ValueError):
            api.LammpsPairTable(tag, x, x, x)
    with pytest.raises(ValueError):
        api.LammpsPairTable("Z", x, x, x, fprime=(float("inf"), 1.0))
    raw = b"\nA\nN 2 FPRIME -1 0\n\n1 0.45 3 1\n2 12 0 0\n"
    for broken in (
        raw * 2,
        raw[:-5],
        raw.replace(b"2 12", b"1 12"),
        raw.replace(b"N 2", b"N 3"),
        raw.replace(b"0.45", b"inf"),
        raw.replace(b"FPRIME", b"RSQ"),
    ):
        with pytest.raises(ValueError):
            api.LammpsPairTables.read(broken)
