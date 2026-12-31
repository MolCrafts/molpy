"""Charge-only changes preserve the remainder of a LAMMPS data stream."""

import pytest

import molpy as mp


@pytest.mark.parametrize("style", ["full", "amoeba"])
def test_charge_editor_maps_unordered_sites_and_retains_bytes(style):
    lines = (
        b"demo\r\n2 atoms\r\n1 bonds\r\n\r\n"
        + f"Atoms # {style}\r\n\r\n".encode()
        + b"5\t3 1 -0.1 2 1 3 0 -1 1 # -0.1\r\n"
        + b"2 3 2   +1e-1 1 1 5 1 0 0\r\n\r\n"
        + b"Bonds\r\n\r\n7 1 2 5\r\n\r\n"
        + b"Velocities\r\n\r\n2 0 0 0\r\n5 0 -0.1 0"
    )
    edit = mp.io.lammps.LammpsChargeEditor({2: 0.5, 5: -0.5}, atom_style=style)
    result = b"".join(edit.rewrite(line) for line in lines.splitlines(keepends=True))
    source = edit.finish()
    assert result == lines.replace(b"-0.1", b"-0.5", 1).replace(b"+1e-1", b"0.5")
    assert list(source["atoms"]["id"]) == [5, 2]
    assert list(source["atoms"]["charge"]) == [-0.1, 0.1]
    assert list(source["bonds"]["atomi"]) == [1]
    assert list(source["bonds"]["atomj"]) == [0]
    with pytest.raises(ValueError):
        edit.rewrite(b"more")
    with pytest.raises(ValueError):
        edit.finish()


def test_charge_editor_rejects_malformed_or_incomplete_data():
    cls = mp.io.lammps.LammpsChargeEditor
    with pytest.raises(ValueError):
        cls({1: float("inf")})
    with pytest.raises(ValueError):
        cls({1: 1.0}, atom_style="atomic")
    one = cls({1: -1.0})
    one.rewrite(b"sample\n")
    one.rewrite(b"1 atoms\n")
    one.rewrite(b"Atoms # full\n")
    with pytest.raises(ValueError):
        one.finish()
    two = cls({1: 0.0})
    with pytest.raises(ValueError):
        two.rewrite(b"sample\n1 atoms\n")
    with pytest.raises(ValueError):
        two.finish()
