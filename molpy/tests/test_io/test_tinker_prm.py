"""Tinker PRM sites, signed axes and lossless local multipole edits."""

import math
import numpy as np
import pytest

import molpy as mp


def test_sites_round_trip_and_rewrite_only_one_record():
    api = mp.io.lammps
    fr = api.TinkerPrm("WATER", {"dielectric": "1.0", "mpole-12-scale": "0"})
    dipole = [0.0, 0.0, 0.52917721067]
    theta = np.diag([-0.1, -0.1, 0.2]).tolist()
    center = api.TinkerMultipole(1, [-2, -2], -0.8, dipole, theta)
    end = api.TinkerMultipole(2, [1, 2], 0.4)
    fr.add_site(
        center,
        8,
        15.999,
        2,
        description="O center",
        polarizability=1.0,
        thole=0.39,
        group=[2],
        vdw=(1.0, 0.0),
    )
    fr.add_site(
        end,
        1,
        1.008,
        1,
        description="H end",
        polarizability=0.1,
        thole=0.39,
        group=[1],
        vdw=(1.0, 0.0),
    )
    raw = bytearray()
    fr.write(raw)
    assert b'atom 1 1 O "O center" 8 15.999 2' in raw
    assert b"multipole 1 -2 -2 -0.80000000000000004\n 0 0 1\n" in raw
    assert b"polarize 2 0.10000000000000001 0.39000000000000001 1" in raw
    old = bytes(raw).replace(b"\n", b"\r\n")
    doc = api.TinkerMultipoles.read(old)
    assert doc.type_ids == [1, 2]
    assert doc[1] == center and doc[2] == end
    np.testing.assert_allclose(doc[1].dipole, dipole, rtol=1e-15)
    np.testing.assert_allclose(doc[1].quadrupole, theta, rtol=1e-15)
    assert doc[1].axes == [-2, -2] and doc[1].charge == -0.8
    changed = api.TinkerMultipole(2, [1, 2, 2], 0.4, keyword="multipole-local")
    doc.replace(changed)
    doc.write(raw)
    assert bytes(raw) == old.replace(b"multipole 2 1 2 ", b"multipole-local 2 1 2 2 ")
    assert api.TinkerMultipoles.read(mp.io.Text(raw.decode()))[2] == changed
    with pytest.raises(ValueError):
        doc.replace(api.TinkerMultipole(3, [], 0.0))
    with pytest.raises(KeyError):
        _ = doc[3]


def test_refuse_ambiguous_data_and_invalid_moments():
    api = mp.io.lammps
    line = b"multipole 1 0\n 0 0 0\n 0\n 0 0\n 0 0 0"
    for raw in (
        line + b"\n" + line,
        line[:-4],
        line.replace(b" 0", b" nan"),
        b"multipole 3",
    ):
        with pytest.raises(ValueError):
            api.TinkerMultipoles.read(raw)
    for axes in ([0], [1, 2, 3, 4]):
        with pytest.raises(ValueError):
            api.TinkerMultipole(1, axes, 0.0)
    with pytest.raises(ValueError):
        api.TinkerMultipole(1, [2], math.inf)
    with pytest.raises(ValueError):
        api.TinkerMultipole(1, [2], 0.0, keyword="multipole\natom")
    with pytest.raises(ValueError):
        api.TinkerMultipole(
            1, [2], 0.0, quadrupole=[[0.0, 1.0, 0.0], [0.0] * 3, [0.0] * 3]
        )
    with pytest.raises(TypeError):
        api.TinkerMultipoles.read("name.prm")
