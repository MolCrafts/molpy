"""FFI seam of the thermo-table doors: a Block under the thermo keys.

What each reader computes is proven in the Rust unit tests; this file checks
what crosses the boundary: the class, the dtypes, the null mask, the text
column and the error mapping.
"""

from __future__ import annotations

import struct

import numpy as np
import pytest

import molpy as mp

_REPORT = """\
#"Progress (%)","Step","Potential Energy (kJ/mole)","Speed (ns/day)"
50.0%,100,-418.4,--
100.0%,200,-460.24,12.3
"""


def test_openmm_state_data_is_a_block_under_the_thermo_keys(tmp_path):
    block = mp.io.read_openmm_state_data(mp.io.Text(_REPORT), "real")
    assert isinstance(block, mp.Block)
    assert list(block.keys()) == [
        mp.core.keys.STEP,
        mp.core.keys.POTENTIAL_ENERGY,
        "Progress (%)",
        "Speed (ns/day)",
    ]
    assert block["step"].dtype == np.int64
    np.testing.assert_allclose(block["potential_energy"], [-100.0, -110.0])
    assert list(block["Progress (%)"]) == ["50.0%", "100.0%"]
    np.testing.assert_array_equal(block.validity("Speed (ns/day)"), [False, True])
    path = tmp_path / "nvt.csv"
    path.write_text(_REPORT, encoding="utf-8")
    from_path = mp.io.read_openmm_state_data(path, "real")
    np.testing.assert_array_equal(from_path["step"], block["step"])


def test_what_the_reader_refuses_is_a_value_error():
    with pytest.raises(ValueError, match="no StateDataReporter header"):
        mp.io.read_openmm_state_data(mp.io.Text("Step,Temp\n0,300\n"), "real")
    with pytest.raises(ValueError, match="no unit preset"):
        mp.io.read_openmm_state_data(mp.io.Text(_REPORT), "furlongs")


def _xdr_string(text: str) -> bytes:
    data = text.encode()
    return struct.pack(">I", len(data)) + data + b"\0" * (-len(data) % 4)


def _edr() -> bytes:
    """A single-precision version-5 ``.edr``: one term, one frame."""
    names = struct.pack(">iii", -55555, 5, 1) + _xdr_string("Potential")
    names += _xdr_string("kJ/mol")
    header = struct.pack(">fii", -2e10, -7777777, 5)
    header += struct.pack(">dqiqd", 2.0, 1000, 0, 1, 0.002)
    header += struct.pack(">iii", 1, 0, 0)  # nre, reserved, nblock
    header += struct.pack(">iii", 16, 0, 0)  # e_size, two reserved
    return names + header + struct.pack(">f", -418.4)


def test_edr_is_a_block_under_the_thermo_keys(tmp_path):
    path = tmp_path / "ener.edr"
    path.write_bytes(_edr())
    block = mp.io.read_edr(path, "real")
    assert isinstance(block, mp.Block)
    assert list(block.keys()) == ["step", "time", "potential_energy"]
    assert block["step"].dtype == np.int64
    np.testing.assert_array_equal(block["step"], [1000])
    np.testing.assert_allclose(block["time"], [2000.0])
    np.testing.assert_allclose(block["potential_energy"], [-100.0], rtol=1e-6)


def test_bytes_that_are_no_edr_are_a_value_error():
    with pytest.raises(ValueError, match="not GROMACS's -55555"):
        mp.io.read_edr(struct.pack(">i", -1), "real")
