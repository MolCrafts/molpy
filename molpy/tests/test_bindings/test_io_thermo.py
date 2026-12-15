"""FFI seam of the thermo-table doors: a Block under the thermo keys.

What each reader computes is proven in the Rust unit tests; this file checks
what crosses the boundary: the class, the dtypes, the null mask, the text
column and the error mapping.
"""

from __future__ import annotations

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


def test_edr_samples(TEST_DATA_DIR):
    directory = TEST_DATA_DIR / "edr"
    energy = mp.io.read_edr(directory / "samples.edr")
    block = energy.block
    assert isinstance(block, mp.Block)
    assert energy.units == {
        "Potential": "kJ/mol",
        "Density": "kg/m^3",
        "T-PEO": "K",
        "Lamb-LI": "",
    }
    rows = (directory / "samples.txt").read_text(encoding="ascii").splitlines()
    names = rows[0].split()
    assert list(block.keys()) == ["step", "time", *names[2:]]
    assert block["step"].dtype == np.int64
    for name, column in zip(
        names, zip(*(line.split() for line in rows[1:]), strict=True), strict=True
    ):
        dtype = {"step": np.int64, "time": np.float64}.get(name, np.float32)
        np.testing.assert_array_equal(block[name], np.array(column, dtype=dtype))

    thermo = energy.thermo_block("real")
    np.testing.assert_array_equal(thermo["step"], block["step"])
    assert thermo["time"][0] == 2000.0
    assert thermo["potential_energy"][0] == pytest.approx(-100.0, rel=1e-6)


def test_bytes_that_are_no_edr_are_a_value_error(TEST_DATA_DIR):
    with pytest.raises(ValueError, match="not GROMACS's -55555"):
        mp.io.read_edr((TEST_DATA_DIR / "edr" / "invalid.edr").read_bytes())


def test_edr_chunks_match_whole_file(TEST_DATA_DIR):
    path = TEST_DATA_DIR / "edr" / "samples.edr"
    expected = mp.io.read_edr(path).block["time"].tolist()
    for source in (path, path.read_bytes()):
        reader = mp.io.gromacs.EdrReader(source)
        first = reader.read_chunk(1).block["time"].tolist()
        assert (
            first + reader.read_chunk(len(expected)).block["time"].tolist() == expected
        )
        assert not len(reader.read_chunk(1).block["time"])
