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
