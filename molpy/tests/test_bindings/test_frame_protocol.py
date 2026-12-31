"""Typed-system consumers borrow a provider's current Frame."""

import molpy as mp
import numpy as np
import pytest


class FrameOwner:
    def __init__(self, frame):
        self.frame = frame

    def __molpy_frame__(self):
        return self.frame


def test_typed_system_consumers_read_the_live_frame(tmp_path):
    ff = mp.ff.forcefield.ForceField("dimer", units="real")
    atom = ff.def_style("atom", "full").def_type("C", mass=12.0)
    ff.def_style("bond", "harmonic").def_type("stretch", atom, atom, k=100.0, r0=1.5)
    ff.set_special_bonds([0.0, 0.0, 1.0], [0.0, 0.0, 1.0])
    ff.def_style("pair", "lj/cut", {"cutoff": 9.0, "mixing": "arithmetic"}).def_type(
        "C", atom, epsilon=0.0, sigma=3.0
    )
    frame = mp.Frame(
        {
            "atoms": {
                "type": ["C", "C"],
                "x": [0.0, 1.5],
                "y": [0.0] * 2,
                "z": [0.0] * 2,
            },
            "bonds": {"atomi": [0], "atomj": [1], "type": ["stretch"]},
            "pairs": {"atomi": [0], "atomj": [1], "n_bonds": [1]},
        }
    )
    owner = FrameOwner(frame)
    assert frame.__molpy_frame__() is frame
    compiler = mp.ff.PotentialCompiler(ff)
    potential = compiler.compile(owner)
    compiler.compile_typed(owner)
    frame["atoms"]["x"] = [0.0, 1.75]
    energy, forces = potential.evaluate(owner)
    assert energy == pytest.approx(6.25)
    np.testing.assert_allclose(forces[:, 0], [50.0, -50.0])
    np.testing.assert_array_equal(
        potential.evaluate(frame.coords.reshape(-1))[1], forces
    )

    packed = bytearray()
    mp.io.write_mrec(packed, frame=owner, system=owner)
    record = mp.io.mrec.MrecFile(bytes(packed))
    for saved in (record.frame(), record.system()):
        np.testing.assert_array_equal(saved.coords, frame.coords)
        assert list(saved["bonds"]["type"]) == ["stretch"]
    files = mp.io.write_lammps_inputs(
        tmp_path, frame=owner, forcefield=ff, body="run 0"
    )
    np.testing.assert_array_equal(
        mp.io.read_lammps_data(files["data"]).coords, frame.coords
    )


def test_evaluate_rejects_an_invalid_frame_hook_before_the_array_overload():
    potential = mp.ff.potential.Potentials()
    with pytest.raises(TypeError, match="__molpy_frame__.*Frame"):
        potential.evaluate(FrameOwner(np.zeros(3, dtype=np.float64)))

    class Broken:
        def __molpy_frame__(self):
            raise LookupError("frame unavailable")

    with pytest.raises(LookupError, match="frame unavailable"):
        potential.evaluate(Broken())
