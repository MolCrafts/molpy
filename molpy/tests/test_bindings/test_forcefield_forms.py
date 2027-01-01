"""Conversions across the FFI seam: ``ForceField.canonical``,
``ForceField.to_form``, ``ForceField.fit_form``, ``ForceField.fit_mixing`` and
``ForceField.absorb_one_four``.

The algebra, its exactness on random parameters × random configurations and
the residual's monotonicity are tested in Rust (``ff::ir::form``,
``ff::ir::torsion``); these tests prove the Python surface: each
method returns a new force field that prices as the old one (exactly, or with
the residual it reports), and a refusal is a ``ValueError`` naming the type
and the condition.
"""

from __future__ import annotations

import math

import molpy as mp
import numpy as np
import pytest

XYZ = np.array([[0.1, 1.2, -0.3], [0.0, 0.0, 0.0], [1.4, 0.1, 0.2], [1.9, 1.1, 0.9]])


def _opls() -> mp.ff.forcefield.ForceField:
    ff = mp.ff.forcefield.ForceField("opls", units="real")
    atoms = ff.def_style("atom", "full")
    ct = atoms.def_type("CT", mass=12.011)
    ff.def_style("dihedral", "opls").def_type(
        "CT-CT-CT-CT", ct, ct, ct, ct, k1=1.3, k2=-0.05, k3=0.2, k4=0.0
    )
    return ff


def _periodic(phase: float) -> mp.ff.forcefield.ForceField:
    ff = mp.ff.forcefield.ForceField("p", units="real")
    ct = ff.def_style("atom", "full").def_type("CT", mass=12.011)
    ff.def_style("dihedral", "periodic").def_type(
        "CT-CT-CT-CT", ct, ct, ct, ct, k1=1.0, periodicity1=2, phase1=phase
    )
    return ff


def _frame() -> mp.core.Frame:
    atoms = mp.core.Block()
    for d, key in enumerate("xyz"):
        atoms.insert(key, XYZ[:, d].copy())
    atoms.insert("type", ["CT"] * 4)
    dihedrals = mp.core.Block()
    for key, atom in (("atomi", 0), ("atomj", 1), ("atomk", 2), ("atoml", 3)):
        dihedrals.insert(key, np.array([atom], dtype=np.uint32))
    dihedrals.insert("type", ["CT-CT-CT-CT"])
    frame = mp.core.Frame()
    frame["atoms"] = atoms
    frame["dihedrals"] = dihedrals
    return frame


def _energy(ff: mp.ff.forcefield.ForceField) -> float:
    frame = _frame()
    return mp.ff.PotentialCompiler(ff).compile(frame).evaluate(frame)[0]


def test_canonical_is_dihedral_periodic_with_the_same_energy() -> None:
    ff = _opls()
    canonical = ff.canonical()
    assert canonical is not ff
    assert [s.name for s in canonical.get_styles("dihedral")] == ["periodic"]
    assert math.isclose(_energy(canonical), _energy(ff), rel_tol=1e-12)
    assert ff.get_style("dihedral", "opls") is not None, "the source is unchanged"


def test_to_form_is_exact_or_raises_naming_the_condition() -> None:
    ff = _opls()
    rb = ff.to_form("dihedral", "rb")
    (t,) = rb.get_types("dihedral")
    assert math.isclose(_energy(rb), _energy(ff), rel_tol=1e-12)
    assert set(t.params) >= {"c0", "c1", "c2", "c3", "c4", "c5"}
    with pytest.raises(
        mp.ff.ir.OutOfImageError, match=r"CT-CT-CT-CT.*sin\(2φ\)"
    ) as err:
        _periodic(30.0).to_form("dihedral", "rb")
    assert (err.value.type, err.value.to) == ("CT-CT-CT-CT", "dihedral rb")
    with pytest.raises(mp.ff.ir.NoFormError, match="no form family") as err:
        ff.to_form("improper", "harmonic")
    assert (err.value.category, err.value.style) == ("improper", "harmonic")


def test_fit_form_reports_its_residual() -> None:
    phi = np.linspace(-math.pi, math.pi, 36, endpoint=False)
    out, residual = _periodic(30.0).fit_form("dihedral", "opls", phi, offset=True)
    assert out.get_style("dihedral", "opls") is not None
    assert residual["rms"] > 0.0 and set(residual) == {
        "sum_sq",
        "rms",
        "max_abs",
        "types",
    }
    (row,) = residual["types"]
    assert (row["style"], row["type"], row["exact"]) == (
        "periodic",
        "CT-CT-CT-CT",
        False,
    )
    # Heavier weights never lower the minimised Σ w r².
    _, heavier = _periodic(30.0).fit_form(
        "dihedral", "opls", phi, np.full(phi.size, 2.0), offset=True
    )
    assert heavier["sum_sq"] >= residual["sum_sq"]
    # In the image, the fit is the exact conversion.
    _, exact = _periodic(180.0).fit_form("dihedral", "multi/harmonic", phi)
    assert exact["types"][0]["exact"] and exact["max_abs"] < 1e-12


def _chain(coul14: float) -> mp.ff.forcefield.ForceField:
    """The four ``CT`` atoms of ``_frame`` with every bonded term and charges."""
    ff = mp.ff.forcefield.ForceField("chain", units="real")
    ct = ff.def_style("atom", "full").def_type("CT", mass=12.011)
    ff.def_style("pair", "lj/cut", {"cutoff": 12.0, "mixing": "arithmetic"}).def_type(
        "CT", ct, epsilon=0.1, sigma=3.4
    )
    ff.def_style(
        "pair", "coul/cut", {"cutoff": 12.0, "coulomb": 332.06371, "dielectric": 1.0}
    )
    ff.set_special_bonds([0.0, 0.0, 0.5], [0.0, 0.0, coul14])
    ff.def_style("bond", "harmonic").def_type("CT-CT", ct, ct, k=300.0, r0=1.53)
    ff.def_style("angle", "harmonic").def_type(
        "CT-CT-CT", ct, ct, ct, k=60.0, theta0=110.0
    )
    ff.def_style("dihedral", "periodic").def_type(
        "CT-CT-CT-CT", ct, ct, ct, ct, k1=1.0, periodicity1=3, phase1=0.0
    )
    return ff


def _chain_frame() -> mp.core.Frame:
    frame = _frame()
    frame["atoms"].insert("charge", np.array([0.3, -0.1, 0.1, -0.3]))
    for name, type_, columns in (
        ("bonds", "CT-CT", {"atomi": [0, 1, 2], "atomj": [1, 2, 3]}),
        ("angles", "CT-CT-CT", {"atomi": [0, 1], "atomj": [1, 2], "atomk": [2, 3]}),
    ):
        block = mp.core.Block()
        for key, values in columns.items():
            block.insert(key, np.array(values, dtype=np.uint32))
        block.insert("type", [type_] * len(columns["atomi"]))
        frame[name] = block
    pairs = mp.core.Block()
    for key, values in (
        ("atomi", [0, 1, 2, 0, 1, 0]),
        ("atomj", [1, 2, 3, 2, 3, 3]),
        ("n_bonds", [1, 1, 1, 2, 2, 3]),
    ):
        pairs.insert(key, np.array(values, dtype=np.uint32))
    frame["pairs"] = pairs
    return frame


def test_fit_mixing_states_the_rule_and_reports_what_moved() -> None:
    ff = mp.ff.forcefield.ForceField("lj", units="real")
    atoms = ff.def_style("atom", "full")
    pair = ff.def_style("pair", "lj/cut", {"cutoff": 12.0, "mixing": "arithmetic"})
    for name, epsilon, sigma in (("C", 0.1, 3.4), ("H", 0.02, 2.5), ("O", 0.2, 3.0)):
        pair.def_type(
            name, atoms.def_type(name, mass=1.0), epsilon=epsilon, sigma=sigma
        )
    fitted, residual = ff.fit_mixing("geometric")
    sigma = {t.name: t.params["sigma"] for t in fitted.get_types("pair")}
    assert {row["type"]: row["to"] for row in residual["types"]} == sigma
    assert {row["from"] for row in residual["types"]} == {3.4, 2.5, 3.0}
    assert 0.0 < residual["rms_after"] < residual["rms_before"]
    assert 0.0 < residual["max_after"] and 0.0 < residual["max_before"]
    with pytest.raises(mp.ff.ir.IrError, match="sixthpower"):
        ff.fit_mixing("sixthpower")
    with pytest.raises(ValueError, match="nearest"):
        ff.fit_mixing("nearest")


def test_absorb_one_four_returns_the_moved_rows() -> None:
    frame, target = _chain_frame(), _chain(0.5)
    absorbed, residual = target.absorb_one_four(frame, _chain(1.0 / 1.2))
    assert (residual["folded"], residual["unfolded"]) == (1, 0)
    assert min(residual[f"{term}_strain_rms"] for term in ("bond", "angle")) > 0.0
    assert residual["unrepresented_rms"] > 0.0
    shift = {(s["category"], s["param"]): s["shift"] for s in residual["shifts"]}
    assert set(shift) == {("bond", "r0"), ("angle", "theta0"), ("dihedral", "series")}
    (bond,) = absorbed.get_types("bond")
    assert math.isclose(bond.params["r0"], 1.53 + shift["bond", "r0"])
    (bond,) = target.get_types("bond")
    assert bond.params["r0"] == 1.53, "the source is unchanged"
    with pytest.raises(mp.ff.ir.IrError, match="bonds"):
        target.absorb_one_four(_frame(), target)
