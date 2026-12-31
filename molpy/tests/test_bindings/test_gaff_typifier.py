"""Python-binding coverage for ``GaffTypifier`` and ``ForceField.materialize_params``.

The GAFF / GAFF2 matching itself (table rows, parmchk2's estimates, tleap's
impropers) is owned by the Rust tests in ``crates/molrs-ff/src/ff/typifier/gaff`` and
checked there against an AmberTools-built prmtop; these tests prove the
binding seam: construction, the ATD → GAFF composition, the output force
field, and the per-row parameter columns. The two pinned numbers below are
parmchk2's (AmberTools 26.1) estimates for ethylene, quoted, not recomputed.
"""

from __future__ import annotations


import math

import molpy as mp
import numpy as np
import pytest


def _acetanilide() -> mp.core.Atomistic:
    """Acetanilide with hydrogens and 3D coordinates."""
    heavy = mp.io.smiles.read_smiles("CC(=O)Nc1ccccc1").to_atomistic()
    mol, _ = mp.conformer.Conformer(seed=7).generate(heavy)
    return mol


GAFF = {
    "gaff": mp.ff.typifier.GaffTypifier,
    "gaff2": mp.ff.typifier.Gaff2Typifier,
}


def _typed(name: str, mol: mp.core.Atomistic | None = None):
    """``(typifier, typed Atomistic)``: ATD types, then the GAFF table with
    parmchk2's estimates."""
    mol = _acetanilide() if mol is None else mol
    labelled = mp.ff.typifier.AtdTypifier(parameter_set=name).typify(mol)
    gaff = GAFF[name](missing=mp.ff.typifier.Parmchk())
    return gaff, gaff.typify(labelled)


def _ethylene() -> mp.core.Atomistic:
    mol = mp.core.Atomistic()
    c1 = mol.add_atom(atomic_number=6, type="c2")
    c2 = mol.add_atom(atomic_number=6, type="c2")
    mol.add_bond(c1, c2)
    for c in (c1, c1, c2, c2):
        mol.add_bond(c, mol.add_atom(atomic_number=1, type="ha"))
    return mol


# ---------------------------------------------------------------------------
# GaffTypifier
# ---------------------------------------------------------------------------


def test_what_missing_says_is_done_with_a_missing_term() -> None:
    """Ethylene's impropers have no ``gaff.dat`` row; parmchk2's penalty for
    its estimate is 47.1."""
    est = mp.ff.typifier
    with pytest.raises(ValueError, match="IMPROPER c2-ha-c2-ha"):
        est.GaffTypifier().typify(_ethylene())
    assert not est.GaffTypifier(missing="skip").typify(_ethylene()).impropers
    (improper, _) = (
        est.GaffTypifier(missing=est.Parmchk()).typify(_ethylene()).impropers
    )
    penalty = improper["estimate_penalty"]
    assert penalty == pytest.approx(47.1)
    est.GaffTypifier(missing=est.Parmchk(max_penalty=penalty)).typify(_ethylene())
    with pytest.raises(ValueError, match="penalty.*X-X-ca-ha"):
        est.GaffTypifier(missing=est.Parmchk(max_penalty=47.0)).typify(_ethylene())
    borrow = est.Analogy({"c2-ha-c2-ha": "X-X-ca-ha"})
    (improper, _) = est.GaffTypifier(missing=borrow).typify(_ethylene()).impropers
    assert improper["k"] == 1.1
    assert improper.get("estimate_penalty") is None


def test_an_estimator_that_cannot_serve_is_refused_at_construction() -> None:
    est = mp.ff.typifier
    with pytest.raises(ValueError, match="GAFF"):
        est.OplsAaTypifier(missing=est.Parmchk())
    with pytest.raises(ValueError, match="c3-xx"):
        est.GaffTypifier(missing=est.Analogy({"hc-br": "c3-xx"}))
    with pytest.raises(ValueError, match="max_penalty"):
        est.Parmchk(max_penalty=-1.0)
    with pytest.raises(ValueError, match="missing"):
        est.GaffTypifier(missing="guess")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="missing"):
        est.GaffTypifier(missing=False)  # type: ignore[arg-type]


@pytest.mark.parametrize("name", ["gaff", "gaff2"])
def test_atd_then_gaff_types_and_prices_acetanilide(name: str) -> None:
    gaff, typed = _typed(name)
    frame = typed.to_frame()
    assert frame["bonds"].n_rows == 19
    assert frame["angles"].n_rows == 30
    assert frame["dihedrals"].n_rows == 38
    assert frame["impropers"].n_rows > 0
    ff = gaff.forcefield()
    assert ff.name == name
    assert ff.special_bonds == ([0.0, 0.0, 0.5], [0.0, 0.0, pytest.approx(1 / 1.2)])
    styles = {(s.category, s.name) for s in ff.get_styles(mp.ff.forcefield.Style)}
    assert ("improper", "periodic") in styles
    # Charges are not a GAFF parameter: a charge model supplies them.
    atoms = frame["atoms"]
    atoms.insert("charge", mp.ff.charge.GasteigerModel().assign(typed))
    frame["atoms"] = atoms
    energy = mp.ff.PotentialCompiler(ff).compile(frame).evaluate(frame)[0]
    assert math.isfinite(energy)


def test_an_untyped_atom_is_refused() -> None:
    gaff = mp.ff.typifier.GaffTypifier()
    with pytest.raises(ValueError, match="carries no"):
        gaff.typify(_acetanilide())


@pytest.mark.parametrize(
    ("name", "k", "analog"),
    [("gaff", 1.1, "X-X-ca-ha"), ("gaff2", 10.5, "X-X-cc-X")],
)
def test_ethylene_impropers_are_parmchk2s(name: str, k: float, analog: str) -> None:
    """parmchk2: ``c2-ha-c2-ha 1.1 Same as X -X -ca-ha`` (GAFF),
    ``10.5 Same as X -X -cc-X`` (GAFF2)."""
    gaff = GAFF[name](missing=mp.ff.typifier.Parmchk())
    typed = gaff.typify(_ethylene())
    assert typed.to_frame()["impropers"].n_rows == 2
    (improper,) = gaff.forcefield().get_types("improper")
    assert improper.params["k"] == k
    assert improper.params["estimate_analog"] == analog


def test_a_native_gaff_subclass_cannot_override_match() -> None:
    with pytest.raises(TypeError, match="native typifier"):

        class _Bad(mp.ff.typifier.GaffTypifier):  # pragma: no cover - refused
            def assign(self, graph):
                return None


# ---------------------------------------------------------------------------
# ForceField.materialize_params
# ---------------------------------------------------------------------------


def _column(frame: mp.core.Frame, block: str, key: str) -> np.ndarray:
    return np.asarray(frame[block][key])


def test_gaff2_reference_columns_are_the_typed_parameters() -> None:
    gaff, typed = _typed("gaff2")
    ff = gaff.forcefield()
    frame = typed.to_frame()
    written = ff.materialize_params(frame, prefix="gaff2_")

    assert {"gaff2_k", "gaff2_r0"} <= set(written["bonds"])
    assert {"gaff2_k", "gaff2_theta0"} <= set(written["angles"])
    assert {"gaff2_epsilon", "gaff2_sigma", "gaff2_mass"} <= set(written["atoms"])
    assert "gaff2_k1" in written["dihedrals"]
    assert "gaff2_k" in written["impropers"]

    by_name = {t.name: t.params for t in ff.get_types("bond")}
    for label, k, r0 in zip(
        frame["bonds"]["type"],
        _column(frame, "bonds", "gaff2_k"),
        _column(frame, "bonds", "gaff2_r0"),
    ):
        assert by_name[str(label)]["k"] == k
        assert by_name[str(label)]["r0"] == r0
    # theta0 in degrees, as the force-field IR stores it.
    theta0 = _column(frame, "angles", "gaff2_theta0")
    assert 100.0 < theta0.min() and theta0.max() < 130.0


def test_a_parameter_a_rows_type_lacks_is_a_null_cell() -> None:
    """Two bond styles in one block: each row carries its own style's
    parameters, and the other style's are holes, not zeros."""
    ff = mp.ff.forcefield.ForceField("toy")
    atoms = ff.def_style("atom", "full")
    a = atoms.def_type("A", mass=12.0)
    b = atoms.def_type("B", mass=1.0)
    ff.def_style("bond", "harmonic").def_type("A-B", a, b, k=300.0, r0=1.1)
    ff.def_style("bond", "morse").def_type("A-A", a, a, d0=80.0, alpha=2.0, r0=1.5)

    frame = mp.core.Frame()
    block = mp.core.Block()
    block.insert("type", ["A", "A", "B"])
    frame["atoms"] = block
    bonds = mp.core.Block()
    bonds.insert("atomi", np.array([0, 1], dtype=np.uint64))
    bonds.insert("atomj", np.array([1, 2], dtype=np.uint64))
    bonds.insert("type", ["A-A", "A-B"])
    frame["bonds"] = bonds

    written = ff.materialize_params(frame, prefix="ref_")
    assert written["bonds"] == ["ref_alpha", "ref_d0", "ref_k", "ref_r0"]
    np.testing.assert_array_equal(_column(frame, "bonds", "ref_r0"), [1.5, 1.1])
    np.testing.assert_array_equal(
        np.asarray(frame["bonds"].validity("ref_k")), [False, True]
    )
    np.testing.assert_array_equal(
        np.asarray(frame["bonds"].validity("ref_d0")), [True, False]
    )
    assert frame["bonds"].validity("ref_r0") is None


def test_per_atom_lennard_jones_is_the_self_row() -> None:
    ff = mp.ff.forcefield.ForceField("toy")
    atoms = ff.def_style("atom", "full")
    a = atoms.def_type("A", mass=12.0)
    b = atoms.def_type("B", mass=1.0)
    lj = ff.def_style("pair", "lj/cut")
    lj.def_type("A", a, epsilon=0.1, sigma=3.4)
    lj.def_type("B", b, epsilon=0.02, sigma=2.5)
    ff.def_style("pair", "coul/cut", {"coulomb": 332.0})
    ff.def_style("bond", "harmonic").def_type("A-B", a, b, k=300.0, r0=1.1)

    frame = mp.core.Frame()
    block = mp.core.Block()
    block.insert("type", ["A", "B"])
    frame["atoms"] = block
    bonds = mp.core.Block()
    bonds.insert("atomi", np.array([0], dtype=np.uint64))
    bonds.insert("atomj", np.array([1], dtype=np.uint64))
    bonds.insert("type", ["A-B"])
    frame["bonds"] = bonds

    written = ff.materialize_params(frame, prefix="")
    assert written == {"bonds": ["k", "r0"], "atoms": ["epsilon", "mass", "sigma"]}
    np.testing.assert_array_equal(_column(frame, "atoms", "sigma"), [3.4, 2.5])
    np.testing.assert_array_equal(_column(frame, "atoms", "epsilon"), [0.1, 0.02])
    np.testing.assert_array_equal(_column(frame, "bonds", "k"), [300.0])


def test_a_frame_of_another_field_is_refused() -> None:
    gaff, typed = _typed("gaff2")
    frame = typed.to_frame()
    other = mp.ff.forcefield.ForceField("other")
    other.def_style("bond", "harmonic")
    with pytest.raises(ValueError, match="no bond style defines"):
        other.materialize_params(frame, prefix="x_")


# ---------------------------------------------------------------------------
# AtdTypifier bond orders — antechamber's Kekulé structure
# ---------------------------------------------------------------------------


def _mol2(
    elements: list[str], bonds: list[tuple[int, int]], orders=None
) -> mp.core.Atomistic:
    """A molecule as a mol2 file lists it: atoms by element, bonds in file
    order, single unless ``orders`` says otherwise."""
    mol = mp.core.Atomistic()
    atoms = [
        mol.add_atom(atomic_number=mp.core.Element.by_symbol(e).z) for e in elements
    ]
    for k, (i, j) in enumerate(bonds):
        order = 1 if orders is None else orders[k]
        mol.add_bond(atoms[i], atoms[j], bond_type=order, bond_number=order)
    return mol


_COT_BONDS = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (0, 7)] + [
    (c, 8 + c) for c in range(8)
]
_AZULENE_BONDS = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (4, 5),
    (5, 6),
    (6, 7),
    (3, 7),
    (7, 8),
    (8, 9),
    (0, 9),
] + [(c, 10 + h) for h, c in enumerate([0, 1, 2, 4, 5, 6, 8, 9])]


def _types(mol: mp.core.Atomistic, parameter_set: str, **kw) -> list[str]:
    typed = mp.ff.typifier.AtdTypifier(parameter_set=parameter_set, **kw).typify(mol)
    return [str(t) for t in typed.to_frame()["atoms"]["type"]]


@pytest.mark.parametrize("parameter_set", ["gaff", "gaff2"])
def test_azulene_and_cyclooctatetraene_type_as_antechamber(parameter_set: str) -> None:
    # antechamber -at gaff / gaff2 (AmberTools 26.1) on the same mol2 files.
    azulene = _mol2(["C"] * 10 + ["H"] * 8, _AZULENE_BONDS)
    assert (
        " ".join(_types(azulene, parameter_set)[:10]) == "cc cc cd cd cc cc cd cd cc cc"
    )
    cot = _mol2(["C"] * 8 + ["H"] * 8, _COT_BONDS)
    assert " ".join(_types(cot, parameter_set)[:8]) == "cc cc cd cd cc cc cd cd"


def test_the_drawn_kekule_structure_is_kept_only_when_asked() -> None:
    drawn = [2, 1, 2, 1, 2, 1, 2, 1] + [1] * 8
    cot = _mol2(["C"] * 8 + ["H"] * 8, _COT_BONDS, drawn)
    # antechamber ignores the input's orders; so does the default.
    assert " ".join(_types(cot, "gaff")[:8]) == "cc cc cd cd cc cc cd cd"
    assert (
        " ".join(
            _types(cot, "gaff", bond_orders=mp.perceive.BondOrderSource.Stated)[:8]
        )
        == "cc cd cd cc cc cd cd cc"
    )


def test_bond_orders_is_checked_and_reported() -> None:
    source = mp.perceive.BondOrderSource
    atd = mp.ff.typifier.AtdTypifier(parameter_set="gaff")
    assert atd.bond_orders == source.Connectivity
    assert (
        repr(atd)
        == "AtdTypifier(parameter_set='gaff', bond_orders=BondOrderSource.Connectivity)"
    )
    assert (
        mp.ff.typifier.AtdTypifier(
            parameter_set="bcc", bond_orders=source.Stated
        ).bond_orders
        == source.Stated
    )
    with pytest.raises(TypeError, match="BondOrderSource"):
        mp.ff.typifier.AtdTypifier(parameter_set="gaff", bond_orders="kekule")


def test_find_bond_orders_judges_from_connectivity() -> None:
    cot = _mol2(["C"] * 8 + ["H"] * 8, _COT_BONDS)
    assert mp.perceive.assign_bond_orders(cot) is None
    numbers = [int(n) for n in cot.to_frame()["bonds"]["bond_number"]]
    assert numbers[:8] == [1, 2, 1, 2, 1, 2, 1, 2]
