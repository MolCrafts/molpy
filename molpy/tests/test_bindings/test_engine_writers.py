"""What every engine writer passes over, generates, or refuses.

- The keys that price nothing — an estimate's provenance (``estimated``,
  ``estimate_penalty``, ``estimate_method``, ``estimate_analog``) and an
  annotation — pass every force-field writer, and a style parameter at its
  spec default (``coul/cut``'s ``delta = 0``) needs no column; any other
  parameter a format cannot place is refused by name.
- A null cell (what ``Frame.concat`` leaves where a part lacks a column) is
  never written as a ``0`` or an empty field: an unset label is generated, an
  ``id``, charge or coordinate is refused by column and rows (``OSError``
  from a frame writer, as its other refusals).

The Rust tests (``crates/molrs-io/src/io/forcefield_checks/engine_codec_check.rs``,
``crates/molrs-io/src/io/null_cells.rs``) own the cases; these prove the seam.
"""

from __future__ import annotations

from conftest import capture

from pathlib import Path
from xml.etree import ElementTree

import molpy as mp
import numpy as np
import pytest

ForceField = mp.ff.forcefield.ForceField


def _ethylene() -> mp.core.Atomistic:
    mol = mp.core.Atomistic()
    c1 = mol.add_atom(atomic_number=6, type="c2", charge=-0.2, x=0.0, y=0.0, z=0.0)
    c2 = mol.add_atom(atomic_number=6, type="c2", charge=-0.2, x=1.3, y=0.0, z=0.0)
    mol.add_bond(c1, c2)
    for c, (x, y) in (
        (c1, (-0.6, 0.9)),
        (c1, (-0.6, -0.9)),
        (c2, (1.9, 0.9)),
        (c2, (1.9, -0.9)),
    ):
        mol.add_bond(
            c, mol.add_atom(atomic_number=1, type="ha", charge=0.1, x=x, y=y, z=0.0)
        )
    return mol


def _native_gaff() -> tuple[ForceField, mp.core.Frame]:
    """Ethylene typed by the native GAFF route: its impropers are parmchk2
    estimates, carrying their provenance."""
    gaff = mp.ff.typifier.GaffTypifier(missing=mp.ff.typifier.Parmchk())
    frame = gaff.typify(_ethylene()).to_frame()
    ff = gaff.forcefield()
    for style in ("lj/cut", "coul/cut"):
        ff.get_style("pair", style).set(cutoff=10.0)
    return ff, frame


def _every_writer(
    ff: ForceField, frame: mp.core.Frame, tmp_path: Path
) -> dict[str, str]:
    top = tmp_path / "system.top"
    mp.io.gromacs.GromacsTopForcefieldWriter().write_system(top, ff, frame)
    return {
        "LAMMPS": capture(mp.io.lammps.LammpsForcefieldWriter(frame).write, ff),
        "GROMACS": top.read_text(encoding="utf-8"),
        "OpenMM": capture(mp.io.openmm_xml.OpenmmXmlWriter().write, ff),
        "frcmod": capture(mp.io.amber.AmberFrcmodWriter().write, ff),
    }


def test_a_native_gaff_field_with_estimates_writes_to_every_engine(
    tmp_path: Path,
) -> None:
    ff, frame = _native_gaff()
    (improper,) = ff.get_types("improper")
    assert improper.params["estimated"] == 1.0
    assert ff.get_style("pair", "coul/cut").params["delta"] == 0.0
    written = _every_writer(ff, frame, tmp_path)
    for engine in ("LAMMPS", "GROMACS", "OpenMM"):
        assert "estimate" not in written[engine], engine
    # frcmod states the provenance where parmchk2 does: the row's comment.
    assert "penalty score=" in written["frcmod"]


def _improper_energy(ff: ForceField, frame: mp.core.Frame) -> float:
    """What the ``impropers`` rows of ``frame`` cost under ``ff``, kcal/mol."""
    without = frame.copy()
    del without["impropers"]
    energy = [
        mp.ff.PotentialCompiler(ff).compile(f).evaluate(f)[0] for f in (frame, without)
    ]
    return energy[0] - energy[1]


def test_an_opls_improper_keeps_its_energy_through_every_engine_format(
    tmp_path: Path,
) -> None:
    """Acetamide with its O and one amide H pushed out of plane: both impropers
    (10.5 and 1 kcal/mol) cost the same after a write and a read."""
    mol = mp.io.smiles.read_smiles("CC(=O)N").to_atomistic()
    mol, _ = mp.conformer.Conformer(add_hydrogens=True, seed=7).generate(mol)
    for index, dz in ((2, 0.4), (7, 0.3)):
        atom = mol.atoms[index]
        atom["z"] = atom["z"] + dz
    typifier = mp.ff.typifier.OplsAaTypifier()
    frame = typifier.typify(mol).to_frame()
    ff = typifier.forcefield()
    frame["atoms"]["mol_id"] = np.ones(frame["atoms"].n_rows, dtype=np.uint64)
    assert frame["impropers"].n_rows == 2
    xyz = np.asarray(frame["atoms"]["x", "y", "z"])
    want = 0.0
    for row, k in zip(
        zip(*(frame["impropers"][f"atom{c}"] for c in "ijkl")), (10.5, 1)
    ):
        p = xyz[[int(i) for i in row]]
        axis = (p[2] - p[1]) / np.linalg.norm(p[2] - p[1])
        u, v = (w - (w @ axis) * axis for w in (p[0] - p[1], p[3] - p[2]))
        cos = u @ v / np.linalg.norm(u) / np.linalg.norm(v)
        want += 2 * k * (1 - cos**2)
    assert want > 0.1
    assert _improper_energy(ff, frame) == pytest.approx(want, rel=1e-9)

    top = tmp_path / "system.top"
    mp.io.gromacs.GromacsTopForcefieldWriter().write_system(top, ff, frame)
    gromacs, system = mp.io.gromacs.GromacsTopForcefieldReader().read_system(top)
    for d in "xyz":
        system["atoms"][d] = np.asarray(frame["atoms"][d])
    lammps = mp.io.lammps.LammpsForcefieldReader().read(
        mp.io.Text(capture(mp.io.lammps.LammpsForcefieldWriter(frame).write, ff))
    )
    openmm = mp.io.openmm_xml.OpenmmXmlReader().read(
        mp.io.Text(capture(mp.io.openmm_xml.OpenmmXmlWriter().write, ff))
    )
    for back in (gromacs, openmm):  # neither file states a cutoff
        for style in ("lj/cut", "coul/cut"):
            back.get_style("pair", style).set(cutoff=12.0)
    assert _improper_energy(gromacs, system) == pytest.approx(want, rel=1e-6)
    assert _improper_energy(lammps, frame) == pytest.approx(want, rel=1e-6)
    assert _improper_energy(openmm, frame) == pytest.approx(want, rel=1e-6)


def test_the_openmm_file_declares_every_class_its_bonded_rows_name() -> None:
    """OpenMM matches a bonded row by the classes of the atom types: a row that
    names an undeclared one applies to nothing, silently."""
    typifier = mp.ff.typifier.OplsAaTypifier()
    mol = mp.io.smiles.read_smiles("CC(=O)N").to_atomistic()
    typifier.typify(mp.perceive.add_hydrogens(mol))
    root = ElementTree.fromstring(
        capture(mp.io.openmm_xml.OpenmmXmlWriter().write, typifier.forcefield())
    )
    declared = {t.get("class") for t in root.iter("Type")}
    named = {
        value
        for tag in ("Bond", "Angle", "Proper", "Improper")
        for row in root.iter(tag)
        for key, value in row.items()
        if key.startswith("class")
    }
    assert named - {""} == {"C", "CT", "H", "HC", "N", "O"}
    assert named - {""} <= declared


def test_a_parameter_no_format_holds_is_refused_by_every_writer(tmp_path: Path) -> None:
    ff = ForceField("bogus", units="real")
    atoms = ff.def_style("atom", "full")
    a, b = atoms.def_type("A", mass=12.0), atoms.def_type("B", mass=1.0)
    lj = ff.def_style("pair", "lj/cut", {"cutoff": 10.0, "mixing": "arithmetic"})
    lj.def_type("A", a, epsilon=0.1, sigma=3.4)
    lj.def_type("B", b, epsilon=0.02, sigma=2.6)
    ff.def_style("bond", "harmonic").def_type("A-B", a, b, k=340.0, r0=1.09, bogus=1.0)
    frame = _part(["C", "H"], ["A", "B"], [-0.1, 0.1], [(0, 1)])
    frame["atoms"]["mol_id"] = np.array([1, 1], dtype=np.uint64)
    with pytest.raises(ValueError, match="bogus"):
        capture(mp.io.lammps.LammpsForcefieldWriter(frame).write, ff)
    with pytest.raises(ValueError, match="bogus"):
        mp.io.gromacs.GromacsTopForcefieldWriter().write_system(
            tmp_path / "x.top", ff, frame
        )
    with pytest.raises(ValueError, match="bogus"):
        capture(mp.io.openmm_xml.OpenmmXmlWriter().write, ff)
    with pytest.raises(ValueError, match="bogus"):
        capture(mp.io.amber.AmberFrcmodWriter().write, ff)


def test_coul_cut_delta_is_written_at_its_default_and_refused_off_it(
    tmp_path: Path,
) -> None:
    ff, frame = _native_gaff()
    _every_writer(ff, frame, tmp_path)
    ff.get_style("pair", "coul/cut").set(delta=0.5)
    with pytest.raises(ValueError, match="delta"):
        mp.io.gromacs.GromacsTopForcefieldWriter().write_system(
            tmp_path / "x.top", ff, frame
        )
    with pytest.raises(ValueError, match="delta"):
        capture(mp.io.lammps.LammpsForcefieldWriter(frame).write, ff)


# ---------------------------------------------------------------------------
# Null cells after Frame.concat
# ---------------------------------------------------------------------------


def _part(
    elements: list[str], types: list[str], charges: list[float], bonds
) -> mp.core.Frame:
    n = len(elements)
    atoms = mp.core.Block()
    atoms.insert("element", elements)
    atoms.insert("type", types)
    atoms.insert("charge", np.array(charges))
    for d, key in enumerate("xyz"):
        atoms.insert(key, np.arange(n, dtype=float) + d)
    b = mp.core.Block()
    b.insert("atomi", np.array([i for i, _ in bonds], dtype=np.uint64))
    b.insert("atomj", np.array([j for _, j in bonds], dtype=np.uint64))
    b.insert("type", [f"{types[i]}-{types[j]}" for i, j in bonds])
    frame = mp.core.Frame()
    frame["atoms"] = atoms
    frame["bonds"] = b
    return frame


def _concat() -> mp.core.Frame:
    """A water stated whole, then a C-H stating no id, name or residue."""
    water = _part(
        ["O", "H", "H"], ["OW", "HW", "HW"], [-0.8, 0.4, 0.4], [(0, 1), (0, 2)]
    )
    water["atoms"]["id"] = np.array([1, 2, 3], dtype=np.uint64)
    water["atoms"]["name"] = ["OW", "HW1", "HW2"]
    water["atoms"]["res_name"] = ["SOL"] * 3
    water["atoms"]["res_id"] = np.array([7, 7, 7], dtype=np.uint64)
    ch = _part(["C", "H"], ["CT", "HC"], [-0.1, 0.1], [(0, 1)])
    joined = mp.core.Frame.concat([water, ch])
    assert list(joined["atoms"].validity("id")) == [True, True, True, False, False]
    joined["atoms"]["mass"] = [
        float(mp.core.Element.by_symbol(e).mass) for e in joined["atoms"]["element"]
    ]
    joined["atoms"]["mol_id"] = np.array([1, 1, 1, 2, 2], dtype=np.uint64)
    return joined


def test_the_lammps_data_writer_refuses_a_null_id_and_numbers_a_missing_one() -> None:
    frame = _concat()
    with pytest.raises(
        ValueError, match=r"atoms\.id is null in 2 of 5 rows \(rows 3-4"
    ):
        capture(mp.io.write_lammps_data, frame)
    del frame["atoms"]["id"]
    text = capture(mp.io.write_lammps_data, frame)
    atoms = text.split("Atoms")[1].strip().splitlines()[2:7]
    assert [line.split()[0] for line in atoms] == ["1", "2", "3", "4", "5"]


def test_a_null_charge_is_refused_by_column_and_rows() -> None:
    frame = _concat()
    del frame["atoms"]["id"]
    frame["atoms"].set_validity("charge", [True, True, True, False, True])
    with pytest.raises(
        ValueError, match=r"atoms\.charge is null in 1 of 5 rows \(row 3"
    ):
        capture(mp.io.write_lammps_data, frame)


def test_gro_and_pdb_generate_unset_names_and_residues() -> None:
    frame = _concat()
    with pytest.raises(ValueError, match=r"atoms\.id is null"):
        capture(mp.io.write_gro, frame)
    del frame["atoms"]["id"]
    lines = capture(mp.io.write_gro, frame).splitlines()[2:7]
    labels = [
        (line[0:5].strip(), line[5:10].strip(), line[10:15].strip()) for line in lines
    ]
    assert labels == [
        ("7", "SOL", "OW"),
        ("7", "SOL", "HW1"),
        ("7", "SOL", "HW2"),
        ("2", "MOL", "C1"),
        ("2", "MOL", "H1"),
    ]
    pdb = [
        line
        for line in capture(mp.io.write_pdb, frame).splitlines()
        if line.startswith("ATOM")
    ]
    assert (pdb[3][12:16].strip(), pdb[3][17:20]) == ("C1", "MOL")
