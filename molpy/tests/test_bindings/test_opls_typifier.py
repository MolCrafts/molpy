"""Python-binding coverage for the native OPLS-AA typifier."""

import math

import molpy as mp
import numpy as np
import pytest


def _ethane() -> "mp.core.Atomistic":
    """Ethane (C2H6) with explicit hydrogens and a plausible geometry."""
    mol = mp.core.Atomistic()
    c1 = mol.add_atom(atomic_number=6, x=0.0, y=0.0, z=0.0)
    c2 = mol.add_atom(atomic_number=6, x=1.54, y=0.0, z=0.0)
    hpos = [
        (c1, (-0.36, 1.03, 0.0)),
        (c1, (-0.36, -0.51, 0.89)),
        (c1, (-0.36, -0.51, -0.89)),
        (c2, (1.90, 1.03, 0.0)),
        (c2, (1.90, -0.51, 0.89)),
        (c2, (1.90, -0.51, -0.89)),
    ]
    for c, (x, y, z) in hpos:
        h = mol.add_atom(atomic_number=1, x=x, y=y, z=z)
        mol.add_bond(c, h)
    mol.add_bond(c1, c2)
    return mol


def test_typify_assigns_atom_types():
    """typify() returns a typed Atomistic graph."""
    typifier = mp.ff.typifier.OplsAaTypifier()
    typed = typifier.typify(_ethane())
    assert isinstance(typed, mp.core.Atomistic)
    frame = typed.to_frame()
    atoms = frame["atoms"]
    assert atoms.n_rows == 8
    types = atoms["type"]
    # Every atom typed (no empty / null type label).
    assert all(str(t) != "" for t in types)


def test_typify_and_compose_potentials():
    """typify() adds bonded blocks; compose path yields finite energy (no build())."""
    typifier = mp.ff.typifier.OplsAaTypifier()
    mol = _ethane()
    typed = typifier.typify(mol)
    frame = typed.to_frame()
    assert frame["bonds"].n_rows == 7
    assert frame["angles"].n_rows == 12
    assert frame["dihedrals"].n_rows == 9
    # Every pair within three bonds of ethane's eight atoms: 7 + 12 + 9.
    assert frame["pairs"].n_rows == 28

    pots = mp.ff.PotentialCompiler(typifier.forcefield()).compile(frame)
    energy, forces = pots.evaluate(frame)
    assert math.isfinite(energy)
    assert np.isfinite(np.asarray(forces)).all()


def test_xml_source_constructs():
    """The constructor accepts OPLS-AA XML text (``mp.io.Text``), its
    bytes, or a path; a plain ``str`` is ambiguous and refused."""
    # The embedded canonical set is also reachable via the reader; round-trip a
    # minimal well-formed OPLS-AA forcefield document.
    xml = (
        "<ForceField><AtomTypes>"
        '<Type name="opls_135" class="CT" element="C" mass="12.011"/>'
        "</AtomTypes></ForceField>"
    )
    typifier = mp.ff.typifier.OplsAaTypifier(mp.io.Text(xml))
    assert typifier is not None
    assert mp.ff.typifier.OplsAaTypifier(xml.encode()) is not None
    with pytest.raises(TypeError, match="molpy.io.Text"):
        mp.ff.typifier.OplsAaTypifier(xml)


def test_a_path_source_constructs(tmp_path):
    path = tmp_path / "opls.xml"
    path.write_text(
        "<ForceField><AtomTypes>"
        '<Type name="opls_135" class="CT" element="C" mass="12.011"/>'
        "</AtomTypes></ForceField>",
        encoding="utf-8",
    )
    assert mp.ff.typifier.OplsAaTypifier(path) is not None


def test_invalid_xml_raises_not_panics():
    """Malformed input raises a Python exception rather than aborting."""
    with pytest.raises((ValueError, RuntimeError)):
        mp.ff.typifier.OplsAaTypifier(mp.io.Text("<not valid xml <<<"))


def test_oplsaa_rejects_coarse_grain():
    typifier = mp.ff.typifier.OplsAaTypifier()
    cg = mp.core.CoarseGrain()
    with pytest.raises(TypeError):
        typifier.typify(cg)


def _typed_clp(
    smiles: str, **options
) -> tuple["mp.core.Atomistic", "mp.ff.ForceField"]:
    """A SMILES molecule with explicit hydrogens and coordinates, typed by CL&P."""
    typifier = mp.ff.typifier.OplsAaTypifier.clp(**options)
    graph = mp.io.smiles.read_smiles(smiles).to_atomistic()
    mol, _ = mp.conformer.Conformer(add_hydrogens=True, seed=7).generate(graph)
    return typifier.typify(mol), typifier.forcefield()


def test_impropers_reach_the_frame_and_an_amine_is_no_error():
    """One improper for the ester carbon, centre third, carbonyl O last, and none
    for the amine N; a centre without a row is no error by default."""
    mol = mp.io.smiles.read_smiles("CC(=O)OCCN(C)C").to_atomistic()
    mol = mp.perceive.add_hydrogens(mol)
    typifier = mp.ff.typifier.OplsAaTypifier(missing="skip")
    impropers = typifier.typify(mol).to_frame()["impropers"]
    atoms = [int(impropers[f"atom{c}"][0]) for c in "ijkl"]
    assert impropers.n_rows == 1
    assert atoms == [0, 3, 1, 2]
    assert impropers["k"][0] == pytest.approx(43.932 / 4.184)

    amine = mp.perceive.add_hydrogens(mp.io.smiles.read_smiles("CN(C)C").to_atomistic())
    assert mp.ff.typifier.OplsAaTypifier().typify(amine).n_impropers == 0


def _dihedral_angle(p: np.ndarray) -> float:
    b1, b2, b3 = p[1] - p[0], p[2] - p[1], p[3] - p[2]
    n1, n2 = np.cross(b1, b2), np.cross(b2, b3)
    return math.atan2(np.linalg.norm(b2) * np.dot(b1, n2), np.dot(n1, n2))


def test_clp_energy_of_fsi_equals_the_published_formula():
    """[N(SO2F)2]- by hand from the rows of ``il.ff`` 2026/12/02 (kJ/mol, Å).

    Every term is evaluated here from the published numbers and the positions;
    molpy's energy, compiled from the typed molecule, must equal the sum."""
    typed, forcefield = _typed_clp("FS(=O)(=O)[N-]S(=O)(=O)F")
    charge = {"NBT": -0.66, "SBT": 1.02, "OBT": -0.53, "FSI": -0.13}
    lj = {
        "NBT": (3.25, 0.71128),
        "SBT": (3.55, 1.046),
        "OBT": (3.15, 0.83736),
        "FSI": (3.118, 0.2554),
    }
    bond = {
        "NBT-SBT": (1.570, 3137.0),
        "OBT-SBT": (1.437, 5331.0),
        "FSI-SBT": (1.575, 1879.0),
    }
    angle = {
        "SBT-NBT-SBT": (125.6, 671.0),
        "NBT-SBT-OBT": (113.6, 789.0),
        "OBT-SBT-OBT": (118.5, 969.0),
        "FSI-SBT-OBT": (104.1, 1077.0),
        "FSI-SBT-NBT": (103.0, 902.0),
    }
    torsion = {
        "FSI-SBT-NBT-SBT": (11.445, -15.186, -3.212),
        "OBT-SBT-NBT-SBT": (0.0, 0.0, -0.015),
    }

    def key(labels: list[str]) -> str:
        return min("-".join(labels), "-".join(reversed(labels)))

    frame = typed.to_frame()
    atoms, bonds = frame["atoms"], frame["bonds"]
    types = [str(t) for t in atoms["type"]]
    xyz = np.asarray(atoms["x", "y", "z"])
    near: dict[int, set[int]] = {i: set() for i in range(len(types))}
    for i, j in zip(bonds["atomi"], bonds["atomj"]):
        near[int(i)].add(int(j))
        near[int(j)].add(int(i))

    energy = 0.0
    separation: dict[tuple[int, int], int] = {}
    for i in near:
        for j in near[i]:
            if i < j:
                r0, k = bond[key([types[i], types[j]])]
                energy += k / 2 * (np.linalg.norm(xyz[i] - xyz[j]) - r0) ** 2
            separation[i, j] = 2
            for k_ in near[j] - {i}:
                separation.setdefault((i, k_), 3)
                if i < k_:
                    u, v = xyz[i] - xyz[j], xyz[k_] - xyz[j]
                    theta = math.acos(u @ v / np.linalg.norm(u) / np.linalg.norm(v))
                    theta0, k = angle[key([types[i], types[j], types[k_]])]
                    energy += k / 2 * (theta - math.radians(theta0)) ** 2
                for last in near[k_] - {i, j}:
                    separation.setdefault((i, last), 4)
                    if i < last:
                        v1, v2, v3 = torsion[key([types[a] for a in (i, j, k_, last)])]
                        phi = _dihedral_angle(xyz[[i, j, k_, last]])
                        energy += v1 / 2 * (1 + math.cos(phi)) + v2 / 2 * (
                            1 - math.cos(2 * phi)
                        )
                        energy += v3 / 2 * (1 + math.cos(3 * phi))
    coulomb = 332.06371 * 4.184
    for i in near:
        for j in range(i):
            scale = {2: 0.0, 3: 0.0, 4: 0.5}.get(separation.get((i, j), 5), 1.0)
            r = np.linalg.norm(xyz[i] - xyz[j])
            sigma = math.sqrt(lj[types[i]][0] * lj[types[j]][0])
            epsilon = math.sqrt(lj[types[i]][1] * lj[types[j]][1])
            energy += scale * 4 * epsilon * ((sigma / r) ** 12 - (sigma / r) ** 6)
            energy += scale * coulomb * charge[types[i]] * charge[types[j]] / r

    got, _ = mp.ff.PotentialCompiler(forcefield).compile(frame).evaluate(frame)
    assert got * 4.184 == pytest.approx(energy, rel=1e-6)


def test_clp_types_a_zwitterion_once_its_missing_terms_are_borrowed():
    zwitterion = "CC(C)C(=O)OCC[N+](C)(C)CCCS(=O)(=O)[N-]S(=O)(=O)C(F)(F)F"
    with pytest.raises(ValueError, match="no bonded type for CSB-SBT"):
        _typed_clp(zwitterion)
    typed, _ = _typed_clp(zwitterion, missing=mp.ff.typifier.Analogy.clp())
    assert sum(atom["charge"] for atom in typed.atoms) == pytest.approx(0.0, abs=1e-9)
    borrowed = {
        bond["type"]: (bond["estimate_analog"], bond.get("estimate_penalty"))
        for bond in typed.bonds
        if bond.get("estimated")
    }
    assert borrowed == {"CT-SB_clp": ("CT-SO_clp", None)}


def test_clp_refuses_an_ion_it_does_not_cover():
    with pytest.raises(ValueError, match=r"atom 0 \(P\)"):
        mp.ff.typifier.OplsAaTypifier.clp().typify(
            mp.io.smiles.read_smiles("[P-](F)(F)(F)(F)(F)F").to_atomistic()
        )
