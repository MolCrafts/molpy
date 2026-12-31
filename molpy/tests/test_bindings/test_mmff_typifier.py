"""Python-binding coverage for MMFF graph typification."""

import molpy as mp


def _ethane() -> "mp.core.Atomistic":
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


def test_mmff_typify_returns_typed_atomistic_topology():
    typifier = mp.ff.typifier.Mmff94Typifier()
    typed = typifier.typify(_ethane())
    assert isinstance(typed, mp.core.Atomistic)

    frame = typed.to_frame()
    assert frame["atoms"].n_rows == 8
    assert frame["bonds"].n_rows == 7
    assert frame["angles"].n_rows == 12
    assert frame["dihedrals"].n_rows == 9
    assert len(frame["atoms"]["charge"]) == 8


def test_aromatic_carbon_and_pyridine_nitrogen_use_the_mmff_ring_model():
    for text, heavy in (
        ("c1ccccc1", ["37"] * 6),
        ("C1=CC=CC=C1", ["37"] * 6),
        ("n1ccccc1", ["38", *(["37"] * 5)]),
    ):
        mol = mp.io.smiles.read_smiles(text).to_atomistic()
        mp.perceive.assign_aromaticity(mol, reperceive=True)
        mol = mp.perceive.add_hydrogens(mol)
        before = [(b["bond_type"], b["bond_number"]) for b in mol.bonds]
        for typifier in (
            mp.ff.typifier.Mmff94Typifier(),
            mp.ff.typifier.Mmff94sTypifier(),
        ):
            typed = typifier.typify(mol)
            assert [a["type"] for a in typed.atoms if a["atomic_number"] > 1] == heavy
            assert [(b["bond_type"], b["bond_number"]) for b in mol.bonds] == before


def test_delocalized_nitrogen_keeps_its_type_in_reversed_smiles():
    for a, ia, b, ib, expected in (
        ("CN=CNC", 3, "CNC=NC", 1, "40"),
        ("CC=CN(C)C", 3, "CN(C)C=CC", 1, "40"),
        ("N#CN(C)C", 2, "CN(C)C#N", 1, "43"),
        ("CC(=O)N(C)C=C", 3, "C=CN(C)C(C)=O", 2, "10"),
    ):
        for text, idx in ((a, ia), (b, ib)):
            mol = mp.perceive.add_hydrogens(
                mp.io.smiles.read_smiles(text).to_atomistic()
            )
            for typifier in (
                mp.ff.typifier.Mmff94Typifier(),
                mp.ff.typifier.Mmff94sTypifier(),
            ):
                atoms = list(typifier.typify(mol).atoms)
                assert atoms[idx]["atomic_number"] == 7
                assert atoms[idx]["type"] == expected, text


def test_conjugated_five_membered_ring_uses_secondary_torsion_parameters():
    mol = mp.io.smiles.read_smiles("CC1=C(C)C(=O)CO1").to_atomistic()
    mol = mp.perceive.add_hydrogens(mol)
    for typifier in (mp.ff.typifier.Mmff94Typifier(), mp.ff.typifier.Mmff94sTypifier()):
        terms = typifier.typify(mol).to_frame()["dihedrals"]
        row = list(terms["type"]).index("5@2_2_3_1_6")
        assert [terms[k][row] for k in ("v1", "v2", "v3")] == [0.0, 0.5, 0.35]
