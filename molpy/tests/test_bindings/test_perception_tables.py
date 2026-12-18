"""Chemistry side tables keep row order, including explicit hydrogens."""

import molpy as mp
import numpy as np
import pytest


def test_scaffold_signature_is_canonical_for_ring_and_acyclic_graphs():
    def signature(text, fallback=False):
        mol = mp.io.smiles.read_smiles(text).to_atomistic()
        mp.perceive.assign_aromaticity(mol, reperceive=True)
        return mp.perceive.perceive_scaffold_signature(mol, acyclic_heavy=fallback)

    ring = signature("Cc1ccccc1")
    assert ring == signature("c1ccccc1O") == signature("C1=CC=CC=C1")
    assert ring[0] == [(6, 0, True)] * 6
    assert len(ring[1]) == 6 and all(i < j and k == 4 for i, j, k in ring[1])
    assert signature("CCO") == ([], [])
    assert signature("CCO", True) == signature("[OH:9][CH2:8][CH3:7]", True)
    assert signature("CCO", True) != signature("CC[O-]", True)
    assert signature("[H][H]", True) == ([(1, 0, False)] * 2, [(0, 1, 1)])
    assert signature("O=C1CC1") != signature("OC1CC1")


def test_atom_and_bond_features_follow_live_rows():
    p = mp.perceive
    mol = mp.io.smiles.read_smiles("[H]O[H]").to_atomistic()
    a = p.perceive_atom_features(mol, [8, 1], ring_sizes=[4], degree_scale=0.25)
    np.testing.assert_array_equal(a[1], [1, 0, 0, 0.5, 0.5, 0, 0, 0, 0, 0, 1])
    np.testing.assert_array_equal(a[0], [0, 1, 0, 0.25, 0, 0, 0, 0, 0, 0, 0])
    np.testing.assert_array_equal(a[2], a[0])
    assert a.dtype == np.float64
    b = p.perceive_bond_features(mol)
    np.testing.assert_array_equal(b, [[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]] * 2)
    pyridine = mp.io.smiles.read_smiles("n1ccccc1").to_atomistic()
    p.assign_aromaticity(pyridine, reperceive=True)
    a = p.perceive_atom_features(pyridine, [6, 7], ring_sizes=[6, 5])
    np.testing.assert_array_equal(a[0], [0, 1, 0, 2, 0, 1, 1, 1, 0, 0, 1, 0])
    np.testing.assert_array_equal(
        p.perceive_bond_features(pyridine), [[0.0, 0.0, 0.0, 1.0, 1.0, 1.0]] * 6
    )
    ion = mp.io.smiles.read_smiles("[Cl-]").to_atomistic()
    assert p.perceive_atom_features(ion, [17])[0, 1] == -1.0
    assert p.perceive_bond_features(ion).shape == (0, 6)
    for elements in ([8], [1, 8, 8], []):
        with pytest.raises(ValueError):
            p.perceive_atom_features(mol, elements)
    for scale in (0.0, np.inf, np.nan, -1.0):
        with pytest.raises(ValueError):
            p.perceive_atom_features(mol, [1, 8], degree_scale=scale)
    for sizes in ([2], [5, 5]):
        with pytest.raises(ValueError):
            p.perceive_atom_features(mol, [1, 8], ring_sizes=sizes)


def test_nonbonded_pairs_use_shortest_paths_and_optional_disconnected_pairs():
    top = mp.Topology(6)
    top.add_bonds([(2, 1), (1, 0), (2, 3), (3, 4)])
    pairs, one_four = top.nonbonded_pairs()
    np.testing.assert_array_equal(pairs, [[0, 3], [0, 4], [1, 4]])
    np.testing.assert_array_equal(one_four, [True, False, True])
    assert pairs.dtype == np.uint64 and one_four.dtype == np.bool_
    pairs, one_four = top.nonbonded_pairs(include_disconnected=True)
    np.testing.assert_array_equal(
        pairs[~one_four], [[0, 4], [0, 5], [1, 5], [2, 5], [3, 5], [4, 5]]
    )
    top.add_bonds([(4, 0)])
    assert top.nonbonded_pairs()[0].shape == (0, 2)
    assert mp.Topology(0).nonbonded_pairs()[1].shape == (0,)


def test_atom_map_survives_reordered_explicit_hydrogens():
    graph = mp.io.smiles.read_smiles("[O:2]([H:3])[H:1]").to_atomistic()
    text = mp.io.smiles.write_smiles(
        graph, canonical=False, hydrogens="explicit_all", include_stereo=True
    )
    atoms = mp.io.smiles.read_smiles(text).to_atomistic().atoms
    assert sorted((a["atom_map"], a["atomic_number"]) for a in atoms) == [
        (1, 1),
        (2, 8),
        (3, 1),
    ]


def test_carboxylate_classes_and_valence():
    mol = mp.io.smiles.read_smiles("CC(=O)[O-]").to_atomistic()
    assert mp.perceive.perceive_symmetry_classes(mol) == [0, 1, 2, 2]
    assert mp.perceive.perceive_chemical_classes(mol) == [0, 1, 2, 3]
    assert mp.perceive.perceive_implicit_hydrogens(mol) == [3, 0, 0, 0]
    assert mp.perceive.perceive_valence_deficits(mol) == [3, 0, 0, 0]
    drawn = mp.perceive.add_hydrogens(mol)
    assert mp.perceive.perceive_valence_deficits(drawn) == [0] * 7
    assert mp.perceive.perceive_symmetry_classes(drawn) == [0, 1, 2, 2, 4, 4, 4]
    assert mp.perceive.perceive_chemical_classes(drawn) == [0, 1, 2, 3, 4, 4, 4]


def test_symmetry_ranks_order_classes_by_connectivity_independently_of_input_order():
    def ranks(text):
        mol = mp.io.smiles.read_smiles(text).to_atomistic()
        return mp.perceive.perceive_symmetry_ranks(mol)

    assert ranks("FCCCO") == [1, 3, 4, 2, 0]
    assert ranks("OCCCF") == ranks("FCCCO")[::-1]
    assert ranks("CC(=O)[O-]") == [0, 2, 1, 1]
    assert ranks("[O-:8]C(=O)C") == [1, 2, 1, 0]
    assert ranks("[2H]CC[H]") == [1, 3, 2, 0]
    assert ranks("c1ccccc1") == [0] * 6
    assert mp.perceive.perceive_symmetry_ranks(mp.Atomistic()) == []


def test_reference_ranks_propagate_the_difference_between_ring_and_linker_to_hydrogen():
    connected = mp.io.smiles.read_smiles("C1CC1CCC2CC2").to_atomistic()
    mol = mp.perceive.add_hydrogens(connected)
    ranks = mp.perceive.perceive_symmetry_ranks(mol)
    assert ranks[0] == ranks[1] == ranks[6] == ranks[7]
    assert ranks[3] == ranks[4] != ranks[0]
    assert len(set(ranks[8:])) == 3


def test_ring_size_columns_can_use_one_minimum_basis_or_all_alternatives():
    mol = mp.io.smiles.read_smiles("C1CC2CC1C2").to_atomistic()
    table = mp.perceive.perceive_atom_features
    relevant = table(mol, [6], ring_sizes=[4, 5])
    minimum = table(mol, [6], ring_sizes=[4, 5], ring_basis="minimum")
    np.testing.assert_array_equal(relevant[:, 6:8].sum(0), [4, 6])
    np.testing.assert_array_equal(minimum[:, 6:8].sum(0), [4, 5])
    np.testing.assert_array_equal(
        np.delete(minimum, 7, axis=1), np.delete(relevant, 7, axis=1)
    )
    with pytest.raises(ValueError, match="ring_basis"):
        table(mol, [6], ring_basis="unknown")


def test_amide_and_aromatic_hybridization():
    hybrid = mp.perceive.Hybridization
    mol = mp.io.smiles.read_smiles("CC(=O)N").to_atomistic()
    assert mp.perceive.perceive_hybridizations(mol) == [hybrid.Sp3] + [hybrid.Sp2] * 3
    assert mp.perceive.perceive_conjugated_bonds(mol) == [False, True, True]
    benzene = mp.io.smiles.read_smiles("c1ccccc1").to_atomistic()
    assert mp.perceive.assign_kekule_bond_orders(benzene)
    assert mp.perceive.perceive_conjugated_bonds(benzene) == [True] * 6
    assert mp.perceive.perceive_hybridizations(benzene) == [hybrid.Sp2] * 6
    assert mp.perceive.perceive_chemical_classes(benzene) == [0] * 6
    assert mp.perceive.perceive_valence_deficits(benzene) == [1] * 6


def test_unsaturated_brackets_and_excess_valence_are_distinct():
    mol = mp.io.smiles.read_smiles("[CH3]").to_atomistic()
    drawn = mp.perceive.add_hydrogens(mol)
    assert mp.perceive.perceive_valence_deficits(drawn) == [1, 0, 0, 0]
    excess = mp.io.smiles.read_smiles("C(F)(F)(F)(F)F").to_atomistic()
    assert mp.perceive.perceive_valence_deficits(excess) == [-1, 0, 0, 0, 0, 0]


def test_bridge_symmetry_and_scaffold_atom_views():
    mol = mp.io.smiles.read_smiles("OC1CC2CCC1CC2").to_atomistic()
    assert mp.perceive.perceive_scaffold(mol) == list(mol.atoms)[1:]
    assert mp.perceive.perceive_rings(mol).ring_sizes() == [6, 6]
    cycles = mp.perceive.perceive_relevant_rings(mol)
    assert cycles.ring_sizes() == [6, 6, 6]
    assert [cycles.n_atom_rings(a) for a in mol.atoms] == [0, 2, 2, 3, 2, 2, 3, 2, 2]
    assert (
        mp.perceive.perceive_scaffold(mp.io.smiles.read_smiles("CC").to_atomistic())
        == []
    )


def test_explicit_hydrogens_can_be_folded_back():
    mol = mp.io.smiles.read_smiles("[H]O[H]").to_atomistic()
    heavy = mp.perceive.remove_hydrogens(mol)
    assert heavy.n_atoms == 1
    assert mp.perceive.perceive_implicit_hydrogens(heavy) == [2]
    assert mol.n_atoms == 3


def test_live_row_numbers_and_topology_snapshot_after_removal():
    graph = mp.io.smiles.read_smiles("CCO").to_atomistic()
    first, second, oxygen = graph.atoms
    bond = graph.bonds[0]
    kept = graph.bonds[1]
    topo = graph.topology()
    assert topo.bonds().tolist() == [[first.row, second.row], [second.row, oxygen.row]]
    assert [bond.row, kept.row] == [0, 1]
    graph.del_atom(first)
    assert graph.atoms[oxygen.row] == oxygen
    assert kept.row == 0
    assert topo.n_bonds == 2 and graph.topology().n_bonds == 1
    with pytest.raises(ValueError, match="stale"):
        _ = first.row
    with pytest.raises(ValueError, match="stale"):
        _ = bond.row


def test_mixed_aromatic_notation_and_invalid_phase():
    mol = mp.io.smiles.read_smiles("c1ccccc1-C2=CC=CC=C2").to_atomistic()
    mp.perceive.assign_aromaticity(mol, reperceive=True)
    assert sum(b["bond_type"] == 4 for b in mol.bonds) == 12
    invalid = mp.io.smiles.read_smiles("c1cccc1").to_atomistic()
    with pytest.raises(ValueError, match="localize"):
        mp.perceive.assign_aromaticity(invalid, reperceive=True)


def test_isolated_halide_has_no_open_valence():
    anion = mp.io.smiles.read_smiles("[Cl-]").to_atomistic()
    atom = mp.io.smiles.read_smiles("[Cl]").to_atomistic()
    assert mp.perceive.perceive_valence_deficits(anion) == [0]
    assert mp.perceive.perceive_valence_deficits(atom) == [1]


def test_delocalized_order_is_independent_of_kekule_phase_and_atom_mapping():
    graph = mp.io.smiles.read_smiles("Cc1cc(F)c(Cl)cn1").to_atomistic()
    assert mp.perceive.assign_kekule_bond_orders(graph)
    rows = [a.row for a in graph.delocalized_order()]
    assert sorted(rows) == list(range(graph.n_atoms))
    other, mapping = graph.induced_subgraph(list(graph.atoms)[::-1])
    for i, a in enumerate(other.atoms):
        a["atom_map"] = i + 3
    for bond in other.bonds:
        if bond["bond_type"] == 4:
            number = mp.core.BondNumber.from_code(3 - bond["bond_number"])
            other.set_bond_class(bond, mp.core.BondOrder.Aromatic, number)
    assert graph.structural_hash() != other.structural_hash()
    assert [mapping[a] for a in graph.delocalized_order()] == list(
        other.delocalized_order()
    )


@pytest.mark.parametrize(
    "text", ["Cc1c(C)[si]2[si](cc1)=C(C)C=2C", "[b]1[b][nH]c(=O)[b]c1C"]
)
def test_aromatic_localization_satisfies_silicon_and_boron(text):
    graph = mp.io.smiles.read_smiles(text).to_atomistic()
    mp.perceive.assign_aromaticity(graph, reperceive=True)
    drawn = mp.perceive.add_hydrogens(graph)
    assert mp.perceive.perceive_valence_deficits(drawn) == [0] * drawn.n_atoms


def test_shared_alkene_directions_require_equivalent_arms():
    graph = mp.io.smiles.read_smiles(r"C/C=C\C(/C=C\C)=N/N=C/F").to_atomistic()
    assert [b.get("stereo") for b in graph.bonds if b.get("stereo")] == ["Z", "Z", "E"]
    with pytest.raises(ValueError, match="same side"):
        mp.io.smiles.read_smiles(r"C/C=C\C(/C=C/C)=N/N=C/F").to_atomistic()


def test_row_reordering_preserves_alkene_geometry_with_two_carbon_neighbors():
    m = mp.io.smiles.read_smiles(r"C/C(C(=O)O)=C\CN").to_atomistic()
    rev, _ = m.induced_subgraph(list(m.atoms)[::-1])
    assert mp.perceive.perceive_atom_mappings(m, rev, stereo=True)
    a = mp.io.smiles.write_smiles(m, canonical=True, include_stereo=True)
    b = mp.io.smiles.write_smiles(rev, canonical=True, include_stereo=True)
    assert a == b
    decoded = mp.io.smiles.read_smiles(b).to_atomistic()
    assert mp.perceive.perceive_atom_mappings(m, decoded, stereo=True)


def test_topological_ranks_preserve_isotopes_and_propagate_the_difference():
    labelled = mp.io.smiles.read_smiles("[2H]CC[H]").to_atomistic()
    ordinary = mp.io.smiles.read_smiles("[H]CC[H]").to_atomistic()
    assert mp.perceive.perceive_symmetry_classes(ordinary) == [0, 1, 1, 0]
    assert mp.perceive.perceive_symmetry_classes(labelled) == [0, 1, 2, 3]
    assert mp.perceive.perceive_chemical_classes(labelled) == [0, 1, 2, 3]


def test_overlapping_rings_keep_minimum_size_for_the_whole_path():
    # A triangle and square share only bond 0-2.
    mol = mp.io.smiles.read_smiles("C12CC1CC2O").to_atomistic()
    rings = mp.perceive.perceive_relevant_rings(mol)
    assert rings.atom_ring_sizes() == [[3, 4], [3], [3, 4], [4], [4], []]
    paths = rings.path_ring_sizes(4)
    assert paths[(0, 2)] == paths[(2, 0)] == 3
    assert paths[(2, 0, 1)] == paths[(1, 0, 2)] == 3
    assert paths[(4, 0, 2, 3)] == paths[(3, 2, 0, 4)] == 4
    assert (1, 2, 3) not in paths
    assert (0, 4, 5) not in paths
    assert (0, 1, 2, 0) not in paths
    assert all(len(k) == 2 for k in rings.path_ring_sizes(2))
    with pytest.raises(ValueError):
        rings.path_ring_sizes(1)


def test_topology_weighted_adjacency_is_in_bond_order():
    top = mp.Topology(4)
    top.add_bonds([(2, 0), (1, 2)])
    matrix = top.adjacency_matrix([1.5, 2])
    assert matrix.tolist() == [
        [0, 0, 1.5, 0],
        [0, 0, 2, 0],
        [1.5, 2, 0, 0],
        [0, 0, 0, 0],
    ]
    matrix[0, 2] = 7
    assert top.adjacency_matrix()[0, 2] == 1
    for weights in ([1], [1, float("nan")]):
        with pytest.raises(ValueError):
            top.adjacency_matrix(weights)
