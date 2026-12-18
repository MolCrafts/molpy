"""Row-preserving geometry and chemical assignments across the Python seam."""

import numpy as np
import pytest

import molpy as mp


def test_assign_connectivity_preserves_rows_and_refuses_partial_updates():
    mol = mp.Atomistic()
    atoms = [mol.add_atom(atomic_number=z) for z in (1, 8, 1)]
    xyz = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    mol.coords = xyz
    bad = mp.Topology(3)
    bad.add_bonds([(0, 1), (2, 2)])
    for invalid in (mp.Topology(4), bad):
        with pytest.raises(ValueError):
            mol.assign_connectivity(invalid)
        assert mol.n_bonds == 0
    top = mp.Topology(3)
    top.add_bonds([(2, 1), (0, 1)])
    mol.assign_connectivity(top)
    top.del_atom(0)
    np.testing.assert_array_equal(mol.topology().bonds(), [[2, 1], [0, 1]])
    np.testing.assert_array_equal(mol.coords, xyz)
    assert mol.bond_between(atoms[1], atoms[2]).row == 0
    np.testing.assert_array_equal(mol.bonds["bond_number"], [1, 1])
    np.testing.assert_array_equal(mol.bonds["bond_type"], [1, 1])
    with pytest.raises(ValueError):
        mol.assign_connectivity(mp.Topology(3))
    assert mol.n_bonds == 2


def test_connectivity_by_count_respects_radii_ties_and_unbonded_sites():
    mol = mp.Atomistic()
    for z in (1, 1, 6, 6):
        mol.add_atom(atomic_number=z)
    mol.coords = np.array(
        [[0.0, 0.0, 0.0], [0.8, 0.0, 0.0], [5.0, 0.0, 0.0], [6.5, 0.0, 0.0]]
    )
    choose = mp.perceive.perceive_connectivity_by_count
    assert choose(mol, 0).n_bonds == 0
    assert choose(mol, 1).bonds().tolist() == [[2, 3]]
    assert choose(mol, 2).bonds().tolist() == [[0, 1], [2, 3]]
    assert choose(mol, 6).n_bonds == 6 and mol.n_bonds == 0
    with pytest.raises(ValueError):
        choose(mol, 7)
    same = mp.io.smiles.read_smiles("[H].[H].[H]").to_atomistic()
    same.coords = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])
    assert choose(same, 1).bonds().tolist() == [[0, 1]]
    same.coords = np.zeros((3, 3))
    with pytest.raises(ValueError):
        choose(same, 1)


def test_pair_distance_bounds_exclude_only_self_pairs():
    box = mp.Box.cube(10.0)
    x = np.array([[0.0, 0.0, 0.0], [9.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    np.testing.assert_allclose(box.pair_distance_bounds(x), [1.0, 3.0])
    y = x.copy()
    y[1] = y[0]
    frames = np.stack((y, x))[::-1, ::-1, :]
    np.testing.assert_allclose(
        box.pair_distance_bounds(frames), [[1.0, 3.0], [0.0, 2.0]]
    )
    free = mp.Box(mp.core.Cell.undefined())
    np.testing.assert_array_equal(free.pair_distance_bounds(x[:2]), [9.0, 9.0])
    np.testing.assert_array_equal(free.pair_distance_bounds(x), [2.0, 9.0])
    for bad in (x[:1], x[:0], x[:, :2], frames[:0], np.full((2, 3), np.inf)):
        with pytest.raises(ValueError):
            free.pair_distance_bounds(bad)
    with pytest.raises(TypeError):
        free.pair_distance_bounds(x.astype(np.float32))


def test_covalent_radii_follow_atom_rows_and_do_not_guess_wildcards():
    mol = mp.io.smiles.read_smiles("[H]O[H]").to_atomistic()
    radii = mol.covalent_radii()
    assert radii.dtype == np.float64
    np.testing.assert_allclose(radii, [0.31, 0.66, 0.31], rtol=1e-6)
    radii[:] = 1.0
    mol.del_atom(mol.atoms[1])
    np.testing.assert_allclose(mol.covalent_radii(), [0.31, 0.31], rtol=1e-6)
    mol.add_atom(atomic_number=0)
    with pytest.raises(ValueError, match="radius"):
        mol.covalent_radii()


def test_packed_bond_lengths_restart_at_each_molecule():
    box = mp.Box.cube(10.0)
    x = np.array(
        [
            [0.0, 0.0, 0.0],
            [9.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 3.0, 0.0],
        ]
    )
    pairs = np.array([[1, 0], [2, 1], [1, 0]], dtype=np.int64)[:, ::-1]
    sizes = np.array([[3, 2], [2, 1]], dtype=np.int64)
    bounds = box.bond_length_bounds(x, pairs, sizes)
    np.testing.assert_allclose(bounds, [[1.0, 2.0], [3.0, 3.0]])
    assert box.bond_length_bounds(x[:0], pairs[:0], sizes[:0]).shape == (0, 2)
    for bad in ((0, 2), (0, -1), (1, 1)):
        invalid = pairs.copy()
        invalid[-1] = bad
        with pytest.raises(ValueError):
            box.bond_length_bounds(x, invalid, sizes)
    for bad in ((3, 1), (2, 2), (1, 0), (-1, 1), (2**63 - 1, 1)):
        invalid = sizes.copy()
        invalid[-1] = bad
        with pytest.raises(ValueError):
            box.bond_length_bounds(x, pairs, invalid)
    with pytest.raises(ValueError):
        box.bond_length_bounds(x, pairs[:-1], sizes)
    with pytest.raises(TypeError):
        box.bond_length_bounds(x, pairs.astype(float), sizes)
    x[0] = np.nan
    with pytest.raises(ValueError):
        box.bond_length_bounds(x, pairs, sizes)


def test_angle_components_resolve_the_nearly_straight_limit():
    box = mp.Box.cube(10.0)
    x = np.array(
        [[9.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 1.0e-12, 0.0], [3.0, 4.0, 0.0]]
    )
    frames = np.stack([x, x * [1.0, -1.0, 1.0]])[::-1]
    s, c = box.bond_angle_components(frames, [[0, 1, 2], [3, 1, 0]])
    np.testing.assert_allclose(s, [[1.0e-12, 0.8]] * 2, rtol=1e-13, atol=0)
    np.testing.assert_allclose(c, [[-1.0, -0.6]] * 2)
    assert box.bond_angle_components(x, [])[1].shape == (0,)
    with pytest.raises(ValueError):
        box.bond_angle_components(x, [(0, 1, 1)])
    with pytest.raises(ValueError):
        box.bond_angle_components(x * 0, [(0, 1, 2)])


def test_cross_products_follow_broadcast_order():
    directions = np.eye(3)
    out = mp.op.cross_products(directions[:, None], directions[None, ::-1])
    np.testing.assert_array_equal(
        out[0], [[0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]]
    )
    np.testing.assert_array_equal(out[:, ::-1], -out[:, ::-1].swapaxes(0, 1))
    assert mp.op.cross_products(directions[0], directions[:0]).shape == (0, 3)
    for bad in (directions[:, :2], directions[:2], np.full(3, np.nan)):
        with pytest.raises(ValueError):
            mp.op.cross_products(directions, bad)


def test_internal_coordinate_gradients_follow_path_order():
    box = mp.Box.cube(10.0)
    x = np.array([[9.5, 1.0, 0.0], [9.5, 0.0, 0.0], [0.5, 0.0, 0.0], [0.5, 0.0, 1.0]])
    d, grad = box.bond_length_gradients(x, [[1, 2], [2, 1]])
    np.testing.assert_array_equal(d, [1.0, 1.0])
    np.testing.assert_array_equal(grad[:, 0], [[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    np.testing.assert_array_equal(grad[:, 1], -grad[:, 0])
    frames = np.stack([x, x * [1.0, 1.0, -1.0]])[::-1]
    theta, grad = box.bond_angle_gradients(frames, np.array([[0, 1, 2]]))
    np.testing.assert_allclose(theta, np.full((2, 1), np.pi / 2))
    np.testing.assert_allclose(grad[0, 0], [[-1, 0, 0], [1, 1, 0], [0, -1, 0]])
    c, grad = box.dihedral_cosine_gradients(frames, [(0, 1, 2, 3)])
    np.testing.assert_allclose(c, np.zeros((2, 1)), atol=1e-15)
    np.testing.assert_allclose(grad[:, 0, 0, 2], [-1.0, 1.0])
    assert grad.shape == (2, 1, 4, 3)
    _, empty = box.dihedral_cosine_gradients(x, [])
    assert empty.shape == (0, 4, 3)


def test_degenerate_internal_coordinate_gradients():
    box = mp.Box(mp.core.Cell.undefined())
    x = np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    with pytest.raises(ValueError):
        box.bond_length_gradients(x, [[1, 3]])
    with pytest.raises(ValueError):
        box.bond_angle_gradients(x, [[0, 1, 2]])
    theta, grad = box.bond_angle_gradients(x, [[0, 1, 2]], linear_zero=True)
    np.testing.assert_allclose(theta, [np.pi])
    assert not np.any(grad)
    with pytest.raises(ValueError):
        box.bond_angle_gradients(x, [[1, 0, 2]], linear_zero=True)
    with pytest.raises(ValueError):
        box.dihedral_cosine_gradients(x, [[0, 1, 2, 3]])
    with pytest.raises(ValueError):
        box.bond_angle_gradients(x, [[0, 1, 0]])
    with pytest.raises(ValueError):
        box.dihedral_cosine_gradients(x, [[0, 1, 2]])


def test_connectivity_lewis_and_paths():
    mol = mp.Atomistic()
    atoms = [mol.add_atom(atomic_number=z) for z in (8, 1, 1, 7)]
    mol.coords = np.array(
        [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.25, 0.93, 0.0], [5.0, 5.0, 5.0]]
    )
    bonds = mp.perceive.perceive_connectivity(mol, 1.2)
    assert bonds.bonds().tolist() == [[0, 1], [0, 2]]
    assert bonds.shortest_path(1, 2) == [1, 0, 2]
    assert bonds.shortest_path(0, 3) is None
    with pytest.raises(IndexError):
        bonds.shortest_path(4, 1)
    assert mol.n_bonds == 0
    with pytest.raises(ValueError, match="scale"):
        mp.perceive.perceive_connectivity(mol, 0.0)
    mol.del_atom(atoms[3])
    for i, j in bonds.bonds().tolist():
        mol.add_bond(atoms[i], atoms[j])
    with pytest.raises(ValueError, match="charge"):
        mp.perceive.assign_lewis_structure(mol, charge=1)
    mp.perceive.assign_lewis_structure(mol, charge=0)
    assert [a["formal_charge"] for a in mol.atoms] == [0, 0, 0]
    assert [b["bond_number"] for b in mol.bonds] == [1, 1]


def test_mapped_molecules_and_stereo():
    a = mp.io.smiles.read_smiles("[O:2]([H:3])[H:1]").to_atomistic()
    b = mp.io.smiles.read_smiles("[H]O[H]").to_atomistic()
    mappings = mp.perceive.perceive_atom_mappings(a, b, max_matches=4)
    assert sorted(mappings) == [[1, 0, 2], [1, 2, 0]]
    assert len(mp.perceive.perceive_atom_mappings(a, b)) == 1
    left = mp.io.smiles.read_smiles("F[C@](Cl)(Br)I").to_atomistic()
    right = mp.io.smiles.read_smiles("F[C@@](Cl)(Br)I").to_atomistic()
    assert mp.perceive.perceive_atom_mappings(left, right) == []
    assert mp.perceive.perceive_atom_mappings(left, right, stereo=False) == [
        [0, 1, 2, 3, 4]
    ]


def test_atom_orbits_are_exact_and_use_row_indices():
    same = mp.io.smiles.read_smiles("F[C@H](Cl)[C@@H](Cl)F").to_atomistic()
    different = mp.io.smiles.read_smiles("F[C@H](Cl)[C@H](Cl)F").to_atomistic()
    assert mp.perceive.perceive_atom_orbits(same) == [0, 1, 2, 1, 2, 0]
    assert mp.perceive.perceive_atom_orbits(different) == list(range(6))
    assert mp.perceive.perceive_atom_orbits(different, stereo=False) == [
        0,
        1,
        2,
        1,
        2,
        0,
    ]
    assert mp.perceive.perceive_atom_orbits(mp.Atomistic()) == []


def test_set_dihedral_rotates_whole_branch_and_preserves_fixed_atoms():
    mol = mp.io.smiles.read_smiles("CCC(C)F").to_atomistic()
    start = np.array([[0.0, 1, 0], [0.0, 0, 0], [1.0, 0, 0], [1.0, 1, 0], [1.0, 0, 1]])
    mol.coords = start
    mp.conformer.set_dihedral(mol, (0, 1, 2, 3), np.pi / 2)
    np.testing.assert_allclose(mol.coords[3:], [[1, 0, 1], [1, -1, 0]], atol=1e-14)
    np.testing.assert_array_equal(mol.coords[:3], start[:3])
    mp.conformer.rotate_bond(mol, 1, 2, -np.pi / 2)
    np.testing.assert_allclose(mol.coords, start, atol=1e-14)
    with pytest.raises(ValueError, match="bond"):
        mp.conformer.rotate_bond(mol, 0, 3, 0.4)
    np.testing.assert_allclose(mol.coords, start, atol=1e-14)


def test_single_sdf_record_carries_its_title_maps_and_coords():
    mol = mp.io.smiles.read_smiles("[N+:2]([H:1])([H:3])([H:4])[H:5]").to_atomistic()
    mol.coords = np.array(
        [[0.0, 0, 0], [1.0, 1, 1], [-1.0, -1, 1], [-1.0, 1, -1], [1.0, -1, -1]]
    )
    frame = mol.to_frame()
    frame.meta["title"] = "ammonium"
    sink = bytearray()
    mp.io.write_sdf(sink, frame)
    result = mp.io.read_sdf(bytes(sink))
    assert result.meta["title"] == "ammonium"
    assert result.meta["sdf_dimension"] == "3D"
    mp.Element.fill_atomic_numbers(result)
    graph = mp.Atomistic.from_frame(result)
    assert [a["atom_map"] for a in graph.atoms] == [2, 1, 3, 4, 5]
    assert [a["formal_charge"] for a in graph.atoms] == [1, 0, 0, 0, 0]
    np.testing.assert_array_equal(graph.coords, mol.coords)


def test_uff_binds_a_typed_frame_to_the_potential():
    graph = mp.io.smiles.read_smiles("[H]O[H]").to_atomistic()
    graph.coords = np.array([[0.96, 0.0, 0.0], [0.0, 0, 0], [-0.2, 0.95, 0.0]])
    typifier = mp.ff.typifier.UffTypifier()
    typed = typifier.typify(graph)
    field = mp.ff.PotentialCompiler(typifier.forcefield()).compile(typed.to_frame())
    energy, forces = field.evaluate(graph.coords.ravel())
    assert np.isfinite(energy)
    assert forces.shape == (3, 3)
    assert np.linalg.norm(forces) > 0
    np.testing.assert_allclose(forces.sum(0), 0.0, atol=1e-10)


def test_untruncated_uff_keeps_long_range_attraction():
    graph = mp.io.smiles.read_smiles("[H].[H]").to_atomistic()
    graph.coords = np.array([[0.0, 0, 0], [7.0, 0, 0]])
    typer = mp.ff.typifier.UffTypifier()
    frame = typer.typify(graph).to_frame()
    ff = typer.forcefield()
    x = graph.coords.ravel()
    assert mp.ff.PotentialCompiler(ff).compile(frame).evaluate(x)[0] == 0
    style = ff.get_style("pair", "uff_lj")
    assert style is not None
    style.set(cutoff_factor=0.0)
    energy, forces = mp.ff.PotentialCompiler(ff).compile(frame).evaluate(x)
    assert energy < 0 and forces[0, 0] > 0
    np.testing.assert_array_equal(forces[0], -forces[1])
    style.set(cutoff_factor=-1.0)
    with pytest.raises(ValueError, match="cutoff_factor"):
        mp.ff.PotentialCompiler(ff).compile(frame)


@pytest.mark.parametrize("text", ["F[C@@](Cl)(Br)I", "N[C@@H](C)C(=O)O"])
def test_stereo_check_detects_reflection_without_relabelling(text):
    mol = mp.io.smiles.read_smiles(text).to_atomistic()
    original, _ = mp.conformer.Conformer(seed=140).generate(mol)
    mp.perceive.validate_stereo(original)
    coordinates = original.coords.copy()
    original.coords = coordinates * [-1.0, 1.0, 1.0]
    with pytest.raises(ValueError, match="tetrahedral stereo"):
        mp.perceive.validate_stereo(original)
    original.coords = coordinates
    mp.perceive.validate_stereo(original)


def test_check_double_bond_ignores_unspecified_sites_only():
    trans = mp.io.smiles.read_smiles("F/C=C/F").to_atomistic()
    cis = mp.io.smiles.read_smiles(r"F/C=C\F").to_atomistic()
    free = mp.io.smiles.read_smiles("FC=CF").to_atomistic()
    x = np.array([[-0.6, 1.1, 0], [0, 0, 0], [1.3, 0, 0], [1.9, -1.1, 0]])
    for mol in (trans, cis, free):
        mol.coords = x
    mp.perceive.validate_stereo(trans)
    mp.perceive.validate_stereo(free)
    with pytest.raises(ValueError, match="double-bond stereo"):
        mp.perceive.validate_stereo(cis)
    trans.coords = np.zeros_like(x)
    with pytest.raises(ValueError, match="double-bond stereo"):
        mp.perceive.validate_stereo(trans)


def test_cap_an_existing_triple_bond():
    graph = mp.io.smiles.read_smiles("C#N").to_atomistic()
    graph.coords = np.array([[0.0, 0.0, 0.0], [0.0, 1.16, 0.0]])
    extended = mp.perceive.add_hydrogens(graph)
    np.testing.assert_array_equal(extended.coords[:2], graph.coords)
    assert extended.coords[2, 1] < 0
    np.testing.assert_allclose(extended.coords[2, [0, 2]], 0, atol=1e-12)


def test_atom_map_preserves_molecule_and_checks_input_rows():
    mol = mp.io.smiles.read_smiles("[O:2]([H:3])[H:1]").to_atomistic()
    mol.props["title"] = "water"
    pos = np.array([[1.1, 0.0, 0.0], [1.3, 1.0, 0.0], [0.0, 0.0, 0.0]])
    mol.coords = pos
    mapping = mp.core.AtomMap.from_molecule(mol)
    assert mapping.rows == [2, 0, 1]
    assert mp.core.AtomMap([2, 3, 1]).rows == mapping.rows
    ordered = mapping.reorder(mol)
    assert ordered.props["title"] == "water"
    assert [a["atom_map"] for a in ordered.atoms] == [1, 2, 3]
    assert [a["atom_map"] for a in mol.atoms] == [2, 3, 1]
    assert ordered.topology().distances(0).tolist() == [0, 1, 2]
    np.testing.assert_array_equal(ordered.coords, pos[[2, 0, 1]])
    xyz = mapping.coordinates([8, 1, 1], pos, [1, 8, 1])
    np.testing.assert_array_equal(xyz, ordered.coords)
    xyz[0, 0] = 13
    assert pos[2, 0] == 0
    with pytest.raises(ValueError, match="duplicate atom map index 2 at rows 0 and 2"):
        mp.core.AtomMap([2, 1, 2])
    with pytest.raises(ValueError, match="element"):
        mapping.coordinates([8, 1, 1], pos, [8, 1, 1])
    with pytest.raises(ValueError, match="shape"):
        mapping.coordinates([8, 1, 1], pos[:, :2], [1, 8, 1])
    with pytest.raises(ValueError, match="finite"):
        mapping.coordinates([8, 1, 1], np.full_like(pos, np.nan), [1, 8, 1])
    with pytest.raises(ValueError):
        mp.core.AtomMap.from_molecule(mp.io.smiles.read_smiles("[H:1]O").to_atomistic())
    with pytest.raises(ValueError):
        mapping.reorder(mp.Atomistic())


@pytest.mark.parametrize("labels", [[], [0], [1, 1], [3, 1], [-1, 2], [True], [1.0]])
def test_atom_map_rejects_forged_ids(labels):
    with pytest.raises((ValueError, TypeError)):
        mp.core.AtomMap(labels)


def test_atom_partition_orders_sparse_labels_and_preserves_input_rows():
    data = np.array([2**40, 2, 9, 2, 9], dtype=np.int64)
    groups = mp.core.AtomPartition(data[::-1])
    data[:] = 0
    assert groups.n_atoms == 5 and groups.n_classes == 3
    np.testing.assert_array_equal(groups.labels, [2, 9, 2**40])
    np.testing.assert_array_equal(groups.indices, [1, 0, 1, 0, 2])
    np.testing.assert_array_equal(groups.first_rows, [1, 0, 4])
    np.testing.assert_array_equal(groups.counts, [2, 2, 1])
    groups.indices[:] = 0
    groups.counts[:] = 0
    matrix = groups.membership_matrix()
    np.testing.assert_array_equal(
        matrix, [[0, 1, 0], [1, 0, 0], [0, 1, 0], [1, 0, 0], [0, 0, 1]]
    )
    avg = groups.averaging_matrix()
    np.testing.assert_array_equal(avg @ avg, avg)
    np.testing.assert_array_equal(avg.T, avg)
    x = np.array([1.0, -1.0, 4.0, 0.0, 3.0])
    np.testing.assert_array_equal(avg @ x, [2.5, -0.5, 2.5, -0.5, 3.0])
    np.testing.assert_array_equal(groups.means(x[::-1]), [-0.5, 3.5, 1.0])
    np.testing.assert_array_equal(groups.means(x)[groups.indices], avg @ x)


def test_atom_partition_checks_classes_and_values_before_reduction():
    empty = mp.core.AtomPartition([])
    assert empty.n_atoms == empty.n_classes == 0
    assert empty.averaging_matrix().shape == empty.membership_matrix().shape == (0, 0)
    assert empty.means(np.empty(0)).shape == (0,)
    with pytest.raises(ValueError, match="negative"):
        mp.core.AtomPartition([1, 0, -1])
    for invalid in ([True], [1.5], [[1, 2]], np.array([1.0])):
        with pytest.raises(TypeError):
            mp.core.AtomPartition(invalid)
    groups = mp.core.AtomPartition([0, 0])
    for values in ([1.0], [2.0, np.nan], [np.inf, 1.0]):
        with pytest.raises(ValueError):
            groups.means(np.asarray(values))


def test_assign_map_by_live_rows_after_deletion():
    mol = mp.io.smiles.read_smiles("[13C:9]([H])([H])[H]").to_atomistic()
    mol.del_atom(mol.atoms[1])
    view = mol.atoms[0]
    mol.coords = np.eye(3)
    bonds = mol.topology().bonds()
    mapping = mp.core.AtomMap.from_rows([2, 0, 1])
    mapping.assign(mol)
    assert view["atom_map"] == 2
    assert mp.core.AtomMap.from_molecule(mol).labels == [2, 3, 1]
    with pytest.raises(ValueError, match="length"):
        mp.core.AtomMap([1, 2]).assign(mol)
    assert mp.core.AtomMap.from_molecule(mol).rows == [2, 0, 1]
    np.testing.assert_array_equal(mol.coords, np.eye(3))
    np.testing.assert_array_equal(mol.topology().bonds(), bonds)


def test_sequential_atom_map_has_one_based_labels():
    mol = mp.io.smiles.read_smiles("C=O").to_atomistic()
    mp.core.AtomMap.identity(mol.n_atoms).assign(mol)
    assert mp.core.AtomMap.from_molecule(mol).labels == [1, 2]
    for count in (0, 2**31):
        with pytest.raises(ValueError):
            mp.core.AtomMap.identity(count)


def test_clear_atom_property_preserves_unrelated_and_required_fields():
    mol = mp.io.smiles.read_smiles("[13C:9]#[N]").to_atomistic()
    mol.clear_atom_property("atom_map")
    mol.clear_atom_property("atom_map")
    assert all("atom_map" not in a for a in mol.atoms)
    assert mol.atoms[0]["isotope"] == 13
    mol.clear_atom_property("isotope")
    assert all("isotope" not in a for a in mol.atoms)
    with pytest.raises(ValueError, match="atomic_number"):
        mol.clear_atom_property("atomic_number")
    np.testing.assert_array_equal(mol.atomic_numbers(), [6, 7])


def test_explicit_valences_use_localized_numbers_only():
    chain = mp.io.smiles.read_smiles("N#CC=O").to_atomistic()
    assert mp.perceive.perceive_explicit_valences(chain) == [3, 4, 3, 2]
    assert mp.perceive.perceive_explicit_valences(mp.Atomistic()) == []
    assert mp.perceive.perceive_explicit_valences(
        mp.io.smiles.read_smiles("[NH4+]").to_atomistic()
    ) == [0]
    chain.set_bond_class(
        chain.bonds[1], mp.core.BondOrder.Aromatic, mp.core.BondNumber.Unknown
    )
    assert mp.perceive.perceive_explicit_valences(chain) == [3, None, None, 2]
    assert mp.perceive.perceive_valence_deficits(chain)[1:3] == [None, None]
    chain.set_bond_class(
        chain.bonds[1], mp.core.BondOrder.Aromatic, mp.core.BondNumber.Double
    )
    assert mp.perceive.perceive_explicit_valences(chain) == [3, 5, 4, 2]


def test_stereo_assignment_rejects_false_methyl_centres_and_terminal_alkenes():
    for text in ("[C:1]([H:2])([Cl:3])([F:4])[H:5]", "CC(C)(F)Cl", "C=CCl"):
        mol = mp.io.smiles.read_smiles(text).to_atomistic()
        embedded, _ = mp.conformer.Conformer(seed=270).generate(mol)
        mp.perceive.assign_stereo(embedded)
        assert all("stereo" not in a for a in embedded.atoms)
        assert all("stereo" not in b for b in embedded.bonds)


def test_stereo_checks_frames_without_mutating_a_graph():
    mol = mp.io.smiles.read_smiles("F/C=C/F").to_atomistic()
    x = np.array([[-0.6, 1.1, 0], [0, 0, 0], [1.3, 0, 0], [1.9, -1.1, 0]])
    mol.coords = x
    y = x.copy()
    y[3, 1] *= -1
    mp.perceive.validate_stereo(mol, x)
    mp.perceive.validate_stereo(mol, np.stack([x, x + 2]))
    with pytest.raises(ValueError, match="frame 1"):
        mp.perceive.validate_stereo(mol, np.stack([x, y]))
    for invalid in (
        x[:2],
        x[:, :1],
        x[None, :2],
        np.empty((0, 4, 3)),
        np.full((4, 3), np.nan),
    ):
        with pytest.raises(ValueError):
            mp.perceive.validate_stereo(mol, invalid)
    np.testing.assert_array_equal(mol.coords, x)


def test_rows_and_reverse_atom_labels_are_inverse_permutations():
    perm = mp.core.AtomMap.from_rows([2, 0, 1])
    assert perm.rows == [2, 0, 1]
    assert perm.labels == [2, 3, 1]
    assert mp.core.AtomMap(perm.labels).rows == perm.rows
    for invalid in ([], [True, 0], [0, 0], [1, 2], [-1, 0]):
        with pytest.raises((ValueError, TypeError)):
            mp.core.AtomMap.from_rows(invalid)


def test_box_measures_indexed_paths_across_cell_faces():
    space = mp.Box.cube(10.0)
    x = np.array([[9.6, 1.0, 0.0], [9.6, 0.0, 0.0], [0.6, 0.0, 0.0], [0.6, 0.0, 1.0]])
    np.testing.assert_allclose(space.bond_lengths(x, [[1, 2], [2, 3]]), [1.0, 1.0])
    np.testing.assert_allclose(space.bond_angles(x, [(0, 1, 2)]), [np.pi / 2])
    np.testing.assert_allclose(space.dihedral_angles(x, [[0, 1, 2, 3]]), [np.pi / 2])
    batch = np.stack((x, x * [1.0, 1.0, -1.0]))
    rows = np.array([[3, 2, 1, 0], [0, 1, 2, 3]], dtype=np.uint64)
    np.testing.assert_allclose(
        space.dihedral_angles(batch[::-1], rows),
        np.array([[-1.0, -1.0], [1.0, 1.0]]) * np.pi / 2,
    )
    assert space.bond_angles(batch, []).shape == (2, 0)
    free = mp.Box(mp.core.Cell.undefined())
    np.testing.assert_allclose(free.bond_lengths(x, [(1, 2)]), [9.0])


def test_internal_coordinates_reject_undefined_paths():
    free = mp.Box(mp.core.Cell.undefined())
    x = np.arange(12, dtype=float).reshape(4, 3)
    with pytest.raises(ValueError, match="dihedral"):
        free.dihedral_angles(x, [(0, 1, 2, 3)])
    for ids in ([[1, 4]], [[2, 2]], [[-1, 1]], [[False, 1]], [[1, 2, 3]]):
        with pytest.raises((TypeError, ValueError, IndexError)):
            free.bond_lengths(x, ids)
    for points in (x[:, :2], x[0], np.full_like(x, np.nan)):
        with pytest.raises(ValueError):
            free.bond_angles(points, [(0, 1, 2)])
    with pytest.raises(ValueError, match="angle"):
        free.bond_angles(np.zeros_like(x), [(0, 1, 2)])


def test_topology_matrix_survives_removal_and_keeps_disconnected_pairs():
    top = mp.Topology(5)
    top.add_bonds([(3, 0), (0, 1), (1, 2)])
    dist = top.distance_matrix()
    assert dist.shape == (5, 5)
    assert dist[3].tolist() == [1, 2, 3, 0, -1]
    top.del_bonds([1])
    assert top.distance_matrix()[0].tolist() == [0, -1, -1, 1, -1]
    assert dist[0, 1] == 1
    assert mp.Topology(0).distance_matrix().shape == (0, 0)


def test_batch_pair_distances_keep_frame_order_and_allow_one_fixed_partner():
    box = mp.Box.cube(10.0)
    a = np.array(
        [[[9.0, 0.0, 0.0], [5.0, 0.0, 0.0]], [[7.0, 0.0, 0.0], [6.0, 0.0, 0.0]]]
    )
    b = np.array([[[0.0, 0.0, 0.0]], [[1.0, 0.0, 0.0]]])
    d = box.pairwise_distances(a, b)
    np.testing.assert_allclose(d, [[[1], [5]], [[4], [5]]])
    np.testing.assert_allclose(
        box.pairwise_distances(a[::-1], b[0]), [[[3], [4]], [[1], [5]]]
    )
    np.testing.assert_allclose(box.pairwise_distances(b[:1], a), [[[1, 5]], [[3, 4]]])
    with pytest.raises(ValueError, match="frames"):
        box.pairwise_distances(a, np.zeros((3, 4, 3)))
    with pytest.raises(ValueError, match="shape"):
        box.pairwise_distances(a[:, :, :2], b)


def test_covalent_ratio_bounds_keep_bonds_and_other_pairs_separate():
    box = mp.Box.cube(8.0)
    x = np.array([[0.0, 0.0, 0.0], [7.5, 0.0, 0.0], [7.5, 1.0, 0.0]])
    radii = np.array([0.5, 0.25, 0.5])
    graph = mp.Topology(3)
    graph.add_bonds([(1, 2)])
    bonds, others = box.covalent_ratio_bounds(x, graph, radii)
    np.testing.assert_allclose(bonds, [4 / 3, 4 / 3])
    np.testing.assert_allclose(others, [2 / 3, np.sqrt(1.25)])
    two = mp.Topology(2)
    assert box.covalent_ratio_bounds(x[:2], two, radii[:2])[0] is None
    two.add_bonds([(0, 1)])
    frames = np.stack((x[:2], [[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]]))
    bonds, others = box.covalent_ratio_bounds(frames[::-1], two, radii[:2])
    np.testing.assert_allclose(bonds, [2 / 3, 2.0])
    assert others is None
    for bad in (radii[:2], [1.0, 0.0, 1.0], [np.nan] * 3):
        with pytest.raises(ValueError):
            box.covalent_ratio_bounds(x, graph, bad)
    with pytest.raises(ValueError):
        box.covalent_ratio_bounds(x[:2], graph, radii)
    with pytest.raises(ValueError):
        box.covalent_ratio_bounds(np.full_like(x, np.nan), graph, radii)


def test_covalent_violations_use_map_rows_and_images():
    top = mp.Topology(3)
    top.add_bonds([(0, 1), (1, 2)])
    frames = np.zeros((2, 3, 3))
    frames[0, :, 0] = [9.5, 0.5, 1.5]
    frames[1, :, 0] = [0.0, 0.25, 9.25]
    box = mp.Box.cube(10.0)
    limits = dict(bond_ratio=(0.5, 1.5), min_contact_ratio=1.0)
    report = box.covalent_violations(frames, top, [0.5] * 3, **limits)
    assert [(v.frame, v.pair, v.kind) for v in report] == [
        (1, (0, 1), "short_bond"),
        (1, (0, 2), "short_contact"),
    ]
    np.testing.assert_allclose([v.distance for v in report], [0.25, 0.75])
    np.testing.assert_allclose([v.ratio for v in report], [0.25, 0.75])
    free = mp.Box(mp.core.Cell.undefined())
    (problem,) = free.covalent_violations(frames[0], top, np.array([0.5] * 3), **limits)
    assert problem.frame == 0 and problem.kind == "long_bond" and problem.pair == (0, 1)
    assert problem.distance == 9.0
    assert top.bonds().tolist() == [[0, 1], [1, 2]]


def test_covalent_screen_rejects_malformed_inputs():
    top = mp.Topology(2)
    top.add_bonds([(0, 1)])
    x = np.zeros((2, 3))
    space = mp.Box(mp.core.Cell.undefined())
    opts = dict(bond_ratio=(0.5, 1.5), min_contact_ratio=1.0)
    for r in [[0.5], [0.0, 1.0], [-0.5, 0.5], [np.inf, 1.0]]:
        with pytest.raises(ValueError, match="radii"):
            space.covalent_violations(x, top, r, **opts)
    for coord in [x[:1], x[:, :2], np.full_like(x, np.nan)]:
        with pytest.raises(ValueError):
            space.covalent_violations(coord, top, [0.5] * 2, **opts)
    for name, value in [
        ("bond_length", (1.0, 1.0)),
        ("bond_ratio", (1.5, 0.5)),
        ("min_contact_ratio", np.nan),
    ]:
        with pytest.raises(ValueError):
            space.covalent_violations(x, top, [0.5] * 2, **{**opts, name: value})


def test_center_points_returns_independent_frames_for_strided_coordinates():
    x = np.arange(36.0).reshape(2, 3, 6)[::-1, :, ::2]
    original = x.copy()
    y, centers = mp.op.center_points(x, np.array([3.0, 0.0, 1.0]))
    np.testing.assert_array_equal(centers, [[21.0, 23.0, 25.0], [3.0, 5.0, 7.0]])
    np.testing.assert_array_equal(y + centers[:, None, :], original)
    y[0, 1] = 0.0
    np.testing.assert_array_equal(x, original)
    points, center = mp.op.center_points(x[1])
    np.testing.assert_array_equal(center, [6.0, 8.0, 10.0])
    np.testing.assert_array_equal(points, [[-6.0] * 3, [0.0] * 3, [6.0] * 3])
    for weights in ([1.0, 1.0], [0.0] * 3, [1.0, -1.0, 2.0], [1.0, np.inf, 1.0]):
        with pytest.raises(ValueError):
            mp.op.center_points(x, np.array(weights))
    for bad in (x[:0], x[:, :0], x[:, :, :2], x[0, 0], np.array([[0.0, np.nan, 1.0]])):
        with pytest.raises(ValueError):
            mp.op.center_points(bad)
    with pytest.raises(TypeError):
        mp.op.center_points(x.astype(np.float32))


def test_radial_frames_keep_ties_linear_fallback_and_both_handednesses():
    x = np.array([[0.0, 0.0, 2.0], [0.0, 0.0, -2.0], [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])
    frames = mp.op.radial_frames(x)
    assert frames.shape == (8, 3, 3)
    np.testing.assert_array_equal(frames[0], np.eye(3))
    np.testing.assert_array_equal(frames[1], np.diag([1.0, -1.0, 1.0]))
    np.testing.assert_array_equal(frames[2], np.diag([-1.0, -1.0, 1.0]))
    line = mp.op.radial_frames(x[:2])
    np.testing.assert_array_equal(line, frames[[0, 1, 4, 5]])
    x[0, 2] += 1.0e-11
    assert len(mp.op.radial_frames(x)) == 8
    assert len(mp.op.radial_frames(x, atol=0.0, rtol=0.0)) == 4
    for bad in (x[:0], x * 0.0, x[:, 1:], np.array([[0.0, np.nan, 1.0]])):
        with pytest.raises(ValueError):
            mp.op.radial_frames(bad)
    with pytest.raises(ValueError):
        mp.op.radial_frames(x, rtol=-0.1)


def test_shell_uses_an_absolute_margin_and_actual_radii():
    grid = mp.builder.SurfaceGrid(np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]))
    centers = np.array([[0.0, 0.0, 0.0], [3.25, 0.0, 0.0]])
    points = grid.shell(centers, [2.0, 2.0])
    np.testing.assert_array_equal(points, [[-2.0, 0.0, 0.0], [5.25, 0.0, 0.0]])
    centers[1, 0] = 2.875
    points = grid.shell(centers, [1.0, 2.0], margin=0.125)
    np.testing.assert_array_equal(points[:, 0], [1.0, -1.0, 4.875, 0.875])
    for margin in (-1.0, 1.0, np.inf, np.nan):
        with pytest.raises(ValueError):
            grid.shell(centers, [1.0, 2.0], margin=margin)
    with pytest.raises(ValueError):
        grid.shell(centers, [1.0])


def test_normalize_vectors_preserves_order_in_strided_batches():
    x = np.array(
        [[[3.0, 4.0, 0.0], [0.0, 0.0, -2.0]], [[0.0, 7.0, 0.0], [0.0, -5.0, 12.0]]]
    )
    y = x.transpose(1, 0, 2)[:, ::-1, ::-1]
    units, lengths = mp.op.normalize_vectors(y)
    np.testing.assert_array_equal(lengths, [[7.0, 5.0], [13.0, 2.0]])
    np.testing.assert_array_equal(mp.op.vector_lengths(y), lengths)
    np.testing.assert_allclose(units[0, 1], [0.0, 0.8, 0.6])
    np.testing.assert_allclose(units * lengths[..., None], y)
    np.testing.assert_array_equal(mp.op.vector_lengths(np.zeros((1, 3))), [0.0])
    one, length = mp.op.normalize_vectors(np.array([0.0, 0.0, 3.0]))
    assert length.shape == () and float(length) == 3.0
    np.testing.assert_array_equal(one, [0.0, 0.0, 1.0])
    a, b = mp.op.normalize_vectors(np.empty((3, 0, 3)))
    assert a.shape == (3, 0, 3) and b.shape == (3, 0)


def test_normalize_vectors_rejects_undefined_directions_and_malformed_rows():
    for v in (
        np.zeros(()),
        np.zeros((3, 2)),
        np.array([1.0, 2.0, np.nan]),
        np.array([np.inf, 0.0, 1.0]),
    ):
        with pytest.raises(ValueError):
            mp.op.vector_lengths(v)
        with pytest.raises(ValueError):
            mp.op.normalize_vectors(v)
    for v in (np.zeros((2, 3)), np.array([[0.0, 0.0, 1.0e-6], [0.0, 1.0, 0.0]])):
        with pytest.raises(ValueError):
            mp.op.normalize_vectors(v)
    for invalid in (-1.0, np.inf, np.nan):
        with pytest.raises(ValueError):
            mp.op.normalize_vectors(np.ones(3), min_length=invalid)
    a, b = mp.op.normalize_vectors(np.array([0.0, 1.0e-7, 0.0]), min_length=1.0e-8)
    np.testing.assert_array_equal(a, [0.0, 1.0, 0.0])
    assert float(b) == 1.0e-7
    with pytest.raises(TypeError):
        mp.op.vector_lengths(np.ones((2, 3), dtype=np.float32))


def test_pyramidal_geometry_keeps_zero_area_triangles():
    bonds = np.diag([2.0, 3.0, 4.0])
    v = np.stack([bonds, bonds[[0, 1, 1]]])[::-1]
    area, center = mp.op.pyramidal_geometry(v)
    np.testing.assert_array_equal(area, [[0, 0, 0], [-1, -1, -1]])
    np.testing.assert_allclose(center, np.array([[1, 2, 0], [1, 1, 1]]) / 3.0)
    axis, mean = mp.op.pyramidal_geometry(bonds, paired=True)
    np.testing.assert_array_equal(axis, [0, 1, 1])
    np.testing.assert_array_equal(mean, [0, 0.5, 0.5])
    assert mp.op.pyramidal_geometry(v[:0])[0].shape == (0, 3)
    with pytest.raises(ValueError):
        mp.op.pyramidal_geometry(bonds, min_length=2.0)
    with pytest.raises(ValueError):
        mp.op.pyramidal_geometry(v[:, :2])
    with pytest.raises(ValueError):
        mp.op.pyramidal_projection(v)


def test_bond_frames_near_parallel_preserve_an_orthonormal_basis():
    nearly = np.array([[3.0, 5.0, 7.0], [3.00000001, 4.99999999, 7.00000002]])
    frame = mp.op.bond_frames(nearly, min_direction=1e-11)
    np.testing.assert_allclose(frame @ frame.T, np.eye(3), atol=1e-14, rtol=0)
    assert np.linalg.det(frame) == pytest.approx(1.0)
    assert frame[0] @ nearly[1] > 0


def test_bond_frames_use_the_second_reference_for_positive_x():
    bonds = np.array([[0.0, 0.0, 2.0], [3.0, 0.0, 0.0]])
    np.testing.assert_allclose(mp.op.bond_frames(bonds), np.eye(3), atol=1e-15)
    v = np.array([[-1.0, 0, 1], [4.0, 0, 4]])
    frames = mp.op.bond_frames(np.stack((v[::-1], v))[::-1], bisector=True)
    np.testing.assert_allclose(frames[0], np.eye(3), atol=1e-15)
    np.testing.assert_allclose(frames[1], np.diag([-1, -1, 1]), atol=1e-15)
    assert mp.op.bond_frames(np.empty((3, 0, 2, 3))).shape == (3, 0, 3, 3)
    for bad in (bonds[:1], 0 * bonds, bonds[[1, 1]], np.full_like(bonds, np.nan)):
        with pytest.raises(ValueError):
            mp.op.bond_frames(bad)
    with pytest.raises(ValueError):
        mp.op.bond_frames(np.stack((bonds[0], -bonds[0])), bisector=True)
    with pytest.raises(ValueError):
        mp.op.bond_frames(bonds, min_length=2.0)


def test_pyramidal_projection_with_pair_and_permutation_symmetry():
    triad = np.eye(3)
    n, h = mp.op.pyramidal_projection(triad)
    np.testing.assert_allclose(n, -np.ones(3) / np.sqrt(3.0))
    np.testing.assert_allclose(h, -1.0 / np.sqrt(3.0))
    # With the first bond distinguished, the plane contains that bond.
    paired = np.array([[2.0, 0.0, 0.0], [0.0, 3.0, 4.0], [0.0, -6.0, 8.0]])
    triads = np.stack([paired, paired[[0, 2, 1]]])
    n, h = mp.op.pyramidal_projection(triads[::-1], paired=True)
    np.testing.assert_allclose(n, [[0, 0, -1], [0, 0, 1]], atol=1e-15)
    np.testing.assert_allclose(h, [-0.8, 0.8], atol=1e-15)
    np.testing.assert_allclose(n * h[:, None], [[0, 0, 0.8]] * 2, atol=1e-15)
    flat = np.array([[1.0, 0.0, 0.0], [-1.0, 1.0, 0.0], [-1.0, -1.0, 0.0]])
    for pair in [False, True]:
        _, height = mp.op.pyramidal_projection(flat, paired=pair)
        assert height == 0.0
        for bad in [
            flat[:2],
            np.ones((3, 3)),
            np.zeros((3, 3)),
            np.full((3, 3), np.nan),
        ]:
            with pytest.raises(ValueError):
                mp.op.pyramidal_projection(bad, paired=pair)


def test_graph_columns_preserve_row_order_and_ignore_partial_charges():
    mol = mp.Atomistic()
    o = mol.add_atom(atomic_number=8, formal_charge=-1, charge=0.25)
    h = mol.add_atom(atomic_number=1, charge=-0.25)
    n = mol.add_atom(atomic_number=7, formal_charge=1)
    mol.add_bond(n, h)
    mol.add_bond(o, n)
    top = mol.topology()
    z = mol.atomic_numbers()
    np.testing.assert_array_equal(z, [8, 1, 7])
    np.testing.assert_array_equal(mol.formal_charges(), [-1, 0, 1])
    np.testing.assert_array_equal(top.neighbor_counts(), [1, 1, 2])
    np.testing.assert_array_equal(top.neighbor_counts(z == 1), [0, 0, 1])
    np.testing.assert_array_equal(top.neighbor_counts([True, True, False]), [0, 0, 2])
    with pytest.raises(ValueError):
        top.neighbor_counts([True])
    z[:] = 0
    assert mol.net_formal_charge() == 0
    mol.del_atom(o)
    assert mol.net_formal_charge() == 1
    np.testing.assert_array_equal(
        mol.atomic_numbers(), [a["atomic_number"] for a in mol.atoms]
    )
    np.testing.assert_array_equal(top.neighbor_counts(), [1, 1, 2])
