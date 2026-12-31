# Core

Foundational data structures for molecular systems. All available via
`import molpy as mp`. `mp.core` is the whole data model
in one module. The data classes you handle directly are promoted to the root
as the same objects (`mp.Frame is mp.core.Frame`, `mp.Box`,
`mp.Atomistic`, …); everything
else is `mp.core.<Name>`. molpy's additions here are the column selectors and
the trajectory splitters, both in `mp.core` beside the `Block` and
`Trajectory` they act on. Perception (`SmartsPattern`, `perceive_rings`, `add_hydrogens`, …) is
`mp.perceive`.

## Quick reference

| Symbol | Summary | Preferred for | Avoid when |
|--------|---------|---------------|------------|
| `Atomistic` | Editable molecular graph (atoms + bonds) | Building, editing, reacting on chemistry | Array-backed analysis or export |
| `mp.core.AtomMap` | A one-to-one assignment of map numbers to atom rows | Ordering molecules and coordinates by atom map | Partial maps and disconnected numbering |
| `mp.core.AtomPartition` | Atom rows grouped by class label | Sharing parameters among equivalent atoms | One-to-one atom mappings |
| `Block` | Columnar table: column names → NumPy arrays | Tabular data, vectorized computation | Graph-level chemical editing |
| `Frame` | Named Blocks + `box` + dict-like `meta` | System snapshots, file I/O | Editing individual atoms |
| `Box` | Periodic simulation cell (3×3 matrix + PBC) | Wrapping, minimum-image distances | Non-periodic systems |
| `Trajectory` | Ordered in-memory sequence of Frames with `step` / `time` labels (slicing, `map`); lazy readers are `mp.io.read_*_trajectory` | Time-series analysis | Single-snapshot work |
| `CoarseGrain` | CG molecular graph (beads + CG bonds) | Coarse-grained modelling; mirrors `Atomistic` | All-atom work (use `Atomistic`) |
| `mp.ff.forcefield.ForceField` | Force field container (styles → types → potentials) | Defining parameters before execution | Direct numerical computation |
| `NodeRef` / `RelationRef` / `Refs` | Live handles onto graph nodes / relations and collections of them (an `Atom` is a node view, a `Bond` a relation view) | Code generic over node / relation kinds | Everyday atom / bond editing |
| `Cuboid` / `Sphere` / `HalfSpace` / … / `Region` | Geometric regions (`contains(points)`, `mask(block)`, `distance(points)`, `&` / `\|` / `~` into a `Region`) | Spatial selection, packing restraints | Non-geometric masks (use a `Selection` / `MaskPredicate`) |
| `UnitRegistry` / `UnitPreset` | Unit registry (with `k_B` and reduced LJ units) and named presets (`real`, `metal`, `openmm`, …) | Unit conversions and custom presets | Unit-agnostic array math |

## Canonical examples

```python
import numpy as np
import molpy as mp

# Atomistic: editable molecular graph (core APIs mutate in place)
mol = mp.Atomistic(name="water")
o = mol.add_atom(atomic_number=8, x=0.0, y=0.0, z=0.0)
h = mol.add_atom(atomic_number=1, x=0.957, y=0.0, z=0.0)
mol.add_bond(o, h)
assert mol.n_heavy_atoms == 1  # hydrogen isotopes also have atomic number one
mol.generate_topology(gen_angle=True) # writes angles on mol; returns counts added
# bulk reads: mol.atoms["x"] — one column across every atom, no per-atom views

# Block + Frame: tabular snapshot. `meta` takes a dict of Python scalars.
frame = mp.Frame(
 blocks={"atoms": {"element": ["O", "H"], "x": [0.0, 0.957]}},
 meta={"timestep": 0},
)

# Box: periodic cell
box = mp.Box(mp.core.Cell.lengths([20.0] * 3))
wrapped = box.wrap(np.array([[21.0, 0.0, 0.0]]))
d = box.distances(np.array([[0.0, 0.0, 0.0]]), np.array([[19.5, 0.0, 0.0]])) # minimum-image distance

# ForceField: parameter data
ff = mp.ff.forcefield.ForceField(name="demo", units="real")
style = ff.def_style("atom", "full")
ct = style.def_type("CT", mass=12.011) # returns the AtomType handle
cc = ff.def_style("bond", "harmonic").def_type("CT-CT", ct, ct, k=536.0, r0=1.529)
```

## Mapped coordinates

Map numbers identify atoms across files. A file can list them in any order.
`AtomMap` accepts one label per input row and requires all integers from 1 to
the atom count exactly once. Its `rows` property gives the zero-based input
rows in ascending map order. `from_rows` accepts that same permutation and
`labels` gives the inverse, with one-based map numbers.

```python
import molpy as mp
import numpy as np

water = mp.io.smiles.read_smiles("[O:2]([H:3])[H:1]").to_atomistic()
mapping = mp.core.AtomMap.from_molecule(water)
assert mapping.rows == [2, 0, 1]
assert mp.core.AtomMap.from_rows(mapping.rows).labels == [2, 3, 1]
ordered = mapping.reorder(water)
assert [atom["atom_map"] for atom in ordered.atoms] == [1, 2, 3]

# The coordinate file has a different row order from the SMILES.
rows = mp.core.AtomMap([3, 1, 2])
pos = np.array([[-0.24, 0.93, 0.0], [0.96, 0.0, 0.0], [0., 0., 0.]])
ordered.coords = rows.coordinates([1, 1, 8], pos, [1, 8, 1])
np.testing.assert_array_equal(ordered.coords, pos[[1, 2, 0]])
```

`reorder` copies the molecular graph and updates stereochemical references.
`coordinates` checks the element at every map and rejects missing rows and
nonfinite positions. Use `mp.perceive.validate_stereo` to check the resulting
geometry. Element checks alone cannot detect swaps of two atoms of the same
element.

Use `assign` to write labels onto existing rows. It checks the length
before replacing the labels. `clear_atom_property` removes an annotation
such as `atom_map` while preserving required atom identities.

```python
mp.core.AtomMap.identity(water.n_atoms).assign(water)
assert water.atoms["atom_map"].tolist() == [1, 2, 3]
water.clear_atom_property("atom_map")
mapping.assign(water)
assert water.atoms["atom_map"].tolist() == [2, 3, 1]
```

## Equivalent atoms

An `AtomPartition` takes one integer class label per atom. It orders the
distinct labels numerically and gives each atom a dense class index.
Perception determines the meaning of a class. For example, connectivity
groups both oxygens in a carboxylate even when one oxygen carries the
drawn formal charge. Chemical classes retain those different charges.

```python
import molpy as mp
import numpy as np

acid = mp.io.smiles.read_smiles("CC(=O)[O-]").to_atomistic()
sites = mp.core.AtomPartition(mp.perceive.perceive_symmetry_classes(acid))
assert sites.indices.tolist() == [0, 1, 2, 2]
assert sites.first_rows.tolist() == [0, 1, 2]
assert sites.counts.tolist() == [1, 1, 2]
localized = mp.core.AtomPartition(mp.perceive.perceive_chemical_classes(acid))
assert localized.n_classes == 4
q = np.array([0., 0.5, -0.6, -0.9])
means = sites.means(q)
np.testing.assert_allclose(means[sites.indices], [0., 0.5, -0.75, -0.75])
np.testing.assert_allclose(sites.membership_matrix() @ means, means[sites.indices])
np.testing.assert_allclose(sites.averaging_matrix() @ q, means[sites.indices])
```

The membership matrix has one column per class. The averaging matrix
has one column per atom and is useful for applying the same projection
to several feature columns. For large graphs, use `means` and
`indices` to keep memory proportional to the number of atoms.

## Atom columns and selected neighbors

Use `atomic_numbers()` and `formal_charges()` to copy the current
atom rows into NumPy arrays. A missing formal charge is zero and a
fractional formal charge raises `ValueError`. Partial charges do not
enter `net_formal_charge()`.

`neighbor_counts()` returns a count for every atom. An optional mask
selects which neighbors to count. This example counts only explicitly
drawn hydrogen atoms.

```python
import molpy as mp

mol = mp.io.smiles.read_smiles("[H][O-]").to_atomistic()
assert mol.formal_charges().tolist() == [0, -1]
assert mol.net_formal_charge() == -1
top = mol.topology()
assert top.neighbor_counts().tolist() == [1, 1]
assert top.neighbor_counts(mol.atomic_numbers() == 1).tolist() == [0, 1]
np.testing.assert_allclose(mol.covalent_radii(), [0.31, 0.66], rtol=1e-6)
```

Bond classes and localized bond numbers occupy separate columns. The
class code 4 marks aromaticity. A localized aromatic bond contributes
one or two to the drawn valence. An unlocalized bond makes the valence
of both endpoints unknown. Implicit hydrogens are excluded.

```python
ring = mp.io.smiles.read_smiles("c1ccccc1").to_atomistic()
mp.perceive.assign_aromaticity(ring, reperceive=True)
assert ring.bonds["bond_type"].tolist() == [4] * 6
assert sorted(ring.bonds["bond_number"]) == [1, 1, 1, 2, 2, 2]
assert mp.perceive.perceive_explicit_valences(ring) == [3] * 6
assert mp.perceive.perceive_valence_deficits(ring) == [1] * 6
```

## From coordinates to connectivity

For a finite molecule, `perceive_connectivity` compares separations in
ångströms with scaled sums of covalent radii. Inspect the resulting
topology before applying it. On an unbonded molecule with the same atom
count, `assign_connectivity` copies each edge as a single bond, in order.
Atom properties and coordinates stay attached to the same rows. Assign
Lewis bond orders and formal charges separately when needed.

```python
water = mp.Atomistic.from_frame(mp.Frame({
    "atoms": {"atomic_number": np.array([8, 1, 1], dtype=np.int32)}
}))
water.coords = np.array([[0., 0., 0.], [0.96, 0., 0.], [-0.24, 0.93, 0.]])
links = mp.perceive.perceive_connectivity(water, 1.25)
assert links.n_components == 1 and water.n_bonds == 0
water.assign_connectivity(links)
np.testing.assert_array_equal(water.topology().bonds(), [[0, 1], [0, 2]])
```

When a template fixes the bond count, rank candidate pairs by distance
divided by the sum of their covalent radii. Ties favor the earlier pair
in atom-row order. Check the proposed graph against the template and
inspect its bond and contact ratios before accepting the assignment.

```python
candidate = mp.perceive.perceive_connectivity_by_count(water, 2)
np.testing.assert_array_equal(candidate.bonds(), links.bonds())
free = mp.Box(mp.core.Cell.undefined())
bonded, other = free.covalent_ratio_bounds(water.coords, candidate, water.covalent_radii())
assert bonded[1] < 1.1 and other[0] > 2
```

## Distance bounds

`pair_distance_bounds` visits each distinct atom pair once. It returns
the shortest and longest minimum-image distances in each frame, using
constant working space per frame. Two atoms at identical positions
contribute a zero distance. A frame needs at least two atoms.

```python
box = mp.Box.cube(10.0)
xyz = np.array([[0., 0., 0.], [9., 0., 0.], [2., 0., 0.]])
np.testing.assert_allclose(box.pair_distance_bounds(xyz), [1., 3.])
batch = np.stack([xyz, xyz + 5.])
np.testing.assert_allclose(box.pair_distance_bounds(batch), [[1., 3.], [1., 3.]])
```

## Bond paths

A topology's `distance_matrix()` gives shortest bond counts in atom-table
order. Diagonal entries are zero and disconnected pairs have value −1. For
large systems, `pairs_block()` returns only pairs at one, two or three bonds
without allocating a square matrix. The adjacency matrix assigns a one
to each bonded pair. Optional weights use the bond order returned by
`topology.bonds()`, so an aromatic bond can carry weight 1.5.

```python
topology = mp.Topology(4)
topology.add_bonds([(0, 1), (1, 2)])
assert topology.distance_matrix()[0].tolist() == [0, 1, 2, -1]
assert topology.adjacency_matrix([1.5, 2.])[1].tolist() == [1.5, 0., 2., 0.]
```

For intramolecular nonbonded interactions, `nonbonded_pairs()` excludes
direct neighbors and atoms separated by two bonds. The pairs are sorted
by atom row, with the smaller index first. A parallel mask identifies 1–4
pairs by their shortest path, including in rings. Setting
`include_disconnected=True` adds pairs from separate components with
a false mask entry.

```python
chain = mp.Topology(5)
chain.add_bonds([(i, i + 1) for i in range(4)])
pairs, one_four = chain.nonbonded_pairs()
assert pairs.tolist() == [[0, 3], [0, 4], [1, 4]]
assert one_four.tolist() == [True, False, True]
```

When generating parameters for a bond, angle or torsion, the atoms must lie
consecutively on the same ring for the path to inherit a ring size. Atoms in
a fused system can belong to more than one ring. The per-atom query keeps
every distinct size. The path query gives the smallest ring containing that
path and includes its reverse.

```python
mol = mp.io.smiles.read_smiles("C12CC1CC2O").to_atomistic()
cycles = mp.perceive.perceive_relevant_rings(mol)
assert cycles.atom_ring_sizes()[0] == [3, 4]
paths = cycles.path_ring_sizes(4)
assert paths[0, 2] == 3 and paths[4, 0, 2, 3] == 4
assert (1, 2, 3) not in paths
```

## Internal coordinates across cell faces

For a list of paths, `bond_lengths`, `bond_angles` and `dihedral_angles`
use the minimum image for each consecutive displacement. Indices are
zero-based atom rows. A single `(N, 3)` structure gives one value per path.
A batch shaped `(frames, N, 3)` produces a `(frames, paths)` array.
Angles are measured in radians, with the vertex of a bend in the middle
and torsions in `(−π, π]`. A collinear triple has a defined bond angle but
cannot define a torsion plane.

```python
cell = mp.Box.cube(10.0)
x = np.array([[9.5, 1., 0.], [9.5, 0., 0.], [0.5, 0., 0.], [0.5, 0., 1.]])
np.testing.assert_allclose(cell.bond_lengths(x, [[1, 2]]), [1.])
np.testing.assert_allclose(cell.bond_angles(x, [[0, 1, 2]]), [np.pi / 2])
sine, cosine = cell.bond_angle_components(x, [[0, 1, 2]])
np.testing.assert_allclose(sine, [1.])
np.testing.assert_allclose(cosine, [0.], atol=1e-15)
frames = np.stack([x, x * [1., 1., -1.]])
phi = cell.dihedral_angles(frames, [[0, 1, 2, 3]])
np.testing.assert_allclose(phi[:, 0], [np.pi / 2, -np.pi / 2])
free = mp.Box(mp.core.Cell.undefined())
np.testing.assert_allclose(free.bond_lengths(x, [[1, 2]]), [9.])
# Pair a fixed reference with two frames.
assert cell.pairwise_distances(x[:2], frames[:, 2:]).shape == (2, 2, 2)
```

To check a proposed placement for overlaps, pass the combined positions to
`has_close_pair`. It stops at the first pair within the cutoff, including
equality. Distinct rows at the same position count as a pair. The boundary
conditions matter even for two points near opposite faces of a cell.

```python
points = np.array([[0., 0., 0.], [9.75, 0., 0.]])
assert cell.has_close_pair(points, 0.25)
assert not free.has_close_pair(points, 0.25)
```

When checking whether a bend can define a local frame, the sine from
`bond_angle_components` retains the small transverse displacement even
if the cosine has rounded to −1 or 1. Both arrays follow the path order.

For a collection of molecules of different sizes, concatenate the atom
and bond tables and provide the counts of atoms and bonds in each
molecule. Bond indices start again at zero in each molecule.
`bond_length_bounds` returns one row per molecule. The two columns are
the shortest and longest bond lengths in Å. Every molecule must have at
least one bond. Remove padding before passing the tables.

```python
atoms = np.array([[0., 0., 0.], [9., 0., 0.], [2., 0., 0.],
                  [4., 0., 0.], [4., 2., 0.]])
pairs = np.array([[0, 1], [1, 2], [0, 1]], dtype=np.int64)
sizes = np.array([[3, 2], [2, 1]], dtype=np.int64)
np.testing.assert_allclose(cell.bond_length_bounds(atoms, pairs, sizes),
                           [[1., 3.], [2., 2.]])
```

For a force fit, `bond_length_gradients`, `bond_angle_gradients` and
`dihedral_cosine_gradients` return both the internal coordinate and its
Cartesian derivatives. The last two axes of each derivative give the
atoms in path order and the three Cartesian components. Each image
choice stays fixed during differentiation. Multiplying by the negative
energy slope gives the local force contribution to add to each atom.

```python
length, dr = cell.bond_length_gradients(x, [[1, 2]])
np.testing.assert_allclose(dr[0], [[-1., 0., 0.], [1., 0., 0.]])
angle, da = cell.bond_angle_gradients(x, [[0, 1, 2]])
np.testing.assert_allclose(da.sum(axis=1), 0., atol=1e-14)
cosine, dc = cell.dihedral_cosine_gradients(frames, [[0, 1, 2, 3]])
np.testing.assert_allclose(cosine, np.cos(phi), atol=1e-14)
assert dc.shape == (2, 1, 4, 3)
```

The cosine derivative remains finite at cis and trans if both torsion
planes are defined. A perfectly straight bend has no unique angular
gradient. For an energy with zero slope at π, `linear_zero=True` selects
a zero derivative row there. Collapsed bends near zero are always rejected.

## Check a known covalent graph

Supply the radii and thresholds for the chemistry in your dataset.
The graph remains fixed. Each pair distance uses the minimum image
and is divided by the sum of its two radii. The ratio bounds include
their endpoints. Optional absolute bond length bounds exclude them.
A pair in different connected components counts as nonbonded.

`covalent_ratio_bounds` reports the extrema over all supplied frames,
separately for bonded and other pairs. A category with no pairs returns
`None`. For a molecule with known elements, `mol.covalent_radii()`
provides the radii in the same row order as `mol.coords`.

```python
graph = mp.Topology(3)
graph.add_bonds([(0, 1), (1, 2)])
x = np.array([[0., 0., 0.], [1., 0., 0.], [0., 0.3, 0.]])
space = mp.Box(mp.core.Cell.undefined())
bonds, other = space.covalent_ratio_bounds(x, graph, [0.5] * 3)
np.testing.assert_allclose(bonds, [1., np.sqrt(1.09)])
np.testing.assert_allclose(other, [0.3, 0.3])
issues = space.covalent_violations(
    x, graph, [0.5] * 3, bond_ratio=(0.7, 1.3),
    min_contact_ratio=1.1, bond_length=(0.4, 2.0),
)
assert [(v.frame, v.pair, v.kind) for v in issues] == [(0, (0, 2), "short_contact")]
```

## Related

- [Concepts: Atomistic](../tutorials/01_atomistic_and_topology.md)
- [Concepts: Block and Frame](../tutorials/02_block_and_frame.md)
- [Concepts: Box](../tutorials/03_box_and_periodicity.md)
- [Concepts: Force Field](../tutorials/04_force_field.md)

---

## Full API

### Atomistic

::: molpy.Atomistic

::: molpy.core.AtomMap

::: molpy.core.AtomPartition

### Box

::: molpy.Box

::: molpy.core.CovalentViolation

### Forcefield

::: molpy.ff.forcefield.ForceField

::: molpy.ff.forcefield.Style

::: molpy.ff.forcefield.ForceFieldType

::: molpy.ff.PotentialCompiler

### Frame and Block

Re-exported from the native core — `mp.Frame is molpy.core.Frame`:

::: molpy.Frame

::: molpy.Block

### Trajectory

::: molpy.Trajectory

::: molpy.core.TrajectorySplitter

::: molpy.core.SplitStrategy

::: molpy.core.FrameIntervalStrategy

::: molpy.core.TimeIntervalStrategy

::: molpy.core.CustomStrategy

### Coarse-Grain

::: molpy.CoarseGrain

### Script

::: molpy.engine.Script

### Node and relation handles

::: molpy.core.NodeRef

::: molpy.core.RelationRef

::: molpy.core.Refs

### Selector

::: molpy.core.MaskPredicate

::: molpy.core.Selection

::: molpy.core.Formula

::: molpy.core.SelectError

::: molpy.core.AtomIndexSelector

### Region

::: molpy.core.Region

::: molpy.core.Cuboid

::: molpy.core.Sphere

### Units

::: molpy.core.UnitRegistry

::: molpy.core.UnitPreset
