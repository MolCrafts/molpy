# Notation

Chemical string notation, parsed by the native core. One SMILES family is supported —
SMILES, SMARTS, PSMILES, CGsmiles and (generative) BigSMILES share one atom grammar and one
bonding-descriptor vocabulary — and each is reached through a **type**; the reader entry
points are `read_smiles(text)`, `read_smiles_fragment(body)`, `read_psmiles(unit)`,
`read_cgsmiles(text)` and `read_bigsmiles(text)`. Every notation type lives in the module of
its Rust owner — SMILES and PSMILES in `mp.io.smiles` (`mp.io.smiles.SmilesIr`), CGsmiles in
`mp.io.cgsmiles` (`mp.io.cgsmiles.CgSmilesIr`), BigSMILES in `mp.io.bigsmiles`
(`mp.io.bigsmiles.BigSmilesIr`), SMARTS in `mp.perceive` (`mp.perceive.SmartsPattern`).

## Quick reference

| Expression | Input | Output | Use when |
|------------|-------|--------|----------|
| `mp.io.smiles.read_smiles(s).to_atomistic()` | SMILES | `Atomistic` | One graph; `.`-separated components remain disconnected |
| `mp.io.smiles.read_smiles(s)` | SMILES | `SmilesIr` | Inspect before converting |
| `mp.io.smiles.read_smiles(s).n_components` | SMILES | `int` | How many molecules the string names |
| `mp.io.smiles.read_smiles(s).components()` | dot-separated SMILES | `list[Atomistic]` | One graph per component (`[Li+].[F-]`) |
| `mp.perceive.SmartsPattern(p)` | SMARTS | `SmartsPattern` | Pattern matching / typification |

## Canonical example

```python
import molpy as mp

mol = mp.io.smiles.read_smiles("CCO").to_atomistic() # Atomistic (heavy atoms only)
mol = mp.perceive.add_hydrogens(mol) #... with hydrogens

ions = mp.io.smiles.read_smiles("[Li+].[F-]").components() # [Atomistic, Atomistic]

query = mp.perceive.SmartsPattern("[C;X4][O;H1]") # compiled query
query.find_matches(mol) # -> list[SmartsMatch]
```

A `.`-separated string names a set of molecules: `to_atomistic()` returns
them as one disconnected graph, `components()` returns one graph each, and
`n_components` says how many there are.

## Atom correspondence and symmetry

An atom map belongs to the input notation. Atom-table rows may change when
a molecule is reordered. `perceive_atom_mappings` returns target rows in
query order and ignores map numbers and positions. Both graphs need the
same representation of hydrogens.

For symmetry, an orbit contains all atoms to which a whole-graph permutation
can take a given atom. `perceive_atom_orbits` returns the first row of each
orbit for every atom. By default, each permutation must preserve tetrahedral
and double-bond stereochemistry. The two fluorine atoms below have matching
connectivity, but exchanging them would reverse the stated stereochemistry.

```python
import molpy as mp

mol = mp.io.smiles.read_smiles("F[C@H](Cl)[C@H](Cl)F").to_atomistic()
assert mp.perceive.perceive_atom_orbits(mol, stereo=False) == [0, 1, 2, 1, 2, 0]
assert mp.perceive.perceive_atom_orbits(mol) == [0, 1, 2, 3, 4, 5]
other = mp.io.smiles.read_smiles("OCC").to_atomistic()
query = mp.io.smiles.read_smiles("CCO").to_atomistic()
assert mp.perceive.perceive_atom_mappings(query, other) == [[2, 1, 0]]
```

For charge fitting, `perceive_symmetry_classes` groups atoms by
connectivity and element, including isotope labels. Formal charges and
bond orders can differ within a class, as for the two oxygens of a
carboxylate. A deuterium label distinguishes its site from an ordinary
hydrogen and can also distinguish their neighboring groups.

Selecting reference atoms for a local coordinate system requires an order
that survives atom renumbering. The first row of a class changes with the
input order. `perceive_symmetry_ranks` starts with explicit degree, element,
isotope and declared hydrogen count, then compares the ranks of neighbouring
atoms, largest first. If this leaves a ring atom tied with an equally
coordinated linker, the number of incident ring bonds can still distinguish
them. This distinction propagates to their neighbours. The final ranks
start at zero and preserve the groups of `perceive_symmetry_classes`.
A tie between two references requires a symmetric frame or another reference.

```python
import molpy as mp

forward = mp.io.smiles.read_smiles("FCCCO").to_atomistic()
reverse = mp.io.smiles.read_smiles("OCCCF").to_atomistic()
ranks = mp.perceive.perceive_symmetry_ranks(forward)
assert ranks == [1, 3, 4, 2, 0]
assert mp.perceive.perceive_symmetry_ranks(reverse) == ranks[::-1]
acetate = mp.io.smiles.read_smiles("CC(=O)[O-]").to_atomistic()
assert mp.perceive.perceive_symmetry_ranks(acetate) == [0, 2, 1, 1]
linked = mp.io.smiles.read_smiles("C1CC1CCC2CC2").to_atomistic()
assert mp.perceive.perceive_symmetry_ranks(linked) == [1, 1, 2, 0, 0, 2, 1, 1]
```

For large graphs, `perceive_chemical_classes` provides a faster partition by
colour refinement using charges and bond classes. It deliberately ignores
stereochemistry. A shared colour alone cannot certify that a permutation
exists.

## Scaffold grouping

`perceive_scaffold_signature` gives a canonical graph for grouping molecules
by their rings and the linkers between them. The first list contains the
atomic number, formal charge and aromatic flag for each canonical atom.
The second lists the sorted bond endpoints and the bond class code,
using 1, 2, 3 and 4 for single, double, triple and aromatic bonds.
Assign aromaticity before grouping. Changing which aromatic bonds carry
localized double bonds leaves the signature unchanged. Coordinates, atom
maps, stereochemistry and isotope labels do not enter the signature.

```python
import molpy as mp

def scaffold(smiles):
    mol = mp.io.smiles.read_smiles(smiles).to_atomistic()
    mp.perceive.assign_aromaticity(mol, reperceive=True)
    return mp.perceive.perceive_scaffold_signature(mol, acyclic_heavy=True)

assert scaffold("Cc1ccccc1") == scaffold("OC1=CC=CC=C1")
assert scaffold("CCO") == scaffold("OCC")
assert scaffold("CC[O-]") != scaffold("CCO")
```

An acyclic molecule has an empty ring scaffold. The optional
`acyclic_heavy` setting used above keeps its non-hydrogen graph in that
case. For a molecule containing only hydrogen it retains all drawn atoms.

## Atom and bond features

`perceive_atom_features` starts each row with one indicator per requested
element, followed by formal charge, degree, explicitly bonded hydrogen
count, aromaticity and ring membership. The next columns report membership
in each requested relevant ring size. The last three indicate sp, sp² and
sp³ hybridization. The optional degree scale multiplies both neighbor
counts. Add explicit hydrogens first when they should contribute.

In a bridged molecule, two cycles of equal length can substitute for
each other in a minimum cycle basis. The default `ring_basis="relevant"`
includes both. A model trained on a single minimum basis can use
`ring_basis="minimum"`. Keep the original graph order for that choice
because ties may depend on atom and bond order.

```python
bridge = mp.io.smiles.read_smiles("C1CC2CC1C2").to_atomistic()
all_rings = mp.perceive.perceive_atom_features(bridge, [6], ring_sizes=[5])
one_basis = mp.perceive.perceive_atom_features(
    bridge, [6], ring_sizes=[5], ring_basis="minimum"
)
assert all_rings[:, 6].sum() == 6
assert one_basis[:, 6].sum() == 5
```

`perceive_bond_features` gives six indicators per bond in the order
single, double, triple, aromatic, conjugated and in a ring. Both arrays
use the live table order, so the bond features align directly with
`mol.topology().bonds()`.

```python
water = mp.io.smiles.read_smiles("[H]O[H]").to_atomistic()
atoms = mp.perceive.perceive_atom_features(
    water, [8, 1], ring_sizes=[5, 6], degree_scale=0.25
)
assert atoms.shape == (3, 12)
assert atoms[1, :5].tolist() == [1., 0., 0., 0.5, 0.5]
bonds = mp.perceive.perceive_bond_features(water)
assert bonds.tolist() == [[1., 0., 0., 0., 0., 0.]] * 2
```

## Polymer notations

CGsmiles is parsed by `mp.io.cgsmiles.CgSmilesIr`: `templates()` gives each fragment
as an `Atomistic` whose bonding descriptors are ports (one fragment body alone:
`mp.io.smiles.read_smiles_fragment(body).to_template()`), and `to_coarsegrain()`
gives the site graph that [`mp.builder.Assembler`](builder.md) builds.

PSMILES writes one repeat unit whose two `*` are its joining sites:
`mp.io.smiles.read_psmiles("[*]CC[*]")` reads each `*` as the `$` descriptor, so it is
the fragment `read_smiles_fragment("[$]CC[$]")` gives.

BigSMILES writes a polymer as SMILES with stochastic objects `{[] …; … []}`; its generative
extension adds port weights (`[<|0.5|]`), size distributions (`|schulz_zimm(1500, 1400)|`) and
system amounts (`.|5e5|`). `mp.io.bigsmiles.read_bigsmiles(text)` reads both; `to_system()`
gives the [`mp.builder.System`](builder.md) whose samples the assembler builds, sizes counted
in heavy-atom mass. An object written without end groups (`{[][$]CC[$][]}`) ends in hydrogen.
Nested stochastic objects, objects inside branches, fragment declarations
and ladder or non-covalent descriptors are refused.

## Related

- `mp.perceive.add_hydrogens`, `assign_aromaticity`, `assign_rings`, `assign_stereo` — hydrogens, aromaticity, rings, stereo (perceive *before* you
 match: `X4` and `H1` count what is actually in the graph)
- `mp.perceive.RingSet` — ring / ring-system queries
- `mp.perceive.Reaction` — a reaction SMARTS applied to a graph in place: forms and
 breaks bonds, deletes the unmapped leaving atoms
- [Guide: Parsing Chemistry](../user-guide/01_parsing_chemistry.md)

---

## Full API

::: molpy.io.smiles.SmilesIr

::: molpy.io.cgsmiles.CgSmilesIr

::: molpy.io.bigsmiles.BigSmilesIr

::: molpy.perceive.perceive_atom_mappings

::: molpy.perceive.perceive_atom_orbits

::: molpy.perceive.SmartsPattern

::: molpy.perceive.SmartsMatch

::: molpy.io.smiles.SmilesError
