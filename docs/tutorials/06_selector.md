# Selector

You need every heavy atom within 5 Å of a ligand — without a page of nested
`if` statements, and without the browser viewer disagreeing with your script
about which atoms that is. How do you write that as a *query*?

**A selection is an expression over the atoms' columns.** `mp.core.Selection`
parses text such as `within 5 of (res_name LIG) and not element H` and
evaluates it to a boolean mask, one entry per atom. The parser and evaluator
live in molrs, the Rust core, and every binding calls the same code: the same
text selects the same atoms in Python and in molvis in the browser.

What a selection is **not**: a second copy of the system, or a replacement for
topology. It reads the rows of an existing table and answers yes or no for
each.

## Selecting by value

A column name followed by values selects the rows whose column holds one of
them. Column names are the frame's own — `name`, `res_name`, `res_id`,
`chain`, `mol_id`, `type`, `charge` — so there is no second vocabulary of
keywords to learn.

```python
import molpy as mp
import numpy as np

atoms = mp.Block(
    {
        "element": ["N", "C", "C", "O", "C", "Cl", "O"],
        "name": ["N", "CA", "C", "O", "C1", "CL1", "OW"],
        "res_name": ["ALA", "ALA", "ALA", "ALA", "LIG", "LIG", "HOH"],
        "res_id": np.array([1, 1, 1, 1, 1, 1, 1], dtype=np.uint64),
        "charge": np.array([-0.3, 0.1, 0.5, -0.5, 0.0, -0.2, -0.8]),
        "x": np.array([0.0, 1.5, 2.5, 2.5, 6.0, 7.7, 20.0]),
        "y": np.zeros(7),
        "z": np.zeros(7),
    }
)

backbone = mp.core.Selection("name N CA C O")
print(backbone.mask(atoms))  # [ True  True  True  True False False False]
print(backbone(atoms)["name"])  # ['N' 'CA' 'C' 'O']
```

Calling a selection on a block returns the selected rows; `mask` returns the
flags. Text values take `*` and `?` as wildcards (`name C*`); quote a value to
match it literally. Numeric columns take numbers and inclusive ranges
(`res_id 1:10 15`), and `index` is the row position — never the `id` column,
which is a label. `element` reads species from the `element` symbols, or from
`atomic_number` when a frame has only numbers, and ignores case, so `element
CL` is chlorine.

```python
print(mp.core.Selection("name C*")(atoms)["name"])  # ['CA' 'C' 'C1' 'CL1']
print(mp.core.Selection("element CL")(atoms)["name"])  # ['CL1']
print(mp.core.Selection("index 0 6")(atoms)["name"])  # ['N' 'OW']
```

## Comparisons and logic

Any column can be compared, after arithmetic if need be, and conditions
combine with `and`, `or`, `not` and parentheses; `and` binds tighter than
`or`. A bare word in a comparison is a column, so a text value there is
quoted.

```python
print(mp.core.Selection("charge < 0 and not element O")(atoms)["name"])  # ['N' 'CL1']
print(mp.core.Selection("abs(charge) >= 0.5")(atoms)["name"])  # ['C' 'O' 'OW']
print(mp.core.Selection('res_name == "LIG"')(atoms)["name"])  # ['C1' 'CL1']
```

The type of a value is checked against the column. A text value for a numeric
column, or a column the atoms do not have, raises `mp.core.SelectError` — a
`ValueError` whose `span` points at the offending part of the text — instead
of silently selecting nothing:

```python
try:
    mp.core.Selection("res_id ALA").mask(atoms)
except mp.core.SelectError as error:
    print(error.span)  # (7, 10): the text 'ALA'
```

## Selecting by neighbourhood

`within 5 of …` selects the atoms within 5 Å of any atom the inner selection
picks, the inner atoms included. In a periodic box the distance is the minimum
image. `bonded …` selects the atoms that share a bond with the inner ones,
`byres …` whole residues (by `chain`, `res_id` and insertion code) and `bymol
…` whole molecules (by `mol_id`). These read the frame, not just its atoms:

```python
frame = mp.Frame()
frame["atoms"] = atoms
frame["bonds"] = mp.Block(
    {
        "atomi": np.array([0, 1, 2, 4], dtype=np.uint64),
        "atomj": np.array([1, 2, 3, 5], dtype=np.uint64),
    }
)

pocket = mp.core.Selection("within 5 of (res_name LIG) and not res_name LIG")
print(np.flatnonzero(pocket.mask(frame)))  # [1 2 3]
print(np.flatnonzero(mp.core.Selection("bonded name CA").mask(frame)))  # [0 2]
```

`within`, `bonded`, `byres` and `bymol` bind like `not`: `within 5 of res_name
LIG and name CA` means `(within 5 of res_name LIG) and name CA`.

## Named selections

A selection can refer to a mask computed elsewhere as `$name`, passed in as
`named`. This is how a viewer's saved selections and a script's own masks
enter an expression:

```python
site = np.array([False, False, True, True, False, False, False])
polar_site = mp.core.Selection("$site and element O")
print(np.flatnonzero(polar_site.mask(frame, named={"site": site})))  # [3]
```

## Formulas

The same language computes numbers. `mp.core.Formula` evaluates an arithmetic
expression to one value per atom — for a derived column — and counts a
condition as 1 where it holds:

```python
radius = mp.core.Formula("sqrt(x^2 + y^2 + z^2)").values(frame)
print(radius)  # [ 0.   1.5  2.5  2.5  6.   7.7 20. ]
print(mp.core.Formula("element O").values(frame))  # [0. 0. 0. 1. 0. 0. 1.]
```

## Composing with regions

Where an atom is — a slab, a sphere, a shell — can also be a geometric region
(`mp.core.Cuboid`, `mp.core.Sphere`, `mp.core.HalfSpace`, …). Regions read the
`x`, `y`, `z` columns, have the same `mask(block)` and compose with `&`, `|`
and `~`; a selection composes with a region, or with an `AtomIndexSelector`,
on either side.

```python
near_origin = mp.core.Sphere([0.0, 0.0, 0.0], 3.0)
heavy_near = mp.core.Selection("not element H") & near_origin
print(heavy_near(atoms)["name"])  # ['N' 'CA' 'C' 'O']

first_two = mp.core.AtomIndexSelector([0, 1])
print((first_two | mp.core.Selection("res_name HOH"))(atoms)["name"])  # ['N' 'CA' 'OW']
```

## When to use selections

Use a selection whenever you partition atoms — for analysis, for assigning
properties, for feeding subsets into computations. The expression is the
record of what you meant: it reads like the question, it fails loudly when the
data cannot answer it, and it means the same thing wherever molrs runs.

See also: [Block and Frame](02_block_and_frame.md), [Box and Periodicity](03_box_and_periodicity.md).
