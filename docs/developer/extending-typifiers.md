# Extending Typifiers

Typifiers operate on molecular graphs. The core contract is the native base
`mp.ff.typifier.Typifier`:

```python
import molpy as mp


class MyTypifier(mp.ff.typifier.Typifier):
    def assign(self, graph: mp.Atomistic) -> mp.ff.typifier.TypeAssignment: ...
```

`typify(mol)` belongs to the base and is final: it copies `mol`, calls `assign`
on the copy, writes the returned `TypeAssignment` onto the copy and defines its types in
the output force field, `forcefield()`. The returned object is a typed
`Atomistic`; the input is never touched. A typifier must not return a `Frame`;
call `.to_frame()` after typification when a writer or potential compiler needs
columnar data.

## Required API Shape

- Implement `assign(graph) -> TypeAssignment` and, optionally, `source_forcefield()`. Defining
  `typify` on a subclass raises `TypeError` at class creation.
- `source_forcefield()` returns the force field the typifier assigns from. The output
  starts as its empty likeness — its name, declared units and special_bonds —
  so declare them there (the AmberTools typifiers declare `real` units and the
  AMBER 1-4 scaling this way).
- `assign` may write intermediate results (generated angles and dihedrals,
  perceived bond types) onto the graph it is given: `typify` always hands it a
  private copy.
- Do not add `from_forcefield(ff)`. A typifier constructor loads or builds its
  own parameter tables and keeps what it needs internally.
- `forcefield()` is the union of what `typify` assigned. Do not add a second
  way to build it.

The assignment must cover every topology class the force field supports. For OPLS-AA
that means atoms, bonds, angles, and dihedrals; for MMFF it also includes
out-of-plane impropers. If a force field has no improper table, do not
synthesize one just to satisfy a generic abstraction.

## The TypeAssignment

`TypeAssignment(nodes, links, styles=..., pairs=...)`:

- `nodes`: one mapping of `key -> annotation` per atom, positional against
  `graph.atoms`.
- `links`: relation class (`mp.Bond`, `mp.Angle`, `mp.Dihedral`, `mp.Improper`)
  to one mapping per row, positional against that relation's rows
  (`graph.bonds`, `graph.angles`, …); a term block is keyed by its block name
  (`"urey_bradleys"`, rows as `graph.terms(block)`).
- `styles`: `(category, style, params)` to declare.
- `pairs`: `(style, name, endpoints, params)` pair rows.

An annotation is a plain value (stamped, defines nothing) or a type
`(style, name, endpoints, params)`, which stamps `name` and every param and
defines the type on `endpoints` — atom-type names, empty for an atom type.
Names are opaque: endpoints are always given, never parsed out of a name.

```python
class ElementBondTypifier(mp.ff.typifier.Typifier):
    """Atom types from elements; one harmonic bond type per element pair."""

    def assign(self, graph):
        def symbol(atom):
            return mp.Element.by_number(atom["atomic_number"]).symbol

        nodes = [
            {"type": ("full", symbol(atom), (), {"mass": atom["mass"]})}
            for atom in graph.atoms
        ]
        bonds = []
        for bond in graph.bonds:
            ends = sorted(symbol(atom) for atom in bond.endpoints)
            bonds.append({"type": ("harmonic", "-".join(ends), ends, {"k": 300.0, "r0": 1.5})})
        return mp.ff.typifier.TypeAssignment(
            nodes, {mp.Bond: bonds}, styles=[("atom", "full", {}), ("bond", "harmonic", {})]
        )


typifier = ElementBondTypifier()
typed = typifier.typify(mp.io.smiles.read_smiles("CCO").to_atomistic())
assert sorted({bond["type"] for bond in typed.bonds}) == ["C-C", "C-O"]
assert {t.name for t in typifier.forcefield().get_style("bond", "harmonic").get_types()} == {"C-C", "C-O"}
```

## Matcher Boundary

The matcher is an implementation detail of a typifier, not the typifier itself.
Use the core's SMARTS matching directly:

```python
mol = mp.io.smiles.read_smiles("CCO").to_atomistic()
pattern = mp.perceive.SmartsPattern("[C:1][O:2]")
matches = pattern.find_matches(mol)
```

Each match is a `SmartsMatch`: the matched atoms (live `Atom` views) and the
mapping from atom-map labels to atoms. Matches are not graphs and not frames. Do not use a Python igraph matcher or
MolPy-side layered matcher classes; OPLS-AA and MMFF matching live in the Rust core.

## Where a Typifier Lives

Force-field typifiers that decide types by rules (OPLS-AA, MMFF94, and GAFF
through `AtdTypifier` + `GaffTypifier` / `Gaff2Typifier`) are native: they live in the Rust core and
`mp.ff.typifier` re-exports them one by one. A new
rule-based force field belongs there too.

A MolPy-side typifier is one that drives an external tool, as
`AntechamberTypifier` and `TleapTypifier` in `molpy/python/molpy/ff/ambertools.py`
do: `assign` writes the graph for the tool, runs the program (an
`mp.tool.Tool`), reads the result back and returns it as a `TypeAssignment`. The
AmberTools steps, leap script and prmtop reader they run are the private
`molpy.tool.ambertools` package, shared with `AmberPolymerBuilder`; another
AmberTools caller uses it rather than a copy. Keep the rules explicit:

- Keep atom order: the tool's row *i* is graph atom *i*, and bonded terms are
  matched by their endpoint rows — raise when the two disagree.
- Raise when the tool is missing, fails, or leaves its output unwritten, with
  the tool's stderr in the message.
- Never read an earlier run's output: delete each step's output before the
  step runs, and key the work directory by the input and every setting that
  reaches a tool.
- Name the GAFF generation `parameter_set`, required, as `AtdTypifier` does.
- Declare units and scaling in `source_forcefield()`, not by patching the output.

## Tests

New typifiers need focused tests at three levels:

- Atom coverage: expected `type` and charge on representative real molecules.
- Topology coverage: expected bond, angle, dihedral, and improper types plus
  parameter columns after `typify()`.
- Force-field coverage: `forcefield()` holds exactly the types `typify`
  assigned, with their parameters.

A typifier that shells out never runs the tool in unit tests: patch
`subprocess.run` so each call copies a committed output fixture into place, as
`tests/test_ff/test_ambertools.py` does.
