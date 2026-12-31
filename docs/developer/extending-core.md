# Extending the Data Model

MolPy's graph data model is backed directly by the Rust core. `Atomistic` and
`CoarseGrain` are native worlds; `Atom`, `Bond`, `Bead`, and the other Python
objects are live views over stable handles in those worlds.

!!! note "Discuss before you build"
    A new stored node or relation kind changes the core schema, Rust graph
    algorithms, Python bindings, frame projection, and I/O formatters. Open a
    [GitHub issue](https://github.com/MolCrafts/molpy/issues) before implementing it.

## What can be extended in Python

Nothing is subclassed: `Atomistic`, `CoarseGrain` and every view class
(`Atom`, `Bond`, `Bead`, …) are the one native class of their concept. Build
conveniences as functions or objects that take a graph and use its public API;
never a second property store, endpoint list, or handle registry.

Use a graph factory to create data:

```python
from molpy.core import Atomistic

mol = Atomistic(name="water")
oxygen = mol.add_atom(atomic_number=8, x=0.0, y=0.0, z=0.0)
hydrogen = mol.add_atom(atomic_number=1, x=0.96, y=0.0, z=0.0)
bond = mol.add_bond(oxygen, hydrogen)

assert mol.atoms[0] == oxygen
assert bond.endpoints == (oxygen, hydrogen)
```

Writes through a ref immediately update the native world. Collection properties
such as `.atoms`, `.bonds`, and `.impropers` are lazy handle collections: they
intern live views on integer access and support column-style field reads
(`atoms["x"]`) without building every view up front.

## Adding a stored graph kind

No Python hook registers a new kind. A real new kind requires, in order:

1. Define its storage and relation arity in the Rust core (`crates/molrs-core/src/core/`).
2. Teach native copy/merge/extract/topology and Frame projection about it.
3. Expose a native view class and graph factory in the binding (`molpy/src/core/`).
4. Export it from `molpy.core`: add it to the import from `molpy._core` and
   to `__all__` in `molpy/python/molpy/core/__init__.py`, and declare it in
   `molpy/python/molpy/_core.pyi`. Promote it to the root only if it is a data
   class a user handles directly.
5. Update relevant readers/writers and add Rust unit tests next to the code and binding seam tests (`molpy/tests/test_bindings/`).

If the concept is only an annotation, prefer a typed field on an existing node
or relation. For example, the assembler records which site an atom came from in
`frag_id`; it does not require a new node class.

## Checklist

- [ ] The data has one owner in the Rust core; no Python mirror or `_inner` facade.
- [ ] Handles remain stable across live views and writes update the world.
- [ ] Native copy/merge/extract and Frame round trips cover the new kind.
- [ ] PyO3 exports and type stubs are updated before Python code uses the API.
- [ ] MolPy re-exports the native type.
- [ ] The Rust and Python suites pass (`scripts/check.sh rust python types`).
