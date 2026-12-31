---
name: molpy-source
description: >-
  Rules for molpy source code in Rust and Python: public API shape, names, data model, units,
  force-field conventions, and the steps to add a format, analysis or force-field style. Use
  before writing or reviewing code in crates/molrs* or molpy/python/molpy.
---

# molpy source conventions

For writing and for reviewing. Binding code also follows skill `molpy-bindings`.

## Hard rules

- **Core first.** A kernel, parser, writer, typifier or topology algorithm goes into
  `crates/molrs-*`. Python keeps what drives an external program, and nothing that only
  composes native calls: that is two calls at the call site, not a function.
- **No swallowed error.** No `try`/`except`, and no dropped `Result` in Rust, except at an
  external boundary (file, subprocess, network, third-party library). There the error is
  raised again or becomes a named error of the domain.
- **No invented value.** A force field declares `coulomb`, `dielectric` and `coulomb14scale`;
  leaving one out is an error, never a default. No reader invents a cutoff.
- **Coordinates are the columns `x`, `y`, `z`.** Never a packed `xyz` column or key. `type` is a
  string label, `type_id` an unsigned index. Other names come from `mp.core.keys`; a reader
  translates the spelling of its format at the boundary.
- **Parameters are committed Rust** under `crates/molrs-ff/src/ff/params/`. Nothing parses
  parameter text at run time.
- **Platform code stands behind `#[cfg]`** (check `repository`).
- **Zero findings** of clippy, ruff, ty and mypy.

## API shape

- Domain concepts are types with methods (`NeighborList.build`, `ForceField.assign_cmaps`). A
  free function is for a true free operation or the one-frame door of a format (`read_pdb`).
- Inline until the second real use. No forwarding wrapper, no helper on the `mp.*` facade.
- What `__all__` lists is public. Users and tests write `import molpy as mp` and
  `mp.<sub>.<Name>`. Import the real name, without `as _x`.
- **File I/O has one door per format and direction** on `mp.io`: `read_pdb(source)`,
  `write_pdb(sink, frame)`. Formats with several frames or a force field are classes in the
  submodule of the format (`mp.io.lammps.LammpsForcefieldWriter`). A source is an
  `os.PathLike`, `bytes` or `mp.io.Text`, never a bare `str`; a sink is an `os.PathLike` or a
  `bytearray`. No door guesses the format from a file name.
- **An analysis takes its settings in the constructor and its data in the call,** by keyword.
  Streams (`Msd`, `Vacf`, `Rdf`) use `.accumulator()`, `push(...)`, `finish()`.
- **Mutation:** methods of `Atomistic` and `Frame` change the object. Helpers in `builder`, `op`
  and `ff.typifier` return a new one and leave the caller's alone.
- External programs live under `mp.tool`, never at the top level. GAFF typing is native;
  AmberTools runs only what only it does.

## Names

- No module name starts with `_`, except `molpy._core`, and none is a container word: `data`,
  `base`, `types`, `common`, `utils`, `helpers`, `env`.
- Acronyms are written as words: `LammpsEngine`, `OpenmmXmlReader`, `Rdf`. Counts are `n_*`.
- More in `docs/developer/coding-style.md`.

## Data model

- **`Block`** maps names to typed columns of one length; the core refuses other values.
  **`Frame`** maps names to blocks, with an optional box and `meta`.
- **`MolGraph`/`Atomistic`** are arenas with typed relations; `Topology` is native adjacency.
  Python objects are live views. The data has one owner, in the core.
- `perceive` (rings, aromaticity, stereo, SMARTS) stands one layer above `core` and below
  `ff`, `io` and `conformer`. Never import upwards.
- **Angles as data are degrees:** force-field parameters (`theta0`, `phase`) and cell angles.
  Angles as arguments or results of geometry (`rotate`, a dihedral) are radians. A reader of
  a format in radians converts once, at its boundary; a kernel converts to radians once.
- Lengths are converted to Angstrom by the reader (GROMACS writes nm). No binding converts
  again.
- Potentials take flat coordinates `[x0, y0, z0, ...]`.

## Adding a feature

1. Read the page for its kind in `docs/developer/`; the index in `AGENTS.md` names it. Discuss
   a new stored node or relation kind in an issue first.
2. Write it in the core with unit tests beside the code.
3. Bind it (skill `molpy-bindings`), export it in the `__init__.py` of its package and list it
   in `__all__`.
4. Add the entry in `docs/api/` and, if users see a difference, in the guide (skill
   `molpy-docs`).

An engine can export a force-field style by what its registration says (`lammps = ...`). Add no
formatter in Python.

## Gotchas

- `Cell<f64>` is not `Sync`. Use an `AtomicU64` with `to_bits` and `from_bits`.
- A new kind of graph data must survive copy, merge, extract and the projection to a Frame.
  The compiler does not notice a missing one.
- The order of atoms in an improper and the 1-4 scaling differ between engines. Read
  `docs/developer/forcefield-ir.md` before you change either.
