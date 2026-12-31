---
name: molpy-test
description: >-
  Decide what is a test in molpy, write it and run it, in the Rust core or in a binding. Use when
  adding, fixing or running a test in crates/molrs-* or molpy/tests, choosing reference numbers
  or adding a data file for a test.
---

# Test molpy

## Hard rules

A test checks correctness only: what code computes, writes, raises or refuses.

- **Not a test:** a scan of style, names or source text; a check that an API exists, is absent or
  has a signature; a block of the manual; a whole pipeline; "Python returns what the core
  returns"; a number taken from another program.
- **No other scientific program or library at test time** (RDKit, AmberTools, OpenMM, LAMMPS,
  GROMACS, Packmol, freud), **and no skip** because one is missing: such a test runs nowhere.
- **Input for an engine is checked as text.** Comparing it with the engine itself is a script
  outside the repository; its numbers and files are never committed.
- **Expected numbers are written by hand** or come from small committed data that was made
  offline.
- **Prove a number once, in the core.** A test of a binding checks its seam: construct, call,
  types there and back, errors, on the smallest input.
- **A test never writes into the repository,** stages files or prints.

## Where a test goes

| What | Where |
|---|---|
| the core | `#[cfg(test)]` in the same file under `crates/molrs-*/src/`; there is no `tests/` tree |
| two parts of the core together | the part that uses the other, such as a force field read from a file in `crates/molrs-io/src/io/forcefield_checks/` |
| the Python package | `molpy/tests/`, mirroring the package; no `__init__.py` |
| the native module | `molpy/tests/test_bindings/` |
| a program that is called | patch `subprocess`, check the arguments and the script |

Public API is reached as users do: `import molpy as mp`. Python fixtures are written by molpy in
`tmp_path`. A small file goes under `molpy/tests/tests-data/`, is reached through the fixture
`TEST_DATA_DIR` and needs `git add -f`. A downloaded collection is never committed.

## Steps

1. Write the test and see it fail without the change.
2. Run it alone:

   ```bash
   cargo mrs-test -p molcrafts-molrs-io -- lammps
   scripts/check.sh rustdoc
   uv --directory molpy run --no-sync pytest tests/test_engine/test_lammps.py
   ```

3. After a change in Rust, build the wheel first: `scripts/check.sh python`. Otherwise `pytest`
   tests the old one.
4. Cover normal input, the edges (empty, one element, limits), wrong input, and for a bug the
   behavior that was wrong. A format gets a round trip in the core: write, read, compare.
5. Report the command, the numbers of tests, and what was not run.

## Gotchas

- What one part's tests share with another part is behind the feature `test-fixtures`.
  Only `[dev-dependencies]` may turn it on.
- Warnings are errors in the Python suite.
- `python -m pytest` puts the source tree on the path and tests files that nobody installs.
- More advice and examples are in `docs/developer/testing.md`.
