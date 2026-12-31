# molpy Instructions for AI Coding Agents

This file is the compact core that every agent reads first. The rules and steps for one
kind of work are in the skills under `.agents/skills/`, the explanations in
`docs/developer/`. The [index](#task-specific-guides) at the end says what to read:
read the matching skill BEFORE changing files in its area.

Each rule stands in one place. Run commands from the repository root.

## What This Is

molpy is one project shaped like numpy: a Rust core and one binding per language, all of
equal standing. It supplies the Frame, file I/O, force fields, topology, typing and
analysis. Atomiverse and other programs build on it; molpy never imports them.

| Path | What | Published as |
|---|---|---|
| `crates/molrs-*/` | the Rust core, one crate per part: `core`, `perceive`, `compute`, `ff`, `optimize`, `builder`, `stream`, `io`, `conformer`, `md` | crates.io |
| `crates/molrs/` | the crate that users name, `molcrafts-molrs` (library `molrs`): re-exports the parts | crates.io |
| `crates/molrs-ffi/` | the ABI layer: handles and capsules, the only ABI contract | |
| `molpy/` | Python: the pyo3 crate `molpy/src/` builds `molpy._core`; package in `molpy/python/molpy/`, tests in `molpy/tests/` | PyPI `molcrafts-molpy` |
| `molwasm/` | WebAssembly | npm `@molcrafts/molwasm` |
| `molc/` | C API, header `molc.h`, names `molc_*`, `Molc*`, `MOLC_*` | GitHub Release |
| `molcxx/` | CXX bridge for the C++ of Atomiverse (`FrameView`, zero-copy) | |
| `docs/`, `zensical.toml` | the manual | |
| `scripts/check.sh`, `.github/ci.toml` | every check, and when it runs | |

There is no Python package `molrs`. Python imports `molpy`.

## Build and Test

```bash
cargo mrs-test -p molcrafts-molrs-ff                 # unit tests of one part of the core
cargo mrs-test -p molcrafts-molrs-ff -- potential    # some of them
scripts/check.sh rust                  # clippy and tests of the parts that the branch can break
scripts/check.sh python                # build the wheel, install it, run the Python suite
uv --directory molpy run --no-sync pytest tests/test_io    # a part of it, after `python`
scripts/check.sh docs                  # run and build the manual
```

- Use the `cargo mrs-*` aliases of `.cargo/config.toml`. Another feature list compiles the
  whole core again.
- A part of the core uses only the parts that its `Cargo.toml` names, and no two use each
  other. `docs/developer/rust-core.md` has the order.
- Run `pytest`, never `python -m pytest`: the suite must import the installed wheel.
- While you work, run only the tests that your change can affect. The push runs the rest.
- Never skip a test, weaken an assertion or add a special case to make a check pass. Either
  the logic is wrong or the test is; fix that one.

## Continuous Integration

Install the hooks once per clone:

```bash
uv tool install "molcrafts-ci @ git+https://github.com/MolCrafts/molcrafts-ci@v1"    # provides molci
uvx pre-commit install
```

| When | What runs |
|---|---|
| commit | formatters and linters on the staged files (`.pre-commit-config.yaml`) |
| push | `molci push`: every check of `.github/ci.toml` that the push can break |
| pull request into `master`, push to `master` | all of them on GitHub; on `master` also macOS |

- Never bypass a hook with `--no-verify`. If a hook fails or changes a file, the commit was
  not made: fix, stage and commit again.
- What passed is not repeated. Do not run the push checks by hand before a push.
- When the push hook says that `master` is red, fix that first.
- `scripts/check.sh <name>` repeats one check. What each covers and how to read a failure:
  skill `molpy-build`.

## General Conventions

- **The logic lives in the core.** A binding binds it and never implements it again. This
  holds for force fields, topology, typing, I/O and analysis.
- **Small public API.** Construct, configure, do one thing, read the result. No
  `run_everything`, no `make_*` or `create_*` beside a constructor, no context object.
- **No silent fallback.** Unsupported input or a missing value is an error that names it.
- **No backward compatibility before 1.0:** no aliases, shims or migration notes. A rename
  changes every caller in the same change.
- **Units.** Lengths in a `Frame` are always Angstrom. State the unit of every physical
  argument and result.
- **Precision.** `F = f64`, `I = i32`, `Idx = u64` for every identity column. No switch.
- **Portable repository.** No host name, internal address, mirror or proxy of a site. Notes
  for one machine or person go into an untracked file, never into these guides.
- **No leftovers.** No commented-out code, debugging output, logs or downloaded data.
- **Text** is for scientists who may be new to programming or to chemistry: plain words,
  short sentences, no promises about the future. These guides are 7-bit ASCII.

## Development Workflow

- Branch from `dev`; pull requests go into `dev`. `master` is the released state. Delete a
  feature branch after its merge.
- Commit subjects start with `feat:`, `fix:`, `refactor:`, `docs:`, `test:`, `build:` or `ci:`;
  `!` marks a breaking change.
- Never rewrite history that has been pushed: no force-push, no amend or rebase of a
  published branch. Merge instead.
- Commit, push, tag or publish only when asked, and only to the remote and branch that were
  named. These guides do not authorize it.
- **No silent debt.** Fix a bug, failing test or broken invariant in what you touch or depend
  on if it is local; otherwise stop and report `path:line`. "It was there before" is no
  reason to leave it. Say in the summary what was found, fixed and still blocks.
- **A bug is rarely alone.** After finding the cause, check the sibling formats, styles and
  bindings for the same code shape, and fix them together.
- A finding of a tool or of another agent is a lead, not a fact: reproduce it first.

## Task-Specific Guides

| Working on | Read |
|---|---|
| `crates/molrs*/`, `molpy/python/molpy/`; public API, names, adding a feature | skill `molpy-source` |
| `crates/molrs-ffi/`, `molpy/src/`, `molwasm/`, `molc/`, `molcxx/`, type stubs, capsules | skill `molpy-bindings`, after `molpy-source` |
| Cargo manifests, `scripts/`, `.github/`, hooks, a red check | skill `molpy-build` |
| unit tests in Rust, `molpy/tests/` | skill `molpy-test` |
| `docs/`, `zensical.toml`, docstrings, rustdoc | skill `molpy-docs` |
| version, tag, crates.io, npm, PyPI | skill `molpy-release` |
| how the parts fit together | `docs/developer/architecture-overview.md`, `docs/developer/rust-core.md` |
| a new stored node or relation kind | `docs/developer/extending-core.md` |
| a new analysis | `docs/developer/extending-compute.md` |
| a new file format | `docs/developer/extending-io.md` |
| a new force-field style or category | `docs/developer/extending-forcefield.md` |
| force-field parameters, conversions, engine export | `docs/developer/forcefield-ir.md`, `docs/developer/extending-forcefield-ir.md` |
| a new typifier | `docs/developer/extending-typifiers.md` |
| minimum image and boxes | `docs/developer/mic-matrix.md` |

## Changing These Guides

Skills follow the [Agent Skills specification](https://agentskills.io/specification). Keep
this file a core: a rule that matters in one area only belongs in the skill of that area,
an explanation in `docs/developer/`. Write a rule as an instruction with its reason or the
check that enforces it, and leave out what an agent does right without it. Name files of
the repository from its root in backticks; link only files inside the same skill.

## Trust These Instructions

They are checked against the code. Search further only when a command fails or a guide
contradicts what you see; then fix the guide in the same change.
