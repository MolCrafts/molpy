# Development Setup

After following this page you will have a working local environment with editable install, pre-commit hooks, and passing tests.

## Prerequisites

You need Python 3.12 or newer, Git, [uv](https://docs.astral.sh/uv/), and the
Rust toolchain ([`rustup`](https://rustup.rs/)): molpy builds
its [Rust core](rust-core.md) from source. The repository pins
the toolchain channel and components in `rust-toolchain.toml`, so no manual
component setup is required. Install CMake/CTest, Node 24 or newer, wasm-pack 0.15.0 and Binaryen 133
for the native binding/package gates; doctor checks prerequisites.


## Quick setup

The repository holds the whole molpy project: the Rust core (`crates/molrs`,
`crates/molrs-ffi`) and one directory per language binding — `molpy/`
(Python), `molwasm/`, `molc/`, `molcxx/`. The Python binding is a maturin
project: `molpy/Cargo.toml` + `molpy/src/` build the native module
`molpy._core`, and `molpy/python/molpy/` is the package.

```bash
git clone https://github.com/MolCrafts/molpy.git
cd molpy
uv tool install "molcrafts-ci @ git+https://github.com/MolCrafts/molcrafts-ci@v1"   # once per machine
uvx pre-commit install
uv --directory molpy sync --extra dev   # builds molpy in place (editable)
cd molpy && uv run --no-sync pytest     # the Python suite
```

Run `pytest`, not `python -m pytest`. The suite imports the installed wheel.
The package source is `molpy/python/molpy/`.


## Checks

`scripts/check.sh <name>` runs a check and `.github/ci.toml` says when it runs:

- **Commit**: the hooks of `.pre-commit-config.yaml` format and lint the staged files.
- **Push**: `molci push` runs the `push` checks whose files changed, for 5 minutes
  at most. A failure stops the push. A check without its tool, or without time
  left, is named and left to `master`.
- **`master`**: every check on Linux, then on macOS and Windows. A pull request
  from a fork gets the push checks on Linux.

`molci check` runs every check here, and `molci check <name>` one of them. Checks
given together, as in `scripts/check.sh python docs`, share one wheel.
`molpy/uv.lock` pins their environment. The scheme is described in
[molcrafts-ci](https://github.com/MolCrafts/molcrafts-ci/blob/dev/docs/ci.md).

## Developing across operating systems

Use the pinned Rust toolchain and Python 3.12 for the local gates. On Windows,
run the shell hooks in Git Bash with Python and uv on PATH; a WSL run proves
Linux behavior only. `master` checks all three native OSes, one abi3 wheel per OS built on Python 3.12.

Write text with `encoding="utf-8"`, use `pathlib` for Python paths, and preserve
LF endings through `.gitattributes`. Avoid filenames that differ only by case
and assumptions about `/tmp`, executable suffixes or a venv's `bin` directory.
Use `.venv/Scripts` and `.exe` on Windows. A container can align Linux tools,
but cannot validate Windows or macOS native bindings.

## Documentation preview

The doc site is built with [Zensical](https://zensical.org) (Material for MkDocs'
successor), configured by `zensical.toml` at the repository root. Install the doc
extras into molpy's environment and start a local preview server from the
repository root. The server runs from `molpy/`, so `DOCS_DIR` tells the theme
where a figure's `$file` data lives.

```bash
DOCS_DIR="$PWD/docs" uv --directory molpy run --locked --extra doc zensical serve -f ../zensical.toml
```

The site is at `http://localhost:8000`. Changes to `.md` files are reflected immediately.


## External tools

LAMMPS and AmberTools are optional programs for *using* MolPy's engines and
`mp.tool.ambertools`; packing uses molpack (`pip install molcrafts-molpack`).
None of them is part of the test suite: engines and the AmberTools programs
are tested with mocks and script literals. Doc blocks that would shell out
declare `# docs: skip — <reason>`.


## Common commands

```bash
uvx pre-commit run --all-files            # formatting and lint, Rust and Python
scripts/check.sh python types             # molpy wheel, suite and stub check
scripts/check.sh docs                     # this manual, --strict
molci check                               # every check once
cargo mrs-test                            # Rust core unit tests
cd molpy && uv run --no-sync ruff format python tests   # auto-format Python
```


## Troubleshooting

If imports fail after pulling new code, rebuild molpy in place: `uv --directory molpy sync --extra dev --reinstall-package molcrafts-molpy` (the Rust side changed). The manual builds with `scripts/check.sh docs`. If formatting checks fail, run `uv --directory molpy run --no-sync ruff format python tests` before pushing.
