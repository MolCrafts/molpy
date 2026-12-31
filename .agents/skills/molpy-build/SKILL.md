---
name: molpy-build
description: >-
  Build molpy and run or repair its checks: cargo aliases, wheels, scripts/check.sh, commit and
  push hooks, GitHub checks. Use for Cargo.toml, .cargo/, scripts/, .github/ and
  .pre-commit-config.yaml, before handing off a finished change, and when a check is red.
compatibility: >-
  Requires Rust from rust-toolchain.toml, Python 3.12+ and uv. The checks capi, cxx and wasm
  also need CMake, a C++ compiler, Node, wasm-pack 0.15.0 and Binaryen.
---

# Build and check molpy

## Build

- **Always use the `cargo mrs-*` aliases** (`mrs-build`, `mrs-check`, `mrs-clippy`, `mrs-test`,
  `mrs-doctest`, `mrs-doc`). Another spelling of the features is another fingerprint and
  compiles the whole core again.
- The core is one crate per part. Name the part: `cargo mrs-test -p molcrafts-molrs-ff`
  compiles only `ff`. Without `-p` a command covers all of them.
- Python runs in `molpy/.venv`: `uv --directory molpy run --no-sync ...`. The checks build one
  wheel, install it there and share it when their names are given together.
- To see what users get, run `python -I`, which does not see the source tree.
- Lock files are written by the tools (`cargo`, `uv lock`), never by hand.

## Checks

`.github/ci.toml` says which paths start a check, `scripts/check.sh` what it does.

| `scripts/check.sh` | What it does |
|---|---|
| `repository` | one version everywhere, no platform module without `#[cfg]`, `uv.lock` up to date |
| `rust`, `rustdoc` | clippy and unit tests of the core; its examples and documentation. Here only the parts that the branch changes and those that use them, on GitHub all |
| `python` | wheel, type check with ty, Python suite; also on macOS |
| `types` | mypy, and the stubs against the compiled module |
| `binders` | clippy of every binding, tests of `crates/molrs-ffi` |
| `cxx`, `capi`, `wasm` | tests of `molcxx` (also on macOS), of `molc` from C++, of `molwasm` in Node |
| `docs` | runs every Python block of the manual, then the strict build |
| `conformance` | the `.mrec` suite of molrec at its pinned commit |
| `wheel`, `crate` | what PyPI and crates.io would get, without publishing |

`molci check` runs all of them.

## Before you hand off a change

1. Run the checks of the surface that you touched, together: `scripts/check.sh rust python`.
2. Fix each failure at its cause and repeat only that check.
3. Name what was found, fixed and still blocks. The push hook runs the rest.

## Finding the cause of a red check

Take the first error of the log, not the last, and repeat that check alone.

| Failed | Look for |
|---|---|
| `binders`, at `layout_matches_the_snapshot` | a changed layout: skill `molpy-bindings` |
| `cxx`, at `bridge.rs` | the generated file was not committed |
| `types` | a stub that does not follow the module. The allowlist is for structure only |
| `repository` | a manifest that was left behind by a version bump |
| `docs` | a block that uses an old name, or a page without a `nav` entry |
| only macOS | a path, a file name that differs in case only, a library that Linux finds by accident |

A skip, a longer time limit or a wider tolerance is not a fix.

## Gotchas

- `cargo test <filter>` without the alias looks like the fast way and costs a full build.
- `cargo mrs-doctest` finds no crate `molrs`; `scripts/check.sh rustdoc` passes it.
- The release publishes every part. A new one needs its first version published by hand:
  `docs/developer/release-process.md`.
- A check in the push hook that is stopped by its time limit has not passed. The hook says
  which ones those are; GitHub runs them for `master`.
- A new gate must be proven: break the code, watch it fail, restore.
