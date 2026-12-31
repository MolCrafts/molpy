---
name: molpy-bindings
description: >-
  Rules and steps for the language bindings of molpy and the FFI between them: capsules, handle
  layouts and their snapshot, copies across the seam, type stubs, and the separate Cargo
  workspaces. Use for files in crates/molrs-ffi, molpy/src, molwasm, molc or molcxx, and when
  the layout of Frame, Block, a column or a handle changes.
---

# molpy bindings and FFI

## Hard rules

- **A binding binds.** It converts types and errors and calls the core. No algorithm, no second
  copy of the data, no conversion of units.
- **Never hand out a view into storage that the core may reallocate.** A column crosses as a
  copy, or over a reference-counted column array that the numpy base keeps alive (`Block`),
  never as a raw pointer into a `Vec`.
- **Capsule names are defined once,** in `crates/molrs-ffi/src/abi.rs`. They end with a
  fingerprint of the compiler and of the layouts that a consumer reaches or drops, so two
  builds that may disagree refuse each other's capsules.
- **No ABI version,** wire version or handshake. The fingerprint does that work.
- **The native Python module is `molpy._core`.** Its stub `molpy/python/molpy/_core.pyi` changes
  with it; the check `types` compares the two.
- **The schema of `molcxx` is in its `build.rs`.** The build writes `molcxx/src/bridge.rs`; commit
  the new file, because the CMake of Atomiverse reads it.
- **Linking is static.** `molc` is also a cdylib, and cbindgen writes its header.

## Workspaces

`crates/molrs-ffi`, `molpy`, `molwasm`, `molc` and `molcxx` are workspaces of their own. Address
them by manifest, never with `-p`. They share `target/`.

```bash
cargo test --locked --manifest-path crates/molrs-ffi/Cargo.toml
```

## Changing a layout

Any change of the size or alignment of a type in `SNAPSHOT` (`crates/molrs-ffi/src/abi.rs`,
test module) is a layout change: `Frame`, `Block`, columns, meta values, the box, a force field
or a handle.

1. Run the command above. The test `abi::tests::layout_matches_the_snapshot` fails and prints
   the new layout.
2. Put the printed values into `SNAPSHOT` in the same change.
3. Build every consumer against it: `scripts/check.sh binders cxx capi python`.
4. Say in the commit that consumers must be built again. Atomiverse builds the bridge and the
   Python package from one checkout.

## Adding a function or class

1. Bind it in the module that mirrors the core. Release the GIL around long work.
2. Map every error of the core to a named exception that carries the value and the limit.
3. Python: add the stub, the import from `molpy._core` and the entry in `__all__`.
4. Test the seam only: construct, call, types there and back, errors (skill `molpy-test`).

## Gotchas

- `molwasm` compiles only for `wasm32-unknown-unknown`; on the host clippy tells nothing.
- `molc` and `molcxx` must not link the feature `stream`: it brings a network stack into a C
  archive.
- After a change in Rust the installed wheel is old. Run `scripts/check.sh python`, or
  `uv --directory molpy sync --extra dev --reinstall-package molcrafts-molpy`.
