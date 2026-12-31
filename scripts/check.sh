#!/usr/bin/env bash
# The checks of molpy. .github/ci.toml says when each one runs:
#
#     scripts/check.sh rust             # one check
#     scripts/check.sh python docs      # several; they share one molpy wheel
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
ROOT=$PWD
export UV_PYTHON=${UV_PYTHON:-3.12}
WASM_PACK_VERSION=0.15.0

WORK=$(mktemp -d "${TMPDIR:-/tmp}/molpy-check.XXXXXX")
trap 'rm -rf "$WORK"' EXIT
if command -v cygpath >/dev/null; then WORK=$(cygpath -m "$WORK"); fi

python() { uv run --no-project python "$@"; }
molpy_run() { uv --directory molpy run --no-sync "$@"; }

check_repository() {
    python scripts/ci/repository.py
    uv --directory molpy lock --check
}

# The parts of the core that this branch can break; on GitHub, all of them.
affected() {
    read -ra PARTS <<< "$(python scripts/ci/affected.py)"
    echo "parts of the core to check: ${PARTS[*]:-none}"
    [ ${#PARTS[@]} -gt 0 ]
}

check_rust() {
    affected || return 0
    cargo --locked mrs-clippy "${PARTS[@]}" -- -D warnings
    cargo --locked mrs-test "${PARTS[@]}"
}

# The examples use the public crate `molrs`, which is built from the part that they
# document. As a dependency of every part it would be compiled for every unit test too.
check_rustdoc() {
    affected || return 0
    local target=${CARGO_TARGET_DIR:-$ROOT/target}/debug part
    cargo --locked mrs-build --workspace
    for part in "${PARTS[@]}"; do
        case $part in --workspace | --package=molcrafts-molrs)
            cargo --locked mrs-doctest --package=molcrafts-molrs ;;
        esac
    done
    if [ "${PARTS[0]}" = --workspace ]; then PARTS+=(--exclude=molcrafts-molrs); fi
    for part in "${!PARTS[@]}"; do
        if [ "${PARTS[part]}" = --package=molcrafts-molrs ]; then unset "PARTS[part]"; fi
    done
    if [ ${#PARTS[@]} -gt 0 ]; then
        RUSTDOCFLAGS="--extern molrs=$target/libmolrs.rlib -L dependency=$target/deps" \
            cargo --locked mrs-doctest "${PARTS[@]}"
    fi
    RUSTDOCFLAGS="-D warnings" cargo --locked mrs-doc --workspace
}

# molpy's locked environment (molpy/uv.lock) with one wheel of the dev profile
# built from these sources. Every check of this run uses the same wheel.
WHEEL=
molpy_env() {
    uv --directory molpy sync --locked --no-install-project --extra dev "$@"
    # The real executable, including .exe.
    PYTHON=$(molpy_run python -c 'import sys; print(sys.executable, end="")')
    if [ -z "$WHEEL" ]; then
        molpy_run maturin build --locked --interpreter "$PYTHON" --out "$WORK/wheel"
        WHEEL=$(ls "$WORK"/wheel/molcrafts_molpy-*.whl)
    fi
    uv pip install -q --python "$PYTHON" --no-deps --reinstall "$WHEEL"
    uv pip check --python "$PYTHON"
}

# The suite imports the installed wheel: `pytest`, not `python -m pytest`.
check_python() {
    molpy_env
    molpy_run python -I -c \
        'import molpy, pathlib; p=pathlib.Path(molpy.__file__).resolve(); assert "site-packages" in str(p), p'
    molpy_run ty check python/molpy
    PYTHONWARNDEFAULTENCODING=1 molpy_run pytest -q -n auto
}

# The stubs are the type contract of the native module. mypy checks them, and
# stubtest compares them with the compiled module. stubtest runs from an empty
# directory, so it imports the installed wheel. stubtest-allowlist.txt holds the
# structural exemptions only.
check_types() {
    molpy_env
    molpy_run python -m mypy python/molpy/_core.pyi python/molpy/core/keys.pyi \
        python/molpy/core/schema.pyi python/molpy/core/constants.pyi
    mkdir -p "$WORK/empty"
    (cd "$WORK/empty" && MYPYPATH="$ROOT/molpy/python" "$PYTHON" -m mypy.stubtest \
        molpy._core molpy.core.keys molpy.core.schema molpy.core.constants \
        --mypy-config-file "$ROOT/molpy/pyproject.toml" \
        --allowlist "$ROOT/molpy/stubtest-allowlist.txt" --ignore-disjoint-bases)
}

# clippy of every binder. molwasm is a wasm32 crate, linted only for wasm32.
check_binders() {
    local crate
    for crate in crates/molrs-ffi molcxx molpy molc; do
        cargo clippy --locked --manifest-path "$crate/Cargo.toml" --all-targets -- -D warnings
    done
    cargo clippy --locked --manifest-path molwasm/Cargo.toml --all-targets \
        --target wasm32-unknown-unknown -- -D warnings
    cargo test --locked --manifest-path crates/molrs-ffi/Cargo.toml
}

# The build regenerates molcxx/src/bridge.rs from build.rs's schema; Atomiverse's
# CMake reads the committed copy.
check_cxx() {
    cargo test --locked --manifest-path molcxx/Cargo.toml
    git diff --exit-code -- molcxx/src/bridge.rs ||
        { echo "molcxx/src/bridge.rs differs from build.rs's schema: commit the regenerated file" >&2; return 1; }
}

# Profile and target directory are explicit, because CMake caches both.
check_capi() {
    cargo test --locked --manifest-path molc/Cargo.toml
    cmake -S molc/tests/cpp -B molc/build-test \
        -DCARGO_PROFILE=debug -DCARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$ROOT/target}"
    cmake --build molc/build-test --config Debug
    ctest --test-dir molc/build-test --build-config Debug --output-on-failure
}

# The Node suite, then the npm package as release.yml builds it.
check_wasm() {
    local have
    have=$(wasm-pack --version | awk '{print $NF}')
    [ "$have" = "$WASM_PACK_VERSION" ] ||
        { echo "wasm-pack must be $WASM_PACK_VERSION (found $have)" >&2; return 1; }
    (cd molwasm && wasm-pack test --node -- --locked)
    check_npm
}

check_npm() {
    wasm-pack build molwasm --release --target bundler --scope molcrafts --out-name molwasm -- --locked
    (cd molwasm/pkg && npm pack --dry-run)
}

# Every ```python block of the manual, then the strict build of the site, both
# with the wheel. The build runs from molpy/; the theme finds a figure's `$file`
# data under DOCS_DIR.
check_docs() {
    molpy_env --extra doc
    molpy_run python -I "$ROOT/scripts/ci/doc_blocks.py"
    DOCS_DIR="$ROOT/docs" molpy_run zensical build --clean --strict -f ../zensical.toml
}

# molrec's conformance suite through molpy.io.mrec, at the molrec commit that
# molpy/pyproject.toml pins. CONFORMANCE_OUT and TRACK are for nightly.yml.
check_conformance() {
    local commit out=${CONFORMANCE_OUT:-$WORK/conformance.json}
    commit=$(python -c 'import tomllib; print(tomllib.load(open("molpy/pyproject.toml", "rb"))["tool"]["uv"]["sources"]["molrec"]["rev"])')
    git init -q "$WORK/molrec"
    git -C "$WORK/molrec" fetch -q --depth 1 https://github.com/MolCrafts/molrec "$commit"
    git -C "$WORK/molrec" checkout -q FETCH_HEAD
    molpy_env --group ci
    mkdir -p "$(dirname "$out")"
    "$PYTHON" -I scripts/ci/conformance.py --suite "$WORK/molrec/tests" --out "$out" ${TRACK:+--track}
}

# What the release publishes, without publishing it.
check_crate() {
    local crate
    for crate in crates/molrs crates/molrs-*; do
        if [ "$crate" = crates/molrs-ffi ]; then continue; fi
        cmp LICENSE "$crate/LICENSE"
        cargo package --list --locked --allow-dirty --manifest-path "$crate/Cargo.toml" > "$WORK/contents"
        grep -x LICENSE "$WORK/contents"
    done
    cargo publish --workspace --dry-run --locked --allow-dirty
}

check_wheel() {
    molpy_env
    molpy_run maturin sdist --out "$WORK/sdist"
    python scripts/ci/package.py "$WHEEL" "$WORK"/sdist/*.tar.gz
}

# For nightly.yml: the Rust suite with coverage, into .ci-out/.
check_coverage() {
    local host llvm exe programs=()
    mkdir -p .ci-out
    host=$(rustc -vV | awk '/^host: / { print $2 }')
    llvm=$(rustc --print sysroot)/lib/rustlib/$host/bin
    export RUSTFLAGS="-C instrument-coverage" CARGO_TERM_COLOR=never
    export LLVM_PROFILE_FILE="$WORK/molrs-%p-%m.profraw"
    cargo --locked mrs-test -- --color=never | tee .ci-out/cargo-test.log
    while read -r exe; do programs+=(--object "$exe"); done \
        < <(cargo --locked mrs-test --no-run --message-format=json | python scripts/ci/cargo_test_executable.py)
    "$llvm/llvm-profdata" merge -sparse "$WORK"/*.profraw -o .ci-out/coverage.profdata
    "$llvm/llvm-cov" export -format=lcov -instr-profile=.ci-out/coverage.profdata \
        "${programs[@]}" "$ROOT/crates" > .ci-out/lcov.info
}

[ $# -gt 0 ] || { sed -n '2,5p' "$0"; declare -F | sed -n 's/^declare -f check_/  /p'; exit 2; }
for name in "$@"; do
    declare -F "check_$name" >/dev/null || { echo "no check named $name" >&2; exit 2; }
    "check_$name"
done
