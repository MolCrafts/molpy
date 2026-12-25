#!/usr/bin/env bash
# GitHub's Linux runners: wasm-pack and wasm-opt, which the wasm check needs.
# apt's binaryen is too old for current rustc.
set -euo pipefail
WASM_PACK=0.15.0
BINARYEN=version_133
get() { curl -fsSL --retry 3 "$1" | sudo tar -xz -C "$2" --strip-components=1 "${@:3}"; }
get "https://github.com/rustwasm/wasm-pack/releases/download/v$WASM_PACK/wasm-pack-v$WASM_PACK-x86_64-unknown-linux-musl.tar.gz" \
    /usr/local/bin --wildcards '*/wasm-pack'
get "https://github.com/WebAssembly/binaryen/releases/download/$BINARYEN/binaryen-$BINARYEN-x86_64-linux.tar.gz" /usr/local
wasm-pack --version
wasm-opt --version
