#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo "Usage: scripts/wasm-tests.sh NAME [NAME ...]" >&2
    echo "Supply a test name or module::test path. Each must pass exactly once under Node." >&2
    exit 2
}

(( $# )) || usage
identifier='[a-zA-Z_][a-zA-Z0-9_]*'
for name in "$@"; do
    [[ $name =~ ^$identifier(::$identifier)*$ ]] || usage
done

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
for name in "$@"; do
    # wasm-bindgen accepts one substring filter and succeeds even on zero matches.
    wasm-pack test --node "$root/molwasm" -- "$name" 2>&1 |
        awk -v name="$name" '
            { print; fflush() }
            /^test [a-zA-Z_][a-zA-Z0-9_]*(::[a-zA-Z_][a-zA-Z0-9_]*)* \.\.\. / {
                path = "::" $2
                suffix = "::" name
                if (substr(path, length(path) - length(suffix) + 1) == suffix) {
                    records++
                    if ($0 == "test " $2 " ... ok") passed++
                }
            }
            END {
                if (records != 1 || passed != 1) {
                    printf "Expected one pass for %s, got %d passes in %d records\n",
                        name, passed, records > "/dev/stderr"
                    exit 1
                }
            }
        ' || {
            # pipefail alone would mask a child failure if validation also failed.
            status=("${PIPESTATUS[@]}")
            (( status[0] == 0 )) || exit "${status[0]}"
            exit "${status[1]}"
        }
done
