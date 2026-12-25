#!/usr/bin/env bash
# Independent execution baseline for wasm-bindgen 0.2.129. Run from the repo root.
set -euo pipefail

for path in \
    compute::polymer::tests::topology_is_required_only_on_the_first_frame \
    compute::tests::every_core_compute_is_bound_under_its_name \
    compute::tests::every_class_built_from_required_arguments_holds_the_core_defaults
do
    output=$(wasm-pack test --node molwasm -- "${path##*::}" 2>&1) || {
        printf '%s\n' "$output" >&2
        exit 1
    }
    printf '%s\n' "$output"
    [[ $(grep -Fxc "test $path ... ok" <<<"$output") == 1 ]]
done
