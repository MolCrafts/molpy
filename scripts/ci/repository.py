#!/usr/bin/env python3
"""Facts about the sources that no compiler checks. Run from the repository root.

- Every standalone binder manifest repeats ``[workspace.package].version`` in
  ``[package]``, and every path dependency on a molrs crate pins it, also those of
  ``[workspace.dependencies]``. A manifest
  left behind would publish nothing new, since the registries skip an existing
  version, while the release reports success.
- ``std::os::unix`` and ``std::os::windows`` stand behind a ``#[cfg]``. Without
  one the crate builds here and fails on the other platforms.
"""

from __future__ import annotations

import re
import subprocess
import sys
import tomllib
from pathlib import Path

MANIFESTS = (
    "crates/molrs-ffi/Cargo.toml",
    "molpy/Cargo.toml",
    "molwasm/Cargo.toml",
    "molc/Cargo.toml",
    "molcxx/Cargo.toml",
)
OS_USE = re.compile(r"\bstd::os::(?:unix|windows)\b")


def load(path: str) -> dict:
    with Path(path).open("rb") as handle:
        return tomllib.load(handle)


def workspace_version() -> str:
    return load("Cargo.toml")["workspace"]["package"]["version"]


def versions() -> list[str]:
    """Every manifest entry that names another version."""
    version = workspace_version()
    found: list[str] = []
    for path in MANIFESTS:
        manifest = load(path)
        own = manifest["package"].get("version")
        if own != version:
            found.append(f"{path}: [package].version is {own!r}, not {version!r}")
        for table in ("dependencies", "build-dependencies", "dev-dependencies"):
            for name, spec in manifest.get(table, {}).items():
                if not isinstance(spec, dict) or not spec.get("package", name).startswith("molcrafts-molrs"):
                    continue
                if spec.get("version") != version:
                    pin = spec.get("version")
                    found.append(f"{path}: [{table}].{name} pins {pin!r}, not {version!r}")
    for name, spec in load("Cargo.toml")["workspace"]["dependencies"].items():
        if "path" in spec and spec["version"] != version:
            found.append(f"Cargo.toml: {name} pins {spec['version']!r}, not {version!r}")
    return found


def os_uses() -> list[str]:
    """Every use of a platform module that no ``#[cfg]`` guards."""
    found: list[str] = []
    listed = subprocess.run(
        ["git", "ls-files", "*.rs"], check=True, capture_output=True, text=True, encoding="utf-8"
    )
    for path in listed.stdout.splitlines():
        lines = Path(path).read_text(encoding="utf-8").splitlines()
        for index, line in enumerate(lines):
            if not OS_USE.search(line) or line.lstrip().startswith("//"):
                continue
            near = line + (lines[index - 1] if index else "")
            if "#[cfg" not in near and "os-gated" not in near:
                found.append(f"{path}:{index + 1}: std::os without #[cfg]")
    return found


def main() -> int:
    found = versions() + os_uses()
    for line in found:
        print(line, file=sys.stderr)
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
