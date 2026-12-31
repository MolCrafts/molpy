"""Print the cargo options that select the parts of the core a branch can break.

These are the crates under ``crates/`` that differ from the ``dev`` of the remote, with
the changes that are not committed, and every crate that uses one of them. The answer is
``--workspace`` when a file outside them can change every part, when there is no ``dev``
to compare with, and on GitHub, which checks everything. Nothing is printed when the
branch changes no part. Run from the repository root.
"""

import json
import os
import subprocess
from pathlib import Path

SHARED = ("Cargo.toml", "Cargo.lock", "rust-toolchain.toml", ".cargo/", "scripts/")


def run(*command: str) -> str:
    return subprocess.run(
        command, check=True, capture_output=True, text=True, encoding="utf-8"
    ).stdout


def changed() -> list[str] | None:
    refs = run("git", "for-each-ref", "--format=%(refname)", "refs/remotes/").split()
    for ref in ("refs/remotes/upstream/dev", "refs/remotes/origin/dev"):
        if ref in refs:
            base = run("git", "merge-base", "HEAD", ref).strip()
            new = run("git", "ls-files", "--others", "--exclude-standard")
            return (run("git", "diff", "--no-renames", "--name-only", base) + new).splitlines()
    return None


def affected(files: list[str]) -> set[str]:
    packages = json.loads(run("cargo", "metadata", "--no-deps", "--format-version=1"))["packages"]
    root = Path.cwd()
    directories = {
        Path(package["manifest_path"]).parent.relative_to(root).as_posix() + "/": package["name"]
        for package in packages
    }
    found = {name for path, name in directories.items() if any(f.startswith(path) for f in files)}
    while users := users_of(found, packages, kinds=(None, "build")) - found:
        found |= users
    # Only the tests of a crate use its dev-dependencies, so its own users see no change.
    return found | users_of(found, packages, kinds=("dev",))


def users_of(names: set[str], packages: list[dict], kinds: tuple[str | None, ...]) -> set[str]:
    return {
        package["name"]
        for package in packages
        for dependency in package["dependencies"]
        if dependency["name"] in names and dependency["kind"] in kinds
    }


def options() -> str:
    files = None if os.environ.get("CI") else changed()
    if files is None or any(f.startswith(SHARED) for f in files):
        return "--workspace"
    return " ".join(f"--package={name}" for name in sorted(affected(files)))


if __name__ == "__main__":
    print(options())
