"""Check the named Node test launcher without building the crate."""

import os
from pathlib import Path
import subprocess
import unittest

SCRIPT = Path(__file__).resolve().with_name("wasm-tests.sh")
CRATE = SCRIPT.parents[1] / "molwasm"


def launch(*names, child='echo "test compute::${5} ... ok"'):
    # Bash imports exported functions before executing the script.
    return subprocess.run(
        [SCRIPT, *names],
        cwd=SCRIPT.parent,
        env={**os.environ, "BASH_FUNC_wasm-pack%%": f"() {{ {child}\n}}"},
        capture_output=True,
        text=True,
        check=False,
    )


class WasmTests(unittest.TestCase):
    def test_one_invocation_per_name(self):
        names = ("first", "module::second", "third")
        result = launch(
            *names,
            child="""
            printf 'args %s\n' "$# $*"
            echo "test compute::${5} ... ok" >&2
            echo 'no tests to run!'
            """,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            result.stdout.splitlines(),
            [
                line
                for name in names
                for line in (
                    f"args 5 test --node {CRATE} -- {name}",
                    f"test compute::{name} ... ok",
                    "no tests to run!",
                )
            ],
        )

    def test_invalid_names_before_launch(self):
        for args in ((), ("first", ""), ("--locked",), ("a:b",), ("a.*",), ("1",)):
            with self.subTest(args=args):
                result = launch(*args)
                self.assertEqual(result.returncode, 2)
                self.assertEqual(result.stdout, "")

    def test_requires_one_complete_matching_pass(self):
        for output in (
            "no tests to run!",
            "test other ... ok",
            "test prefix_case ... ok",
            "test case_extra ... ok",
            "test case ... ignored",
            "test case ... FAILED",
            "test case ... ok extra",
            "test a::case ... ok\ntest b::case ... ok",
            "test a::case ... ok\ntest b::case ... ignored",
        ):
            with self.subTest(output=output):
                result = launch("case", child=f'echo "{output}"')
                self.assertEqual(result.returncode, 1)
                self.assertIn(output, result.stdout)
                self.assertIn("case", result.stderr)

    def test_child_status_survives_validation(self):
        for outcome in ("ok", "FAILED"):
            with self.subTest(outcome=outcome):
                result = launch(
                    "case", child=f'echo "test case ... {outcome}"; return 37'
                )
                self.assertEqual(result.returncode, 37)

    def test_middle_failure_stops_the_sequence(self):
        result = launch(
            "first",
            "second",
            "third",
            child='echo "test $5 ... ok"; if [[ $5 == second ]]; then return 9; fi',
        )
        self.assertEqual(result.returncode, 9)
        self.assertEqual(
            result.stdout.splitlines(), ["test first ... ok", "test second ... ok"]
        )
