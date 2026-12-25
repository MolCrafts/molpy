"""Analytic evidence for the resident benchmark protocol."""

import unittest
from dataclasses import replace

import numpy as np

from scripts.alternating_timing import Transcript
from scripts.benchmark_accuracy import Output, Snapshot, Workload, assess


class AccuracyTests(unittest.TestCase):
    def setUp(self):
        self.inputs = dict(vector=np.eye(3, dtype="f"), weight=np.ones(3, dtype="f"))
        self.spec = Output((4097, 2), "complex", scale_limit=2.0)
        self.work = Workload(
            "rev",
            "single",
            "directed",
            self.inputs,
            {"global": self.spec, "local": self.spec},
        )
        self.timing = Transcript(
            pids={"A": 1, "B": 2},
            ready=["B", "A"],
            statuses={"A": 0, "B": 0},
            minima={"A": 1, "B": 2},
        )
        for index in range(4):
            for role, seconds in self.timing.minima.items():
                events = self.timing.trials if index else self.timing.warmups
                events.append(
                    dict(
                        worker=role,
                        index=index,
                        phase="trial" if index else "warmup",
                        seconds=seconds,
                    )
                )
        self.a, self.b = [
            Snapshot(
                self.work.revision,
                self.work.oracle,
                self.work.configuration,
                role,
                self.timing.pids[role],
                (self.timing.minima[role],) * 4,
                {k: v.astype(dtype) for k, v in self.inputs.items()},
                {
                    k: np.full(self.spec.shape, 1 + 1j, dtype=complex_dtype)
                    for k in self.work.outputs
                },
                dict.fromkeys(self.work.outputs, self.spec.convention),
            )
            for role, dtype, complex_dtype in [("A", "d", "D"), ("B", "f", "F")]
        ]
        self.saved = []

    def compare(self, evaluate=None):
        return assess(
            self.work,
            self.timing,
            self.a,
            self.b,
            evaluate=evaluate,
            save=lambda name, part, **batch: self.saved.append((name, part, batch)),
        )

    def test_complete_and_slower(self):
        report = self.compare()
        self.assertTrue(report.parity)
        self.assertEqual(report.components, {"global": 16388, "local": 16388})
        self.timing.minima["A"] = 3
        for event in self.timing.warmups + self.timing.trials:
            if event["worker"] == "A":
                event["seconds"] = 3
        self.a = replace(self.a, seconds=(3,) * 4)
        report = self.compare()
        self.assertTrue(report.accurate)
        self.assertFalse(report.parity)

    def test_input_mismatch(self):
        for key in self.inputs:
            with self.subTest(key=key):
                self.a.inputs[key].flat[0] *= -1
                self.assertFalse(self.compare().parity)
                self.a.inputs[key].flat[0] *= -1
        self.a.inputs["weight"] = self.inputs["weight"]
        self.assertFalse(self.compare().parity)

    def test_stale_or_missing_evidence(self):
        original = self.a
        for changes in (
            dict(revision="old"),
            dict(pid=10),
            dict(seconds=(1, 1, 1, 2)),
            dict(configuration="other"),
            dict(oracle="other"),
            dict(inputs={}),
            dict(conventions={"local": "unsigned", "global": "complex"}),
        ):
            self.a = replace(original, **changes)
            self.assertFalse(self.compare().parity)
        self.a = None
        self.assertFalse(self.compare().parity)

    def test_partial_or_nonfinite(self):
        self.b.outputs["local"][-1, -1] = np.nan
        self.assertFalse(self.compare().parity)
        self.b.outputs["local"] = self.b.outputs["local"][:-1]
        self.assertFalse(self.compare().parity)
        del self.b.outputs["local"]
        self.assertFalse(self.compare().parity)

    def test_excluded_rows_must_be_exact_zero_on_both_sides(self):
        mask = np.arange(4097) == 1
        self.work.outputs["local"] = replace(self.spec, zero_rows=mask)
        for worker in self.a, self.b:
            worker.outputs["local"][mask] = 1e-20
        self.assertFalse(self.compare().parity)
        for worker in self.a, self.b:
            worker.outputs["local"][mask] = 0
        self.assertTrue(self.compare().parity)

    def test_final_component_and_missing_referee(self):
        self.a.outputs["local"][-1, -1] = 2 + 3j
        report = self.compare()
        self.assertIs(report.timing, self.timing)
        self.assertFalse(report.parity)
        self.assertEqual((report.misses, report.unresolved), (2, 2))
        self.assertEqual([part for _, part, _ in self.saved], ["real", "imag"])
        self.assertFalse(self.compare(lambda *_: None).parity)

    def test_cancellation_and_bad_adjudications(self):
        self.a.outputs["local"][-1, -1] = 1 + 1e-12j
        self.b.outputs["local"][-1, -1] = 1 + 1e-7j
        # Imaginary terms +1 and -1 cancel. Their absolute sum is two.
        report = self.compare(lambda *_: (np.array([0.0]), np.array([2.0])))
        self.assertTrue(report.parity)
        self.assertEqual(report.misses, 1)
        name, part, batch = self.saved.pop()
        self.assertEqual((name, part), ("local", "imag"))
        np.testing.assert_array_equal(batch["indices"], [[4096, 1]])
        self.assertEqual(batch["double_bound"][0], 2e-10)
        for value, scale in [(1.0, 2.0), (0.0, np.nan), (0.0, 1e30), (0.0, -1.0)]:
            self.assertFalse(
                self.compare(lambda *_: (np.array([value]), np.array([scale]))).parity
            )
        self.b.outputs["local"][-1, -1] = 1 + 1e-3j
        self.assertFalse(self.compare(lambda *_: (np.zeros(1), np.ones(1))).parity)

    def test_timing_cannot_be_inferred_from_minima(self):
        self.timing.trials.pop()
        self.assertFalse(self.compare().parity)

    def test_zero_reference_and_missing_scale_limit(self):
        self.a.outputs["local"][-1, -1] = 1e-30
        self.b.outputs["local"][-1, -1] = 0
        self.work.outputs["local"] = replace(self.spec, scale_limit=None)
        report = self.compare(lambda *_: (np.zeros(1), np.ones(1)))
        self.assertEqual(report.unresolved, 1)
        self.assertFalse(report.parity)

    def test_truncated_independent_batch(self):
        self.a.outputs["global"][-1] = 2 + 1j
        report = self.compare(lambda *_: (np.ones(1), np.ones(1)))
        self.assertEqual(report.unresolved, 2)
        self.assertFalse(report.parity)
