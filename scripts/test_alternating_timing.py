"""Exercise the resident timing protocol with synthetic subprocesses."""

import asyncio
import sys
import unittest

from scripts.alternating_timing import TimingError, alternate

WORKER = """
import json, os, sys, time

role, fault = sys.argv[1:]
if fault == "startup":
    sys.exit(7)
if fault == "stall startup":
    time.sleep(60)
if fault == "stdout closed":
    os.close(1)
    sys.stdin.read()
    sys.exit(7)
ready = json.dumps(dict(worker=role, phase="ready"))
print(ready, flush=True)
if fault == "unsolicited":
    print(ready, flush=True)
for n, line in enumerate(sys.stdin):
    msg = json.loads(line)
    assert msg["worker"] == role and msg["index"] == n
    assert msg["phase"] == ("trial" if n else "warmup")
    if fault == "eof":
        sys.exit()
    if fault == "stall":
        time.sleep(60)
    if fault == "malformed":
        print("{", flush=True)
        break
    values = {"A": [0.1, 5, 1, 3], "B": [0.2, 4, 6, 2]}
    if fault != "missing":
        msg["seconds"] = values[role][n]
    if fault.startswith("duration="):
        msg["seconds"] = json.loads(fault.split("=")[1])
    if fault in ("worker", "phase", "token"):
        msg[fault] = "wrong"
    if fault == "index":
        msg["index"] += 1
    if fault == "bool":
        msg["index"] = False
    reply = json.dumps(msg)
    if fault == "duplicate field":
        reply = '{"seconds":0,' + reply[1:]
    print(reply, flush=True)
    if fault == "duplicate":
        print(reply, flush=True)
if fault == "late":
    sys.exit(9)
if fault == "trailing":
    print("extra", flush=True)
if fault == "stall shutdown":
    time.sleep(60)
"""


def worker(role, fault=""):
    return [sys.executable, "-IB", "-c", WORKER, role, fault]


class AlternatingTimingTest(unittest.TestCase):
    def test_order(self):
        result = asyncio.run(alternate(worker("A"), worker("B")))
        self.assertCountEqual(result.ready, ["A", "B"])
        self.assertNotEqual(result.pids["A"], result.pids["B"])
        self.assertEqual(
            [
                (e["worker"], e["phase"], e["index"], e["seconds"])
                for e in result.warmups + result.trials
            ],
            [
                ("A", "warmup", 0, 0.1),
                ("B", "warmup", 0, 0.2),
                ("A", "trial", 1, 5),
                ("B", "trial", 1, 4),
                ("A", "trial", 2, 1),
                ("B", "trial", 2, 6),
                ("A", "trial", 3, 3),
                ("B", "trial", 3, 2),
            ],
        )
        self.assertEqual(result.statuses, {"A": 0, "B": 0})
        self.assertEqual(result.minima, {"A": 1, "B": 2})

    def test_rejected_runs_reap_both_workers(self):
        for fault in (
            "startup",
            "stdout closed",
            "unsolicited",
            "eof",
            "malformed",
            "missing",
            "worker",
            "index",
            "phase",
            "bool",
            "token",
            "duplicate",
            "duplicate field",
            "duration=true",
            'duration="1"',
            "duration=0",
            "duration=-1",
            "duration=NaN",
            "duration=Infinity",
            "trailing",
            "late",
            "stall startup",
            "stall",
            "stall shutdown",
        ):
            with self.subTest(fault=fault):
                timeout = 1 if fault.startswith("stall") else 10
                with self.assertRaises(TimingError) as caught:
                    asyncio.run(
                        alternate(worker("A"), worker("B", fault), timeout=timeout)
                    )
                result = caught.exception.transcript
                self.assertEqual(set(result.statuses), {"A", "B"})
                self.assertTrue(
                    all(isinstance(s, int) for s in result.statuses.values())
                )
                self.assertEqual(result.minima, {})
                if fault in ("startup", "stdout closed"):
                    self.assertEqual(result.statuses["B"], 7)
                if fault in ("late", "trailing", "stall shutdown"):
                    self.assertEqual(len(result.trials), 6)
                if fault == "late":
                    self.assertEqual(result.statuses, {"A": 0, "B": 9})
                if fault.startswith("stall"):
                    self.assertIsInstance(caught.exception.__cause__, TimeoutError)
