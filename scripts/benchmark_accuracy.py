"""Validate full numerical snapshots from scripts.alternating_timing.alternate.

A is the double precision candidate, B the single precision oracle. Supply
read-only arrays (np.load(path, mmap_mode="r")) captured outside the timer.
Workers report canonical inputs after any lossless promotion, and convert
outputs to the declared convention. The trusted manifest comes from the
benchmark definition, independently of either worker record.

The independent evaluator receives only output name, component and indices.
It must compute float64 values and absolute term sums from the pinned inputs,
including propagated sensitivity where applicable. Document that derivation
and the 32 float32 epsilon operation budget alongside the workload. Never
accept bounds from a worker. The sink receives indexed batches for persistence.
"""

import math
from dataclasses import dataclass, field

import numpy as np

from scripts.alternating_timing import Transcript


@dataclass(frozen=True)
class Output:
    shape: tuple[int, ...]
    convention: str
    zero_rows: np.ndarray | None = None
    # Independently justified upper bound on the cancellation scale.
    # Without one a direct miss cannot be cleared.
    scale_limit: float | None = None


@dataclass(frozen=True)
class Workload:
    revision: str
    oracle: str
    configuration: str
    inputs: dict[str, np.ndarray]
    outputs: dict[str, Output]


@dataclass(frozen=True)
class Snapshot:
    revision: str
    oracle: str
    configuration: str
    role: str
    pid: int
    seconds: tuple[float, ...]
    inputs: dict[str, np.ndarray]
    outputs: dict[str, np.ndarray]
    conventions: dict[str, str]


@dataclass
class Report:
    timing: Transcript
    components: dict[str, int] = field(default_factory=dict)
    misses: int = 0
    unresolved: int = 0
    problem: str = ""

    @property
    def accurate(self):
        return bool(self.components) and not self.problem and not self.unresolved

    @property
    def parity(self):
        return self.accurate and self.timing.minima["A"] <= self.timing.minima["B"]


def assess(
    workload: Workload,
    timing: Transcript,
    a: Snapshot | None,
    b: Snapshot | None,
    *,
    evaluate,
    save,
) -> Report:
    """Compare every component. Return raw timing even for rejected evidence.

    Pass None for evaluate when there is no independent calculation. Each
    miss then remains unresolved. save(name, part, **arrays) must retain the
    batch under this workload. Indices are zero-based in the declared shape.
    """
    report = Report(timing)

    def reject(reason):
        report.problem = reason
        return report

    if not (
        workload.revision
        and workload.oracle
        and workload.configuration
        and workload.inputs
        and workload.outputs
    ):
        return reject("incomplete manifest")
    if (
        len(set(timing.pids.values())) != 2
        or timing.statuses != {"A": 0, "B": 0}
        or sorted(timing.ready) != ["A", "B"]
        or len(timing.warmups) != 2
        or len(timing.trials) != 6
    ):
        return reject("incomplete timing")
    events = timing.warmups + timing.trials
    conventions = {name: spec.convention for name, spec in workload.outputs.items()}
    for role, record, samples in (("A", a, events[::2]), ("B", b, events[1::2])):
        if (
            record is None
            or record.role != role
            or not record.pid
            or record.pid != timing.pids.get(role)
        ):
            return reject(f"{role} missing or stale snapshot")
        if len(record.seconds) != len(samples):
            return reject(f"{role} timing mismatch")
        for i, event in enumerate(samples):
            duration = event.get("seconds")
            if (
                event.get("worker") != role
                or type(event.get("index")) is not int
                or event["index"] != i
                or event.get("phase") != ("trial" if i else "warmup")
                or type(duration) not in (float, int)
                or not math.isfinite(duration)
                or duration <= 0
                or duration != record.seconds[i]
            ):
                return reject(f"{role} timing mismatch")
        if timing.minima.get(role) != min(record.seconds[1:]):
            return reject(f"{role} minimum mismatch")
        if (
            record.revision != workload.revision
            or record.oracle != workload.oracle
            or record.configuration != workload.configuration
            or record.conventions != conventions
            or record.outputs.keys() != workload.outputs.keys()
            or record.inputs.keys() != workload.inputs.keys()
        ):
            return reject(f"{role} workload mismatch")
        for name, expected in workload.inputs.items():
            actual = record.inputs[name]
            dtype = (
                np.float64
                if role == "A" and expected.dtype == np.float32
                else expected.dtype
            )
            if (
                actual.dtype != dtype
                or expected.dtype.kind not in "iuf"
                or not expected.size
                or actual.shape != expected.shape
                or not np.isfinite(actual).all()
                or not np.array_equal(actual, expected)
                or (
                    expected.dtype.kind == "f"
                    and not np.array_equal(np.signbit(actual), np.signbit(expected))
                )
            ):
                return reject(f"{role} unequal effective input {name}")

    for name, spec in workload.outputs.items():
        candidate, oracle = a.outputs[name], b.outputs[name]
        if spec.convention not in ("real", "complex", "lm-condon-shortley"):
            return reject(f"{name} unsupported convention")
        real = spec.convention == "real"
        parts = ("real",) if real else ("real", "imag")
        if (
            not spec.shape
            or not candidate.size
            or candidate.shape != spec.shape
            or oracle.shape != spec.shape
            or candidate.dtype != (np.float64 if real else np.complex128)
            or oracle.dtype != (np.float32 if real else np.complex64)
        ):
            return reject(f"{name} invalid shape or dtype")
        mask = spec.zero_rows
        if mask is not None and (mask.dtype != bool or mask.shape != (spec.shape[0],)):
            return reject(f"{name} invalid exclusion mask")
        for start in range(0, spec.shape[0], 4096):
            block = slice(start, start + 4096)
            x, y = candidate[block], oracle[block]
            if not np.isfinite(x).all() or not np.isfinite(y).all():
                return reject(f"{name} nonfinite output")
            if mask is not None:
                excluded = mask[block]
                if x[excluded].any() or y[excluded].any():
                    return reject(f"{name} nonzero excluded row")
            for part in parts:
                left, right = getattr(x, part), getattr(y, part).astype(np.float64)
                ix = np.nonzero(abs(left - right) > 1e-5 * abs(right))
                count = len(ix[0])
                if not count:
                    continue
                report.misses += count
                indices = (ix[0] + start, *ix[1:])
                batch = dict(
                    indices=np.column_stack(indices), molpy=left[ix], oracle=right[ix]
                )
                if evaluate is not None and spec.scale_limit is not None:
                    evidence = evaluate(name, part, indices)
                    _adjudicate(batch, evidence, spec.scale_limit)
                if "failed" in batch:
                    report.unresolved += int(batch["failed"].sum())
                else:
                    report.unresolved += count
                save(name, part, **batch)
        report.components[name] = candidate.size * len(parts)
    return report


def _adjudicate(batch, evidence, limit):
    """Attach bounds only for complete, independently evaluated batches."""
    if not math.isfinite(limit) or limit < 0:
        return
    if not isinstance(evidence, tuple) or len(evidence) != 2:
        return
    value, scale = evidence
    for arr in (value, scale):
        if (
            not isinstance(arr, np.ndarray)
            or arr.shape != batch["molpy"].shape
            or arr.dtype != np.float64
            or not np.isfinite(arr).all()
        ):
            return
    magnitude = np.maximum(abs(value), scale)
    double_error = abs(batch["molpy"] - value)
    single_error = abs(batch["oracle"] - value)
    double_bound = 1e-10 * magnitude
    single_bound = 32 * float(np.finfo(np.float32).eps) * magnitude
    batch.update(
        value=value,
        scale=scale,
        double_error=double_error,
        single_error=single_error,
        double_bound=double_bound,
        single_bound=single_bound,
        failed=(double_error > double_bound)
        | (single_error > single_bound)
        | (scale < 0)
        | (magnitude > limit),
    )
