"""Alternate two resident workers over newline-delimited JSON on stdio.

Each worker writes {"worker": "A", "phase": "ready"} (or B), then echoes
each request (worker, phase, index, token) with a numeric "seconds" field.
Flush every line, send diagnostics to stderr and exit on stdin EOF.
The token ties each reply to a request even if both pipes become readable
together. Workers time only their workload, excluding protocol overhead.
"""

import asyncio
import json
import math
import secrets
from collections.abc import Sequence
from dataclasses import dataclass, field


@dataclass
class Transcript:
    """Validated events in execution order and actual process outcomes."""

    pids: dict[str, int] = field(default_factory=dict)
    ready: list[str] = field(default_factory=list)
    warmups: list[dict] = field(default_factory=list)
    trials: list[dict] = field(default_factory=list)
    statuses: dict[str, int | None] = field(default_factory=dict)
    minima: dict[str, float] = field(default_factory=dict)


class TimingError(Exception):
    """A failed run with the validated prefix and child exit codes."""

    def __init__(self, message: str, transcript: Transcript):
        super().__init__(message)
        self.transcript = transcript


def _unique_fields(pairs):
    record = dict(pairs)
    if len(record) != len(pairs):
        raise ValueError("duplicate JSON field")
    return record


async def alternate(
    a: Sequence[str], b: Sequence[str], *, timeout: float = 60
) -> Transcript:
    """Run A then B for warmup (0) and trials 1–3, or raise TimingError.

    The timeout in seconds applies to startup, each reply and shutdown.
    """
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be finite and positive")
    result = Transcript()
    workers = {}
    reads = {}

    async def receive():
        # Keep a read pending on *both* pipes, including the idle worker.
        done, _ = await asyncio.wait(reads, return_when=asyncio.FIRST_COMPLETED)
        task = done.pop()
        role = reads.pop(task)
        line = task.result()
        if not line.endswith(b"\n"):
            raise ValueError(f"{role}: premature EOF")
        reads[asyncio.create_task(workers[role].stdout.readline())] = role
        return role, json.loads(line.decode(), object_pairs_hook=_unique_fields)

    stage = "startup"
    try:
        async with asyncio.timeout(timeout):
            for role, argv in (("A", a), ("B", b)):
                proc = await asyncio.create_subprocess_exec(
                    *argv, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE
                )
                workers[role] = proc
                result.pids[role] = proc.pid
                reads[asyncio.create_task(proc.stdout.readline())] = role

            while len(result.ready) < len(workers):
                role, msg = await receive()
                if role in result.ready or msg != {"worker": role, "phase": "ready"}:
                    raise ValueError(f"{role}: unexpected readiness message {msg!r}")
                result.ready.append(role)

        for index in range(4):
            phase = "trial" if index else "warmup"
            events = result.trials if index else result.warmups
            for role, proc in workers.items():
                stage = f"{role} {phase} {index}"
                request = dict(worker=role, phase=phase, index=index)
                token = secrets.token_hex(16)
                line = json.dumps(dict(request, token=token)) + "\n"
                async with asyncio.timeout(timeout):
                    proc.stdin.write(line.encode())
                    await proc.stdin.drain()
                    sender, msg = await receive()
                if sender != role or not isinstance(msg, dict):
                    raise ValueError(f"unexpected reply from {sender}: {msg!r}")
                seconds = msg.pop("seconds", None)
                if (
                    msg.pop("token", None) != token
                    or type(msg.get("index")) is not int
                    or msg != request
                    or type(seconds) not in (int, float)
                    or not math.isfinite(seconds)
                    or seconds <= 0
                ):
                    raise ValueError(f"invalid reply {msg!r} with seconds={seconds!r}")
                events.append(dict(request, seconds=seconds))

        stage = "shutdown"
        for proc in workers.values():
            proc.stdin.close()
        async with asyncio.timeout(timeout):
            for task, role in reads.items():
                if await task:
                    raise ValueError(f"{role}: unexpected output after last trial")
            await asyncio.gather(*(proc.wait() for proc in workers.values()))
    except BaseException as exc:
        # Also reap children on cancellation. Normal shutdown already awaited EOF.
        for task in reads:
            task.cancel()
        await asyncio.gather(*reads, return_exceptions=True)
        for proc in workers.values():
            proc.stdin.close()
        # EOF can precede the child watcher callback. Give workers time to
        # exit on stdin EOF before kill() can poll and steal the exit status.
        # Drain buffered output concurrently so a paused pipe cannot block exit.
        drained = asyncio.gather(*(proc.communicate() for proc in workers.values()))
        try:
            await asyncio.wait([drained], timeout=min(timeout, 0.25))
            for proc in workers.values():
                if proc.returncode is None:
                    proc.kill()
            async with asyncio.timeout(timeout):
                await drained
        except TimeoutError as cleanup_error:
            raise TimingError("worker cleanup timed out", result) from cleanup_error
        if isinstance(exc, (OSError, ValueError, OverflowError, RecursionError)):
            raise TimingError(f"{stage}: {exc!r}", result) from exc
        raise
    finally:
        result.statuses = {role: proc.returncode for role, proc in workers.items()}

    if any(result.statuses.values()):
        raise TimingError(f"worker failure: {result.statuses}", result)
    result.minima = {
        role: min(e["seconds"] for e in result.trials if e["worker"] == role)
        for role in workers
    }
    return result
