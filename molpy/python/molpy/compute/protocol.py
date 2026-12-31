"""The two compute contracts: ``compute(...)`` and ``accumulator()``.

:class:`Compute` is a :func:`typing.runtime_checkable`
:class:`~typing.Protocol` mirroring the core ``molrs::compute::Compute``
trait: an instance is configured by its constructor and answers one call,
``compute``, whose keyword arguments are the fields of the core input (the
data). :class:`Stream` hands out a fresh accumulator. For ``Msd``, ``Rmsf``,
``Vacf``, ``Rdf``, ``ContactSurvival`` and ``EnergyDrift``, push one frame at a time and read the
result with ``finish()``. ``Unwrap`` satisfies both protocols and returns a
frame directly from each ``push``. ``isinstance`` / ``issubclass`` only check that the method is present
(PEP 544); they are not a hot-path dispatch tool.

``__call__`` and ``dump()`` are not part of either contract.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class Compute(Protocol):
    """Analysis kernel: configured at construction, one method ``compute``
    taking the data as keyword arguments."""

    def compute(self, **inputs: Any) -> Any:
        raise NotImplementedError("Compute.compute must be implemented")


@runtime_checkable
class Stream(Protocol):
    """Streaming analysis: configured at construction, one method
    ``accumulator`` handing out a fresh accumulator."""

    def accumulator(self) -> Any:
        raise NotImplementedError("Stream.accumulator must be implemented")
