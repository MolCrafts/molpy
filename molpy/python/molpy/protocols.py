"""Borrow a single typed molecular frame or a force-field definition.

The native objects implement these protocols themselves. A library that owns
one can expose it through the corresponding hook. Each call returns the live
native object, including its type bindings and instance overrides. The hook
does not copy, infer or convert any molecular data.
"""

from typing import Protocol, runtime_checkable

from molpy.core import Frame
from molpy.ff.forcefield import ForceField

__all__ = ["ForceFieldLike", "FrameLike", "borrow_forcefield", "borrow_frame"]


@runtime_checkable
class FrameLike(Protocol):
    """One molecular configuration with its topology, cell and per-instance data."""

    def __molpy_frame__(self) -> Frame:
        """Return the native frame owned by this object."""
        ...


@runtime_checkable
class ForceFieldLike(Protocol):
    """A force field with its native styles, units, options and parameter rows."""

    def __molpy_forcefield__(self) -> ForceField:
        """Return the native force-field definition owned by this object."""
        ...


def borrow_frame(frame: FrameLike) -> Frame:
    """Resolve a frame for a Python consumer, retaining the owner's object."""
    if isinstance(frame, Frame):
        return frame
    hook = getattr(frame, "__molpy_frame__", None)
    if not callable(hook):
        raise TypeError("expected a Frame or an object implementing __molpy_frame__()")
    native = hook()
    if not isinstance(native, Frame):
        raise TypeError("__molpy_frame__() must return a MolPy Frame")
    return native


def borrow_forcefield(forcefield: ForceFieldLike) -> ForceField:
    """Resolve a force field for a Python consumer, retaining the owner's object."""
    if isinstance(forcefield, ForceField):
        return forcefield
    hook = getattr(forcefield, "__molpy_forcefield__", None)
    if not callable(hook):
        raise TypeError(
            "expected a ForceField or an object implementing __molpy_forcefield__()"
        )
    native = hook()
    if not isinstance(native, ForceField):
        raise TypeError("__molpy_forcefield__() must return a MolPy ForceField")
    return native
