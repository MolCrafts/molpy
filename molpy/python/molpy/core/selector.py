"""Selectors: boolean row masks over atoms.

A :class:`Selection` picks atoms by an expression in the molrs selection
language (``"res_name LIG"``, ``"within 5 of (res_name LIG) and not element
H"``), parsed and evaluated in molrs, so the same text selects the same atoms
in Python and in the browser. :class:`AtomIndexSelector` picks rows by their
position. Every native region (``mp.core.Cuboid``, ``mp.core.Sphere``, …) has
the same ``mask(block)`` surface, and a selector composes with one through
``&`` / ``|`` on either side.
"""

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Protocol

import numpy as np
from molpy import _core

if TYPE_CHECKING:
    from molpy.core import Block, Frame

__all__ = [
    "AtomIndexSelector",
    "MaskPredicate",
    "Selection",
]


class _Masks(Protocol):
    """Anything with a row mask over a block: a selector or a molrs region."""

    def mask(self, block: "Block") -> np.ndarray: ...


class MaskPredicate(ABC):
    """Boolean mask producer combinable with ``&``, ``|``, ``~``.

    The other operand of ``&`` / ``|`` may be another selector or a molrs
    region (``mp.core.Sphere``, …): anything with ``mask(block)``.
    """

    @abstractmethod
    def mask(self, block: "Block") -> np.ndarray: ...

    def __call__(self, block: "Block") -> "Block":
        return block[self.mask(block)]

    def __and__(self, other: _Masks) -> "MaskPredicate":
        return _And(self, other)

    def __or__(self, other: _Masks) -> "MaskPredicate":
        return _Or(self, other)

    def __invert__(self) -> "MaskPredicate":
        return _Not(self)

    def __rand__(self, other: _Masks) -> "MaskPredicate":
        return _And(other, self)

    def __ror__(self, other: _Masks) -> "MaskPredicate":
        return _Or(other, self)


class Selection(MaskPredicate):
    """Select atoms by an expression in the molrs selection language.

    Column names are the frame's own (``name``, ``res_name``, ``res_id``,
    ``chain``, ``mol_id``, ``charge``, ``x`` …):

    - ``name CA CB``, ``res_name ALA GLY``: one of the listed values; ``*`` /
      ``?`` are wildcards in a text value (``name C*``), quote to match
      literally;
    - ``res_id 1:10 15``: numbers, ``lo:hi`` inclusive; ``index 0:99``: row
      positions; ``element C Cl``: species (from ``element`` or
      ``atomic_number``, case-insensitive);
    - ``charge < 0``, ``sqrt(x^2 + y^2) <= 3``, ``name == "CA"``:
      comparisons of arithmetic;
    - ``and``, ``or``, ``not``, parentheses, ``all``, ``none``;
    - ``within 5 of <sel>`` (Å, minimum image in a periodic box),
      ``bonded <sel>``, ``byres <sel>``, ``bymol <sel>``;
    - ``$name``: a mask passed as ``named``.

    A null cell never matches.

    Args:
        expression: The selection text.

    Raises:
        SelectError: If the text does not parse or is no condition (its
            ``span`` locates the offending part).
    """

    def __init__(self, expression: str) -> None:
        self._compiled = _core.Selection(expression)

    @property
    def expression(self) -> str:
        """The selection text."""
        return self._compiled.text

    def mask(
        self, block: "Block | Frame", named: "dict[str, np.ndarray] | None" = None
    ) -> np.ndarray:
        """One flag per atom of ``block``.

        Args:
            block: A frame (its ``atoms`` block; ``bonds`` and the box feed
                ``bonded`` / ``within``) or a block of atoms.
            named: The boolean masks ``$name`` refers to.

        Raises:
            SelectError: If the expression cannot be evaluated on ``block``
                (a missing column, a text value for a numeric column, …).
        """
        return self._compiled.mask(block, named)

    def __repr__(self) -> str:
        return f"Selection({self.expression!r})"


class AtomIndexSelector(MaskPredicate):
    """Select rows by their 0-based row index.

    This is the row position in the block, not the ``id`` column (molrs's
    ``id`` is a label, never an index). Calling the selector on a block is
    ``block.select_rows(indices)``; ``mask`` marks the same rows.

    Args:
        indices: Non-negative row indices. Duplicates collapse and the
            selected rows keep the block's order.

    Raises:
        TypeError: If ``indices`` is not a 1-D sequence of integers.
        ValueError: If an index is negative, or (on use) past the block's end.
    """

    def __init__(self, indices: "list[int] | np.ndarray") -> None:
        array = np.asarray(indices)
        if array.ndim != 1 or (array.size and array.dtype.kind not in "iu"):
            raise TypeError("AtomIndexSelector: indices must be a 1-D integer sequence")
        if array.size and array.min() < 0:
            raise ValueError("AtomIndexSelector: row indices must be non-negative")
        if array.size and int(array.max()) > np.iinfo(np.int64).max:
            raise ValueError("AtomIndexSelector: row index exceeds int64 range")
        self.indices = np.unique(array.astype(np.int64))

    def _check(self, block: "Block") -> None:
        if self.indices.size and (
            self.indices[0] < 0 or self.indices[-1] >= block.n_rows
        ):
            raise ValueError(
                f"AtomIndexSelector: row index {int(self.indices[-1])} out of range "
                f"(n_rows={block.n_rows})"
            )

    def mask(self, block: "Block") -> np.ndarray:
        self._check(block)
        selected = np.zeros(block.n_rows, dtype=bool)
        selected[self.indices] = True
        return selected

    def __call__(self, block: "Block") -> "Block":
        self._check(block)
        return block[self.indices]

    def __repr__(self) -> str:
        return f"AtomIndexSelector({self.indices.tolist()!r})"


# ------------------------------------------------------------------ combinators
class _And(MaskPredicate):
    """Logical AND of two masks (selectors or regions)."""

    def __init__(self, a: _Masks, b: _Masks) -> None:
        self.a = a
        self.b = b

    def mask(self, block: "Block") -> np.ndarray:
        return np.asarray(self.a.mask(block)) & np.asarray(self.b.mask(block))


class _Or(MaskPredicate):
    """Logical OR of two masks (selectors or regions)."""

    def __init__(self, a: _Masks, b: _Masks) -> None:
        self.a = a
        self.b = b

    def mask(self, block: "Block") -> np.ndarray:
        return np.asarray(self.a.mask(block)) | np.asarray(self.b.mask(block))


class _Not(MaskPredicate):
    """Logical NOT of a predicate."""

    def __init__(self, a: _Masks) -> None:
        self.a = a

    def mask(self, block: "Block") -> np.ndarray:
        return ~np.asarray(self.a.mask(block))
