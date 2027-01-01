"""Type stubs of the native module ``molpy._core``.

Hand-maintained beside the PyO3 source in `molpy/src/**.rs`. The `types` gate
(`scripts/check.sh types`) holds it to the compiled module with
`mypy.stubtest`: every name, signature, parameter kind and default declared
here, and every public runtime name missing here, fails the gate.
"""

import os
from pathlib import Path
from types import TracebackType
from collections.abc import (
    Callable,
    ItemsView,
    Iterable,
    Iterator,
    KeysView,
    Mapping,
    Sequence,
    ValuesView,
)
from typing import (
    Any,
    ClassVar,
    Literal,
    Self,
    Generic,
    Protocol,
    TypeVar,
    final,
    overload,
)

import numpy as np
import numpy.typing as npt
from molpy.protocols import FrameLike as _FrameLike
from molpy.protocols import ForceFieldLike as _ForceFieldLike

# Type aliases — `F = f64` is invariant in molrs; Python side must match.
type ArrayF = npt.NDArray[np.float64]
type ArrayI32 = npt.NDArray[np.int32]
type ArrayBool = npt.NDArray[np.bool_]
type ArrayU8 = npt.NDArray[np.uint8]
type ArrayU32 = npt.NDArray[np.uint32]
type ArrayI64 = npt.NDArray[np.int64]
type PathInput = os.PathLike[str]
# One node or relation field value: what ``**props`` takes and what a read
# answers. ``bool`` is kept apart from ``int`` at runtime.
type PropValue = bool | int | float | str
# A force-field param as read back: a number, a string, or a float64 array
# (a CMAP ``grid``).
type ParamValue = float | str | ArrayF
# A force-field param as given: an array may be any numpy array or nested
# sequence of numbers, stored as float64.
type ParamInput = float | str | npt.ArrayLike
_TGraph = TypeVar("_TGraph", MolGraph, Atomistic, CoarseGrain)

__version__: str

def _restore_pickled_state(
    obj: object, state: tuple[object, Mapping[str, object]]
) -> None:
    """Pickle state setter: ``obj.__setstate__(state[0])``, then merge the
    instance ``__dict__`` ``state[1]`` back."""

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class BlockDtypeError(TypeError):
    """Raised by ``Block.insert`` for a non-numpy-representable column.

    A Block holds numeric (float, int, uint and their fixed widths, complex),
    bool and str columns. Object-dtype,
    None-bearing, and ragged/mixed arrays are rejected fail-fast; the message
    names the column and the detected dtype. Subclasses ``TypeError``.
    """

# ---------------------------------------------------------------------------
# Simulation box
# ---------------------------------------------------------------------------

@final
class Cell:
    """The geometry of a simulation cell — Rust's ``Cell`` enum, one
    staticmethod per variant. Frozen; checked where it is used (``Box(...)``
    raises for a singular matrix, a non-positive length or impossible
    angles)."""

    @staticmethod
    def matrix(h: npt.ArrayLike) -> Cell:
        """The ``(3, 3)`` cell matrix (Å), lattice vectors as columns."""
    @staticmethod
    def lengths(lengths: npt.ArrayLike) -> Cell:
        """An orthorhombic cell with edge lengths ``[a, b, c]`` (Å)."""
    @staticmethod
    def lengths_angles(lengths: npt.ArrayLike, angles: npt.ArrayLike) -> Cell:
        """Restricted triclinic from ``[a, b, c]`` (Å) and
        ``[alpha, beta, gamma]`` (degrees)."""
    @staticmethod
    def lengths_tilts(lengths: npt.ArrayLike, tilts: npt.ArrayLike) -> Cell:
        """Restricted triclinic from ``[lx, ly, lz]`` and tilts
        ``[xy, xz, yz]`` (Å) — the LAMMPS form."""
    @staticmethod
    def undefined() -> Cell:
        """No geometric cell (undefined, zero volume)."""
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...
    def __reduce__(self) -> tuple[Any, ...]: ...

@final
class CovalentViolation:
    """One pair rejected by the geometric limits on a known graph."""

    @property
    def frame(self) -> int:
        """Zero-based frame row, zero for a single structure."""
    @property
    def pair(self) -> tuple[int, int]:
        """Two zero-based atom rows in increasing order."""
    @property
    def kind(self) -> Literal["short_bond", "long_bond", "short_contact"]:
        """Which condition failed."""
    @property
    def distance(self) -> float:
        """Minimum-image distance in the coordinates' length unit."""
    @property
    def ratio(self) -> float:
        """Distance divided by the sum of the two radii."""

class Box:
    """Simulation box with periodic boundary conditions: it holds a
    :class:`Cell`, an origin and per-axis periodicity."""

    def __new__(
        cls,
        cell: Cell | npt.ArrayLike,
        origin: npt.ArrayLike = ...,
        pbc: npt.ArrayLike | None = None,
    ) -> Self:
        """``Box(cell, origin=(0, 0, 0), pbc=None)``; ``cell`` is a
        :class:`Cell` or the ``(3, 3)`` cell matrix (Å, lattice vectors as
        columns). ``pbc`` omitted is periodic on every axis of a defined cell
        and on none of an undefined one.

        Raises ``ValueError`` for a singular matrix, a non-positive length,
        lengths/angles that describe no cell, or an undefined cell with a
        periodic axis."""
    @staticmethod
    def cube(a: float, origin: npt.ArrayLike = ..., pbc: npt.ArrayLike = ...) -> Box:
        """A cubic box of edge ``a`` (Å). Raises ``ValueError`` for a
        non-positive or non-finite ``a``."""
    @staticmethod
    def ortho(
        lengths: npt.ArrayLike, origin: npt.ArrayLike = ..., pbc: npt.ArrayLike = ...
    ) -> Box:
        """An orthorhombic box with edge lengths ``[a, b, c]`` (Å). Raises
        ``ValueError`` for a non-positive or non-finite length."""
    @staticmethod
    def from_lengths_tilts(
        lengths: npt.ArrayLike,
        tilts: npt.ArrayLike,
        origin: npt.ArrayLike = ...,
        pbc: npt.ArrayLike = ...,
    ) -> Box:
        """A restricted-triclinic box from ``[lx, ly, lz]`` and tilts
        ``[xy, xz, yz]`` (Å), the LAMMPS form."""
    @staticmethod
    def from_lengths_angles(
        lengths: npt.ArrayLike,
        angles: npt.ArrayLike,
        origin: npt.ArrayLike = ...,
        pbc: npt.ArrayLike = ...,
    ) -> Box:
        """A restricted-triclinic box from ``[a, b, c]`` (Å) and
        ``[alpha, beta, gamma]`` (degrees). Raises ``ValueError`` for angles
        that describe no cell."""
    @staticmethod
    def bounding(points: ArrayF, padding: npt.ArrayLike, pbc: npt.ArrayLike) -> Box:
        """The orthorhombic box enclosing ``points`` ``(N, 3)``, grown by
        ``padding[d] >= 0`` on each side of axis ``d``. Raises ``ValueError``
        for no points, a negative padding or an axis of zero extent."""
    def approx_eq(self, other: Box, tol: float) -> bool:
        """Same cell within absolute ``tol``: every matrix entry and origin
        component within ``tol``, identical ``pbc`` and ``is_cell_defined``."""
    @property
    def is_cell_defined(self) -> bool: ...
    @property
    def is_free(self) -> bool: ...
    @property
    def style(self) -> str: ...
    def volume(self) -> float: ...
    def lattice(self, index: int) -> ArrayF: ...
    @property
    def matrix(self) -> ArrayF: ...
    @property
    def inverse(self) -> ArrayF: ...
    @property
    def origin(self) -> ArrayF: ...
    @property
    def pbc(self) -> ArrayBool: ...
    @property
    def lengths(self) -> ArrayF: ...
    @property
    def angles(self) -> ArrayF: ...
    @staticmethod
    def restricted_matrix(matrix: ArrayF) -> ArrayF: ...
    @property
    def tilts(self) -> ArrayF: ...
    @property
    def nearest_plane_distance(self) -> ArrayF: ...
    @property
    def bounds(self) -> ArrayF: ...
    def corners(self) -> ArrayF: ...
    def to_frac(self, xyz: ArrayF) -> ArrayF: ...
    def to_cart(self, frac: ArrayF) -> ArrayF: ...
    def wrap(self, xyz: ArrayF) -> tuple[ArrayF, ArrayI32]:
        """``(wrapped, shifts)``: coordinates wrapped on the periodic axes and
        the int32 lattice shift applied to each point (image flags)."""
    def unwrap(self, xyz: ArrayF, images: ArrayI32) -> ArrayF: ...
    def __reduce__(self) -> tuple[Any, ...]: ...
    def delta(
        self, xyzu1: ArrayF, xyzu2: ArrayF, minimum_image: bool = False
    ) -> ArrayF:
        """Displacement ``xyzu2 - xyzu1``.

        Both arguments must be shape ``(N, 3)`` (returns ``(N, 3)``) or both
        shape ``(3,)`` (returns ``(3,)``). Mixed ranks raise ``ValueError``.
        ``minimum_image`` defaults to ``False``.
        """
    def covalent_ratio_bounds(
        self, positions: ArrayF, topology: Topology, radii: Sequence[float] | ArrayF
    ) -> tuple[tuple[float, float] | None, tuple[float, float] | None]:
        """Return aggregate extrema for bonds and other pairs, or None for an empty set."""
    def covalent_violations(
        self,
        positions: ArrayF,
        topology: Topology,
        radii: Sequence[float] | ArrayF,
        *,
        bond_ratio: tuple[float, float],
        min_contact_ratio: float,
        bond_length: tuple[float, float] | None = None,
    ) -> list[CovalentViolation]:
        """Return failed minimum-image checks in frame, then pair order.

        The graph and one positive radius per atom use position row order.
        Coordinates are (atoms,3) or (frames,atoms,3). Divide the distance
        by the sum of radii to test the inclusive ratio bounds. Optional
        absolute bond length bounds are exclusive.
        """
    def bond_lengths(
        self,
        positions: ArrayF,
        pairs: Sequence[Sequence[int]] | ArrayI64 | npt.NDArray[np.uint64],
    ) -> ArrayF:
        """Minimum-image distances between indexed pairs of atoms.

        The input is a single (atoms,3) structure or a batch of structures.
        Each path is a sequence of 2 zero-based rows in the atom table.
        """
    def pair_distance_bounds(self, positions: ArrayF) -> ArrayF:
        """Minimum and maximum distances among distinct atom rows for each frame."""
    def bond_length_bounds(
        self, positions: ArrayF, pairs: ArrayI64, sizes: ArrayI64
    ) -> ArrayF:
        """Return shortest and longest bonds in each packed molecule.

        Atom rows in pairs restart at zero per molecule. Each row of sizes
        specifies the consecutive atom count and bond count.
        """
    def bond_angle_components(
        self,
        positions: ArrayF,
        triples: Sequence[Sequence[int]] | ArrayI64 | npt.NDArray[np.uint64],
    ) -> tuple[ArrayF, ArrayF]:
        """Return sines and cosines of the minimum-image angles in path order."""
    def bond_angles(
        self,
        positions: ArrayF,
        triples: Sequence[Sequence[int]] | ArrayI64 | npt.NDArray[np.uint64],
    ) -> ArrayF:
        """Bond angles in radians from zero to π, vertex in the middle.

        The input is a single (atoms,3) structure or a batch of structures.
        Each path is a sequence of 3 zero-based rows in the atom table.
        """
    def dihedral_angles(
        self,
        positions: ArrayF,
        quadruples: Sequence[Sequence[int]] | ArrayI64 | npt.NDArray[np.uint64],
    ) -> ArrayF:
        """Signed dihedral angles in radians in (−π, π].

        The input is a single (atoms,3) structure or a batch of structures.
        Each path is a sequence of 4 zero-based rows in the atom table.
        """
    def bond_length_gradients(
        self,
        positions: ArrayF,
        pairs: Sequence[Sequence[int]] | ArrayI64 | npt.NDArray[np.uint64],
    ) -> tuple[ArrayF, ArrayF]:
        """Bond lengths and derivatives with trailing axes (2, 3) in path order."""
    def bond_angle_gradients(
        self,
        positions: ArrayF,
        triples: Sequence[Sequence[int]] | ArrayI64 | npt.NDArray[np.uint64],
        *,
        linear_zero: bool = False,
    ) -> tuple[ArrayF, ArrayF]:
        """Bend angles in radians and derivatives with trailing axes (3, 3).

        Set linear_zero only when the energy slope is zero at a straight angle.
        """
    def dihedral_cosine_gradients(
        self,
        positions: ArrayF,
        quadruples: Sequence[Sequence[int]] | ArrayI64 | npt.NDArray[np.uint64],
    ) -> tuple[ArrayF, ArrayF]:
        """Dihedral cosines and derivatives with trailing axes (4, 3) in path order."""
    def distances(self, points1: ArrayF, points2: ArrayF) -> ArrayF: ...
    def pairwise_delta(self, points1: ArrayF, points2: ArrayF) -> ArrayF: ...
    def pairwise_distances(self, points1: ArrayF, points2: ArrayF) -> ArrayF:
        """All cross distances with minimum images, optionally batched over frames.

        An input with shape (N,3) or (1,N,3) can be paired with every
        frame of the other set. A leading frame dimension is preserved.
        """
    def has_close_pair(self, points: ArrayF, cutoff: float) -> bool:
        """Test for a close pair, stopping at the first hit.

        Args:
            points: Finite positions of shape (N, 3) in Å.
            cutoff: Positive finite search distance in Å.

        Returns:
            True if two distinct rows are at most `cutoff` apart under
            the minimum-image convention. No pair table is stored.

        Raises:
            ValueError: Invalid positions or cutoff.
        """
    def transformed(self, transformation: ArrayF) -> Box: ...
    def contains(self, xyz: ArrayF) -> ArrayBool: ...

# ---------------------------------------------------------------------------
# Neighbor search
# ---------------------------------------------------------------------------

class NeighborList:
    """Neighbor-search engine: index coordinates, then materialize pairs.

    ``build`` / ``update`` index and enumerate nothing; ``neighbors`` returns
    the pair table. A self search is half-shell (each unordered pair once,
    ``i < j``).
    """

    def __new__(cls, cutoff: float, brute_force: bool = False) -> Self:
        """``brute_force=True`` picks the O(N²) all-pairs backend (same
        pairs; an oracle) over the O(N) cell list."""
    @property
    def cutoff(self) -> float: ...
    def build(self, points: ArrayF, box: Box) -> None: ...
    def update(self, points: ArrayF) -> None: ...
    def neighbors(self, dist_sq: bool = True, disp: bool = True) -> Neighbors: ...
    def __reduce__(self) -> tuple[Any, ...]: ...
    def __setstate__(self, state: tuple[ArrayF, Box] | None) -> None: ...

class Neighbors:
    """Materialized pair table — read-only columns, one row per pair.

    ``dist_sq`` and ``disp`` are opt-in: a column the search was told not to
    store reads back as ``None``, never as a fabricated zero array.
    """

    def __new__(
        cls,
        is_self_query: bool,
        n_points: int,
        n_query_points: int,
        idx_i: list[int],
        idx_j: list[int],
        dist_sq: list[float] | None = None,
        disp: list[list[float]] | None = None,
    ) -> Self: ...
    def query_point_indices(self) -> ArrayU32: ...
    def point_indices(self) -> ArrayU32: ...
    def dist_sq(self) -> ArrayF | None: ...
    def disp(self) -> ArrayF | None: ...
    @property
    def n_pairs(self) -> int: ...
    @property
    def n_points(self) -> int: ...
    @property
    def n_query_points(self) -> int: ...
    @property
    def is_self_query(self) -> bool: ...

class NeighborQuery:
    """Cross-query against a fixed reference point set (directed)."""

    def __new__(cls, box: Box, points: ArrayF, cutoff: float) -> Self:
        """A free-boundary search takes
        ``Box.bounding(points, (cutoff,) * 3, (False,) * 3)``."""
    def query(self, query_points: ArrayF) -> Neighbors: ...
    def query_self(self) -> Neighbors: ...

class VerletSkin:
    """A ``NeighborList`` with Verlet skin, for the MD integrators.

    ``neighbors`` must be an engine built with cutoff ``cutoff + skin``; it is
    **moved** into this object, and passing the skin into an integrator moves
    it again (afterwards every access raises "has already been moved").
    """

    def __new__(
        cls,
        neighbors: NeighborList,
        cutoff: float,
        positions: ArrayF,
        box: Box,
        skin: float = 0.0,
        every: int = 1,
        delay: int = 0,
        check: bool = True,
        ago: int = 0,
        n_rebuilds: int = 0,
        ndanger: int = 0,
    ) -> Self: ...
    @property
    def cutoff(self) -> float: ...
    @property
    def skin(self) -> float: ...
    @property
    def n_edges(self) -> int: ...
    @property
    def n_rebuilds(self) -> int: ...
    @property
    def ago(self) -> int: ...
    def update(self, positions: ArrayF) -> bool: ...
    def rebuild(self, positions: ArrayF) -> None: ...

# ---------------------------------------------------------------------------
# Block / Frame
# ---------------------------------------------------------------------------

# A column key: a plain name or a ``molpy.core.keys.Key``.
type ColumnKey = str | keys.Key
# A column mapping keyed by plain names, canonical keys, or both. Spelled as a
# union because `Mapping` is invariant in its key: a `dict[str, ...]` is no
# `Mapping[str | Key, ...]`.
type ColumnMapping = (
    Mapping[str, npt.ArrayLike]
    | Mapping[keys.Key, npt.ArrayLike]
    | Mapping[ColumnKey, npt.ArrayLike]
)

@final
class Block:
    """Heterogeneous column store (dict of typed numpy arrays) — the one Block.

    Columns are dense. A per-row component that only some rows carry is stored
    with a validity mask beside it, read back with :meth:`validity`. Every
    column-key argument accepts a ``str`` or a ``molpy.core.keys.Key``. A block read
    from a frame (``frame["atoms"]``) is a handle on the stored block.
    """

    def __new__(cls, data: ColumnMapping | None = None) -> Self:
        """Build from a mapping of column name -> array (each value goes through
        ``__setitem__``, so a canonical key adopts its schema dtype). Copying a
        block is :meth:`copy`; ``Block(block)`` raises ``TypeError``."""
    def insert(
        self,
        key: ColumnKey,
        values: npt.NDArray[Any] | Sequence[str],
        validity: ArrayBool | Sequence[bool] | None = None,
    ) -> None:
        """Store a column at the given width, optionally with a per-row
        validity mask (the write side of :meth:`validity`).

        Parameters
        ----------
        key : str | Key
            Column name.
        values : numpy.ndarray | Sequence[str]
            Column data.
        validity : numpy.ndarray | Sequence[bool] | None
            1-D bool mask, one entry per row of *values*; ``False`` marks a row
            that holds no value. An all-``True`` mask states nothing and is
            dropped.

        Raises
        ------
        TypeError
            If the array dtype is unsupported, or *validity* is neither a 1-D
            bool array nor a sequence of bools.
        ValueError
            If the row count does not match existing columns, or *validity*
            does not cover exactly the rows of *values*.
        """
    def set_validity(self, key: ColumnKey, mask: ArrayBool | Sequence[bool]) -> None:
        """Attach a validity mask to an existing column of any dtype.

        ``mask[i]`` is ``False`` where row ``i`` holds no value; the mask
        replaces any the column had, and an all-``True`` mask clears it.

        Raises
        ------
        KeyError
            If ``key`` names no column.
        TypeError
            If *mask* is neither a 1-D bool array nor a sequence of bools.
        ValueError
            If *mask* does not have exactly one entry per row.
        """
    def set_precision(self, key: ColumnKey, precision: float | None) -> None:
        """Declare (``None``: withdraw) the precision of a ``float64`` column.

        An absolute tolerance in the column's units. A record writer stores
        the column rounded to the largest power of two not above it (ties to
        even), within ``precision / 2`` of the values; memory is untouched.
        The declaration reads back from ``*.mrec``.

        Raises
        ------
        KeyError
            If ``key`` names no column.
        ValueError
            If the column is not ``float64`` or *precision* is not finite and
            within ``[2**-1000, 2**1000]``.
        """
    def set_target(self, key: ColumnKey, target: str | None) -> None:
        """Declare (``None``: withdraw) that a ``uint64`` column holds row
        indices into *target* (``"<block>"`` or ``"/<section>/<block>"``).

        Raises
        ------
        KeyError
            If ``key`` names no column.
        ValueError
            If the column is not ``uint64`` or *target* is malformed or names
            a trajectory block.
        """
    def target(self, key: ColumnKey) -> str | None:
        """The declared target of a column, or ``None``. ``KeyError`` for an
        absent column."""
    def targets(self) -> dict[str, str]:
        """Every declared target, ``{column: target}``."""
    def precision(self, key: ColumnKey) -> float | None:
        """The declared precision of a column, or ``None``.

        Raises
        ------
        KeyError
            If ``key`` names no column.
        """
    @staticmethod
    def stack(parts: Sequence[Block]) -> Block:
        """Row-wise union of *parts* under the union of their columns
        (first-seen order). A column a part lacks is filled with the dtype's
        default for that part's rows and marked null in its validity mask.

        Raises
        ------
        ValueError
            If two parts carry one column under different dtypes or per-row
            shapes.
        """
    @property
    def coords(self) -> ArrayF:
        """``(n_rows, 3)`` float64 copy of the ``x`` / ``y`` / ``z`` columns.
        Raises ``KeyError`` if one is missing."""
    @coords.setter
    def coords(self, value: npt.ArrayLike) -> None:
        """Write an ``(N, 3)`` array into ``x`` / ``y`` / ``z`` (float64).
        Raises ``ValueError`` for a non-``(N, 3)`` array or a row mismatch."""
    def validity(self, key: ColumnKey) -> ArrayBool | None:
        """The validity mask of a column, or ``None`` when it has no holes.

        Returns
        -------
        numpy.ndarray | None
            A 1-D ``bool`` array in row order — ``True`` where the cell holds a
            real value, ``False`` where it is a hole — or ``None`` when the
            column carries no mask. ``None`` means "every cell is a stated
            value", not "every cell is a hole".

        Raises
        ------
        KeyError
            If ``key`` names no column of this block — the same answer
            indexing and :meth:`dtype` give, so a misspelled key cannot
            read as a dense column.
        """
    @overload
    def __getitem__(self, key: ColumnKey, /) -> npt.NDArray[Any]: ...
    @overload
    def __getitem__(
        self, key: tuple[ColumnKey, ...] | list[ColumnKey], /
    ) -> npt.NDArray[Any]: ...
    @overload
    def __getitem__(
        self, key: slice | npt.NDArray[np.bool_] | npt.NDArray[np.integer], /
    ) -> Block: ...
    def __setitem__(
        self,
        key: ColumnKey | tuple[ColumnKey, ...] | list[ColumnKey],
        value: npt.ArrayLike,
        /,
    ) -> None:
        """Store a column (schema dtype adopted; a scalar is refused), or spread
        an ``(N, k)`` array over ``k`` named columns."""
    def __delitem__(self, key: ColumnKey, /) -> None: ...
    def __iter__(self) -> Iterator[str]: ...
    def __len__(self) -> int: ...
    def __contains__(self, key: object, /) -> bool: ...
    @property
    def n_rows(self) -> int: ...
    @property
    def shape(self) -> list[int]: ...
    @property
    def structural_shape(self) -> list[int] | None: ...
    def resize(self, n_rows: int) -> None: ...
    def set_shape(self, shape: Sequence[int]) -> None: ...
    def keys(self) -> list[str]: ...
    def rename(self, old_key: ColumnKey, new_key: ColumnKey) -> None:
        """Rename in place; a canonical ``new_key`` adopts its schema dtype."""
    def sort(self, key: ColumnKey, reverse: bool = False) -> Block: ...
    def copy(self) -> Block:
        """Deep copy: no buffer shared with this block."""
    def dtype(self, key: ColumnKey) -> str:
        """The dtype name of a column (``"f64"``, ``"i32"``, ``"i64"``,
        ``"u64"``, ``"bool"``, ``"u8"``, ``"string"``, …). ``KeyError`` for
        an absent column."""
    def __reduce__(self) -> tuple[Any, ...]: ...
    def __setstate__(self, state: dict[str, Any]) -> None: ...

class MetaValue:
    """Exact-dtype frame metadata value."""

    def __new__(cls, dtype: str, value: Any) -> Self: ...
    @property
    def dtype(self) -> str: ...
    @property
    def value(
        self,
    ) -> (
        bool
        | int
        | float
        | str
        | None
        | tuple[bool | int | float, ...]
        | dict[str, Any]
        | list[Any]
    ):
        """Stored payload.

        Fixed-length vectors are tuples. A ``json`` payload stays plain
        (``dict`` / ``list`` / scalar) — this is the pickle argument, not a
        ``frame.meta`` door.
        """

# A value handed out by ``frame.meta``: scalars unwrap, fixed-length vectors
# and JSON arrays are tuples, a JSON object is a MetaDocument.
type FrozenMetaValue = bool | int | float | str | None | tuple[Any, ...] | MetaDocument

class MetaDocument:
    """Frozen JSON object read from ``frame.meta``.

    Every door of ``frame.meta`` hands back a frozen value: a fixed-length
    vector is a ``tuple``, and a JSON object is a ``MetaDocument``. Nested
    arrays are tuples; nested objects are documents. Item assignment raises
    ``TypeError``. ``copy()`` is a deep plain ``dict`` (nested documents become
    dicts, nested arrays become lists). ``json.dumps`` rejects a document; use
    ``json.dumps(frame.meta["run"].copy())``.

    Iteration order is unspecified. ``frame.meta`` itself enumerates in
    insertion order; the two levels differ.
    """

    __hash__: ClassVar[None]  # type: ignore[assignment]
    def __getitem__(self, key: object, /) -> FrozenMetaValue: ...
    def __len__(self) -> int: ...
    def __iter__(self) -> Any: ...
    def __contains__(self, key: object, /) -> bool: ...
    def keys(self) -> KeysView[str]: ...
    def values(self) -> ValuesView[FrozenMetaValue]: ...
    def items(self) -> ItemsView[str, FrozenMetaValue]: ...
    def get(self, key: object, default: Any = None) -> Any: ...
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...
    def copy(self) -> dict[str, Any]: ...

class FrameMeta:
    """Live, write-through ``frame.meta`` mapping.

    Every door hands back a frozen value: scalars unwrap, a fixed-length
    vector is a ``tuple``, a JSON array is a ``tuple``, and a JSON object is
    a :class:`MetaDocument`. ``frame.meta["run"]["step"] = 3`` raises
    ``TypeError``. ``json.dumps`` rejects a document; use
    ``json.dumps(frame.meta["run"].copy())``. ``copy()``, ``|``, and ``|=``'s
    merge partner return a plain ``dict``; values inside it are still frozen.
    :meth:`MetaDocument.copy` is the deep plain unfreeze one level down.

    ``dtype(k)`` reports the tag of the value stored right now; any plain write
    re-infers it. :class:`MetaValue` fixes the dtype of that write only — it
    does not pin the key. A tag survives a round trip through a ``*.mrec``
    frame or system (stored in ``_meta_types``), a declared sequence schema
    and the serde frame document. NaN and infinities survive as ``f64``.

    Enumeration follows insertion order. ``popitem`` returns the last-inserted
    key. Order inside a nested :class:`MetaDocument` is unspecified.

    ``keys``, ``values``, and ``items`` are live ``collections.abc`` views in
    insertion order. A non-``str`` lookup is absent; a non-``str`` write raises
    ``TypeError``. Deleting a not-yet-visited key while iterating ``values()``
    or ``items()`` raises ``KeyError``.
    """

    def __getitem__(self, key: object, /) -> FrozenMetaValue: ...
    def __setitem__(self, key: str, value: Any, /) -> None: ...
    def __delitem__(self, key: object, /) -> None: ...
    def __contains__(self, key: object, /) -> bool: ...
    def __len__(self) -> int: ...
    def __iter__(self) -> Any: ...
    def __eq__(self, other: object, /) -> bool: ...
    def dtype(self, key: str) -> str | None: ...
    def keys(self) -> KeysView[str]: ...
    def values(self) -> ValuesView[FrozenMetaValue]: ...
    def items(self) -> ItemsView[str, FrozenMetaValue]: ...
    def get(self, key: object, default: Any = None) -> FrozenMetaValue | Any: ...
    def pop(self, key: object, *default: Any) -> FrozenMetaValue | Any: ...
    def popitem(self) -> tuple[str, FrozenMetaValue]: ...
    def clear(self) -> None: ...
    def setdefault(self, key: str, default: Any = None) -> FrozenMetaValue | Any: ...
    def update(self, other: Any = None, **kwargs: Any) -> None: ...
    def copy(self) -> dict[str, Any]: ...
    def typed(self) -> dict[str, MetaValue]: ...
    def __or__(self, other: Any, /) -> dict[str, Any]: ...
    def __ror__(self, other: Any, /) -> dict[str, Any]: ...
    def __ior__(self, other: Any, /) -> Self: ...

class Frame:
    """Dictionary of Blocks with optional ``box`` and typed ``meta`` — the one Frame."""

    def __molpy_frame__(self) -> Self: ...
    def __new__(
        cls,
        blocks: Mapping[str, Block | ColumnMapping] | None = None,
        *,
        meta: Mapping[str, Any] | None = None,
        box: Box | None = None,
    ) -> Self:
        """Copying a frame is :meth:`copy`; ``Frame(frame)`` raises ``TypeError``."""
    def __getitem__(self, key: str, /) -> Block:
        """A handle on the stored block: its members read and write this frame."""
    def __setitem__(self, key: str, value: Block | ColumnMapping, /) -> None: ...
    def __delitem__(self, key: str, /) -> None: ...
    def __contains__(self, key: str, /) -> bool: ...
    def __len__(self) -> int: ...
    def keys(self) -> list[str]: ...
    @property
    def box(self) -> Box | None: ...
    @box.setter
    def box(self, value: Box | None) -> None: ...
    @property
    def meta(self) -> FrameMeta: ...
    @meta.setter
    def meta(self, value: Any) -> None: ...
    def validate(self) -> None: ...
    def copy(self) -> Frame:
        """Deep copy: blocks (new buffers), box and typed meta."""
    def subset(self, rows: npt.ArrayLike, block: str = "atoms") -> Frame:
        """A new frame holding the selected rows of ``block``: a 1-D bool mask
        (``True`` rows, in order) or 1-D int rows (``-n_rows <= i`` wraps). Every
        relation block indexing ``block`` keeps only the rows whose endpoints
        are all selected, renumbered. Other blocks, the box and ``meta`` are
        copied; values keep their units (Å). This frame is never modified.

        Raises
        ------
        KeyError
            no block ``block``.
        IndexError
            a mask of the wrong length, an index below ``-n_rows``,
            a selector that is not 1-D.
        TypeError
            a selector that is neither bool nor integer.
        ValueError
            a row past the end or repeated; a relation block
            without ``UInt`` endpoints; a ``members`` block.
        """
    def replicate(self, count: int) -> Frame:
        """``count`` copies of this frame, concatenated block by block (the
        inverse of :meth:`subset`). Relation endpoints of copy ``c`` are offset
        by ``c`` times the row count of the block they index; every other
        column — ``id`` / ``mol_id`` included — is copied verbatim. Validity
        masks, ``meta`` and the box travel. This frame is never modified.

        Raises
        ------
        ValueError
            a relation block indexing a missing block or lacking
            ``UInt`` endpoints; a ``members`` block.
        """
    @staticmethod
    def concat(frames: Sequence[Frame]) -> Frame:
        """The frames joined end to end, block by block (:meth:`replicate`
        for parts that differ). Relation endpoints of part ``p`` are offset by
        the rows the indexed block has in the parts before it; a column one
        part lacks is null on its rows; every other column is copied verbatim.
        ``meta`` and the box are the first part's. No part is modified.

        Raises
        ------
        ValueError
            a relation block indexing a block its part lacks or lacking
            ``UInt`` endpoints; one column under two dtypes.
        """
    @property
    def coords(self) -> ArrayF:
        """``(N, 3)`` float64 copy of ``atoms`` ``x`` / ``y`` / ``z``. Raises
        ``KeyError`` without an ``atoms`` block or one of the columns."""
    @coords.setter
    def coords(self, value: npt.ArrayLike) -> None:
        """Write an ``(N, 3)`` array into ``atoms`` (created if absent).
        Raises ``ValueError`` for a non-``(N, 3)`` array or a row mismatch."""
    def __reduce__(self) -> tuple[Any, ...]: ...
    def __setstate__(self, state: dict[str, Any]) -> None: ...
    def _ffi_frameref_capsule(self) -> object: ...
    @staticmethod
    def _from_ffi_frameref_capsule(capsule: object) -> Frame: ...

# ---------------------------------------------------------------------------
# Live Frame streaming (molrs::stream)
# ---------------------------------------------------------------------------

@final
class ControlCommand:
    """A control message from a streaming viewer back to the producer."""

    @staticmethod
    def pause() -> ControlCommand: ...
    @staticmethod
    def resume() -> ControlCommand: ...
    @staticmethod
    def set_frame_rate(hz: float) -> ControlCommand: ...
    @staticmethod
    def set_subset(atom_ids: Sequence[int]) -> ControlCommand: ...
    @staticmethod
    def request_key_frame() -> ControlCommand: ...
    @property
    def kind(
        self,
    ) -> Literal[
        "pause", "resume", "set_frame_rate", "set_subset", "request_key_frame"
    ]: ...
    @property
    def hz(self) -> float | None: ...
    @property
    def atom_ids(self) -> list[int] | None: ...
    def to_bytes(self, format: Literal["json", "msgpack"] = "json") -> bytes: ...
    @staticmethod
    def from_bytes(
        data: bytes, format: Literal["json", "msgpack"] = "json"
    ) -> ControlCommand: ...

@final
class PublisherConfig:
    """How a :class:`Publisher` streams: wire format, buffer size, token.

    Native-only, like :class:`Publisher`. Raises ``ValueError`` for an unknown
    ``format`` or a ``buffer_size`` of 0.
    """

    def __new__(
        cls,
        *,
        format: Literal["msgpack", "json"] = "msgpack",
        buffer_size: int = 4,
        token: str | None = None,
    ) -> Self: ...
    @property
    def format(self) -> Literal["msgpack", "json"]: ...
    @property
    def buffer_size(self) -> int: ...
    @property
    def token(self) -> str | None: ...

@final
class Publisher:
    """WebSocket publisher streaming frames to viewers: :meth:`bind` listens
    (a server), :meth:`connect` dials a relay.

    Native-only: a Pyodide build compiles `molrs::stream::publisher` out, so this
    class is absent there.
    """

    @staticmethod
    def bind(address: str, config: PublisherConfig) -> Publisher:
        """Listen on ``"host:port"`` (port 0: the OS picks; read
        :attr:`address`). Raises ``OSError`` when it cannot bind."""
    @staticmethod
    def connect(url: str, config: PublisherConfig) -> Publisher:
        """Dial the relay at ``url``. Raises ``OSError`` when it cannot."""
    @property
    def address(self) -> str:
        """The bound ``"host:port"``, or the URL a connected publisher dialed."""
    @property
    def n_clients(self) -> int: ...
    def send(self, frame: Frame) -> None: ...
    def recv_command(self, timeout: float = 0.0) -> ControlCommand | None: ...
    def close(self) -> None: ...
    def __enter__(self) -> Self: ...
    def __exit__(
        self,
        _exc_type: type[BaseException] | None = None,
        _exc_value: BaseException | None = None,
        _traceback: TracebackType | None = None,
    ) -> bool: ...

# ---------------------------------------------------------------------------
# Regions: solids with a signed distance, composed with &, |, ~
# ---------------------------------------------------------------------------

type RegionLike = (
    Sphere
    | Cuboid
    | Parallelepiped
    | HalfSpace
    | Cylinder
    | Ellipsoid
    | Polyhedron
    | SphereUnion
    | Region
)

class TriMesh:
    """Triangle surface mesh: a vertex table plus faces indexing into it."""

    def __new__(cls, vertices: ArrayF, faces: ArrayU32) -> Self: ...
    def vertices(self) -> ArrayF: ...
    def faces(self) -> ArrayU32: ...
    @property
    def n_vertices(self) -> int: ...
    @property
    def n_faces(self) -> int: ...
    def is_watertight(self) -> bool: ...
    def scaled(self, factor: float) -> TriMesh: ...
    def bounds(self) -> ArrayF: ...

class Sphere:
    """Solid sphere region."""

    def __new__(cls, center: Sequence[float] | ArrayF, radius: float) -> Self: ...
    @property
    def center(self) -> ArrayF: ...
    @property
    def radius(self) -> float: ...
    def contains(self, points: ArrayF) -> ArrayBool: ...
    def distance(self, points: ArrayF) -> ArrayF: ...
    def bounds(self) -> ArrayF: ...
    def mask(self, block: Block) -> ArrayBool:
        """Which rows of ``block`` (its ``x``/``y``/``z``) lie inside."""
    def __call__(self, block: Block) -> Block:
        """``block[self.mask(block)]``."""
    def __and__(self, other: RegionLike, /) -> Region: ...
    def __or__(self, other: RegionLike, /) -> Region: ...
    def __rand__(self, value: RegionLike, /) -> Region: ...
    def __ror__(self, value: RegionLike, /) -> Region: ...
    def __invert__(self) -> Region: ...
    def _ffi_regionref_capsule(self) -> object: ...

class Cuboid:
    """Axis-aligned cuboid (box) region.

    A point is inside when `origin[d] <= p[d] <= origin[d] + lengths[d]` on
    every axis.
    """

    def __new__(
        cls, origin: Sequence[float] | ArrayF, lengths: Sequence[float] | ArrayF
    ) -> Self:
        """A cube of edge ``a`` is ``Cuboid(origin, [a, a, a])``."""
    @property
    def origin(self) -> ArrayF: ...
    @property
    def lengths(self) -> ArrayF: ...
    def contains(self, points: ArrayF) -> ArrayBool: ...
    def distance(self, points: ArrayF) -> ArrayF: ...
    def bounds(self) -> ArrayF: ...
    def mask(self, block: Block) -> ArrayBool:
        """Which rows of ``block`` (its ``x``/``y``/``z``) lie inside."""
    def __call__(self, block: Block) -> Block:
        """``block[self.mask(block)]``."""
    def __and__(self, other: RegionLike, /) -> Region: ...
    def __or__(self, other: RegionLike, /) -> Region: ...
    def __rand__(self, value: RegionLike, /) -> Region: ...
    def __ror__(self, value: RegionLike, /) -> Region: ...
    def __invert__(self) -> Region: ...
    def _ffi_regionref_capsule(self) -> object: ...

class Parallelepiped:
    """General parallelepiped (oblique box) geometric region.

    Pure containment — not a periodic ``Box``. Built from a :class:`Cell`
    (as a ``Box`` takes one; columns of the matrix are the three edge
    vectors) and the origin corner; fractional coordinates must lie in
    ``[0, 1]³``. ``distance`` is measured perpendicular to the bounding
    planes.
    """

    def __new__(cls, cell: Cell, origin: Sequence[float] | ArrayF) -> Self:
        """A cube of edge ``a`` is ``Parallelepiped(Cell.lengths([a, a, a]),
        origin)``. Raises ``ValueError`` for ``Cell.undefined()``, a refused
        cell or a singular edge matrix."""
    @property
    def h(self) -> ArrayF:
        """The ``(3, 3)`` edge matrix (Å), edges as columns."""
    @property
    def origin(self) -> ArrayF: ...
    def contains(self, points: ArrayF) -> ArrayBool: ...
    def distance(self, points: ArrayF) -> ArrayF: ...
    def bounds(self) -> ArrayF: ...
    def mask(self, block: Block) -> ArrayBool:
        """Which rows of ``block`` (its ``x``/``y``/``z``) lie inside."""
    def __call__(self, block: Block) -> Block:
        """``block[self.mask(block)]``."""
    def volume(self) -> float: ...
    def __and__(self, other: RegionLike, /) -> Region: ...
    def __or__(self, other: RegionLike, /) -> Region: ...
    def __rand__(self, value: RegionLike, /) -> Region: ...
    def __ror__(self, value: RegionLike, /) -> Region: ...
    def __invert__(self) -> Region: ...
    def _ffi_regionref_capsule(self) -> object: ...

class HalfSpace:
    """One side of a plane: inside where ``normal · (x - point) <= 0``."""

    def __new__(
        cls, normal: Sequence[float] | ArrayF, point: Sequence[float] | ArrayF
    ) -> Self: ...
    def normal(self) -> ArrayF: ...
    def contains(self, points: ArrayF) -> ArrayBool: ...
    def distance(self, points: ArrayF) -> ArrayF: ...
    def bounds(self) -> ArrayF: ...
    def mask(self, block: Block) -> ArrayBool:
        """Which rows of ``block`` (its ``x``/``y``/``z``) lie inside."""
    def __call__(self, block: Block) -> Block:
        """``block[self.mask(block)]``."""
    def __and__(self, other: RegionLike, /) -> Region: ...
    def __or__(self, other: RegionLike, /) -> Region: ...
    def __rand__(self, value: RegionLike, /) -> Region: ...
    def __ror__(self, value: RegionLike, /) -> Region: ...
    def __invert__(self) -> Region: ...
    def _ffi_regionref_capsule(self) -> object: ...

class Cylinder:
    """Finite capped cylinder from ``base`` along ``axis``."""

    def __new__(
        cls,
        base: Sequence[float] | ArrayF,
        axis: Sequence[float] | ArrayF,
        radius: float,
        length: float,
    ) -> Self: ...
    def contains(self, points: ArrayF) -> ArrayBool: ...
    def distance(self, points: ArrayF) -> ArrayF: ...
    def bounds(self) -> ArrayF: ...
    def mask(self, block: Block) -> ArrayBool:
        """Which rows of ``block`` (its ``x``/``y``/``z``) lie inside."""
    def __call__(self, block: Block) -> Block:
        """``block[self.mask(block)]``."""
    def __and__(self, other: RegionLike, /) -> Region: ...
    def __or__(self, other: RegionLike, /) -> Region: ...
    def __rand__(self, value: RegionLike, /) -> Region: ...
    def __ror__(self, value: RegionLike, /) -> Region: ...
    def __invert__(self) -> Region: ...
    def _ffi_regionref_capsule(self) -> object: ...

class Ellipsoid:
    """Axis-aligned ellipsoid with semi-axes along x, y, z."""

    def __new__(
        cls, center: Sequence[float] | ArrayF, semi_axes: Sequence[float] | ArrayF
    ) -> Self: ...
    def contains(self, points: ArrayF) -> ArrayBool: ...
    def distance(self, points: ArrayF) -> ArrayF: ...
    def bounds(self) -> ArrayF: ...
    def mask(self, block: Block) -> ArrayBool:
        """Which rows of ``block`` (its ``x``/``y``/``z``) lie inside."""
    def __call__(self, block: Block) -> Block:
        """``block[self.mask(block)]``."""
    def __and__(self, other: RegionLike, /) -> Region: ...
    def __or__(self, other: RegionLike, /) -> Region: ...
    def __rand__(self, value: RegionLike, /) -> Region: ...
    def __ror__(self, value: RegionLike, /) -> Region: ...
    def __invert__(self) -> Region: ...
    def _ffi_regionref_capsule(self) -> object: ...

class Polyhedron:
    """Solid bounded by a watertight :class:`TriMesh`."""

    def __new__(cls, mesh: TriMesh) -> Self: ...
    def mesh(self) -> TriMesh: ...
    def contains(self, points: ArrayF) -> ArrayBool: ...
    def distance(self, points: ArrayF) -> ArrayF: ...
    def bounds(self) -> ArrayF: ...
    def mask(self, block: Block) -> ArrayBool:
        """Which rows of ``block`` (its ``x``/``y``/``z``) lie inside."""
    def __call__(self, block: Block) -> Block:
        """``block[self.mask(block)]``."""
    def __and__(self, other: RegionLike, /) -> Region: ...
    def __or__(self, other: RegionLike, /) -> Region: ...
    def __rand__(self, value: RegionLike, /) -> Region: ...
    def __ror__(self, value: RegionLike, /) -> Region: ...
    def __invert__(self) -> Region: ...
    def _ffi_regionref_capsule(self) -> object: ...

class SphereUnion:
    """Union of spheres — atoms as a region; ``~SphereUnion`` is the void."""

    def __new__(
        cls, centers: ArrayF, radii: float | ArrayF, box: Box | None = None
    ) -> Self: ...
    @property
    def n_spheres(self) -> int: ...
    @property
    def box(self) -> Box: ...
    def centers(self) -> ArrayF: ...
    def radii(self) -> ArrayF: ...
    def contains(self, points: ArrayF) -> ArrayBool: ...
    def distance(self, points: ArrayF) -> ArrayF: ...
    def bounds(self) -> ArrayF: ...
    def mask(self, block: Block) -> ArrayBool:
        """Which rows of ``block`` (its ``x``/``y``/``z``) lie inside."""
    def __call__(self, block: Block) -> Block:
        """``block[self.mask(block)]``."""
    def __and__(self, other: RegionLike, /) -> Region: ...
    def __or__(self, other: RegionLike, /) -> Region: ...
    def __rand__(self, value: RegionLike, /) -> Region: ...
    def __ror__(self, value: RegionLike, /) -> Region: ...
    def __invert__(self) -> Region: ...
    def _ffi_regionref_capsule(self) -> object: ...

class Region:
    """Composed geometric region (result of &, |, ~ operators)."""

    def __new__(cls, source: RegionLike) -> Self: ...
    @staticmethod
    def _from_tree(tree: tuple[Any, ...]) -> Region: ...
    def contains(self, points: ArrayF) -> ArrayBool: ...
    def distance(self, points: ArrayF) -> ArrayF: ...
    def bounds(self) -> ArrayF: ...
    def mask(self, block: Block) -> ArrayBool:
        """Which rows of ``block`` (its ``x``/``y``/``z``) lie inside."""
    def __call__(self, block: Block) -> Block:
        """``block[self.mask(block)]``."""
    def __and__(self, other: RegionLike, /) -> Region: ...
    def __or__(self, other: RegionLike, /) -> Region: ...
    def __rand__(self, value: RegionLike, /) -> Region: ...
    def __ror__(self, value: RegionLike, /) -> Region: ...
    def __invert__(self) -> Region: ...
    def _ffi_regionref_capsule(self) -> object: ...

# ---------------------------------------------------------------------------
# Trace: an ordered path of 3D points
# ---------------------------------------------------------------------------

class SelectError(ValueError):
    """Raised when a selection expression or formula is refused.

    Subclasses ``ValueError``. ``span`` is the ``(start, end)`` byte range of
    the offending part of the expression text.
    """

    span: tuple[int, int]

@final
class Selection:
    """A parsed molrs selection expression (see ``molpy.core.Selection``)."""

    def __new__(cls, text: str) -> Self: ...
    @property
    def text(self) -> str: ...
    def mask(
        self,
        target: Frame | Block,
        named: dict[str, npt.NDArray[np.bool_]] | None = None,
    ) -> npt.NDArray[np.bool_]: ...

@final
class Formula:
    """A parsed formula: one number per atom, for a computed column.

    The language is the selection language's; a condition counts 1 where it
    holds, a null cell yields NaN.
    """

    def __new__(cls, text: str) -> Self: ...
    @property
    def text(self) -> str: ...
    def values(self, target: Frame | Block) -> npt.NDArray[np.float64]: ...

@final
class Trace:
    """An ordered path of 3D points, with no chemistry. Frozen.

    A trace says *where* consecutive units of a chain sit (for example the
    site positions of one coarse-grained chain), not *what* sits there.

    Parameters
    ----------
    points : numpy.ndarray, shape (k, 3), float64
        Every point, in order (Å). ``(0, 3)`` is the empty trace.

    Raises
    ------
    ValueError
        If ``points`` is not ``(k, 3)``.
    """

    def __new__(cls, points: ArrayF) -> Self: ...
    @property
    def points(self) -> ArrayF:
        """Every point, in order.

        Returns
        -------
        numpy.ndarray, shape (k, 3), float64
            A copy of the points (Å).
        """
    def __len__(self) -> int:
        """The number of points, k."""

# ---------------------------------------------------------------------------
# Molecular graph
# ---------------------------------------------------------------------------

@final
class AtomMap:
    """Map unique one-based labels to input rows in an atom table."""
    def __new__(cls, labels: Sequence[int]) -> Self: ...
    @classmethod
    def identity(cls, n_atoms: int) -> AtomMap: ...
    @classmethod
    def from_molecule(cls, mol: Atomistic) -> AtomMap: ...
    @classmethod
    def from_rows(cls, rows: Sequence[int]) -> AtomMap: ...
    @property
    def labels(self) -> list[int]:
        """One-based map numbers in input order."""
    @property
    def rows(self) -> list[int]:
        """Input rows in ascending map order."""
    def assign(self, mol: Atomistic) -> None:
        """Replace atom map labels in place, preserving the input order."""
    def reorder(self, mol: Atomistic) -> Atomistic:
        """Copy the graph in map order and rebase stereo references."""
    def coordinates(
        self, atomic_numbers: Sequence[int], positions: ArrayF, expected: Sequence[int]
    ) -> ArrayF:
        """Check the elements and return a finite (N,3) array in map order."""

@final
class AtomPartition:
    """Atom classes ordered by nonnegative integer label."""

    def __new__(cls, labels: Sequence[int] | npt.NDArray[np.integer[Any]]) -> Self: ...
    @property
    def n_atoms(self) -> int: ...
    @property
    def n_classes(self) -> int: ...
    @property
    def labels(self) -> ArrayI64: ...
    @property
    def indices(self) -> ArrayI64: ...
    @property
    def first_rows(self) -> ArrayI64: ...
    @property
    def counts(self) -> ArrayI64: ...
    def membership_matrix(self) -> ArrayF: ...
    def averaging_matrix(self) -> ArrayF: ...
    def means(self, values: ArrayF) -> ArrayF: ...

class Topology:
    """Index-only bond graph: atoms ``0..n_atoms``, bonds index pairs; angles,
    dihedrals and impropers are derived. Deletion is swap-remove (the last
    atom / bond moves into the freed slot); batch deletes take indices from
    before the call."""

    def __new__(cls, n_atoms: int) -> Self:
        """``n_atoms`` unbonded atoms (``Topology(0)`` is the empty graph)."""
    @classmethod
    def from_frame(cls, frame: _FrameLike) -> Topology:
        """Read the bond graph of ``frame``.

        Raises
        ------
        ValueError
            ``frame`` has no atoms, the bonds block lacks
            ``atomi`` / ``atomj``, or a bond names a row outside the frame.
        """
    @property
    def n_atoms(self) -> int: ...
    @property
    def n_bonds(self) -> int: ...
    @property
    def n_angles(self) -> int: ...
    @property
    def n_dihedrals(self) -> int: ...
    @property
    def n_components(self) -> int: ...
    def bonds(self) -> npt.NDArray[np.uint64]:
        """``(n_bonds, 2)``; row ``b`` is bond index ``b``."""
    def nonbonded_pairs(
        self, *, include_disconnected: bool = False
    ) -> tuple[npt.NDArray[np.uint64], ArrayBool]:
        """Return ordered nonbonded pairs and a mask for shortest paths of three bonds."""
    def angles(self) -> npt.NDArray[np.uint64]:
        """``(n_angles, 3)`` unique ``[i, j, k]`` with ``i < k``."""
    def dihedrals(self) -> npt.NDArray[np.uint64]:
        """``(n_dihedrals, 4)`` unique ``[i, j, k, l]`` with ``j < k``."""
    def impropers(self) -> npt.NDArray[np.uint64]:
        """``(n, 4)`` ``[center, i, j, k]``, one per atom with exactly three
        neighbours (legs sorted); a four-neighbour centre carries none."""
    def neighbors(self, idx: int) -> list[int]:
        """``IndexError`` for a non-atom index."""
    def degree(self, idx: int) -> int:
        """``IndexError`` for a non-atom index."""
    def neighbor_counts(
        self, selected: Sequence[bool] | ArrayBool | None = None
    ) -> npt.NDArray[np.uintp]:
        """Count selected neighbors of each atom in row order."""
    def are_bonded(self, i: int, j: int) -> bool:
        """``IndexError`` for a non-atom index."""
    def side(self, i: int, j: int) -> npt.NDArray[np.uint64]:
        """Atoms on ``j``'s side of bond ``i``–``j``, ``j`` included, ascending.
        ``IndexError`` for a non-atom index, ``ValueError`` if the two are not
        bonded or the bond lies in a ring."""
    def pairs_block(self) -> Block:
        """The 1–2, 1–3 and 1–4 pairs with columns atomi, atomj and n_bonds."""
    def connected_components(self) -> npt.NDArray[np.uint32]:
        """Per-atom connected-component label, ``0..n_components`` in order
        of each component's first atom."""
    def shortest_path(self, source: int, target: int) -> list[int] | None:
        """Shortest bond path including endpoints, or None between components."""
    def adjacency_matrix(
        self, weights: Sequence[float] | ArrayF | None = None
    ) -> ArrayF:
        """Dense symmetric adjacency in atom order, with optional bond weights."""
    def distance_matrix(self) -> npt.NDArray[np.int64]:
        """A square array of shortest bond counts, −1 across components."""
    def distances(self, source: int) -> npt.NDArray[np.int64]:
        """Bond hops from ``source`` to each atom; ``-1`` across components.
        ``IndexError`` for a non-atom index."""
    def make_whole(self, simbox: Box, xyz: ArrayF) -> ArrayF:
        """``xyz`` with every bonded molecule whole (no bond spans the cell);
        unbonded atoms keep their positions. ``ValueError`` unless
        ``(n_atoms, 3)``."""
    def add_atoms(self, n: int) -> None: ...
    def add_bonds(self, pairs: Sequence[tuple[int, int]]) -> None:
        """Add each bond not already present (either orientation).
        ``IndexError`` for a non-atom endpoint (nothing added)."""
    def del_atom(self, idx: int) -> None:
        """Delete atom ``idx`` and its bonds. ``IndexError`` out of range."""
    def del_atoms(self, idxs: Sequence[int]) -> None:
        """Delete every atom of ``idxs`` and their bonds. ``IndexError`` out
        of range (nothing deleted)."""
    def del_bond(self, idx: int) -> None:
        """Delete bond ``idx``. ``IndexError`` out of range."""
    def del_bonds(self, idxs: Sequence[int]) -> None:
        """Delete every bond of ``idxs``. ``IndexError`` out of range
        (nothing deleted)."""

@final
class BondOrder:
    """The chemical class of a bond, stored under ``keys.BOND_TYPE`` as its
    code (``int(member)``): ``Unknown`` 0, ``Single`` 1, ``Double`` 2,
    ``Triple`` 3, ``Aromatic`` 4."""

    Unknown: ClassVar[BondOrder]
    Single: ClassVar[BondOrder]
    Double: ClassVar[BondOrder]
    Triple: ClassVar[BondOrder]
    Aromatic: ClassVar[BondOrder]
    @property
    def code(self) -> int: ...
    @staticmethod
    def from_code(code: int) -> BondOrder: ...
    def is_aromatic(self) -> bool: ...
    def implied_number(self) -> BondNumber | None: ...
    def __int__(self) -> int: ...

@final
class BondNumber:
    """The integer bond number of a localized (Kekulé) structure, stored
    under ``keys.BOND_NUMBER`` as its code: ``Unknown`` 0, ``Single`` 1,
    ``Double`` 2, ``Triple`` 3, ``Quadruple`` 4."""

    Unknown: ClassVar[BondNumber]
    Single: ClassVar[BondNumber]
    Double: ClassVar[BondNumber]
    Triple: ClassVar[BondNumber]
    Quadruple: ClassVar[BondNumber]
    @property
    def code(self) -> int: ...
    @staticmethod
    def from_code(code: int) -> BondNumber: ...
    def implied_type(self) -> BondOrder:
        """The class this number implies (``Quadruple`` → ``Double``)."""
    def count(self) -> int:
        """The number as a valence count; ``Unknown`` counts 0."""
    def __int__(self) -> int: ...

@final
class Element:
    """Immutable chemical-element record backed by the Rust periodic table.

    ``Element("C")`` and ``Element(6)`` are the same element: a ``str`` is
    looked up as :meth:`by_symbol` does, an ``int`` as :meth:`by_number` does.
    The frame-level species conversions are the explicit static steps
    :meth:`fill_atomic_numbers` / :meth:`fill_symbols`, and
    :meth:`fill_masses` writes the standard masses.

    Raises
    ------
    TypeError
        ``key`` is neither a ``str`` nor an ``int`` (a ``bool`` included).
    ValueError
        ``key`` names no element.
    """

    def __new__(cls, key: str | int, /) -> Self: ...
    @staticmethod
    def by_symbol(symbol: str) -> Element:
        """The element whose symbol is ``symbol`` (case-insensitive).

        Raises
        ------
        ValueError
            ``symbol`` is no element's symbol (``"*"`` included).
        """
    @staticmethod
    def by_number(z: int) -> Element:
        """The element whose atomic number is ``z`` (``1..=118``).

        Raises
        ------
        TypeError
            ``z`` is a ``bool``.
        ValueError
            ``z`` is outside ``1..=118`` (``0``, the wildcard, names none).
        """
    @staticmethod
    def fill_atomic_numbers(frame: Frame) -> None:
        """Write ``atoms.atomic_number`` from the ``atoms.element`` symbols,
        in place (``"*"`` is 0).

        Raises
        ------
        ValueError
            no ``atoms`` block, no string ``element`` column, or a symbol
            that is no element (names the row).
        """
    @staticmethod
    def fill_symbols(frame: Frame) -> None:
        """Write ``atoms.element`` symbols from ``atoms.atomic_number``, in
        place (0 is ``"*"``).

        Raises
        ------
        ValueError
            no ``atoms`` block, no unsigned ``atomic_number`` column, or a
            number outside ``0..=118`` (names the row).
        """
    @staticmethod
    def fill_masses(frame: Frame) -> None:
        """Write ``atoms.mass`` (amu) from ``atoms.atomic_number``, in place:
        each atom's standard atomic mass; an existing ``mass`` is replaced.

        Raises
        ------
        ValueError
            no ``atoms`` block, no unsigned ``atomic_number`` column, or the
            wildcard 0 / a number outside ``1..=118`` (names the row).
        """
    @property
    def z(self) -> int: ...
    @property
    def name(self) -> str: ...
    @property
    def symbol(self) -> str: ...
    @property
    def mass(self) -> float: ...
    @property
    def vdw(self) -> float: ...
    @property
    def covalent(self) -> float: ...
    def __reduce__(self) -> tuple[Callable[[int], Element], tuple[int]]: ...

class UnitsError(ValueError): ...

class SmilesError(ValueError):
    """Raised when a SMILES / SMARTS / CGsmiles string is refused.

    Subclasses ``ValueError``; ``str(e)`` is the message the Rust error
    renders, caret line included. The four attributes are set on every
    instance.

    Attributes
    ----------
    kind : str
        Variant name of the rule that was broken, payload dropped —
        ``"UnclosedBranch"``, ``"UnexpectedEnd"``, ``"CgNotExpandable"``, ...
    span : tuple[int, int]
        Byte range of the offending text within ``input``; the end is clamped
        to ``len(input)``, since the scanner reports end-of-input one byte
        past the text.
    input : str
        The offending string, empty for errors raised past the parser (the
        expansion and emit stages are handed an IR, not the text).
    notation : str
        Which notation was being read or written: ``"smiles"``, ``"smarts"``,
        ``"cgsmiles"``, ``"psmiles"`` or ``"bigsmiles"``.
    """

    kind: str
    span: tuple[int, int]
    input: str
    notation: str

class Unit:
    def __new__(
        cls,
        factor: float,
        offset: float,
        dimension: tuple[int, int, int, int, int, int, int],
        name: str,
    ) -> Self: ...
    @property
    def dimension(self) -> tuple[int, int, int, int, int, int, int]: ...
    def is_affine(self) -> bool: ...
    def factor_to(self, other: Unit) -> float: ...
    def __rmul__(self, value: float, /) -> Quantity: ...
    def __mul__(self, value: float, /) -> Quantity: ...

class Quantity:
    def __new__(cls, value: float, unit: Unit) -> Self: ...
    @property
    def value(self) -> float: ...
    @property
    def unit(self) -> Unit: ...
    def to(self, target: Unit | str) -> Quantity: ...
    def to_base_units(self) -> Quantity: ...
    def __add__(self, rhs: Quantity, /) -> Quantity: ...
    def __radd__(self, value: Quantity, /) -> Quantity: ...
    def __sub__(self, rhs: Quantity, /) -> Quantity: ...
    def __rsub__(self, value: Quantity, /) -> Quantity: ...
    def __mul__(self, rhs: Quantity | float, /) -> Quantity: ...
    def __rmul__(self, lhs: float, /) -> Quantity: ...
    def __truediv__(self, rhs: Quantity | float, /) -> Quantity: ...
    def __rtruediv__(self, value: float, /) -> Quantity: ...

class UnitPreset:
    def __new__(cls, name: str) -> Self: ...
    @staticmethod
    def names() -> list[str]:
        """Every registered preset name, sorted (the LAMMPS styles,
        ``openmm``, and any :meth:`register` added)."""
    @staticmethod
    def register(
        name: str,
        units: Mapping[str, str],
        *,
        boltzmann: float,
        coulomb: float,
        overwrite: bool = False,
    ) -> UnitPreset:
        """Register a preset (one unit expression per each of the ten
        dimensions, plus its two constants) process-wide and return it.
        Raises ``ValueError`` for a missing/unknown dimension or a taken
        name without ``overwrite``."""
    @property
    def name(self) -> str: ...
    def boltzmann(self) -> float: ...
    def coulomb(self) -> float: ...
    def mass(self) -> str: ...
    def length(self) -> str: ...
    def time(self) -> str: ...
    def energy(self) -> str: ...
    def temperature(self) -> str: ...
    def charge(self) -> str: ...
    def pressure(self) -> str: ...
    def velocity(self) -> str: ...
    def force(self) -> str: ...
    def density(self) -> str: ...

class UnitRegistry:
    def __new__(
        cls,
        definitions: list[
            tuple[
                str,
                list[str],
                str,
                float,
                float,
                tuple[int, int, int, int, int, int, int],
                bool,
            ]
        ]
        | None = None,
        *,
        empty: bool = False,
    ) -> Self: ...
    def factor(self, from_unit: str, to_unit: str) -> float: ...
    def parse(self, expression: str) -> Unit: ...
    def quantity(self, value: float, expression: str) -> Quantity: ...
    def define(
        self,
        name: str,
        factor: float,
        dimension: tuple[int, int, int, int, int, int, int],
        *,
        aliases: list[str] = ...,
        symbol: str | None = None,
        offset: float = 0.0,
        prefixable: bool = False,
    ) -> None: ...
    def define_lj_sigma(self, sigma: Quantity) -> None:
        """Define the reduced-LJ length unit ``lj_sigma`` alone.

        Raises
        ------
        UnitsError
            ``sigma`` is not a finite positive length, or
            ``lj_sigma`` is already defined.
        """
    def define_lj_units(
        self, mass: Quantity, sigma: Quantity, epsilon: Quantity
    ) -> None: ...

class FragmentScaling:
    def __new__(
        cls,
        name: str,
        q: float,
        mu: float,
        alpha: float,
        polarizable: bool = False,
    ) -> Self: ...
    @property
    def name(self) -> str: ...
    @property
    def q(self) -> float: ...
    @property
    def mu(self) -> float: ...
    @property
    def alpha(self) -> float: ...
    @property
    def polarizable(self) -> bool: ...
    def k_ij(self, other: FragmentScaling, r: float) -> float: ...

class ClpolScaling:
    """CL&Pol's SAPT-derived Lennard-Jones scaling: its fragment table (CL&Pol's
    own when ``fragments`` is ``None``) and whether it scales σ."""

    def __new__(
        cls,
        fragments: dict[str, FragmentScaling] | None = None,
        *,
        scale_sigma: bool = False,
    ) -> Self: ...
    @property
    def fragments(self) -> dict[str, FragmentScaling]: ...
    @property
    def scale_sigma(self) -> bool: ...
    def apply(
        self,
        ff: ForceField,
        fragment_atoms: dict[
            str, tuple[list[str], list[tuple[float, float, float]], list[float]]
        ],
    ) -> ForceField: ...

class MolGraph:
    """Domain-agnostic ECS *world* with ``int`` handles.

    Nodes and relations are stable opaque ``int`` handles (generational
    slotmap keys); deleting one never invalidates another and a stale handle
    raises. Node fields live in aligned columns addressed by convention keys
    (see :data:`keys`); ``column`` exposes a zero-copy numpy view. Topology is
    a kind-tagged relation API (``register_kind`` / ``add_relation`` / …).

    :class:`Atomistic` and :class:`CoarseGrain` are not ``MolGraph``\\ s: they
    hold their own typed graph and speak only its vocabulary.

    Pickles by content: a restored world has fresh handles in the same row
    order.
    """

    def __init__(self) -> None: ...
    def __reduce__(self) -> tuple[type, tuple[()], tuple[Any, ...]]: ...
    def __setstate__(self, state: tuple[Any, ...]) -> None: ...
    # --- nodes ---
    def add_node(self, **props: PropValue) -> int:
        """Add a node carrying ``props``; returns its handle.

        Raises
        ------
        TypeError
            a value that is not a bool, int, float or str.
        ValueError
            a value contradicts its column's type; the world is unchanged.
        """
    def del_node(self, node: int) -> None:
        """Delete ``node`` and every relation touching it."""
    def del_nodes(self, nodes: Sequence[int]) -> None:
        """Delete every node of ``nodes`` and every relation touching one;
        atomic (nothing is deleted on an error)."""
    def get_node(self, node: int) -> dict[str, PropValue]:
        """Every field of ``node``, as a new dict."""
    def set_node(self, node: int, key: ColumnKey, value: PropValue) -> None: ...
    def clear_node(self, node: int, key: ColumnKey) -> None:
        """Clear one field (no-op if absent)."""
    def node_ids(self) -> list[int]:
        """All live node handles, in row order."""
    @property
    def n_nodes(self) -> int: ...
    # --- relations (generic, kind-tagged) ---
    def register_kind(self, kind: str, arity: int) -> None: ...
    def kinds(self) -> list[str]: ...
    def kind_arity(self, kind: str) -> int: ...
    def add_relation(
        self, kind: str, nodes: Sequence[int], /, **props: PropValue
    ) -> int:
        """Add a relation of ``kind`` over node handles, carrying ``props``;
        returns its handle.

        Raises
        ------
        TypeError
            a value that is not a bool, int, float or str.
        ValueError
            an unregistered kind, a wrong endpoint count, a stale endpoint,
            or a value that contradicts its column's type; the world is
            unchanged.
        """
    def get_relation(
        self, kind: str, rel: int
    ) -> tuple[list[int], dict[str, PropValue]]:
        """Relation ``rel`` of ``kind``: its endpoint handles and a new dict
        of its fields."""
    def incident_relations(self, node: int, kind: str) -> list[tuple[int, int]]: ...
    def set_relation_prop(
        self, kind: str, rel: int, key: str, value: PropValue
    ) -> None: ...
    def clear_relation_prop(self, kind: str, rel: int, key: str) -> None: ...
    def del_relation(self, kind: str, rel: int) -> None: ...
    def del_relations(self, kind: str, rels: Sequence[int]) -> None:
        """Delete every relation of ``rels``; atomic."""
    def n_relations(self, kind: str) -> int: ...
    def relation_ids(self, kind: str) -> list[int]: ...
    # --- columns ---
    def column(self, key: ColumnKey) -> npt.NDArray[Any]:
        """Column ``key`` over every node, typed as the field. Always a copy:
        writing to it leaves the graph alone (use ``set_node``), and it stays
        valid when the graph is mutated afterwards. ``KeyError`` when any node
        lacks the field — never zero-filled."""
    def columns(self) -> list[str]:
        """Names of every field column registered on the node table."""
    def validity(self, key: ColumnKey) -> ArrayBool: ...
    def adopt(self, other: MolGraph) -> None:
        """Move ``other``'s storage into this world (handles kept); ``other``
        is left empty."""
    # --- ports ---
    @property
    def n_ports(self) -> int: ...
    def link(self, a: int, b: int) -> int:
        """Join port ``a`` to port ``b``: delete both leaving groups, fold
        their charge (e) onto the anchors, bond the anchors with the port
        order. Returns the new bond handle.

        Raises
        ------
        ValueError
            a handle naming no live port, a stale or incompatible port pair,
            a shared anchor, anchors already bonded, or overlapping leaving
            groups; the world is unchanged.
        """
    def inherit_frag_ids(self) -> int: ...

class Atomistic:
    """All-atom molecular graph.

    ``Atomistic(**props)`` — the keywords are :attr:`props`. Every atom,
    bond, angle, dihedral, improper, port and term is a live view (an
    :class:`Atom`, a :class:`Bond`, …); a view's mapping is the one door to
    its fields (``atom["x"] = 1.0``, ``del bond["k"]``). Every atom carries a
    valid ``atomic_number`` (0..=118, 0 = wildcard): an add, a write or an
    unpickle that would break that raises. Copy with ``copy.copy`` /
    ``copy.deepcopy`` (handles preserved). Subclassable.
    """

    def __new__(cls, **props: Any) -> Self: ...
    def __reduce__(self) -> tuple[type, tuple[()], tuple[Any, ...]]: ...
    def __setstate__(self, state: tuple[Any, ...]) -> None: ...
    def __copy__(self) -> Self: ...
    def __deepcopy__(self, _memo: dict[int, Any], /) -> Self: ...
    @property
    def props(self) -> dict[str, Any]:
        """Whole-graph annotations; carried by copies, pickles and every graph
        derived from this one."""
    # --- atoms ---
    @property
    def atoms(self) -> Refs[Atom]: ...
    def atomic_numbers(self) -> ArrayU8:
        """Return the atomic numbers in row order."""
    def clear_atom_property(self, key: str) -> None:
        """Clear a named optional property on all atoms."""
    def covalent_radii(self) -> ArrayF:
        """Positive covalent radii in ångströms in atom-table order."""
    def formal_charges(self) -> ArrayI32:
        """Return integer formal charges in row order, with zero for absent charges."""
    def net_formal_charge(self) -> int:
        """Sum formal charges in units of the elementary charge."""
    def assign_connectivity(self, topology: Topology) -> None:
        """Assign single bonds to an unbonded molecule in topology order."""
    def topology(self) -> Topology:
        """Copy the bond graph in atom-table order, independent of later edits."""
    @property
    def n_atoms(self) -> int: ...
    @overload
    def add_atom(self, *, kind: None = None, **props: PropValue) -> Atom: ...
    @overload
    def add_atom[S: VirtualSite](self, *, kind: type[S], **props: PropValue) -> S: ...
    def del_atom(self, atom: Atom) -> None:
        """Delete ``atom`` and every relation touching it."""
    def del_atoms(self, atoms: Iterable[Atom]) -> None:
        """Delete every atom of ``atoms`` and every relation touching one;
        atomic."""
    # --- bonds ---
    @property
    def bonds(self) -> Refs[Bond]: ...
    @property
    def n_bonds(self) -> int: ...
    def add_bond(self, a: Atom, b: Atom, /, **props: PropValue) -> Bond:
        """Add a bond; with no ``bond_type`` in ``props`` it is a single bond."""
    def del_bond(self, bond: Bond) -> None: ...
    def del_bonds(self, bonds: Iterable[Bond]) -> None: ...
    def set_bond_class(
        self, bond: Bond, bond_type: BondOrder, bond_number: BondNumber
    ) -> None:
        """Set a bond's chemical class and its localized bond number together
        — the one door that writes ``bond_type`` / ``bond_number``."""
    def bond_between(self, a: Atom, b: Atom) -> Bond | None: ...
    @overload
    def neighbors(
        self,
        node: Atom,
        *,
        ports: Literal[False] = False,
        terms: Literal[False] = False,
    ) -> list[tuple[Atom, Bond]]: ...
    @overload
    def neighbors(
        self, node: Atom, *, ports: bool = ..., terms: bool = ...
    ) -> list[tuple[str, Atom, Any]]: ...
    def topo_distances(
        self, atom: Atom, max_hops: int | None = None
    ) -> list[tuple[Atom, int]]: ...
    # --- angles / dihedrals / impropers ---
    @property
    def angles(self) -> Refs[Angle]: ...
    @property
    def n_angles(self) -> int: ...
    def add_angle(self, a: Atom, b: Atom, c: Atom, /, **props: PropValue) -> Angle: ...
    def del_angle(self, relation: Angle) -> None: ...
    def del_angles(self, relations: Iterable[Angle]) -> None: ...
    @property
    def dihedrals(self) -> Refs[Dihedral]: ...
    @property
    def n_dihedrals(self) -> int: ...
    def add_dihedral(
        self, a: Atom, b: Atom, c: Atom, d: Atom, /, **props: PropValue
    ) -> Dihedral: ...
    def del_dihedral(self, relation: Dihedral) -> None: ...
    def del_dihedrals(self, relations: Iterable[Dihedral]) -> None: ...
    @property
    def impropers(self) -> Refs[Improper]: ...
    @property
    def n_impropers(self) -> int: ...
    def add_improper(
        self, a: Atom, b: Atom, c: Atom, d: Atom, /, **props: PropValue
    ) -> Improper: ...
    def del_improper(self, relation: Improper) -> None: ...
    def del_impropers(self, relations: Iterable[Improper]) -> None: ...
    def generate_topology(
        self,
        gen_angle: bool = True,
        gen_dihedral: bool = True,
        gen_improper: bool = False,
        gen_pairs: bool = True,
        clear_existing: bool = False,
    ) -> tuple[int, int, int, int]: ...
    # --- terms (every other relation block) ---
    def declare_term(self, block: str, arity: int) -> None:
        """Declare a term block the Frame schema does not define."""
    def add_term(
        self, block: str, atoms: Iterable[Atom], /, **props: PropValue
    ) -> RelationRef:
        """Add a row to the term block ``block`` (``cmaps``, ``pairs``, …)
        over ``atoms``; a block with typed methods is refused."""
    def del_term(self, term: RelationRef) -> None: ...
    def del_terms(self, terms: Iterable[RelationRef]) -> None:
        """Delete terms of ONE block; atomic."""
    def terms(self, block: str) -> Refs[RelationRef]: ...
    def n_terms(self, block: str) -> int: ...
    def term_blocks(self) -> list[str]: ...
    # --- ports ---
    @property
    def ports(self) -> Refs[Port]:
        """Live ports in table row order, indexed from zero. Conformation
        and copying preserve the correspondence; deleting ports may reorder
        rows. Do not change template ports after constructing a connection
        plan that refers to their ordinals."""
    @property
    def n_ports(self) -> int: ...
    def add_port(
        self,
        anchor: Atom,
        handle_atom: Atom,
        /,
        kind: str,
        label: str = "",
        order: int = 1,
    ) -> Port:
        """Record a descriptor (``"$"``, ``"<"``, ``">"``, ``"!"``) on the
        ``(anchor, handle_atom)`` valence.

        Raises
        ------
        ValueError
            an endpoint of another graph, an unknown glyph,
            ``handle_atom`` not bonded to ``anchor``, an indefinite order,
            or a valence that already carries a port.
        """
    def del_port(self, port: Port) -> None: ...
    def del_ports(self, ports: Iterable[Port]) -> None: ...
    def port_on(self, anchor: Atom, handle_atom: Atom) -> Port | None: ...
    def leaving_group(self, port: Port) -> list[Atom]: ...
    def link(self, a: Port, b: Port) -> Junction:
        """Join port ``a`` to port ``b``: delete both leaving groups, fold
        their charge (e) onto the anchors, bond the anchors with the port
        order; returns the ``Junction`` (the new bond, the anchors, the
        folds). The graph is unchanged on a refusal (``ValueError``)."""
    def inherit_frag_ids(self) -> int: ...
    # --- geometry ---
    def translate(self, delta: Sequence[float] | ArrayF) -> None: ...
    def rotate(
        self,
        axis: Sequence[float] | ArrayF,
        angle: float,
        about: Sequence[float] | ArrayF | None = None,
    ) -> None: ...
    def scale(
        self,
        factor: Sequence[float] | ArrayF,
        about: Sequence[float] | ArrayF | None = None,
    ) -> None: ...
    def center(self, nodes: Iterable[Atom]) -> ArrayF:
        """Mass-weighted centre (Å) of ``nodes``, a float64 ``(3,)`` array."""
    @property
    def coords(self) -> ArrayF:
        """Every atom's position, ``(N, 3)`` float64 (Å), in atom row order
        (a copy). Assigning an ``(N, 3)`` array writes every atom's
        ``x`` / ``y`` / ``z``.

        Raises
        ------
        ValueError
            reading, an atom without ``x``, ``y`` or ``z``; assigning, an
            array that is not ``(N, 3)`` (nothing is written).
        """
    @coords.setter
    def coords(self, value: npt.ArrayLike) -> None: ...
    @property
    def n_heavy_atoms(self) -> int:
        """Atoms with atomic number above one, excluding every hydrogen
        isotope. A wildcard raises ValueError with its row."""
    def matches_formula(self, formula: str) -> bool:
        """Compare explicit atoms with a simple formula in any element order.

        Each symbol may appear once, with an optional positive decimal count.
        Malformed formulas do not match. Wildcards raise ValueError.
        """
    def formula(self) -> str:
        """Molecular formula in Hill order (``"C2H6O"``, ``"H2O"``).

        Raises
        ------
        ValueError
            an atom is the wildcard (atomic number 0).
        """
    # --- composition ---
    def replicate(
        self,
        template: Self,
        rotations: ArrayF,
        translations: ArrayF,
        frag_ids: ArrayI32 | Sequence[int],
    ) -> Refs[Atom]:
        """Grow this graph by one rigid copy of ``template`` per transform;
        returns the new atoms, copy-major. Atomic."""
    def merge(self, other: Self) -> Refs[Atom]:
        """Merge ``other`` in (emptying it); returns its atoms, now here."""
    def induced_subgraph(
        self, nodes: Iterable[Atom]
    ) -> tuple[Self, dict[Atom, Atom]]: ...
    def extract_subgraph(
        self,
        centers: Iterable[Atom],
        radius: int,
        *,
        regenerate_topology: bool = False,
        max_ring_size: int | None = None,
    ) -> ExtractedSubgraph: ...
    # --- structural graph hash (Weisfeiler-Lehman) ---
    def structural_hash(self) -> int: ...
    def canonical_order(self) -> Refs[Atom]: ...
    def delocalized_order(self) -> Refs[Atom]:
        """Canonical atom order ignoring the phase on aromatic bonds."""
    def is_isomorphic(self, other: Self) -> bool: ...
    # --- frames ---
    def to_frame(self) -> Frame: ...
    @staticmethod
    def from_frame(frame: Frame) -> Atomistic: ...

@final
class Junction:
    """One join ``link`` made: the new bond, the anchors of the two ports in
    the order given, and the leaving-group charge (e) folded onto each
    (``None`` for a side that carried no charges)."""

    @property
    def bond(self) -> Bond: ...
    @property
    def anchors(self) -> tuple[Atom, Atom]: ...
    @property
    def folds(self) -> tuple[float | None, float | None]: ...

class ExtractedSubgraph:
    """Result of :meth:`Atomistic.extract_subgraph` / :meth:`CoarseGrain.extract_subgraph`.

    Nodes are views: a parent node is a view of the graph the ball was cut
    from, a new node one of :attr:`graph`.
    """

    def __new__(
        cls,
        graph: Atomistic | CoarseGrain,
        boundary: list[Any],
        parent_of: dict[Any, Any],
        hops: dict[Any, int],
        node_map: dict[Any, Any],
    ) -> Self: ...
    @property
    def graph(self) -> Atomistic | CoarseGrain: ...
    @property
    def boundary(self) -> list[NodeRef]: ...
    @property
    def parent_of(self) -> dict[NodeRef, NodeRef]: ...
    @property
    def hops(self) -> dict[NodeRef, int]: ...
    @property
    def node_map(self) -> dict[NodeRef, NodeRef]: ...

class CoarseGrain:
    """Coarse-grained molecular graph.

    ``CoarseGrain(**props)`` — the keywords are :attr:`props`. Every bead
    carries a string ``bead_type``. A bead's membership
    (:meth:`set_bead_members`) names nodes of one source graph, the member
    world. Copy with ``copy.copy`` / ``copy.deepcopy``. Subclassable.
    """

    def __new__(cls, **props: Any) -> Self: ...
    def __reduce__(self) -> tuple[type, tuple[()], tuple[Any, ...]]: ...
    def __setstate__(self, state: tuple[Any, ...]) -> None: ...
    def __copy__(self) -> Self: ...
    def __deepcopy__(self, _memo: dict[int, Any], /) -> Self: ...
    @property
    def props(self) -> dict[str, Any]: ...
    # --- beads ---
    @property
    def beads(self) -> Refs[Bead]: ...
    @property
    def n_beads(self) -> int: ...
    def add_bead(self, **props: PropValue) -> Bead: ...
    def del_bead(self, bead: Bead) -> None: ...
    def del_beads(self, beads: Iterable[Bead]) -> None: ...
    def set_bead_members(self, bead: Bead, members: Iterable[NodeRef]) -> None: ...
    def bead_members(self, bead: Bead) -> tuple[NodeRef, ...]: ...
    def beads_of_atom(self, node: NodeRef) -> list[Bead]: ...
    def positions(self, beads: Iterable[Bead]) -> ArrayF: ...
    def axes(self, beads: Iterable[Bead]) -> ArrayF: ...
    def bead_types(self, beads: Iterable[Bead]) -> list[str]: ...
    # --- bonds ---
    @property
    def bonds(self) -> Refs[CgBond]: ...
    @property
    def n_bonds(self) -> int: ...
    def add_bond(self, a: Bead, b: Bead, /, **props: PropValue) -> CgBond:
        """Add one connection, including another between the same beads.

        Args:
            a: Source bead.
            b: Destination bead.
            **props: Connection properties. ``src_port`` and ``dst_port``
                are nonnegative integer ordinals in the source and
                destination templates' port tables. Supply both or neither.
                Reversing the endpoints also reverses these two properties.

        Returns:
            The new connection, whose explicit ports Assembler must use.

        Raises:
            ValueError: A property is invalid, including a negative or
                non-integer port ordinal. That the two ordinals come
                together, exist in their templates and accept each other is
                checked by Assembler, which owns the template library.
        """
    def del_bond(self, bond: CgBond) -> None: ...
    def del_bonds(self, bonds: Iterable[CgBond]) -> None: ...
    @overload
    def neighbors(
        self,
        node: Bead,
        *,
        ports: Literal[False] = False,
        terms: Literal[False] = False,
    ) -> list[tuple[Bead, CgBond]]: ...
    @overload
    def neighbors(
        self, node: Bead, *, ports: bool = ..., terms: bool = ...
    ) -> list[tuple[str, Bead, Any]]: ...
    # --- ports ---
    @property
    def ports(self) -> Refs[Port]:
        """Live ports in table row order, indexed from zero. Conformation
        and copying preserve the correspondence; deleting ports may reorder
        rows. Do not change template ports after constructing a connection
        plan that refers to their ordinals."""
    @property
    def n_ports(self) -> int: ...
    def add_port(
        self,
        anchor: Bead,
        handle_atom: Bead,
        /,
        kind: str,
        label: str = "",
        order: int = 1,
    ) -> Port: ...
    def del_port(self, port: Port) -> None: ...
    def del_ports(self, ports: Iterable[Port]) -> None: ...
    def port_on(self, anchor: Bead, handle_atom: Bead) -> Port | None: ...
    def leaving_group(self, port: Port) -> list[Bead]: ...
    def link(self, a: Port, b: Port) -> Junction: ...
    def inherit_frag_ids(self) -> int: ...
    # --- geometry ---
    def translate(self, delta: Sequence[float] | ArrayF) -> None: ...
    def rotate(
        self,
        axis: Sequence[float] | ArrayF,
        angle: float,
        about: Sequence[float] | ArrayF | None = None,
    ) -> None: ...
    def scale(
        self,
        factor: Sequence[float] | ArrayF,
        about: Sequence[float] | ArrayF | None = None,
    ) -> None: ...
    def center(self, nodes: Iterable[Bead]) -> ArrayF: ...
    @property
    def coords(self) -> ArrayF:
        """Every bead's position, ``(N, 3)`` float64 (Å), in bead row order
        (a copy); assigning an ``(N, 3)`` array writes them all."""
    @coords.setter
    def coords(self, value: npt.ArrayLike) -> None: ...
    # --- composition ---
    def replicate(
        self,
        template: Self,
        rotations: ArrayF,
        translations: ArrayF,
        frag_ids: ArrayI32 | Sequence[int],
    ) -> Refs[Bead]: ...
    def merge(self, other: Self) -> Refs[Bead]: ...
    def induced_subgraph(
        self, nodes: Iterable[Bead]
    ) -> tuple[Self, dict[Bead, Bead]]: ...
    def extract_subgraph(
        self, centers: Iterable[Bead], radius: int
    ) -> ExtractedSubgraph: ...
    # --- structural graph hash (Weisfeiler-Lehman) ---
    def structural_hash(self) -> int: ...
    def canonical_order(self) -> Refs[Bead]: ...
    def is_isomorphic(self, other: Self) -> bool: ...
    # --- frames ---
    def to_frame(self) -> Frame: ...
    @staticmethod
    def from_frame(frame: Frame) -> CoarseGrain: ...

_TRef = TypeVar("_TRef")

class NodeRef:
    """Live view of one node: its fields as a mapping — the one door to read
    (``view[key]``), write (``view[key] = value``) and clear
    (``del view[key]``) them. Made by the graph, never constructed directly;
    interned while alive. A write that would break the graph's invariant (an
    atom's ``atomic_number``, a bead's ``bead_type``) raises ``ValueError``;
    ``None`` is no value (``TypeError``)."""

    @property
    def world(self) -> Atomistic | CoarseGrain: ...
    @property
    def handle(self) -> int: ...
    @property
    def row(self) -> int:
        """Current zero-based table row. Removing entries can change it."""
    @overload
    def __getitem__(self, key: ColumnKey, /) -> PropValue: ...
    @overload
    def __getitem__(self, key: tuple[ColumnKey, ...], /) -> list[PropValue]: ...
    @overload
    def __setitem__(self, key: ColumnKey, value: PropValue, /) -> None: ...
    @overload
    def __setitem__(
        self, key: tuple[ColumnKey, ...], value: Iterable[PropValue], /
    ) -> None: ...
    def __delitem__(self, key: ColumnKey, /) -> None: ...
    def __contains__(self, key: object, /) -> bool: ...
    def __iter__(self) -> Iterator[str]: ...
    def __len__(self) -> int: ...
    def keys(self) -> list[str]: ...
    def values(self) -> list[PropValue]: ...
    def items(self) -> list[tuple[str, PropValue]]: ...
    @overload
    def get(self, key: ColumnKey) -> PropValue | None: ...
    @overload
    def get[T](self, key: ColumnKey, default: T) -> PropValue | T: ...
    def update(
        self,
        *args: Mapping[str, PropValue] | Iterable[tuple[str, PropValue]],
        **kwargs: PropValue,
    ) -> None: ...
    @classmethod
    def _restore(cls, world: Atomistic | CoarseGrain, row: int) -> NodeRef: ...

class Atom(NodeRef): ...
class VirtualSite(Atom): ...
class DrudeParticle(VirtualSite): ...
class MasslessSite(VirtualSite): ...
class Bead(NodeRef): ...

class RelationRef:
    """Live view of one relation (a bond, an angle, a port, a term, …):
    interned endpoint views plus its fields as a mapping, the one door to
    them. Made by the graph, never constructed directly. ``bond_type`` /
    ``bond_number`` are written only by :meth:`Atomistic.set_bond_class`; a
    port's fields are fixed when it is added."""

    @property
    def world(self) -> Atomistic | CoarseGrain: ...
    @property
    def kind(self) -> str: ...
    @property
    def handle(self) -> int: ...
    @property
    def row(self) -> int:
        """Current zero-based table row. Removing entries can change it."""
    @property
    def endpoints(self) -> tuple[NodeRef, ...]: ...
    @overload
    def __getitem__(self, key: ColumnKey, /) -> PropValue: ...
    @overload
    def __getitem__(self, key: tuple[ColumnKey, ...], /) -> list[PropValue]: ...
    @overload
    def __setitem__(self, key: ColumnKey, value: PropValue, /) -> None: ...
    @overload
    def __setitem__(
        self, key: tuple[ColumnKey, ...], value: Iterable[PropValue], /
    ) -> None: ...
    def __delitem__(self, key: ColumnKey, /) -> None: ...
    def __contains__(self, key: object, /) -> bool: ...
    def __iter__(self) -> Iterator[str]: ...
    def __len__(self) -> int: ...
    def keys(self) -> list[str]: ...
    def values(self) -> list[PropValue]: ...
    def items(self) -> list[tuple[str, PropValue]]: ...
    @overload
    def get(self, key: ColumnKey) -> PropValue | None: ...
    @overload
    def get[T](self, key: ColumnKey, default: T) -> PropValue | T: ...
    def update(
        self,
        *args: Mapping[str, PropValue] | Iterable[tuple[str, PropValue]],
        **kwargs: PropValue,
    ) -> None: ...
    @classmethod
    def _restore(
        cls, world: Atomistic | CoarseGrain, kind: str, row: int
    ) -> RelationRef: ...

class Bond(RelationRef):
    @property
    def itom(self) -> Atom: ...
    @property
    def jtom(self) -> Atom: ...

class Angle(RelationRef): ...
class Dihedral(RelationRef): ...
class Improper(Dihedral): ...
class CgBond(RelationRef): ...

class Port(RelationRef):
    @property
    def anchor(self) -> NodeRef: ...
    @property
    def handle_atom(self) -> NodeRef: ...

class Refs[TRef]:
    """Ordered views of one kind of one graph; ``refs["x"]`` is a column.
    Every door that takes several nodes or relations takes a ``Refs`` too."""

    def __len__(self) -> int: ...
    @overload
    def __getitem__(self, key: int, /) -> TRef: ...
    @overload
    def __getitem__(self, key: slice, /) -> Refs[TRef]: ...
    @overload
    def __getitem__(self, key: str | tuple[str, ...], /) -> npt.NDArray[Any]: ...
    def __iter__(self) -> Iterator[TRef]: ...
    def __contains__(self, item: object, /) -> bool: ...
    @classmethod
    def _restore(
        cls, world: Atomistic | CoarseGrain, kind: str | None, rows: list[int]
    ) -> Refs[Any]: ...

class op:
    """``molrs::op`` — superposition, centroids and NeRF placement.

    Superposition finds the rotation ``R`` and translation ``t`` that best lay
    matched points ``reference[i]`` onto ``target[i]`` (weighted least
    squares, Horn's quaternion method).
    Coordinates are in the caller's length unit (Å in molrs).
    ``DEFAULT_GAP_TOL`` is the default ``gap_tol``: below this scale-free
    eigen-gap the rotation is reported ``"spin"`` (under-determined).
    """

    DEFAULT_GAP_TOL: float

    class Superposition:
        """Best-fit proper rigid motion ``target ≈ rotation @ reference +
        translation`` from :func:`molpy.op.superpose`. Frozen."""

        @property
        def rotation(self) -> ArrayF:
            """Shape ``(3, 3)``, a proper rotation (determinant +1)."""
        @property
        def translation(self) -> ArrayF:
            """Shape ``(3,)``, in the coordinates' length unit (Å)."""
        @property
        def rmsd(self) -> float:
            """Weighted root-mean-square deviation of the fit, in the
            coordinates' length unit (Å)."""
        @property
        def singular_values(self) -> ArrayF:
            """Descending singular values of the weighted cross-covariance sum."""
        @property
        def rho(self) -> float:
            """Scale-free eigen-gap (dimensionless); 0 when ``freedom == "free"``."""
        @property
        def center(self) -> ArrayF:
            """Weighted target centroid (Å): the point a spin axis passes through."""
        @property
        def freedom(self) -> Literal["unique", "spin", "free"]:
            """``"unique"``; ``"spin"`` (rotation about :attr:`axis` is
            undetermined); ``"free"`` (no rotation determined, ``rotation`` is
            the identity)."""
        @property
        def axis(self) -> ArrayF | None:
            """The unit spin axis; ``None`` unless ``freedom == "spin"``."""

    @staticmethod
    def superpose(
        reference: ArrayF,
        target: ArrayF,
        weights: ArrayF | None = None,
        *,
        gap_tol: float = ...,
    ) -> Superposition:
        """Best-fit proper rigid motion mapping ``reference`` onto ``target``
        (both shape ``(k, 3)``); ``weights`` shape ``(k,)``, uniform when
        omitted, zero-weight points dropped.

        Raises
        ------
        ValueError
            a shape other than ``(k, 3)``, a length mismatch, a
            negative or non-finite weight, a non-finite coordinate, or no
            positive weight.
        """
    @staticmethod
    def center_points(
        points: ArrayF, weights: ArrayF | None = None
    ) -> tuple[ArrayF, ArrayF]:
        """Center (N, 3) or (frames, N, 3) points and return the points and centers.

        Optional nonnegative weights (N,) apply to every frame.
        """
    @staticmethod
    def force_resultants(positions: ArrayF, forces: ArrayF) -> tuple[ArrayF, ArrayF]:
        """Net forces and torques from matching (..., atoms, 3) arrays.

        Use unwrapped positions relative to the chosen origin.
        """
    @staticmethod
    def radial_frames(
        points: ArrayF, *, atol: float = 1e-10, rtol: float = 1e-10
    ) -> ArrayF:
        """Return column axes (M, 3, 3) for all tied radial and lateral anchors.

        Points are relative to the chosen origin. Both signs of the y axis
        are included, right-handed first.
        """
    @staticmethod
    def centroid(points: ArrayF, weights: ArrayF | None = None) -> ArrayF | None:
        """Weighted centroid ``Σ wᵢ pᵢ / Σ wᵢ`` (uniform weights when
        omitted), in the length unit of ``points`` (Å in molrs); ``None``
        when the lengths differ or the total weight is not positive and
        finite.

        Raises
        ------
        ValueError
            ``points`` is not shape ``(k, 3)`` or ``weights`` is
            not 1-D.
        """
    @staticmethod
    def place_from_internal_coords(
        a: Sequence[float] | ArrayF,
        b: Sequence[float] | ArrayF,
        c: Sequence[float] | ArrayF,
        bond: float,
        angle: float,
        torsion: float,
    ) -> ArrayF:
        """The point ``d`` (shape ``(3,)``) at distance ``bond`` from ``c``,
        with ∠b–c–d ``angle`` and dihedral a–b–c–d ``torsion`` (radians):
        NeRF (Parsons et al. 2005). Collinear ``a, b, c`` give no off-axis
        component."""
    @staticmethod
    def normalize(vector: Sequence[float] | ArrayF) -> ArrayF:
        """Return a unit vector or raise ValueError for an invalid direction."""
    @staticmethod
    def vector_lengths(vectors: ArrayF) -> ArrayF:
        """Lengths of Cartesian vectors with the last dimension removed."""
    @staticmethod
    def cross_products(left: ArrayF, right: ArrayF) -> ArrayF:
        """Cross products of Cartesian vectors, broadcasting the leading axes."""
    @staticmethod
    def normalize_vectors(
        vectors: ArrayF, *, min_length: float = 1e-6
    ) -> tuple[ArrayF, ArrayF]:
        """Return unit vectors and lengths, requiring every length to exceed min_length."""
    @staticmethod
    def bond_frames(
        vectors: ArrayF,
        *,
        bisector: bool = False,
        min_length: float = 1e-6,
        min_direction: float = 1e-6,
    ) -> ArrayF:
        """Give x, y, z as rows for each pair of bonds, using the second bond for x."""
    @staticmethod
    def pyramidal_geometry(
        vectors: ArrayF, *, paired: bool = False, min_length: float = 1e-6
    ) -> tuple[ArrayF, ArrayF]:
        """Return the oriented area vector and mean of the unit endpoints."""
    @staticmethod
    def pyramidal_projection(
        vectors: ArrayF, *, paired: bool = False
    ) -> tuple[ArrayF, ArrayF]:
        """Return the unit normal and signed height of each outward bond triad."""
    @staticmethod
    def orthonormal_frame(
        primary: Sequence[float] | ArrayF, secondary: Sequence[float] | ArrayF
    ) -> ArrayF:
        """Use primary and the orthogonal component of secondary as column axes."""
    @staticmethod
    def principal_axes(
        points: ArrayF, weights: ArrayF | None = None
    ) -> tuple[ArrayF, ArrayF]:
        """Return descending variances and right-handed unit column axes."""
    @staticmethod
    def transform_points(
        points: ArrayF, rotation: ArrayF, translation: Sequence[float] | ArrayF
    ) -> ArrayF:
        """Return a rigid copy of an (N, 3) point array.

        Args:
            points: Coordinates in input order.
            rotation: Proper (3, 3) matrix acting on column vectors.
            translation: Vector added after rotation.

        Raises:
            ValueError: Invalid shape or motion, or a non-finite result.
        """
    @staticmethod
    def reflect_points(
        points: ArrayF,
        normal: Sequence[float] | ArrayF,
        origin: Sequence[float] | ArrayF,
    ) -> ArrayF:
        """Reflect an (N, 3) point array across a plane.

        Args:
            points: Cartesian coordinates in input order.
            normal: Finite nonzero vector perpendicular to the plane.
            origin: Three coordinates of a point in the plane.

        Returns:
            A reflected float64 copy with the same shape and order.

        Raises:
            ValueError: Invalid shape, undefined plane or non-finite result.
        """
    @staticmethod
    def rotvec_to_matrix(vector: Sequence[float] | ArrayF) -> ArrayF:
        """Return the rotation with the given axis and angle in radians.

        Args:
            vector: Three components along the axis. The norm is the angle.

        Returns:
            A (3, 3) float64 matrix, the identity for the zero vector.

        Raises:
            ValueError: The length of the rotation vector is non-finite.
        """
    @staticmethod
    def quat_to_matrix(q: Sequence[float] | ArrayF) -> ArrayF:
        """Return a proper rotation acting on column vectors.

        Args:
            q: Finite, nonzero quaternion in (w, x, y, z) order.

        Returns:
            A (3, 3) float64 matrix.

        Raises:
            ValueError: The quaternion is zero or non-finite.
        """
    @staticmethod
    def axis_angle(axis: Sequence[float] | ArrayF, angle: float) -> ArrayF:
        """The ``(3, 3)`` rotation by ``angle`` radians (right-handed) about
        ``axis`` (Rodrigues); only the direction of ``axis`` matters.

        Raises
        ------
        ValueError
            ``axis`` is zero or either argument is not finite.
        """
    @staticmethod
    def alignment_axis_angle(
        source: Sequence[float] | ArrayF, target: Sequence[float] | ArrayF
    ) -> tuple[ArrayF, float] | None:
        """Unit axis and angle in ``[0, π]`` (radians) turning ``source``
        onto ``target``; ``None`` when they already point the same way or
        either is not a direction."""
    @staticmethod
    def rotation_axis_angle(rotation: ArrayF) -> tuple[ArrayF, float] | None:
        """Unit axis and angle in ``[0, π]`` (radians) of a proper rotation
        matrix, the inverse of :func:`axis_angle`; ``None`` for the identity
        or a non-finite entry.

        Raises
        ------
        ValueError
            ``rotation`` is not shape ``(3, 3)``.
        """
    @staticmethod
    def rotate(
        points: ArrayF,
        axis: npt.ArrayLike,
        angle: float,
        about: npt.ArrayLike | None = None,
    ) -> ArrayF:
        """``points`` (``(k, 3)``) turned by ``angle`` radians about ``axis``,
        pivoting on ``about`` (``None``: the origin). ``ValueError`` for a
        wrong shape, an axis with no direction or a non-finite angle."""
    @staticmethod
    def dihedral(
        a: npt.ArrayLike, b: npt.ArrayLike, c: npt.ArrayLike, d: npt.ArrayLike
    ) -> float:
        """IUPAC dihedral ``a``–``b``–``c``–``d`` in radians, in ``(−π, π]``."""

class SmartsMatch:
    """One SMARTS embedding: the molecule's atoms in query-atom order, and the
    Daylight atom-map projection (``{map_number: Atom}``, empty without map
    labels)."""

    @property
    def atoms(self) -> list[Atom]: ...
    @property
    def mapping(self) -> dict[int, Atom]: ...

class SmartsPattern:
    """Compiled, atom-map-aware SMARTS query over an :class:`Atomistic`.

    Wraps the core Rust SMARTS engine (non-uniquified, RDKit
    ``uniquify=False``). Daylight atom maps (``[C:1]``) add no match
    constraint; a match's :attr:`SmartsMatch.mapping` is its
    ``{map_number: Atom}`` dict.
    """

    def __new__(cls, smarts: str) -> Self: ...
    def has_match(
        self,
        mol: Atomistic,
        *,
        labels: dict[Atom, str] | None = None,
        root: Atom | None = None,
    ) -> bool: ...
    def find_matches(
        self,
        mol: Atomistic,
        *,
        labels: dict[Atom, str] | None = None,
        root: Atom | None = None,
        limit: int | None = None,
    ) -> list[SmartsMatch]:
        """All matches. ``labels`` supplies the ``%LABEL`` context, ``root``
        pins query atom 0, ``limit`` stops after N embeddings.

        Raises
        ------
        ValueError
            A ``labels`` key or ``root`` is an atom of another molecule.
        """
    @property
    def n_query_atoms(self) -> int: ...
    def map_label(self, query_atom: int) -> int | None: ...
    @property
    def max_bond_depth(self) -> int: ...
    @property
    def ring_primitives(self) -> list[tuple[str, int | None]]: ...
    @classmethod
    def from_environment(
        cls,
        mol: Atomistic,
        center: Atom,
        *,
        reach: int = 1,
        atomic_number: bool = True,
        include_degree: bool = True,
        include_h_count: bool = True,
        include_charge: bool = True,
        include_aromatic: bool = True,
        include_ring_membership: bool = False,
        include_ring_size: bool = False,
        include_explicit_h_atoms: bool = False,
        include_bond_orders: bool = True,
        neighbor_style: Literal["chain", "recursive"] = "chain",
        canonical_neighbor_order: bool = True,
    ) -> SmartsPattern:
        """The pattern that states the local environment of ``center`` in
        ``mol`` out to ``reach`` bonds; it matches ``mol`` at ``center``."""
    def __str__(self) -> str:
        """The pattern's SMARTS text."""

class Reaction:
    """Compiled Daylight reaction SMARTS (SMIRKS) transform.

    Parses ``reactants >> products`` (tolerating an ignored ``>agent>`` field),
    derives the graph edit from the atom-map diff, and applies it to one matched
    occurrence in place. Reacting atoms may carry SMARTS queries (RDKit-style);
    only concrete product atoms are addable.
    """

    def __new__(cls, reaction_smarts: str) -> Self: ...
    @property
    def reactant_patterns(self) -> list[SmartsPattern]: ...
    @property
    def forming_bonds(self) -> list[tuple[int, int]]: ...
    def apply(
        self,
        mol: Atomistic,
        binding: dict[int, Atom],
        labels: dict[Atom, str] | None = None,
        refresh: bool = True,
    ) -> list[Atom]:
        """Apply the transform to ``mol`` in place at the occurrence
        ``binding`` (``{map_number: Atom}``) pins; return the surviving
        touched atoms."""
    def apply_many(
        self,
        mol: Atomistic,
        bindings: list[dict[int, Atom]],
        labels: dict[Atom, str] | None = None,
        refresh: bool = True,
    ) -> ReactionBatch:
        """Compile every binding against the intact graph, then apply the
        disjoint transforms as one batch, in place.

        Raises
        ------
        ValueError
            Two bindings resolve the same leaving atom, a binding misses an
            atom map, or an edit is refused.
        """

@final
class ReactionBatch:
    """The result of :meth:`Reaction.apply_many`, one entry per binding."""

    @property
    def touched(self) -> list[list[Atom]]:
        """The surviving touched atoms, as :meth:`Reaction.apply` returns
        them."""
    @property
    def created(self) -> list[list[Atom]]:
        """The atoms the product added, in product creation order."""

@final
class SubgraphMatcher:
    """``molpy.perceive.SubgraphMatcher`` — bead-pattern occurrences in a
    :class:`CoarseGrain`. Beads match on equal ``bead_type``. ``find`` does
    not partition: overlapping groups are all returned. Frozen.
    """

    def __new__(cls, pattern: CoarseGrain) -> Self:
        """Snapshot ``pattern`` (copied; later edits do not affect it).

        Raises
        ------
        TypeError
            ``pattern`` is not a :class:`CoarseGrain`.
        """
    def find(self, target: CoarseGrain) -> list[list[Bead]]:
        """Every induced occurrence, one group of the target's beads per
        distinct bead set, in pattern bead order; ``[]`` when none. Releases
        the GIL.

        Raises
        ------
        TypeError
            ``target`` is not a :class:`CoarseGrain`.
        """

@final
class Coarsener:
    """``molpy.builder.Coarsener`` — node groups of a held source graph
    mapped onto the sites of a new :class:`CoarseGrain`. Frozen.

    Site ``I`` stands for ``groups[I]``: it sits at the group's mass-weighted
    centre (Å; no periodic imaging, so unwrap first), carries the group's
    summed ``mass`` and ``bead_type = names[I]``, and records the group's
    handles as its members. Two sites are bonded once when a source bond
    joins their groups.

    Parameters
    ----------
    source : CoarseGrain or Atomistic
        The graph whose nodes are grouped; held, not copied, and read at each
        :meth:`coarsen` call.

    Raises
    ------
    TypeError
        If ``source`` is neither a :class:`CoarseGrain` nor an
        :class:`Atomistic`.
    """

    def __new__(cls, source: CoarseGrain | Atomistic) -> Self: ...
    def coarsen(
        self, groups: Sequence[Iterable[NodeRef]], names: Sequence[str]
    ) -> CoarseGrain:
        """A new :class:`CoarseGrain` with one site per group, in group
        order; each site's :meth:`~CoarseGrain.bead_members` are its group.
        Releases the GIL.

        Parameters
        ----------
        groups : Sequence[Iterable[Atom | Bead]]
            Disjoint, non-empty node groups of the source (views or ``Refs``).
        names : Sequence[str]
            One site ``bead_type`` per group.

        Returns
        -------
        CoarseGrain
            The sites; empty when ``groups`` is empty.

        Raises
        ------
        ValueError
            If ``groups`` and ``names`` differ in length, a group is empty, a
            node belongs to another graph or is listed twice, or a group has
            no centre (a missing coordinate or mass, a non-positive total
            mass); nodes are named by their handle.
        """

# ---------------------------------------------------------------------------
# Polymer ensembles — generative BigSMILES (molrs::builder::polymer)
# ---------------------------------------------------------------------------

type Measure = Literal["repeat_units", "heavy_atom_mass", "mass"]

class PolymerError(ValueError):
    """Raised when a polymer model is refused or cannot be sampled.

    ``kind`` is the Rust variant name: ``"InvalidParameter"``,
    ``"InvalidFragment"``, ``"InvalidObject"``, ``"InvalidMolecule"``,
    ``"InvalidSystem"`` (the model as built is wrong), ``"Unsized"``,
    ``"Stuck"`` (this sample could not be grown) or ``"Sites"``.
    """

    kind: str

class Distribution:
    """A chain-size distribution of generative BigSMILES, its parameters
    named as the notation writes them. What a drawn value counts is the
    :class:`ChainSize` measure it sits in."""

    @final
    class FlorySchulz(Distribution):
        """``P(k) = a² k (1 − a)^(k − 1)``, ``0 < a < 1``."""

        __match_args__ = ("a",)
        def __new__(cls, a: float) -> Self: ...
        @property
        def a(self) -> float: ...

    @final
    class SchulzZimm(Distribution):
        """Gamma of mean ``mn`` and weight average ``mw``, ``mw > mn > 0``."""

        __match_args__ = ("mw", "mn")
        def __new__(cls, mw: float, mn: float) -> Self: ...
        @property
        def mw(self) -> float: ...
        @property
        def mn(self) -> float: ...

    @final
    class Gauss(Distribution):
        """Normal, ``sigma ≥ 0``."""

        __match_args__ = ("mu", "sigma")
        def __new__(cls, mu: float, sigma: float) -> Self: ...
        @property
        def mu(self) -> float: ...
        @property
        def sigma(self) -> float: ...

    @final
    class Uniform(Distribution):
        """Uniform over ``[low, high]``, ``0 ≤ low ≤ high``."""

        __match_args__ = ("low", "high")
        def __new__(cls, low: float, high: float) -> Self: ...
        @property
        def low(self) -> float: ...
        @property
        def high(self) -> float: ...

    @final
    class LogNormal(Distribution):
        """Log-normal of number average ``mn`` and dispersity ``d > 1``."""

        __match_args__ = ("mn", "d")
        def __new__(cls, mn: float, d: float) -> Self: ...
        @property
        def mn(self) -> float: ...
        @property
        def d(self) -> float: ...

    @final
    class Poisson(Distribution):
        """Poisson of mean ``n > 0``."""

        __match_args__ = ("n",)
        def __new__(cls, n: float) -> Self: ...
        @property
        def n(self) -> float: ...

@final
class ChainSize:
    """Size targets drawn from a :class:`Distribution`, counted in
    ``measure`` (``"repeat_units"``, ``"heavy_atom_mass"`` or ``"mass"``,
    masses in g/mol). ``ValueError`` for parameters out of range."""

    def __new__(cls, distribution: Distribution, measure: Measure) -> Self: ...
    @property
    def distribution(self) -> Distribution: ...
    @property
    def measure(self) -> Measure: ...

@final
class Fragment:
    """One ported template under the name sites refer to it by, with a
    generation weight per port (a float, its reactivity; a list, its pairing
    weight with each port of the stochastic object; ``None``: 1.0 on every
    port)."""

    def __new__(
        cls,
        name: str,
        template: Atomistic,
        weights: Sequence[float | Sequence[float]] | None = None,
    ) -> Self: ...
    @property
    def name(self) -> str: ...
    @property
    def template(self) -> Atomistic:
        """A copy of the ported template."""
    @property
    def n_ports(self) -> int: ...
    @property
    def heavy_atom_mass(self) -> float:
        """Summed non-hydrogen atomic mass, g/mol."""
    @property
    def mass(self) -> float:
        """Mass with every port bonded (heavy atoms plus kept hydrogens),
        g/mol."""

@final
class Terminal:
    """The descriptor at one end of a stochastic object, standing for the
    port of the part on that side (``kind`` ``"$"``, ``"<"`` or ``">"``)."""

    def __new__(
        cls,
        kind: str,
        label: str = "",
        order: int = 1,
        weights: Sequence[float] | None = None,
    ) -> Self: ...
    @property
    def kind(self) -> str: ...
    @property
    def label(self) -> str: ...
    @property
    def order(self) -> int: ...
    @property
    def weights(self) -> list[float] | None: ...

@final
class StochasticObject:
    """Repeat fragments and end groups grown to a size drawn from ``size``,
    entered through ``left`` and left through ``right``; without a ``size``
    it cannot be sampled."""

    def __new__(
        cls,
        repeat_units: Sequence[Fragment],
        end_groups: Sequence[Fragment] = ...,
        *,
        left: Terminal | None = None,
        right: Terminal | None = None,
        size: ChainSize | None = None,
    ) -> Self: ...
    @property
    def repeat_units(self) -> list[Fragment]: ...
    @property
    def end_groups(self) -> list[Fragment]: ...
    @property
    def size(self) -> ChainSize | None: ...

@final
class Molecule:
    """Fixed fragments and stochastic objects joined end to end: a fixed fragment's
    first port takes the part before it and its last port the part after
    it; an object's terminals stand for its neighbours' ports."""

    def __new__(cls, parts: Sequence[Fragment | StochasticObject]) -> Self: ...
    @property
    def parts(self) -> list[Fragment | StochasticObject]: ...
    def library(self) -> dict[str, Atomistic]:
        """Every fragment the molecule may place, by name — the ``Assembler``
        library (add hydrogens and coordinates first)."""
    def sample(self, seed: int) -> CoarseGrain:
        """One sample as a site graph, deterministic in ``seed``."""

class Amount:
    """How much of a :class:`System` one molecule kind makes up, in the
    system's measure."""

    @final
    class Total(Amount):
        """An absolute amount, ``> 0``."""

        __match_args__ = ("value",)
        def __new__(cls, value: float) -> Self: ...
        @property
        def value(self) -> float: ...

    @final
    class Percent(Amount):
        """A share of the whole system, ``0 < percent < 100``."""

        __match_args__ = ("percent",)
        def __new__(cls, percent: float) -> Self: ...
        @property
        def percent(self) -> float: ...

@final
class MoleculeRecord:
    """One sampled molecule: its component and its size."""

    @property
    def component(self) -> int: ...
    @property
    def n_fragments(self) -> int: ...
    @property
    def n_repeat_units(self) -> int: ...
    @property
    def heavy_atom_mass(self) -> float: ...
    @property
    def mass(self) -> float: ...

@final
class SystemSample:
    """Every molecule's sites in one site graph, and a record per molecule
    in site order."""

    @property
    def sites(self) -> CoarseGrain: ...
    @property
    def molecules(self) -> list[MoleculeRecord]: ...

@final
class System:
    """Molecule kinds sampled until each reaches its :class:`Amount` of the
    total, counted in ``measure``."""

    def __new__(
        cls, components: Sequence[tuple[Molecule, Amount]], *, measure: Measure
    ) -> Self: ...
    @property
    def components(self) -> list[tuple[Molecule, Amount]]: ...
    @property
    def measure(self) -> Measure: ...
    def targets(self) -> list[float]:
        """Each component's target, in the system's measure."""
    def library(self) -> dict[str, Atomistic]:
        """Every fragment any molecule may place, by name."""
    def sample(self, seed: int) -> SystemSample:
        """Molecules of each component until it reaches its target,
        deterministic in ``seed``."""

# ---------------------------------------------------------------------------
# Chemical perception — the builder (graph in / graph out, non-mutating)
# ---------------------------------------------------------------------------

@final
class BondOrderSource:
    """``molrs::perceive::BondOrderSource``: where BCC bond types take bond
    orders from — ``Stated`` (the molecule's own) or ``Connectivity`` (judged
    from the connectivity alone, antechamber's ``bondtype -j full``)."""

    Stated: ClassVar[BondOrderSource]
    Connectivity: ClassVar[BondOrderSource]
    def __int__(self) -> int: ...

@final
class UnknownBondPolicy:
    """``molrs::perceive::UnknownBondPolicy``: what a bond with no
    ``bond_type`` counts as for rotatable-bond perception — ``NotRotatable``
    (never guess) or ``AsSingle``."""

    NotRotatable: ClassVar[UnknownBondPolicy]
    AsSingle: ClassVar[UnknownBondPolicy]
    def __int__(self) -> int: ...

@final
class RotatableBond:
    """One rotatable bond ``j``–``k`` with the atoms on its ``k`` side
    (``molrs::perceive::RotatableBond``, as the molecule's atom views)."""

    @property
    def j(self) -> Atom: ...
    @property
    def k(self) -> Atom: ...
    @property
    def downstream(self) -> list[Atom]: ...

@final
class Hybridization:
    """Orbital hybridization returned by ``perceive_hybridizations``."""

    S: ClassVar[Hybridization]
    Sp: ClassVar[Hybridization]
    Sp2: ClassVar[Hybridization]
    Sp3: ClassVar[Hybridization]
    Sp3d: ClassVar[Hybridization]
    Sp3d2: ClassVar[Hybridization]
    Other: ClassVar[Hybridization]

def perceive_atom_features(
    mol: Atomistic,
    elements: Sequence[int],
    *,
    ring_sizes: Sequence[int] | None = None,
    degree_scale: float = 1.0,
    ring_basis: Literal["relevant", "minimum"] = "relevant",
) -> ArrayF:
    """Element, charge, scaled neighbor counts, ring and hybridization features."""

def perceive_bond_features(mol: Atomistic) -> ArrayF:
    """Single, double, triple, aromatic, conjugated and ring flags in bond order."""

def perceive_hybridizations(mol: Atomistic) -> list[Hybridization]:
    """Return one hybridization per atom in atom-table order."""

def perceive_conjugated_bonds(mol: Atomistic) -> list[bool]:
    """Return one conjugation flag per bond in bond-table order."""

def perceive_symmetry_classes(mol: Atomistic) -> list[int]:
    """First row of each atom's isotope-sensitive class, ignoring charge and bond order."""

def perceive_symmetry_ranks(mol: Atomistic) -> list[int]:
    """Dense ranks of the symmetry classes, independent of atom and bond row order."""

def perceive_atom_mappings(
    query: Atomistic,
    target: Atomistic,
    *,
    stereo: bool = True,
    max_matches: int = 1,
) -> list[list[int]]:
    """Bounded whole-graph isomorphisms. Each lists target rows in query order."""

def perceive_atom_orbits(mol: Atomistic, *, stereo: bool = True) -> list[int]:
    """First row of each atom's exact orbit, preserving stereochemistry by default."""

def perceive_connectivity(mol: Atomistic, scale: float) -> Topology:
    """Bond candidates using scaled sums of covalent radii and Cartesian positions."""

def perceive_connectivity_by_count(mol: Atomistic, n_bonds: int) -> Topology:
    """Select the smallest covalent distance ratios and break ties by atom rows."""

def perceive_chemical_classes(mol: Atomistic) -> list[int]:
    """First row of each atom's class, considering charge and bond class."""

def perceive_implicit_hydrogens(mol: Atomistic) -> list[int | None]:
    """Undrawn H per atom, or None where no count can be inferred."""

def perceive_explicit_valences(mol: Atomistic) -> list[int | None]:
    """Sum localized bond numbers, with None for unlocalized atoms."""

def perceive_valence_deficits(mol: Atomistic) -> list[int | None]:
    """Gap from drawn bonds to an allowed valence, negative for excess.

    None indicates an unlocalized bond or an undefined valence model.
    """

def assign_rings(mol: Atomistic) -> None:
    """Write ``is_in_ring`` / ``n_rings`` onto every atom and bond of ``mol``,
    in place."""

def assign_aromaticity(mol: Atomistic, *, reperceive: bool = False) -> None:
    """Bring ``mol`` to the standard aromatic representation, in place:
    ``is_aromatic`` on atoms, ``bond_type`` / ``bond_number`` on bonds."""

def add_hydrogens(mol: Atomistic) -> Atomistic:
    """New graph: ``mol`` plus the hydrogens its open valences imply; ``mol``
    is untouched."""

def validate_stereo(mol: Atomistic, positions: ArrayF | None = None) -> None:
    """Check the declared tetrahedral and E/Z descriptors without changing them.

    Args:
        mol: Molecular graph with explicit stereo labels.
        positions: Optional positions in Å of shape (atoms,3) or (frames,atoms,3).
            Defaults to the graph's positions.

    Raises:
        ValueError: A specified site has missing, degenerate or contradictory coordinates.
    """

def assign_stereo(mol: Atomistic) -> None:
    """Write ``stereo`` onto each perceived stereocentre / bond of ``mol``,
    in place."""

def perceive_rotatable_bonds(
    mol: Atomistic,
    *,
    unknown_bond: UnknownBondPolicy = ...,
) -> list[RotatableBond]:
    """The rotatable bonds of ``mol`` (single, acyclic, both endpoints of
    degree > 1); ``mol`` is untouched. ``unknown_bond`` defaults to
    ``UnknownBondPolicy.NotRotatable``."""

def assign_rotatable_bonds(
    mol: Atomistic,
    *,
    unknown_bond: UnknownBondPolicy = ...,
) -> None:
    """Write ``is_rotatable`` (0/1) onto every bond of ``mol``, in place."""

def assign_bond_orders(mol: Atomistic) -> None:
    """Write antechamber's Kekulé structure, judged from the connectivity
    (``bond_number`` / ``bond_type``), onto ``mol``, in place."""

def assign_lewis_structure(mol: Atomistic, *, charge: int) -> None:
    """Assign closed-shell localized bonds and formal charges on a fully drawn graph."""

def assign_kekule_bond_orders(mol: Atomistic) -> bool:
    """Give every aromatic bond of ``mol`` a legal localized ``bond_number``,
    in place; ``False`` (and nothing changed) when no legal assignment
    exists."""

def assign_bcc_bond_types(mol: Atomistic, source: BondOrderSource) -> None:
    """Write ``bcc_bond_type`` onto every bond of ``mol``, in place, from the
    bond orders ``source`` names."""

def assign_equivalence_classes(mol: Atomistic) -> None:
    """Write ``equiv_class`` onto every atom of ``mol`` (antechamber
    ``-eq 1``), in place."""

def assign_symmetry_classes(mol: Atomistic) -> None:
    """Write ``symmetry_class`` onto every atom of ``mol``, in place: the
    index of the first atom of its topological class (bond orders and formal
    charges erased)."""

def assign_small_rings(mol: Atomistic, max_ring_size: int) -> None:
    """Write ``small_ring_size`` onto every atom and bond of ``mol``, in
    place: atoms in the smallest ring of at most ``max_ring_size`` atoms
    through it (every simple cycle, not only the SSSR's), ``0`` for none."""

def perceive_linear_dihedrals(mol: Atomistic) -> list[list[Atom]]:
    """The dihedrals of ``mol`` whose second or third atom is a linear centre,
    as lists of four atom views; ``mol`` is untouched."""

def remove_hydrogens(mol: Atomistic) -> Atomistic:
    """Remove terminal hydrogen atoms in a copy, preserving port handles."""

def perceive_scaffold_signature(
    mol: Atomistic, *, acyclic_heavy: bool = False
) -> tuple[list[tuple[int, int, bool]], list[tuple[int, int, int]]]:
    """Canonical element, charge, aromaticity and bond-class rows of the scaffold."""

def perceive_scaffold(mol: Atomistic) -> list[Atom]:
    """Bemis–Murcko scaffold in atom order. Acyclic molecules return an empty list."""

def perceive_relevant_rings(mol: Atomistic) -> RingSet:
    """All cycles belonging to any minimum cycle basis."""

def perceive_rings(mol: Atomistic) -> RingSet:
    """The SSSR rings of ``mol`` as a :class:`RingSet`; ``mol`` is untouched."""

# ---------------------------------------------------------------------------
# Frame vocabulary (molpy.core.keys / molpy.core.schema, mirrors
# molrs::core::keys / molrs::core::schema)
# ---------------------------------------------------------------------------

class keys:
    """``molpy.core.keys``: the canonical column and frame-meta names,
    projected from the Rust key tables; ordered groups are lists."""

    H_COUNT: keys.Key
    ISOTOPE: keys.Key
    IS_AROMATIC: keys.Key
    STEREO: keys.Key
    @final
    class Key:
        """A canonical name; ``str(key)`` / ``.key`` is the plain string."""

        @property
        def key(self) -> str: ...
        def __hash__(self) -> int: ...

    ALTLOC: Key
    ANGLE_TYPE_LABELS: Key
    ATOMI: Key
    ATOMIC_NUMBER: Key
    ATOMJ: Key
    ATOMK: Key
    ATOML: Key
    ATOMM: Key
    ATOM_MAP: Key
    ATOM_TYPE_LABELS: Key
    AXIS: list[Key]
    AXIS_X: Key
    AXIS_Y: Key
    AXIS_Z: Key
    BEAD_TYPE: Key
    BOND_NUMBER: Key
    BOND_TYPE: Key
    BOND_TYPE_LABELS: Key
    B_FACTOR: Key
    CHAIN: Key
    CHARGE: Key
    CMAP_TYPE_LABELS: Key
    COORDS: list[Key]
    DIHEDRAL_TYPE_LABELS: Key
    DIPOLE: list[Key]
    DST_PORT: Key
    ELEMENT: Key
    ENDPOINTS: list[Key]
    EXCLUDE_14: Key
    FORCES: list[Key]
    FORMAL_CHARGE: Key
    FREE: Key
    FX: Key
    FY: Key
    FZ: Key
    HETERO: Key
    IBEAD: Key
    ICODE: Key
    ID: Key
    IMAGES: list[Key]
    IMPROPER_TYPE_LABELS: Key
    IX: Key
    IY: Key
    IZ: Key
    MASS: Key
    MOL_ID: Key
    MUX: Key
    MUY: Key
    MUZ: Key
    N_BONDS: Key
    NAME: Key
    OCCUPANCY: Key
    QUAT: list[Key]
    QUATI: Key
    QUATJ: Key
    QUATK: Key
    QUATW: Key
    RES_ID: Key
    RES_NAME: Key
    SECONDARY_STRUCTURE: Key
    SPACE_GROUP: Key
    SRC_PORT: Key
    STYLE: Key
    SYMOPS: Key
    TINKER_TYPE: Key
    TYPE: Key
    TYPE_ID: Key
    UNITS: Key
    VELOCITIES: list[Key]
    VX: Key
    VY: Key
    VZ: Key
    X: Key
    Y: Key
    Z: Key
    # Molecular-graph keys.
    BCC_BOND_TYPE: Key
    BEAD_ATOMS: Key
    EQUIV_CLASS: Key
    FRAG_ID: Key
    PORTS: Key
    REACT_ID: Key
    VSITE: Key
    # LAMMPS frame-meta keys.
    LAMMPS_COEFFS_TEXT: Key
    LAMMPS_UNITS: Key
    LAMMPS_TYPE_MASSES: Key
    # Thermodynamic quantities: thermo-table columns and native MD frame meta.
    STEP: Key
    TIME: Key
    TEMPERATURE: Key
    POTENTIAL_ENERGY: Key
    KINETIC_ENERGY: Key
    TOTAL_ENERGY: Key
    CONSERVED_ENERGY: Key
    ENTHALPY: Key
    PRESSURE: Key
    VOLUME: Key
    DENSITY: Key

class constants:
    """``molpy.core.constants``: every constant of ``molrs::core::constants``."""

    AVOGADRO: float
    BOLTZMANN: float
    GAS_CONSTANT: float
    ELEMENTARY_CHARGE: float
    PLANCK: float
    BOHR_RADIUS: float
    HARTREE_ENERGY: float
    ATOMIC_MASS_CONSTANT: float
    COULOMB_CONSTANT: float
    COULOMB_REAL: float
    COULOMB_METAL: float
    AMBER_COULOMB: float
    AMBER_CHARGE_FACTOR: float
    CHARMM_COULOMB: float
    OPENMM_ONE_4PI_EPS0: float
    GROMACS_ONE_4PI_EPS0: float
    SPEED_OF_LIGHT: float
    SECOND_RADIATION_CONSTANT: float
    MMFF_MDYNE_A_TO_KCAL_MOL: float
    PARMCHK2_PI: float
    VACUUM_DIELECTRIC: float
    UFF_COULOMB: float
    MMFF_COULOMB: float
    OPLS_LJ_14: float
    OPLS_COULOMB_14: float
    AMBER_SCEE: float
    AMBER_SCNB: float

class schema:
    """``molpy.core.schema``: the Frame vocabulary's blocks and columns,
    projected from the Rust tables."""

    @final
    class ColumnSpec:
        """One canonical column of the Frame vocabulary."""

        def __new__(
            cls,
            key: str,
            const_name: str,
            dtype: str,
            shape: str,
            dimension: str,
            unit: str,
            doc: str,
        ) -> Self: ...
        @property
        def key(self) -> str: ...
        @property
        def const_name(self) -> str: ...
        @property
        def dtype(self) -> str: ...
        @property
        def shape(self) -> str: ...
        @property
        def dimension(self) -> str: ...
        @property
        def unit(self) -> str: ...
        @property
        def doc(self) -> str: ...
        @property
        def numpy_dtype(self) -> str: ...

    @final
    class BlockSpec:
        """One canonical block of the Frame vocabulary."""

        def __new__(
            cls,
            name: str,
            row_kind: str,
            endpoint_target: str | None,
            endpoint_columns: list[str],
            required: list[str],
            optional: list[str],
            open: bool,
            doc: str,
            declared_endpoints: list[str],
        ) -> Self: ...
        @property
        def name(self) -> str: ...
        @property
        def row_kind(self) -> str: ...
        @property
        def endpoint_target(self) -> str | None: ...
        @property
        def endpoint_columns(self) -> list[str]: ...
        @property
        def declared_endpoints(self) -> list[str]: ...
        @property
        def required(self) -> list[str]: ...
        @property
        def optional(self) -> list[str]: ...
        @property
        def open(self) -> bool: ...
        @property
        def doc(self) -> str: ...

    columns: list[ColumnSpec]
    blocks: list[BlockSpec]
    ANGLES: str
    ATOMS: str
    BONDS: str
    CMAPS: str
    CONSTRAINTS: str
    DIHEDRALS: str
    DRUDES: str
    IMPROPERS: str
    MEMBERS: str
    PAIRS: str
    VIRTUAL_SITES: str
    TOPOLOGY: tuple[str, ...]

    @staticmethod
    def column(key: ColumnKey) -> ColumnSpec | None: ...
    @staticmethod
    def block(name: str) -> BlockSpec | None: ...
    @staticmethod
    def to_json() -> str: ...
    @staticmethod
    def to_markdown() -> str: ...
    @staticmethod
    def relation_endpoints(
        name: str, columns: list[str], targets: dict[str, str] | None = None
    ) -> list[tuple[str, str]]: ...

# ---------------------------------------------------------------------------
# SMILES
# ---------------------------------------------------------------------------

@final
class SmilesIr:
    """Intermediate representation of a parsed SMILES string.

    :func:`read_smiles` hands it out; it has no constructor of its own.
    ``str(ir)`` writes it back as text. A fragment body with bonding
    descriptors is :func:`read_smiles_fragment`'s, a :class:`FragmentIr`.
    """

    @property
    def n_components(self) -> int: ...
    def to_atomistic(self) -> Atomistic:
        """Connectivity only: no implicit hydrogens added, no coordinates."""
    def components(self) -> list[Atomistic]: ...

def read_smiles(smiles: str) -> SmilesIr:
    """Read SMILES text; ``SmilesError`` for text that is not SMILES."""

def read_smiles_fragment(body: str) -> FragmentIr:
    """Read a fragment body (SMILES plus bonding descriptors, e.g.
    ``"[<]OCC[>]"``)."""

def read_psmiles(unit: str) -> FragmentIr:
    """Read a PSMILES repeat unit (``"[*]CC[*]"``); each ``*`` is a ``$``
    joining site."""

def write_smiles(
    mol: Atomistic,
    *,
    canonical: bool = True,
    root: Atom | None = None,
    aromatic: Literal["as_marked", "kekule_only"] = "as_marked",
    hydrogens: Literal[
        "organic_subset", "explicit_all", "as_stored"
    ] = "organic_subset",
    include_stereo: bool = False,
    multi_component: Literal[
        "error_if_multiple", "join_dot", "first_only"
    ] = "error_if_multiple",
    organic_subset: bool = True,
) -> str:
    """``mol`` as SMILES text."""

@final
class FragmentIr:
    """A SMILES fragment body — SMILES plus bonding descriptors — as
    :func:`read_smiles_fragment` parses it and a CGsmiles fragment table
    holds it; ``str(body)`` writes it back."""

    def to_atomistic(self) -> tuple[Atomistic, list[tuple[Atom, BondingDescriptor]]]:
        """The body's graph, and each bonding descriptor beside the atom it
        binds to (atom-visit order)."""
    def to_template(self) -> Atomistic:
        """The ported unit of this body: heavy atoms plus one hydrogen handle
        and one port per bonding descriptor; no coordinates, no ``frag_id``.
        ``read_smiles_fragment("[<]OCC[>]").to_template()`` equals
        ``read_cgsmiles("{[#EO]}.{#EO=[<]OCC[>]}").templates()["EO"]``."""

# ---------------------------------------------------------------------------
# CGsmiles — one front door plus the read-only records it hands out
#
# `read_cgsmiles` parses into a `CgSmilesIr`; every class here is a read-only view over one
# record of the value it returns and has no constructor of its own. There is
# no `CgSmilesReader`: "Reader" here means a lazy, path-backed trajectory
# cursor, and a text-in / IR-out parser is not that — see the `molpy.io`
# module docstring.
#
# Every enum crosses as a name, not as its numeric storage code: those codes
# are not injective over these enums, so a number could not be read back as
# what the notation wrote. The exception is a coarse edge's multiplicity,
# which *is* a count and crosses as one.
#
# A descriptor kind crosses as its grammar glyph (`$`, `<`, `>`, `!`) — the
# spelling a user writes and the one a stored port's `port_kind` holds, so
# there is no third vocabulary between notation, column and boundary. The
# enums the notation does not spell out (`BondingDescriptor.order`,
# `ResolvedPair.kind`, `PairEnd.end`) cross as the lowercase spelling of their
# Rust variant.
# ---------------------------------------------------------------------------

# The nine lowercase `BondKind` spellings — shared by `BondingDescriptor.order`
# and `ResolvedPair.kind`, which name the same enum.
type BondKindName = Literal[
    "single", "double", "triple", "quadruple", "aromatic", "up", "down", "any", "ring"
]

@final
class BondingDescriptor:
    """One bonding descriptor: a site at which a fragment may later be joined.

    ``kind`` is the operator written, as the glyph itself — the same spelling
    a stored port's ``port_kind`` uses. A ``"<"`` pairs only with a ``">"``, a
    ``"$"`` only with a ``"$"``, and the labels must match exactly. ``order``
    is the bond order written beside the bracket, ``None`` when none was —
    which counts as ``"single"`` for pairing.
    """

    @property
    def kind(self) -> Literal["$", "<", ">", "!"]: ...
    @property
    def label(self) -> str: ...
    @property
    def order(self) -> BondKindName | None: ...

@final
class CgNode:
    """One coarse-grained node: ``[#PEO]``, ``[#A;q=-0.5]``.

    ``charge`` is a *partial* charge in elementary-charge units ``e`` (the
    ``q`` annotation), never a formal charge. ``parent`` indexes the previous
    level's ``nodes``, and is ``None`` in ``levels[0]`` and in a fragment body.
    """

    @property
    def name(self) -> str: ...
    @property
    def charge(self) -> float | None: ...
    @property
    def annotations(self) -> list[tuple[str, str]]: ...
    @property
    def descriptors(self) -> list[BondingDescriptor]: ...
    @property
    def parent(self) -> int | None: ...

@final
class CgEdge:
    """One coarse edge, joining ``nodes[i]`` and ``nodes[j]`` of its level.

    ``multiplicity`` is how many bonds the edge stands for (1–4, from ``-``
    ``=`` ``#`` ``$``), never a bond kind. ``derived_from`` is the
    ``(level, pair)`` of the resolved pair that induced the edge, or ``None``
    when the notation wrote it; a derived edge always has multiplicity 1.
    """

    @property
    def i(self) -> int: ...
    @property
    def j(self) -> int: ...
    @property
    def multiplicity(self) -> int: ...
    @property
    def derived_from(self) -> tuple[int, int] | None: ...

@final
class CgGraph:
    """One resolution level: coarse-grained nodes and the edges between them.

    Both lists are in parse order — nodes as their brackets were read, edges
    as the notation formed them, with every derived edge appended after the
    written ones. A node is addressed by its index in ``nodes``.
    """

    @property
    def nodes(self) -> list[CgNode]: ...
    @property
    def edges(self) -> list[CgEdge]: ...

@final
class CgFragmentDef:
    """One entry of a fragment block: ``#PEO=[$]COC[$]``.

    ``body`` is a ``CgGraph`` in an intermediate block and a ``SmilesIr`` in
    the last one — the Python type is the tag, so dispatch with ``isinstance``.
    A ``SmilesIr`` body keeps its bonding descriptors, so its own
    ``to_atomistic()`` refuses it; expand through ``CgSmilesIr.to_atomistic``.
    Its ``repr`` echoes the fragment-table entry as written —
    ``#PEO=[$]COC[$]``, name and ``=`` included — not a bare SMILES, because
    the entry's span is the text the IR records.
    """

    @property
    def name(self) -> str: ...
    @property
    def body(self) -> CgGraph | SmilesIr: ...

@final
class PairEnd:
    """One end of a :class:`ResolvedPair`: the port, and who offered it.

    For a pair read from ``ir.pairs[k]``: when ``end == "sub"`` ``index``
    indexes ``levels[k + 1].nodes`` (the child node carrying the port) and
    ``port`` indexes that node's ``descriptors``; when ``end == "body"``
    ``index`` indexes ``levels[k].nodes`` and ``port`` indexes that node's
    atomistic body's descriptor map.
    """

    @property
    def end(self) -> Literal["sub", "body"]: ...
    @property
    def index(self) -> int: ...
    @property
    def port(self) -> int: ...

@final
class ResolvedPair:
    """One bond a written coarse edge stands for, with the ports it consumed.

    ``kind`` is the chemistry of that bond as a lowercase bond-kind name: the
    order written on either descriptor, ``"aromatic"`` when neither wrote one
    and both port atoms are written aromatic, ``"single"`` otherwise.
    """

    @property
    def edge(self) -> int: ...
    @property
    def bond(self) -> int: ...
    @property
    def src(self) -> PairEnd: ...
    @property
    def dst(self) -> PairEnd: ...
    @property
    def kind(self) -> BondKindName: ...

@final
class CgSmilesIr:
    """Intermediate representation of a parsed CGsmiles string.

    :func:`read_cgsmiles` parses, validates, expands and resolves the whole
    string and hands it out; it has no constructor of its own. ``levels`` are the resolution levels
    (coarsest first), ``fragments[k]`` resolves the names of ``levels[k]``, and
    ``to_atomistic()`` expands the lowest level into a topology-only graph
    whose atoms carry ``frag_id``.
    """

    @property
    def levels(self) -> list[CgGraph]: ...
    @property
    def fragments(self) -> list[dict[str, CgFragmentDef]]: ...
    @property
    def pairs(self) -> list[list[ResolvedPair]]: ...
    def to_atomistic(self) -> Atomistic: ...
    def templates(self) -> dict[str, Atomistic]:
        """One ported :class:`Atomistic` template per definition of the last
        fragment table, keyed by name. One body alone:
        ``read_smiles_fragment(body).to_template()``."""
    def to_assembly_graph(self) -> CoarseGrain:
        """Return the deepest coarse level with explicit resolved connections.

        Every resolved pair becomes one connection with ``src_port`` and
        ``dst_port`` referring to ``templates()`` port ordinals. Parallel
        connections, connections derived from upper levels and chemical
        bond classes are preserved. Coordinates remain absent.

        Returns:
            A site graph for Assembler with the corresponding template library.

        Raises:
            SmilesError: There is no fragment table, or the IR is invalid.
        """
    def to_coarsegrain(self) -> CoarseGrain:
        """The coarsest level, ``levels[0]``, as a bead graph: one bead per
        node (``bead_type`` only, no coordinates or mass), one CG bond per
        edge. Descriptor pairings, deeper levels and multiplicities are
        discarded; use ``to_assembly_graph()`` for chemical assembly.

        Raises
        ------
        SmilesError
            (a ``ValueError``) the IR breaks a reader invariant;
            no parsed string reaches this.
        """

def read_cgsmiles(text: str) -> CgSmilesIr:
    """Read a CGsmiles string; ``SmilesError`` for text that is not CGsmiles."""

@final
class BigSmilesIr:
    """A parsed (generative) BigSMILES string, handed out by
    :func:`read_bigsmiles`."""

    @property
    def n_molecules(self) -> int: ...
    def to_molecules(self) -> list[Molecule]:
        """Each molecule as a :class:`Molecule`; fragments named by position
        (``"m.p"``, ``"m.p.rk"``, ``"m.p.ek"``)."""
    def to_system(self) -> System:
        """Every molecule in its written amount, counting heavy-atom mass."""

def read_bigsmiles(text: str) -> BigSmilesIr:
    """Read a (generative) BigSMILES string; ``SmilesError`` with
    ``notation == "bigsmiles"`` for text that is not BigSMILES."""

# ---------------------------------------------------------------------------
# I/O — readers and writers (molpy.io: one function per format and
# direction; each multi-frame format's classes in its submodule)
#
# A source is a file (os.PathLike), the bytes of a whole file, or a `Text`;
# a plain `str` is refused (ambiguous between a path and text). A sink is a
# file (os.PathLike) or a bytearray (cleared, then holding the file's bytes).
# ---------------------------------------------------------------------------

type _IoSource = os.PathLike[str] | bytes | Text
type _IoSink = os.PathLike[str] | bytearray

@final
class Text:
    """The text of a whole file, for a ``molpy.io`` reader to read."""

    def __new__(cls, text: str) -> Self: ...

def read_pdb(source: _IoSource) -> Frame: ...
def write_pdb(sink: _IoSink, frame: Frame) -> None: ...
def read_xyz(source: _IoSource) -> Frame: ...
def write_xyz(sink: _IoSink, frame: Frame) -> None: ...
def read_gro(source: _IoSource) -> Frame: ...
def write_gro(sink: _IoSink, frame: Frame) -> None: ...
def read_mol2(source: _IoSource) -> Frame: ...
def write_mol2(sink: _IoSink, frame: Frame) -> None: ...
def read_cif(source: _IoSource) -> Frame: ...
def write_cif(sink: _IoSink, frame: Frame) -> None: ...
def read_sdf(source: _IoSource) -> Frame: ...
def write_sdf(sink: _IoSink, frame: Frame) -> None: ...
def read_xsf(source: _IoSource) -> Frame: ...
def write_xsf(sink: _IoSink, frame: Frame) -> None: ...
def read_cube(source: _IoSource) -> Frame: ...
def write_cube(sink: _IoSink, frame: Frame) -> None: ...
def read_poscar(source: _IoSource) -> Frame: ...
def read_cp2k_input(source: _IoSource) -> tuple[Frame, dict[str, object]]: ...
def read_qe_input(source: _IoSource) -> tuple[Frame, dict[str, object]]: ...
def write_poscar(sink: _IoSink, frame: Frame) -> None: ...
def read_chgcar(source: _IoSource) -> Frame: ...
def read_ac(source: _IoSource) -> Frame: ...
def read_prmtop(source: _IoSource) -> Frame: ...
def read_inpcrd(source: _IoSource, frame: Frame | None = None) -> Frame:
    """The coordinates of an AMBER inpcrd / restrt; with ``frame``, merged into
    it in place and ``frame`` returned."""

def read_prep(source: _IoSource) -> dict[str, Any]: ...
def write_prep(sink: _IoSink, residue: Mapping[str, Any]) -> None: ...
def read_lammps_data(
    source: _IoSource,
    atom_style: str | None = None,
    *,
    atom_sections: Mapping[str, Sequence[str]] | None = None,
) -> Frame:
    """Read a LAMMPS data file. Typed blocks carry ``type_id`` and the string
    ``type``; ``atom_style`` fixes the ``Atoms`` layout as LAMMPS's
    ``atom_style`` does."""

@overload
def write_lammps_inputs(
    output_dir: os.PathLike[str],
    *,
    frame: _FrameLike,
    forcefield: _ForceFieldLike,
    prefix: str = "system",
    atom_style: str | None = None,
    units: str = "real",
    pair_style: str | None = None,
    body: str | None = None,
    kspace_style: str | None = None,
    inline: bool = False,
    fixed_boundary: bool = False,
) -> dict[str, Path]:
    """Write a LAMMPS deck; the paths are keyed ``data``, ``settings``,
    ``init`` and ``input``, and for a ``polarization thole`` force field (the
    AMOEBA package's PRM and key files) also ``prm`` and ``key``.
    ``kspace_style`` names the long-range solver of a long-range Coulomb
    style (PPPM to 1e-4 when ``None``). With ``inline=True`` the script
    contains the initialization and settings. ``fixed_boundary=True`` uses
    fixed nonperiodic faces on an explicit simulation box."""

@overload
def write_lammps_inputs(
    output_dir: None,
    *,
    frame: _FrameLike,
    forcefield: _ForceFieldLike,
    prefix: str = "system",
    atom_style: str | None = None,
    units: str = "real",
    pair_style: str | None = None,
    body: str | None = None,
    kspace_style: str | None = None,
    inline: bool = False,
    fixed_boundary: bool = False,
) -> dict[str, bytes]:
    """Render the same LAMMPS deck in memory with no file I/O."""

def write_lammps_data(
    sink: _IoSink,
    frame: Frame,
    *,
    type_labels: Mapping[str, Sequence[str]] | None = None,
    atom_style: str | None = None,
    units: str | None = None,
    atom_sections: Mapping[str, Sequence[str]] | None = None,
) -> None: ...
def read_lammps_dump(source: _IoSource) -> Frame: ...
def write_lammps_dump(
    sink: _IoSink, frame: Frame, columns: Sequence[str] | None = None
) -> None: ...
def write_lammps_dump_local(sink: _IoSink, frames: Sequence[Frame]) -> None: ...
def read_lammps_molecule(source: _IoSource) -> Frame: ...
def write_lammps_molecule(sink: _IoSink, frame: Frame) -> None: ...
def read_lammps_molecule_json(source: _IoSource) -> Frame: ...
def write_lammps_molecule_json(sink: _IoSink, frame: Frame) -> None: ...
def read_dcd(source: _IoSource) -> Frame: ...
def write_dcd(sink: _IoSink, frame: Frame) -> None: ...
def read_trr(source: _IoSource) -> Frame: ...
def write_trr(sink: _IoSink, frame: Frame) -> None: ...
def read_xtc(source: _IoSource) -> Frame: ...
def write_xtc(sink: _IoSink, frame: Frame) -> None: ...
def read_stl(source: _IoSource) -> TriMesh: ...
def read_csv_block(
    source: _IoSource, delimiter: str = ",", header: list[str] | None = None
) -> Block:
    """CSV as a :class:`Block`; dtypes inferred int → float → str."""

def write_csv_block(
    sink: _IoSink, block: Block, delimiter: str = ",", header: bool = True
) -> None: ...
def read_clpol_alpha(source: _IoSource) -> list[dict[str, str | float]]:
    """``alpha.ff`` rows in file order: ``type_name``, ``m_D``,
    ``q_D_sign``, ``k_D``, ``alpha``, ``a_thole``."""

def read_wire_frame(data: bytes, encoding: Literal["msgpack", "json"]) -> Frame: ...
def write_wire_frame(frame: Frame, encoding: Literal["msgpack", "json"]) -> bytes: ...
def read_lammps_log(source: _IoSource, style: str = "default") -> LammpsLog:
    """Read a LAMMPS log into a structured ``LammpsLog``."""

@final
class EdrReader:
    def __new__(cls, source: _IoSource) -> Self: ...
    def read_chunk(self, n: int) -> Edr: ...

@final
class Edr:
    @property
    def units(self) -> dict[str, str]: ...
    @property
    def block(self) -> Block: ...
    def thermo_block(self, units: str) -> Block: ...

def read_edr(source: _IoSource) -> Edr:
    """Instantaneous GROMACS samples with original names and units."""

def read_openmm_state_data(source: _IoSource, units: str) -> Block:
    """OpenMM ``StateDataReporter`` output as the thermo table, in ``units``."""

def is_lammps_log(text: str) -> bool:
    """Whether ``text`` holds a LAMMPS run (a ``Per MPI rank memory allocation`` line)."""

def write_lammps_bond_react_map(sink: _IoSink, template: BondReactTemplate) -> None:
    """The ``fix bond/react`` map file of ``template``. Raises ``ValueError``
    for a malformed template."""

def write_lammps_bond_react_system(
    workdir: PathInput,
    frame: Frame,
    forcefield: _ForceFieldLike,
    templates: Mapping[str, BondReactTemplate] | Sequence[BondReactTemplate],
) -> None:
    """Write ``{stem}.data``, ``{stem}.ff`` and per template
    ``{name}_pre.mol`` / ``{name}_post.mol`` / ``{name}.map`` into
    ``workdir``, with one type numbering for system and templates. Warns
    for untyped template topology it leaves out."""

def write_mrec(
    sink: _IoSink,
    *,
    meta: Mapping[str, Any] | None = None,
    frame: _FrameLike | None = None,
    system: _FrameLike | None = None,
    trajectory: Trajectory | None = None,
    forcefield: _ForceFieldLike | mrec.ForceFieldSection | None = None,
    status: Mapping[str, Any] | None = None,
    method: Mapping[str, Any] | None = None,
    metrics: Mapping[str, Any] | None = None,
    observables: Mapping[str, Any] | None = None,
) -> None:
    """Write a record: ``meta`` and whichever sections are given (a
    ``bytearray`` receives the packed record). ``status`` and ``method`` are
    documents. ``metrics`` has ``catalog``, ``series``, ``steps``,
    ``wall_time`` and ``wal`` (the bytes of the log). ``observables`` maps a name to ``meta`` and
    ``data``."""

@final
class BondReactTemplate:
    """One ``fix bond/react`` reaction: ``pre`` / ``post`` templates
    (``Atomistic`` or ``Frame``, atoms paired by an integer ``react_id``) and
    the atoms the map file names (atoms of ``pre``, or their ``react_id``)."""

    pre: Any
    post: Any
    initiator_atoms: Any
    edge_atoms: Any
    deleted_atoms: Any
    def __new__(
        cls,
        pre: Any,
        post: Any,
        initiator_atoms: Sequence[Any],
        edge_atoms: Sequence[Any] | None = None,
        deleted_atoms: Sequence[Any] | None = None,
    ) -> Self: ...

@final
class PdbReader:
    """Lazy, indexed reader of every frame of a PDB, one frame per ``MODEL`` file."""

    def __new__(cls, source: _IoSource) -> Self: ...
    def build_index(self) -> None: ...
    def close(self) -> None: ...
    def __len__(self) -> int: ...
    @overload
    def __getitem__(self, key: int, /) -> Frame: ...
    @overload
    def __getitem__(self, key: slice, /) -> list[Frame]: ...
    def __iter__(self) -> Self: ...
    def __next__(self) -> Frame: ...
    def __enter__(self) -> Self: ...
    def __exit__(
        self,
        _exc_type: type[BaseException] | None = None,
        _exc_value: BaseException | None = None,
        _traceback: TracebackType | None = None,
    ) -> bool: ...

@final
class XyzReader:
    """Lazy, indexed reader of every frame of a (extended) XYZ file."""

    def __new__(cls, source: _IoSource) -> Self: ...
    def set_plain(self, enabled: bool) -> None:
        """Read an opaque comment and exactly three finite coordinates per atom."""
    def build_index(self) -> None: ...
    def close(self) -> None: ...
    def __len__(self) -> int: ...
    @overload
    def __getitem__(self, key: int, /) -> Frame: ...
    @overload
    def __getitem__(self, key: slice, /) -> list[Frame]: ...
    def __iter__(self) -> Self: ...
    def __next__(self) -> Frame: ...
    def __enter__(self) -> Self: ...
    def __exit__(
        self,
        _exc_type: type[BaseException] | None = None,
        _exc_value: BaseException | None = None,
        _traceback: TracebackType | None = None,
    ) -> bool: ...

@final
class GroReader:
    """Lazy, indexed reader of every frame of a GROMACS GRO file."""

    def __new__(cls, source: _IoSource) -> Self: ...
    def build_index(self) -> None: ...
    def close(self) -> None: ...
    def __len__(self) -> int: ...
    @overload
    def __getitem__(self, key: int, /) -> Frame: ...
    @overload
    def __getitem__(self, key: slice, /) -> list[Frame]: ...
    def __iter__(self) -> Self: ...
    def __next__(self) -> Frame: ...
    def __enter__(self) -> Self: ...
    def __exit__(
        self,
        _exc_type: type[BaseException] | None = None,
        _exc_value: BaseException | None = None,
        _traceback: TracebackType | None = None,
    ) -> bool: ...

@final
class Mol2Reader:
    """Lazy, indexed reader of every frame of a Tripos MOL2, one frame per molecule file."""

    def __new__(cls, source: _IoSource) -> Self: ...
    def build_index(self) -> None: ...
    def close(self) -> None: ...
    def __len__(self) -> int: ...
    @overload
    def __getitem__(self, key: int, /) -> Frame: ...
    @overload
    def __getitem__(self, key: slice, /) -> list[Frame]: ...
    def __iter__(self) -> Self: ...
    def __next__(self) -> Frame: ...
    def __enter__(self) -> Self: ...
    def __exit__(
        self,
        _exc_type: type[BaseException] | None = None,
        _exc_value: BaseException | None = None,
        _traceback: TracebackType | None = None,
    ) -> bool: ...

@final
class CifReader:
    """Lazy, indexed reader of every frame of a CIF, one frame per ``data_`` block file."""

    def __new__(cls, source: _IoSource) -> Self: ...
    def build_index(self) -> None: ...
    def close(self) -> None: ...
    def __len__(self) -> int: ...
    @overload
    def __getitem__(self, key: int, /) -> Frame: ...
    @overload
    def __getitem__(self, key: slice, /) -> list[Frame]: ...
    def __iter__(self) -> Self: ...
    def __next__(self) -> Frame: ...
    def __enter__(self) -> Self: ...
    def __exit__(
        self,
        _exc_type: type[BaseException] | None = None,
        _exc_value: BaseException | None = None,
        _traceback: TracebackType | None = None,
    ) -> bool: ...

@final
class SdfReader:
    """Lazy, indexed reader of every frame of a MDL SDF, one frame per record file."""

    def __new__(cls, source: _IoSource) -> Self: ...
    def build_index(self) -> None: ...
    def close(self) -> None: ...
    def __len__(self) -> int: ...
    @overload
    def __getitem__(self, key: int, /) -> Frame: ...
    @overload
    def __getitem__(self, key: slice, /) -> list[Frame]: ...
    def __iter__(self) -> Self: ...
    def __next__(self) -> Frame: ...
    def __enter__(self) -> Self: ...
    def __exit__(
        self,
        _exc_type: type[BaseException] | None = None,
        _exc_value: BaseException | None = None,
        _traceback: TracebackType | None = None,
    ) -> bool: ...

@final
class CubeReader:
    """Lazy, indexed reader of every frame of a Gaussian cube, cubes back to back file."""

    def __new__(cls, source: _IoSource) -> Self: ...
    def build_index(self) -> None: ...
    def close(self) -> None: ...
    def __len__(self) -> int: ...
    @overload
    def __getitem__(self, key: int, /) -> Frame: ...
    @overload
    def __getitem__(self, key: slice, /) -> list[Frame]: ...
    def __iter__(self) -> Self: ...
    def __next__(self) -> Frame: ...
    def __enter__(self) -> Self: ...
    def __exit__(
        self,
        _exc_type: type[BaseException] | None = None,
        _exc_value: BaseException | None = None,
        _traceback: TracebackType | None = None,
    ) -> bool: ...

@final
class LammpsPairTable:
    """One explicit-distance pair section in the active LAMMPS units."""

    def __new__(
        cls,
        name: str,
        distances: ArrayF,
        energies: ArrayF,
        forces: ArrayF,
        *,
        fprime: tuple[float, float] | None = None,
    ) -> Self: ...
    @property
    def name(self) -> str: ...
    @property
    def distances(self) -> ArrayF: ...
    @property
    def energies(self) -> ArrayF: ...
    @property
    def forces(self) -> ArrayF: ...
    @property
    def fprime(self) -> tuple[float, float] | None: ...
    @property
    def inconsistent(self) -> npt.NDArray[np.uintp]:
        """Zero-based rows with forces outside both adjacent energy secants."""
    def __len__(self) -> int: ...
    def __str__(self) -> str: ...

@final
class LammpsPairTables:
    """Read, select and replace explicit-distance sections, retaining untouched bytes."""

    @staticmethod
    def read(source: _IoSource) -> LammpsPairTables: ...
    @property
    def names(self) -> list[str]: ...
    @property
    def header(self) -> bytes: ...
    def __getitem__(self, name: str, /) -> LammpsPairTable: ...
    def section(self, name: str) -> bytes: ...
    def replace(self, table: LammpsPairTable) -> None: ...
    def write(self, sink: _IoSink) -> None: ...

@final
class TinkerMultipole:
    """Tinker type and signed local axes, charge in e, moments in e·Å and e·Å²."""

    def __new__(
        cls,
        type_id: int,
        axes: Sequence[int],
        charge: float,
        dipole: Sequence[float] | None = None,
        quadrupole: Sequence[Sequence[float]] | None = None,
        *,
        keyword: str = "multipole",
    ) -> Self: ...
    @property
    def type_id(self) -> int: ...
    @property
    def axes(self) -> list[int]: ...
    @property
    def keyword(self) -> str: ...
    @property
    def charge(self) -> float: ...
    @property
    def dipole(self) -> list[float]: ...
    @property
    def quadrupole(self) -> list[list[float]]: ...
    def __str__(self) -> str: ...
    def __eq__(self, other: object, /) -> bool: ...

@final
class TinkerMultipoles:
    """Edit local multipoles in a PRM with one record per type."""

    @staticmethod
    def read(source: _IoSource) -> TinkerMultipoles: ...
    @property
    def type_ids(self) -> list[int]: ...
    def __getitem__(self, type_id: int, /) -> TinkerMultipole: ...
    def replace(self, multipole: TinkerMultipole) -> None: ...
    def truncate(self, rank: int) -> None: ...
    def write(self, sink: _IoSink) -> None: ...

@final
class TinkerPrm:
    """Electrostatic PRM file, with one Tinker type per class."""

    def __new__(cls, name: str, settings: dict[str, str]) -> Self: ...
    def add_site(
        self,
        multipole: TinkerMultipole,
        atomic_number: int,
        mass: float,
        valence: int,
        *,
        description: str,
        polarizability: float,
        thole: float | None,
        group: Sequence[int],
        vdw: tuple[float, float] | None = None,
        penetration: tuple[float, float] | None = None,
    ) -> None: ...
    def write(self, sink: _IoSink) -> None: ...

@final
class LammpsAtomSet:
    """Literal charge and Cartesian position commands for one positive atom ID."""

    def __new__(cls, atom_id: int) -> Self: ...
    def charge(self, charge: float) -> str: ...
    def position(self, xyz: Sequence[float]) -> str: ...

@final
class LammpsChargeEditor:
    """Edit a full or AMOEBA data stream with one charge per atom ID."""

    def __new__(
        cls, charges: dict[int, float], *, atom_style: str = "full"
    ) -> Self: ...
    def rewrite(self, line: bytes) -> bytes:
        """Consume one original data line and return its edited bytes."""
    def finish(self) -> Frame:
        """Check coverage and return the original atoms and bonds."""

@final
class LammpsDumpReader:
    """Lazy, indexed reader of every frame of a LAMMPS dump file."""

    def __new__(cls, source: _IoSource) -> Self: ...
    def build_index(self) -> None: ...
    def close(self) -> None: ...
    def __len__(self) -> int: ...
    @overload
    def __getitem__(self, key: int, /) -> Frame: ...
    @overload
    def __getitem__(self, key: slice, /) -> list[Frame]: ...
    def __iter__(self) -> Self: ...
    def __next__(self) -> Frame: ...
    def __enter__(self) -> Self: ...
    def __exit__(
        self,
        _exc_type: type[BaseException] | None = None,
        _exc_value: BaseException | None = None,
        _traceback: TracebackType | None = None,
    ) -> bool: ...

@final
class DcdReader:
    """Lazy, indexed reader of every frame of a DCD file."""

    def __new__(cls, source: _IoSource) -> Self: ...
    def build_index(self) -> None: ...
    def close(self) -> None: ...
    def __len__(self) -> int: ...
    @overload
    def __getitem__(self, key: int, /) -> Frame: ...
    @overload
    def __getitem__(self, key: slice, /) -> list[Frame]: ...
    def __iter__(self) -> Self: ...
    def __next__(self) -> Frame: ...
    def __enter__(self) -> Self: ...
    def __exit__(
        self,
        _exc_type: type[BaseException] | None = None,
        _exc_value: BaseException | None = None,
        _traceback: TracebackType | None = None,
    ) -> bool: ...

@final
class TrrReader:
    """Lazy, indexed reader of every frame of a GROMACS TRR file."""

    def __new__(cls, source: _IoSource) -> Self: ...
    def build_index(self) -> None: ...
    def close(self) -> None: ...
    def __len__(self) -> int: ...
    @overload
    def __getitem__(self, key: int, /) -> Frame: ...
    @overload
    def __getitem__(self, key: slice, /) -> list[Frame]: ...
    def __iter__(self) -> Self: ...
    def __next__(self) -> Frame: ...
    def __enter__(self) -> Self: ...
    def __exit__(
        self,
        _exc_type: type[BaseException] | None = None,
        _exc_value: BaseException | None = None,
        _traceback: TracebackType | None = None,
    ) -> bool: ...

@final
class XtcReader:
    """Lazy, indexed reader of every frame of a GROMACS XTC file."""

    def __new__(cls, source: _IoSource) -> Self: ...
    def build_index(self) -> None: ...
    def close(self) -> None: ...
    def __len__(self) -> int: ...
    @overload
    def __getitem__(self, key: int, /) -> Frame: ...
    @overload
    def __getitem__(self, key: slice, /) -> list[Frame]: ...
    def __iter__(self) -> Self: ...
    def __next__(self) -> Frame: ...
    def __enter__(self) -> Self: ...
    def __exit__(
        self,
        _exc_type: type[BaseException] | None = None,
        _exc_value: BaseException | None = None,
        _traceback: TracebackType | None = None,
    ) -> bool: ...

@final
class PdbWriter:
    """Writer of a PDB file, one frame per :meth:`write`."""

    def __new__(cls, sink: _IoSink) -> Self: ...
    def write(self, frame: Frame) -> None: ...
    def close(self) -> None: ...
    def __enter__(self) -> Self: ...
    def __exit__(
        self,
        _exc_type: type[BaseException] | None = None,
        _exc_value: BaseException | None = None,
        _traceback: TracebackType | None = None,
    ) -> bool: ...

@final
class XyzWriter:
    """Writer of a (extended) XYZ file, one frame per :meth:`write`."""

    def __new__(cls, sink: _IoSink) -> Self: ...
    def write(self, frame: Frame) -> None: ...
    def close(self) -> None: ...
    def __enter__(self) -> Self: ...
    def __exit__(
        self,
        _exc_type: type[BaseException] | None = None,
        _exc_value: BaseException | None = None,
        _traceback: TracebackType | None = None,
    ) -> bool: ...

@final
class GroWriter:
    """Writer of a GROMACS GRO file, one frame per :meth:`write`."""

    def __new__(cls, sink: _IoSink) -> Self: ...
    def write(self, frame: Frame) -> None: ...
    def close(self) -> None: ...
    def __enter__(self) -> Self: ...
    def __exit__(
        self,
        _exc_type: type[BaseException] | None = None,
        _exc_value: BaseException | None = None,
        _traceback: TracebackType | None = None,
    ) -> bool: ...

@final
class Mol2Writer:
    """Writer of a Tripos MOL2 file, one frame per :meth:`write`."""

    def __new__(cls, sink: _IoSink) -> Self: ...
    def write(self, frame: Frame) -> None: ...
    def close(self) -> None: ...
    def __enter__(self) -> Self: ...
    def __exit__(
        self,
        _exc_type: type[BaseException] | None = None,
        _exc_value: BaseException | None = None,
        _traceback: TracebackType | None = None,
    ) -> bool: ...

@final
class CifWriter:
    """Writer of a CIF file, one frame per :meth:`write`."""

    def __new__(cls, sink: _IoSink) -> Self: ...
    def write(self, frame: Frame) -> None: ...
    def close(self) -> None: ...
    def __enter__(self) -> Self: ...
    def __exit__(
        self,
        _exc_type: type[BaseException] | None = None,
        _exc_value: BaseException | None = None,
        _traceback: TracebackType | None = None,
    ) -> bool: ...

@final
class LammpsDumpWriter:
    """Writer of a LAMMPS dump file, one frame per :meth:`write`."""

    def __new__(cls, sink: _IoSink) -> Self: ...
    def write(self, frame: Frame) -> None: ...
    def set_lossless(self, enabled: bool) -> None:
        """Write finite float fields exactly, or use the default six decimal places."""
    def set_columns(self, columns: Sequence[str]) -> None:
        """The ``dump custom`` column line of the snapshots written next."""
    def close(self) -> None: ...
    def __enter__(self) -> Self: ...
    def __exit__(
        self,
        _exc_type: type[BaseException] | None = None,
        _exc_value: BaseException | None = None,
        _traceback: TracebackType | None = None,
    ) -> bool: ...

@final
class DcdWriter:
    """Writer of a DCD file, one frame per :meth:`write`.

    The first two frames' ``meta["timestep"]`` set the file's first step and its
    constant frame interval; a later frame off that interval raises ``OSError``.
    """

    def __new__(cls, sink: _IoSink) -> Self: ...
    def write(self, frame: Frame) -> None: ...
    def close(self) -> None: ...
    def __enter__(self) -> Self: ...
    def __exit__(
        self,
        _exc_type: type[BaseException] | None = None,
        _exc_value: BaseException | None = None,
        _traceback: TracebackType | None = None,
    ) -> bool: ...

@final
class TrrWriter:
    """Writer of a GROMACS TRR file, one frame per :meth:`write`."""

    def __new__(cls, sink: _IoSink) -> Self: ...
    def write(self, frame: Frame) -> None: ...
    def close(self) -> None: ...
    def __enter__(self) -> Self: ...
    def __exit__(
        self,
        _exc_type: type[BaseException] | None = None,
        _exc_value: BaseException | None = None,
        _traceback: TracebackType | None = None,
    ) -> bool: ...

@final
class XtcWriter:
    """Writer of a GROMACS XTC file, one frame per :meth:`write`."""

    def __new__(cls, sink: _IoSink) -> Self: ...
    def write(self, frame: Frame) -> None: ...
    def close(self) -> None: ...
    def __enter__(self) -> Self: ...
    def __exit__(
        self,
        _exc_type: type[BaseException] | None = None,
        _exc_value: BaseException | None = None,
        _traceback: TracebackType | None = None,
    ) -> bool: ...

@final
class LammpsForcefieldReader:
    """Reader of LAMMPS force-field files: the include (``*.ff``), a data
    file's ``* Coeffs`` sections, the ``fix cmap`` file."""

    def __new__(cls) -> Self: ...
    def read(self, source: _IoSource) -> ForceField: ...
    def read_data_coeffs(
        self,
        frame: _FrameLike,
        units: str | None = None,
        *,
        cutoff: float,
        special_lj: Sequence[float],
        special_coul: Sequence[float],
        tail: bool,
    ) -> ForceField: ...
    def read_cmap(self, source: _IoSource) -> ForceField: ...

@final
class LammpsForcefieldWriter:
    """Writer of LAMMPS force-field files for the typed ``frame``, whose type
    labels number the rows."""

    def __new__(
        cls,
        frame: _FrameLike,
        *,
        precision: int = 6,
        units: str = "real",
        skip_pair_style: bool = False,
        skip_special_bonds: bool = False,
        skip_units: bool = False,
        cmap_file: str | None = None,
    ) -> Self: ...
    def write(self, sink: _IoSink, forcefield: _ForceFieldLike) -> None: ...
    def write_data_coeffs(self, sink: _IoSink, forcefield: _ForceFieldLike) -> None: ...
    def write_cmap(self, sink: _IoSink, forcefield: _ForceFieldLike) -> None: ...

@final
class GromacsTopForcefieldReader:
    """Reader of GROMACS topologies: the force-field directives (``read``) or
    the whole system (``read_system``)."""

    def __new__(
        cls,
        *,
        include: bool = False,
        include_dirs: Sequence[os.PathLike[str]] = ...,
        skip_directives: Sequence[str] = ...,
    ) -> Self: ...
    def read(self, source: _IoSource) -> ForceField: ...
    def read_system(self, source: _IoSource) -> tuple[ForceField, Frame]: ...

@final
class GromacsTopForcefieldWriter:
    """Writer of GROMACS topologies."""

    def __new__(cls, *, precision: int = 6) -> Self: ...
    def write(self, sink: _IoSink, forcefield: _ForceFieldLike) -> None: ...
    def write_system(
        self, sink: _IoSink, forcefield: _ForceFieldLike, frame: _FrameLike
    ) -> None: ...

@final
class AmberPrmtopForcefieldReader:
    """Reader of an AMBER prmtop's force field (``read``), or force field and
    structure (``read_system``)."""

    def __new__(cls) -> Self: ...
    def read(self, source: _IoSource) -> ForceField: ...
    def read_system(self, source: _IoSource) -> tuple[ForceField, Frame]: ...

@final
class AmberFrcmodWriter:
    """Writer of an AMBER ``frcmod`` parameter file."""

    def __new__(cls) -> Self: ...
    def write(self, sink: _IoSink, forcefield: _ForceFieldLike) -> None: ...

@final
class OpenmmXmlReader:
    """Reader of OpenMM force-field XML into the force-field IR."""

    def __new__(cls) -> Self: ...
    def read(self, source: _IoSource) -> ForceField: ...

@final
class OpenmmXmlWriter:
    """Writer of OpenMM force-field XML."""

    def __new__(cls, *, precision: int | None = None) -> Self: ...
    def write(self, sink: _IoSink, forcefield: _ForceFieldLike) -> None: ...
    def write_system(
        self, sink: _IoSink, forcefield: _ForceFieldLike, frame: _FrameLike
    ) -> None: ...

@final
class XmlForcefieldReader:
    """Reader of molrs's force-field XML (one element per style)."""

    def __new__(cls) -> Self: ...
    def read(self, source: _IoSource) -> ForceField: ...

@final
class XmlForcefieldWriter:
    """Writer of molrs's force-field XML."""

    def __new__(cls) -> Self: ...
    def write(self, sink: _IoSink, forcefield: _ForceFieldLike) -> None: ...

@final
class LammpsInputWriter:
    """Writer of the LAMMPS input script of a :class:`Simulation`."""

    def __new__(
        cls,
        data_file: str,
        settings_file: str,
        *,
        units: str = "real",
        atom_style: str | None = None,
        kspace_style: str | None = None,
        final_data: str = "final.data",
    ) -> Self: ...
    def write(
        self,
        sink: _IoSink,
        simulation: Simulation,
        forcefield: ForceField,
        frame: Frame,
    ) -> None: ...

@final
class GromacsMdpWriter:
    """Writer of the GROMACS run parameters (``.mdp``) of one stage of a
    :class:`Simulation`."""

    def __new__(cls) -> Self: ...
    def write(
        self,
        sink: _IoSink,
        simulation: Simulation,
        stage: str,
        forcefield: ForceField,
        frame: Frame,
    ) -> None: ...

@final
class OpenmmScriptWriter:
    """Writer of the OpenMM Python script of a :class:`Simulation`."""

    def __new__(
        cls,
        pdb_file: str,
        forcefield_file: str,
        *,
        platform: str | None = None,
        final_pdb: str = "final.pdb",
    ) -> Self: ...
    def write(
        self,
        sink: _IoSink,
        simulation: Simulation,
        forcefield: ForceField,
        frame: Frame,
    ) -> None: ...

class mrec:
    """The ``_core.mrec`` submodule, surfaced as :mod:`molpy.io.mrec`: a
    record's per-section reads, the trajectory store's reader, writer and
    schema, and the force-field section. A whole record is written by
    ``molpy.io.write_mrec``."""

    class ForceFieldSection:
        """The ``forcefield`` section of a ``*.mrec`` record: the document and one
        :class:`Block` per style table, kept whole (molrec ``forcefield.md``)."""

        def __init__(
            self,
            document: Mapping[str, Any],
            tables: Mapping[str, Block] | None = None,
        ) -> None: ...
        @property
        def document(self) -> dict[str, Any]: ...
        @property
        def tables(self) -> dict[str, Block]: ...
        @property
        def name(self) -> str | None: ...
        def table(self, category: str, style: str) -> Block | None: ...
        @staticmethod
        def block_name(category: str, style: str) -> str: ...
        def validate(self) -> None: ...
        @staticmethod
        def from_forcefield(forcefield: _ForceFieldLike) -> mrec.ForceFieldSection: ...
        def to_forcefield(self) -> ForceField: ...

    @final
    class MrecFile:
        """A ``*.mrec`` record opened for its sections; each read decodes only
        the section it names."""

        def __new__(cls, source: _IoSource) -> Self: ...
        def sections(self) -> list[str]: ...
        def meta(self) -> dict[str, Any]: ...
        def frame(self) -> Frame | None: ...
        def system(self) -> Frame | None: ...
        def forcefield(self) -> mrec.ForceFieldSection | None: ...
        def status(self) -> dict[str, Any] | None: ...
        def method(self) -> dict[str, Any] | None: ...
        def metrics(self) -> dict[str, Any] | None: ...
        def observables(self) -> dict[str, Any] | None: ...

    class MrecReader:
        """Lazy one-frame cursor over a record's ``trajectory`` section."""

        def __init__(self, source: _IoSource) -> None: ...
        def frame_columns(
            self, index: int, columns: list[tuple[str, str]]
        ) -> Frame: ...
        def block_update_at(self, name: str, index: int) -> int | None: ...
        def box_at(self, index: int) -> Box | None: ...
        def __len__(self) -> int: ...
        def __getitem__(self, index: int) -> Frame: ...
        def __iter__(self) -> Self: ...
        def __next__(self) -> Frame: ...
        def to_trajectory(self) -> Trajectory: ...
        @property
        def step(self) -> list[int]: ...
        @property
        def time(self) -> list[float] | None: ...
        def has_block(self, name: str) -> bool: ...
        def block_names(self) -> list[str]: ...
        def __enter__(self) -> Self: ...
        def __exit__(
            self,
            _exc_type: type[BaseException] | None = None,
            _exc_value: BaseException | None = None,
            _traceback: TracebackType | None = None,
        ) -> bool: ...

    class SequenceSchema:
        """A frame-sequence schema pinned before a run's frames are written:
        ``from_frames`` derives it (``from_frames([])`` is empty); every
        ``declare_*`` returns the schema."""

        @staticmethod
        def from_frames(frames: Sequence[Frame]) -> mrec.SequenceSchema: ...
        def declare_block(self, name: str, rows: int | None = ...) -> Self: ...
        def declare_column(
            self, block: str, column: str, dtype: str, trailing: list[int] | None = ...
        ) -> Self: ...
        def declare_structural_shape(self, block: str, shape: list[int]) -> Self: ...
        def declare_precision(self, block: str, column: str, precision: float) -> Self:
            """Pin the precision of an ``f64`` column: every frame's values are
            rounded to its binary grid before the change check and the landing."""
        def precision(self, block: str, column: str) -> float | None: ...
        def declare_target(self, block: str, column: str, target: str) -> Self:
            """Pin a ``u64`` column as a row reference into *target*; the writer
            refuses a frame whose resolved blocks break it."""
        def target(self, block: str, column: str) -> str | None: ...
        def declare_aligned(self, block: str, target: str) -> Self:
            """Pin *block*'s rows to *target*'s rows at every resolved frame; the
            writer refuses a frame that breaks it (restate *block* when *target*
            changes its row count)."""
        def aligned_with(self, block: str) -> str | None: ...
        def declare_meta(self, key: str, dtype: str, fill: Any = None) -> Self:
            """A per-step meta key of ``dtype``; ``fill`` is written for the
            steps that omit it (without one, omitting it is an error)."""
        def block_names(self) -> list[str]: ...
        def column_names(self, block: str) -> list[str] | None: ...
        def meta_keys(self) -> list[tuple[str, str]]: ...

    class MrecWriter:
        """Append-first writer for a ``*.mrec`` trajectory store.

        ``molpy.io.mrec.MrecWriter``.
        """

        def __init__(
            self,
            path: PathInput,
            schema: mrec.SequenceSchema,
            *,
            flush_every: int | None = ...,
            compression: str | None = ...,
            durable: bool = ...,
            meta: Mapping[str, Any] | None = ...,
        ) -> None: ...
        @staticmethod
        def open(
            path: PathInput, *, flush_every: int | None = ..., durable: bool = ...
        ) -> mrec.MrecWriter: ...
        def append(
            self, frame: Frame, step: int | None = ..., time: float | None = ...
        ) -> None: ...
        def flush(self) -> None: ...
        def close(self) -> None: ...
        @property
        def flush_every(self) -> int: ...
        @property
        def committed(self) -> int: ...
        def __enter__(self) -> Self: ...
        def __exit__(
            self,
            _exc_type: type[BaseException] | None = None,
            _exc_value: BaseException | None = None,
            _traceback: TracebackType | None = None,
        ) -> bool: ...

    @staticmethod
    def pack_mrec_zip(path: PathInput) -> str: ...

# The in-memory doors: each one its path twin on a str / bytes.
# ---------------------------------------------------------------------------
# Structure builders (molrs::builder)
# ---------------------------------------------------------------------------

@final
class SurfaceGrid:
    """Unit directions for exposed atom-centered surfaces.

    Args:
        directions: Nonempty (K, 3) unit vectors in sampling order.
    """

    def __new__(cls, directions: ArrayF) -> Self: ...
    @staticmethod
    def fibonacci(count: int, *, phase: float = 0.0) -> SurfaceGrid:
        """Use count equal-area bands and an azimuthal phase in radians."""
    @property
    def directions(self) -> ArrayF:
        """Unit vectors (K, 3) in sampling order."""
    def shell(
        self, centers: ArrayF, radii: Sequence[float] | ArrayF, *, margin: float = 0.0
    ) -> ArrayF:
        """Sample one exposed shell with an absolute burial margin in Å.

        Supply (N, 3) centers and N radii, all in Å. A point on a neighbor's
        reduced radius remains on the surface.
        """
    def points(
        self,
        centers: ArrayF,
        radii: Sequence[float] | ArrayF,
        scales: Sequence[float] | ArrayF,
        *,
        tolerance: float = 0.0,
        count: int | None = None,
    ) -> ArrayF:
        """Sample shells and remove points inside other atoms.

        Args:
            centers: Finite atom coordinates (N, 3) in Å.
            radii: One positive radius per atom in Å.
            scales: Positive multipliers of the radii.
            tolerance: Dimensionless margin subtracted from the smallest
                scale when checking burial.
            count: Resample the exposed points at equally spaced indices,
                repeating rows if more are requested than available.

        Returns:
            Points (M, 3) in Å, ordered by shell, atom and direction.

        Raises:
            ValueError: Invalid inputs or numerically unresolved coordinates.
        """

@final
class ContactPoses:
    """Rigid translations and site distance ratios in input order."""

    @property
    def translations(self) -> ArrayF:
        """Probe translations in Å, shape (K, 3)."""
    @property
    def ratios(self) -> ArrayF:
        """Minimum ratios for the chosen site, shape (K,)."""
    def order(self, *, atol: float = 0.0) -> list[int]:
        """Order rows by increasing ratio and keep ties in input order.

        Args:
            atol: Absolute tolerance from each group's minimum ratio.

        Raises:
            ValueError: A negative or non-finite tolerance.
        """

@final
class ContactScan:
    """First contact of a rigid probe with a fixed target.

    Args:
        target: Target coordinates (N, 3) in Å.
        target_radii: Positive radii of the N target atoms in Å.
        probe: Probe coordinates (M, 3) in Å, rotated about the origin.
        probe_radii: Positive radii of the M probe atoms in Å.
    """

    def __new__(
        cls,
        target: ArrayF,
        target_radii: Sequence[float] | ArrayF,
        probe: ArrayF,
        probe_radii: Sequence[float] | ArrayF,
    ) -> Self: ...
    def first_contact(
        self,
        direction: Sequence[float] | ArrayF,
        *,
        scale: float,
        offset: Sequence[float] | ArrayF | None = None,
    ) -> ArrayF | None:
        """Approach from infinity along a ray ending at offset (default zero).

        Args:
            direction: Outward ray vector. Only its orientation matters.
            scale: Positive multiplier of each sum of radii.
            offset: Translation at the endpoint in Å.

        Returns:
            Translation in Å including the offset or None if the ray misses.

        Raises:
            ValueError: Invalid input or unresolved numerical geometry.
        """
    def approach(
        self, directions: ArrayF, rotations: ArrayF, *, scale: float, site: int
    ) -> ContactPoses:
        """Approach from positive infinity until two spheres touch.

        Args:
            directions: Rays pointing outwards, shape (K, 3).
            rotations: Proper rotations acting on columns, shape (K, 3, 3).
            scale: Positive multiplier of each sum of radii.
            site: Zero-based target atom for distance ratios.

        Raises:
            ValueError: Invalid geometry or a ray with no contact.
        """

@final
class RigidPacker:
    """Seeded rigid packing in a fully periodic orthorhombic box."""

    def __new__(
        cls, min_distance: float, *, seed: int = 0, max_steps: int = 2000
    ) -> Self: ...
    def pack(self, frame: Frame) -> ArrayF:
        """Pack whole ``mol_id`` groups into the box, returning new coordinates
        (N, 3) in Å in atom row order. Raises ``ValueError`` on invalid input
        or unresolved overlaps. The frame is unchanged."""

class CarbonTubeBuilder:
    def __new__(
        cls,
        n: int,
        m: int,
        *,
        length: float | None = None,
        cells: int | None = None,
        bond_length: float = 1.42,
        periodic: bool = False,
        vacuum: float = 10.0,
    ) -> Self: ...
    def build(self, *, atom_type: str | None = None, charge: float = 0.0) -> Frame: ...
    def cell(self, *, vacuum: float | None = None) -> Box: ...
    @property
    def n(self) -> int: ...
    @property
    def m(self) -> int: ...
    @property
    def cells(self) -> int: ...
    @property
    def bond_length(self) -> float: ...
    @property
    def periodic(self) -> bool: ...

@final
class SymOp:
    """One space-group operator ``x' = R x + t`` on fractional coordinates."""

    @staticmethod
    def parse(triplet: str) -> SymOp: ...
    @property
    def rotation(self) -> ArrayF: ...
    @property
    def translation(self) -> ArrayF: ...

@final
class SpaceGroup:
    """A space group as its list of affine operators."""

    @staticmethod
    def from_triplets(triplets: Sequence[str]) -> SpaceGroup: ...
    @staticmethod
    def from_generators(generators: Sequence[str]) -> SpaceGroup: ...
    @staticmethod
    def from_hall(symbol: str) -> SpaceGroup: ...
    @staticmethod
    def from_name(name: str, cell: Box | None = None) -> SpaceGroup: ...
    @staticmethod
    def from_frame(frame: Frame) -> SpaceGroup: ...
    @property
    def order(self) -> int: ...
    @property
    def operators(self) -> list[SymOp]: ...
    def equivalent_positions(
        self, frac: Sequence[float], *, symprec: float = 1e-5
    ) -> ArrayF: ...

@final
@final
class Site:
    """A lattice basis site in fractional coordinates of the cell."""

    def __new__(
        cls,
        label: str,
        species: str,
        fractional: tuple[float, float, float],
        charge: float = 0.0,
        attrs: dict[str, bool | int | float | str] | None = None,
    ) -> Self: ...
    @property
    def label(self) -> str: ...
    @property
    def species(self) -> str: ...
    @property
    def fractional(self) -> tuple[float, float, float]: ...
    @property
    def charge(self) -> float: ...
    @property
    def attrs(self) -> dict[str, bool | int | float | str]: ...

@final
class Lattice:
    """A Bravais lattice: a :class:`Box` unit cell and its basis sites."""

    def __new__(cls, box: Box, basis: Sequence[Site] | None = None) -> Self: ...
    @staticmethod
    def from_vectors(
        a1: Sequence[float],
        a2: Sequence[float],
        a3: Sequence[float],
        basis: Sequence[Site] | None = None,
    ) -> Lattice: ...
    @property
    def box(self) -> Box: ...
    @property
    def basis(self) -> tuple[Site, ...]: ...
    @property
    def a1(self) -> ArrayF: ...
    @property
    def a2(self) -> ArrayF: ...
    @property
    def a3(self) -> ArrayF: ...
    def with_site(self, site: Site) -> Lattice: ...
    def supercell(self, repeats: tuple[int, int, int]) -> Box: ...
    def crystal(self, repeats: tuple[int, int, int]) -> Frame: ...
    @staticmethod
    def sc(a: float, species: str) -> Lattice: ...
    @staticmethod
    def bcc(a: float, species: str) -> Lattice: ...
    @staticmethod
    def fcc(a: float, species: str) -> Lattice: ...
    @staticmethod
    def rocksalt(a: float, species_a: str, species_b: str) -> Lattice: ...
    @staticmethod
    def from_spacegroup(
        box: Box,
        sites: Sequence[Site],
        spacegroup: SpaceGroup,
        *,
        symprec: float = 1e-5,
    ) -> Lattice: ...
    @staticmethod
    def from_frame(frame: Frame) -> Lattice: ...
    def build(
        self,
        region: RegionLike | None = None,
        *,
        repeats: tuple[int, int, int] | None = None,
    ) -> Atomistic: ...

@final
class DrudeBuilder:
    """CL&Pol polarizer: a Drude shell on every polarizable atom."""

    def __new__(
        cls,
        polarizability: Mapping[str, Mapping[str, float]]
        | Iterable[Mapping[str, Any]]
        | None = None,
        *,
        drude_prefix: str = "D",
    ) -> Self: ...
    @property
    def polarizability(self) -> dict[str, dict[str, float]]: ...
    def apply(self, mol: Atomistic) -> Atomistic: ...

@final
class Tip4pBuilder:
    """A TIP4P M-site on each water's HOH bisector."""

    def __new__(cls, d_om: float = 0.1546, *, box: Box | None = None) -> Self: ...
    def apply(self, mol: Atomistic) -> Atomistic: ...

class GrapheneBuilder:
    def __new__(
        cls,
        nx: int,
        ny: int,
        *,
        bond_length: float = 1.42,
        vacuum: float = 10.0,
        periodic_xy: bool = True,
    ) -> Self: ...
    def build(self, *, atom_type: str | None = None, charge: float = 0.0) -> Frame: ...
    def cell(self, *, vacuum: float | None = None) -> Box: ...
    @property
    def nx(self) -> int: ...
    @property
    def ny(self) -> int: ...
    @property
    def bond_length(self) -> float: ...
    @property
    def periodic_xy(self) -> bool: ...

@final
class SitePlacer:
    """``molpy.builder.SitePlacer`` — translation-only placement. Frozen.

    Each copy's centroid (the mean of its atom positions, Å) lands on its site;
    rotation is the orienter's job. Takes no arguments.
    """

    def __init__(self) -> None: ...

@final
class GrowthPlacer:
    """``molpy.builder.GrowthPlacer`` — grows each molecule onto its parents'
    ports. Frozen.

    The first copy of a molecule keeps its template pose (its centroid
    on the site when the site graph has positions); every later copy is
    rotated and moved so the anchor of its port toward its parent points back
    along the parent's leaving bond, one covalent bond length (the two
    anchors' covalent radii) from the parent's anchor. Needs no site
    positions; bond angles and overlaps are left to a later minimisation.
    Takes no arguments.
    """

    def __new__(cls, *, max_fit_rmsd: float | None = None) -> Self:
        """A site closing several bonds at once (a ladder, a ring, crosslink
        or periodic closure, a bridge) takes the best rigid fit to all of
        them; ``max_fit_rmsd`` (Å) refuses a fit that misses by more, and
        ``None`` accepts every fit.

        Raises
        ------
        ValueError
            ``max_fit_rmsd`` negative or not finite.
        """
    @property
    def max_fit_rmsd(self) -> float | None: ...

@final
class AxisOrienter:
    """``molpy.builder.AxisOrienter`` — turns each copy onto its site. Frozen.

    Turns each copy about its template's centroid. A chain site (only
    ``<`` / ``>`` ports, a two-port template) matches the template's
    backbone-to-centre direction to the site axis (``CoarseGrain.axes``) and
    its two joining atoms to the site's bond line. Any other bonded site fits
    the template's port directions to its bond directions. A site with no
    bond is not turned. Takes no arguments.
    """

    def __init__(self) -> None: ...

@final
class Assembler[G: (MolGraph, Atomistic, CoarseGrain)]:
    """``molpy.builder.Assembler`` — one placed, linked world from a site
    graph. Frozen.

    Each bead of the site graph is one unit: a copy of ``library[bead_type]``,
    turned by the orienter (when given) and given its pose by the placer.
    Each site bond joins one port of each end's copy (``<`` with ``>``,
    ``$`` with ``$``); the leaving groups are removed. Any topology works:
    chains, branches, rings and parallel connections. A connection with
    ``src_port`` and ``dst_port`` fixes both template port ordinals; the
    assembler validates and reserves them before choosing any omitted ports.
    Invalid or occupied ports are refused, never replaced. Unused single-bond
    ports keep their handles; an unused multiple-bond port requires an
    explicit cap fragment and otherwise raises ``ValueError``.
    Every atom gets ``frag_id`` (the site's ordinal), ``mol_id`` (its
    connected component's ordinal + 1), ``template`` (the library name it was
    copied from) and ``template_atom`` (its row in that template, never
    renumbered).

    Parameters
    ----------
    library : Mapping[str, MolGraph | Atomistic | CoarseGrain]
        Name → template, copied at construction, every template of ONE graph
        type — the type :meth:`assemble` builds the world as — with ports
        where a site bonds. A template without ports can only fill an
        unbonded site.
    placer : SitePlacer | GrowthPlacer
        ``SitePlacer`` moves each copy's centroid onto its site;
        ``GrowthPlacer`` grows each molecule onto its parents' ports and needs
        no site positions.
    orienter : AxisOrienter, optional
        Turns each copy about its centroid before it is placed; needs
        site positions.

    Raises
    ------
    TypeError
        If ``library`` is not a mapping of ``str`` to graphs of one type,
        ``placer`` is not a :class:`SitePlacer` or :class:`GrowthPlacer`, or
        ``orienter`` is not an :class:`AxisOrienter`.
    ValueError
        If ``library`` is empty.
    """

    def __new__(
        cls,
        library: Mapping[str, G],
        placer: SitePlacer | GrowthPlacer,
        orienter: AxisOrienter | None = None,
        *,
        retype: Patch | Perceive | None = None,
        cell: Box | None = None,
    ) -> Assembler[G]: ...
    def assemble(self, sites: CoarseGrain) -> G:
        """Place and join one copy per site; return the world, of the
        library's graph type. Releases the GIL.

        Raises
        ------
        ValueError
            Naming the site at fault: a bead lacks its type or position, a
            name is not in the library, no accepting port exists for every
            bond of a site, a site cannot be oriented or placed, a join is
            refused, or the world breaks the graph type's invariant.
        """
    def assemble_with_report(
        self, sites: CoarseGrain
    ) -> tuple[Atomistic, JunctionReport]:
        """:meth:`assemble`, and what its junction stage did: the linked
        world's angles, dihedrals and pair rows (the kinds its templates
        carry) brought up to the new bonds; no atom type changed.

        Raises
        ------
        TypeError
            The library is not of ``Atomistic`` templates.
        ValueError
            As :meth:`assemble`.
        """

def update_junctions(
    world: Atomistic,
    junctions: Sequence[Junction],
    *,
    retype: Patch | Perceive | None = None,
) -> JunctionReport:
    """Bring ``world``'s atom types (by ``retype``; ``None`` keeps them) and
    its angles, dihedrals and pair rows (the kinds it carries) up to the bonds
    of ``junctions``; pairs a ring closure shortens are reclassified and
    stripped to ``n_bonds``. A second call changes nothing.

    Raises
    ------
    ValueError
        a junction made on another graph or whose bond no longer joins its
        anchors, or a patch that cannot apply (an anchor without provenance, a
        patched atom gone or claimed twice, two types for one atom); nothing
        is written then.
    """

@final
class Perceive:
    """Atom types perceived again over the whole linked world by a native
    typifier: only each atom's ``type`` is read from its ``assign`` and
    written back where it changes. With ``radius``, a perception that would
    change an atom more than ``radius`` bonds from every junction anchor is
    refused (``ValueError`` from the call that applies it).

    Raises
    ------
    TypeError
        ``typifier`` is a Python subclass, not a native typifier.
    """

    def __new__(
        cls, typifier: Typifier[Atomistic], *, radius: int | None = None
    ) -> Self: ...

@final
class Patch:
    """Atom types a link gives a copy of a template, declared per anchor:
    ``Patch({(template, anchor_row): {row: type}})``. When that anchor gains a
    junction bond, the atoms of the same copy (``frag_id``) at each
    ``template_atom`` row take ``type``. Per anchor, whatever it is linked to;
    types only; unlinked anchors and chain ends keep their types."""

    def __new__(cls, entries: Mapping[tuple[str, int], Mapping[int, str]]) -> Self: ...

@final
class JunctionReport:
    """What a junction stage did, as views of its world."""

    @property
    def junctions(self) -> list[Junction]: ...
    @property
    def retyped(self) -> list[tuple[Atom, str | None, str]]:
        """Each atom the policy retyped: ``(atom, before, after)``."""
    @property
    def reclassified_pairs(self) -> Refs[RelationRef]:
        """Pair rows whose bond distance the new bonds shortened; each holds
        only its ``n_bonds`` now."""
    @property
    def n_added_angles(self) -> int: ...
    @property
    def n_added_dihedrals(self) -> int: ...
    @property
    def n_added_pairs(self) -> int: ...

# ---------------------------------------------------------------------------
# 3D coordinate generation (embed)
# ---------------------------------------------------------------------------

def rotate_bond(mol: Atomistic, j: int, k: int, angle: float) -> None:
    """Rotate the k side of the j–k bond by angle radians about j → k."""

def set_dihedral(mol: Atomistic, rows: Sequence[int], angle: float) -> None:
    """Set the dihedral (radians) of four consecutive zero-based atom rows."""

@final
class ConformerStageReport:
    """Per-stage report from the conformer generation pipeline."""

    @property
    def stage(self) -> str: ...
    @property
    def energy_before(self) -> float | None: ...
    @property
    def energy_after(self) -> float | None: ...
    @property
    def steps(self) -> int: ...
    @property
    def converged(self) -> bool: ...

@final
class ConformerReport:
    """Aggregate report from a conformer generation run."""

    @property
    def warnings(self) -> list[str]: ...
    @property
    def stages(self) -> list[ConformerStageReport]: ...

class Conformer:
    """ETKDGv3 3D embedding — RDKit's ``EmbedMolecule``; no force field.

    Construct with the embedding parameters (RDKit ``EmbedParameters`` names),
    then call :meth:`generate`. Subclassable.
    """

    def __new__(
        cls,
        add_hydrogens: bool = True,
        max_iterations: int = 0,
        seed: int | None = None,
        use_random_coords: bool = False,
        use_exp_torsion_angle_prefs: bool = True,
        use_basic_knowledge: bool = True,
    ) -> Self: ...
    def generate(self, mol: Atomistic) -> tuple[Atomistic, ConformerReport]: ...

class Depictor:
    """2D drawing coordinates for a molecular graph; deterministic.

    Construct with the bond length to draw, then call :meth:`layout`.
    Subclassable.
    """

    def __new__(cls, bond_length: float = 1.5) -> Self: ...
    @property
    def bond_length(self) -> float: ...
    def layout(self, mol: Atomistic) -> Atomistic: ...

# ---------------------------------------------------------------------------
# Force field
#
# Only the native handle is declared here. The style and parameter views a
# caller reaches through it are pure Python and are declared in
# `molrs/ff/forcefield.py`, beside the code that defines them.
# ---------------------------------------------------------------------------

@final
class Nonbonded:
    """The nonbonded treatment a force field's pair styles state."""

    @property
    def coulomb(self) -> Literal["long", "cut"] | None: ...
    @property
    def coulomb_cutoff(self) -> float | None: ...
    @property
    def vdw_cutoff(self) -> float | None: ...

class ForceField:
    """A force field: styles and their types. Subclassable; pickles by
    content. Styles and types are read and written through their handles."""

    def __new__(cls, name: str = "forcefield", units: str | None = None) -> Self: ...
    def copy(self) -> ForceField:
        """Return an independent copy of the native force-field definition."""
    @property
    def name(self) -> str: ...
    @property
    def units(self) -> str | None: ...
    def nonbonded(self, length_unit: str | None = None) -> Nonbonded:
        """The nonbonded treatment the pair styles state, each read by its
        declared role; cutoffs in ``length_unit`` (the force field's own
        when ``None``)."""
    def merge(self, other: ForceField) -> Self: ...
    def canonical(self) -> ForceField:
        """Every style of a form family in its canonical style's category
        mapped onto that style, exactly (``dihedral opls``/``charmm``/``rb``
        … → ``dihedral periodic``; ``bond class2`` → ``bond harmonic``;
        ``pair lj/class2`` → ``pair lj/cut``). Impropers stay. Idempotent.

        Raises
        ------
        molpy.ff.ir.OutOfImageError
            A row the canonical style cannot hold (charmm ``w ≠ 0``, class2
            ``k3 ≠ 0``), naming the type and the condition.
        molpy.ff.ir.FormConflictError
            A form family without exactly one canonical style."""
    def to_form(self, category: str, style: str) -> ForceField:
        """Every style of ``category`` in ``style``'s form family converted
        to ``style``, exactly, through the canonical parameters.

        Raises
        ------
        molpy.ff.ir.NoFormError
            ``style`` has no form codec.
        molpy.ff.ir.OutOfImageError
            A row is outside its image (``sin(2φ) coefficient … ≠ 0``, ``the
            constant term …``)."""
    def fit_form(
        self,
        category: str,
        style: str,
        q: Sequence[float],
        w: Sequence[float] | None = None,
        *,
        kt: float | None = None,
        offset: bool = False,
    ) -> tuple[ForceField, dict[str, Any]]:
        """Every other style of ``category`` fitted to ``style`` by least
        squares over the points ``q`` of the coordinate (``r``; ``θ``, ``φ``
        in radians), weights ``w``, Boltzmann factors at ``kt``, a free
        constant ``offset``. Returns ``(forcefield, residual)``; ``residual``
        has ``sum_sq``, ``rms``, ``max_abs`` and ``types`` (per row:
        ``style``, ``type``, ``exact``, ``sum_sq``, ``rms``, ``max_abs``,
        ``offset``). ``sum_sq`` is monotone in the metric."""
    def fit_mixing(self, mixing: str) -> tuple[ForceField, dict[str, Any]]:
        """This force field under the combining rule ``mixing``
        (``"arithmetic"`` / ``"geometric"``), each pair style's per-type
        ``sigma`` refitted by weighted least squares so the new rule
        reproduces the old rule's pair ``sigma`` over every pair of types;
        ``epsilon`` is kept, and so are the pairs with a row of their own.
        A pair style without a rule is left as it is. Returns
        ``(forcefield, residual)``; ``residual`` has ``rms_before`` /
        ``rms_after`` / ``max_before`` / ``max_after`` (relative error of the
        unlike pairs' ``sigma`` without and with the refit) and ``types``
        (per refitted row: ``style``, ``type``, ``from``, ``to``).

        Raises
        ------
        molpy.ff.ir.IrError
            ``mixing``, or the rule of a pair style, is ``"sixthpower"``."""
    def absorb_one_four(
        self, frame: Frame, reference: ForceField
    ) -> tuple[ForceField, dict[str, Any]]:
        """This force field with the 1-4 pair energy by which ``reference``
        differs from it on ``frame`` moved into its bonded rows, to first
        order: the cosine coefficients (orders 1 to 4) of the difference
        along each dihedral go into that ``dihedral periodic`` row, and its
        dihedral-averaged gradient shifts the ``r0`` of the three bonds and
        the ``theta0`` of the two angles on the path. Both fields type
        ``frame`` alike. Returns ``(forcefield, residual)``; ``residual`` has
        ``folded`` / ``unfolded`` (1-4 pairs), ``unrepresented_rms``,
        ``bond_strain_rms`` / ``angle_strain_rms`` and ``shifts`` (per moved
        row: ``category``, ``type``, ``param``, ``shift``).

        Raises
        ------
        molpy.ff.ir.IrError
            ``frame`` lacks a typed block, or this field lacks ``bond
            harmonic`` / ``angle harmonic`` / ``dihedral periodic`` rows."""
    @property
    def special_bonds(self) -> tuple[list[float], list[float]] | None: ...
    def set_special_bonds(self, lj: Sequence[float], coul: Sequence[float]) -> None: ...
    def assign_cmaps(self, mol: Atomistic) -> int:
        """Replace ``mol``'s ``cmaps`` terms by the crossterms its dihedrals
        and this force field's ``cmap`` rows define; return their number."""
    def materialize_params(self, frame: Frame, *, prefix: str) -> dict[str, list[str]]:
        """Write the parameters this force field gives each row of ``frame``
        (relation blocks by ``type``; ``atoms`` by ``atoms.type`` under every
        atom style and every pair style's self row) as columns
        ``<prefix><parameter>``, in the force-field IR's units; a parameter a
        row's type lacks is a null cell. Return block → columns written."""
    def __molpy_forcefield__(self) -> Self: ...
    def _ffi_forcefield_capsule(self) -> Any: ...
    def def_style(
        self,
        category: str,
        name: str,
        params: dict[str, ParamInput] | None = None,
    ) -> Style:
        """Define (or return the identical) ``category`` style ``name``: an
        ``AtomStyle`` … ``CmapStyle`` for the seven categories, a
        ``RelationStyle`` for any other the force-field IR registry declares
        or this force field already holds."""
    def get_style(self, category: str, name: str) -> Style | None: ...
    def get_styles(self, category: str | type[Style]) -> list[Style]:
        """The styles of a category (a name or a style class; ``Style``
        selects every category), in definition order."""
    def get_types(
        self, category: str | type[ForceFieldType]
    ) -> list[ForceFieldType]: ...
    def __reduce__(self) -> tuple[type, tuple[()], tuple[Any, ...]]: ...
    def __setstate__(self, state: tuple[Any, ...]) -> None: ...

class Style:
    """Handle of one style of a :class:`ForceField`; equal handles name the
    same category and style of one force field."""

    @property
    def name(self) -> str: ...
    @property
    def category(self) -> str: ...
    def get_types(
        self, type_cls: type[ForceFieldType] | None = None
    ) -> list[ForceFieldType]: ...
    def get_type_by_source_id(self, id: int) -> ForceFieldType | None: ...
    def get_type_by_name(self, name: str) -> ForceFieldType | None: ...
    @property
    def params(self) -> dict[str, ParamValue]: ...
    def set(self, **params: ParamInput) -> None:
        """Set style-level params (``Style::set_param``), every value checked
        before any is written: ``style.set(cutoff=12.0)``."""
    def del_type(self, name: str) -> int:
        """Remove the type ``name`` (``Style::del_type``); the count removed,
        ``0`` or ``1``."""

class AtomStyle(Style):
    def def_type(self, name: str, **params: ParamInput) -> AtomType: ...

class BondStyle(Style):
    def def_type(
        self, name: str, itom: AtomType, jtom: AtomType, **params: ParamInput
    ) -> BondType: ...

class AngleStyle(Style):
    def def_type(
        self,
        name: str,
        itom: AtomType,
        jtom: AtomType,
        ktom: AtomType,
        **params: ParamInput,
    ) -> AngleType: ...

class DihedralStyle(Style):
    def def_type(
        self,
        name: str,
        itom: AtomType,
        jtom: AtomType,
        ktom: AtomType,
        ltom: AtomType,
        **params: ParamInput,
    ) -> DihedralType: ...

class ImproperStyle(Style):
    def def_type(
        self,
        name: str,
        itom: AtomType,
        jtom: AtomType,
        ktom: AtomType,
        ltom: AtomType,
        **params: ParamInput,
    ) -> ImproperType: ...

class PairStyle(Style):
    def def_type(
        self,
        name: str,
        itom: AtomType,
        jtom: AtomType | None = None,
        **params: ParamInput,
    ) -> PairType: ...

class CmapStyle(Style):
    def def_type(
        self,
        name: str,
        itom: AtomType,
        jtom: AtomType,
        ktom: AtomType,
        ltom: AtomType,
        mtom: AtomType,
        **params: ParamInput,
    ) -> CmapType: ...

class RelationStyle(Style):
    """The style of a category beyond the seven (a registered custom
    category, ``drude``, ``constraint``, ``virtual_site``, or one read from a
    record that nothing declares)."""

    @property
    def arity(self) -> int: ...
    def def_type(
        self, name: str, *endpoints: AtomType, **params: ParamInput
    ) -> RelationType:
        """Define the type ``name`` on exactly ``arity`` endpoints, in
        order; another count raises ``ValueError``."""

class ForceFieldType:
    """Handle of one type of a :class:`ForceField`; equal handles name the
    same category, style and type of one force field."""

    @property
    def name(self) -> str: ...
    @property
    def category(self) -> str: ...
    @property
    def params(self) -> dict[str, ParamValue]: ...
    def set(self, **params: ParamInput) -> None:
        """Set params, every value checked before any is written."""
    @property
    def endpoints(self) -> tuple[AtomType, ...]: ...

class AtomType(ForceFieldType): ...

class BondType(ForceFieldType):
    @property
    def itom(self) -> AtomType: ...
    @property
    def jtom(self) -> AtomType: ...

class AngleType(ForceFieldType):
    @property
    def itom(self) -> AtomType: ...
    @property
    def jtom(self) -> AtomType: ...
    @property
    def ktom(self) -> AtomType: ...

class DihedralType(ForceFieldType):
    @property
    def itom(self) -> AtomType: ...
    @property
    def jtom(self) -> AtomType: ...
    @property
    def ktom(self) -> AtomType: ...
    @property
    def ltom(self) -> AtomType: ...

class ImproperType(ForceFieldType):
    @property
    def itom(self) -> AtomType: ...
    @property
    def jtom(self) -> AtomType: ...
    @property
    def ktom(self) -> AtomType: ...
    @property
    def ltom(self) -> AtomType: ...

class PairType(ForceFieldType):
    @property
    def itom(self) -> AtomType: ...
    @property
    def jtom(self) -> AtomType: ...

class CmapType(ForceFieldType):
    @property
    def itom(self) -> AtomType: ...
    @property
    def jtom(self) -> AtomType: ...
    @property
    def ktom(self) -> AtomType: ...
    @property
    def ltom(self) -> AtomType: ...
    @property
    def mtom(self) -> AtomType: ...

class RelationType(ForceFieldType):
    """A type of a category beyond the seven; ``endpoints`` holds as many
    atom types as the category's arity."""

@final
class LammpsLogHeader:
    """Header lines that precede the first run of a LAMMPS log."""

    @property
    def lines(self) -> list[str]: ...
    def raw_text(self) -> str: ...

@final
class LammpsMemoryUsage:
    """The ``Per MPI rank memory allocation`` line of a run."""

    @property
    def minimum(self) -> float: ...
    @property
    def average(self) -> float: ...
    @property
    def maximum(self) -> float: ...
    @property
    def units(self) -> str: ...
    @property
    def raw_line(self) -> str: ...

@final
class LammpsThermo:
    """One run's thermo table; ``thermo["Step"]`` is a float64 column."""

    @property
    def columns(self) -> list[str]: ...
    @property
    def rows(self) -> ArrayF: ...
    @property
    def n_rows(self) -> int: ...
    @property
    def raw_lines(self) -> list[str]: ...
    def __getitem__(self, name: str, /) -> ArrayF: ...
    def __contains__(self, name: str, /) -> bool: ...
    def __len__(self) -> int: ...

@final
class LammpsLoopTime:
    """The ``Loop time of ...`` line of a run."""

    @property
    def seconds(self) -> float: ...
    @property
    def procs(self) -> int: ...
    @property
    def steps(self) -> int | None: ...
    @property
    def atoms(self) -> int | None: ...
    @property
    def raw_line(self) -> str: ...

@final
class LammpsMinimization:
    """The ``Minimization stats:`` block of a ``minimize`` run, in the run's units."""

    @property
    def stopping_criterion(self) -> str: ...
    @property
    def energy(self) -> tuple[float, float, float]:
        """Energy at the first, the next-to-last and the last iteration."""
    @property
    def force_two_norm(self) -> tuple[float, float]:
        """Two-norm of the global force vector, first and last."""
    @property
    def force_max_component(self) -> tuple[float, float]:
        """Largest force component on any atom, first and last."""
    @property
    def line_search_alpha(self) -> float: ...
    @property
    def max_atom_move(self) -> float: ...
    @property
    def iterations(self) -> int: ...
    @property
    def force_evaluations(self) -> int: ...
    @property
    def raw_lines(self) -> list[str]: ...

@final
class LammpsPerformance:
    """The ``Performance: ...`` line of a run."""

    @property
    def ns_per_day(self) -> float: ...
    @property
    def hours_per_ns(self) -> float: ...
    @property
    def timesteps_per_second(self) -> float: ...
    @property
    def atom_steps_per_second(self) -> float | None: ...
    @property
    def atom_steps_units(self) -> str | None: ...
    @property
    def raw_line(self) -> str: ...

@final
class LammpsCpuUse:
    """The ``% CPU use with N MPI tasks x M OpenMP threads`` line of a run."""

    @property
    def percent(self) -> float: ...
    @property
    def mpi_tasks(self) -> int: ...
    @property
    def omp_threads(self) -> int | None: ...
    @property
    def raw_line(self) -> str: ...

@final
class LammpsTimingRow:
    """One row of an MPI-task or thread timing breakdown."""

    @property
    def section(self) -> str: ...
    @property
    def min_time(self) -> float: ...
    @property
    def avg_time(self) -> float: ...
    @property
    def max_time(self) -> float: ...
    @property
    def percent_varavg(self) -> float: ...
    @property
    def percent_total(self) -> float: ...
    @property
    def raw_line(self) -> str: ...

@final
class LammpsTimingBreakdown:
    """A timing breakdown table (MPI task or thread timing)."""

    @property
    def title(self) -> str: ...
    @property
    def rows(self) -> list[LammpsTimingRow]: ...
    @property
    def raw_lines(self) -> list[str]: ...
    def __len__(self) -> int: ...

@final
class LammpsLoadBalance:
    """One ``Nlocal`` / ``Nghost`` / ``Neighs`` load-balance block."""

    @property
    def name(self) -> str: ...
    @property
    def average(self) -> float: ...
    @property
    def maximum(self) -> float: ...
    @property
    def minimum(self) -> float: ...
    @property
    def histogram(self) -> list[int]: ...
    @property
    def raw_lines(self) -> list[str]: ...

@final
class LammpsNeighborStatistics:
    """The neighbor-list statistics block of a run."""

    @property
    def total_neighbors(self) -> int | None: ...
    @property
    def ave_neighs_per_atom(self) -> float | None: ...
    @property
    def ave_special_neighs_per_atom(self) -> float | None: ...
    @property
    def neighbor_list_builds(self) -> int | None: ...
    @property
    def dangerous_builds(self) -> int | None: ...
    @property
    def raw_lines(self) -> list[str]: ...

@final
class LammpsWarning:
    """A ``WARNING:`` line, with where it appeared."""

    @property
    def message(self) -> str: ...
    @property
    def raw_line(self) -> str: ...
    @property
    def line_number(self) -> int | None: ...
    @property
    def run_index(self) -> int | None: ...

@final
class LammpsRun:
    """One ``run`` command: setup lines, thermo table, timing and warnings."""

    @property
    def index(self) -> int: ...
    @property
    def setup_log(self) -> list[str]: ...
    @property
    def memory(self) -> LammpsMemoryUsage | None: ...
    @property
    def thermo(self) -> LammpsThermo | None: ...
    @property
    def loop_time(self) -> LammpsLoopTime | None: ...
    @property
    def minimization(self) -> LammpsMinimization | None:
        """The ``Minimization stats:`` block; ``None`` for a dynamics ``run``."""
    @property
    def performance(self) -> LammpsPerformance | None: ...
    @property
    def cpu_use(self) -> LammpsCpuUse | None: ...
    @property
    def mpi_task_timing(self) -> LammpsTimingBreakdown | None: ...
    @property
    def thread_timing(self) -> LammpsTimingBreakdown | None: ...
    @property
    def load_balance(self) -> list[LammpsLoadBalance]: ...
    @property
    def neighbor_statistics(self) -> LammpsNeighborStatistics | None: ...
    @property
    def warnings(self) -> list[LammpsWarning]: ...
    @property
    def unparsed_log(self) -> list[str]: ...
    @property
    def raw_text(self) -> str: ...
    @property
    def units(self) -> str | None:
        """The last ``units`` command the log echoes before the run."""
    def thermo_block(
        self, units: str, *, deck_units: str | None = None
    ) -> Block | None:
        """The thermo table under :mod:`molpy.core.keys` names, in ``units``."""

@final
class LammpsLog:
    """A parsed LAMMPS log: header, one ``LammpsRun`` per ``run``, warnings."""

    @property
    def path(self) -> str: ...
    @property
    def version(self) -> str | None: ...
    @property
    def header(self) -> LammpsLogHeader: ...
    @property
    def runs(self) -> list[LammpsRun]: ...
    @property
    def total_wall_time(self) -> str | None: ...
    @property
    def warnings(self) -> list[LammpsWarning]: ...
    @property
    def raw_text(self) -> str: ...
    @property
    def style(self) -> str: ...
    def to_dict(self) -> dict[str, Any]: ...
    def __len__(self) -> int: ...

class OptimizationReport:
    """Outcome of a minimization (geometry optimization)."""

    @property
    def converged(self) -> bool: ...
    @property
    def stop_reason(self) -> str: ...
    @property
    def n_steps(self) -> int: ...
    @property
    def n_evals(self) -> int: ...
    @property
    def final_energy(self) -> float: ...
    @property
    def final_fmax(self) -> float: ...
    @property
    def final_grad_rms(self) -> float: ...

class WeightedTerms:
    """Kernels for a neighbour-driven evaluation, each with its special-bonds weights.


    Opaque: hand it to an integrator. Taking it apart would mean

    re-deciding which member is which and how its close neighbours are

    scaled -- the two things ``PotentialCompiler.compile_typed`` decides once.

    """

    def __len__(self) -> int: ...

class _PotentialLike(Protocol):
    """A Python force provider (``molpy.ff.potential.Potential``)."""
    def evaluate(self, pos: ArrayF, /) -> tuple[float, ArrayF]: ...

class Potentials:
    """Composite of the one ``Potential`` concept — itself a potential.

    ``Potentials()`` is empty; ``push`` **moves** members in (a ``PairLjCut``,
    another ``Potentials`` such as one ``ExplicitTerms.compile`` built, or an
    object with ``evaluate(pos) -> (energy, forces)``). The engine is
    unit-agnostic: nothing scales the energy or forces implicitly.
    """

    def __init__(self) -> None: ...
    def __len__(self) -> int: ...
    def push(self, potential: PairLjCut | Potentials | _PotentialLike) -> None: ...
    def evaluate(self, arg: _FrameLike | ArrayF) -> tuple[float, ArrayF]:
        """Energy and forces (``Potential::evaluate``): ``(energy, forces)``,
        forces ``(N, 3)``. ``arg`` is a :class:`Frame` (its ``atoms``
        coordinates) or flat ``[x0, y0, z0, ...]`` coordinates."""

class PotentialCompiler:
    """Compiles a ``ForceField`` into evaluable kernels.

    Owns a copy of the force field taken at construction; later edits to that
    ``ForceField`` do not reach it. ``compile(frame)`` binds a typed frame,
    pricing every pair of atoms; ``compile_typed(frame)`` builds the kernels
    of a neighbour-driven (MD) evaluation. Both weigh a pair by the frame's
    special pairs (``pairs``) and price it only inside its style's declared
    ``cutoff`` (``r < cutoff``, as LAMMPS).
    """

    def __new__(cls, forcefield: _ForceFieldLike) -> Self: ...
    def compile(self, frame: _FrameLike) -> Potentials: ...
    def compile_typed(self, frame: _FrameLike) -> WeightedTerms: ...

# ---------------------------------------------------------------------------
# simulation — molrs::simulation (molpy.simulation)
# ---------------------------------------------------------------------------

class Thermostat:
    """A thermostat, named by its algorithm."""

    @final
    class Langevin(Thermostat):
        """A Langevin bath of friction ``γ``."""

        __match_args__ = ("temperature", "friction", "seed")
        def __new__(cls, temperature: float, friction: float, seed: int) -> Self: ...
        @property
        def temperature(self) -> float: ...
        @property
        def friction(self) -> float: ...
        @property
        def seed(self) -> int: ...

    @final
    class NoseHoover(Thermostat):
        """A Nosé–Hoover chain, ``Q = N_f·k·T·tau²``."""

        __match_args__ = ("temperature", "tau", "chain_length")
        def __new__(cls, temperature: float, tau: float, chain_length: int) -> Self: ...
        @property
        def temperature(self) -> float: ...
        @property
        def tau(self) -> float: ...
        @property
        def chain_length(self) -> int: ...

    @final
    class VRescale(Thermostat):
        """Stochastic velocity rescaling."""

        __match_args__ = ("temperature", "tau", "seed")
        def __new__(cls, temperature: float, tau: float, seed: int) -> Self: ...
        @property
        def temperature(self) -> float: ...
        @property
        def tau(self) -> float: ...
        @property
        def seed(self) -> int: ...

class Barostat:
    """An isotropic barostat, named by its algorithm."""

    @final
    class Berendsen(Barostat):
        """Berendsen's first-order relaxation."""

        __match_args__ = ("pressure", "tau", "bulk_modulus")
        def __new__(cls, pressure: float, tau: float, bulk_modulus: float) -> Self: ...
        @property
        def pressure(self) -> float: ...
        @property
        def tau(self) -> float: ...
        @property
        def bulk_modulus(self) -> float: ...

    @final
    class CRescale(Barostat):
        """Stochastic cell rescaling."""

        __match_args__ = ("pressure", "tau", "bulk_modulus")
        def __new__(cls, pressure: float, tau: float, bulk_modulus: float) -> Self: ...
        @property
        def pressure(self) -> float: ...
        @property
        def tau(self) -> float: ...
        @property
        def bulk_modulus(self) -> float: ...

    @final
    class MonteCarlo(Barostat):
        """Monte Carlo volume moves."""

        __match_args__ = ("pressure", "frequency", "seed")
        def __new__(cls, pressure: float, frequency: int, seed: int) -> Self: ...
        @property
        def pressure(self) -> float: ...
        @property
        def frequency(self) -> int: ...
        @property
        def seed(self) -> int: ...

    @final
    class Mtk(Barostat):
        """The Martyna–Tobias–Klein equations of motion."""

        __match_args__ = ("pressure", "tau")
        def __new__(cls, pressure: float, tau: float) -> Self: ...
        @property
        def pressure(self) -> float: ...
        @property
        def tau(self) -> float: ...

class ForceTolerance:
    """A minimisation's force tolerance, named by its norm."""

    @final
    class MaxAtom(ForceTolerance):
        """The largest force on one atom."""

        __match_args__ = ("value",)
        def __new__(cls, value: float) -> Self: ...
        @property
        def value(self) -> float: ...

    @final
    class Rms(ForceTolerance):
        """The root mean square of the force components."""

        __match_args__ = ("value",)
        def __new__(cls, value: float) -> Self: ...
        @property
        def value(self) -> float: ...

    @final
    class Norm(ForceTolerance):
        """The length of the force vector."""

        __match_args__ = ("value",)
        def __new__(cls, value: float) -> Self: ...
        @property
        def value(self) -> float: ...

@final
class Velocities:
    """Maxwell–Boltzmann velocities drawn at the start of a stage."""

    def __new__(cls, temperature: float, seed: int) -> Self: ...
    @property
    def temperature(self) -> float: ...
    @property
    def seed(self) -> int: ...

@final
class Minimize:
    """An energy minimisation stage."""

    def __new__(
        cls,
        name: str,
        minimizer: str,
        tolerance: ForceTolerance,
        max_iterations: int,
        *,
        energy_tolerance: float | None = None,
        max_evaluations: int | None = None,
    ) -> Self: ...
    @property
    def name(self) -> str: ...
    @property
    def minimizer(self) -> str: ...
    @property
    def tolerance(self) -> ForceTolerance: ...
    @property
    def max_iterations(self) -> int: ...
    @property
    def energy_tolerance(self) -> float | None: ...
    @property
    def max_evaluations(self) -> int | None: ...

@final
class Dynamics:
    """A stretch of molecular dynamics."""

    def __new__(
        cls,
        name: str,
        n_steps: int,
        timestep: float,
        *,
        thermostat: Thermostat | None = None,
        barostat: Barostat | None = None,
        constraints: str = "none",
        velocities: Velocities | None = None,
        trajectory_every: int | None = None,
        thermo_every: int | None = None,
    ) -> Self: ...
    @property
    def name(self) -> str: ...
    @property
    def n_steps(self) -> int: ...
    @property
    def timestep(self) -> float: ...
    @property
    def thermostat(self) -> Thermostat | None: ...
    @property
    def barostat(self) -> Barostat | None: ...
    @property
    def constraints(self) -> str: ...
    @property
    def velocities(self) -> Velocities | None: ...
    @property
    def trajectory_every(self) -> int | None: ...
    @property
    def thermo_every(self) -> int | None: ...

@final
class Simulation:
    """Stages run in order, every value in one unit preset."""

    def __new__(cls, units: str, stages: Sequence[Minimize | Dynamics]) -> Self: ...
    @property
    def units(self) -> str: ...
    @property
    def stages(self) -> list[Minimize | Dynamics]: ...
    def stage(self, name: str) -> Minimize | Dynamics: ...

class Lbfgs:
    """L-BFGS geometry optimizer over a force-field Potential — the mirror of
    ``molrs::optimize::Lbfgs``.

    Knobs live on ``__new__`` (defaults: Rust ``LbfgsSettings::DEFAULT``).
    Every door relaxes its input **in place** and returns the report(s).
    """

    def __new__(
        cls,
        potentials: Potentials,
        *,
        fmax: float = ...,
        max_steps: int = ...,
        max_step: float = ...,
        memory: int = ...,
        etol: float = ...,
        ftol: float = ...,
        max_evals: int | None = ...,
    ) -> Self:
        """Defaults: ``fmax=0.05``, ``max_steps=500``, ``max_step=0.2``,
        ``memory=8``; ``etol``/``ftol`` off (``0``), ``max_evals``
        unbounded. The first criterion met stops the run."""
    def minimize(self, frame: Frame) -> OptimizationReport:
        """Relax ``frame``'s atoms in place; a bool ``atoms.free`` column marks
        the movable atoms (fixed ones still enter every evaluation)."""
    def minimize_coords(self, coords: ArrayF) -> OptimizationReport:
        """Relax a C-contiguous float64 ``(N, 3)`` array in place, every atom
        free."""
    def minimize_batch(self, coords: ArrayF) -> list[OptimizationReport]:
        """Relax a C-contiguous float64 ``(B, N, 3)`` stack in place, each
        structure independently; one report per structure."""

#: A param value of a type annotation or style: a number, a string, or a
#: float64 array (a cmap ``grid``). Numbers and strings are stamped; an
#: array stays on the type.
type AssignmentParamValue = float | int | str | ArrayF

#: What a ``TypeAssignment`` writes under one key of one graph element: a scalar is
#: stamped and defines nothing; ``(style, name, endpoints, params)`` stamps
#: ``name`` and every number or string param and defines the type ``name``
#: on ``endpoints`` (atom-type names; empty for an atom type) under the
#: style. An array param stays on the type.
type Annotation = (
    str
    | bool
    | int
    | float
    | tuple[str, str, Sequence[str], dict[str, AssignmentParamValue]]
)

class TypeAssignment:
    """What a typifier's ``assign`` assigns to one graph.

    ``nodes`` is positional against ``graph.atoms``; ``links`` maps a relation
    kind to rows positional against that kind's own rows, so an improper never
    shifts a dihedral position. A key is a relation view class (``Bond``,
    ``Angle``, ``Dihedral``, ``Improper``, ``Port``; rows as ``graph.bonds`` …
    ``graph.ports``) or a block name (``"bonds"``, or a term block such as
    ``"urey_bradleys"``; rows as ``graph.terms(block)``). A type annotation under a kind defines a
    type of the category whose block the kind is (``urey_bradleys`` →
    ``urey_bradley``). Any other key raises ``TypeError``, a kind named twice
    ``ValueError``. ``styles`` are ``(category, style, params)`` to declare,
    in order; ``pairs`` are ``(style, name, endpoints, params)`` pair rows.
    ``special_bonds`` is ``(lj, coul)``, each a length-3 sequence of 1-2 /
    1-3 / 1-4 weights. It is adopted when the output has declared none. Two
    declared triples that differ raise ``ValueError`` and change nothing.
    Omitted, the output's weights stay."""

    def __new__(
        cls,
        nodes: Sequence[Mapping[str, Annotation]],
        links: Mapping[type | str, Sequence[Mapping[str, Annotation]]] | None = None,
        *,
        styles: Sequence[tuple[str, str, dict[str, AssignmentParamValue]]] = (),
        pairs: Sequence[
            tuple[str, str, Sequence[str], dict[str, AssignmentParamValue]]
        ] = (),
        special_bonds: tuple[Sequence[float], Sequence[float]] | None = None,
    ) -> Self: ...

class Typifier(Generic[_TGraph]):
    """The base of every graph typifier: one ``assign`` hook plus the output
    force field its typing accumulates.

    A subclass implements ``assign`` (and optionally ``source_forcefield``) and nothing
    else; defining ``typify`` on a subclass raises ``TypeError`` at class
    creation. The native classes extend this base and only construct; they
    are subclassable, but a subclass of one that defines ``assign`` or
    ``source_forcefield`` raises ``TypeError`` (they run in Rust)."""

    def __new__(cls, *_args: object, **_kwargs: object) -> Self: ...
    def assign(self, graph: _TGraph) -> TypeAssignment:
        """Type ``graph`` and return what it assigns.

        ``assign`` may write intermediate results (generated topology, perceived
        bond types) onto the graph it is given; ``typify`` always gives it a
        private copy. The base raises ``NotImplementedError``; a native class
        runs its Rust matcher."""
    @final
    def typify(self, mol: _TGraph) -> _TGraph:
        """Do not override; the only writer of ``forcefield()``.

        Copies ``mol`` (as ``copy.copy(mol)``), calls ``assign`` on the copy,
        and writes the match onto the copy and the output. Returns the typed copy; ``mol`` is untouched.
        ``mol`` must be an ``Atomistic`` (anything else raises ``TypeError``).
        Raises ``NotImplementedError`` without an ``assign`` and ``ValueError``
        when the match does not fit the graph or contradicts the output (which
        is then unchanged)."""
    def forcefield(self) -> ForceField:
        """The accumulated output — exactly the definitions ``typify`` has
        assigned — returned as a copy.

        Edits to the copy do not reach the typifier; ``typify`` is the only
        writer. Before the first ``typify`` it is the seeded empty output."""
    def source_forcefield(self) -> ForceField:
        """The force field this typifier matches against, returned as a copy.

        The output starts as its empty likeness (name, declared units and
        special_bonds). A Python subclass that does not override it raises
        ``NotImplementedError``, and its output starts as an empty force field
        named after the class."""

class UffTypifier(Typifier[Atomistic]):
    """UFF atom typing and parameter assignment with the embedded main-group table."""

    def __new__(cls) -> Self: ...

class Mmff94Typifier(Typifier[Atomistic]):
    """MMFF94 (Halgren 1996) atom types, charges and bonded parameters.

    The variant is the class, never a flag. See ``Mmff94sTypifier`` for the
    "static" parameter set.

    ``typify`` labels the graph; ``PotentialCompiler(forcefield()).compile(frame)``
    compiles it. There is no one-step ``build`` — MMFF walks the same route as every other
    force field."""

    def __new__(cls) -> Self: ...

class Mmff94sTypifier(Typifier[Atomistic]):
    """MMFF94s (Halgren 1999) — the "static" set, for energy minimization.

    Differs from ``Mmff94Typifier`` only on delocalised trivalent nitrogen (MMFF
    numeric types 10 ``NC=O`` / 40 ``NC=C``): 11 out-of-plane rows and 42 torsion
    rows are re-parameterised so the nitrogen minimizes planar. ``typify`` bakes
    ``koop = +0.015`` (type 10) / ``+0.030`` (type 40) md*A*rad^-2 on those
    centres, where the improper kernel reads it as
    ``E_oop = 0.5 * 143.9325 * koop * chi**2`` (chi in radians). Every atom type
    and every bond / angle / stretch-bend / vdW / charge parameter is shared with
    MMFF94."""

    def __new__(cls) -> Self: ...

class OplsAaTypifier(Typifier[Atomistic]):
    """OPLS-AA atom types and bonded parameters; ``source`` is an OpenMM XML
    file (a path) or its content (``bytes`` / ``molpy.io.Text``; a plain
    ``str`` is refused), ``None`` for the embedded table. ``clp()`` is the
    embedded table with CL&P's ions. ``missing`` says what is done with a
    bond, angle or dihedral no row covers: ``"error"`` names them all,
    ``"skip"`` leaves them without a type, an :class:`Analogy` borrows the rows
    it names.

    A trigonal centre gets one improper, centre third, where the table has a row
    for it; one without a row (an amine N) gets none, which is not a missing
    term. Impropers already on the molecule are replaced."""

    def __new__(
        cls,
        source: os.PathLike[str] | bytes | Text | None = None,
        *,
        missing: Literal["error", "skip"] | Analogy = "error",
    ) -> Self: ...
    @staticmethod
    def clp(*, missing: Literal["error", "skip"] | Analogy = "error") -> OplsAaTypifier:
        """CL&P's ions laid over OPLS-AA: ionic liquids, their salts, and
        molecules that carry an ionic group.

        ``missing=Analogy.clp()`` lends published rows to the terms CL&P does
        not publish. An ion outside the tables raises ``ValueError``."""

type AtdParameterSet = Literal["bcc", "abcg2", "gas", "gaff", "gaff2", "amber", "sybyl"]

class AtdTypifier(Typifier[Atomistic]):
    """antechamber atom types — one rule engine over seven ``ATOMTYPE_*.DEF`` tables.

    ``parameter_set`` is the antechamber ``-at`` flag and is **required**: seven
    tables exist, they disagree, and there is no default. An atom no rule matches
    raises ``ValueError`` — the table's catch-all ``"DU"`` names no type.

    ``bond_orders`` says which bond orders the types follow:
    ``BondOrderSource.Connectivity`` (the core default) judges them from the
    connectivity alone, as antechamber's ``bondtype -j full`` does, ignoring
    the molecule's own; ``BondOrderSource.Stated`` keeps the molecule's
    orders."""

    def __new__(
        cls,
        *,
        parameter_set: AtdParameterSet,
        bond_orders: BondOrderSource = ...,
    ) -> Self: ...
    @property
    def parameter_set(self) -> AtdParameterSet: ...
    @property
    def bond_orders(self) -> BondOrderSource: ...

@final
class Parmchk:
    """Estimate the bonded terms GAFF lacks as AmberTools' ``parmchk2`` does,
    with no program run. An estimate above ``max_penalty`` is refused, one equal
    to it accepted; ``None`` accepts any."""

    def __new__(cls, *, max_penalty: float | None = None) -> Self: ...
    @property
    def max_penalty(self) -> float | None: ...

@final
class Analogy:
    """Give missing bonded terms the parameters of rows you name: ``borrow`` maps
    a missing type name to the type name it takes them from, both of the same
    force field. Nothing is searched or scored, so a borrowed term's type has no
    ``estimate_penalty``."""

    def __new__(cls, borrow: dict[str, str]) -> Self: ...
    @staticmethod
    def clp() -> Analogy:
        """The published rows lent to the terms CL&P does not publish, for
        :meth:`OplsAaTypifier.clp`."""

class GaffTypifier(Typifier[Atomistic]):
    """GAFF (``gaff.dat``) bonded terms and parameters for a molecule whose atoms
    already carry GAFF types (``AtdTypifier(parameter_set="gaff")``).

    Angles and dihedrals are regenerated from the bond graph, impropers built
    as tleap builds them (its atom order, centre third). Each term is a row of
    its own atom types or a wildcard row; ``missing`` says what is done with one
    that has neither: ``"error"`` names them all, ``"skip"`` leaves them without
    a type, :class:`Parmchk` estimates them as ``parmchk2`` does, an
    :class:`Analogy` borrows the rows it names. The type of an estimated term
    carries ``estimated``, ``estimate_method``, ``estimate_analog`` and, where
    scored, ``estimate_penalty``. They price nothing: every engine writer
    (LAMMPS, GROMACS, OpenMM, frcmod) passes them over, and
    ``ForceField.merge`` ignores them.

    Raises
    ------
    ValueError
        An :class:`Analogy` borrowing a row the table does not have; from
        :meth:`typify`, an untyped atom, a type the table does not declare, or
        terms ``missing`` refuses (all listed).
    """

    def __new__(
        cls, *, missing: Literal["error", "skip"] | Parmchk | Analogy = "error"
    ) -> Self: ...

class Gaff2Typifier(Typifier[Atomistic]):
    """GAFF 2 (``gaff2.dat``): as :class:`GaffTypifier`, for the atom types
    ``AtdTypifier(parameter_set="gaff2")`` stamps."""

    def __new__(
        cls, *, missing: Literal["error", "skip"] | Parmchk | Analogy = "error"
    ) -> Self: ...

class JoungCheathamTypifier(Typifier[Atomistic]):
    """Assign types, masses and charges to free monovalent ions for a water model."""

    def __new__(cls, *, water_model: Literal["tip3p", "spce", "tip4pew"]) -> Self: ...
    @property
    def water_model(self) -> Literal["tip3p", "spce", "tip4pew"]: ...

class SmartsTypifier(Typifier[Atomistic]):
    """Assign atom types from ordered (label, SMARTS) pairs.

    The first query atom identifies the atom to label. Only the first
    matching rule applies. Every atom must match. Rules are compiled
    once and require no external context labels.

    Raises:
        ValueError: For an empty table, invalid label or SMARTS, a
            context predicate or an uncovered atom during typing.
    """

    def __new__(cls, rules: Sequence[tuple[str, str]]) -> Self: ...

class ElementTypifier(Typifier[Atomistic]):
    """``molpy.ff.typifier.ElementTypifier`` — ``type`` labels from atomic
    numbers alone, with no force field.

    Atoms get ``type`` = the symbol their ``atomic_number`` names (e.g.
    ``"C"``); bonds, angles and dihedrals get their endpoint symbols joined
    with ``-`` in the byte-wise smaller orientation (bond O–H is ``"H-O"``).
    :meth:`forcefield` stays empty. Exported from :mod:`molpy.ff.typifier`
    only.

    Raises
    ------
    ValueError
        From :meth:`typify`, when an atom has no valid ``atomic_number`` or
        is the wildcard (``0``), or the molecule has impropers.
    """

    def __new__(cls) -> Self: ...

# ---------------------------------------------------------------------------
# Charge models — one calling convention
#
# Each model below takes a molecule (and optionally QM base charges) and
# returns one float64 charge per atom: `needs_equivalencing()` then
# `assign(mol, qm=None)`. That is a shared shape, not a shared base — the
# native classes inherit from nothing.
# ---------------------------------------------------------------------------

type BccParameterSet = Literal["bcc", "abcg2"]

@final
class SlaterShells:
    """Populations and inverse widths of spherical Slater electron shells."""

    def __new__(cls, populations: ArrayF, inverse_widths: ArrayF) -> Self: ...
    @staticmethod
    def from_rows(
        n_sites: int, rows: ArrayF, *, slots: int | None = None
    ) -> SlaterShells:
        """Pack sorted site, population and inverse-width rows."""
    @property
    def populations(self) -> ArrayF:
        """Electron counts per shell."""
    @property
    def inverse_widths(self) -> ArrayF:
        """Exponent per shell in reciprocal Å."""
    @property
    def counts(self) -> ArrayI64:
        """Number of supplied shells at each site."""
    def valence_first(self) -> tuple[ArrayF, ArrayF]:
        """Return population and inverse-width tables in outer-to-inner order."""
    def valence(
        self, core: ArrayF, *, step: float | None = None
    ) -> tuple[ArrayF, SlaterShells]:
        """Return effective core charges and a one-shell density per site."""
    def charges(self, core: ArrayF) -> ArrayF:
        """Net site charges after subtracting the electrons."""
    def core_charges(self, charges: ArrayF) -> ArrayF:
        """Unscreened charges after adding back the shell populations."""
    def charge_balance(self, core: ArrayF, charges: ArrayF) -> tuple[float, float]:
        """Total supplied charge and maximum absolute site discrepancy in e."""

@final
class AtomicMultipoles:
    """Cartesian dipoles and Buckingham quadrupoles with physical charge signs."""

    def __new__(
        cls, dipoles: ArrayF, quadrupoles: ArrayF, *, electron_density: bool = False
    ) -> Self: ...
    @property
    def dipoles(self) -> ArrayF:
        """Physical dipoles in e Å."""
    @property
    def quadrupoles(self) -> ArrayF:
        """Physical quadrupoles in e Å²."""
    @staticmethod
    def from_local(
        coefficients: ArrayF, axes: ArrayF, masks: ArrayBool
    ) -> AtomicMultipoles:
        """Combine five local components in the allowed Cartesian basis."""
    def local_components(self, axes: ArrayF, masks: ArrayBool) -> ArrayF:
        """Project Cartesian moments onto the allowed local components."""
    def quadrupole_residuals(self) -> tuple[float, float]:
        """Return maximum absolute trace and transpose difference in e Å²."""

def molecular_dipoles(
    positions: ArrayF,
    charges: ArrayF,
    dipoles: ArrayF | None = None,
    *,
    origin: ArrayF | None = None,
) -> ArrayF:
    """Sum molecular dipoles, broadcasting only the optional leading frame axis."""

def molecular_moments(
    positions: ArrayF,
    charges: ArrayF,
    dipoles: ArrayF | None = None,
    quadrupoles: ArrayF | None = None,
    *,
    origin: Sequence[float] | ArrayF | None = None,
) -> tuple[ArrayF, ArrayF]:
    """Combine site charges and physical moments about a common origin in Å."""

@final
class EspGrid:
    """Electrostatic probes around a fixed set of charge and dipole sites."""

    def __new__(
        cls, probes: ArrayF, positions: ArrayF, *, coulomb: float = 1.0
    ) -> Self: ...
    @property
    def charge_design(self) -> ArrayF:
        """Coulomb coefficients with one column per site."""
    def charge_quadratic(self, target: ArrayF) -> tuple[ArrayF, ArrayF, float]:
        """Return the Gram matrix, right-hand side and constant of the mean square."""
    def dipole_quadratic(
        self, target: ArrayF, directions: ArrayF
    ) -> tuple[ArrayF, ArrayF, float]:
        """Return quadratic terms for one signed amplitude per dipole vector."""
    def potential(self, charges: ArrayF, dipoles: ArrayF | None = None) -> ArrayF:
        """Return the potential on each probe."""
    def site_potential_field(
        self,
        core: ArrayF,
        *,
        shells: SlaterShells | None = None,
        moments: AtomicMultipoles | None = None,
    ) -> tuple[ArrayF, ArrayF]:
        """Potential (P, N) and field (P, N, 3) from individual sites."""
    def density_potential(
        self, core: ArrayF, shells: SlaterShells | None, moments: AtomicMultipoles
    ) -> ArrayF:
        """Evaluate point multipoles with optional Slater screening."""
    def fit_charges(
        self,
        target: ArrayF,
        classes: Sequence[int] | ArrayI64 | npt.NDArray[np.uint64],
        total_charge: float,
        *,
        prior: ArrayF | None = None,
        restraint: float = 0.0,
        rcond: float = 1e-12,
    ) -> ArrayF:
        """Fit site charges constrained by class and total molecular charge."""

@final
class MultipoleFrames:
    """Geometry-independent reference atoms for local permanent multipoles."""

    NONE: ClassVar[int]
    ZX: ClassVar[int]
    AXIAL: ClassVar[int]
    BISECT: ClassVar[int]
    PAIR: ClassVar[int]
    THREE: ClassVar[int]
    NORMAL: ClassVar[int]
    LINE: ClassVar[int]

    def __new__(cls, recipes: ArrayI64) -> Self: ...
    @staticmethod
    def from_topology(
        topology: Topology,
        atomic_numbers: Sequence[int] | npt.NDArray[np.integer[Any]],
        ranks: Sequence[int] | npt.NDArray[np.integer[Any]],
        *,
        linear: Sequence[bool] | ArrayBool | None = None,
        planar: Sequence[bool] | ArrayBool | None = None,
    ) -> MultipoleFrames:
        """Select local references by element, rank and geometry class."""
    @property
    def recipes(self) -> ArrayI64:
        """A copy of (N, 4) [axis kind, i, j, k] with zero-based references."""
    def basis(self, positions: ArrayF) -> tuple[ArrayF, ArrayBool]:
        """Return x, y, z as rows and five allowed dipole and quadrupole components.

        A leading frame dimension, when present, is preserved.
        """

class BccModel:
    """AM1-BCC / ABCG2 bond-charge corrections.

    ``assign`` is the whole model: it averages the raw QM charges over the
    topological-equivalence classes (antechamber's ``-eq 1``) and then corrects
    them. ``correct`` is the correction stage alone, for base charges that are
    already equivalenced. The increments are pairwise antisymmetric, so the total
    charge is conserved to machine precision; nothing is renormalized."""

    def __new__(cls, *, parameter_set: BccParameterSet) -> Self: ...
    @property
    def parameter_set(self) -> BccParameterSet: ...
    def needs_equivalencing(self) -> bool: ...
    def assign(self, mol: Atomistic, qm: ArrayF | None = None) -> ArrayF: ...
    def correct(self, mol: Atomistic, am1: ArrayF) -> ArrayF: ...

class MullikenModel:
    """The pass-through: the QM charges it was handed, bit for bit."""

    def __init__(self) -> None: ...
    def needs_equivalencing(self) -> bool: ...
    def assign(self, mol: Atomistic, qm: ArrayF | None = None) -> ArrayF: ...

class GasteigerModel:
    """Gasteiger / PEOE charges (``antechamber -c gas``) — no QM input needed.

    ``qm`` is accepted and ignored, so that a caller holding an unknown model can
    call every model the same way."""

    def __init__(self) -> None: ...
    def needs_equivalencing(self) -> bool: ...
    def assign(self, mol: Atomistic, qm: ArrayF | None = None) -> ArrayF: ...

# ---------------------------------------------------------------------------
# Record / Trajectory / Observables
# ---------------------------------------------------------------------------

class Trajectory:
    """An in-memory frame sequence with optional per-frame ``step`` / ``time``
    labels; a slice is the sub-trajectory with its labels."""

    def __new__(
        cls,
        frames: Sequence[Frame],
        step: ArrayI64 | None = None,
        time: ArrayF | None = None,
    ) -> Self: ...
    def __len__(self) -> int: ...
    @overload
    def __getitem__(self, key: int, /) -> Frame: ...
    @overload
    def __getitem__(self, key: slice, /) -> Trajectory: ...
    def map(self, func: Callable[[Frame], Frame]) -> Trajectory: ...
    @property
    def frames(self) -> list[Frame]: ...
    @property
    def step(self) -> ArrayI64 | None: ...
    @property
    def time(self) -> ArrayF | None: ...

type _ObservableScalarValue = npt.NDArray[Any] | float | int | bool | str | list[str]

class ObservableRecord:
    """A named observable and its metadata: ``ObservableRecord(name, kind,
    values)`` as ``ObservableRecord::new(name, kind, values)`` in Rust.
    ``kind`` is ``"scalar"``, ``"vector"`` or another spelling carried
    verbatim."""

    def __new__(
        cls,
        name: str,
        kind: str,
        values: _ObservableScalarValue,
        description: str = "",
        unit: str | None = None,
        axes: list[str] | None = None,
        time_dependent: bool = False,
        sampling: str | None = None,
        domain: str | None = None,
        target: str | None = None,
    ) -> Self: ...
    @property
    def name(self) -> str: ...
    @property
    def values(self) -> npt.NDArray[Any] | list[str] | str: ...
    @property
    def kind(self) -> str: ...
    @property
    def description(self) -> str: ...
    @property
    def unit(self) -> str | None: ...
    @property
    def axes(self) -> list[str]: ...
    @property
    def time_dependent(self) -> bool: ...
    @property
    def sampling(self) -> str | None: ...
    @property
    def domain(self) -> str | None: ...
    @property
    def target(self) -> str | None: ...

# ---------------------------------------------------------------------------
# Analysis (molpy.compute, mirrors molrs::compute)
#
# One class per `ComputeSpec.all()` entry, under the core name. `__init__` takes
# configuration only (every optional setting `None` = the core default);
# `compute(...)` takes the data as keyword arguments named after the core
# input fields. A frames compute takes one sequence per field, an entry per
# frame. Results are read-only and are passed on to the next compute as is.
# The structural `Compute` protocol is pure Python (`molrs/compute/_protocol.py`).
# ---------------------------------------------------------------------------

# A partition: a 1-D unsigned-int label array or a partition result.
type Partition = (
    npt.NDArray[np.unsignedinteger[Any]]
    | ClusterResult
    | KmeansResult
    | EnvironmentMatchResult
    | VoronoiDomainResult
)
# A feature matrix: a 2-D float64 array or a descriptor result.
type FeatureMatrix = ArrayF | SteinhardtResult | LocalDescriptorsResult | PcaResult

@final
class AngularSeparationGlobal:
    """Angles between ``(N, 4)`` query quaternions and ``(M, 4)`` reference
    ones (``molrs::compute::AngularSeparationGlobal``)."""
    def __new__(cls, *, equivalent_orientations: bool | None = None) -> Self: ...
    def compute(
        self, *, query: ArrayF, reference: ArrayF
    ) -> AngularSeparationGlobalResult: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class AngularSeparationGlobalResult:
    """Angles between query and reference orientations
    (``molrs::compute::AngularSeparationGlobalResult``)."""
    @property
    def angles(self) -> ArrayF: ...

@final
class AngularSeparationNeighbor:
    """Angles between the orientations of neighbouring particles
    (``molrs::compute::AngularSeparationNeighbor``)."""
    def __new__(cls, *, equivalent_orientations: bool | None = None) -> Self: ...
    def compute(
        self,
        *,
        neighbors: Neighbors,
        query_orientations: ArrayF,
        point_orientations: ArrayF,
    ) -> AngularSeparationNeighborResult: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class AngularSeparationNeighborResult:
    """Angles between neighbouring orientations
    (``molrs::compute::AngularSeparationNeighborResult``)."""
    @property
    def angles(self) -> ArrayF: ...

@final
class Axis:
    """A uniform binning axis: ``n_bins`` half-open bins over ``[min, max)``
    (``molrs::compute::Axis``)."""
    def __new__(cls, min: float, max: float, n_bins: int) -> Self: ...
    @property
    def centers(self) -> ArrayF: ...
    @property
    def edges(self) -> ArrayF: ...
    @property
    def max(self) -> float: ...
    @property
    def min(self) -> float: ...
    @property
    def n_bins(self) -> int: ...
    @property
    def width(self) -> float: ...

@final
class BondOrientationalOrder:
    """Bond-orientational order diagram on a ``(theta, phi)`` grid
    (``molrs::compute::BondOrientationalOrder``)."""
    def __new__(cls, n_theta: int, n_phi: int) -> Self: ...
    def compute(self, *, neighbors: Neighbors) -> BondOrientationalOrderResult: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class BondOrientationalOrderResult:
    """Bond counts and density (``bond_order``, bonds per steradian) on a
    ``(polar theta, azimuth phi)`` grid (``molrs::compute::BondOrientationalOrderResult``)."""
    @property
    def bond_order(self) -> ArrayF: ...
    @property
    def phi_edges(self) -> ArrayF: ...
    @property
    def raw_counts(self) -> npt.NDArray[Any]: ...
    @property
    def theta_edges(self) -> ArrayF: ...

@final
class CenterOfMass:
    """Mass-weighted centre of each group (``molrs::compute::CenterOfMass``)."""
    def __init__(self) -> None: ...
    def compute(
        self,
        *,
        positions: ArrayF,
        simbox: Box | None = None,
        partition: Partition,
        masses: ArrayF,
    ) -> CenterOfMassResult: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class CenterOfMassResult:
    """Centres of mass (``molrs::compute::CenterOfMassResult``): one row of
    ``centers`` and one ``total_masses`` entry per group key in ``groups``."""
    @property
    def centers(self) -> ArrayF: ...
    @property
    def groups(self) -> npt.NDArray[Any]: ...
    @property
    def total_masses(self) -> ArrayF: ...

@final
class Cluster:
    """Connected components of a neighbour table (``molrs::compute::Cluster``)."""
    def __new__(cls, *, min_cluster_size: int | None = None) -> Self: ...
    def compute(
        self, *, pairs: Neighbors, merge: Partition | None = None
    ) -> ClusterResult: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class ClusterResult:
    """Connected clusters (``molrs::compute::ClusterResult``); a partition."""
    @property
    def cluster_idx(self) -> npt.NDArray[Any]: ...
    @property
    def cluster_keys(self) -> list[npt.NDArray[Any]]: ...
    @property
    def cluster_sizes(self) -> npt.NDArray[Any]: ...
    @property
    def n_clusters(self) -> int: ...
    def sizes(self) -> list[tuple[int, int]]: ...

@final
class Percolation:
    """Percolation of a bonded network in a periodic cell (Livraghi et al. 2021)."""
    def __new__(cls) -> Self: ...
    def compute(
        self, *, positions: npt.ArrayLike, simbox: Box, bonds: Sequence[Sequence[int]]
    ) -> PercolationResult: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class PercolationResult:
    """How a bonded network percolates (``molrs::compute::PercolationResult``)."""
    @property
    def component_idx(self) -> npt.NDArray[np.int64]: ...
    @property
    def n_components(self) -> int: ...
    @property
    def component_sizes(self) -> list[int]: ...
    @property
    def percolation_dims(self) -> list[int]: ...
    @property
    def translations(self) -> list[list[tuple[int, int, int]]]: ...
    @property
    def unwrap_images(self) -> npt.NDArray[np.int64]: ...
    def max_dim(self) -> int: ...

@final
class RingPiercing:
    """Bonds that pass through a ring, by minimum image
    (``molrs::compute::RingPiercing``)."""
    def __new__(cls, *, radius_fraction: float) -> Self: ...
    def compute(
        self,
        *,
        positions: npt.ArrayLike,
        simbox: Box,
        bonds: Sequence[Sequence[int]],
        rings: Sequence[Sequence[int]],
    ) -> RingPiercingResult: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class RingPiercingResult:
    """Ring piercings: bond ``bond_idx[k]`` passes through ring ``ring_idx[k]``."""
    @property
    def ring_idx(self) -> npt.NDArray[Any]: ...
    @property
    def bond_idx(self) -> npt.NDArray[Any]: ...
    @property
    def n_piercings(self) -> int: ...

@final
class CloseContacts:
    """Neighbour pairs more than ``exclude_bonds`` bonds apart
    (``molrs::compute::CloseContacts``)."""
    def __new__(cls, *, exclude_bonds: int) -> Self: ...
    def compute(
        self, *, pairs: Neighbors, bonds: Sequence[Sequence[int]]
    ) -> CloseContactsResult: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class CloseContactsResult:
    """Close contacts: ``(n, 2)`` sorted pairs ``i < j`` and their distances (Å)."""
    @property
    def pairs(self) -> npt.NDArray[Any]: ...
    @property
    def distances(self) -> npt.NDArray[np.float64]: ...
    @property
    def n_contacts(self) -> int: ...

@final
class ResidueContacts:
    """Minimum or soft minimum atom distance for each residue pair."""
    def __new__(
        cls,
        *,
        scheme: str | None = None,
        ignore_nonprotein: bool | None = None,
        soft_min_beta: float | None = None,
    ) -> Self: ...
    def compute(
        self,
        *,
        topology: Frame,
        positions: ArrayF,
        residue_pairs: Sequence[Sequence[int]]
        | npt.NDArray[np.integer[Any]]
        | None = None,
        boxes: Sequence[Box] | None = None,
        protein: Sequence[bool] | ArrayBool | None = None,
    ) -> ResidueContactsResult: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class ResidueContactsResult:
    """Distances in Å, ordered pairs, candidate retention and atom selection."""
    @property
    def distances(self) -> ArrayF: ...
    @property
    def residue_pairs(self) -> npt.NDArray[np.uintp]: ...
    @property
    def retained(self) -> ArrayBool: ...
    @property
    def selected(self) -> ArrayBool: ...

@final
class CombinedDistribution:
    """Joint distribution of 2 or 3 internal coordinates over frames
    (``molrs::compute::CombinedDistribution``)."""
    def __new__(
        cls,
        observables: Sequence[str],
        axes: Sequence[Axis],
        *,
        sin_weight: Sequence[int] | None = None,
    ) -> Self: ...
    def compute(
        self,
        *,
        positions: Sequence[ArrayF],
        simbox: Sequence[Box | None] | None = None,
        tuples: Sequence[Sequence[Sequence[Sequence[int]]]],
    ) -> CombinedDistributionResult: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class CombinedDistributionResult:
    """A joint distribution (``molrs::compute::CombinedDistributionResult``):
    the N-D ``histogram`` and normalised ``density``, with which axes are
    sin θ-corrected."""
    @property
    def density(self) -> ArrayF: ...
    def free_energy(self, temperature: float) -> ArrayF: ...
    @property
    def histogram(self) -> Histogram: ...
    def marginal(self, axis: int) -> DistributionResult: ...
    @property
    def n_frames(self) -> int: ...
    @property
    def n_raw_samples(self) -> int: ...
    @property
    def sin_corrected(self) -> ArrayBool: ...

@final
class ComputeSpec:
    """The descriptor of one compute type (``molrs::compute::ComputeSpec``)."""
    @staticmethod
    def all() -> list[ComputeSpec]: ...
    @staticmethod
    def find(name: str) -> ComputeSpec | None: ...
    @property
    def form(self) -> Literal["single", "frames"]: ...
    def input(self, name: str) -> InputSpec | None: ...
    @property
    def inputs(self) -> list[InputSpec]: ...
    @property
    def name(self) -> str: ...
    def param(self, name: str) -> ParamSpec | None: ...
    @property
    def params(self) -> list[ParamSpec]: ...

@final
class ConductivitySumRule:
    """The conductivity sum rule ``∫ σ(ω) dω`` against its static value
    (``molrs::compute::ConductivitySumRule``)."""
    def __new__(
        cls, units: str | UnitPreset, *, tolerance: float | None = None
    ) -> Self: ...
    def compute(
        self,
        *,
        frequencies: ArrayF,
        conductivity: ArrayF,
        current_sq_mean: float,
        volume: float,
        temperature: float,
    ) -> SumRuleCheck: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class ContinuousCoordination:
    """Continuous coordination from Voronoi facet pyramids."""
    def __new__(
        cls,
        *,
        powers: Sequence[float] | None = None,
        compute_log: bool | None = None,
        compute_exp: bool | None = None,
    ) -> Self: ...
    def compute(self, *, cells: VoronoiCells) -> ContinuousCoordinationResult: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class ContinuousCoordinationResult:
    """Continuous coordination per particle
    (``molrs::compute::ContinuousCoordinationResult``)."""
    @property
    def coord(self) -> ArrayF: ...

@final
class CorrelationFunction:
    """Radial correlation of two per-point value arrays over a pair source
    (``molrs::compute::CorrelationFunction``)."""
    def __new__(cls, n_bins: int, r_max: float, r_min: float) -> Self: ...
    def compute(
        self, *, pairs: Neighbors | NeighborList, values_a: ArrayF, values_b: ArrayF
    ) -> CorrelationFunctionResult: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class CorrelationFunctionResult:
    """A pair correlation of per-point values on radial bins
    (``molrs::compute::CorrelationFunctionResult``)."""
    @property
    def bin_centers(self) -> ArrayF: ...
    @property
    def bin_counts(self) -> npt.NDArray[Any]: ...
    @property
    def bin_edges(self) -> ArrayF: ...
    @property
    def correlation(self) -> ArrayF: ...

@final
class Correlator:
    """The one time-correlation estimator (``molrs::compute::Correlator``)."""
    def __new__(
        cls,
        kernel: str,
        max_lag: int,
        *,
        l: int | None = None,
        origins: str | None = None,
        mean: str | None = None,
        normalization: str | None = None,
        reduction: str | None = None,
        stride: int | None = None,
        dimension: int | None = None,
    ) -> Self: ...
    def compute(
        self,
        *,
        a: ArrayF,
        b: ArrayF | None = None,
        dt: float,
        boxes: Sequence[Box] | None = None,
    ) -> TimeCorrelation: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class CorrelatorAccumulator:
    """The streaming correlator (``molrs::compute::CorrelatorAccumulator``),
    made by :meth:`Msd.accumulator` / :meth:`Vacf.accumulator`."""
    def push(
        self,
        a: ArrayF,
        *,
        b: ArrayF | None = None,
        dt: float,
        simbox: Box | None = None,
    ) -> None:
        """Fold one ``(N, D)`` frame (``CorrelatorFrame``); a rejected frame
        leaves the state unchanged."""
    def finish(self) -> TimeCorrelation:
        """The correlation over every frame pushed so far (not consuming)."""
    @property
    def n_frames(self) -> int: ...

@final
class Cubatic:
    """Cubatic order of ``(N, 4)`` scalar-first quaternions by simulated annealing
    (``molrs::compute::Cubatic``)."""
    def __new__(
        cls,
        *,
        seed: int | None = None,
        initial_temp: float | None = None,
        cooling_rate: float | None = None,
        min_temp: float | None = None,
        n_steps: int | None = None,
        n_chains: int | None = None,
    ) -> Self: ...
    def compute(self, *, orientations: ArrayF) -> CubaticResult: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class CubaticResult:
    """Cubatic order, fitted frame, fourth-rank tensors and particle scores (``molrs::compute::CubaticResult``)."""
    @property
    def cubatic_tensor(self) -> ArrayF: ...
    @property
    def director_basis(self) -> ArrayF: ...
    @property
    def global_tensor(self) -> ArrayF: ...
    @property
    def order(self) -> float: ...
    @property
    def orientation(self) -> ArrayF: ...
    @property
    def particle_order(self) -> ArrayF: ...

@final
class CumulativeTrapezoid:
    """The running trapezoid integral of one channel of a correlation
    (``molrs::compute::CumulativeTrapezoid``) — a Green–Kubo integral."""
    def __new__(cls, *, n_lags: int | None = None) -> Self: ...
    def compute(
        self, *, correlation: TimeCorrelation, channel: int
    ) -> TimeCorrelation: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class CurrentAcf:
    """Current autocorrelation of a ``(T, 3)`` current series
    (``molrs::compute::CurrentAcf``)."""
    def __new__(
        cls,
        max_lag: int,
        *,
        normalization: str | None = None,
        stride: int | None = None,
        mean: str | None = None,
    ) -> Self: ...
    def compute(self, *, current: ArrayF, dt: float) -> TimeCorrelation: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class Ttcf:
    """Transient correlation of scalar switch-on trajectories (frames, trajectories)."""
    def __new__(cls, max_lag: int) -> Self: ...
    def compute(
        self, *, flux: ArrayF, observable: ArrayF | None = None, dt: float
    ) -> TimeCorrelation: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class DebyeFit:
    """Single-exponential (Debye) relaxation fit of one channel of a correlation
    (``molrs::compute::DebyeFit``)."""
    def __init__(self) -> None: ...
    def compute(
        self, *, correlation: TimeCorrelation, channel: int
    ) -> DebyeFitResult: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class DebyeFitResult:
    """A single-exponential fit ``C(t) = amplitude · exp(−t / tau)``
    (``molrs::compute::DebyeFitResult``) over ``n_samples`` lags."""
    @property
    def amplitude(self) -> float: ...
    @property
    def n_samples(self) -> int: ...
    @property
    def tau(self) -> float: ...

@final
class Derivative:
    """Finite-difference time derivative of a ``(T, C)`` series
    (``molrs::compute::Derivative``)."""
    def __new__(cls, stencil: str) -> Self: ...
    def compute(self, *, series: ArrayF, dt: float) -> ArrayF: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class DielectricSpectrumResult:
    """A complex permittivity ε(ω) = ``eps_real`` − i ``eps_imag`` at
    ``frequencies`` (``molrs::compute::DielectricSpectrumResult``)."""
    @property
    def eps_imag(self) -> ArrayF: ...
    @property
    def eps_real(self) -> ArrayF: ...
    @property
    def epsilon_inf(self) -> float: ...
    @property
    def frequencies(self) -> ArrayF: ...

@final
class DiffractionPattern:
    """A 2-D diffraction pattern of one snapshot projected along an axis
    (``molrs::compute::DiffractionPattern``)."""
    def __new__(
        cls,
        n_grid: int,
        sigma: float,
        *,
        axis: int | None = None,
        cutoff: float | None = None,
    ) -> Self: ...
    def compute(
        self, *, positions: ArrayF, simbox: Box
    ) -> DiffractionPatternResult: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class DiffractionPatternResult:
    """A 2-D diffraction pattern and the projected density image it was
    transformed from (``molrs::compute::DiffractionPatternResult``)."""
    @property
    def diffraction(self) -> ArrayF: ...
    @property
    def image(self) -> ArrayF: ...

@final
class DipoleAcf:
    """Dipole autocorrelation of a ``(T, 3)`` dipole series
    (``molrs::compute::DipoleAcf``)."""
    def __new__(
        cls,
        max_lag: int,
        *,
        normalization: str | None = None,
        stride: int | None = None,
        mean: str | None = None,
    ) -> Self: ...
    def compute(self, *, dipoles: ArrayF, dt: float) -> TimeCorrelation: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class DipoleAutocorrelationSpectrum:
    """ε(ω) by the dipole-autocorrelation route
    (``molrs::compute::DipoleAutocorrelationSpectrum``)."""
    def __new__(
        cls,
        units: str | UnitPreset,
        *,
        window: str | None = None,
        pad: int | None = None,
        epsilon_inf: float | None = None,
        plateau: tuple[float, float] | None = None,
        plateau_value: str | None = None,
    ) -> Self: ...
    def compute(
        self,
        *,
        correlation: TimeCorrelation,
        volume: float,
        temperature: float,
        boundary: str,
    ) -> DielectricSpectrumResult: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class DipoleMoment:
    """The dipole moment ``Σ q r`` of each group in each frame
    (``molrs::compute::DipoleMoment``)."""
    def __init__(self) -> None: ...
    def compute(
        self, *, positions: ArrayF, charges: ArrayF, partition: Partition | None = None
    ) -> DipoleMomentResult: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class DipoleMomentResult:
    """Dipole series per group (``molrs::compute::DipoleMomentResult``):
    ``moments[frame, group, :]`` for the group keys ``groups``."""
    @property
    def groups(self) -> npt.NDArray[Any]: ...
    @property
    def moments(self) -> ArrayF: ...
    def series(self, column: int) -> ArrayF: ...

@final
class DipoleRateCrossSpectrum:
    """ε(ω) by the dipole–current cross-correlation route
    (``molrs::compute::DipoleRateCrossSpectrum``)."""
    def __new__(
        cls,
        units: str | UnitPreset,
        *,
        window: str | None = None,
        pad: int | None = None,
        epsilon_inf: float | None = None,
    ) -> Self: ...
    def compute(
        self,
        *,
        correlation: TimeCorrelation,
        volume: float,
        temperature: float,
        boundary: str,
    ) -> DielectricSpectrumResult: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class DistributionFunction:
    """Distribution of one internal coordinate over frames
    (``molrs::compute::DistributionFunction``)."""
    def __new__(
        cls, observable: str, *, axis: Axis | None = None, n_bins: int | None = None
    ) -> Self: ...
    def compute(
        self,
        *,
        positions: Sequence[ArrayF],
        simbox: Sequence[Box | None] | None = None,
        tuples: Sequence[Sequence[Sequence[int]]],
    ) -> DistributionResult: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...
    def samples(
        self,
        *,
        positions: ArrayF,
        tuples: npt.NDArray[np.uintp],
        simbox: Box | None = None,
    ) -> ArrayF: ...

@final
class DistributionResult:
    """A 1-D distribution (``molrs::compute::DistributionResult``): the raw
    ``histogram``, the normalised ``density`` and, for an angular
    coordinate, the sin θ-corrected density."""
    @property
    def density(self) -> ArrayF: ...
    @property
    def density_sin_corrected(self) -> ArrayF | None: ...
    @property
    def histogram(self) -> Histogram: ...
    @property
    def n_frames(self) -> int: ...
    @property
    def n_raw_samples(self) -> int: ...

@final
class EinsteinHelfandSpectrum:
    """ε(ω) by the Einstein–Helfand route from the fluctuation dipole ACF
    (``molrs::compute::EinsteinHelfandSpectrum``), e.g. ``DipoleAcf``'s
    curve."""
    def __new__(
        cls,
        units: str | UnitPreset,
        *,
        window: str | None = None,
        pad: int | None = None,
        epsilon_inf: float | None = None,
    ) -> Self: ...
    def compute(
        self,
        *,
        correlation: TimeCorrelation,
        volume: float,
        temperature: float,
        boundary: str,
    ) -> DielectricSpectrumResult: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class ElapsedMsd:
    """All-origin MSD grouped by exact differences of physical timestamps."""
    def __new__(cls) -> Self: ...
    def accumulator(self) -> ElapsedMsdAccumulator: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class ElapsedMsdAccumulator:
    """Retains continuous positions at increasing finite times."""
    def push(self, a: ArrayF, *, time: float, simbox: Box | None = None) -> None: ...
    def finish(self) -> ElapsedMsdResult: ...

@final
class ElapsedMsdResult:
    """One row per lag, counting every frame at zero lag."""
    @property
    def lag_times(self) -> ArrayF: ...
    @property
    def counts(self) -> npt.NDArray[np.uintp]: ...
    @property
    def mean(self) -> ArrayF: ...
    @property
    def per_item(self) -> ArrayF: ...

@final
class Rmsf:
    """Stream per-atom fluctuations about the time mean."""
    def __new__(cls) -> Self: ...
    def accumulator(self) -> RmsfAccumulator: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class RmsfAccumulator:
    """Accept a fixed alignment reference on the first frame only."""
    def push(self, *, positions: ArrayF, reference: ArrayF | None = None) -> None: ...
    def finish(self) -> RmsfResult: ...

@final
class RmsfResult:
    """Population RMSF in selected atom order."""
    @property
    def rmsf(self) -> ArrayF: ...
    @property
    def n_frames(self) -> int: ...
    def residues(
        self, *, residue_indices: Sequence[int], masses: ArrayF, n_residues: int
    ) -> ArrayF: ...

@final
class EnergyDrift:
    """Energy drift per atom (``molrs::compute::EnergyDrift``) — a stream
    only: push ``(time, energy)`` per sample into :meth:`accumulator`."""
    def __new__(cls, n_atoms: int) -> Self: ...
    def accumulator(self) -> EnergyDriftAccumulator: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class EnergyDriftAccumulator:
    """The running fit of an :class:`EnergyDrift`."""
    def push(self, *, time: float, energy: float) -> None: ...
    def finish(self) -> EnergyDriftResult: ...

@final
class EnergyDriftResult:
    """The drift (per atom per time unit) and rms (per atom) of a conserved
    energy (``molrs::compute::EnergyDriftResult``)."""
    @property
    def drift(self) -> float: ...
    @property
    def duration(self) -> float: ...
    @property
    def n_samples(self) -> int: ...
    @property
    def rms(self) -> float: ...

@final
class EnvironmentMatch:
    """Pair all bond vectors one-to-one at distances strictly below threshold (Å).

    Registration fits a proper origin-fixed rotation for each assignment.
    """
    def __new__(
        cls,
        threshold: float,
        *,
        registration: bool | None = None,
        max_neighbors_for_registration: int | None = None,
    ) -> Self: ...
    def compute(self, *, neighbors: Neighbors) -> EnvironmentMatchResult: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class EnvironmentMatchResult:
    """Environment clusters (``molrs::compute::EnvironmentMatchResult``); a
    partition."""
    @property
    def cluster_idx(self) -> npt.NDArray[Any]: ...
    @property
    def fingerprints(self) -> list[ArrayF]: ...
    @property
    def n_clusters(self) -> int: ...

@final
class FiniteFieldPolarizability:
    """Polarizability by central finite differences of the group dipoles under
    ``±field`` (``molrs::compute::FiniteFieldPolarizability``)."""
    def __new__(cls, field: float) -> Self: ...
    def compute(self, *, plus: MolecularMoments, minus: MolecularMoments) -> ArrayF: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class Sasa:
    """Nonperiodic Shrake–Rupley solvent-accessible surface area."""
    def __new__(
        cls, *, probe_radius: float | None = None, n_sphere_points: int | None = None
    ) -> Self: ...
    def compute(
        self,
        *,
        positions: ArrayF,
        radii: ArrayF,
        residues: Sequence[int] | npt.NDArray[np.integer[Any]] | None = None,
        selection: ArrayBool | None = None,
    ) -> SasaResult: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class SasaResult:
    """Atom or residue areas in Å² and atom-level sampling details."""
    @property
    def areas(self) -> ArrayF: ...
    @property
    def mapping(self) -> npt.NDArray[np.uintp]: ...
    @property
    def n_exposed(self) -> npt.NDArray[np.uintp]: ...
    @property
    def selection(self) -> ArrayBool: ...

@final
class FreeVolume:
    """Monte Carlo accessible volume of a hard probe in a periodic cell
    (``molrs::compute::FreeVolume``). Lengths in Å."""
    def __new__(
        cls,
        probe_radius: float,
        *,
        n_samples: int | None = None,
        seed: int | None = None,
    ) -> Self: ...
    def compute(
        self, *, positions: ArrayF, radii: ArrayF, simbox: Box
    ) -> FreeVolumeResult: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class FreeVolumeResult:
    """Probe-accessible volume of one snapshot
    (``molrs::compute::FreeVolumeResult``). Volumes in Å³.
    ``bondi_fraction`` is present only for a point probe."""
    @property
    def accessible_fraction(self) -> float: ...
    @property
    def accessible_volume(self) -> float: ...
    @property
    def bondi_fraction(self) -> float | None: ...
    @property
    def box_volume(self) -> float: ...
    @property
    def n_accessible(self) -> int: ...
    @property
    def n_samples(self) -> int: ...
    @property
    def uncertainty(self) -> float: ...

@final
class GaussianDensity:
    """Gaussian-smeared density of points on a grid over the box
    (``molrs::compute::GaussianDensity``)."""
    def __new__(
        cls,
        dims: Sequence[int],
        sigma: float,
        *,
        r_max: float | None = None,
        reach: str | None = None,
    ) -> Self: ...
    def compute(self, *, positions: ArrayF, simbox: Box) -> GaussianDensityResult: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class GaussianDensityResult:
    """A Gaussian-smeared density on a grid
    (``molrs::compute::GaussianDensityResult``)."""
    @property
    def density(self) -> ArrayF: ...
    @property
    def grid(self) -> RegularGrid: ...

@final
class GreenKuboSpectrum:
    """ε(ω) by the Green–Kubo route from the current ACF
    (``molrs::compute::GreenKuboSpectrum``), e.g. ``CurrentAcf``'s curve."""
    def __new__(
        cls,
        units: str | UnitPreset,
        *,
        window: str | None = None,
        pad: int | None = None,
        epsilon_inf: float | None = None,
    ) -> Self: ...
    def compute(
        self,
        *,
        correlation: TimeCorrelation,
        volume: float,
        temperature: float,
        boundary: str,
    ) -> DielectricSpectrumResult: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class GyrationTensor:
    """Weighted gyration tensor of each group (``molrs::compute::GyrationTensor``)."""
    def __init__(self) -> None: ...
    def compute(
        self,
        *,
        positions: ArrayF,
        simbox: Box | None = None,
        partition: Partition,
        weights: ArrayF,
    ) -> GyrationTensorResult: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class GyrationTensorResult:
    """Gyration tensors (``molrs::compute::GyrationTensorResult``): a
    ``(3, 3)`` tensor per group key in ``groups``."""
    @property
    def groups(self) -> npt.NDArray[Any]: ...
    def radius_of_gyration(self) -> ArrayF: ...
    @property
    def tensors(self) -> ArrayF: ...

@final
class HBond:
    """One hydrogen bond (``molrs::compute::HBond``): donor, hydrogen and
    acceptor indices, the D···A distance (Å) and the D–H···A angle (deg)."""
    @property
    def acceptor(self) -> int: ...
    @property
    def angle(self) -> float: ...
    @property
    def distance(self) -> float: ...
    @property
    def donor(self) -> int: ...
    @property
    def hydrogen(self) -> int: ...

@final
class HBonds:
    """Geometric hydrogen-bond detection, frame by frame
    (``molrs::compute::HBonds``)."""
    @staticmethod
    def guess_hydrogens(
        masses: ArrayF,
        charges: ArrayF,
        *,
        categories: npt.NDArray[np.uint64] | None = None,
        min_mass: float = 0.9,
        max_mass: float = 1.1,
        min_charge: float = 0.3,
    ) -> ArrayU32: ...
    @staticmethod
    def guess_acceptors(
        charges: ArrayF,
        *,
        categories: npt.NDArray[np.uint64] | None = None,
        max_charge: float = -0.5,
    ) -> ArrayU32: ...
    @staticmethod
    def donor_hydrogen_pairs(topology: Topology, hydrogens: ArrayU32) -> ArrayU32: ...
    def __new__(
        cls,
        *,
        dist_cutoff: float | None = None,
        dist_kind: str | None = None,
        angle_cutoff: float | None = None,
        donor_acceptor_margin: float | None = None,
    ) -> Self: ...
    def compute(
        self,
        *,
        positions: ArrayF,
        donors: ArrayU32 | Sequence[Sequence[int]],
        acceptors: ArrayU32 | Sequence[int],
        pairs: Sequence[Neighbors],
    ) -> HBondsResult: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class HBondsResult:
    """The hydrogen bonds of every frame (``molrs::compute::HBondsResult``):
    ``per_frame[t]`` lists frame ``t``'s ``HBond``s, ``counts[t]`` their
    number."""
    def components(self, frame: int) -> npt.NDArray[Any]: ...
    @property
    def counts(self) -> npt.NDArray[Any]: ...
    @property
    def n_atoms(self) -> int: ...
    @property
    def per_frame(self) -> list[list[HBond]]: ...
    def presence(self) -> Presence | None: ...

@final
class Hexatic:
    """The k-atic bond order ``ψ_k`` of a 2-D system (``molrs::compute::Hexatic``)."""
    def __new__(cls, k: int) -> Self: ...
    def compute(
        self, *, neighbors: Neighbors, weights: ArrayF | None = None
    ) -> HexaticResult:
        """Average half-shell or directed bonds over one particle numbering.

        Particles without usable outgoing bonds have undefined (NaN) order.
        """
        ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class HexaticResult:
    """The k-atic order ``ψ_k`` per particle (``molrs::compute::HexaticResult``)."""
    @property
    def k(self) -> int: ...
    @property
    def psi(self) -> npt.NDArray[np.complex128]: ...

@final
class Histogram:
    """An N-D histogram (``molrs::compute::Histogram``): raw ``counts`` on
    ``axes``, the number of samples that fell in a bin (``binned``) and the
    volume of one bin."""
    @property
    def axes(self) -> list[Axis]: ...
    @property
    def bin_volume(self) -> float: ...
    @property
    def binned(self) -> float: ...
    @property
    def counts(self) -> ArrayF: ...
    @staticmethod
    def from_samples(axis: Axis, samples: ArrayF) -> Histogram: ...
    @property
    def probabilities(self) -> ArrayF: ...

@final
class InertiaTensor:
    """Moment of inertia tensor of each group (``molrs::compute::InertiaTensor``)."""
    def __init__(self) -> None: ...
    def compute(
        self,
        *,
        positions: ArrayF,
        simbox: Box | None = None,
        partition: Partition,
        masses: ArrayF,
    ) -> InertiaTensorResult: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class InertiaTensorResult:
    """Inertia tensors (``molrs::compute::InertiaTensorResult``): a ``(3, 3)``
    tensor per group key in ``groups``."""
    @property
    def groups(self) -> npt.NDArray[Any]: ...
    @property
    def tensors(self) -> ArrayF: ...

@final
class InputSpec:
    """One field of a compute's input (``molrs::compute::InputSpec``)."""
    @property
    def choices(self) -> list[str] | None: ...
    @property
    def kind(self) -> str: ...
    @property
    def name(self) -> str: ...
    @property
    def optional(self) -> bool: ...
    @property
    def upstream(self) -> Any | None: ...

@final
class KineticEnergy:
    """Kinetic energy ``½ Σ m v² · mvv2e`` (``molrs::compute::KineticEnergy``):
    the constants of the unit preset ``units`` (``KineticEnergy::new``), each
    replaceable — ``mvv2e`` (``with_mvv2e``), ``boltzmann``
    (``with_boltzmann``)."""
    def __new__(
        cls,
        units: str | UnitPreset,
        *,
        mvv2e: float | None = None,
        boltzmann: float | None = None,
    ) -> Self: ...
    def compute(self, *, masses: ArrayF, velocities: ArrayF) -> KineticEnergyResult: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class KineticEnergyResult:
    """A kinetic energy (``molrs::compute::KineticEnergyResult``) with the
    Boltzmann constant of its unit preset."""
    @property
    def boltzmann(self) -> float: ...
    @property
    def energy(self) -> float: ...
    def temperature(self, n_dof: int) -> float: ...

@final
class Kmeans:
    """K-means clustering of the rows of a feature matrix
    (``molrs::compute::Kmeans``)."""
    def __new__(
        cls, k: int, *, max_iter: int | None = None, seed: int | None = None
    ) -> Self: ...
    def compute(self, *, features: FeatureMatrix) -> KmeansResult: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class KmeansResult:
    """The k-means partition (``molrs::compute::KmeansResult``): one label per
    row and the ``(k, n_features)`` centroids. A partition."""
    @property
    def centroids(self) -> ArrayF: ...
    @property
    def labels(self) -> npt.NDArray[Any]: ...

@final
class LinearDensity:
    """Cartesian mass and signed charge profiles over frames."""
    def __new__(cls, *, bin_size: float | None = None) -> Self: ...
    def compute(
        self,
        *,
        positions: Sequence[ArrayF],
        simbox: Sequence[Box],
        masses: Sequence[ArrayF],
        charges: Sequence[ArrayF],
        partition: Sequence[Partition] | None = None,
    ) -> LinearDensityResult: ...
    def accumulator(self) -> LinearDensityAccumulator: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class LinearDensityAccumulator:
    def push(
        self,
        *,
        positions: ArrayF,
        simbox: Box,
        masses: ArrayF,
        charges: ArrayF,
        partition: Partition | None = None,
    ) -> None: ...
    def finish(self) -> LinearDensityResult: ...

@final
class LinearDensityResult:
    @property
    def bin_edges(self) -> ArrayF: ...
    @property
    def slice_volumes(self) -> ArrayF: ...
    @property
    def mass_density(self) -> ArrayF: ...
    @property
    def mass_density_stddev(self) -> ArrayF: ...
    @property
    def charge_density(self) -> ArrayF: ...
    @property
    def charge_density_stddev(self) -> ArrayF: ...
    @property
    def n_frames(self) -> int: ...

@final
class KramersKronig:
    """Kramers–Kronig consistency check of a ε(ω) spectrum
    (``molrs::compute::KramersKronig``)."""
    def __new__(
        cls,
        *,
        relative_tolerance: float | None = None,
        absolute_tolerance: float | None = None,
    ) -> Self: ...
    def compute(self, *, spectrum: DielectricSpectrumResult) -> KramersKronigCheck: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class KramersKronigCheck:
    """The Kramers–Kronig consistency of a spectrum
    (``molrs::compute::KramersKronigCheck``): ε′ ``recovered`` from ε″, its
    mean absolute error against ε′, the tolerance and the verdict."""
    @property
    def mae(self) -> float: ...
    @property
    def passed(self) -> bool: ...
    @property
    def recovered(self) -> ArrayF: ...
    @property
    def tolerance(self) -> float: ...

@final
class LinearFit:
    """Least-squares line through one channel of a correlation over a window of
    its lags (``molrs::compute::LinearFit``) — e.g. the diffusive regime of an
    MSD."""
    def __new__(cls, start: float, end: float) -> Self: ...
    def compute(
        self, *, correlation: TimeCorrelation, channel: int
    ) -> LinearFitResult: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class LinearFitResult:
    """A least-squares line ``slope · t + intercept``
    (``molrs::compute::LinearFitResult``) with its ``r2``, fitted over the
    lags ``[fit_start, fit_end]``."""
    @property
    def fit_end(self) -> int: ...
    @property
    def fit_start(self) -> int: ...
    @property
    def intercept(self) -> float: ...
    @property
    def r2(self) -> float: ...
    @property
    def slope(self) -> float: ...
    @property
    def fitted_change(self) -> float: ...
    def predict(self, x: float) -> float: ...
    def einstein_3d(self) -> float: ...

@final
class LocalBondProjection:
    """Project directed bonds onto finite nonzero ``(M, 3)`` axes at their supplied scale.
    Optional ``(n_points, 4)`` quaternions ``(w, x, y, z)`` express each bond
    ``(i, j)`` in point ``j``'s frame. Omit them for lab coordinates.
    """
    def __init__(self) -> None: ...
    def compute(
        self,
        *,
        neighbors: Neighbors,
        proj_vectors: ArrayF,
        orientations: ArrayF | None = None,
    ) -> LocalBondProjectionResult: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class LocalBondProjectionResult:
    """Both arrays have shape ``(n_pairs, n_axes)`` in neighbor table order.
    ``projections`` holds signed dot products. ``normed_projections`` divides
    them by bond length and contains NaN for zero-length bonds.
    """
    @property
    def normed_projections(self) -> ArrayF: ...
    @property
    def projections(self) -> ArrayF: ...

@final
class LabDensity:
    """Unsmeared number density on a fixed nonperiodic Cartesian grid."""
    def __new__(cls, grid: RegularGrid) -> Self: ...
    def accumulator(self) -> LabDensityAccumulator: ...
    def compute(self, *, positions: Sequence[ArrayF]) -> LabDensityResult: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class LabDensityAccumulator:
    """Streaming histogram returned by LabDensity.accumulator()."""
    def finish(self) -> LabDensityResult: ...
    def push(self, positions: ArrayF) -> None: ...

@final
class LabDensityResult:
    """Integer visits and mean density in Å⁻³, indexed by x, y, z."""
    @property
    def counts(self) -> npt.NDArray[np.uint64]: ...
    @property
    def density(self) -> ArrayF: ...
    @property
    def grid(self) -> RegularGrid: ...
    @property
    def n_frames(self) -> int: ...
    @property
    def voxel_volume(self) -> float: ...

@final
class LocalDensity:
    """Local number density within ``r_max`` of each point
    (``molrs::compute::LocalDensity``)."""
    def __new__(cls, r_max: float, *, diameter: float | None = None) -> Self: ...
    def compute(self, *, pairs: Neighbors | NeighborList) -> LocalDensityResult: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class LocalDensityResult:
    """Per-point neighbour count and local number density
    (``molrs::compute::LocalDensityResult``)."""
    @property
    def density(self) -> ArrayF: ...
    @property
    def n_neighbors(self) -> ArrayF: ...

@final
class LocalDescriptors:
    """Spherical-harmonic descriptors of every bond up to ``l_max``
    (``molrs::compute::LocalDescriptors``)."""
    def __new__(
        cls,
        l_max: int,
        *,
        mode: str | None = None,
        max_num_neighbors: int | None = None,
    ) -> Self: ...
    def compute(
        self, *, neighbors: Neighbors, orientations: ArrayF | None = None
    ) -> LocalDescriptorsResult: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class LocalDescriptorsResult:
    """Per-bond spherical-harmonic descriptors
    (``molrs::compute::LocalDescriptorsResult``); a feature matrix."""
    def descriptor(self, pair: int, l: int, m: int) -> Any | None: ...
    @property
    def features(self) -> ArrayF: ...
    @property
    def l_max(self) -> int: ...
    @property
    def n_sphs(self) -> int: ...

@final
class MolecularMoments:
    """Per-group moments from an integrated density
    (``molrs::compute::MolecularMoments``): the ``charges``, ``dipoles``
    and ``references`` of each group key in ``groups``."""
    @property
    def charges(self) -> ArrayF: ...
    @property
    def dipoles(self) -> ArrayF: ...
    @property
    def groups(self) -> npt.NDArray[Any]: ...
    @property
    def references(self) -> ArrayF: ...

@final
class Msd:
    """Mean-squared displacement (``molrs::compute::Msd``), the
    ``squared_displacement`` correlator — a stream only: push each frame's
    unwrapped ``(N, 3)`` positions into :meth:`accumulator`."""
    def __new__(
        cls,
        max_lag: int,
        *,
        origins: str | None = None,
        reduction: str | None = None,
        stride: int | None = None,
    ) -> Self: ...
    def accumulator(self) -> CorrelatorAccumulator: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class Nematic:
    """Nematic order of ``(N, 3)`` directors (``molrs::compute::Nematic``)."""
    def __init__(self) -> None: ...
    def compute(self, *, directors: ArrayF) -> NematicResult: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class NematicResult:
    """The nematic order tensor and director (``molrs::compute::NematicResult``)."""
    @property
    def director(self) -> ArrayF: ...
    @property
    def eigenvalues(self) -> ArrayF: ...
    @property
    def order(self) -> float: ...
    @property
    def q_tensor(self) -> ArrayF: ...

@final
class OneSidedSpectrum:
    """A one-sided spectrum (``molrs::compute::OneSidedSpectrum``):
    ``real`` and ``imag`` parts at ``frequencies``, from an ``n_fft``-point
    transform."""
    @property
    def frequencies(self) -> ArrayF: ...
    @property
    def imag(self) -> ArrayF: ...
    @property
    def n_fft(self) -> int: ...
    @property
    def real(self) -> ArrayF: ...

@final
class MassDensity:
    """Density in g/cm³ for masses in g/mol and volumes in nm³."""
    def __new__(cls) -> Self: ...
    def compute(self, *, masses: ArrayF, volumes: ArrayF) -> MassDensityResult: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class MassDensityResult:
    @property
    def density(self) -> ArrayF: ...

@final
class ContactSurvival:
    """Continuous survival conditioned on occupied, fully observable origins."""
    def __new__(cls, cutoff: float, max_lag: int) -> Self: ...
    def accumulator(self) -> ContactSurvivalAccumulator: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class ContactSurvivalAccumulator:
    def push(self, pairs: Neighbors | NeighborList, *, dt: float) -> None: ...
    def finish(self) -> TimeCorrelation: ...

@final
class BinaryTransport:
    """Fit five MSD and collective channels in Å² versus ps for a binary salt."""
    def __new__(cls, charge: float) -> Self: ...
    def compute(
        self,
        *,
        correlation: TimeCorrelation,
        pairs: int,
        volume: float,
        temperature: float,
    ) -> BinaryTransportResult: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class BinaryTransportResult:
    @property
    def d_plus(self) -> float: ...
    @property
    def d_minus(self) -> float: ...
    @property
    def pp(self) -> float: ...
    @property
    def mm(self) -> float: ...
    @property
    def pm(self) -> float: ...
    @property
    def self_pp(self) -> float: ...
    @property
    def self_mm(self) -> float: ...
    @property
    def distinct_pp(self) -> float: ...
    @property
    def distinct_mm(self) -> float: ...
    @property
    def sigma(self) -> float: ...
    @property
    def sigma_ne(self) -> float: ...
    @property
    def t_plus(self) -> float: ...

@final
class Rmsd:
    """Fit each frame once and measure ordered reporting groups."""
    def __new__(cls) -> Self: ...
    def compute(
        self,
        *,
        positions: ArrayF,
        reference: ArrayF,
        fit: Sequence[int],
        groups: Sequence[Sequence[int]],
        weights: ArrayF | None = None,
        group_weights: ArrayF | None = None,
    ) -> RmsdResult: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class RmsdResult:
    @property
    def fitted(self) -> ArrayF: ...
    @property
    def groups(self) -> ArrayF: ...

@final
class HelixGeometry:
    """Local and global geometry of ordered alpha-carbon segments."""
    def __new__(cls, *, ref_axis: Sequence[float] | ArrayF | None = ...) -> Self: ...
    def compute(
        self,
        *,
        positions: ArrayF,
        residue_indices: Sequence[int] | ArrayI64 | None = ...,
    ) -> HelixGeometryResult: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class HelixGeometryResult:
    @property
    def segments(self) -> npt.NDArray[np.uintp]: ...
    @property
    def skipped(self) -> npt.NDArray[np.uintp]: ...
    @property
    def local_origins(self) -> ArrayF: ...
    @property
    def local_axes(self) -> ArrayF: ...
    @property
    def local_twists(self) -> ArrayF: ...
    @property
    def local_heights(self) -> ArrayF: ...
    @property
    def local_bends(self) -> ArrayF: ...
    @property
    def global_axes(self) -> ArrayF: ...
    @property
    def global_tilts(self) -> ArrayF: ...

@final
class PersistenceLength:
    """Tangent correlation along ordered open polymer chains."""
    def __new__(cls) -> Self: ...
    def accumulator(self) -> PersistenceLengthAccumulator: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class PersistenceLengthAccumulator:
    def push(
        self,
        *,
        positions: npt.ArrayLike,
        chains: Sequence[Sequence[int]] | None = None,
        bonds: Sequence[Sequence[int]] | None = None,
    ) -> None: ...
    def finish(self) -> PersistenceLengthResult: ...

@final
class PersistenceLengthResult:
    @property
    def correlation(self) -> ArrayF: ...
    @property
    def counts(self) -> npt.NDArray[np.uint64]: ...
    @property
    def spacing(self) -> float: ...
    @property
    def distances(self) -> ArrayF: ...
    def fit(self) -> tuple[float, ArrayF]: ...

@final
class RouseModes:
    """Cosine modes of contiguous equal-length linear chains."""
    def __new__(cls, beads: int, modes: int) -> Self: ...
    def compute(self, *, positions: ArrayF) -> RouseModesResult: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class RouseModesResult:
    @property
    def amplitudes(self) -> ArrayF: ...

@final
class OriginMoments:
    """Lagged vector moments grouped by the label at each time origin."""
    def __new__(cls, n_groups: int, stride: int) -> Self: ...
    def compute(
        self, *, vectors: ArrayF, groups: ArrayF, lags: Sequence[int]
    ) -> OriginMomentsResult: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class OriginMomentsResult:
    @property
    def counts(self) -> ArrayF: ...
    @property
    def product(self) -> ArrayF: ...
    @property
    def normalized(self) -> ArrayF: ...
    @property
    def msd(self) -> ArrayF: ...
    @property
    def fourth(self) -> ArrayF: ...
    @property
    def alpha2(self) -> ArrayF: ...

@final
class BatOrder:
    """Order one molecule for bond-angle-torsion coordinates."""
    def __new__(cls) -> Self: ...
    def compute(
        self,
        *,
        bonds: Sequence[Sequence[int]],
        masses: ArrayF,
        initial_atom: int | None = None,
    ) -> BatOrderResult: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class BatOrderResult:
    @property
    def root(self) -> npt.NDArray[np.uintp]: ...
    @property
    def placements(self) -> npt.NDArray[np.uintp]: ...
    @property
    def primary(self) -> npt.NDArray[np.uintp]: ...

@final
class Bat:
    """Encode Cartesian frames in Å and radians."""
    def __new__(cls) -> Self: ...
    def compute(
        self,
        *,
        order: BatOrderResult,
        positions: ArrayF,
        boxes: Sequence[Box] | None = None,
    ) -> BatResult: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class BatResult:
    @property
    def coordinates(self) -> ArrayF: ...

@final
class BatCartesian:
    """Decode BAT rows into whole molecules."""
    def __new__(cls) -> Self: ...
    def compute(
        self, *, order: BatOrderResult, coordinates: ArrayF
    ) -> BatCartesianResult: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class BatCartesianResult:
    @property
    def positions(self) -> ArrayF: ...

@final
class ProteinTorsions:
    """Resolve one backbone, side-chain or paired Janin torsion family."""
    def __new__(cls, family: str) -> Self: ...
    def compute(
        self,
        *,
        atom_names: Sequence[str],
        atom_residues: Sequence[int],
        residue_names: Sequence[str],
        residue_chains: Sequence[int],
        positions: ArrayF,
        boxes: Sequence[Box] | None = None,
    ) -> ProteinTorsionsResult: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class ProteinTorsionsResult:
    @property
    def quartets(self) -> npt.NDArray[np.uintp]: ...
    @property
    def residues(self) -> npt.NDArray[np.uintp]: ...
    @property
    def angles(self) -> ArrayF: ...

@final
class TorsionStates:
    """Signed rotamers, unit-circle coordinates and adjacent simultaneous jumps."""
    def __new__(cls, trans_cutoff: float, chain_length: int) -> Self: ...
    def compute(self, *, angles: ArrayF) -> TorsionStatesResult: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class TorsionStatesResult:
    @property
    def states(self) -> ArrayF: ...
    @property
    def binary(self) -> ArrayF: ...
    @property
    def rotors(self) -> ArrayF: ...
    @property
    def fractions(self) -> ArrayF: ...
    @property
    def joint_jump(self) -> float: ...
    @property
    def independent_jump(self) -> float: ...
    @property
    def neighbor_given_jump(self) -> float: ...

@final
class StateTransitions:
    """Lagged transition kinetics and Chapman–Kolmogorov diagnostics."""
    def residence_groups(
        self, groups: ArrayF, classes: Sequence[int], thresholds: Sequence[int]
    ) -> ArrayF: ...
    def __new__(cls, n_states: int, n_groups: int) -> Self: ...
    def compute(
        self, *, states: ArrayF, groups: ArrayF, lag: int, dt: float
    ) -> StateTransitionsResult: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class StateTransitionsResult:
    @property
    def origin_counts(self) -> ArrayF: ...
    @property
    def counts(self) -> ArrayF: ...
    @property
    def probabilities(self) -> ArrayF: ...
    @property
    def conditional(self) -> ArrayF: ...
    @property
    def jump_probability(self) -> ArrayF: ...
    @property
    def exit_rate(self) -> ArrayF: ...
    @property
    def lifetime(self) -> ArrayF: ...
    @property
    def rate(self) -> float: ...
    @property
    def eigenvalues(self) -> ArrayF: ...
    @property
    def implied(self) -> ArrayF: ...
    @property
    def its_change(self) -> float: ...
    @property
    def ck2(self) -> float: ...
    @property
    def ck4(self) -> float: ...
    @property
    def direct2(self) -> ArrayF: ...
    @property
    def direct4(self) -> ArrayF: ...
    def distance(self, reference: ArrayF) -> float: ...
    @staticmethod
    def pooled(counts: ArrayF) -> ArrayF: ...

@final
class CoordinationEnvironment:
    """Classify polymer donor sites by their bound ions and co-ligands."""
    def __new__(
        cls, chain_length: int, donor_cutoff: float, ligand_cutoff: float
    ) -> Self: ...
    def compute(
        self, *, donors: Neighbors | NeighborList, ligands: Neighbors | NeighborList
    ) -> CoordinationEnvironmentResult: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class CoordinationEnvironmentResult:
    @property
    def labels(self) -> ArrayF: ...
    @property
    def nearest(self) -> ArrayF: ...
    @property
    def coordination(self) -> ArrayF: ...
    @property
    def ion_counts(self) -> ArrayF: ...

@final
class SiteExchange:
    """Count persistent site changes within and between linear chains."""
    def __new__(cls, chain_length: int, min_frames: int) -> Self: ...
    def compute(self, *, nearest: ArrayF, dt: float) -> SiteExchangeResult: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class SiteExchangeResult:
    @property
    def intra(self) -> float: ...
    @property
    def inter(self) -> float: ...
    @property
    def intra_rate(self) -> float: ...
    @property
    def inter_rate(self) -> float: ...
    @property
    def unbound(self) -> float: ...

@final
class DisplacementShells:
    """Distinct displacement dot products by initial radial or chain separation."""
    def __new__(
        cls, n_bins: int, stride: int, self_query: bool, chain_length: int
    ) -> Self: ...
    def compute(
        self,
        *,
        a: ArrayF,
        b: ArrayF,
        initial_a: ArrayF,
        initial_b: ArrayF,
        boxes: Sequence[Box],
        lags: Sequence[int],
    ) -> DisplacementShellsResult: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class DisplacementShellsResult:
    @property
    def tail_pairs(self) -> ArrayF: ...
    @property
    def tail_mean(self) -> ArrayF: ...
    def uniform_tail(self, background: ArrayF) -> ArrayF: ...
    @property
    def edges(self) -> ArrayF: ...
    @property
    def half_box(self) -> ArrayF: ...
    @property
    def counts(self) -> ArrayF: ...
    @property
    def correlation(self) -> ArrayF: ...
    @property
    def cumulative(self) -> ArrayF: ...
    @property
    def tail(self) -> ArrayF: ...
    @property
    def full(self) -> ArrayF: ...
    @property
    def origins(self) -> ArrayF: ...

@final
class OnsagerCorrelation:
    """Onsager cross-correlation of two ``(T, C)`` series
    (``molrs::compute::OnsagerCorrelation``)."""
    def __new__(cls, max_lag: int, *, stride: int | None = None) -> Self: ...
    def compute(
        self, *, a: ArrayF, b: ArrayF, dt: float, boxes: Sequence[Box] | None = None
    ) -> TimeCorrelation: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class PairPresence:
    """Pair presence with hysteresis over frames
    (``molrs::compute::PairPresence``): a pair enters at distance ``≤ r0`` and
    stays while within ``r1``."""
    def __new__(
        cls, r0: float, exclude_self: bool, *, r1: float | None = None
    ) -> Self: ...
    def compute(
        self, *, frames: Sequence[Neighbors | NeighborList]
    ) -> Presence | None: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class ParamSpec:
    """One configuration parameter of a compute (``molrs::compute::ParamSpec``)."""
    @property
    def choices(self) -> list[str] | None: ...
    @property
    def default(self) -> Any: ...
    @property
    def kind(self) -> str: ...
    @property
    def name(self) -> str: ...
    @property
    def required(self) -> bool: ...
    @property
    def required_in(self) -> Any | None: ...
    @property
    def same_as(self) -> Any | None: ...
    @property
    def scaled(self) -> Any | None: ...

@final
class Pca:
    """Principal component analysis of the rows of a feature matrix
    (``molrs::compute::Pca``)."""
    def __new__(cls, n_components: int, *, standardize: bool | None = None) -> Self: ...
    def compute(self, *, features: FeatureMatrix) -> PcaResult: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class PcaResult:
    """Fitted PCA with training scores, variance, column axes, mean and scale."""
    def transform(self, *, features: FeatureMatrix) -> ArrayF: ...
    @property
    def axes(self) -> ArrayF: ...
    @property
    def mean(self) -> ArrayF: ...
    @property
    def scale(self) -> ArrayF: ...
    @property
    def coords(self) -> ArrayF: ...
    @property
    def variance(self) -> ArrayF: ...
    @property
    def total_variance(self) -> float: ...

@final
class Plateau:
    """The mean of one channel of a correlation over a window of its lags
    (``molrs::compute::Plateau``) — e.g. the plateau of a Green–Kubo integral."""
    def __new__(cls, start: float, end: float) -> Self: ...
    def compute(
        self, *, correlation: TimeCorrelation, channel: int
    ) -> PlateauResult: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class PlateauResult:
    """The mean ``value`` (and its ``std``) of a curve over a window of
    ``n_samples`` lags (``molrs::compute::PlateauResult``)."""
    @property
    def n_samples(self) -> int: ...
    @property
    def std(self) -> float: ...
    @property
    def value(self) -> float: ...
    @property
    def sample_std(self) -> float: ...
    @property
    def sum(self) -> float: ...
    def rms(self) -> float: ...
    def contrast(self, other: PlateauResult) -> tuple[float, float]: ...

@final
class PmftR12:
    """PMFT in ``(r, θ1, θ2)`` of 2-D pairs (``molrs::compute::Pmft<R12>``)."""
    def __new__(cls, r_max: float, n_r: int, n_t1: int, n_t2: int) -> Self: ...
    def compute(
        self,
        *,
        pairs: Neighbors,
        orientations: ArrayF,
        query_orientations: ArrayF | None = None,
    ) -> PmftResult: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class PmftResult:
    """A potential of mean force on a pair-coordinate grid
    (``molrs::compute::PmftResult``): pair ``density`` and ``raw_counts``
    per bin, ``pmf = −ln(ρ / ρ_ref)`` (``+inf`` where nothing was binned)
    and the bin ``edges`` of each axis."""
    @property
    def density(self) -> ArrayF: ...
    @property
    def edges(self) -> list[ArrayF]: ...
    @property
    def pmf(self) -> ArrayF: ...
    @property
    def raw_counts(self) -> npt.NDArray[np.uint64]: ...

@final
class PmftXy:
    """PMFT in the ``(x, y)`` frame of a 2-D particle
    (``molrs::compute::Pmft<Xy>``)."""
    def __new__(cls, x_max: float, y_max: float, n_x: int, n_y: int) -> Self: ...
    def compute(
        self,
        *,
        pairs: Neighbors,
        orientations: ArrayF | None = None,
        query_orientations: ArrayF | None = None,
    ) -> PmftResult: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class PmftXyt:
    """PMFT in ``(x, y, θ)`` of 2-D pairs (``molrs::compute::Pmft<Xyt>``)."""
    def __new__(
        cls, x_max: float, y_max: float, n_x: int, n_y: int, n_t: int
    ) -> Self: ...
    def compute(
        self,
        *,
        pairs: Neighbors,
        orientations: ArrayF,
        query_orientations: ArrayF | None = None,
    ) -> PmftResult: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class PmftXyz:
    """PMFT in the ``(x, y, z)`` frame of a 3-D particle
    (``molrs::compute::Pmft<Xyz>``)."""
    def __new__(
        cls, x_max: float, y_max: float, z_max: float, n_x: int, n_y: int, n_z: int
    ) -> Self: ...
    def compute(
        self,
        *,
        pairs: Neighbors,
        orientations: ArrayF | None = None,
        query_orientations: ArrayF | None = None,
    ) -> PmftResult: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class PolarizabilityParts:
    """Split a polarizability series into its Raman invariants
    (``molrs::compute::PolarizabilityParts``)."""
    def __init__(self) -> None: ...
    def compute(self, *, alpha: ArrayF) -> PolarizabilityPartsResult: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class PolarizabilityPartsResult:
    """The rotational invariants of a polarizability series
    (``molrs::compute::PolarizabilityPartsResult``): ``isotropic`` ``(T, 1)``
    and ``anisotropic`` ``(T, 6)``."""
    @property
    def anisotropic(self) -> ArrayF: ...
    @property
    def isotropic(self) -> ArrayF: ...

@final
class PoreSizeDistribution:
    """Volume-weighted pore radii of a hard-sphere solid
    (``molrs::compute::PoreSizeDistribution``). The histogram is in radius, Å.
    A triclinic box is refused."""
    def __new__(cls, spacing: float, *, bin_width: float | None = None) -> Self: ...
    def compute(
        self, *, positions: ArrayF, radii: ArrayF, simbox: Box
    ) -> PoreSizeDistributionResult: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class PoreSizeDistributionResult:
    """Volume-weighted pore radii of one snapshot
    (``molrs::compute::PoreSizeDistributionResult``). Radii in Å.
    ``fraction`` and ``cumulative`` are fractions of the cell volume."""
    @property
    def cumulative(self) -> ArrayF: ...
    @property
    def fraction(self) -> ArrayF: ...
    @property
    def largest_cavity_radius(self) -> float: ...
    @property
    def radius(self) -> ArrayF: ...
    @property
    def void_fraction(self) -> float: ...
    @property
    def voxel_volume(self) -> float: ...

@final
class Presence:
    """A presence series (``molrs::compute::Presence``): ``values[t, k]`` is
    1 when pair ``pairs[k]`` is present at frame ``t``. Pass ``values`` to
    ``Survival`` as its ``presence``."""
    @property
    def pairs(self) -> npt.NDArray[np.uint32]: ...
    @property
    def values(self) -> ArrayF: ...

@final
class QlmTable:
    """Per-particle bond averages ``q_lm`` (or planar ``ψ_k``) of one order
    (``molrs::compute::QlmTable``)."""
    def bond_coherence(self, neighbors: Neighbors) -> ArrayF: ...
    @property
    def is_planar(self) -> bool: ...
    @property
    def n_particles(self) -> int: ...
    def norms(self) -> ArrayF: ...
    @property
    def order(self) -> int: ...
    def ql(self) -> ArrayF: ...
    @property
    def values(self) -> npt.NDArray[np.complex128]: ...
    def wl(self, normalize: bool) -> ArrayF: ...

@final
class RadicalVoronoi:
    """The radical (power) Voronoi tessellation of one snapshot
    (``molrs::compute::RadicalVoronoi``)."""
    def __init__(self) -> None: ...
    def compute(
        self, *, positions: ArrayF, simbox: Box, radii: ArrayF
    ) -> VoronoiCells: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class RamanSpectrum:
    """Raman spectrum from the isotropic and anisotropic polarizability
    correlations (``molrs::compute::RamanSpectrum``)."""
    def __new__(
        cls,
        *,
        window: str | None = None,
        pad: int | None = None,
        incident_frequency: float | None = None,
        averaged: bool | None = None,
    ) -> Self: ...
    def compute(
        self,
        *,
        isotropic: TimeCorrelation,
        anisotropic: TimeCorrelation,
        temperature: float | None = None,
    ) -> RamanSpectrumResult: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class RamanSpectrumResult:
    """A Raman spectrum (``molrs::compute::RamanSpectrumResult``): the
    isotropic and anisotropic intensities at ``frequencies_cm1``, the
    polarized / depolarized combinations when averaged, and the spectral
    resolution."""
    @property
    def anisotropic(self) -> ArrayF: ...
    @property
    def frequencies_cm1(self) -> ArrayF: ...
    @property
    def isotropic(self) -> ArrayF: ...
    @property
    def parallel(self) -> ArrayF | None: ...
    @property
    def perpendicular(self) -> ArrayF | None: ...
    @property
    def resolution(self) -> int: ...

@final
class SiteRdf:
    """A 3-D radial distribution for every ordered pair of sites."""
    def __new__(cls, n_bins: int, r_max: float, r_min: float) -> Self: ...
    def accumulator(self) -> SiteRdfAccumulator: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class SiteRdfAccumulator:
    """Push directed cross queries in stable selection order."""
    def push(self, pairs: Neighbors) -> None: ...
    def finish(self) -> SiteRdfResult: ...
    @property
    def n_frames(self) -> int: ...

@final
class SiteRdfResult:
    """Counts, RDF and mean cumulative counts by query, reference and bin."""
    @property
    def bin_centers(self) -> ArrayF: ...
    @property
    def bin_edges(self) -> ArrayF: ...
    @property
    def n_frames(self) -> int: ...
    @property
    def n_r(self) -> ArrayF: ...
    @property
    def rdf(self) -> ArrayF: ...
    @property
    def cdf(self) -> ArrayF: ...
    @property
    def volume(self) -> float: ...

@final
class Rdf:
    """Radial distribution function g(r) (``molrs::compute::Rdf``) — a stream
    only: push one pair source per frame into :meth:`accumulator`."""
    def __new__(
        cls,
        n_bins: int,
        r_max: float,
        r_min: float,
        *,
        dimensionality: int | None = None,
    ) -> Self: ...
    def accumulator(self) -> RdfAccumulator: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class RdfAccumulator:
    """The streaming g(r) accumulator (``molrs::compute::RdfAccumulator``)."""
    def push(self, pairs: Neighbors | NeighborList) -> None:
        """Fold one frame's pairs (box and ``dist_sq`` required); a rejected
        frame leaves the state unchanged."""
    def finish(self) -> RdfResult:
        """The g(r) over every frame pushed so far (not consuming)."""
    @property
    def n_frames(self) -> int: ...

@final
class RdfResult:
    """A radial distribution function (``molrs::compute::RdfResult``):
    ``rdf`` and the raw pair count per bin ``n_r`` on the bins, with the
    normalisation it used."""
    @property
    def bin_centers(self) -> ArrayF: ...
    @property
    def bin_edges(self) -> ArrayF: ...
    @property
    def dimensionality(self) -> int: ...
    @property
    def n_frames(self) -> int: ...
    @property
    def n_points(self) -> int: ...
    @property
    def n_query_points(self) -> int: ...
    @property
    def n_r(self) -> ArrayF: ...
    @property
    def r_min(self) -> float: ...
    @property
    def rdf(self) -> ArrayF: ...
    @property
    def self_query(self) -> bool: ...
    @property
    def volume(self) -> float: ...
    def coordination(self) -> ArrayF: ...
    @staticmethod
    def first_minimum(rdf: ArrayF, radius: int) -> int: ...

@final
class RegularGrid:
    """A regular 3-D voxel grid (``molrs::compute::RegularGrid``): ``origin``,
    the three cell ``basis`` vectors (rows), ``dims`` voxels per axis and the
    periodicity ``pbc`` of each axis."""
    def __new__(
        cls,
        origin: Sequence[float],
        basis: Sequence[Sequence[float]],
        dims: Sequence[int],
        pbc: Sequence[bool],
    ) -> Self: ...
    @property
    def basis(self) -> ArrayF: ...
    @staticmethod
    def centered(extent: Sequence[float], dims: Sequence[int]) -> RegularGrid: ...
    @property
    def dims(self) -> list[int]: ...
    @property
    def origin(self) -> list[float]: ...
    @staticmethod
    def over_box(box: Box, dims: Sequence[int]) -> RegularGrid: ...
    @property
    def pbc(self) -> list[bool]: ...
    @property
    def voxel_volume(self) -> float: ...

@final
class ReorientationAcf:
    """Legendre reorientation correlation ``⟨P_l(u(0)·u(t))⟩`` of ``(T, N, D)``
    vectors, each normalised (``molrs::compute::ReorientationAcf``) — the
    orientational autocorrelation (OACF); ``l <= 2`` runs by FFT."""
    def __new__(
        cls,
        l: int,
        max_lag: int,
        *,
        reduction: str | None = None,
        stride: int | None = None,
    ) -> Self: ...
    def compute(self, *, vectors: ArrayF, dt: float) -> TimeCorrelation: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class RotationalAutocorrelation:
    """Rotational autocorrelation of ``(T, N, 4)`` unit quaternions
    (``molrs::compute::RotationalAutocorrelation``)."""
    def __new__(cls, l: int, max_lag: int, *, reduction: str | None = None) -> Self: ...
    def compute(self, *, orientations: ArrayF, dt: float) -> TimeCorrelation: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class RouteAgreement:
    """Agreement of several ε(ω) routes on one system
    (``molrs::compute::RouteAgreement``)."""
    def __new__(
        cls, *, part: str | None = None, tolerance: float | None = None
    ) -> Self: ...
    def compute(
        self, *, spectra: Sequence[DielectricSpectrumResult]
    ) -> RouteAgreementCheck: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class RouteAgreementCheck:
    """The agreement of several ε(ω) routes
    (``molrs::compute::RouteAgreementCheck``): the RMS difference of every
    pair ``(i, j, rms)``, the largest and the verdict."""
    @property
    def max_rms(self) -> float: ...
    @property
    def pairwise(self) -> list[tuple[int, int, float]]: ...
    @property
    def passed(self) -> bool: ...

@final
class SolidLiquid:
    """Solid-liquid classification by bond coherence
    (``molrs::compute::SolidLiquid``)."""
    def __new__(
        cls,
        *,
        q_threshold: float | None = None,
        n_threshold: int | None = None,
        normalize_q: bool | None = None,
    ) -> Self: ...
    def compute(self, *, qlm: QlmTable, neighbors: Neighbors) -> SolidLiquidResult: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class SolidLiquidResult:
    """Solid-like bonds and particles (``molrs::compute::SolidLiquidResult``)."""
    @property
    def is_solid(self) -> ArrayBool: ...
    @property
    def l(self) -> int: ...
    @property
    def n_solid_bonds(self) -> npt.NDArray[Any]: ...

@final
class SpatialDistribution:
    """Spatial distribution of target atoms in the body frame of a rigid
    reference, over frames (``molrs::compute::SpatialDistribution``)."""
    def __new__(
        cls, grid: RegularGrid, *, bulk_density: float | None = None
    ) -> Self: ...
    def compute(
        self,
        *,
        positions: Sequence[ArrayF],
        simbox: Sequence[Box | None] | None = None,
        reference: Sequence[Sequence[int]],
        template: Sequence[ArrayF],
        target: Sequence[Sequence[int]],
        orientation: Sequence[Sequence[Sequence[int]] | None] | None = None,
    ) -> SpatialDistributionResult: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class SpatialDistributionResult:
    """A spatial distribution in a reference body frame
    (``molrs::compute::SpatialDistributionResult``)."""
    @property
    def counts(self) -> ArrayF: ...
    @property
    def density(self) -> ArrayF: ...
    @property
    def g_sdf(self) -> ArrayF | None: ...
    @property
    def grid(self) -> RegularGrid: ...
    @property
    def n_frames(self) -> int: ...
    @property
    def orientation(self) -> ArrayF | None: ...
    @property
    def voxel_volume(self) -> float: ...

@final
class Spectrum:
    """The one-sided Fourier transform of a real signal
    (``molrs::compute::Spectrum``)."""
    def __new__(cls, window: str, pad: int) -> Self: ...
    def compute(self, *, signal: ArrayF, dt: float) -> OneSidedSpectrum: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class SphereVoxelization:
    """Voxels covered by spheres of radius ``r_max`` around the points
    (``molrs::compute::SphereVoxelization``)."""
    def __new__(cls, dims: Sequence[int], r_max: float) -> Self: ...
    def compute(
        self, *, positions: ArrayF, simbox: Box
    ) -> SphereVoxelizationResult: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class SphereVoxelizationResult:
    """Occupied voxels of spheres on a grid
    (``molrs::compute::SphereVoxelizationResult``)."""
    @property
    def grid(self) -> RegularGrid: ...
    @property
    def raw_counts(self) -> npt.NDArray[Any]: ...
    @property
    def voxels(self) -> npt.NDArray[Any]: ...

@final
class StaticDielectric:
    """Static permittivity from the fluctuation of the total dipole
    (``molrs::compute::StaticDielectric``)."""
    def __new__(
        cls, units: str | UnitPreset, *, epsilon_inf: float | None = None
    ) -> Self: ...
    def compute(
        self, *, dipoles: ArrayF, volume: float, temperature: float, boundary: str
    ) -> StaticDielectricResult: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class StaticDielectricResult:
    """The static permittivity (``molrs::compute::StaticDielectricResult``):
    ``epsilon``, per-axis ``epsilon_axes``, the dipole moments behind it and
    the number of frames."""
    @property
    def dipole_mean(self) -> ArrayF: ...
    @property
    def dipole_sq_mean(self) -> ArrayF: ...
    @property
    def epsilon(self) -> float: ...
    @property
    def epsilon_axes(self) -> ArrayF: ...
    @property
    def epsilon_inf(self) -> float: ...
    @property
    def fluctuation(self) -> ArrayF: ...
    @property
    def n_frames(self) -> int: ...

@final
class StaticStructureFactorDebye:
    """Static structure factor by the Debye sum over all pairs
    (``molrs::compute::StaticStructureFactorDebye``)."""
    def __new__(
        cls, k_values: Sequence[float], *, sinc_tolerance: float | None = None
    ) -> Self: ...
    def compute(
        self, *, positions: ArrayF, simbox: Box | None = None
    ) -> StaticStructureFactorDebyeResult: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class StaticStructureFactorDebyeResult:
    """S(k) by the Debye sum (``molrs::compute::StaticStructureFactorDebyeResult``)."""
    @property
    def k_values(self) -> ArrayF: ...
    @property
    def n_particles(self) -> int: ...
    @property
    def sk(self) -> ArrayF: ...

@final
class StaticStructureFactorDirect:
    """Static structure factor from the density's Fourier components
    (``molrs::compute::StaticStructureFactorDirect``)."""
    def __new__(
        cls,
        *,
        k_vecs: Sequence[Sequence[float]] | None = None,
        k_max: float | None = None,
        n_bins: int | None = None,
    ) -> Self: ...
    def compute(
        self, *, positions: ArrayF, simbox: Box | None = None
    ) -> StaticStructureFactorDirectResult: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class StaticStructureFactorDirectResult:
    """S(k) on explicit or isotropically binned k-vectors
    (``molrs::compute::StaticStructureFactorDirectResult``)."""
    @property
    def k_magnitudes(self) -> ArrayF: ...
    @property
    def n_particles(self) -> int: ...
    @property
    def sk(self) -> ArrayF: ...

@final
class Steinhardt:
    """Steinhardt bond-orientational order (``molrs::compute::Steinhardt``)."""
    def __new__(
        cls,
        l: Sequence[int],
        *,
        average: bool | None = None,
        wl: bool | None = None,
        wl_normalize: bool | None = None,
    ) -> Self: ...
    def compute(
        self, *, neighbors: Neighbors, weights: ArrayF | None = None
    ) -> SteinhardtResult:
        """Average half-shell or directed bonds over one particle numbering.

        Particles without usable outgoing bonds have undefined (NaN) order.
        """
        ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class SteinhardtResult:
    """Steinhardt order parameters (``molrs::compute::SteinhardtResult``); a
    feature matrix."""
    @property
    def l(self) -> npt.NDArray[Any]: ...
    @property
    def ql(self) -> ArrayF: ...
    def qlm(self, l: int) -> QlmTable | None: ...
    @property
    def tables(self) -> list[QlmTable]: ...
    @property
    def wl(self) -> ArrayF | None: ...

@final
class SumRuleCheck:
    """The conductivity sum rule (``molrs::compute::SumRuleCheck``): the
    integral, its expected value, their relative error and the verdict."""
    @property
    def expected(self) -> float: ...
    @property
    def integral(self) -> float: ...
    @property
    def passed(self) -> bool: ...
    @property
    def relative_error(self) -> float: ...

@final
class Survival:
    """Survival correlation of a ``(T, C)`` presence series
    (``molrs::compute::Survival``), e.g. ``PairPresence``'s ``values``."""
    def __new__(
        cls,
        kind: str,
        max_lag: int,
        *,
        normalization: str | None = None,
        origin: str | None = None,
    ) -> Self: ...
    def compute(
        self,
        *,
        presence: ArrayF,
        dt: float,
        inner: ArrayF | None = None,
        n_reference: int | None = None,
    ) -> TimeCorrelation: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class TimeCorrelation:
    """A correlation curve (``molrs::compute::TimeCorrelation``):
    ``values[lag, channel]`` at ``lag_times[lag]``."""
    def __new__(cls, lag_times: ArrayF, values: ArrayF) -> Self: ...
    def __reduce__(self) -> tuple[type[TimeCorrelation], tuple[ArrayF, ArrayF]]: ...
    def channel(self, channel: int) -> ArrayF: ...
    @property
    def lag_times(self) -> ArrayF: ...
    @property
    def n_channels(self) -> int: ...
    @property
    def n_lags(self) -> int: ...
    @property
    def values(self) -> ArrayF: ...
    def normalized(self) -> TimeCorrelation: ...
    def difference(self, other: TimeCorrelation) -> TimeCorrelation: ...
    def log_log(self) -> TimeCorrelation: ...
    def decay_time(self, channel: int) -> float: ...
    def decay_crossing(self, channel: int) -> float | None: ...

@final
class UnwrapAccumulator:
    def push(
        self, positions: ArrayF, *, simbox: Box, images: ArrayI32 | None = None
    ) -> ArrayF: ...

@final
class Unwrap:
    """Unwrap a wrapped ``(T, N, 3)`` trajectory (``molrs::compute::Unwrap``),
    from int32 image flags when given, else by minimum image between frames."""
    def accumulator(self) -> UnwrapAccumulator: ...
    def __init__(self) -> None: ...
    def compute(
        self, *, positions: ArrayF, images: ArrayI32 | None = None, boxes: Sequence[Box]
    ) -> ArrayF: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class Vacf:
    """Velocity autocorrelation (``molrs::compute::Vacf``) — a stream only:
    push each frame's velocities as an ``(n_dof, 1)`` column into
    :meth:`accumulator`."""
    def __new__(
        cls,
        max_lag: int,
        *,
        normalization: str | None = None,
        stride: int | None = None,
        mean: str | None = None,
    ) -> Self: ...
    def accumulator(self) -> CorrelatorAccumulator: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class VanHove:
    """The van Hove correlation G(r, t) over a trajectory
    (``molrs::compute::VanHove``)."""
    def __new__(
        cls,
        axis: Axis,
        lags: Sequence[int],
        *,
        origins: str | None = None,
        stride: int | None = None,
        upper_edge: str | None = None,
    ) -> Self: ...
    def compute(self, *, positions: ArrayF, boxes: Sequence[Box]) -> VanHoveResult: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class VanHoveResult:
    """The self and distinct van Hove functions at each lag
    (``molrs::compute::VanHoveResult``)."""
    @property
    def dr(self) -> float: ...
    @property
    def g_distinct(self) -> ArrayF: ...
    @property
    def g_self(self) -> ArrayF: ...
    @property
    def lags(self) -> npt.NDArray[Any]: ...
    @property
    def r_centers(self) -> ArrayF: ...
    @property
    def r_edges(self) -> ArrayF: ...

@final
class VoronoiCells:
    """A tessellation (``molrs::compute::VoronoiCells``): the ``volumes`` of
    the cells, their ``faces`` and unordered ``vertices`` in the input image (Å)."""
    @property
    def dimension(self) -> int: ...
    @staticmethod
    def from_faces(
        volumes: ArrayF,
        offsets: npt.NDArray[np.uintp],
        neighbors: npt.NDArray[np.uintp],
        weights: ArrayF,
        distances: ArrayF,
        dimension: int,
    ) -> VoronoiCells: ...
    @property
    def faces(self) -> list[list[VoronoiFace]]: ...
    def neighbors(self, i: int) -> list[int]: ...
    def total_volume(self) -> float: ...
    @property
    def vertices(self) -> list[ArrayF] | None: ...
    @property
    def volumes(self) -> ArrayF: ...

@final
class VoronoiDomainAnalysis:
    """Connected domains of the cells a partition selects
    (``molrs::compute::VoronoiDomainAnalysis``)."""
    def __init__(self) -> None: ...
    def compute(
        self, *, cells: VoronoiCells, partition: Partition
    ) -> VoronoiDomainResult: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class VoronoiDomainResult:
    """Voronoi domains (``molrs::compute::VoronoiDomainResult``): the ``sizes``
    of the connected domains, their ``count``, the ``largest_fraction``
    and each cell's domain (``None`` outside every domain). A partition."""
    @property
    def count(self) -> int: ...
    @property
    def domain_of(self) -> list[int | None]: ...
    @property
    def largest_fraction(self) -> float: ...
    @property
    def sizes(self) -> npt.NDArray[Any]: ...

@final
class VoronoiFace:
    """One face of a Voronoi cell (``molrs::compute::VoronoiFace``): its
    ``area`` (Å²), ``neighbor`` index and ``vector`` to that image (Å)."""
    @property
    def area(self) -> float: ...
    @property
    def neighbor(self) -> int: ...
    @property
    def pyramid_volume(self) -> float: ...
    @property
    def vector(self) -> ArrayF | None: ...

@final
class VoronoiIntegration:
    """Integrate a density over the radical Voronoi cells of the atoms and sum
    the cells of each group (``molrs::compute::VoronoiIntegration``)."""
    def __new__(cls, unit: str) -> Self: ...
    def compute(
        self,
        *,
        positions: ArrayF,
        radii: ArrayF,
        nuclear_charges: ArrayF,
        partition: Partition,
        simbox: Box,
        grid: RegularGrid,
        density: ArrayF,
    ) -> MolecularMoments: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class VoronoiVoidAnalysis:
    """Cavities formed by connected void cells
    (``molrs::compute::VoronoiVoidAnalysis``)."""
    def __init__(self) -> None: ...
    def compute(
        self, *, cells: VoronoiCells, is_void: Sequence[bool], box_volume: float
    ) -> VoronoiVoidResult: ...
    @staticmethod
    def spec() -> ComputeSpec: ...
    def tunables(self) -> list[tuple[str, Any]]: ...

@final
class VoronoiVoidResult:
    """Voids (``molrs::compute::VoronoiVoidResult``): the cavity volumes
    (descending), their total and the void fraction of the box."""
    @property
    def cavity_volumes(self) -> ArrayF: ...
    @property
    def total_void_volume(self) -> float: ...
    @property
    def void_fraction(self) -> float: ...

# ---------------------------------------------------------------------------
# molpy.ff.potential — hand-built kernels (mirrors molpy/src/ff/potential.rs)
# ---------------------------------------------------------------------------

@final
class ExplicitTerms:
    """One style's terms over explicit instances
    (``molrs::ff::compile::ExplicitTerms``): ``atoms`` ``(n, arity)``, each
    per-term parameter a number (broadcast) or one value per term, as stored
    (angle values in degrees); style parameters (``cutoff``, ``coulomb``, an
    unregistered style's ``expression``) a number or a string. Works for
    every registered style, built-in or custom. A parameter the style does
    not declare raises ``TypeError``."""

    def __new__(
        cls,
        category: str,
        style: str,
        atoms: Sequence[Sequence[int]] | ArrayI64 | ArrayU32,
        *,
        charges: Sequence[float] | ArrayF | None = None,
        **params: float | str | Sequence[float] | Sequence[str] | ArrayF,
    ) -> Self: ...
    def compile(self) -> Potentials:
        """The terms' kernel, built as ``PotentialCompiler.compile`` builds
        it, one type per term. Refusals raise their ``molpy.ff.ir.IrError``
        subclass."""

class PairLjCut:
    """LAMMPS ``pair_style lj/cut``: the one-type cut Lennard-Jones / Mie
    kernel (``n``/``m`` exponents) a neighbour loop feeds (MD's nonbond
    kernel). A pair list with a row per pair is
    ``ExplicitTerms("pair", "lj/cut", pairs, epsilon=..., sigma=...).compile()``."""

    def __new__(
        cls,
        epsilon: float,
        sigma: float,
        cutoff: float,
        *,
        n: int = 12,
        m: int = 6,
        shifted: bool = True,
        smeared: bool = False,
    ) -> Self: ...
    @property
    def epsilon(self) -> float: ...
    @property
    def sigma(self) -> float: ...
    @property
    def cutoff(self) -> float: ...
    @property
    def n(self) -> int: ...
    @property
    def m(self) -> int: ...
    @property
    def shifted(self) -> bool: ...
    @property
    def smeared(self) -> bool: ...
    def pair_energy_force(
        self, r2: float, disp: Sequence[float]
    ) -> tuple[float, list[float]] | None:
        """Energy and force of one pair (``PairPotential::pair_energy_force``);
        ``None`` beyond the cutoff."""
    def evaluate_pairs(
        self, pos: ArrayF, neighbors: Neighbors, factor: ArrayF | None = None
    ) -> tuple[float, ArrayF]:
        """``(energy, forces)`` over every pair of ``neighbors`` (built with
        ``disp=True``; ``PairDriven::evaluate_pairs``), forces ``(N, 3)`` for
        the rows of ``pos``; ``factor`` is one weight per pair (``None``: all
        ones)."""

# ---------------------------------------------------------------------------
# molpy.md — in-process MD (mirrors molpy/src/md/mod.rs).
# Submodule stubbed as a class namespace, following the `keys` precedent.
# ---------------------------------------------------------------------------

class md:
    """The ``_core.md`` submodule (``molpy.md``).

    :class:`MD` walks the LAMMPS phase list. Potentials stay in
    ``molpy.ff.potential``. A run is in the LAMMPS units style ``MD`` is
    built with (default ``"lj"``); every input is in it and nothing is
    converted.
    """

    class Phase:
        """LAMMPS Verlet phase. Members are the phase names."""

        initial_integrate: Self
        post_integrate: Self
        pre_exchange: Self
        pre_neighbor: Self
        neighbor: Self
        pre_force: Self
        force: Self
        post_force: Self
        final_integrate: Self
        end_of_step: Self

    class VelocityVerlet:
        """NVE velocity Verlet (LAMMPS ``fix nve``). It steps by the run's
        timestep; the frame carries mass and state."""

        def __init__(self) -> None: ...

    class FixLangevin:
        """LAMMPS ``fix langevin`` at one temperature, at ``post_force``.
        ``temperature`` is in the run's temperature unit and ``damp`` in its
        time unit; the timestep and Boltzmann's constant are the run's."""

        def __init__(self, temperature: float, damp: float, *, seed: int) -> None: ...
        @property
        def temperature(self) -> float: ...

    class BerendsenBarostat:
        """Isotropic Berendsen pressure coupling (LAMMPS ``fix press/berendsen
        iso``) at ``end_of_step``: ``μ³ = 1 − (dt/tau)(pressure − P)/bulk_modulus``,
        the cell scaled about its centre. ``pressure`` and ``bulk_modulus`` in
        the run's pressure unit, ``tau`` in its time unit."""

        def __init__(
            self, pressure: float, tau: float, bulk_modulus: float
        ) -> None: ...
        @property
        def pressure(self) -> float: ...

    class MD:
        """Phase driver in one LAMMPS units style. :meth:`run` writes the
        frame it is given."""

        def __init__(self, *, units: str = "lj") -> None:
            """``units`` is the run's LAMMPS units style. Masses, lengths,
            the timestep, energies, forces, temperatures and pressures are all
            in it; a potential, force field or frame stating another style is
            refused. The timestep starts at the style's LAMMPS default."""
        @property
        def units(self) -> str: ...
        @property
        def timestep(self) -> float:
            """The timestep, in the style's time unit."""
        def set_timestep(self, dt: float) -> None:
            """LAMMPS ``timestep dt``, in the style's time unit."""
        @property
        def step(self) -> int:
            """The step index of the last force evaluation; it counts across
            runs."""
        def resume(self, step: int) -> None:
            """Continue from a frame written after step ``step`` (forces
            included): the next :meth:`run` takes its forces as that step's."""
        def set_integrator(self, integrator: "md.VelocityVerlet") -> None: ...
        def set_thermostat(self, thermostat: "md.FixLangevin") -> None: ...
        def set_barostat(self, barostat: "md.BerendsenBarostat") -> None:
            """Mount ``barostat``; every force provider must give a virial,
            and ``meta["pressure"]`` is written each step."""
        def set_neighbor(self, list: NeighborList, *, skin: float) -> None:
            """Mount ``list`` (moved in) as the run's neighbour list; pairs
            within ``list.cutoff - skin`` reach the pair kernels."""
        def set_evaluator(
            self,
            potential: PairLjCut | Potentials | WeightedTerms | Any,
            *,
            skin: float | None = None,
        ) -> None:
            """Mount the run's evaluator: native kernels, or a Python
            :class:`molpy.ff.potential.Potential` (``skin`` is its own
            neighbour search's margin; ``None`` is the style's LAMMPS
            default)."""
        def run(self, frame: Frame, n_steps: int) -> None: ...

    class MaxwellBoltzmann:
        """Velocities at exactly ``temperature`` in LAMMPS units style
        ``units`` (LAMMPS ``velocity create … dist gaussian``; optionally
        COM-free), in the style's velocity unit."""

        def __init__(
            self,
            temperature: float,
            *,
            units: str = "lj",
            seed: int = 0,
            remove_com: bool = True,
        ) -> None: ...
        @property
        def temperature(self) -> float: ...
        @property
        def seed(self) -> int: ...
        @property
        def remove_com(self) -> bool: ...
        @property
        def units(self) -> str: ...
        def velocities(self, pos: ArrayF, mass: ArrayF) -> ArrayF: ...
        def rigid_velocities(
            self, pos: ArrayF, mass: ArrayF, mol_id: npt.NDArray[np.uint64]
        ) -> ArrayF:
            """Draw rigid-body velocities at the configured temperature.

            Args:
                pos: Whole, unwrapped (N, 3) positions.
                mass: Positive per-atom masses in the selected units.
                mol_id: One unsigned 64-bit molecule label per atom.

            Returns:
                A (N, 3) float64 array in the selected velocity units.

            Raises:
                ValueError: Invalid inputs or a body of coincident atoms.
            """

class ir:
    """The ``_core.ir`` submodule: the force-field IR's vocabulary
    (``molrs::ff::ir``), surfaced as :mod:`molpy.ff.ir` — the category and
    style specs and, for what does not conform, the :class:`IrError`
    subclass named after the Rust variant. The registry that takes new
    categories and styles is :class:`style_registry`."""

    class IrError(ValueError):
        """A refusal of the force-field IR; the variant's fields are
        attributes (``category``, ``style``, ``param``, …)."""

    class UnknownCategoryError(IrError): ...
    class BadNameError(IrError): ...
    class ArityError(IrError): ...
    class BlockNameError(IrError): ...
    class ReservedParamError(IrError): ...
    class DuplicateParamError(IrError): ...
    class DimensionError(IrError): ...
    class ParseError(IrError): ...
    class UnboundVariableError(IrError): ...
    class UnknownFunctionError(IrError): ...
    class FunctionArityError(IrError): ...
    class PointError(IrError): ...
    class CoordinateMismatchError(IrError): ...
    class DerivativeError(IrError): ...
    class DisagreeError(IrError): ...
    class AsymmetricError(IrError): ...
    class SealedError(IrError): ...
    class ConflictError(IrError): ...
    class NoKernelError(IrError): ...
    class NoMixingError(IrError): ...
    class MissingParamError(IrError): ...
    class BadValueError(IrError): ...

    class KernelShapeError(IrError):
        """A kernel output of the wrong shape or dtype, or a Python kernel
        that raised (the original exception is ``__cause__``)."""

    class NoEngineFormError(IrError): ...
    class FormConflictError(IrError): ...
    class NoFormError(IrError): ...

    class OutOfImageError(IrError):
        """An exact form conversion refused; ``from_``, ``to``, ``type`` and
        ``reason`` name the row and the condition."""

    class MalformedError(IrError): ...

    class ParamSpec:
        """One parameter of a style: name, dimension (``"E/L^2"``), kind,
        default, mixing rule (pair styles), indexed family."""

        def __init__(
            self,
            name: str,
            dim: str = "1",
            *,
            kind: Literal["scalar", "array", "text"] = "scalar",
            rank: int | None = None,
            choices: Sequence[str] | None = None,
            default: float | str | None = None,
            mix: str | tuple[str, str] | None = None,
            indexed: bool = False,
        ) -> None: ...
        @property
        def name(self) -> str: ...
        @property
        def dim(self) -> str: ...
        @property
        def kind(self) -> Literal["scalar", "array", "text"]: ...
        @property
        def rank(self) -> int | None: ...
        @property
        def choices(self) -> list[str] | None: ...
        @property
        def default(self) -> ParamValue | None: ...
        @property
        def mix(self) -> str | tuple[str, str] | None: ...
        @property
        def indexed(self) -> bool: ...

    class StyleSpec:
        """A registered style, as ``styles()`` lists it."""

        @property
        def category(self) -> str: ...
        @property
        def name(self) -> str: ...
        @property
        def params(self) -> list[ir.ParamSpec]: ...
        @property
        def style_params(self) -> list[ir.ParamSpec]: ...
        @property
        def expression(self) -> str | None: ...
        @property
        def kernel(
            self,
        ) -> Literal["expression", "scalar", "compound", "constructor"] | None: ...
        @property
        def builtin(self) -> bool: ...
        @property
        def source(self) -> Literal["type_rows", "per_instance"]: ...
        @property
        def special(self) -> Literal["lj", "coul"] | None: ...
        @property
        def lammps(self) -> str | None: ...

    class CategorySpec:
        """A registered category, as ``categories()`` lists it."""

        @property
        def name(self) -> str: ...
        @property
        def arity(self) -> int: ...
        @property
        def pair(self) -> bool: ...
        @property
        def block(self) -> str: ...
        @property
        def coordinate(self) -> str: ...
        @property
        def order(self) -> str: ...
        @property
        def builtin(self) -> bool: ...

class style_registry:
    """The ``_core.style_registry`` submodule (``molrs::ff::style_registry``),
    surfaced as :mod:`molpy.ff.style_registry`."""

    class GlobalRegistry:
        """The process-wide registry every compile reads: register a category
        or a style — by an expression, a vectorised Python kernel, or both —
        list what is registered, evaluate a style on a batch of terms."""

        def __new__(cls) -> Self: ...
        def register_category(
            self,
            name: str,
            arity: int,
            *,
            coordinate: Literal[
                "compound", "distance", "angle", "dihedral", "improper"
            ] = "compound",
            order: Literal["reversible", "ordered", "unordered"] = "reversible",
        ) -> None: ...
        def register_style(
            self,
            category: str,
            name: str,
            *,
            params: Sequence[ir.ParamSpec] | Mapping[str, str] | None = None,
            style_params: Sequence[ir.ParamSpec] | Mapping[str, str] | None = None,
            expression: str | None = None,
            kernel: Callable[..., tuple[ArrayF, ArrayF]] | None = None,
            compound: bool = False,
            special: Literal["lj", "coul"] | None = None,
            samples: Sequence[Mapping[str, Any]] | None = None,
            replace: bool = False,
            lammps: str | None = None,
        ) -> None: ...
        def register_engine_form(
            self, engine: str, category: str, name: str, form: str
        ) -> None: ...
        def unregister_style(self, category: str, name: str) -> None: ...
        def styles(self, category: str | None = None) -> list[ir.StyleSpec]: ...
        def categories(self) -> list[ir.CategorySpec]: ...
        def evaluate(
            self,
            category: str,
            name: str,
            q: npt.ArrayLike | None = None,
            *,
            x: npt.ArrayLike | None = None,
            **params: Any,
        ) -> tuple[ArrayF, ArrayF]: ...

# ---------------------------------------------------------------------------
# Exports declared from the compiled module's own signatures.
#
# These are real `_core` exports whose declarations were missing here. The
# signatures below are the PyO3 `text_signature`s verbatim; annotations are
# only added where the parameter name fixes the type beyond doubt.
# ---------------------------------------------------------------------------

class RingSet:
    """
    The ring facts of a molecule: SSSR rings and the systems they fuse into.

    Returned by :func:`perceive_rings`, which runs the perception once; every
    method reads the result. Atoms are the molecule's own views; an atom
    argument must be an atom of that molecule (``ValueError`` otherwise).

    Not to be confused with :func:`assign_rings`, which *decorates* the graph
    with ring flags, in place. This type *reports*, and never touches the
    molecule.

    Examples
    --------
    >>> rings = molpy.perceive.perceive_rings(molpy.io.smiles.read_smiles("c1ccccc1").to_atomistic())
    >>> rings.n_rings()
    1
    >>> rings.ring_sizes()
    [6]
    """
    def is_atom_in_ring(self, atom: Atom) -> bool: ...
    def max_ring_system_size(self) -> int:
        """Atom count of the largest fused / bridged ring system
        (naphthalene → 10); ``0`` for an acyclic molecule."""
    def n_atom_rings(self, atom: Atom) -> int: ...
    def n_rings(self) -> int: ...
    def atom_ring_sizes(self) -> list[list[int]]:
        """Distinct sizes of rings containing each atom, in atom order."""
    def path_ring_sizes(self, max_atoms: int) -> dict[tuple[int, ...], int]:
        """Minimum ring sizes for consecutive paths in both orientations."""
    def ring_sizes(self) -> list[int]: ...
    def ring_systems(self) -> list[list[Atom]]: ...
    def rings(self) -> list[list[Atom]]: ...
    def smallest_ring_containing_atom(self, atom: Atom) -> int | None: ...

def infer_lammps_atom_style(frame: Frame) -> str: ...
