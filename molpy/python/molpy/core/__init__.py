"""The core data model — ``molrs::core``.

Every name is flat on :mod:`molpy.core`, as in Rust:

* The column store and the frame: :class:`Block`, :class:`Frame` and its
  metadata (:class:`FrameMeta`, :class:`MetaValue` typed scalars,
  :class:`MetaDocument` nested documents), :class:`Trajectory` and its
  :class:`ObservableRecord` records, and
  :exc:`BlockDtypeError` (a column value the store cannot hold; a
  ``TypeError``).
* Space: :class:`Box` (the periodic / triclinic simulation cell; Rust's
  ``SimBox``) built from a :class:`Cell`, neighbour search
  (:class:`NeighborList`, :class:`Neighbors`, :class:`NeighborQuery`,
  :class:`VerletSkin`), the regions
  (:class:`Sphere`, :class:`Cuboid`, :class:`Parallelepiped`,
  :class:`HalfSpace`, :class:`Cylinder`, :class:`Ellipsoid`,
  :class:`Polyhedron`, :class:`SphereUnion` and their Boolean composition
  :class:`Region`), :class:`TriMesh` and :class:`Trace`.
* The molecular graphs: the generic int-handle world :class:`MolGraph` and
  its peers :class:`Atomistic` / :class:`CoarseGrain` (typed graphs, not
  ``MolGraph`` subclasses), their live views — the one door to an entity's
  fields — (:class:`NodeRef`, :class:`Atom`,
  :class:`VirtualSite`, :class:`DrudeParticle`, :class:`MasslessSite`,
  :class:`Bead`, :class:`RelationRef`, :class:`Bond`, :class:`Angle`,
  :class:`Dihedral`, :class:`Improper`, :class:`CgBond`, :class:`Port`,
  :class:`Refs`), :class:`ExtractedSubgraph`,
  :class:`Element` and the index-only :class:`Topology`.
* Units: :class:`Unit`, :class:`Quantity`, :class:`UnitRegistry`,
  :class:`UnitPreset`, and :exc:`UnitsError` (a ``ValueError``).

Three vocabularies are submodules: :mod:`molpy.core.keys` (column, block
and frame-meta keys), :mod:`molpy.core.schema` (column and block
specifications) and :mod:`molpy.core.constants` (physical and engine
constants).

On top of the native model sit the selectors (:class:`Selection`, the molrs
selection language with its :class:`Formula` sibling and :exc:`SelectError`;
:class:`AtomIndexSelector`; the :class:`MaskPredicate` base), composable atom
filters over a :class:`Block` or :class:`Frame`, and :class:`TrajectorySplitter` with its
strategies (:class:`FrameIntervalStrategy`, :class:`TimeIntervalStrategy`,
:class:`CustomStrategy`, the :class:`SplitStrategy` base).
"""

import collections.abc

from molpy._core import (
    Angle,
    Atom,
    Atomistic,
    AtomMap,
    AtomPartition,
    Bead,
    Block,
    BlockDtypeError,
    Bond,
    BondNumber,
    BondOrder,
    Box,
    Cell,
    CgBond,
    CoarseGrain,
    CovalentViolation,
    Cuboid,
    Cylinder,
    Dihedral,
    DrudeParticle,
    Element,
    Ellipsoid,
    ExtractedSubgraph,
    Formula,
    Frame,
    FrameMeta,
    HalfSpace,
    Improper,
    Junction,
    MasslessSite,
    MetaDocument,
    MetaValue,
    MolGraph,
    NeighborList,
    NeighborQuery,
    Neighbors,
    NodeRef,
    ObservableRecord,
    Parallelepiped,
    Polyhedron,
    Port,
    Quantity,
    Refs,
    Region,
    RelationRef,
    SelectError,
    Sphere,
    SphereUnion,
    Topology,
    Trace,
    Trajectory,
    TriMesh,
    Unit,
    UnitPreset,
    UnitRegistry,
    UnitsError,
    VerletSkin,
    VirtualSite,
)

from molpy.core import constants, keys, schema

# `frame.meta` implements the full mapping protocol in Rust; this makes
# `isinstance(frame.meta, MutableMapping)` say so too.
collections.abc.MutableMapping.register(FrameMeta)

# Registration supplies isinstance only — MetaDocument implements its own
# surface. Callers that branch on Mapping rather than dict:
# molvis/python/src/molvis/wire.py:389,530
# molrec/tests/molrs_adapter.py:110-113
collections.abc.Mapping.register(MetaDocument)

from molpy.core.selector import AtomIndexSelector, MaskPredicate, Selection
from molpy.core.splitter import (
    CustomStrategy,
    FrameIntervalStrategy,
    SplitStrategy,
    TimeIntervalStrategy,
    TrajectorySplitter,
)

__all__ = [
    "Angle",
    "Atom",
    "Atomistic",
    "AtomMap",
    "AtomPartition",
    "Bead",
    "Block",
    "BlockDtypeError",
    "Bond",
    "BondNumber",
    "BondOrder",
    "Box",
    "Cell",
    "CgBond",
    "CoarseGrain",
    "CovalentViolation",
    "Cuboid",
    "Cylinder",
    "Dihedral",
    "DrudeParticle",
    "Element",
    "Ellipsoid",
    "ExtractedSubgraph",
    "Formula",
    "Frame",
    "FrameMeta",
    "HalfSpace",
    "Improper",
    "Junction",
    "MasslessSite",
    "MetaDocument",
    "MetaValue",
    "MolGraph",
    "NeighborList",
    "NeighborQuery",
    "Neighbors",
    "NodeRef",
    "ObservableRecord",
    "Parallelepiped",
    "Polyhedron",
    "Port",
    "Quantity",
    "Refs",
    "Region",
    "RelationRef",
    "SelectError",
    "Selection",
    "Sphere",
    "SphereUnion",
    "Topology",
    "Trace",
    "Trajectory",
    "TriMesh",
    "Unit",
    "UnitPreset",
    "UnitRegistry",
    "UnitsError",
    "VerletSkin",
    "VirtualSite",
    "constants",
    "keys",
    "schema",
    "AtomIndexSelector",
    "CustomStrategy",
    "FrameIntervalStrategy",
    "MaskPredicate",
    "SplitStrategy",
    "TimeIntervalStrategy",
    "TrajectorySplitter",
]
