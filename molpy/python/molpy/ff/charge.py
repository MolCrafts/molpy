"""Partial-charge models — ``molrs::ff::charge``.

Three models behind one ``assign(mol)`` call. :class:`BccModel` (AM1-BCC /
ABCG2) and :class:`MullikenModel` need a QM population as input;
:class:`GasteigerModel` (PEOE) is topological and takes no QM at all — it
accepts the ``qm`` argument and ignores it, which is what keeps the three
interchangeable at a call site.

:class:`Am1BccModel` is the default AM1-BCC route: sqm (through AmberTools'
antechamber) for the AM1 charges, then ``BccModel`` for the correction, so
types and bonded terms stay native.

SlaterShells packs spherical electron densities. AtomicMultipoles assigns
physical charge signs to their Cartesian moments.
:class:`EspGrid` fits symmetry-equivalent charges to an electrostatic potential.
:class:`MultipoleFrames` selects local axes on a bonded topology and
returns the symmetry-allowed components for each conformation.
"""

from molpy._core import (
    AtomicMultipoles,
    BccModel,
    EspGrid,
    GasteigerModel,
    MullikenModel,
    MultipoleFrames,
    SlaterShells,
    molecular_dipoles,
    molecular_moments,
)

from molpy.ff.ambertools import Am1BccModel

__all__ = [
    "AtomicMultipoles",
    "BccModel",
    "EspGrid",
    "GasteigerModel",
    "MullikenModel",
    "MultipoleFrames",
    "SlaterShells",
    "molecular_dipoles",
    "molecular_moments",
    "Am1BccModel",
]
