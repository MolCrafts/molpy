"""The chain :class:`AmberPolymerBuilder` returns."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from molpy.core import Atomistic
from molpy._core import ForceField


@dataclass
class AmberBuildResult:
    """Chain built by :meth:`AmberPolymerBuilder.assemble`.

    Coordinates, types, charges and parameters are what tleap wrote. They
    are assigned the way :class:`~molpy.ff.typifier.AntechamberTypifier`
    assigns its prmtop, so ``chain`` is a typed graph like a typifier's
    output and ``forcefield`` merges with a typifier's force field, a
    native :class:`~molpy.ff.typifier.GaffTypifier`'s or
    :class:`~molpy.ff.typifier.Gaff2Typifier`'s included.

    Attributes:
        chain: The typed polymer (coordinates, types, charges, bonded terms).
        forcefield: The parameters of the types ``chain`` uses, with AMBER
            units and 1-4 scaling declared.
        prmtop_path: The AMBER topology file.
        inpcrd_path: The AMBER coordinate file.
        monomer_count: Number of sites in the chain.
    """

    chain: Atomistic
    forcefield: ForceField
    prmtop_path: Path
    inpcrd_path: Path
    monomer_count: int
