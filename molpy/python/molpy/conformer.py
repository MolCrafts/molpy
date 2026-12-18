"""3D conformer generation — ``molrs::conformer``.

ETKDGv3 constraints, 4D distance-geometry embedding, experimental-torsion
refinement and stereo guards, behind one entry point. It runs no force
field; relaxing the coordinates is a separate optimization::

    mol, report = molpy.conformer.Conformer(...).generate(mol)

The report types carry per-stage diagnostics, so a failed embedding says which
stage gave up rather than returning coordinates nobody should trust.
"""

from molpy._core import (
    Conformer,
    ConformerReport,
    ConformerStageReport,
    rotate_bond,
    set_dihedral,
)

__all__ = [
    "Conformer",
    "ConformerReport",
    "ConformerStageReport",
    "rotate_bond",
    "set_dihedral",
]
