"""Type stub of :mod:`molpy.core.keys`, whose names the module copies from
``molpy._core.keys`` at import time. The ``types`` gate's stubtest holds
this list to the runtime's, so a key added in Rust fails there until it is
declared here."""

from molpy import _core

__all__ = [
    "ALTLOC",
    "ANGLE_TYPE_LABELS",
    "ATOMI",
    "ATOMIC_NUMBER",
    "ATOMJ",
    "ATOMK",
    "ATOML",
    "ATOMM",
    "ATOM_MAP",
    "ATOM_TYPE_LABELS",
    "AXIS",
    "AXIS_X",
    "AXIS_Y",
    "AXIS_Z",
    "BCC_BOND_TYPE",
    "BEAD_ATOMS",
    "BEAD_TYPE",
    "BOND_NUMBER",
    "BOND_TYPE",
    "BOND_TYPE_LABELS",
    "B_FACTOR",
    "CHAIN",
    "CHARGE",
    "CMAP_TYPE_LABELS",
    "CONSERVED_ENERGY",
    "COORDS",
    "DENSITY",
    "DIHEDRAL_TYPE_LABELS",
    "DIPOLE",
    "DST_PORT",
    "ELEMENT",
    "ENDPOINTS",
    "ENTHALPY",
    "EQUIV_CLASS",
    "EXCLUDE_14",
    "FORCES",
    "FORMAL_CHARGE",
    "FRAG_ID",
    "FREE",
    "FX",
    "FY",
    "FZ",
    "HETERO",
    "H_COUNT",
    "IBEAD",
    "ICODE",
    "ID",
    "IMAGES",
    "IMPROPER_TYPE_LABELS",
    "ISOTOPE",
    "IS_AROMATIC",
    "IX",
    "IY",
    "IZ",
    "KINETIC_ENERGY",
    "Key",
    "LAMMPS_COEFFS_TEXT",
    "LAMMPS_TYPE_MASSES",
    "LAMMPS_UNITS",
    "MASS",
    "MOL_ID",
    "MUX",
    "MUY",
    "MUZ",
    "N_BONDS",
    "NAME",
    "OCCUPANCY",
    "PORTS",
    "POTENTIAL_ENERGY",
    "PRESSURE",
    "QUAT",
    "QUATI",
    "QUATJ",
    "QUATK",
    "QUATW",
    "REACT_ID",
    "RES_ID",
    "RES_NAME",
    "SECONDARY_STRUCTURE",
    "SPACE_GROUP",
    "SRC_PORT",
    "STEP",
    "STEREO",
    "STYLE",
    "SYMMETRY_CLASS",
    "SYMOPS",
    "TEMPERATURE",
    "TEMPLATE",
    "TEMPLATE_ATOM",
    "TIME",
    "TINKER_TYPE",
    "TOTAL_ENERGY",
    "TYPE",
    "TYPE_ID",
    "UNITS",
    "VELOCITIES",
    "VOLUME",
    "VSITE",
    "VX",
    "VY",
    "VZ",
    "X",
    "Y",
    "Z",
]

Key = _core.keys.Key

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
BCC_BOND_TYPE: Key
BEAD_ATOMS: Key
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
EQUIV_CLASS: Key
EXCLUDE_14: Key
FORCES: list[Key]
FORMAL_CHARGE: Key
FRAG_ID: Key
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
LAMMPS_COEFFS_TEXT: Key
LAMMPS_UNITS: Key
MASS: Key
MOL_ID: Key
MUX: Key
MUY: Key
MUZ: Key
N_BONDS: Key
NAME: Key
OCCUPANCY: Key
PORTS: Key
QUAT: list[Key]
QUATI: Key
QUATJ: Key
QUATK: Key
QUATW: Key
REACT_ID: Key
RES_ID: Key
RES_NAME: Key
SECONDARY_STRUCTURE: Key
SPACE_GROUP: Key
SRC_PORT: Key
STYLE: Key
SYMMETRY_CLASS: Key
SYMOPS: Key
TEMPLATE: Key
TEMPLATE_ATOM: Key
TINKER_TYPE: Key
TYPE: Key
TYPE_ID: Key
UNITS: Key
VELOCITIES: list[Key]
VSITE: Key
VX: Key
VY: Key
VZ: Key
X: Key
Y: Key
Z: Key

H_COUNT: Key
ISOTOPE: Key
IS_AROMATIC: Key
LAMMPS_TYPE_MASSES: Key
STEREO: Key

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
