"""Pure numeric primitives — ``molrs::op``.

Weighted rigid superposition (Horn quaternion with a scale-free eigen-gap
test), weighted centroids and principal axes, NeRF placement of a point from internal
coordinates, rotations from axes, rotation vectors or quaternions, rotating a point set
and the dihedral of four points. Points cross as ``(k, 3)`` float64 arrays (also ``(frames, k, 3)`` for centering) and
rotations as ``(3, 3)`` row-major matrices. All computation is in Rust; this
module is a thin re-export of ``_core.op``.
"""

from molpy import _core

DEFAULT_GAP_TOL = _core.op.DEFAULT_GAP_TOL

Superposition = _core.op.Superposition

superpose = _core.op.superpose

transform_points = _core.op.transform_points

reflect_points = _core.op.reflect_points

center_points = _core.op.center_points

force_resultants = _core.op.force_resultants

cross_products = _core.op.cross_products

centroid = _core.op.centroid

normalize = _core.op.normalize

normalize_vectors = _core.op.normalize_vectors

bond_frames = _core.op.bond_frames

pyramidal_geometry = _core.op.pyramidal_geometry

pyramidal_projection = _core.op.pyramidal_projection

vector_lengths = _core.op.vector_lengths

orthonormal_frame = _core.op.orthonormal_frame

principal_axes = _core.op.principal_axes

radial_frames = _core.op.radial_frames

place_from_internal_coords = _core.op.place_from_internal_coords

axis_angle = _core.op.axis_angle

quat_to_matrix = _core.op.quat_to_matrix

alignment_axis_angle = _core.op.alignment_axis_angle

rotation_axis_angle = _core.op.rotation_axis_angle

rotvec_to_matrix = _core.op.rotvec_to_matrix

rotate = _core.op.rotate

dihedral = _core.op.dihedral

__all__ = [
    "DEFAULT_GAP_TOL",
    "Superposition",
    "alignment_axis_angle",
    "axis_angle",
    "bond_frames",
    "center_points",
    "centroid",
    "cross_products",
    "dihedral",
    "force_resultants",
    "normalize",
    "normalize_vectors",
    "orthonormal_frame",
    "principal_axes",
    "place_from_internal_coords",
    "pyramidal_geometry",
    "pyramidal_projection",
    "quat_to_matrix",
    "radial_frames",
    "rotate",
    "rotation_axis_angle",
    "rotvec_to_matrix",
    "superpose",
    "transform_points",
    "reflect_points",
    "vector_lengths",
]
