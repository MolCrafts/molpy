//! Molecular surfaces as triangle meshes.
//!
//! Every surface algorithm ends in the same hand-off, a [`SurfaceMesh`]:
//! marching cubes over a scalar field on a [`VoxelGrid`], a convex hull over
//! sampled spheres, an alpha complex over Delaunay tetrahedra.
//!
//! A [`VoxelGrid`] is either the atoms' bounding box plus a pad, free on
//! every axis ([`VoxelGrid::around`], a molecule in vacuum), or an
//! orthorhombic periodic cell ([`VoxelGrid::on_cell`], a bulk system whose
//! surface continues through the faces).

mod grid;
mod mesh;

pub use grid::{MAX_VOXELS, VoxelGrid};
pub use mesh::SurfaceMesh;
