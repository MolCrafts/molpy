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
//!
//! The solvent family ([`SolventSurface`]: van der Waals, solvent-accessible
//! and solvent-excluded) builds a positive-inside field on such a grid from
//! per-element radii ([`RadiusSet`]); its SES step measures distances with
//! an exact [`distance_transform`]. [`marching_cubes`] meshes any field on
//! any (triclinic) cell, and [`cell_caps`] closes a periodic surface where
//! the cell's faces cut it.
//!
//! Point-set surfaces skip the grid: [`hull_surface`] is the [`ConvexHull`]
//! of spheres sampled at [`SAMPLES_PER_ATOM`] points, and [`AlphaShape`]
//! keeps the [`Delaunay`] tetrahedra a probe cannot enter.
//!
//! On a periodic grid the void of a field splits into pores
//! ([`label_pores`]), each with the dimension it spans through the cell; a
//! void surface's vertices can then be given smooth normals
//! ([`gradient_normals`]), the pore they bound ([`vertex_pores`]), and
//! cleaned classes ([`majority_classes`]).

mod alpha_shape;
mod ball_field;
mod cell_caps;
mod convex_hull;
mod delaunay;
mod distance_transform;
mod grid;
mod hull_surface;
mod marching_cubes;
mod mesh;
mod pore_vertices;
mod pores;
mod radii;
mod solvent;

pub use alpha_shape::AlphaShape;
pub use cell_caps::cell_caps;
pub use convex_hull::ConvexHull;
pub use delaunay::{Delaunay, MAX_DELAUNAY_POINTS, Tetrahedron};
pub use distance_transform::distance_transform;
pub use grid::{MAX_VOXELS, VoxelGrid};
pub use hull_surface::{SAMPLES_PER_ATOM, hull_surface};
pub use marching_cubes::marching_cubes;
pub use mesh::SurfaceMesh;
pub use pore_vertices::{gradient_normals, majority_classes, vertex_pores};
pub use pores::{Pore, PoreLabels, label_pores, lattice_rank};
pub use radii::{FALLBACK_RADIUS, RadiusSet};
pub use solvent::{SolventField, SolventMode, SolventSurface};
