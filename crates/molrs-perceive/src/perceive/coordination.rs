//! Coordination polyhedra, VESTA style: each centre atom's ligands within an
//! element-pair window, joined into the polyhedron they span.
//!
//! A [`PairWindow`] is read directed here, VESTA's "search A2 bonded to A1":
//! an atom of species `a` (the centre) takes every atom of species `b`
//! within `[min, max]` Å as a ligand. Ligands are placed around the centre
//! through the image the search reaches them by — the minimum image in a
//! periodic cell, or every lattice image when the cell is too thin for one
//! (see [`image_pairs`]) — so a centre on a cell face or corner keeps a
//! whole polyhedron instead of one cut or stretched across the cell.
//!
//! The faces are the convex hull of the ligands ([`ConvexHull`]), or the
//! flat polygon for coplanar ligands (a triangle, a square-planar site); the
//! edges are those between faces that are not coplanar, so a square face is
//! outlined, not split along its diagonal.
//!
//! # Example
//!
//! ```
//! use molrs::core::Element;
//! use molrs::perceive::{PairWindow, coordination_polyhedra};
//! use ndarray::array;
//!
//! // A Ti with four O in a square: a flat square of two triangles.
//! let positions = array![
//!     [0.0, 0.0, 0.0],
//!     [2.0, 0.0, 0.0],
//!     [0.0, 2.0, 0.0],
//!     [-2.0, 0.0, 0.0],
//!     [0.0, -2.0, 0.0],
//! ];
//! let mut species = vec![Some(Element::O); 5];
//! species[0] = Some(Element::Ti);
//! let window = PairWindow { a: Element::Ti, b: Element::O, min: 0.0, max: 2.5 };
//! let polyhedra = coordination_polyhedra(positions.view(), &species, None, &[window], 5)?;
//! assert_eq!(polyhedra.len(), 1);
//! assert_eq!((polyhedra[0].triangles.len(), polyhedra[0].edges.len()), (2, 4));
//! # Ok::<(), molrs::core::MolRsError>(())
//! ```

use std::collections::{BTreeMap, HashMap};

use ndarray::ArrayView2;

use super::PairWindow;
use super::bonds::window_reach;
use crate::core::{Element, MolRsError, NeighborQuery, SimBox, image_pairs, needs_images};
use crate::op::vec3::{add, cross, dot, norm, normalize, sub};
use crate::op::{F, Fnx3View};
use crate::surface::ConvexHull;

/// Fewest ligands that span a face.
const MIN_LIGANDS: usize = 3;
/// Faces whose unit normals agree this closely are one planar face.
const COPLANAR_DOT: F = 1.0 - 1e-6;
/// Cross products of centroid offsets no longer than this (Å²) span no
/// plane: the points are collinear.
const FLAT_CROSS: F = 1e-12;

/// One coordination polyhedron: the ligands of atom row `center`.
#[derive(Debug, Clone, PartialEq)]
pub struct Polyhedron {
    /// Atom row of the centre.
    pub center: usize,
    /// Ligand positions (Å), unwrapped around the centre.
    pub vertices: Vec<[F; 3]>,
    /// Faces as index triples into [`vertices`](Self::vertices). Hull faces
    /// are wound outward; a flat polygon is a fan in angular order.
    pub triangles: Vec<[u32; 3]>,
    /// Outline edges as index pairs into [`vertices`](Self::vertices),
    /// smaller index first: each edge on the rim of a flat polygon, or
    /// between two faces that are not coplanar.
    pub edges: Vec<[u32; 2]>,
}

impl Polyhedron {
    /// The polyhedron spanned by `vertices` around atom row `center`: their
    /// convex hull, or for coplanar vertices the flat polygon. `None` below
    /// three vertices or when they are collinear.
    ///
    /// # Errors
    ///
    /// [`MolRsError::Validation`] when a vertex coordinate is not finite or
    /// there are more than `u32::MAX` vertices.
    pub fn from_vertices(
        center: usize,
        vertices: Vec<[F; 3]>,
    ) -> Result<Option<Polyhedron>, MolRsError> {
        if let Some(k) = vertices
            .iter()
            .position(|v| v.iter().any(|x| !x.is_finite()))
        {
            return Err(MolRsError::validation(format!(
                "vertex {k} is not finite: {:?}",
                vertices[k]
            )));
        }
        if vertices.len() < MIN_LIGANDS {
            return Ok(None);
        }
        let hull = if vertices.len() > MIN_LIGANDS {
            let points = ArrayView2::from_shape((vertices.len(), 3), vertices.as_flattened())
                .expect("xyz rows view as N x 3");
            ConvexHull::new(points)?
        } else {
            None
        };
        let triangles = match hull {
            Some(hull) => hull.triangles,
            None => match planar_fan(&vertices) {
                Some(fan) => fan,
                None => return Ok(None),
            },
        };
        let edges = feature_edges(&vertices, &triangles);
        Ok(Some(Polyhedron {
            center,
            vertices,
            triangles,
            edges,
        }))
    }
}

/// Every coordination polyhedron of `positions` (`N × 3`, Å), sorted by
/// centre row.
///
/// Window `w` is directed: an atom of species `w.a` is a centre, and every
/// atom of species `w.b` at a distance in `[w.min, w.max]` from it is a
/// ligand. An atom whose species is `None`, or matches no window, is neither.
/// Only rows below `centre_rows` may be centres: rows past it (copies added
/// outside a drawing boundary, say) serve as ligands but would make cut
/// polyhedra as centres. A centre with fewer than three ligands, or only
/// collinear ones, has no polyhedron.
///
/// `cell` makes the search periodic along its periodic axes. When a
/// periodic plane spacing is at most twice the longest window, a ligand can
/// be within a window through two lattice images (cubic SrTiO₃: each O is
/// 1.95 Å from the Ti on both sides); each image is then a vertex, and an
/// atom's own images can be its ligands.
///
/// # Errors
///
/// [`MolRsError::Validation`] when `positions` does not have three columns
/// or holds a non-finite coordinate, `species` is not one per row, a
/// window's `max` is not a positive length or its `min` lies outside
/// `[0, max]`, or the cell cannot be searched.
pub fn coordination_polyhedra(
    positions: Fnx3View<'_>,
    species: &[Option<Element>],
    cell: Option<&SimBox>,
    windows: &[PairWindow],
    centre_rows: usize,
) -> Result<Vec<Polyhedron>, MolRsError> {
    let n = positions.nrows();
    if positions.ncols() != 3 {
        return Err(MolRsError::validation(format!(
            "positions need 3 columns, got {}",
            positions.ncols()
        )));
    }
    if species.len() != n {
        return Err(MolRsError::validation(format!(
            "{} species for {n} atoms",
            species.len()
        )));
    }
    if let Some(i) = positions
        .rows()
        .into_iter()
        .position(|r| r.iter().any(|x| !x.is_finite()))
    {
        return Err(MolRsError::validation(format!(
            "position {i} is not finite"
        )));
    }
    let cutoff = window_reach(windows)?;
    if n < 2 || cutoff <= 0.0 {
        return Ok(Vec::new());
    }
    let centres = centre_rows.min(n);
    let coordinates = |centre: usize, ligand: usize, d: F| {
        centre < centres
            && match (species[centre], species[ligand]) {
                (Some(c), Some(l)) => windows.iter().any(|w| w.reaches(c, l, d)),
                _ => false,
            }
    };

    let row = |i: usize| -> [F; 3] { std::array::from_fn(|k| positions[[i, k]]) };
    let mut ligands: BTreeMap<usize, Vec<[F; 3]>> = BTreeMap::new();
    for_each_pair(positions, cell, cutoff, |i, j, d, disp| {
        if coordinates(i, j, d) {
            ligands.entry(i).or_default().push(add(row(i), disp));
        }
        if coordinates(j, i, d) {
            ligands.entry(j).or_default().push(sub(row(j), disp));
        }
    })?;

    let mut polyhedra = Vec::with_capacity(ligands.len());
    for (center, vertices) in ligands {
        if let Some(p) = Polyhedron::from_vertices(center, vertices)? {
            polyhedra.push(p);
        }
    }
    Ok(polyhedra)
}

/// Calls `visit(i, j, distance, disp)` for every pair of rows within
/// `cutoff`, where `disp = r_j − r_i` through the image the pair is read by:
/// every lattice image in a periodic cell too thin for the minimum image
/// (an atom can pair with its own image, `i == j`), the minimum image in a
/// thicker one, free space without a periodic cell.
fn for_each_pair(
    positions: Fnx3View<'_>,
    cell: Option<&SimBox>,
    cutoff: F,
    mut visit: impl FnMut(usize, usize, F, [F; 3]),
) -> Result<(), MolRsError> {
    let periodic = cell.filter(|b| b.pbc().iter().any(|&p| p));
    if let Some(bx) = periodic.filter(|bx| needs_images(bx, cutoff)) {
        let pairs = image_pairs(bx, positions, cutoff)
            .map_err(|e| MolRsError::validation(e.to_string()))?;
        for p in pairs {
            visit(p.i, p.j, p.distance, p.disp);
        }
        return Ok(());
    }
    let query = match periodic {
        Some(bx) => NeighborQuery::new(bx, positions, cutoff),
        None => NeighborQuery::unbounded(positions, cutoff),
    }
    .map_err(|e| MolRsError::validation(e.to_string()))?;
    let pairs = query.query_self();
    let dist_sq = pairs
        .dist_sq()
        .expect("a neighbour query keeps its distances");
    let disp = pairs
        .disp()
        .expect("a neighbour query keeps its displacements");
    for (k, ((&i, &j), &d2)) in pairs
        .query_point_indices()
        .iter()
        .zip(pairs.point_indices())
        .zip(dist_sq)
        .enumerate()
    {
        let dk = [disp[[k, 0]], disp[[k, 1]], disp[[k, 2]]];
        visit(i as usize, j as usize, d2.sqrt(), dk);
    }
    Ok(())
}

/// Fan triangles over coplanar `vertices` in angular order around their
/// centroid; `None` when they are collinear (no plane to order them in).
fn planar_fan(vertices: &[[F; 3]]) -> Option<Vec<[u32; 3]>> {
    let count = vertices.len();
    let mut c = [0.0; 3];
    for v in vertices {
        for a in 0..3 {
            c[a] += v[a] / count as F;
        }
    }
    let rel: Vec<[F; 3]> = vertices.iter().map(|v| sub(*v, c)).collect();
    // The widest cross product of offsets gives the plane normal.
    let mut normal = None;
    let mut best = FLAT_CROSS;
    for a in 0..count {
        for b in a + 1..count {
            let n = cross(rel[a], rel[b]);
            let len = norm(n);
            if len > best {
                best = len;
                normal = Some(n.map(|x| x / len));
            }
        }
    }
    let normal = normal?;
    // A reference direction in the plane: the first offset off the centroid.
    let u = rel.iter().find_map(|r| normalize(*r))?;
    let v = cross(normal, u);
    let angle = |r: [F; 3]| dot(r, v).atan2(dot(r, u));
    let mut order: Vec<usize> = (0..count).collect();
    order.sort_by(|&a, &b| angle(rel[a]).total_cmp(&angle(rel[b])));
    Some(
        (1..count - 1)
            .map(|t| [order[0], order[t], order[t + 1]].map(|k| k as u32))
            .collect(),
    )
}

/// Edges of a triangulated polyhedron that outline its faces: each edge on
/// the rim of an open surface, or between two triangles that are not
/// coplanar. Edges come in the order their first triangle lists them.
fn feature_edges(vertices: &[[F; 3]], triangles: &[[u32; 3]]) -> Vec<[u32; 2]> {
    let normals: Vec<[F; 3]> = triangles
        .iter()
        .map(|t| {
            let [a, b, c] = t.map(|k| vertices[k as usize]);
            // A degenerate face has no normal: its edges are creases.
            normalize(cross(sub(b, a), sub(c, a))).unwrap_or([0.0; 3])
        })
        .collect();
    let mut slot: HashMap<[u32; 2], usize> = HashMap::new();
    let mut adjacent: Vec<([u32; 2], Vec<usize>)> = Vec::new();
    for (f, t) in triangles.iter().enumerate() {
        for e in 0..3 {
            let (a, b) = (t[e], t[(e + 1) % 3]);
            let key = [a.min(b), a.max(b)];
            let s = *slot.entry(key).or_insert_with(|| {
                adjacent.push((key, Vec::new()));
                adjacent.len() - 1
            });
            adjacent[s].1.push(f);
        }
    }
    adjacent
        .into_iter()
        .filter(|(_, faces)| {
            faces.len() != 2 || dot(normals[faces[0]], normals[faces[1]]) < COPLANAR_DOT
        })
        .map(|(edge, _)| edge)
        .collect()
}

#[cfg(test)]
mod tests;
