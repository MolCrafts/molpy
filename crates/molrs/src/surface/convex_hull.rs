//! Convex hull of a 3-D point set (quickhull).
//!
//! Pure geometry over points: atoms and radii belong to
//! [`hull_surface`](super::hull_surface), the molecular wrapper.
//!
//! Visible faces are found by scanning the whole face list rather than by
//! walking an adjacency structure. A molecular hull has a few hundred faces
//! and one iteration per hull vertex, so the scan is cheap, and it removes
//! the adjacency bookkeeping where quickhull implementations usually go
//! wrong. The horizon falls out of the same scan: a directed edge of a
//! visible face is on the horizon exactly when its reverse is not also owned
//! by a visible face.
//!
//! Every face is oriented against the centroid of the seed simplex, which
//! stays inside the hull for the whole run, instead of trusting winding to
//! propagate. Tolerances scale with the coordinates' magnitude, so a hull in
//! Å and the same hull in pm agree.
//!
//! # Example
//!
//! ```
//! use molrs::surface::ConvexHull;
//! use ndarray::array;
//!
//! // A tetrahedron is its own hull: four outward triangles.
//! let points = array![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
//! let hull = ConvexHull::new(points.view())?.expect("the points span a volume");
//! assert_eq!(hull.triangles.len(), 4);
//! assert_eq!(hull.mesh.positions.len(), 12);
//! # Ok::<(), molrs::core::MolRsError>(())
//! ```

use std::collections::HashSet;

use super::SurfaceMesh;
use crate::core::MolRsError;
use crate::op::{F, Fnx3View};

/// The convex hull of a point set with positive volume.
#[derive(Debug, Clone, PartialEq)]
pub struct ConvexHull {
    /// The hull's faces as index triples into the input points, wound so
    /// the right-hand normal points outward. Points inside the hull, or on
    /// a face without being one of its corners, appear in no triangle.
    pub triangles: Vec<[u32; 3]>,
    /// The hull flat-shaded: one vertex per face corner, each carrying its
    /// face's outward unit normal, so vertices `3f..3f + 3` are face `f`.
    pub mesh: SurfaceMesh,
}

impl ConvexHull {
    /// The hull of `points` (`N × 3`), or `None` when they are fewer than
    /// four, collinear or coplanar (within a tolerance relative to their
    /// extent) and so bound no volume.
    ///
    /// # Errors
    ///
    /// [`MolRsError::Validation`] when `points` does not have three columns,
    /// a coordinate is not finite, or there are more than `u32::MAX` points.
    pub fn new(points: Fnx3View<'_>) -> Result<Option<Self>, MolRsError> {
        Self::of_rows(&finite_rows(points)?)
    }

    /// [`new`](Self::new) over rows already known to be finite.
    pub(super) fn of_rows(points: &[[F; 3]]) -> Result<Option<Self>, MolRsError> {
        if u32::try_from(points.len()).is_err() {
            return Err(MolRsError::validation(format!(
                "{} points exceed the u32 index range of a hull",
                points.len()
            )));
        }
        Ok(build_hull(points).map(|faces| Self {
            triangles: faces
                .iter()
                .map(|f| [f.a, f.b, f.c].map(|v| v as u32))
                .collect(),
            mesh: to_mesh(points, &faces),
        }))
    }
}

/// `points` as rows, refusing a shape other than `N × 3` and any
/// non-finite coordinate.
pub(super) fn finite_rows(points: Fnx3View<'_>) -> Result<Vec<[F; 3]>, MolRsError> {
    if points.ncols() != 3 {
        return Err(MolRsError::validation(format!(
            "points need 3 columns, got {}",
            points.ncols()
        )));
    }
    points
        .rows()
        .into_iter()
        .enumerate()
        .map(|(i, row)| {
            let p = [row[0], row[1], row[2]];
            if p.iter().all(|x| x.is_finite()) {
                Ok(p)
            } else {
                Err(MolRsError::validation(format!(
                    "point {i} is not finite: {p:?}"
                )))
            }
        })
        .collect()
}

struct Face {
    a: usize,
    b: usize,
    c: usize,
    /// Outward unit normal.
    normal: [F; 3],
    /// Plane constant: `normal · x = offset`.
    offset: F,
    /// Points known to lie outside this face.
    outside: Vec<usize>,
}

/// The hull's faces, or `None` when no positive-volume hull exists.
fn build_hull(points: &[[F; 3]]) -> Option<Vec<Face>> {
    if points.len() < 4 {
        return None;
    }
    let eps = tolerance_for(points);
    let seed = initial_simplex(points, eps)?;
    let [i0, i1, i2, i3] = seed;
    let interior = centroid(points, &seed);

    let mut faces = vec![
        make_face(points, i0, i1, i2, interior),
        make_face(points, i0, i1, i3, interior),
        make_face(points, i0, i2, i3, interior),
        make_face(points, i1, i2, i3, interior),
    ];
    for i in (0..points.len()).filter(|i| !seed.contains(i)) {
        assign(points, &mut faces, i, eps);
    }

    // One iteration consumes one point for good, so a well-behaved run
    // cannot reach the bound; it stops a numerical pathology from spinning.
    for _ in 0..=points.len() {
        let Some(pending) = faces.iter().find(|f| !f.outside.is_empty()) else {
            return Some(faces);
        };
        let apex = furthest_of(points, pending);
        let visible: Vec<bool> = faces
            .iter()
            .map(|f| signed_distance(points, f, apex) > eps)
            .collect();
        let seen = || {
            faces
                .iter()
                .zip(&visible)
                .filter(|(_, v)| **v)
                .map(|(f, _)| f)
        };

        let mut owned = HashSet::new();
        let mut orphans = Vec::new();
        for face in seen() {
            owned.extend(edges(face));
            orphans.extend(face.outside.iter().copied().filter(|&p| p != apex));
        }
        let horizon: Vec<(usize, usize)> = seen()
            .flat_map(edges)
            .filter(|&(from, to)| !owned.contains(&(to, from)))
            .collect();
        if horizon.is_empty() {
            return Some(faces);
        }

        faces = faces
            .into_iter()
            .zip(visible)
            .filter_map(|(f, v)| (!v).then_some(f))
            .chain(
                horizon
                    .iter()
                    .map(|&(from, to)| make_face(points, from, to, apex, interior)),
            )
            .collect();
        for p in orphans {
            assign(points, &mut faces, p, eps);
        }
    }
    Some(faces)
}

fn edges(face: &Face) -> [(usize, usize); 3] {
    [(face.a, face.b), (face.b, face.c), (face.c, face.a)]
}

/// Scale-aware tolerance: an absolute epsilon means nothing in Å.
fn tolerance_for(points: &[[F; 3]]) -> F {
    let extent = points.iter().flatten().fold(0.0, |m: F, x| m.max(x.abs()));
    (1e-10 * extent.max(1.0)).max(1e-12)
}

/// Four points spanning a positive volume: the widest pair of axis extremes,
/// the point furthest off that line, then the point furthest off that plane.
fn initial_simplex(points: &[[F; 3]], eps: F) -> Option<[usize; 4]> {
    let mut extremes = Vec::with_capacity(6);
    for axis in 0..3 {
        let (mut lo, mut hi) = (0, 0);
        for (i, p) in points.iter().enumerate().skip(1) {
            if p[axis] < points[lo][axis] {
                lo = i;
            }
            if p[axis] > points[hi][axis] {
                hi = i;
            }
        }
        extremes.extend([lo, hi]);
    }

    let mut pair = None;
    let mut best = 0.0;
    for (k, &a) in extremes.iter().enumerate() {
        for &b in &extremes[k + 1..] {
            let d = distance_sq(points[a], points[b]);
            if d > best {
                best = d;
                pair = Some((a, b));
            }
        }
    }
    let (i0, i1) = pair.filter(|_| best > eps * eps)?;

    let axis = sub(points[i1], points[i0]);
    let mut i2 = None;
    best = 0.0;
    for (i, &p) in points.iter().enumerate() {
        let c = cross(axis, sub(p, points[i0]));
        let d = dot(c, c);
        if d > best {
            best = d;
            i2 = Some(i);
        }
    }
    let i2 = i2.filter(|_| best > eps * eps)?;

    let (normal, offset) = plane_of(points, i0, i1, i2)?;
    let mut i3 = None;
    best = 0.0;
    for (i, &p) in points.iter().enumerate() {
        let d = (dot(normal, p) - offset).abs();
        if d > best {
            best = d;
            i3 = Some(i);
        }
    }
    let i3 = i3.filter(|_| best > eps)?;
    Some([i0, i1, i2, i3])
}

fn make_face(points: &[[F; 3]], a: usize, b: usize, c: usize, interior: [F; 3]) -> Face {
    let (normal, offset) = plane_of(points, a, b, c).unwrap_or(([0.0, 0.0, 1.0], 0.0));
    // Flip so the normal points away from the interior, swapping two
    // corners with it so the winding keeps matching the normal.
    if dot(normal, interior) - offset > 0.0 {
        Face {
            a,
            b: c,
            c: b,
            normal: normal.map(|x| -x),
            offset: -offset,
            outside: Vec::new(),
        }
    } else {
        Face {
            a,
            b,
            c,
            normal,
            offset,
            outside: Vec::new(),
        }
    }
}

/// Unit normal and plane constant of triangle `a b c` (right-handed), or
/// `None` when it has no area.
fn plane_of(points: &[[F; 3]], a: usize, b: usize, c: usize) -> Option<([F; 3], F)> {
    let n = cross(sub(points[b], points[a]), sub(points[c], points[a]));
    let len = dot(n, n).sqrt();
    if len.is_nan() || len <= 0.0 {
        return None;
    }
    let n = n.map(|x| x / len);
    Some((n, dot(n, points[a])))
}

fn signed_distance(points: &[[F; 3]], face: &Face, i: usize) -> F {
    dot(face.normal, points[i]) - face.offset
}

/// Park `i` on the first face it sits outside of; drop it if there is none.
fn assign(points: &[[F; 3]], faces: &mut [Face], i: usize, eps: F) {
    if let Some(face) = faces
        .iter_mut()
        .find(|f| signed_distance(points, f, i) > eps)
    {
        face.outside.push(i);
    }
}

fn furthest_of(points: &[[F; 3]], face: &Face) -> usize {
    let mut best = face.outside[0];
    let mut best_distance = signed_distance(points, face, best);
    for &i in &face.outside {
        let d = signed_distance(points, face, i);
        if d > best_distance {
            best_distance = d;
            best = i;
        }
    }
    best
}

fn centroid(points: &[[F; 3]], indices: &[usize]) -> [F; 3] {
    let n = indices.len() as F;
    let sum = indices.iter().fold([0.0; 3], |s, &i| {
        std::array::from_fn(|k| s[k] + points[i][k])
    });
    sum.map(|x| x / n)
}

/// One vertex per face corner: flat shading, matching marching cubes.
fn to_mesh(points: &[[F; 3]], faces: &[Face]) -> SurfaceMesh {
    let corners = || faces.iter().flat_map(|f| [(f.a, f), (f.b, f), (f.c, f)]);
    SurfaceMesh {
        positions: corners().map(|(v, _)| points[v]).collect(),
        normals: corners().map(|(_, f)| f.normal).collect(),
        triangles: (0..faces.len() as u32)
            .map(|f| [3 * f, 3 * f + 1, 3 * f + 2])
            .collect(),
        classes: None,
    }
}

pub(super) fn sub(a: [F; 3], b: [F; 3]) -> [F; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

pub(super) fn dot(a: [F; 3], b: [F; 3]) -> F {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub(super) fn cross(a: [F; 3], b: [F; 3]) -> [F; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn distance_sq(a: [F; 3], b: [F; 3]) -> F {
    let d = sub(a, b);
    dot(d, d)
}

/// Volume a closed outward-wound mesh encloses (divergence theorem); a
/// negative value means inverted winding.
#[cfg(test)]
pub(super) fn signed_volume(mesh: &SurfaceMesh) -> F {
    mesh.triangles
        .iter()
        .map(|t| {
            let [a, b, c] = t.map(|v| mesh.positions[v as usize]);
            dot(a, cross(b, c))
        })
        .sum::<F>()
        / 6.0
}

/// Area of a mesh's triangles.
#[cfg(test)]
pub(super) fn area(mesh: &SurfaceMesh) -> F {
    mesh.triangles
        .iter()
        .map(|t| {
            let [a, b, c] = t.map(|v| mesh.positions[v as usize]);
            let n = cross(sub(b, a), sub(c, a));
            0.5 * dot(n, n).sqrt()
        })
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{Array2, array};

    const CUBE: [[F; 3]; 8] = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
        [0.0, 1.0, 1.0],
    ];

    fn rows(points: &[[F; 3]]) -> Array2<F> {
        Array2::from_shape_fn((points.len(), 3), |(i, k)| points[i][k])
    }

    fn hull_of(points: &[[F; 3]]) -> Option<ConvexHull> {
        ConvexHull::new(rows(points).view()).unwrap()
    }

    /// Largest distance any point stands in front of any face plane.
    fn worst_overhang(points: &[[F; 3]], hull: &ConvexHull) -> F {
        let mut worst = F::NEG_INFINITY;
        for (t, tri) in hull.triangles.iter().enumerate() {
            let n = hull.mesh.normals[3 * t];
            let offset = dot(n, points[tri[0] as usize]);
            for &p in points {
                worst = worst.max(dot(n, p) - offset);
            }
        }
        worst
    }

    fn distinct_corners(hull: &ConvexHull) -> Vec<u32> {
        let mut v: Vec<u32> = hull.triangles.iter().flatten().copied().collect();
        v.sort_unstable();
        v.dedup();
        v
    }

    #[test]
    fn cube_corners_with_interior_points_give_twelve_outward_axis_faces() {
        // Six square faces, two triangles each; the two interior points
        // (rows 8 and 9) are on no face.
        let mut points = CUBE.to_vec();
        points.extend([[0.5, 0.5, 0.5], [0.25, 0.3, 0.7]]);
        let hull = hull_of(&points).unwrap();
        assert_eq!(hull.triangles.len(), 12);
        assert_eq!(distinct_corners(&hull), (0..8).collect::<Vec<_>>());

        let centre = [0.5; 3];
        for (t, tri) in hull.triangles.iter().enumerate() {
            let n = hull.mesh.normals[3 * t];
            // Every face of a unit cube lies in an axis plane: its normal is
            // ±e_k, pointing away from the centre.
            assert_eq!(n.iter().filter(|x| x.abs() == 1.0).count(), 1, "{n:?}");
            assert_eq!(n.iter().filter(|x| **x == 0.0).count(), 2, "{n:?}");
            let face_centre = centroid(&points, &tri.map(|v| v as usize));
            assert!(dot(n, sub(face_centre, centre)) > 0.0);
            // The winding agrees with the stored normal.
            let [a, b, c] = tri.map(|v| points[v as usize]);
            assert!(dot(cross(sub(b, a), sub(c, a)), n) > 0.0);
        }
        assert!(worst_overhang(&points, &hull) <= 1e-12);
        assert!((signed_volume(&hull.mesh) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn the_mesh_is_flat_shaded_one_vertex_per_corner() {
        let hull = hull_of(&CUBE).unwrap();
        assert_eq!(hull.mesh.positions.len(), 36);
        assert_eq!(hull.mesh.normals.len(), 36);
        assert_eq!(hull.mesh.classes, None);
        for (f, tri) in hull.triangles.iter().enumerate() {
            let first = 3 * f as u32;
            assert_eq!(hull.mesh.triangles[f], [first, first + 1, first + 2]);
            for k in 0..3 {
                assert_eq!(hull.mesh.positions[3 * f + k], CUBE[tri[k] as usize]);
                assert_eq!(hull.mesh.normals[3 * f + k], hull.mesh.normals[3 * f]);
            }
        }
    }

    #[test]
    fn a_regular_octahedron_has_eight_faces_one_per_octant() {
        let points = [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ];
        let hull = hull_of(&points).unwrap();
        assert_eq!(hull.triangles.len(), 8);
        // Face normals are (±1, ±1, ±1)/√3, each sign pattern exactly once.
        let inv = 1.0 / 3.0_f64.sqrt();
        let mut octants: Vec<[i8; 3]> = (0..8)
            .map(|t| {
                let n = hull.mesh.normals[3 * t];
                assert!(n.iter().all(|x| (x.abs() - inv).abs() < 1e-12), "{n:?}");
                n.map(|x| x.signum() as i8)
            })
            .collect();
        octants.sort_unstable();
        octants.dedup();
        assert_eq!(octants.len(), 8);
        // Two square pyramids of base area 2 and height 1.
        assert!((signed_volume(&hull.mesh) - 4.0 / 3.0).abs() < 1e-12);
    }

    #[test]
    fn a_tetrahedron_is_its_own_hull() {
        let points = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ];
        let hull = hull_of(&points).unwrap();
        assert_eq!(hull.triangles.len(), 4);
        assert!((signed_volume(&hull.mesh) - 1.0 / 6.0).abs() < 1e-12);
    }

    #[test]
    fn duplicated_points_collapse_onto_one_corner_each() {
        // Every corner twice: still 8 hull corners, one index per position.
        let points: Vec<[F; 3]> = CUBE.iter().chain(CUBE.iter()).copied().collect();
        let hull = hull_of(&points).unwrap();
        assert_eq!(hull.triangles.len(), 12);
        let corners = distinct_corners(&hull);
        assert_eq!(corners.len(), 8);
        let mut positions: Vec<[F; 3]> = corners.iter().map(|&v| points[v as usize]).collect();
        positions.sort_by(|a, b| a.partial_cmp(b).unwrap());
        positions.dedup();
        assert_eq!(positions.len(), 8);
        assert!((signed_volume(&hull.mesh) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn an_fcc_lattice_hulls_despite_its_coplanar_faces() {
        // A 3 × 3 × 3 simple-cubic lattice plus face centres in each z
        // layer: masses of coplanar and cospherical points, and the hull is
        // the 2 Å cube.
        let mut points = Vec::new();
        for i in 0..3 {
            for j in 0..3 {
                for k in 0..3 {
                    let [x, y, z] = [i, j, k].map(F::from);
                    points.push([x, y, z]);
                    if i < 2 && j < 2 {
                        points.push([x + 0.5, y + 0.5, z]);
                    }
                }
            }
        }
        let hull = hull_of(&points).unwrap();
        assert!(worst_overhang(&points, &hull) <= 1e-9);
        assert!((signed_volume(&hull.mesh) - 8.0).abs() < 1e-9);
        assert!((area(&hull.mesh) - 24.0).abs() < 1e-9);
    }

    #[test]
    fn scale_does_not_matter() {
        let big: Vec<[F; 3]> = CUBE.iter().map(|p| p.map(|x| 1000.0 * x)).collect();
        let hull = hull_of(&big).unwrap();
        assert_eq!(hull.triangles.len(), 12);
        assert!((signed_volume(&hull.mesh) - 1e9).abs() < 1e-3);
        let tiny: Vec<[F; 3]> = CUBE.iter().map(|p| p.map(|x| 1e-3 * x)).collect();
        assert_eq!(hull_of(&tiny).unwrap().triangles.len(), 12);
    }

    #[test]
    fn too_few_collinear_or_coplanar_points_bound_no_volume() {
        assert!(hull_of(&[]).is_none());
        assert!(hull_of(&CUBE[..3]).is_none());
        let line = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
        ];
        assert!(hull_of(&line).is_none());
        let plane = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.5, 0.5, 0.0],
        ];
        assert!(hull_of(&plane).is_none());
        // Four copies of one point span nothing either.
        assert!(hull_of(&[[2.0, 3.0, 4.0]; 4]).is_none());
    }

    #[test]
    fn non_finite_or_misshapen_points_are_refused() {
        let nan = array![
            [0.0, 0.0, 0.0],
            [1.0, F::NAN, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0]
        ];
        assert!(ConvexHull::new(nan.view()).is_err());
        let inf = array![[F::INFINITY, 0.0, 0.0]];
        assert!(ConvexHull::new(inf.view()).is_err());
        let flat = array![[0.0, 0.0], [1.0, 0.0]];
        assert!(ConvexHull::new(flat.view()).is_err());
    }
}
