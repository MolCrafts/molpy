//! Alpha shape of a point set: the classical Edelsbrunner construction.
//!
//! Keep every Delaunay tetrahedron whose circumsphere is smaller than the
//! probe radius α; the boundary of what remains is the surface. A large α
//! approaches the convex hull, a small one crumbles the solid away.
//!
//! **Atom centres, not spheres.** Unlike [`hull_surface`](super::hull_surface),
//! α already plays the role of a probe scale, and this is the definition
//! OVITO's *Construct surface mesh* uses, so "probe sphere radius" means
//! what a chemist expects. A strictly planar molecule therefore has no
//! tetrahedra and is reported degenerate rather than drawn; a radius-aware
//! variant would need a weighted (regular) triangulation, which plain
//! Delaunay cannot give.
//!
//! Smoothing is Taubin's λ/μ pair rather than plain Laplacian. Laplacian
//! smoothing shrinks whatever it touches, and a surface that quietly loses
//! volume as the smoothing rises reports a smaller molecule than it
//! measured.
//!
//! # Example
//!
//! ```
//! use molrs::surface::AlphaShape;
//! use ndarray::array;
//!
//! // A unit cube's corners: every tetrahedron has circumradius √3/2.
//! let cube = array![
//!     [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0],
//!     [0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0],
//! ];
//! assert_eq!(AlphaShape::new(cube.view(), 1.0, 0)?.mesh.triangles.len(), 12);
//! assert!(AlphaShape::new(cube.view(), 0.8, 0)?.mesh.is_empty());
//! # Ok::<(), molrs::core::MolRsError>(())
//! ```

use std::collections::HashMap;

use super::convex_hull::{cross, dot, finite_rows, sub};
use super::{Delaunay, SurfaceMesh};
use crate::core::MolRsError;
use crate::op::{F, Fnx3View};

/// Taubin's shrink/unshrink pair; |μ| > λ is what cancels the shrinkage.
const TAUBIN_LAMBDA: F = 0.5;
const TAUBIN_MU: F = -0.53;

/// The surface of the Delaunay tetrahedra smaller than a probe sphere.
#[derive(Debug, Clone, PartialEq)]
pub struct AlphaShape {
    /// The boundary of the kept tetrahedra, wound outward, one vertex per
    /// triangle corner, each carrying its point's normal (the normalised sum
    /// of the unit normals of the boundary faces around it). Empty when no
    /// tetrahedron survived: flat input, or α below the point spacing.
    pub mesh: SurfaceMesh,
    /// Tetrahedra the α filter kept.
    pub solid_count: usize,
}

impl AlphaShape {
    /// The alpha shape of `points` (`N × 3`, Å) for probe radius
    /// `probe_radius` (Å; negative counts as zero, `+∞` keeps every
    /// tetrahedron), after `smoothing` Taubin passes over the surface
    /// (0 leaves raw facets).
    ///
    /// # Errors
    ///
    /// [`MolRsError::Validation`] when `probe_radius` is NaN, `points` does
    /// not have three columns, a coordinate is not finite, or there are more
    /// than [`MAX_DELAUNAY_POINTS`](super::MAX_DELAUNAY_POINTS) points.
    pub fn new(
        points: Fnx3View<'_>,
        probe_radius: F,
        smoothing: usize,
    ) -> Result<Self, MolRsError> {
        if probe_radius.is_nan() {
            return Err(MolRsError::validation("probe radius is NaN"));
        }
        let points = finite_rows(points)?;
        let delaunay = Delaunay::of_rows(&points)?;
        let alpha = probe_radius.max(0.0);
        let alpha2 = alpha * alpha;
        let solid: Vec<[usize; 4]> = delaunay
            .tetrahedra
            .iter()
            .filter(|t| t.radius_sq < alpha2)
            .map(|t| t.vertices)
            .collect();
        let boundary = boundary_faces(&points, &solid);
        let mesh = if boundary.is_empty() {
            SurfaceMesh::default()
        } else {
            build_mesh(&points, &boundary, smoothing)
        };
        Ok(Self {
            mesh,
            solid_count: solid.len(),
        })
    }
}

/// A surface face belongs to one solid tetrahedron, an interior face to two.
/// Each surface face is wound so its normal points away from the fourth
/// corner of the tetrahedron that owns it.
///
/// That reference is local and exact; a centroid-based "outward" test would
/// be wrong in every concave pocket, and pockets are the reason to use an
/// alpha shape instead of a convex hull.
fn boundary_faces(points: &[[F; 3]], solid: &[[usize; 4]]) -> Vec<[usize; 3]> {
    let mut slot: HashMap<[usize; 3], usize> = HashMap::new();
    // (face, the corner it must face away from, owner count), first-seen
    // order.
    let mut counted: Vec<([usize; 3], usize, usize)> = Vec::new();
    for &[a, b, c, d] in solid {
        for (face, away) in [
            ([a, b, c], d),
            ([a, b, d], c),
            ([a, c, d], b),
            ([b, c, d], a),
        ] {
            let mut key = face;
            key.sort_unstable();
            match slot.get(&key) {
                Some(&at) => counted[at] = (face, away, counted[at].2 + 1),
                None => {
                    slot.insert(key, counted.len());
                    counted.push((face, away, 1));
                }
            }
        }
    }
    counted
        .into_iter()
        .filter(|&(_, _, count)| count == 1)
        .map(|(face, away, _)| wind_away_from(points, face, away))
        .collect()
}

/// Swap two corners if the winding's normal points at `away`.
fn wind_away_from(points: &[[F; 3]], [a, b, c]: [usize; 3], away: usize) -> [usize; 3] {
    let n = cross(sub(points[b], points[a]), sub(points[c], points[a]));
    if dot(n, sub(points[away], points[a])) > 0.0 {
        [a, c, b]
    } else {
        [a, b, c]
    }
}

fn build_mesh(points: &[[F; 3]], faces: &[[usize; 3]], smoothing: usize) -> SurfaceMesh {
    let mut slot: HashMap<usize, usize> = HashMap::new();
    let mut positions: Vec<[F; 3]> = Vec::new();
    let tris: Vec<[usize; 3]> = faces
        .iter()
        .map(|face| {
            face.map(|v| {
                *slot.entry(v).or_insert_with(|| {
                    positions.push(points[v]);
                    positions.len() - 1
                })
            })
        })
        .collect();
    let rings = neighbours(&tris, positions.len());
    let positions = (0..smoothing).fold(positions, |p, _| taubin_pass(&p, &rings));
    emit(&positions, &tris)
}

/// Each vertex's ring of edge neighbours, in first-seen order.
fn neighbours(tris: &[[usize; 3]], count: usize) -> Vec<Vec<usize>> {
    let mut rings = vec![Vec::new(); count];
    let mut link = |from: usize, to: usize| {
        let ring: &mut Vec<usize> = &mut rings[from];
        if !ring.contains(&to) {
            ring.push(to);
        }
    };
    for &[a, b, c] in tris {
        link(a, b);
        link(a, c);
        link(b, a);
        link(b, c);
        link(c, a);
        link(c, b);
    }
    rings
}

/// A shrinking λ pass, then a slightly larger expanding μ pass.
fn taubin_pass(positions: &[[F; 3]], rings: &[Vec<usize>]) -> Vec<[F; 3]> {
    let shrunk = relax(positions, rings, TAUBIN_LAMBDA);
    relax(&shrunk, rings, TAUBIN_MU)
}

/// Move each vertex `weight` of the way to its ring's mean; a vertex with
/// no ring stays.
fn relax(positions: &[[F; 3]], rings: &[Vec<usize>], weight: F) -> Vec<[F; 3]> {
    positions
        .iter()
        .zip(rings)
        .map(|(&p, ring)| {
            if ring.is_empty() {
                return p;
            }
            let sum = ring.iter().fold([0.0; 3], |s, &j| {
                std::array::from_fn(|k| s[k] + positions[j][k])
            });
            let size = ring.len() as F;
            std::array::from_fn(|k| p[k] + weight * (sum[k] / size - p[k]))
        })
        .collect()
}

/// Unit normal of a triangle, or `None` when it has no area.
fn face_normal(positions: &[[F; 3]], [a, b, c]: [usize; 3]) -> Option<[F; 3]> {
    let n = cross(
        sub(positions[b], positions[a]),
        sub(positions[c], positions[a]),
    );
    let len = dot(n, n).sqrt();
    (len > 0.0).then(|| n.map(|x| x / len))
}

/// One vertex per triangle corner, each carrying its point's normal: the
/// normalised sum of the unit normals of the faces around it (smooth
/// shading).
fn emit(positions: &[[F; 3]], tris: &[[usize; 3]]) -> SurfaceMesh {
    let mut sums = vec![[0.0; 3]; positions.len()];
    for &tri in tris {
        if let Some(n) = face_normal(positions, tri) {
            for v in tri {
                sums[v] = std::array::from_fn(|k| sums[v][k] + n[k]);
            }
        }
    }
    let normal = |v: usize| {
        let s = sums[v];
        let len = dot(s, s).sqrt();
        let len = if len > 0.0 { len } else { 1.0 };
        s.map(|x| x / len)
    };
    let corners = || tris.iter().flatten().copied();
    SurfaceMesh {
        positions: corners().map(|v| positions[v]).collect(),
        normals: corners().map(normal).collect(),
        triangles: (0..tris.len() as u32)
            .map(|t| [3 * t, 3 * t + 1, 3 * t + 2])
            .collect(),
        classes: None,
    }
}

#[cfg(test)]
mod tests {
    use super::super::ConvexHull;
    use super::super::convex_hull::{area, signed_volume};
    use super::*;
    use ndarray::{Array2, array};

    fn rows(points: &[[F; 3]]) -> Array2<F> {
        Array2::from_shape_fn((points.len(), 3), |(i, k)| points[i][k])
    }

    fn shape(points: &[[F; 3]], probe: F, smoothing: usize) -> AlphaShape {
        AlphaShape::new(rows(points).view(), probe, smoothing).unwrap()
    }

    /// Lattice points `[0, n)³` at unit spacing, minus those `skip` names.
    fn lattice(n: [i32; 3], skip: impl Fn(i32, i32, i32) -> bool) -> Vec<[F; 3]> {
        let mut out = Vec::new();
        for i in 0..n[0] {
            for j in 0..n[1] {
                for k in 0..n[2] {
                    if !skip(i, j, k) {
                        out.push([i, j, k].map(F::from));
                    }
                }
            }
        }
        out
    }

    const OCTAHEDRON: [[F; 3]; 6] = [
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ];

    #[test]
    fn an_infinite_probe_gives_the_convex_hull() {
        // Every tetrahedron is solid, so the boundary is the hull of the
        // 3 Å lattice cube: volume 27, area 54.
        let points = lattice([4, 4, 4], |_, _, _| false);
        let alpha = shape(&points, F::INFINITY, 0);
        let hull = ConvexHull::new(rows(&points).view()).unwrap().unwrap();
        assert!((signed_volume(&alpha.mesh) - 27.0).abs() < 1e-9);
        assert!((area(&alpha.mesh) - 54.0).abs() < 1e-9);
        assert!((signed_volume(&alpha.mesh) - signed_volume(&hull.mesh)).abs() < 1e-9);
        assert!((area(&alpha.mesh) - area(&hull.mesh)).abs() < 1e-9);
        // Each triangle's winding faces away from the cube centre.
        let centre = [1.5; 3];
        for tri in &alpha.mesh.triangles {
            let [a, b, c] = tri.map(|v| alpha.mesh.positions[v as usize]);
            let mid: [F; 3] = std::array::from_fn(|k| (a[k] + b[k] + c[k]) / 3.0);
            assert!(dot(cross(sub(b, a), sub(c, a)), sub(mid, centre)) > 0.0);
        }
    }

    #[test]
    fn an_octahedron_keeps_its_eight_faces_and_radial_normals() {
        // Every tetrahedron has the unit circumsphere (r² = 1 < 4).
        let alpha = shape(&OCTAHEDRON, 2.0, 0);
        assert_eq!(alpha.mesh.triangles.len(), 8);
        assert!((signed_volume(&alpha.mesh) - 4.0 / 3.0).abs() < 1e-12);
        // Four faces (±1, ±1, ±1)/√3 meet at each vertex: they sum along the
        // vertex's own axis, so the normal is the vertex position.
        for (p, n) in alpha.mesh.positions.iter().zip(&alpha.mesh.normals) {
            assert!(
                p.iter().zip(n).all(|(a, b)| (a - b).abs() < 1e-12),
                "{p:?} {n:?}"
            );
        }
    }

    #[test]
    fn taubin_scales_the_octahedron_by_known_factors() {
        // Each vertex's four ring neighbours average to the origin, so a
        // pass with weight w scales it by (1 − w): (1 − 0.5)(1 + 0.53) =
        // 0.765 per Taubin pass, 0.765² after two. Normals stay radial.
        let raw = shape(&OCTAHEDRON, 2.0, 0);
        let smoothed = shape(&OCTAHEDRON, 2.0, 2);
        assert_eq!(smoothed.mesh.triangles.len(), raw.mesh.triangles.len());
        let factor = 0.765 * 0.765;
        for (s, r) in smoothed.mesh.positions.iter().zip(&raw.mesh.positions) {
            assert!(s.iter().zip(r).all(|(a, b)| (a - factor * b).abs() < 1e-12));
        }
        assert_eq!(smoothed.mesh.normals.len(), raw.mesh.normals.len());
        for (s, r) in smoothed.mesh.normals.iter().zip(&raw.mesh.normals) {
            assert!(s.iter().zip(r).all(|(a, b)| (a - b).abs() < 1e-12));
        }
    }

    #[test]
    fn a_probe_below_the_spacing_dissolves_the_solid() {
        // Lattice tetrahedra have circumradius ≥ √3/2 > 0.2.
        let points = lattice([4, 4, 4], |_, _, _| false);
        for probe in [0.2, 0.0, -1.0] {
            let alpha = shape(&points, probe, 0);
            assert_eq!(alpha.solid_count, 0);
            assert!(alpha.mesh.is_empty());
        }
    }

    #[test]
    fn shrinking_the_probe_never_grows_the_solid() {
        let points = lattice([4, 4, 4], |_, _, _| false);
        let counts: Vec<usize> = [50.0, 2.0, 1.2, 0.9]
            .iter()
            .map(|&probe| shape(&points, probe, 0).solid_count)
            .collect();
        assert!(counts.windows(2).all(|w| w[1] <= w[0]), "{counts:?}");
    }

    #[test]
    fn two_separated_clusters_give_two_closed_components() {
        // Two unit cubes 10 Å apart. Their own tetrahedra have
        // r = √3/2 < 1; anything bridging the gap has r ≥ 4.5. So each cube
        // closes on its own: 12 triangles, volume 1, area 6.
        let cube = lattice([2, 2, 2], |_, _, _| false);
        let points: Vec<[F; 3]> = cube
            .iter()
            .copied()
            .chain(cube.iter().map(|p| [p[0] + 10.0, p[1], p[2]]))
            .collect();
        let alpha = shape(&points, 1.0, 0);
        assert_eq!(alpha.mesh.triangles.len(), 24);
        assert!((signed_volume(&alpha.mesh) - 2.0).abs() < 1e-9);
        assert!((area(&alpha.mesh) - 12.0).abs() < 1e-9);

        // Components: triangles joined by a shared corner position.
        let tris = &alpha.mesh.triangles;
        let key = |v: u32| alpha.mesh.positions[v as usize].map(F::to_bits);
        let mut label: Vec<usize> = (0..tris.len()).collect();
        loop {
            let mut changed = false;
            for s in 0..tris.len() {
                for t in 0..tris.len() {
                    let touch = tris[s]
                        .iter()
                        .any(|&a| tris[t].iter().any(|&b| key(a) == key(b)));
                    if touch && label[t] > label[s] {
                        label[t] = label[s];
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
        let mut components = label.clone();
        components.sort_unstable();
        components.dedup();
        assert_eq!(components.len(), 2);
        for c in components {
            let part = SurfaceMesh {
                triangles: (0..tris.len())
                    .filter(|&t| label[t] == c)
                    .map(|t| tris[t])
                    .collect(),
                ..alpha.mesh.clone()
            };
            assert_eq!(part.triangles.len(), 12);
            assert!((signed_volume(&part) - 1.0).abs() < 1e-9);
        }
    }

    #[test]
    fn a_concave_pocket_keeps_its_winding_outward() {
        // An L-shaped slab two cells thick: seven unit cells per layer, plus
        // the half-cell prism at the inner corner whose six points share a
        // sphere of r² = 0.75 < 1.44. Every other cell across the notch has
        // a face with circumradius ≥ √2 > 1.2. So 2 × 7.5 Å³, and a
        // centroid-based orientation would have flipped the notch faces.
        let points = lattice([5, 5, 3], |i, j, _| i >= 2 && j >= 2);
        let alpha = shape(&points, 1.2, 0);
        assert!((signed_volume(&alpha.mesh) - 15.0).abs() < 1e-9);
        let solid: F = {
            let d = Delaunay::new(rows(&points).view()).unwrap();
            d.tetrahedra
                .iter()
                .filter(|t| t.radius_sq < 1.44)
                .map(|t| {
                    let [a, b, c, e] = t.vertices.map(|v| points[v]);
                    dot(sub(b, a), cross(sub(c, a), sub(e, a))).abs() / 6.0
                })
                .sum()
        };
        assert!((solid - 15.0).abs() < 1e-9);
    }

    #[test]
    fn smoothing_keeps_the_triangle_count_and_most_of_the_volume() {
        let points = lattice([5, 5, 5], |_, _, _| false);
        let raw = shape(&points, 50.0, 0);
        let smoothed = shape(&points, 50.0, 6);
        assert_eq!(smoothed.mesh.triangles.len(), raw.mesh.triangles.len());
        assert_ne!(smoothed.mesh.positions, raw.mesh.positions);
        assert!(signed_volume(&smoothed.mesh) > 0.9 * signed_volume(&raw.mesh));
    }

    #[test]
    fn planar_points_are_degenerate() {
        let flat = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [2.0, 0.0, 0.0],
        ];
        let alpha = shape(&flat, 5.0, 0);
        assert!(alpha.mesh.is_empty());
        assert_eq!(alpha.solid_count, 0);
    }

    #[test]
    fn a_nan_probe_or_bad_points_are_refused() {
        let corner = array![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0]
        ];
        assert!(AlphaShape::new(corner.view(), F::NAN, 0).is_err());
        let nan = array![
            [0.0, 0.0, 0.0],
            [F::NAN, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0]
        ];
        assert!(AlphaShape::new(nan.view(), 1.0, 0).is_err());
    }
}
