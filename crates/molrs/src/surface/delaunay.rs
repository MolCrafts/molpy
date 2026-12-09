//! Delaunay tetrahedralisation of a 3-D point set (incremental
//! Bowyer–Watson).
//!
//! Pure geometry over points, built for [`AlphaShape`](super::AlphaShape),
//! which needs the tetrahedra and their circumradii.
//!
//! Two things keep it tractable:
//!
//! 1. **Cavity boundary without global adjacency.** The faces bounding the
//!    cavity of bad tetrahedra are exactly the faces owned by one bad
//!    tetrahedron, which falls out of counting the bad set's own faces (the
//!    same trick the convex hull uses for its horizon).
//! 2. **Locating the bad set.** Points are inserted in Morton order and the
//!    tetrahedra the previous insertion created are tried first as the seed,
//!    so the flood fill starts next door; a face map gives it neighbours.
//!    When the hint misses, a full scan finds the seed: correct but linear.
//!
//! Degeneracy is the real hazard: a perfect crystal is wall-to-wall
//! cospherical and coplanar points, exactly what a naive predicate
//! mishandles. Tolerances are therefore relative to the point set's extent,
//! never absolute, and coincident points are dropped before insertion.
//!
//! The scaffold is a finite tetrahedron (circumradius ten times the
//! extent), so a thin tetrahedron on the convex hull whose circumsphere
//! would reach a scaffold corner is left out with the scaffold: the result
//! satisfies the empty-circumsphere property but can leave slivers of the
//! hull uncovered (about 0.4 % of the volume on a random cloud). Lattices
//! and other inputs without such slivers tile their hull exactly.
//!
//! # Example
//!
//! ```
//! use molrs::surface::Delaunay;
//! use ndarray::array;
//!
//! let corner = array![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
//! let delaunay = Delaunay::new(corner.view())?;
//! assert_eq!(delaunay.tetrahedra.len(), 1);
//! // The corner tetrahedron of a unit cube shares the cube's circumsphere.
//! assert!((delaunay.tetrahedra[0].radius_sq - 0.75).abs() < 1e-12);
//! # Ok::<(), molrs::core::MolRsError>(())
//! ```

use std::collections::{HashMap, HashSet};

use super::convex_hull::finite_rows;
use crate::core::MolRsError;
use crate::op::{F, Fnx3View};

/// Most points a tetrahedralisation accepts: a face key packs three
/// 17-bit vertex indices into one integer. Alpha shapes cap well below this
/// on cost grounds anyway.
pub const MAX_DELAUNAY_POINTS: usize = 131_072;

/// One Delaunay tetrahedron with its circumsphere.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Tetrahedron {
    /// Row indices of the four corners in the input points.
    pub vertices: [usize; 4],
    /// Circumcentre (input units).
    pub center: [F; 3],
    /// Squared circumradius, the alpha filter's input.
    pub radius_sq: F,
}

/// The Delaunay tetrahedra of a point set.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Delaunay {
    /// The tetrahedra, in no particular order and with no orientation.
    pub tetrahedra: Vec<Tetrahedron>,
    /// Points left out because no live circumsphere strictly covered them
    /// (within the tolerance), even after the full-scan fallback. Non-zero
    /// means part of the input is missing from the triangulation.
    pub seed_misses: usize,
    /// Coincident points (equal after snapping to `1e-7` of the extent)
    /// dropped before insertion; only the first of each is a vertex.
    pub duplicates_dropped: usize,
}

impl Delaunay {
    /// The Delaunay tetrahedralisation of `points` (`N × 3`). Fewer than
    /// four points, or points that are coplanar or coincident, give no
    /// tetrahedra (see [`is_degenerate`](Self::is_degenerate)).
    ///
    /// # Errors
    ///
    /// [`MolRsError::Validation`] when `points` does not have three
    /// columns, a coordinate is not finite, or there are more than
    /// [`MAX_DELAUNAY_POINTS`] points.
    pub fn new(points: Fnx3View<'_>) -> Result<Self, MolRsError> {
        Self::of_rows(&finite_rows(points)?)
    }

    /// [`new`](Self::new) over rows already known to be finite.
    pub(super) fn of_rows(points: &[[F; 3]]) -> Result<Self, MolRsError> {
        if points.len() > MAX_DELAUNAY_POINTS {
            return Err(MolRsError::validation(format!(
                "{} points exceed the Delaunay limit of {MAX_DELAUNAY_POINTS}",
                points.len()
            )));
        }
        if points.len() < 4 {
            return Ok(Self::default());
        }
        Ok(triangulate(points))
    }

    /// Whether there are no tetrahedra: the points span no volume.
    pub fn is_degenerate(&self) -> bool {
        self.tetrahedra.is_empty()
    }
}

struct Cell {
    v: [usize; 4],
    center: [F; 3],
    r2: F,
    dead: bool,
}

/// Owners (live cell indices, at most two) of each face key.
type FaceMap = HashMap<u64, Vec<usize>>;

fn triangulate(points: &[[F; 3]]) -> Delaunay {
    let n = points.len();
    let bounds = Bounds::of(points);
    if bounds.radius.is_nan() || bounds.radius <= 0.0 {
        return Delaunay::default();
    }

    // The real points, then four scaffold corners stripped at the end.
    let all: Vec<[F; 3]> = points
        .iter()
        .copied()
        .chain(bounds.super_tetrahedron())
        .collect();

    let eps = 1e-9 * bounds.radius * bounds.radius;
    let Some(seed) = make_cell(&all, n, n + 1, n + 2, n + 3) else {
        return Delaunay::default();
    };
    let mut cells = vec![seed];
    let mut faces = FaceMap::new();
    add_faces(&mut faces, &cells, 0);

    let mut recent = vec![0];
    let mut seed_misses = 0;

    // Coincident points are not distinct Delaunay vertices, and feeding them
    // in does more than waste work: near-coincident pairs spawn slivers with
    // huge circumradii that cascade into a structurally broken
    // triangulation. Real files supply them (PDB altloc conformers,
    // duplicated records), so they are dropped up front.
    let mut seen = HashSet::new();
    let snap = (1e-7 * bounds.radius).max(1e-9);
    let mut duplicates_dropped = 0;

    for p in morton_order(points, &bounds) {
        // `+ 0.0` folds −0 into +0 so the two snap to one key.
        let key = all[p].map(|x| (js_round(x / snap) + 0.0).to_bits());
        if !seen.insert(key) {
            duplicates_dropped += 1;
            continue;
        }

        let Some(start) = find_bad_seed(&all, &cells, &recent, p, eps) else {
            seed_misses += 1;
            continue;
        };
        let bad = flood_bad(&all, &cells, &faces, start, p, eps);
        let cavity = cavity_faces(&cells, &bad);
        if cavity.is_empty() {
            continue;
        }
        for &index in &bad {
            remove_faces(&mut faces, &cells, index);
            cells[index].dead = true;
        }

        recent = Vec::new();
        for [a, b, c] in cavity {
            if let Some(cell) = make_cell(&all, a, b, c, p) {
                cells.push(cell);
                let index = cells.len() - 1;
                add_faces(&mut faces, &cells, index);
                recent.push(index);
            }
        }
        if recent.is_empty() {
            recent = bad;
        }
    }

    // Anything still touching a scaffold corner is an artefact of the
    // scaffold, not a tetrahedron of the real point set.
    let tetrahedra = cells
        .iter()
        .filter(|c| !c.dead && c.v.iter().all(|&v| v < n))
        .map(|c| Tetrahedron {
            vertices: c.v,
            center: c.center,
            radius_sq: c.r2,
        })
        .collect();
    Delaunay {
        tetrahedra,
        seed_misses,
        duplicates_dropped,
    }
}

/// JavaScript's `Math.round`: halves round toward +∞.
fn js_round(x: F) -> F {
    let floor = x.floor();
    if x - floor >= 0.5 { floor + 1.0 } else { floor }
}

/// A live cell whose circumsphere strictly covers `p`, trying `recent`
/// before a full scan; `None` only when there is none.
fn find_bad_seed(
    points: &[[F; 3]],
    cells: &[Cell],
    recent: &[usize],
    p: usize,
    eps: F,
) -> Option<usize> {
    let bad = |&i: &usize| !cells[i].dead && contains(&cells[i], points[p], eps);
    recent
        .iter()
        .copied()
        .find(bad)
        .or_else(|| (0..cells.len()).find(bad))
}

/// Bad cells form a connected region around `p`: walk it through shared
/// faces.
fn flood_bad(
    points: &[[F; 3]],
    cells: &[Cell],
    faces: &FaceMap,
    start: usize,
    p: usize,
    eps: F,
) -> Vec<usize> {
    let mut bad = vec![start];
    let mut seen = HashSet::from([start]);
    let mut queue = vec![start];
    while let Some(index) = queue.pop() {
        for key in face_keys(&cells[index]) {
            for &neighbour in faces.get(&key).into_iter().flatten() {
                if seen.contains(&neighbour)
                    || cells[neighbour].dead
                    || !contains(&cells[neighbour], points[p], eps)
                {
                    continue;
                }
                seen.insert(neighbour);
                bad.push(neighbour);
                queue.push(neighbour);
            }
        }
    }
    bad
}

/// Faces owned by exactly one bad cell bound the cavity, in first-seen
/// order.
fn cavity_faces(cells: &[Cell], bad: &[usize]) -> Vec<[usize; 3]> {
    let mut slot: HashMap<u64, usize> = HashMap::new();
    let mut counted: Vec<([usize; 3], usize)> = Vec::new();
    for &index in bad {
        for face in faces_of(&cells[index]) {
            let key = face_key(face);
            match slot.get(&key) {
                Some(&at) => counted[at] = (face, counted[at].1 + 1),
                None => {
                    slot.insert(key, counted.len());
                    counted.push((face, 1));
                }
            }
        }
    }
    counted
        .into_iter()
        .filter(|&(_, count)| count == 1)
        .map(|(face, _)| face)
        .collect()
}

fn contains(cell: &Cell, p: [F; 3], eps: F) -> bool {
    let d: [F; 3] = std::array::from_fn(|k| p[k] - cell.center[k]);
    d[0] * d[0] + d[1] * d[1] + d[2] * d[2] < cell.r2 - eps
}

fn make_cell(points: &[[F; 3]], a: usize, b: usize, c: usize, d: usize) -> Option<Cell> {
    let (center, r2) = circumsphere(points, a, b, c, d)?;
    Some(Cell {
        v: [a, b, c, d],
        center,
        r2,
        dead: false,
    })
}

/// Circumcentre and squared circumradius, solving `2(b−a)·X = |b|²−|a|²`
/// and its two siblings; `None` for a flat (coplanar) tetrahedron.
fn circumsphere(points: &[[F; 3]], a: usize, b: usize, c: usize, d: usize) -> Option<([F; 3], F)> {
    let o = points[a];
    let [bx, by, bz] = std::array::from_fn(|k| points[b][k] - o[k]);
    let [cx, cy, cz] = std::array::from_fn(|k| points[c][k] - o[k]);
    let [dx, dy, dz] = std::array::from_fn(|k| points[d][k] - o[k]);

    let det = bx * (cy * dz - cz * dy) - by * (cx * dz - cz * dx) + bz * (cx * dy - cy * dx);
    let scale = (bx.abs() + by.abs() + bz.abs())
        .max(cx.abs() + cy.abs() + cz.abs())
        .max(dx.abs() + dy.abs() + dz.abs());
    if det.abs() < 1e-12 * scale * scale * scale {
        return None;
    }

    let bl = bx * bx + by * by + bz * bz;
    let cl = cx * cx + cy * cy + cz * cz;
    let dl = dx * dx + dy * dy + dz * dz;

    let ox = (bl * (cy * dz - cz * dy) - cl * (by * dz - bz * dy) + dl * (by * cz - bz * cy))
        / (2.0 * det);
    let oy = (-bl * (cx * dz - cz * dx) + cl * (bx * dz - bz * dx) - dl * (bx * cz - bz * cx))
        / (2.0 * det);
    let oz = (bl * (cx * dy - cy * dx) - cl * (bx * dy - by * dx) + dl * (bx * cy - by * cx))
        / (2.0 * det);

    Some((
        [o[0] + ox, o[1] + oy, o[2] + oz],
        ox * ox + oy * oy + oz * oz,
    ))
}

fn faces_of(cell: &Cell) -> [[usize; 3]; 4] {
    let [a, b, c, d] = cell.v;
    [[a, b, c], [a, b, d], [a, c, d], [b, c, d]]
}

fn face_keys(cell: &Cell) -> [u64; 4] {
    faces_of(cell).map(face_key)
}

/// Order-independent key: the three indices sorted, then packed.
fn face_key(mut face: [usize; 3]) -> u64 {
    face.sort_unstable();
    let m = MAX_DELAUNAY_POINTS as u64;
    (face[0] as u64 * m + face[1] as u64) * m + face[2] as u64
}

fn add_faces(faces: &mut FaceMap, cells: &[Cell], index: usize) {
    for key in face_keys(&cells[index]) {
        faces.entry(key).or_default().push(index);
    }
}

fn remove_faces(faces: &mut FaceMap, cells: &[Cell], index: usize) {
    for key in face_keys(&cells[index]) {
        if let Some(owners) = faces.get_mut(&key) {
            if let Some(at) = owners.iter().position(|&o| o == index) {
                owners.remove(at);
            }
            if owners.is_empty() {
                faces.remove(&key);
            }
        }
    }
}

/// Centre and half-diagonal of the points' bounding box.
struct Bounds {
    center: [F; 3],
    radius: F,
}

impl Bounds {
    fn of(points: &[[F; 3]]) -> Self {
        let mut lo = [F::INFINITY; 3];
        let mut hi = [F::NEG_INFINITY; 3];
        for p in points {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        let span: [F; 3] = std::array::from_fn(|k| hi[k] - lo[k]);
        Self {
            center: std::array::from_fn(|k| (lo[k] + hi[k]) / 2.0),
            radius: 0.5 * (span[0] * span[0] + span[1] * span[1] + span[2] * span[2]).sqrt(),
        }
    }

    /// A regular tetrahedron whose inscribed sphere (a third of its
    /// circumradius `10·radius`) comfortably contains every point, so no
    /// real point falls outside the scaffold.
    fn super_tetrahedron(&self) -> [[F; 3]; 4] {
        let scale = 10.0 * self.radius / 3.0_f64.sqrt();
        [
            [1.0, 1.0, 1.0],
            [1.0, -1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
        ]
        .map(|corner: [F; 3]| std::array::from_fn(|k| self.center[k] + corner[k] * scale))
    }
}

/// Insertion order matters: spatially coherent points keep the previous
/// insertion's tetrahedra near the next one, so the seed hint hits instead
/// of falling back to a full scan.
fn morton_order(points: &[[F; 3]], bounds: &Bounds) -> Vec<usize> {
    let span = if bounds.radius > 0.0 {
        2.0 * bounds.radius
    } else {
        1.0
    };
    let cell = |p: [F; 3], k: usize| -> u32 {
        let v = (1023.0 * (p[k] - bounds.center[k] + bounds.radius) / span).floor();
        v.clamp(0.0, 1023.0) as u32
    };
    let keys: Vec<u32> = points
        .iter()
        .map(|&p| spread(cell(p, 0)) | (spread(cell(p, 1)) << 1) | (spread(cell(p, 2)) << 2))
        .collect();
    let mut order: Vec<usize> = (0..points.len()).collect();
    order.sort_by_key(|&i| keys[i]);
    order
}

/// Interleave a 10-bit value with two zero bits between each source bit.
fn spread(v: u32) -> u32 {
    let mut n = v & 0x3ff;
    n = (n | (n << 16)) & 0x0300_00ff;
    n = (n | (n << 8)) & 0x0300_f00f;
    n = (n | (n << 4)) & 0x030c_30c3;
    n = (n | (n << 2)) & 0x0924_9249;
    n
}

#[cfg(test)]
mod tests {
    use super::super::ConvexHull;
    use super::super::convex_hull::{cross, dot, signed_volume, sub};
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

    fn delaunay_of(points: &[[F; 3]]) -> Delaunay {
        Delaunay::new(rows(points).view()).unwrap()
    }

    fn volume(points: &[[F; 3]], t: &Tetrahedron) -> F {
        let [a, b, c, d] = t.vertices.map(|v| points[v]);
        dot(sub(b, a), cross(sub(c, a), sub(d, a))).abs() / 6.0
    }

    fn total_volume(points: &[[F; 3]], d: &Delaunay) -> F {
        d.tetrahedra.iter().map(|t| volume(points, t)).sum()
    }

    /// A seeded linear congruential cloud in a 10 Å cube, so a failure
    /// repeats.
    fn cloud(n: usize) -> Vec<[F; 3]> {
        let mut seed: u64 = 12345;
        let mut next = || {
            seed = (seed * 1_103_515_245 + 12345) & 0x7fff_ffff;
            seed as F / 0x7fff_ffff as F
        };
        (0..n)
            .map(|_| [10.0 * next(), 10.0 * next(), 10.0 * next()])
            .collect()
    }

    #[test]
    fn four_points_form_one_tetrahedron_with_the_cube_circumsphere() {
        // The corner tetrahedron of the unit cube: its circumcentre is the
        // cube centre, at distance √3/2 from every corner.
        let corner = &[CUBE[0], CUBE[1], CUBE[3], CUBE[4]];
        let d = delaunay_of(corner);
        assert!(!d.is_degenerate());
        assert_eq!(d.tetrahedra.len(), 1);
        let t = d.tetrahedra[0];
        let mut v = t.vertices;
        v.sort_unstable();
        assert_eq!(v, [0, 1, 2, 3]);
        assert!(t.center.iter().all(|c| (c - 0.5).abs() < 1e-12));
        assert!((t.radius_sq - 0.75).abs() < 1e-12);
        assert!((total_volume(corner, &d) - 1.0 / 6.0).abs() < 1e-12);
    }

    #[test]
    fn a_cubes_corners_tile_it_under_one_shared_circumsphere() {
        // All eight corners are cospherical, so every tetrahedron, however
        // the cube is split, has the cube's circumsphere.
        let d = delaunay_of(&CUBE);
        assert!(!d.is_degenerate());
        for t in &d.tetrahedra {
            assert!(volume(&CUBE, t) > 1e-9, "a flat tetrahedron: {t:?}");
            assert!(t.center.iter().all(|c| (c - 0.5).abs() < 1e-9));
            assert!((t.radius_sq - 0.75).abs() < 1e-9);
        }
        assert!((total_volume(&CUBE, &d) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn a_seeded_cloud_has_empty_circumspheres_and_tiles_its_hull() {
        let points = cloud(200);
        let d = delaunay_of(&points);
        assert!(!d.is_degenerate());
        assert_eq!((d.seed_misses, d.duplicates_dropped), (0, 0));
        for t in &d.tetrahedra {
            let r = t.radius_sq.sqrt();
            // The stored sphere passes through all four corners…
            for &v in &t.vertices {
                let e = sub(points[v], t.center);
                assert!((dot(e, e).sqrt() - r).abs() < 1e-6 * r);
            }
            // …and, checked against every point by brute force, has none
            // strictly inside.
            for (i, &p) in points.iter().enumerate() {
                if t.vertices.contains(&i) {
                    continue;
                }
                let e = sub(p, t.center);
                assert!(
                    dot(e, e).sqrt() > r * (1.0 - 1e-6),
                    "point {i} inside {t:?}"
                );
            }
        }
        // No overlaps: the tetrahedra fit inside the hull. They do not fill
        // it exactly: the finite scaffold claims a few thin hull-side
        // tetrahedra whose circumspheres reach a scaffold corner (the TS
        // original loses the same ones), so only most of the volume is
        // covered.
        let hull = ConvexHull::new(rows(&points).view()).unwrap().unwrap();
        let (covered, enclosed) = (total_volume(&points, &d), signed_volume(&hull.mesh));
        assert!(covered <= enclosed + 1e-9 && covered > 0.99 * enclosed);
    }

    #[test]
    fn an_fcc_lattice_tetrahedralises_despite_its_degeneracy() {
        // A 4 × 4 × 4 simple-cubic lattice plus face centres in each z layer;
        // the hull is the 3 Å cube its corner points span.
        let mut points = Vec::new();
        for i in 0..4 {
            for j in 0..4 {
                for k in 0..4 {
                    let [x, y, z] = [i, j, k].map(F::from);
                    points.push([x, y, z]);
                    if i < 3 && j < 3 {
                        points.push([x + 0.5, y + 0.5, z]);
                    }
                }
            }
        }
        let d = delaunay_of(&points);
        assert!(!d.is_degenerate());
        assert!((total_volume(&points, &d) - 27.0).abs() < 1e-6);
    }

    #[test]
    fn scale_does_not_matter() {
        let big: Vec<[F; 3]> = CUBE.iter().map(|p| p.map(|x| 500.0 * x)).collect();
        let d = delaunay_of(&big);
        assert!((total_volume(&big, &d) - 500.0_f64.powi(3)).abs() < 1e-3);
    }

    #[test]
    fn coincident_points_are_dropped_and_close_ones_kept() {
        let corner = [CUBE[0], CUBE[1], CUBE[3], CUBE[4]];
        let twice: Vec<[F; 3]> = corner.iter().chain(corner.iter()).copied().collect();
        let d = delaunay_of(&twice);
        assert_eq!(d.duplicates_dropped, 4);
        assert_eq!(d.tetrahedra.len(), 1);
        assert!((total_volume(&twice, &d) - 1.0 / 6.0).abs() < 1e-12);

        // 0.17 Å from a corner is a real separation, not a duplicate.
        let mut close = corner.to_vec();
        close.push([0.1, 0.1, 0.1]);
        assert_eq!(delaunay_of(&close).duplicates_dropped, 0);
    }

    #[test]
    fn too_few_coplanar_or_coincident_points_are_degenerate() {
        assert!(delaunay_of(&CUBE[..3]).is_degenerate());
        let flat = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.5, 0.5, 0.0],
        ];
        assert!(delaunay_of(&flat).is_degenerate());
        assert!(delaunay_of(&[[1.0, 2.0, 3.0]; 5]).is_degenerate());
    }

    #[test]
    fn too_many_or_non_finite_points_are_refused() {
        let many = Array2::<F>::zeros((MAX_DELAUNAY_POINTS + 1, 3));
        assert!(Delaunay::new(many.view()).is_err());
        let nan = array![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, F::NAN]
        ];
        assert!(Delaunay::new(nan.view()).is_err());
        let two_columns = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
        assert!(Delaunay::new(two_columns.view()).is_err());
    }

    #[test]
    fn js_round_sends_halves_up() {
        assert_eq!(js_round(2.5), 3.0);
        assert_eq!(js_round(-2.5), -2.0);
        assert_eq!(js_round(-2.6), -3.0);
        assert_eq!(js_round(0.499_999_999_999_999_94), 0.0);
    }
}
