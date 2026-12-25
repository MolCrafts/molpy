//! Per-cell geometry for the radical (Laguerre) Voronoi tessellation.

use crate::op::vec3::{cross, dot, norm, sub};
use molrs::op::F;

/// One bounding face of a cell: its area and the index of the neighbour cell
/// across it. `neighbor < 0` ([`VORONOI_BOUNDARY`]) marks a residual
/// initial-box face; a [`RadicalVoronoi`](crate::compute::RadicalVoronoi)
/// tessellation never leaves one, because every periodic cell is bounded by
/// real neighbours — its own images at the least.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct VoronoiFace {
    /// Face area (Å²).
    pub area: F,
    /// Index of the generator across this face (an atom/probe index), or a
    /// negative sentinel for an unclipped initial-box face.
    pub neighbor: i64,
    /// Displacement to the periodic image across this face (Å).
    pub vector: [F; 3],
}

/// Boundary sentinel for an initial-box face that was never clipped away.
pub const VORONOI_BOUNDARY: i64 = -1;

/// Result of a radical-Voronoi tessellation: one entry per generator.
///
/// A cell is built by *successive half-space clipping* of an initially
/// box-sized convex polyhedron against the radical plane of each candidate
/// neighbour — the same plane-cut semantics as voro++'s
/// `voronoicell_base::nplane` (`src/v_cell.cpp`), with the radical (power)
/// offset from `radius_poly` (`src/v_rad_option.h`). voro++ maintains an
/// incremental vertex/edge structure for speed; molrs uses a direct
/// convex-polyhedron clip (deliberate deviation, documented on
/// [`RadicalVoronoi`](crate::compute::RadicalVoronoi)) — slower but numerically identical: the cut plane,
/// the kept half-space, and the resulting face/area/neighbour relations match.
///
/// # References
/// - Rycroft, *Chaos* **2009**, 19, 041111 (voro++ cell-by-cell algorithm).
/// - Aurenhammer, *SIAM J. Comput.* **1987**, 16, 78 (power diagrams).
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct VoronoiCells {
    /// Cell volume per generator (Å³).
    pub volumes: Vec<F>,
    /// Distinct vertices in the original generator image (Å), unordered per cell.
    pub vertices: Vec<Vec<[F; 3]>>,
    /// Bounding faces per generator.
    pub faces: Vec<Vec<VoronoiFace>>,
}

impl VoronoiCells {
    /// Sum of all cell volumes — equals the box volume for a correct periodic
    /// tessellation (the headline invariant).
    pub fn total_volume(&self) -> F {
        self.volumes.iter().sum()
    }

    /// Number of generators (cells).
    pub fn len(&self) -> usize {
        self.volumes.len()
    }

    /// Whether the tessellation is empty.
    pub fn is_empty(&self) -> bool {
        self.volumes.is_empty()
    }

    /// Sorted, de-duplicated neighbour generator indices of cell `i`
    /// (negative box sentinels dropped).
    pub fn neighbors(&self, i: usize) -> Vec<i64> {
        let mut v: Vec<i64> = self.faces[i]
            .iter()
            .map(|f| f.neighbor)
            .filter(|&n| n >= 0)
            .collect();
        v.sort_unstable();
        v.dedup();
        v
    }
}

/// One finished cell in generator-local coordinates.
pub(super) struct Cell {
    pub volume: F,
    pub faces: Vec<VoronoiFace>,
    pub vertices: Vec<[F; 3]>,
}

/// A convex polyhedron as vertices + outward-oriented face loops (vertex
/// indices). Built as a box, then clipped by [`Poly::clip`].
pub(crate) struct Poly {
    verts: Vec<[F; 3]>,
    /// `(neighbor_id, image displacement, ordered vertex-index loop)` — loop is CCW seen from
    /// outside (right-hand normal points outward).
    faces: Vec<(i64, [F; 3], Vec<usize>)>,
}

/// Signed plane residual. Near cancellation, retain the product and sum
/// roundoff in a short floating-point expansion so only true zeros snap.
fn plane_residual(n: [F; 3], v: [F; 3], off: F) -> F {
    let products = [n[0] * v[0], n[1] * v[1], n[2] * v[2]];
    let [x, y, z] = products;
    let d = x + y + z - off;
    let scale = x.abs() + y.abs() + z.abs() + off.abs();
    if d.abs() > 4.0 * F::EPSILON * scale {
        return d;
    }

    // Grow-expansion with TwoSum, from least to most significant term.
    let mut terms = [0.0; 7];
    terms[0] = -off;
    let mut len = 1;
    for (i, p) in products.into_iter().enumerate() {
        for mut q in [n[i].mul_add(v[i], -p), p] {
            for t in &mut terms[..len] {
                let sum = q + *t;
                let b = sum - q;
                *t = (q - (sum - b)) + (*t - b);
                q = sum;
            }
            terms[len] = q;
            len += 1;
        }
    }
    terms.into_iter().sum()
}

impl Poly {
    /// Axis-aligned box `[-hx,hx]×[-hy,hy]×[-hz,hz]` in cell-local coordinates
    /// (origin at the generator). All six faces carry the [`VORONOI_BOUNDARY`] id.
    pub(crate) fn box_cell(hx: F, hy: F, hz: F) -> Self {
        let verts = vec![
            [-hx, -hy, -hz], // 0
            [hx, -hy, -hz],  // 1
            [hx, hy, -hz],   // 2
            [-hx, hy, -hz],  // 3
            [-hx, -hy, hz],  // 4
            [hx, -hy, hz],   // 5
            [hx, hy, hz],    // 6
            [-hx, hy, hz],   // 7
        ];
        // Loops ordered so the right-hand normal points outward.
        let faces = vec![
            (VORONOI_BOUNDARY, [0.0; 3], vec![0, 3, 2, 1]), // -z (normal -z)
            (VORONOI_BOUNDARY, [0.0; 3], vec![4, 5, 6, 7]), // +z
            (VORONOI_BOUNDARY, [0.0; 3], vec![0, 1, 5, 4]), // -y
            (VORONOI_BOUNDARY, [0.0; 3], vec![2, 3, 7, 6]), // +y
            (VORONOI_BOUNDARY, [0.0; 3], vec![0, 4, 7, 3]), // -x
            (VORONOI_BOUNDARY, [0.0; 3], vec![1, 2, 6, 5]), // +x
        ];
        Poly { verts, faces }
    }

    /// Clip the polyhedron to the half-space `dot(n, x) <= off`, recording the
    /// new cap face with neighbour id `nid`. `n` need not be unit length.
    ///
    /// Ports the plane cut of `voronoicell_base::nplane` (`src/v_cell.cpp`):
    /// the kept half-space is the generator side of the radical plane.
    pub(crate) fn clip(&mut self, n: [F; 3], off: F, nid: i64) {
        let s: Vec<F> = self.verts.iter().map(|&v| plane_residual(n, v, off)).collect();
        if s.iter().all(|&d| d <= 0.0) {
            return; // plane does not cut the cell
        }

        // A power plane can leave only a point, edge or face.
        if !s.iter().any(|&d| d < 0.0) {
            self.verts.clear();
            self.faces.clear();
            return;
        }

        let mut new_verts: Vec<[F; 3]> = Vec::new();
        // old inside vertex -> new index
        let mut vmap: Vec<Option<usize>> = vec![None; self.verts.len()];
        // dedup edge intersections by unordered old-vertex pair
        use std::collections::HashMap;
        let mut cutmap: HashMap<(usize, usize), usize> = HashMap::new();

        let push_inside =
            |vmap: &mut Vec<Option<usize>>, new_verts: &mut Vec<[F; 3]>, i: usize| -> usize {
                if let Some(ni) = vmap[i] {
                    ni
                } else {
                    let ni = new_verts.len();
                    new_verts.push(self.verts[i]);
                    vmap[i] = Some(ni);
                    ni
                }
            };

        let interp = |a: usize, b: usize| -> [F; 3] {
            let t = s[a] / (s[a] - s[b]);
            let va = self.verts[a];
            let vb = self.verts[b];
            [
                va[0] + t * (vb[0] - va[0]),
                va[1] + t * (vb[1] - va[1]),
                va[2] + t * (vb[2] - va[2]),
            ]
        };

        let new_faces = &mut self.faces;
        let mut cap_verts: Vec<usize> = Vec::new();

        // Each surviving face lends its old loop buffer to the next face.
        let mut out = Vec::new();
        new_faces.retain_mut(|(_, _, lp)| {
            out.clear();
            let m = lp.len();
            for k in 0..m {
                let a = lp[k];
                let b = lp[(k + 1) % m];
                let inside_a = s[a] <= 0.0;
                if inside_a {
                    out.push(push_inside(&mut vmap, &mut new_verts, a));
                }
                if inside_a != (s[b] <= 0.0) {
                    // Crossings at a shared endpoint must also share its index.
                    let kept = if inside_a { a } else { b };
                    if s[kept] == 0.0 {
                        cap_verts.push(push_inside(&mut vmap, &mut new_verts, kept));
                        continue;
                    }
                    let key = if a < b { (a, b) } else { (b, a) };
                    let ci = *cutmap.entry(key).or_insert_with(|| {
                        let ni = new_verts.len();
                        new_verts.push(interp(a, b));
                        ni
                    });
                    out.push(ci);
                    cap_verts.push(ci);
                }
            }
            // drop consecutive duplicates
            out.dedup();
            if out.len() >= 2 && out.first() == out.last() {
                out.pop();
            }
            if out.len() < 3 {
                return false;
            }
            std::mem::swap(lp, &mut out);
            true
        });

        // Build the cap face on the cut plane from the collected intersection
        // vertices, ordered CCW about their centroid with outward normal +n.
        cap_verts.sort_unstable();
        cap_verts.dedup();
        if cap_verts.len() >= 3 {
            let cap = order_cap(&new_verts, &cap_verts, n);
            if !cap.is_empty() {
                new_faces.push((nid, n, cap));
            }
        }

        self.verts = new_verts;
    }

    /// Distance from the generator (the cell-local origin) to the farthest
    /// vertex. A candidate neighbour whose radical plane lies beyond this
    /// radius cannot cut the cell — the basis for the O(N) candidate-search
    /// termination bound of [`RadicalVoronoi`](crate::compute::RadicalVoronoi).
    pub(crate) fn max_vertex_dist(&self) -> F {
        self.verts
            .iter()
            .map(|v| dot(*v, *v))
            .fold(0.0, F::max)
            .sqrt()
    }

    /// Cell volume via outward-face tetrahedra from the origin: `V = (1/6) Σ_face Σ_fan v0·(va×vb)`.
    pub(crate) fn volume(&self) -> F {
        let mut v6 = 0.0;
        for (_, _, lp) in &self.faces {
            let p0 = self.verts[lp[0]];
            for k in 1..lp.len() - 1 {
                let pa = self.verts[lp[k]];
                let pb = self.verts[lp[k + 1]];
                v6 += dot(p0, cross(pa, pb));
            }
        }
        (v6 / 6.0).abs()
    }

    /// Keep only vertices referenced by a surviving face, in local coordinates.
    pub(super) fn finish(mut self) -> Cell {
        let volume = self.volume();
        let mut used = vec![false; self.verts.len()];
        let faces = self
            .faces
            .iter()
            .filter_map(|&(neighbor, vector, ref lp)| {
                let mut an = [0.0; 3];
                // Translate to a face vertex to avoid cancellation on small caps.
                let origin = self.verts[lp[0]];
                for edge in lp[1..].windows(2) {
                    let a = sub(self.verts[edge[0]], origin);
                    let b = sub(self.verts[edge[1]], origin);
                    let c = cross(a, b);
                    an[0] += c[0];
                    an[1] += c[1];
                    an[2] += c[2];
                }
                let area = 0.5 * norm(an);
                if area == 0.0 {
                    return None;
                }
                for &i in lp {
                    used[i] = true;
                }
                Some(VoronoiFace {
                    area,
                    neighbor,
                    vector,
                })
            })
            .collect();
        let mut indices = used.into_iter();
        self.verts.retain(|_| indices.next().unwrap());
        Cell {
            volume,
            faces,
            vertices: self.verts,
        }
    }
}

/// Order cap vertices CCW about their centroid, in the plane with outward
/// normal `n`.
fn order_cap(verts: &[[F; 3]], idx: &[usize], n: [F; 3]) -> Vec<usize> {
    let nn = norm(n).max(1e-300);
    let nhat = [n[0] / nn, n[1] / nn, n[2] / nn];
    let mut c = [0.0; 3];
    for &i in idx {
        c[0] += verts[i][0];
        c[1] += verts[i][1];
        c[2] += verts[i][2];
    }
    let k = idx.len() as F;
    c = [c[0] / k, c[1] / k, c[2] / k];
    // in-plane basis (u, w) with w = n × u
    let mut u = sub(verts[idx[0]], c);
    let ul = norm(u);
    if ul == 0.0 {
        return Vec::new();
    }
    u = [u[0] / ul, u[1] / ul, u[2] / ul];
    let w = cross(nhat, u);
    let mut keyed: Vec<(F, usize)> = idx
        .iter()
        .map(|&i| {
            let d = sub(verts[i], c);
            (dot(d, w).atan2(dot(d, u)), i)
        })
        .collect();
    keyed.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    keyed.into_iter().map(|(_, i)| i).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn box_cell_volume_is_exact() {
        let p = Poly::box_cell(1.0, 2.0, 3.0);
        assert!((p.volume() - 8.0 * 6.0).abs() < 1e-12);
    }

    #[test]
    fn cuts_share_endpoints_but_preserve_short_edges() {
        let mut p = Poly::box_cell(1.0, 1.0, 1.0);
        p.clip([1.0; 3], 1.0, 4);
        let cell = p.finish();
        assert_eq!(cell.vertices.len(), 7);
        assert_eq!(cell.faces.len(), 7);
        assert_eq!(cell.faces.last().unwrap().vector, [1.0; 3]);

        // One ulp from a corner is within the dot-product error bound.
        for delta in [1e-8, F::EPSILON] {
            let mut p = Poly::box_cell(1.0, 1.0, 1.0);
            p.clip([1.0; 3], 1.0 + delta, 4);
            assert_eq!(p.finish().vertices.len(), 10);
        }
    }

    #[test]
    fn a_plane_leaving_only_a_face_empties_the_cell() {
        let mut p = Poly::box_cell(1.0, 1.0, 1.0);
        p.clip([1.0, 0.0, 0.0], -1.0, 1);
        let cell = p.finish();
        assert_eq!(cell.volume, 0.0);
        assert!(cell.faces.is_empty());
        assert!(cell.vertices.is_empty());
    }

    #[test]
    fn single_plane_clip_halves_the_box() {
        // Clip a unit-half-extent cube by x <= 0 → volume halves, new cap area = 4.
        let mut p = Poly::box_cell(1.0, 1.0, 1.0);
        p.clip([1.0, 0.0, 0.0], 0.0, 7);
        assert!((p.volume() - 4.0).abs() < 1e-12, "vol {}", p.volume());
        let cap = p
            .finish()
            .faces
            .into_iter()
            .find(|f| f.neighbor == 7)
            .unwrap();
        assert!((cap.area - 4.0).abs() < 1e-12, "cap area {}", cap.area);
    }
}
