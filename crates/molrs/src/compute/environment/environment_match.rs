//! Environment matching by one-to-one bond vector assignments.

use std::collections::{BTreeMap, VecDeque};
use std::ops::Bound::{Excluded, Unbounded};

use smallvec::SmallVec;

use crate::op::{DEFAULT_GAP_TOL, det3, superpose, transform_point};
use molrs::core::{Neighbors, QueryMode};
use molrs::op::{
    F, Vec3,
    vec3::{norm, scale, sub},
};

use crate::compute::{Compute, ComputeError, Partition, is_half_shell, require_disp};

/// Cluster particles whose nonempty environments admit a bijection with
/// every bond vector distance strictly below the threshold (Å).
///
/// Compare vectors in the lab frame by default. With registration, test the
/// proper origin-fixed least-squares rotation for each feasible permutation.
/// This can require `n!` fits, so the default registration limit is 8 bonds.
///
/// A half-shell table credits both particles (reversing the second bond),
/// a cross-query table only the query particle. The result is a [`Partition`]
/// into connected components, numbered by first particle occurrence.
#[derive(Debug, Clone, Copy)]
pub struct EnvironmentMatch {
    threshold: F,
    registration: bool,
    max_neighbors_for_registration: usize,
}

/// The data an [`EnvironmentMatch`] analyses.
#[derive(Debug, Clone, Copy)]
pub struct EnvironmentMatchInput<'a> {
    /// One snapshot's neighbor table with the `disp` column.
    pub neighbors: &'a Neighbors,
}

impl EnvironmentMatch {
    /// Rotation-invariant registration when not set: off (compare bond
    /// vectors as they are).
    pub const DEFAULT_REGISTRATION: bool = false;
    /// The largest environment registration accepts when not set.
    pub const DEFAULT_MAX_NEIGHBORS_FOR_REGISTRATION: usize = 8;

    /// Require every matched distance to be below `threshold` (Å).
    /// Registration off; registration limit 8 neighbors.
    ///
    /// # Errors
    /// [`ComputeError::OutOfRange`] for a negative or NaN threshold.
    pub fn new(threshold: F) -> Result<Self, ComputeError> {
        if threshold.is_nan() || threshold < 0.0 {
            return Err(ComputeError::OutOfRange {
                field: "EnvironmentMatch::threshold",
                value: threshold.to_string(),
            });
        }
        Ok(Self {
            threshold,
            registration: Self::DEFAULT_REGISTRATION,
            max_neighbors_for_registration: Self::DEFAULT_MAX_NEIGHBORS_FOR_REGISTRATION,
        })
    }

    /// Fit a proper rotation for each candidate assignment.
    pub fn with_registration(mut self, on: bool) -> Self {
        self.registration = on;
        self
    }

    /// The largest environment registration accepts (default
    /// [`DEFAULT_MAX_NEIGHBORS_FOR_REGISTRATION`](Self::DEFAULT_MAX_NEIGHBORS_FOR_REGISTRATION)). An
    /// environment with more neighbors makes [`compute`](Compute::compute)
    /// fail with [`ComputeError::OutOfRange`].
    ///
    /// # Errors
    /// [`ComputeError::OutOfRange`] for 0.
    pub fn with_max_neighbors_for_registration(mut self, n: usize) -> Result<Self, ComputeError> {
        if n == 0 {
            return Err(ComputeError::OutOfRange {
                field: "EnvironmentMatch::max_neighbors_for_registration",
                value: "0".into(),
            });
        }
        self.max_neighbors_for_registration = n;
        Ok(self)
    }

    /// The match threshold, Å.
    pub fn threshold(&self) -> F {
        self.threshold
    }

    /// The registration neighbor limit.
    pub fn max_neighbors_for_registration(&self) -> usize {
        self.max_neighbors_for_registration
    }

    /// Whether environments `a` and `b` (same bond count) match.
    fn matches(&self, a: &[Vec3], b: &[Vec3], mags: (&[F], &[F])) -> Result<bool, ComputeError> {
        if a.is_empty()
            || self.threshold == 0.0
            || mags
                .0
                .iter()
                .zip(mags.1)
                .any(|(&x, &y)| separated(x, y, self.threshold))
        {
            return Ok(false);
        }
        if !self.registration {
            return Ok(lab_match(a, b, self.threshold));
        }
        if a.len() == 1 {
            return Ok((mags.0[0] - mags.1[0]).abs() < self.threshold);
        }
        if a == b {
            return Ok(true);
        }
        // An exact permutation proves a zero-residual identity fit. Consume
        // each partner once, preserving the original order for the search.
        if mags.0 == mags.1 {
            let mut unmatched = b.to_vec();
            for x in a {
                let Some(i) = unmatched.iter().position(|y| y == x) else {
                    break;
                };
                unmatched.swap_remove(i);
            }
            if unmatched.is_empty() {
                return Ok(true);
            }
        }
        // Adjacent ± pairs cancel exactly at the centroid, so superpose
        // fits only a rotation. Swap whole pairs during the search.
        let symmetric = |v: &[Vec3]| v.iter().map(|&x| [x, scale(x, -1.)]).collect::<Vec<_>>();
        registered_match(
            &mut symmetric(a),
            &mut symmetric(b),
            &vec![1.; 2 * a.len()],
            0,
            self.threshold,
        )
    }
}

/// Bond-vector fingerprints for every particle, built in a single
/// O(n_pairs) pass over the neighbor list. In self-query mode each pair
/// contributes to both endpoints (the `j`-side bond reversed); in
/// cross-query only the query-side (`i`) endpoint. Within each
/// particle's list bonds land in ascending pair-index order.
///
/// # Errors
/// [`ComputeError::BadShape`] for a table without `disp`;
/// [`ComputeError::NonFinite`] for a non-finite bond;
/// [`ComputeError::OutOfRange`] for a pair index past the point counts.
fn build_all_bond_vectors(nlist: &Neighbors) -> Result<Vec<Vec<Vec3>>, ComputeError> {
    let disp = require_disp(nlist)?;
    let symmetric = is_half_shell(nlist.mode());
    let n = match nlist.mode() {
        QueryMode::SelfQuery { n_points } => n_points,
        QueryMode::CrossQuery { n_query_points, .. } => n_query_points,
    };
    let mut bonds: Vec<Vec<Vec3>> = vec![Vec::new(); n];
    for (k, ((&i, &j), row)) in nlist
        .query_point_indices()
        .iter()
        .zip(nlist.point_indices())
        .zip(disp.outer_iter())
        .enumerate()
    {
        let v = [row[0], row[1], row[2]];
        if let Some(c) = v.iter().position(|x| !x.is_finite()) {
            return Err(ComputeError::NonFinite {
                where_: "pair disp",
                index: 3 * k + c,
            });
        }
        let (i, j) = (i as usize, j as usize);
        if i >= n || (symmetric && j >= n) {
            return Err(ComputeError::OutOfRange {
                field: "pair index",
                value: format!("({i}, {j}) of pair {k} past the table's {n} points"),
            });
        }
        bonds[i].push(v);
        // A self-query has no self-pairs (i < j), so the reversed bond is
        // never the same row twice.
        if symmetric {
            bonds[j].push([-v[0], -v[1], -v[2]]);
        }
    }
    Ok(bonds)
}

/// Sorted radii are a necessary filter by the reverse triangle inequality.
fn magnitudes_sorted(bonds: &[Vec3]) -> Vec<F> {
    let mut mags: Vec<_> = bonds.iter().copied().map(norm).collect();
    mags.sort_by(F::total_cmp);
    mags
}

// Leave borderline decisions to the actual vector residuals. Allow for
// rounding in both 3D norms and their difference.
fn separated(x: F, y: F, limit: F) -> bool {
    (x - y).abs() > limit + 8. * F::EPSILON * x.max(y)
}

/// Grow a matching by one bond at a time. Search alternating paths only
/// when a bond has no free partner. The queue avoids a recursion limit
/// for unrestricted lab-frame coordination numbers.
fn lab_match(a: &[Vec3], b: &[Vec3], threshold: F) -> bool {
    let close = |x, y| norm(sub(x, y)) < threshold;
    if a.iter().zip(b).all(|(&x, &y)| close(x, y)) {
        return true;
    }
    let mut owner = vec![None; b.len()];
    let mut previous = vec![None; b.len()];
    let mut queue = VecDeque::new();
    'bond: for start in 0..a.len() {
        previous.fill(None);
        queue.clear();
        queue.push_back((start, None));
        while let Some((i, via)) = queue.pop_front() {
            for (j, &y) in b.iter().enumerate() {
                if previous[j].is_some() || !close(a[i], y) {
                    continue;
                }
                previous[j] = Some((i, via));
                if let Some(next) = owner[j] {
                    queue.push_back((next, Some(j)));
                } else {
                    // Flip the path from the free partner back to start.
                    let mut end = Some(j);
                    while let Some(k) = end {
                        let (left, prior) = previous[k].unwrap();
                        owner[k] = Some(left);
                        end = prior;
                    }
                    continue 'bond;
                }
            }
        }
        return false;
    }
    true
}

/// The prefix is paired. Rotations preserve lengths and pair distances,
/// so two residuals below t can change a pair distance by less than 2t.
fn registered_match(
    a: &mut [[Vec3; 2]],
    b: &mut [[Vec3; 2]],
    weights: &[F],
    depth: usize,
    threshold: F,
) -> Result<bool, ComputeError> {
    if depth == a.len() {
        let fit = superpose(a.as_flattened(), b.as_flattened(), weights, DEFAULT_GAP_TOL).map_err(
            |e| ComputeError::OutOfRange {
                field: "EnvironmentMatch registration",
                value: e.to_string(),
            },
        )?;
        if a.iter()
            .zip(b.iter())
            .all(|(x, y)| norm(sub(transform_point(&fit.rigid, x[0]), y[0])) < threshold)
        {
            return Ok(true);
        }
        // Quaternion roundoff can leave a nonzero residual for an exact
        // signed axis permutation. Accept the rounded candidate only if
        // it proves a proper rotation with zero error on every bond.
        let mut exact = fit.rigid;
        exact.rotation = exact.rotation.map(|row| row.map(F::round));
        return Ok(exact.rotation.iter().all(|&row| norm(row) == 1.)
            && det3(&exact.rotation) == 1.
            && a.iter()
                .zip(b.iter())
                .all(|(x, y)| transform_point(&exact, x[0]) == y[0]));
    }

    // Branch on the most constrained remaining vector first. Keep its
    // candidates so we only check each pair against the prefix once.
    let mut best = depth;
    let mut partners = SmallVec::<[usize; 8]>::new();
    for (i, &[x, _]) in a.iter().enumerate().skip(depth) {
        let mut candidates = SmallVec::new();
        for (j, &[y, _]) in b.iter().enumerate().skip(depth) {
            if !separated(norm(x), norm(y), threshold)
                && (0..depth).all(|k| {
                    let dx = norm(sub(x, a[k][0]));
                    let dy = norm(sub(y, b[k][0]));
                    !separated(dx, dy, 2. * threshold)
                })
            {
                candidates.push(j);
            }
        }
        if candidates.is_empty() {
            return Ok(false);
        }
        if i == depth || candidates.len() < partners.len() {
            best = i;
            partners = candidates;
        }
    }
    a.swap(depth, best);
    for j in partners {
        if b[depth..j].contains(&b[j]) {
            continue;
        }
        b.swap(depth, j);
        if registered_match(a, b, weights, depth + 1, threshold)? {
            return Ok(true);
        }
        b.swap(depth, j);
    }
    a.swap(depth, best);
    Ok(false)
}

fn root(parent: &mut [usize], mut i: usize) -> usize {
    while parent[i] != i {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    i
}

impl Compute for EnvironmentMatch {
    type Input<'a> = EnvironmentMatchInput<'a>;
    type Output = EnvironmentMatchResult;

    /// # Errors
    /// [`ComputeError::BadShape`] for a table without `disp`;
    /// [`ComputeError::NonFinite`] for a non-finite bond;
    /// [`ComputeError::OutOfRange`] in registration mode for an environment
    /// with more neighbors than the registration limit.
    fn compute(
        &self,
        input: EnvironmentMatchInput<'_>,
    ) -> Result<EnvironmentMatchResult, ComputeError> {
        let bonds = build_all_bond_vectors(input.neighbors)?;
        let n = bonds.len();
        let fingerprints: Vec<Vec<F>> = bonds.iter().map(|b| magnitudes_sorted(b)).collect();

        // Only same-length bond sets can match: bucket by neighbor count.
        let mut by_len: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (i, b) in bonds.iter().enumerate() {
            by_len.entry(b.len()).or_default().push(i);
        }
        if self.registration
            && let Some((&too_many, bucket)) = by_len
                .range((Excluded(self.max_neighbors_for_registration), Unbounded))
                .next()
        {
            return Err(ComputeError::OutOfRange {
                field: "EnvironmentMatch::max_neighbors_for_registration",
                value: format!(
                    "particle {} has {too_many} neighbors, above the registration limit {} \
                     (raise it with with_max_neighbors_for_registration, or match without \
                     registration)",
                    bucket[0], self.max_neighbors_for_registration
                ),
            });
        }

        // Stream unions, keeping the lowest particle as each root. A match
        // is not transitive, so every particle remains a comparison candidate.
        let mut parent: Vec<_> = (0..n).collect();
        for (_, bucket) in by_len.range_mut(1..) {
            bucket.sort_unstable_by(|&i, &j| fingerprints[i][0].total_cmp(&fingerprints[j][0]));
            for (ai, &a) in bucket.iter().enumerate() {
                let mut ra = root(&mut parent, a);
                for &b in &bucket[ai + 1..] {
                    if separated(fingerprints[a][0], fingerprints[b][0], self.threshold) {
                        break;
                    }
                    let rb = root(&mut parent, b);
                    if ra != rb
                        && self.matches(
                            &bonds[a],
                            &bonds[b],
                            (&fingerprints[a], &fingerprints[b]),
                        )?
                    {
                        parent[ra.max(rb)] = ra.min(rb);
                        ra = ra.min(rb);
                    }
                }
            }
        }
        let mut cluster_idx = Vec::with_capacity(n);
        let mut n_clusters = 0;
        for (i, &p) in parent.iter().enumerate() {
            if i == p {
                cluster_idx.push(n_clusters as u32);
                n_clusters += 1;
            } else {
                cluster_idx.push(cluster_idx[p]);
            }
        }

        Ok(EnvironmentMatchResult {
            cluster_idx,
            n_clusters,
            fingerprints,
        })
    }
}

/// One snapshot's environment classes; a [`Partition`] of the particles.
#[derive(Debug, Clone, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct EnvironmentMatchResult {
    /// Particle → environment-class label (`0..n_clusters`), classes numbered
    /// in order of their lowest particle.
    pub cluster_idx: Vec<u32>,
    /// Number of distinct environment classes.
    pub n_clusters: usize,
    /// Per-particle sorted bond magnitudes, Å (the raw feature).
    pub fingerprints: Vec<Vec<F>>,
}

impl Partition for EnvironmentMatchResult {
    fn n_items(&self) -> usize {
        self.cluster_idx.len()
    }

    fn group_of(&self, item: usize) -> Option<u64> {
        Some(u64::from(self.cluster_idx[item]))
    }
}

crate::compute::spec::compute_spec! {
    EnvironmentMatch as "EnvironmentMatch";
    params |s| {
        threshold: Float;
        registration: Bool = EnvironmentMatch::DEFAULT_REGISTRATION => s.registration;
        max_neighbors_for_registration: Int
            = EnvironmentMatch::DEFAULT_MAX_NEIGHBORS_FOR_REGISTRATION
            => s.max_neighbors_for_registration;
    }
    inputs {
        neighbors: Neighbors;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compute::fixtures::neighbors_of;
    use crate::core::Cell;
    use molrs::core::SimBox;

    /// A snapshot: positions in an open cube of side `box_len` at the origin.
    struct Snapshot {
        positions: Vec<[F; 3]>,
        simbox: SimBox,
    }

    fn frame_with(positions: &[[F; 3]], box_len: F) -> Snapshot {
        Snapshot {
            positions: positions.to_vec(),
            simbox: SimBox::new(
                Cell::Lengths([box_len; 3]),
                [0.0 as F, 0.0 as F, 0.0 as F],
                [false; 3],
            )
            .unwrap(),
        }
    }

    fn nlist_from_frame(frame: &Snapshot, cutoff: F) -> Neighbors {
        neighbors_of(&frame.positions, &frame.simbox, cutoff)
    }

    fn classify(m: EnvironmentMatch, nl: &Neighbors) -> EnvironmentMatchResult {
        m.compute(EnvironmentMatchInput { neighbors: nl }).unwrap()
    }

    #[test]
    fn lab_assignment_can_reassign_but_not_reuse_partners() {
        // The first bond can use either partner, the second only the first.
        let a = [[1., 0., 0.], [1.125, 0., 0.]];
        let b = [[1., 0., 0.], [0.875, 0., 0.]];
        assert!(lab_match(&a, &b, 0.2));
        assert!(!lab_match(&a, &b, 0.125));
        assert!(!lab_match(&[a[1]; 2], &b, 0.2));
        assert!(lab_match(&[a[1]; 2], &[a[1]; 2], 0.01));
    }

    #[test]
    fn registration_preserves_multiplicity_under_permutation() {
        let x = [1., 0., 0.];
        let y = [0., 1., 0.];
        let a = [x, x, x, y];
        let mags = magnitudes_sorted(&a);
        let m = EnvironmentMatch::new(0.01).unwrap().with_registration(true);
        assert!(m.matches(&a, &[y, x, x, x], (&mags, &mags)).unwrap());
        assert!(!m.matches(&a, &[x, x, y, y], (&mags, &mags)).unwrap());
    }

    #[test]
    fn exact_quarter_turn_has_zero_residual() {
        let a = [[1., 0., 0.], [0., 1.5, 0.], [0., 0., 2.]];
        let mut b = a.map(|[x, y, z]| [-y, x, z]);
        let mags = magnitudes_sorted(&a);
        let m = EnvironmentMatch::new(F::EPSILON)
            .unwrap()
            .with_registration(true);
        assert!(m.matches(&a, &b, (&mags, &mags)).unwrap());
        b[0][1] += F::EPSILON;
        assert!(!m.matches(&a, &b, (&mags, &magnitudes_sorted(&b))).unwrap());
    }

    #[test]
    fn registration_excludes_reflection_and_translation() {
        let a = [[1., 0., 0.], [0., 2., 0.], [0., 0., 3.]];
        let m = EnvironmentMatch::new(0.01).unwrap().with_registration(true);
        for b in [
            a.map(|[x, y, z]| [-x, y, z]),
            a.map(|[x, y, z]| [x + 0.25, y, z]),
        ] {
            assert!(
                !m.matches(&a, &b, (&magnitudes_sorted(&a), &magnitudes_sorted(&b)))
                    .unwrap()
            );
        }
    }

    #[test]
    fn angular_outlier_fails_after_fitting_even_with_equal_radii() {
        // Two long orthogonal bonds pin the axes. Tilting the short bond
        // by ~0.14 radians keeps RMSD below 0.1 but its residual above 0.1.
        let a = [[10., 0., 0.], [0., 12., 0.], [0., 0., 1.]];
        let b = [a[0], a[1], [0.14, 0., (1.0_f64 - 0.14 * 0.14).sqrt()]];
        let m = EnvironmentMatch::new(0.1).unwrap().with_registration(true);
        assert!(
            !m.matches(&a, &b, (&magnitudes_sorted(&a), &magnitudes_sorted(&b)))
                .unwrap()
        );
    }

    #[test]
    fn transitive_chain_and_empty_environments() {
        use molrs::core::{NeighborColumns, NeighborPair};
        let pairs = [1.25, 3., 1., 1.125]
            .into_iter()
            .enumerate()
            .map(|(i, x)| NeighborPair {
                i: i as u32,
                j: 0,
                dist_sq: x * x,
                disp: [x, 0., 0.],
            });
        let nl = Neighbors::from_pairs(
            pairs,
            NeighborColumns::FULL,
            QueryMode::CrossQuery {
                n_points: 1,
                n_query_points: 6,
            },
        );
        for registration in [false, true] {
            let m = EnvironmentMatch::new(0.15)
                .unwrap()
                .with_registration(registration)
                .with_max_neighbors_for_registration(usize::MAX)
                .unwrap();
            assert_eq!(classify(m, &nl).cluster_idx, [0, 1, 0, 0, 2, 3]);
        }
        let m = EnvironmentMatch::new(0.).unwrap();
        assert!(
            !m.matches(&[[1.; 3]], &[[1.; 3]], (&[3_f64.sqrt()], &[3_f64.sqrt()]))
                .unwrap()
        );
    }

    #[test]
    fn equal_radii_do_not_erase_directions() {
        let x = [1., 0., 0.];
        let y = [0., 1., 0.];
        let m = EnvironmentMatch::new(0.1).unwrap();
        assert!(
            !m.matches(&[x, y], &[x, [-1., 0., 0.]], (&[1.; 2], &[1.; 2]))
                .unwrap()
        );
    }

    #[test]
    fn registered_outlier_cannot_hide_in_the_mean() {
        let a = [[1., 0., 0.], [0., 1.5, 0.], [0., 0., 2.]];
        let b = [[0., 0., 2.125], [0., 1., 0.], [-1.5, 0., 0.]];
        for (threshold, expected) in [(0.1, false), (0.125, false), (0.126, true)] {
            let m = EnvironmentMatch::new(threshold)
                .unwrap()
                .with_registration(true);
            assert_eq!(
                m.matches(&a, &b, (&magnitudes_sorted(&a), &magnitudes_sorted(&b)))
                    .unwrap(),
                expected
            );
        }
    }

    /// Corresponding satellites on the two octahedra have the same direction.
    fn paired_octahedra() -> Snapshot {
        let mut p: Vec<[F; 3]> = Vec::new();
        for &(cx, cy, cz) in &[(5.0_f64, 5.0, 5.0), (10.0_f64, 5.0, 5.0)] {
            p.push([cx, cy, cz]); // centre (6 bonds of length 1)
            for &(dx, dy, dz) in &[
                (1.0_f64, 0.0, 0.0),
                (-1.0, 0.0, 0.0),
                (0.0, 1.0, 0.0),
                (0.0, -1.0, 0.0),
                (0.0, 0.0, 1.0),
                (0.0, 0.0, -1.0),
            ] {
                p.push([cx + dx, cy + dy, cz + dz]); // satellite (1 bond)
            }
        }
        frame_with(&p, 20.0)
    }

    #[test]
    fn two_octahedra_centres_share_a_class() {
        let frame = paired_octahedra();
        let nl = nlist_from_frame(&frame, 1.2);
        let r = &classify(EnvironmentMatch::new(1e-9).unwrap(), &nl);
        assert_eq!(r.cluster_idx, [0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5, 6]);
        assert_eq!(r.n_clusters, 7);
    }

    #[test]
    fn distinct_fingerprints_get_distinct_classes() {
        // Three particles forming a chain: 0 has 1 neighbour, 1 has 2, 2 has 1.
        let frame = frame_with(
            &[[0.0_f64, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
            10.0,
        );
        let nl = nlist_from_frame(&frame, 1.5);
        let r = &classify(EnvironmentMatch::new(1e-9).unwrap(), &nl);
        // The end bonds point in opposite directions.
        assert_eq!(r.cluster_idx, [0, 1, 2]);
        assert_eq!(r.n_clusters, 3);
    }

    #[test]
    fn threshold_merges_near_matches() {
        // Two centres with slightly perturbed bond lengths: 1.00 vs 1.01.
        // Threshold 0.05 merges them; threshold 0.001 keeps them apart.
        let mut p: Vec<[F; 3]> = Vec::new();
        for (cx, off) in &[(5.0_f64, 1.00_f64), (10.0_f64, 1.01_f64)] {
            p.push([*cx, 5.0, 5.0]);
            for &(dx, dy, dz) in &[
                (*off, 0.0, 0.0),
                (-*off, 0.0, 0.0),
                (0.0, *off, 0.0),
                (0.0, -*off, 0.0),
            ] {
                p.push([*cx + dx, 5.0 + dy, 5.0 + dz]);
            }
        }
        let frame = frame_with(&p, 20.0);
        let nl = nlist_from_frame(&frame, 1.5);
        let merged = &classify(EnvironmentMatch::new(0.05).unwrap(), &nl);
        assert_eq!(merged.cluster_idx[0], merged.cluster_idx[5]);

        let split = &classify(EnvironmentMatch::new(0.001).unwrap(), &nl);
        assert_ne!(split.cluster_idx[0], split.cluster_idx[5]);
    }

    /// Regression guard for the single-pass `build_all_bond_vectors`
    /// dispatch: an asymmetric chain with two *distinct* bond lengths
    /// pins each particle's collected bond set via the public
    /// `fingerprints`. A mis-dispatch — dropping the reversed `j`-side
    /// bond, assigning to the wrong endpoint, or double-counting a pair —
    /// changes at least one fingerprint here.
    ///
    /// Geometry: three collinear atoms at x = 0.0, 1.0, 2.5 with cutoff
    /// 1.6 Å. Neighbor pairs: (0,1) at 1.0 and (1,2) at 1.5; (0,2) at 2.5
    /// is outside the cutoff. Expected sorted magnitudes:
    ///   atom 0 → [1.0]   atom 1 → [1.0, 1.5]   atom 2 → [1.5]
    #[test]
    fn fingerprints_dispatch_forward_and_reversed_bonds() {
        let frame = frame_with(
            &[[0.0_f64, 0.0, 0.0], [1.0, 0.0, 0.0], [2.5, 0.0, 0.0]],
            10.0,
        );
        let nl = nlist_from_frame(&frame, 1.6);
        let r = &classify(EnvironmentMatch::new(1e-9).unwrap(), &nl);

        let approx = |a: &[F], b: &[F]| {
            a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-9)
        };
        assert!(
            approx(&r.fingerprints[0], &[1.0]),
            "atom 0 fingerprint = {:?}",
            r.fingerprints[0]
        );
        assert!(
            approx(&r.fingerprints[1], &[1.0, 1.5]),
            "atom 1 fingerprint = {:?}",
            r.fingerprints[1]
        );
        assert!(
            approx(&r.fingerprints[2], &[1.5]),
            "atom 2 fingerprint = {:?}",
            r.fingerprints[2]
        );
    }

    #[test]
    fn invalid_threshold_errors() {
        assert!(EnvironmentMatch::new(-1.0).is_err());
    }

    /// The result is a partition: one group key per particle.
    #[test]
    fn result_is_a_partition() {
        let frame = paired_octahedra();
        let nl = nlist_from_frame(&frame, 1.2);
        let r = classify(EnvironmentMatch::new(1e-9).unwrap(), &nl);
        let p: &dyn Partition = &r;
        assert_eq!(p.n_items(), 14);
        assert_eq!(p.group_of(0), p.group_of(7));
        assert_ne!(p.group_of(0), p.group_of(1));
    }

    /// Registration above its neighbor limit used to fall back silently to
    /// magnitude-only matching; it is an error now.
    #[test]
    fn registration_above_the_limit_is_out_of_range() {
        let frame = paired_octahedra();
        let nl = nlist_from_frame(&frame, 1.2);
        let err = EnvironmentMatch::new(1e-6)
            .unwrap()
            .with_registration(true)
            .with_max_neighbors_for_registration(5)
            .unwrap()
            .compute(EnvironmentMatchInput { neighbors: &nl })
            .unwrap_err();
        assert!(matches!(err, ComputeError::OutOfRange { .. }));
        // Without registration the limit does not apply.
        let r = classify(
            EnvironmentMatch::new(1e-6)
                .unwrap()
                .with_max_neighbors_for_registration(5)
                .unwrap(),
            &nl,
        );
        assert_eq!(r.n_clusters, 7);
        assert!(matches!(
            EnvironmentMatch::new(1e-6)
                .unwrap()
                .with_max_neighbors_for_registration(0),
            Err(ComputeError::OutOfRange { .. })
        ));
    }

    /// A non-finite bond used to sort with a panic or match nothing; it is
    /// an error now.
    #[test]
    fn non_finite_bond_is_non_finite() {
        use molrs::core::{NeighborColumns, NeighborPair};
        let nl = Neighbors::from_pairs(
            [NeighborPair {
                i: 0,
                j: 1,
                dist_sq: 1.0,
                disp: [F::NAN, 0.0, 0.0],
            }],
            NeighborColumns::FULL,
            QueryMode::SelfQuery { n_points: 2 },
        );
        let err = EnvironmentMatch::new(0.1)
            .unwrap()
            .compute(EnvironmentMatchInput { neighbors: &nl })
            .unwrap_err();
        assert!(matches!(err, ComputeError::NonFinite { .. }));
    }

    #[test]
    fn registration_matches_rotated_octahedra() {
        // Particle 0: octahedron, axes (±x, ±y, ±z).
        // Particle 7: same octahedron rotated 45° about z. Lab-frame bond
        // vectors differ from particle 0's; registration finds the
        // rotation that aligns them.
        let mut p: Vec<[F; 3]> = Vec::new();
        for &(cx, cy, cz) in &[(5.0_f64, 5.0, 5.0), (12.0_f64, 5.0, 5.0)] {
            p.push([cx, cy, cz]);
            for &(dx, dy, dz) in &[
                (1.0_f64, 0.0, 0.0),
                (-1.0, 0.0, 0.0),
                (0.0, 1.0, 0.0),
                (0.0, -1.0, 0.0),
                (0.0, 0.0, 1.0),
                (0.0, 0.0, -1.0),
            ] {
                if cx > 10.0 {
                    // Rotate 45° about z for the second octahedron.
                    let c = std::f64::consts::FRAC_PI_4.cos();
                    let s = std::f64::consts::FRAC_PI_4.sin();
                    p.push([cx + c * dx - s * dy, cy + s * dx + c * dy, cz + dz]);
                } else {
                    p.push([cx + dx, cy + dy, cz + dz]);
                }
            }
        }
        let frame = frame_with(&p, 30.0);
        let nl = nlist_from_frame(&frame, 1.2);
        let r = &classify(
            EnvironmentMatch::new(1e-6).unwrap().with_registration(true),
            &nl,
        );
        let fixed = classify(EnvironmentMatch::new(1e-6).unwrap(), &nl);
        assert_ne!(fixed.cluster_idx[0], fixed.cluster_idx[7]);
        assert_eq!(r.cluster_idx[0], r.cluster_idx[7]);
    }
}
