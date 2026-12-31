//! Exact Euclidean distance transform on a uniform 3-D grid.
//!
//! Felzenszwalb–Huttenlocher lower envelope of parabolas, run separably
//! along z, then y, then x: `O(nx·ny·nz)` in total, and exact rather than a
//! chamfer approximation. Spacing may differ per axis (a periodic cell
//! divides each edge into a whole number of voxels), and a periodic grid
//! measures to the nearest seed image: each scanline is run over three
//! copies of itself and the middle copy kept, which is exact whenever the
//! nearest seed lies within one period — always so on a periodic grid with
//! any seed at all.

use crate::core::MolRsError;
use crate::op::F;

/// Stands in for +∞ while staying inside finite arithmetic (Å²).
const FAR: F = 1e20;

/// World-space distance (Å) from every voxel to the nearest seed voxel's
/// centre; seeds themselves are 0.
///
/// `shape` is `[nx, ny, nz]`, `steps` the spacing per axis (Å), and `seeds`
/// marks the seed voxels row-major with `i` outermost, the layout of
/// [`VoxelGrid::index`](super::VoxelGrid::index). `periodic` wraps every
/// axis. With no seed at all every distance is about `1e10` Å, larger than
/// any real grid.
///
/// # Errors
///
/// [`MolRsError::Validation`] when `seeds` does not hold `nx·ny·nz` entries
/// or a step is not positive and finite.
pub fn distance_transform(
    shape: [usize; 3],
    steps: [F; 3],
    seeds: &[bool],
    periodic: bool,
) -> Result<Vec<F>, MolRsError> {
    let [nx, ny, nz] = shape;
    if seeds.len() != nx * ny * nz {
        return Err(MolRsError::validation(format!(
            "distance transform: {} seeds for a {nx}×{ny}×{nz} grid",
            seeds.len()
        )));
    }
    if !steps.iter().all(|h| h.is_finite() && *h > 0.0) {
        return Err(MolRsError::validation(format!(
            "distance transform: steps must be positive, got {steps:?}"
        )));
    }
    let [hx, hy, hz] = steps;
    // Squared world distance, Å².
    let mut sq: Vec<F> = seeds.iter().map(|&s| if s { 0.0 } else { FAR }).collect();
    let longest = nx.max(ny).max(nz);
    let mut scratch = Scratch::new(if periodic { 3 * longest } else { longest }, periodic);

    for i in 0..nx {
        for j in 0..ny {
            scratch.transform(&mut sq, (i * ny + j) * nz, 1, nz, hz * hz);
        }
    }
    for i in 0..nx {
        for k in 0..nz {
            scratch.transform(&mut sq, i * ny * nz + k, nz, ny, hy * hy);
        }
    }
    for j in 0..ny {
        for k in 0..nz {
            scratch.transform(&mut sq, j * nz + k, ny * nz, nx, hx * hx);
        }
    }
    Ok(sq.into_iter().map(F::sqrt).collect())
}

/// Buffers for the 1-D pass, reused across scanlines.
struct Scratch {
    f: Vec<F>,
    d: Vec<F>,
    /// Locations of the parabolas in the lower envelope.
    v: Vec<usize>,
    /// Boundaries between neighbouring parabolas.
    z: Vec<F>,
    periodic: bool,
}

impl Scratch {
    fn new(max_len: usize, periodic: bool) -> Self {
        Self {
            f: vec![0.0; max_len],
            d: vec![0.0; max_len],
            v: vec![0; max_len],
            z: vec![0.0; max_len + 1],
            periodic,
        }
    }

    /// In-place 1-D squared-distance transform of the `n` values at
    /// `offset + q·stride`; `h2` is the squared spacing along them.
    fn transform(&mut self, data: &mut [F], offset: usize, stride: usize, n: usize, h2: F) {
        let copies = if self.periodic { 3 } else { 1 };
        let m = copies * n;
        let (f, d, v, z) = (&mut self.f, &mut self.d, &mut self.v, &mut self.z);
        for q in 0..m {
            f[q] = data[offset + (q % n) * stride];
        }

        // Parabola p is h2·(q − p)² + f[p]; `s` is where parabola q
        // overtakes the envelope's last one, in index units.
        let meet = |f: &[F], q: usize, p: usize| -> F {
            let (qf, pf) = (q as F, p as F);
            (f[q] + h2 * qf * qf - (f[p] + h2 * pf * pf)) / (2.0 * h2 * (qf - pf))
        };
        let mut k = 0;
        v[0] = 0;
        z[0] = F::NEG_INFINITY;
        z[1] = FAR;
        for q in 1..m {
            let mut s = meet(f, q, v[k]);
            while k > 0 && s <= z[k] {
                k -= 1;
                s = meet(f, q, v[k]);
            }
            k += 1;
            v[k] = q;
            z[k] = s;
            z[k + 1] = FAR;
        }

        k = 0;
        for (q, dq) in d.iter_mut().enumerate().take(m) {
            while z[k + 1] < q as F {
                k += 1;
            }
            let gap = q as F - v[k] as F;
            *dq = h2 * gap * gap + f[v[k]];
        }
        let first = if self.periodic { n } else { 0 };
        for q in 0..n {
            data[offset + q * stride] = d[first + q];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn single_seed(shape: [usize; 3], at: [usize; 3]) -> Vec<bool> {
        let mut seeds = vec![false; shape.iter().product()];
        seeds[(at[0] * shape[1] + at[1]) * shape[2] + at[2]] = true;
        seeds
    }

    #[test]
    fn one_seed_gives_exact_euclidean_distances() {
        // Seed at the origin of a 6×6×3 grid with 1 Å voxels: (3, 4, 0) is
        // a 3-4-5 triangle away, (2, 2, 1) is √9 = 3, (1, 1, 1) is √3.
        let shape = [6, 6, 3];
        let at = |i: usize, j: usize, k: usize| (i * 6 + j) * 3 + k;
        let d = distance_transform(shape, [1.0; 3], &single_seed(shape, [0, 0, 0]), false).unwrap();
        assert_eq!(d[at(0, 0, 0)], 0.0);
        assert!((d[at(3, 4, 0)] - 5.0).abs() < 1e-12);
        assert!((d[at(2, 2, 1)] - 3.0).abs() < 1e-12);
        assert!((d[at(1, 1, 1)] - 3.0_f64.sqrt()).abs() < 1e-12);
    }

    #[test]
    fn anisotropic_steps_scale_each_axis() {
        // Steps (0.5, 2, 1): voxel (4, 0, 0) is 2 Å from a seed at the
        // origin, (0, 1, 0) is 2 Å, (4, 1, 0) is √8.
        let shape = [5, 2, 1];
        let at = |i: usize, j: usize| i * 2 + j;
        let d = distance_transform(
            shape,
            [0.5, 2.0, 1.0],
            &single_seed(shape, [0, 0, 0]),
            false,
        )
        .unwrap();
        assert!((d[at(4, 0)] - 2.0).abs() < 1e-12);
        assert!((d[at(0, 1)] - 2.0).abs() < 1e-12);
        assert!((d[at(4, 1)] - 8.0_f64.sqrt()).abs() < 1e-12);
    }

    #[test]
    fn a_periodic_grid_measures_to_the_nearest_image() {
        // 10 voxels along x, seed at i = 0: voxel 9 is one voxel from the
        // seed's image at i = 10, voxel 5 is five either way. Free, voxel 9
        // is nine away.
        let shape = [10, 1, 1];
        let seeds = single_seed(shape, [0, 0, 0]);
        let wrapped = distance_transform(shape, [1.0; 3], &seeds, true).unwrap();
        assert!((wrapped[9] - 1.0).abs() < 1e-12);
        assert!((wrapped[5] - 5.0).abs() < 1e-12);
        let free = distance_transform(shape, [1.0; 3], &seeds, false).unwrap();
        assert!((free[9] - 9.0).abs() < 1e-12);
    }

    #[test]
    fn the_nearer_of_two_seeds_wins() {
        // Seeds at x = 0 and x = 6 on a 7-voxel line: voxel 4 is 2 from the
        // second, voxel 2 is 2 from the first, voxel 3 is 3 from both.
        let mut seeds = vec![false; 7];
        seeds[0] = true;
        seeds[6] = true;
        let d = distance_transform([7, 1, 1], [1.0; 3], &seeds, false).unwrap();
        assert_eq!(d, [0.0, 1.0, 2.0, 3.0, 2.0, 1.0, 0.0]);
    }

    #[test]
    fn a_mask_of_the_wrong_size_or_a_bad_step_is_refused() {
        assert!(distance_transform([2, 2, 2], [1.0; 3], &[false; 7], false).is_err());
        assert!(distance_transform([2, 2, 2], [1.0, 0.0, 1.0], &[false; 8], false).is_err());
    }
}
