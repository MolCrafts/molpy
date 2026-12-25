//! The per-particle bond-harmonic average — the one engine behind every
//! bond-orientational order parameter.
//!
//! For each particle `i` with neighbours `j`, the average
//!
//! ```text
//!   q_c(i) = Σ_j w_ij B_c(r̂_ij) / Σ_j w_ij   (default w_ij = 1)
//! ```
//!
//! of a [`BondBasis`] `B` evaluated on the bond directions is the table every
//! order parameter reads: the 3-D spherical harmonics `Y_ℓm` give Steinhardt's
//! `q_ℓm` (Steinhardt, Nelson & Ronchetti, *Phys. Rev. B* **28**, 784 (1983)),
//! the planar harmonic `e^{ikθ}` gives the 2-D `ψ_k`. [`BondBasis::average`] builds it
//! from a half-shell or directed neighbour table; [`QlmTable`] holds it and derives the
//! rotational invariants and the bond coherence the solid/liquid kernels read.

use molrs::core::{Complex, FOUR_PI, Neighbors, legendre_plm, wigner_3j, ylm_normalization};
use molrs::op::{F, Vec3};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};

use crate::compute::{ComputeError, is_half_shell, require_disp, require_self_query};

/// A family of functions of a bond direction whose neighbour average is an
/// order parameter.
///
/// A basis of order `n` has `n_components` complex components and parity
/// `(−1)^n` under bond reversal — which is what lets [`BondBasis::average`] visit a
/// half-shell pair once and credit both of its particles.
pub(crate) trait BondBasis {
    /// The order: `ℓ` of `Y_ℓm`, `k` of `e^{ikθ}`.
    fn order(&self) -> u32;

    /// Components per particle: `2ℓ + 1` for `Y_ℓm`, 1 for `e^{ikθ}`.
    fn n_components(&self) -> usize;

    /// Whether the basis is planar (`e^{ikθ}`) rather than spherical.
    fn planar(&self) -> bool;

    /// Evaluate the independent components (m ≥ 0 for spherical harmonics)
    /// on the bond `disp` (Å) into `out`. Return `false` for no direction in this
    /// basis (zero length, or zero in-plane length); `out` is then untouched.
    fn evaluate(&self, disp: Vec3, dist_sq: Option<F>, out: &mut [Complex]) -> bool;

    /// Average outgoing bonds. Half shells also credit the reverse bond
    /// with the basis parity. Rows without a usable direction are undefined.
    ///
    /// # Errors
    /// Reject unequal populations, missing displacements, non-finite direction
    /// components, invalid distances or indices, mismatched or invalid weights
    /// and zero total weight on usable bonds.
    fn average(
        &self,
        nlist: &Neighbors,
        weights: Option<ArrayView1<'_, F>>,
    ) -> Result<QlmTable, ComputeError> {
        let disp = require_disp(nlist)?;
        let (n, n_ends) = bond_population(nlist)?;
        let planar = self.planar();
        let (dimensions, distances) = if planar {
            (2, None)
        } else {
            (3, nlist.dist_sq())
        };
        if let Some(w) = weights
            && w.len() != nlist.n_pairs()
        {
            return Err(ComputeError::DimensionMismatch {
                expected: nlist.n_pairs(),
                got: w.len(),
                what: "weights against neighbor pairs",
            });
        }
        let m_count = self.n_components();
        let order = self.order();
        let parity = if order & 1 == 0 { 1.0 } else { -1.0 };

        let mut values = Array2::from_elem((n, m_count), Complex::ZERO);
        // None distinguishes an isolated particle from one with only zero weights.
        let mut totals = vec![None; n];
        let center = m_count / 2;
        let mut buf = vec![Complex::ZERO; m_count - center];
        for (k, (&i, &j)) in nlist
            .query_point_indices()
            .iter()
            .zip(nlist.point_indices())
            .enumerate()
        {
            let (i, j) = pair_index(i, j, n, k)?;
            let weight = weights.map_or(1.0, |w| w[k]);
            if !weight.is_finite() {
                return Err(ComputeError::NonFinite {
                    where_: "weights",
                    index: k,
                });
            }
            if weight < 0.0 {
                return Err(ComputeError::OutOfRange {
                    field: "weights",
                    value: format!("pair {k}: {weight} is negative"),
                });
            }
            let bond = [disp[[k, 0]], disp[[k, 1]], disp[[k, 2]]];
            if let Some(c) = bond[..dimensions].iter().position(|x| !x.is_finite()) {
                return Err(ComputeError::NonFinite {
                    where_: "pair disp",
                    index: 3 * k + c,
                });
            }
            let dist_sq = distances.map(|d| d[k]);
            if let Some(d) = dist_sq {
                if !d.is_finite() {
                    return Err(ComputeError::NonFinite {
                        where_: "dist_sq",
                        index: k,
                    });
                }
                if d < 0.0 || (d == 0.0 && bond != [0.0; 3]) {
                    return Err(ComputeError::OutOfRange {
                        field: "dist_sq",
                        value: format!("pair {k}: {d} is invalid for displacement {bond:?}"),
                    });
                }
            }
            if !self.evaluate(bond, dist_sq, &mut buf) {
                continue;
            }
            for (particle, sign) in [(i, 1.0), (j, parity)].into_iter().take(n_ends) {
                let (scale, total) = totals[particle].get_or_insert((weight, 0.0));
                if weight == 0.0 {
                    continue;
                }
                // Keep both sums in units of the largest usable weight seen
                // at this end, even for subnormal or near-maximum weights.
                let mut row = values.row_mut(particle);
                let row = &mut row.as_slice_mut().expect("row-major harmonics")[center..];
                if weight > *scale {
                    let factor = *scale / weight;
                    for v in &mut *row {
                        *v = v.scale(factor);
                    }
                    *total *= factor;
                    *scale = weight;
                }
                let relative = weight / *scale;
                *total += relative;
                for (value, b) in row.iter_mut().zip(&buf) {
                    *value += b.scale(sign * relative);
                }
            }
        }
        for (i, (mut row, total)) in values.outer_iter_mut().zip(totals).enumerate() {
            let Some((_, total)) = total else {
                row.fill(Complex::new(F::NAN, F::NAN));
                continue;
            };
            if total == 0.0 {
                return Err(ComputeError::OutOfRange {
                    field: "weights",
                    value: format!("particle {i} needs positive total weight"),
                });
            }
            let inv = total.recip();
            let row = row.as_slice_mut().expect("row-major harmonics");
            for v in &mut row[center..] {
                *v = v.scale(inv);
            }
            // Real weights preserve Y(l, -m) = (-1)^m conj(Y(l, m)).
            // Reconstruct once per particle. Planar rows have center = 0.
            for m in 1..=center {
                let sign = if m & 1 == 0 { 1.0 } else { -1.0 };
                row[center - m] = row[center + m].conj().scale(sign);
            }
        }
        Ok(QlmTable {
            order,
            planar,
            values,
        })
    }
}

/// The 3-D spherical harmonics `Y_ℓm`, `m = −ℓ … ℓ`, of the bond direction
/// (Condon–Shortley phase, physics normalisation; [`molrs::core::ylm_all`]).
#[derive(Debug, Clone)]
pub(crate) struct SphericalHarmonic {
    l: u32,
    normalization: Vec<F>,
}

impl SphericalHarmonic {
    pub(crate) fn new(l: u32) -> Self {
        // Only the Legendre polynomial and phase vary from bond to bond.
        let normalization = (0..=l).map(|m| ylm_normalization(l, m)).collect();
        Self { l, normalization }
    }

    /// The polar and azimuthal angles `(θ, φ)` of a bond (radians):
    /// `θ = arccos(dz / r) ∈ [0, π]`, `φ = atan2(dy, dx) ∈ [−π, π]`. `None`
    /// for a zero-length bond, which has no direction.
    pub(crate) fn angles(disp: Vec3) -> Option<(F, F)> {
        let cos_theta = Self::polar_cosine(disp, None)?;
        Some((cos_theta.acos(), disp[1].atan2(disp[0])))
    }

    /// Legendre polynomials take cos θ directly. A stored radius may have
    /// been rounded independently of the displacement.
    fn polar_cosine(disp: Vec3, dist_sq: Option<F>) -> Option<F> {
        let r = dist_sq.map_or_else(|| molrs::op::vec3::norm(disp), F::sqrt);
        if r == 0.0 || disp == [0.0; 3] {
            return None;
        }
        Some((disp[2] / r).clamp(-1.0, 1.0))
    }
}

impl BondBasis for SphericalHarmonic {
    fn order(&self) -> u32 {
        self.l
    }

    fn n_components(&self) -> usize {
        (2 * self.l + 1) as usize
    }

    fn planar(&self) -> bool {
        false
    }

    fn evaluate(&self, disp: Vec3, dist_sq: Option<F>, out: &mut [Complex]) -> bool {
        let Some(cos_theta) = Self::polar_cosine(disp, dist_sq) else {
            return false;
        };
        // exp(iφ) is the unit projection onto the xy plane. Keep atan2's
        // convention at the poles and avoid squaring range loss at extremes.
        let xy = Complex::new(disp[0], disp[1]);
        let radius_sq = xy.norm_sqr();
        let rotation = if radius_sq.is_normal() {
            xy.scale(radius_sq.sqrt().recip())
        } else {
            Complex::from_polar(1.0, xy.im.atan2(xy.re))
        };
        let mut phase = Complex::ONE;
        for (m, &norm) in self.normalization.iter().enumerate() {
            let amplitude = norm * legendre_plm(self.l, m as u32, cos_theta);
            out[m] = phase.scale(amplitude);
            phase = phase * rotation;
        }
        true
    }
}

/// The planar harmonic `e^{ikθ}` of the in-plane bond angle
/// `θ = atan2(dy, dx)`; the bond's `z` component is ignored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PlanarHarmonic {
    /// Rotational symmetry `k`.
    pub k: u32,
}

impl BondBasis for PlanarHarmonic {
    fn order(&self) -> u32 {
        self.k
    }

    fn n_components(&self) -> usize {
        1
    }

    fn planar(&self) -> bool {
        true
    }

    fn evaluate(&self, disp: Vec3, _dist_sq: Option<F>, out: &mut [Complex]) -> bool {
        let [dx, dy, _] = disp;
        if dx == 0.0 && dy == 0.0 {
            return false;
        }
        out[0] = Complex::from_polar(1.0, self.k as F * dy.atan2(dx));
        true
    }
}

/// Both indices must refer to the same particles in the same order.
/// Only their counts can be checked from a directed table.
/// Returns the particle count and the number of endpoints credited per row.
fn bond_population(neighbors: &Neighbors) -> Result<(usize, usize), ComputeError> {
    let n = neighbors.n_points();
    if neighbors.n_query_points() != n {
        return Err(ComputeError::BadShape {
            expected: "one particle population for bond order".into(),
            got: format!(
                "{} query points and {n} reference points",
                neighbors.n_query_points()
            ),
        });
    }
    let n_ends = if is_half_shell(neighbors.mode()) {
        2
    } else {
        1
    };
    Ok((n, n_ends))
}

/// `(i, j)` of pair `k` as particle indices below `n`.
fn pair_index(i: u32, j: u32, n: usize, k: usize) -> Result<(usize, usize), ComputeError> {
    let (i, j) = (i as usize, j as usize);
    if i >= n || j >= n {
        return Err(ComputeError::OutOfRange {
            field: "pair index",
            value: format!("({i}, {j}) of pair {k} past the table's {n} points"),
        });
    }
    Ok((i, j))
}

/// Per-particle bond-harmonic averages of one order: Steinhardt's `q_ℓm`
/// (`2ℓ + 1` components, column `m + ℓ`) or the planar `ψ_k` (one component).
///
/// Produced by [`Steinhardt`](crate::compute::Steinhardt) (through
/// [`SteinhardtResult::qlm`](crate::compute::SteinhardtResult::qlm)) and read
/// by [`SolidLiquid`](crate::compute::SolidLiquid), so the
/// harmonics are evaluated once. Values are dimensionless.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct QlmTable {
    order: u32,
    planar: bool,
    values: Array2<Complex>,
}

impl QlmTable {
    /// The order: `ℓ` of a spherical table, `k` of a planar one.
    pub fn order(&self) -> u32 {
        self.order
    }

    /// Whether the table holds the planar `ψ_k` rather than `q_ℓm`.
    pub fn is_planar(&self) -> bool {
        self.planar
    }

    /// Number of particles (rows).
    pub fn n_particles(&self) -> usize {
        self.values.nrows()
    }

    /// The averages, `n_particles × n_components`; a spherical table's column
    /// `m + ℓ` holds `q_ℓm`.
    pub fn values(&self) -> ArrayView2<'_, Complex> {
        self.values.view()
    }

    /// Per particle, the norm `√(Σ_m |q_ℓm|²)`.
    pub fn norms(&self) -> Array1<F> {
        self.values
            .outer_iter()
            .map(|row| row.iter().map(|q| q.norm_sqr()).sum::<F>().sqrt())
            .collect()
    }

    /// Per particle, the rotational invariant
    /// `q_ℓ = √( (4π/(2ℓ+1)) Σ_m |q_ℓm|² )`; on a planar table, `|ψ_k|`.
    pub fn ql(&self) -> Array1<F> {
        let pref = if self.planar {
            1.0
        } else {
            FOUR_PI / (2.0 * self.order as F + 1.0)
        };
        self.values
            .outer_iter()
            .map(|row| (pref * row.iter().map(|q| q.norm_sqr()).sum::<F>()).sqrt())
            .collect()
    }

    /// Per particle, the third-order invariant
    /// `w_ℓ = Σ_{m1+m2+m3=0} (ℓ ℓ ℓ; m1 m2 m3) q_ℓm1 q_ℓm2 q_ℓm3`, and with
    /// `normalize` divided by `(Σ_m |q_ℓm|²)^{3/2}` (0 for a particle whose
    /// `q_ℓm` all vanish).
    ///
    /// # Errors
    /// [`ComputeError::OutOfRange`] on a planar table: `w_ℓ` is defined
    /// through the 3-D Wigner 3-j symbols.
    pub fn wl(&self, normalize: bool) -> Result<Array1<F>, ComputeError> {
        if self.planar {
            return Err(ComputeError::OutOfRange {
                field: "QlmTable::wl",
                value: format!("planar table of order {}; w_ℓ needs q_ℓm", self.order),
            });
        }
        let l = self.order;
        let l_i32 = l as i32;
        // The triples (m1, m2, m3 = −m1−m2) with their 3-j coefficient, so the
        // per-particle loop is complex products and one real factor.
        let mut triples: Vec<(usize, usize, usize, F)> = Vec::new();
        for m1 in -l_i32..=l_i32 {
            for m2 in -l_i32..=l_i32 {
                let m3 = -m1 - m2;
                if m3.abs() > l_i32 {
                    continue;
                }
                let w = wigner_3j(l, l, l, m1, m2, m3);
                if w == 0.0 {
                    continue;
                }
                triples.push((
                    (m1 + l_i32) as usize,
                    (m2 + l_i32) as usize,
                    (m3 + l_i32) as usize,
                    w,
                ));
            }
        }
        Ok(self
            .values
            .outer_iter()
            .map(|q| {
                // An undefined row is distinct from a finite zero norm.
                if q[0].re.is_nan() {
                    return F::NAN;
                }
                let wl: F = triples
                    .iter()
                    .map(|&(a, b, c, w)| w * (q[a] * q[b] * q[c]).re)
                    .sum();
                if !normalize {
                    return wl;
                }
                let denom = q.iter().map(|v| v.norm_sqr()).sum::<F>().powf(1.5);
                if denom > 0.0 { wl / denom } else { 0.0 }
            })
            .collect())
    }

    /// Per pair of `neighbors`, in table row order, the bond coherence
    /// `Re Σ_m conj(q_ℓm(i)) · q_ℓm(j)`. Dividing it by
    /// `norms[i] · norms[j]` gives the cosine similarity of the two
    /// environments.
    ///
    /// `neighbors` must be a half-shell table over the same particles.
    ///
    /// # Errors
    /// [`ComputeError::BadShape`] for a cross-query table;
    /// [`ComputeError::DimensionMismatch`] when its point count is not the
    /// table's; [`ComputeError::OutOfRange`] for a pair index past it.
    pub fn bond_coherence(&self, neighbors: &Neighbors) -> Result<Array1<F>, ComputeError> {
        let n = require_self_query(neighbors)?;
        if n != self.n_particles() {
            return Err(ComputeError::DimensionMismatch {
                expected: self.n_particles(),
                got: n,
                what: "neighbor-table points vs q_lm table particles",
            });
        }
        neighbors
            .query_point_indices()
            .iter()
            .zip(neighbors.point_indices())
            .enumerate()
            .map(|(k, (&i, &j))| {
                let (i, j) = pair_index(i, j, n, k)?;
                let mut dot = Complex::ZERO;
                for (a, b) in self.values.row(i).iter().zip(self.values.row(j)) {
                    dot += a.conj() * *b;
                }
                Ok(dot.re)
            })
            .collect()
    }

    /// The Lechner–Dellago neighbour average
    /// `q̄(i) = (q(i) + Σ_{j ∈ neigh(i)} q(j)) / (N_i + 1)` over the
    /// outgoing rows of the original table, including zero-weight edges.
    pub(crate) fn neighbor_average(&self, neighbors: &Neighbors) -> Result<QlmTable, ComputeError> {
        let (n, n_ends) = bond_population(neighbors)?;
        if n != self.n_particles() {
            return Err(ComputeError::DimensionMismatch {
                expected: self.n_particles(),
                got: n,
                what: "neighbor-table points vs q_lm table particles",
            });
        }
        let mut acc = self.values.clone();
        let mut count = vec![1_usize; n]; // include self
        for (k, (&i, &j)) in neighbors
            .query_point_indices()
            .iter()
            .zip(neighbors.point_indices())
            .enumerate()
        {
            let (i, j) = pair_index(i, j, n, k)?;
            for (target, source) in [(i, j), (j, i)].into_iter().take(n_ends) {
                acc.row_mut(target)
                    .zip_mut_with(&self.values.row(source), |a, &b| *a += b);
                count[target] += 1;
            }
        }
        for (mut row, &c) in acc.outer_iter_mut().zip(&count) {
            let inv = 1.0 / c as F;
            row.mapv_inplace(|v| v.scale(inv));
        }
        Ok(QlmTable {
            order: self.order,
            planar: self.planar,
            values: acc,
        })
    }
}

#[cfg(test)]
pub(super) fn q6(nl: &Neighbors) -> QlmTable {
    SphericalHarmonic::new(6).average(nl, None).unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compute::fixtures::neighbors_of;
    use crate::core::Cell;
    use molrs::core::{NeighborColumns, NeighborPair, QueryMode, SimBox};

    fn open_box(len: F) -> SimBox {
        SimBox::new(Cell::Lengths([len; 3]), [0.0, 0.0, 0.0], [false; 3]).unwrap()
    }

    /// The centre of a lattice cluster: `centre` plus its nearest-neighbour
    /// shell, searched at `cutoff`.
    fn cluster(shell: &[[F; 3]], cutoff: F) -> Neighbors {
        let c = 10.0;
        let mut positions = vec![[c, c, c]];
        positions.extend(shell.iter().map(|d| [c + d[0], c + d[1], c + d[2]]));
        let nl = neighbors_of(&positions, &open_box(20.0), cutoff);
        // Keep only the centre's bonds: the shell–shell pairs would make the
        // shell particles' environments differ from the lattice's.
        let pairs: Vec<NeighborPair> = nl
            .query_point_indices()
            .iter()
            .zip(nl.point_indices())
            .enumerate()
            .filter(|(_, (i, _))| **i == 0)
            .map(|(k, (&i, &j))| NeighborPair {
                i,
                j,
                dist_sq: nl.dist_sq().unwrap()[k],
                disp: [
                    nl.disp().unwrap()[[k, 0]],
                    nl.disp().unwrap()[[k, 1]],
                    nl.disp().unwrap()[[k, 2]],
                ],
            })
            .collect();
        Neighbors::from_pairs(
            pairs,
            NeighborColumns::FULL,
            QueryMode::SelfQuery {
                n_points: positions.len(),
            },
        )
    }

    /// Domain goldens (Steinhardt, Nelson & Ronchetti 1983, Table I; carried
    /// over from the Steinhardt tests): the 12-neighbour FCC shell has
    /// `q_4 = 0.19094`, `q_6 = 0.57452`; the 8-neighbour BCC shell
    /// `q_4 = 0.50918`, `q_6 = 0.62854`; the 6-neighbour simple-cubic shell
    /// `q_4 = √(7/12)`, `q_6 = 1/(2√2)` (exact, by the addition theorem).
    #[test]
    fn lattice_shells_give_the_tabulated_invariants() {
        let fcc: Vec<[F; 3]> = [
            [1.0, 1.0, 0.0],
            [1.0, -1.0, 0.0],
            [-1.0, 1.0, 0.0],
            [-1.0, -1.0, 0.0],
            [1.0, 0.0, 1.0],
            [1.0, 0.0, -1.0],
            [-1.0, 0.0, 1.0],
            [-1.0, 0.0, -1.0],
            [0.0, 1.0, 1.0],
            [0.0, 1.0, -1.0],
            [0.0, -1.0, 1.0],
            [0.0, -1.0, -1.0],
        ]
        .to_vec();
        let mut bcc = Vec::new();
        for sx in [-1.0, 1.0] {
            for sy in [-1.0, 1.0] {
                for sz in [-1.0, 1.0] {
                    bcc.push([sx, sy, sz]);
                }
            }
        }
        let sc: Vec<[F; 3]> = [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ]
        .to_vec();

        let q = |shell: &[[F; 3]], cutoff: F, l: u32| {
            SphericalHarmonic::new(l)
                .average(&cluster(shell, cutoff), None)
                .unwrap()
                .ql()[0]
        };
        for (got, want, tol) in [
            (q(&fcc, 1.5, 4), 0.19094, 1e-5),
            (q(&fcc, 1.5, 6), 0.57452, 1e-5),
            (q(&bcc, 1.8, 4), 0.50918, 1e-5),
            (q(&bcc, 1.8, 6), 0.62854, 1e-5),
            (q(&sc, 1.2, 4), 0.7637626158259734, 1e-12),
            (q(&sc, 1.2, 6), 0.3535533905932738, 1e-12),
        ] {
            assert!((got - want).abs() < tol, "got {got}, want {want}");
        }
    }

    /// `ψ_k` of a regular `k`-gon is a unit phase; the planar table's
    /// invariant is its modulus.
    #[test]
    fn planar_average_of_a_regular_hexagon_is_unit() {
        let mut positions = vec![[10.0, 10.0, 0.0]];
        for k in 0..6 {
            let t = std::f64::consts::TAU * k as F / 6.0;
            positions.push([10.0 + t.cos(), 10.0 + t.sin(), 0.0]);
        }
        let simbox = SimBox::new(
            Cell::Lengths([20.0, 20.0, 1.0]),
            [0.0, 0.0, 0.0],
            [false; 3],
        )
        .unwrap();
        let nl = neighbors_of(&positions, &simbox, 1.2);
        let table = PlanarHarmonic { k: 6 }.average(&nl, None).unwrap();
        assert!(table.is_planar());
        assert_eq!(table.values().ncols(), 1);
        assert!((table.ql()[0] - 1.0).abs() < 1e-10);
        assert!(matches!(
            table.wl(false),
            Err(ComputeError::OutOfRange { .. })
        ));
    }

    /// Two identical environments are perfectly coherent: the bond
    /// coherence over their norms is 1.
    #[test]
    fn coherence_of_a_particle_with_itself_is_its_squared_norm() {
        let nl = neighbors_of(&[[5.0, 5.0, 5.0], [6.0, 5.0, 5.0]], &open_box(20.0), 1.5);
        let table = q6(&nl);
        let coherence = table.bond_coherence(&nl).unwrap();
        let norms = table.norms();
        assert_eq!(coherence.len(), 1);
        // ℓ even: both ends hold the same q_6m, so the cosine is 1.
        assert!((coherence[0] / (norms[0] * norms[1]) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn coherence_over_another_point_set_is_a_dimension_mismatch() {
        let nl = neighbors_of(&[[5.0, 5.0, 5.0], [6.0, 5.0, 5.0]], &open_box(20.0), 1.5);
        let other = neighbors_of(
            &[[5.0, 5.0, 5.0], [6.0, 5.0, 5.0], [7.0, 5.0, 5.0]],
            &open_box(20.0),
            1.5,
        );
        assert!(matches!(
            q6(&nl).bond_coherence(&other),
            Err(ComputeError::DimensionMismatch { .. })
        ));
    }

    #[test]
    fn full_shell_counts_each_direction_once_and_requires_one_population() {
        use crate::compute::{Compute, Hexatic, HexaticInput, Steinhardt, SteinhardtInput};

        // Centre and six axial neighbours, with both directions stored explicitly.
        let mut pairs = Vec::new();
        for axis in 0..3 {
            for sign in [-1., 1.] {
                let mut disp = [0.; 3];
                disp[axis] = sign;
                let leaf = 1 + pairs.len() as u32 / 2;
                for (i, j, disp) in [(0, leaf, disp), (leaf, 0, disp.map(|v| -v))] {
                    pairs.push(NeighborPair {
                        i,
                        j,
                        disp,
                        dist_sq: 1.,
                    });
                }
            }
        }
        let steinhardt = Steinhardt::new(&[4]).unwrap().with_average(true);
        let hexatic = Hexatic::new(6).unwrap();
        for (n_points, n_query_points) in [(7, 7), (7, 8), (8, 7)] {
            let nl = Neighbors::from_pairs(
                pairs.iter().copied(),
                NeighborColumns::FULL,
                QueryMode::CrossQuery {
                    n_points,
                    n_query_points,
                },
            );
            assert_eq!(nl.n_pairs(), 12);
            assert!(nl.disp().is_some() && nl.dist_sq().is_some());
            let q = steinhardt.compute(SteinhardtInput {
                neighbors: &nl,
                weights: None,
            });
            let h = hexatic.compute(HexaticInput {
                neighbors: &nl,
                weights: None,
            });
            if n_points != n_query_points {
                // Every index fits both populations. Only the counts differ.
                assert!(matches!(q, Err(ComputeError::BadShape { .. })));
                assert!(matches!(h, Err(ComputeError::BadShape { .. })));
                assert!(matches!(
                    SphericalHarmonic::new(4).average(&nl, None),
                    Err(ComputeError::BadShape { .. })
                ));
                continue;
            }

            // P4(0) = 3/8 gives the centre squared norm 7/12. Each leaf
            // averages itself and the centre once: (1 + 3 × 7/12) / 4.
            let q = q.unwrap();
            assert_eq!(q.ql().dim(), (7, 1));
            assert!((q.ql()[[0, 0]].powi(2) - 7. / 12.).abs() < 1e-14);
            for leaf in 1..=6 {
                assert!((q.ql()[[leaf, 0]].powi(2) - 11. / 16.).abs() < 1e-14);
            }
            let psi = h.unwrap().psi;
            assert_eq!(psi.len(), 7);
            assert!(psi[0].norm() < 1e-14);
            for z in &psi[5..] {
                assert!(z.re.is_nan() && z.im.is_nan());
            }
        }
    }

    #[test]
    fn weighted_order_on_orthogonal_bonds() {
        use crate::compute::{Compute, Steinhardt, SteinhardtInput};
        let nl = cluster(&[[1., 0., 0.], [0., 1., 0.]], 1.1);
        let calc = Steinhardt::new(&[4, 6]).unwrap().with_wl(true);
        let input = SteinhardtInput {
            neighbors: &nl,
            weights: Some(ArrayView1::from(&[3., 1.])),
        };
        let raw = calc.compute(input).unwrap();
        let averaged = calc.clone().with_average(true).compute(input).unwrap();
        let normalized = calc.with_wl_normalize(true).compute(input).unwrap();
        for (c, p) in [3. / 8., -5. / 16.].into_iter().enumerate() {
            // Addition theorem with P_l(0) for the two perpendicular directions.
            let q2 = (10. + 6. * p) / 16.;
            assert!((raw.ql()[[0, c]].powi(2) - q2).abs() < 1e-12);
            // The two leaves contribute one pure direction each, giving
            // coefficients (3/4 + 1)/3 and (1/4 + 1)/3 after averaging.
            let avg2 = (49. + 25. + 70. * p) / 144.;
            assert!((averaged.ql()[[0, c]].powi(2) - avg2).abs() < 1e-12);
            let norm2 = q2 * (2 * raw.l[c] + 1) as F / FOUR_PI;
            let w = raw.wl().unwrap()[[0, c]];
            assert!(w.abs() > 1e-6);
            assert!((normalized.wl().unwrap()[[0, c]] - w / norm2.powf(1.5)).abs() < 1e-12);
        }
    }

    #[test]
    fn planar_weights_preserve_phase_parity_and_skip_directionless_bonds() {
        let nl = Neighbors::from_pairs(
            [[1., 0., 0.], [0., 1., 0.], [1., 1., 0.], [0., 0., 0.]]
                .into_iter()
                .enumerate()
                .map(|(k, disp)| NeighborPair {
                    i: 0,
                    j: k as u32 + 1,
                    dist_sq: disp[0] * disp[0] + disp[1] * disp[1],
                    disp,
                }),
            NeighborColumns::FULL,
            QueryMode::SelfQuery { n_points: 6 },
        );
        let weights = [3., 1., 2., 100.];
        let hx = PlanarHarmonic { k: 6 };
        let input = ArrayView1::from(&weights);
        let psi = hx.average(&nl, Some(input)).unwrap();
        // exp(6i theta) is 1, -1 and -i on these directions.
        assert!((psi.values[[0, 0]] - Complex::new(1. / 3., -1. / 3.)).norm() < 1e-12);
        assert_eq!(psi.values[[1, 0]], Complex::ONE);
        let odd = PlanarHarmonic { k: 3 }.average(&nl, Some(input)).unwrap();
        assert_eq!(odd.values[[1, 0]].re, -1.);
        let plain = hx.average(&nl, None).unwrap();
        let unit = hx.average(&nl, Some(ArrayView1::from(&[1.; 4]))).unwrap();

        let scaled = hx
            .average(&nl, Some(ArrayView1::from(&weights.map(|w| w * 8.))))
            .unwrap();
        for table in [&psi, &scaled, &plain, &unit] {
            for i in [4, 5] {
                let z = table.values[[i, 0]];
                assert!(z.re.is_nan() && z.im.is_nan());
            }
        }
        for i in 0..4 {
            assert_eq!(plain.values[[i, 0]], unit.values[[i, 0]]);
            assert_eq!(psi.values[[i, 0]], scaled.values[[i, 0]]);
        }
    }

    #[test]
    fn polar_cosine_uses_the_supplied_distance() {
        let pair = |dist_sq, disp| {
            Neighbors::from_pairs(
                [NeighborPair {
                    i: 0,
                    j: 1,
                    dist_sq,
                    disp,
                }],
                NeighborColumns::FULL,
                QueryMode::SelfQuery { n_points: 2 },
            )
        };
        let basis = SphericalHarmonic::new(1);
        let nl = pair(4., [1., 0., 1.]);
        // Y10 = sqrt(3 / 4π) cos θ. Odd parity reverses its sign.
        let full = basis.average(&nl, None).unwrap();
        let lean = basis
            .average(&nl.repack(NeighborColumns::DISP), None)
            .unwrap();
        let pref = (3. / FOUR_PI).sqrt();
        assert!((full.values[[0, 1]].re - pref / 2.).abs() < 1e-14);
        assert_eq!(full.values[[1, 1]], -full.values[[0, 1]]);
        assert!((lean.values[[0, 1]].re - pref / 2_f64.sqrt()).abs() < 1e-14);
        for invalid in [-1., 0., F::INFINITY, F::NAN] {
            let bad = pair(invalid, [1., 0., 1.]);
            assert!(basis.average(&bad, None).is_err());
        }

        let planar = PlanarHarmonic { k: 6 };
        for columns in [NeighborColumns::FULL, NeighborColumns::DISP] {
            let bad_z = pair(1., [1., 0., F::INFINITY]).repack(columns);
            assert!(matches!(
                basis.average(&bad_z, None),
                Err(ComputeError::NonFinite { index: 2, .. })
            ));
            let psi = planar.average(&bad_z, None).unwrap();
            assert_eq!(psi.values[[0, 0]], Complex::ONE);
            let bad_y = pair(1., [1., F::NAN, 0.]).repack(columns);
            assert!(matches!(
                planar.average(&bad_y, None),
                Err(ComputeError::NonFinite { index: 1, .. })
            ));
        }
    }

    #[test]
    fn opposite_bonds_cancel_without_an_undefined_norm() {
        let nl = cluster(&[[1., 0., 0.], [-1., 0., 0.]], 1.1);
        let table = SphericalHarmonic::new(1).average(&nl, None).unwrap();
        assert!(table.ql()[0] < 1e-14);
        let pair = cluster(&[[1., 0., 0.]], 1.1);
        let table = SphericalHarmonic::new(1)
            .average(&pair, None)
            .unwrap()
            .neighbor_average(&pair)
            .unwrap();
        assert_eq!(table.norms()[0], 0.);
        assert_eq!(table.wl(true).unwrap()[0], 0.);
    }

    #[test]
    fn weights_are_checked_per_pair_and_per_particle() {
        let nl = neighbors_of(
            &[[2., 2., 0.], [3., 2., 0.], [2., 3., 0.]],
            &open_box(10.),
            1.5,
        );
        let hx = PlanarHarmonic { k: 6 };
        let run = |w: &[F]| hx.average(&nl, Some(ArrayView1::from(w)));
        assert!(matches!(
            run(&[1.]),
            Err(ComputeError::DimensionMismatch { .. })
        ));
        for bad in [F::NAN, F::INFINITY] {
            assert!(matches!(
                run(&[1., bad, 1.]),
                Err(ComputeError::NonFinite { index: 1, .. })
            ));
        }
        assert!(matches!(
            run(&[1., -1., 1.]),
            Err(ComputeError::OutOfRange { .. })
        ));
        assert!(matches!(
            run(&[1., 0., 0.]),
            Err(ComputeError::OutOfRange { .. })
        ));
        assert!(run(&[1., 0., 1.]).is_ok());
        let unit = run(&[1.; 3]).unwrap();
        for weight in [F::MAX, F::from_bits(1)] {
            assert_eq!(run(&[weight; 3]).unwrap().values, unit.values);
        }
    }

    /// A pair index past the table's declared point count is an error, not
    /// an out-of-bounds panic.
    #[test]
    fn a_pair_past_the_point_count_is_out_of_range() {
        let nl = Neighbors::from_pairs(
            [NeighborPair {
                i: 0,
                j: 5,
                dist_sq: 1.0,
                disp: [1.0, 0.0, 0.0],
            }],
            NeighborColumns::FULL,
            QueryMode::SelfQuery { n_points: 2 },
        );
        assert!(matches!(
            SphericalHarmonic::new(6).average(&nl, None),
            Err(ComputeError::OutOfRange { .. })
        ));
    }
}
