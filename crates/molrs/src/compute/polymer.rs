//! Contour correlations of open, ordered polymer backbones.

use std::collections::HashSet;

use molrs::op::vec3::{dot, norm};
use ndarray::{Array1, ArrayView2, ArrayView3};

use super::{Accumulate, Compute, ComputeError, Correlator, CorrelatorInput, LagKernel, Stream};

/// Measure the mean tangent dot product at each bond separation.
///
/// Supply whole chains in contour order. No periodic correction is applied.
/// The first frame fixes the mean bond length used for the distance axis.
///
/// ```
/// use molrs::compute::{Accumulate, PersistenceLength, PersistenceLengthFrame, Stream};
/// use ndarray::array;
/// let mut acc = PersistenceLength.accumulator();
/// acc.push(PersistenceLengthFrame {
///     positions: array![[0.,0.,0.], [1.,0.,0.], [1.,1.,0.]].view(),
///     chains: Some(&[vec![0,1,2]]), bonds: Some(&[[0,1],[1,2]]),
/// })?;
/// assert_eq!(acc.finish()?.correlation, array![1.,0.]);
/// # Ok::<(), molrs::compute::ComputeError>(())
/// ```
#[derive(Clone, Copy, Debug, Default)]
pub struct PersistenceLength;

super::spec::compute_spec! {
    PersistenceLength as "PersistenceLength", Frames;
    params |s| {}
    inputs {
        positions: Positions;
        chains: IndexLists, optional;
        bonds: IndexPairs, optional;
    }
}

/// One snapshot. Supply both topology fields initially, then omit both or repeat them.
pub struct PersistenceLengthFrame<'a> {
    /// Whole-chain coordinates in Å, shape (N, 3).
    pub positions: ArrayView2<'a, f64>,
    /// Disjoint, equally long ordered atom lists with at least three atoms.
    pub chains: Option<&'a [Vec<usize>]>,
    /// Undirected topology, including any side groups.
    pub bonds: Option<&'a [[usize; 2]]>,
}

#[derive(Default, PartialEq)]
struct Backbones {
    n_atoms: usize,
    chains: Vec<Vec<usize>>,
    bonds: HashSet<[usize; 2]>,
}

impl Backbones {
    fn validate(
        n_atoms: usize,
        chains: &[Vec<usize>],
        bonds: &[[usize; 2]],
    ) -> Result<Self, ComputeError> {
        let len = chains.first().ok_or(ComputeError::EmptyInput)?.len();
        let mut selected = vec![false; n_atoms];
        for chain in chains {
            if len < 3 || chain.len() != len {
                return Err(ComputeError::BadShape {
                    expected: "equal chains of at least three atoms".into(),
                    got: chain.len().to_string(),
                });
            }
            for &i in chain {
                if i >= n_atoms || selected[i] {
                    return Err(ComputeError::OutOfRange {
                        field: "unique backbone atom",
                        value: i.to_string(),
                    });
                }
                selected[i] = true;
            }
        }
        // The induced graph must contain all required edges and no others.
        let mut edges = HashSet::with_capacity(bonds.len());
        let mut n_selected = 0;
        for &[i, j] in bonds {
            if i >= n_atoms || j >= n_atoms || i == j {
                return Err(ComputeError::OutOfRange {
                    field: "bond endpoints",
                    value: format!("{i}, {j}"),
                });
            }
            if edges.insert([i.min(j), i.max(j)]) && selected[i] && selected[j] {
                n_selected += 1;
            }
        }
        if n_selected != chains.len() * (len - 1)
            || chains.iter().any(|c| {
                c.windows(2)
                    .any(|w| !edges.contains(&[w[0].min(w[1]), w[0].max(w[1])]))
            })
        {
            return Err(ComputeError::BadShape {
                expected: "open backbone paths in supplied order".into(),
                got: "missing or extra backbone bond".into(),
            });
        }
        Ok(Self {
            n_atoms,
            chains: chains.to_vec(),
            bonds: edges,
        })
    }
}

/// Pool complete frames, retaining one sum for each contour lag.
#[derive(Default)]
pub struct PersistenceLengthAccumulator {
    paths: Backbones,
    spacing: f64,
    sums: Array1<f64>,
    n_samples: u64,
}

impl Stream for PersistenceLength {
    type Accumulator = PersistenceLengthAccumulator;
    fn accumulator(&self) -> Self::Accumulator {
        Self::Accumulator::default()
    }
}

/// Mean bond correlations, independent of the success of the exponential fit.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct PersistenceLengthResult {
    /// Mean unit tangent dot products, starting at lag zero.
    pub correlation: Array1<f64>,
    /// Number of contributing pairs at each lag.
    pub counts: Array1<u64>,
    /// Mean bond length on the first frame (Å).
    pub spacing: f64,
    /// Contour distances in Å.
    pub distances: Array1<f64>,
}

fn direct(tangents: &[f64], b: usize) -> Array1<f64> {
    let mut sums = vec![0.; b];
    for chain in tangents.chunks_exact(3 * b) {
        let (x, yz) = chain.split_at(b);
        let (y, z) = yz.split_at(b);
        for i in 0..b {
            let t = [x[i], y[i], z[i]];
            for j in i..b {
                sums[j - i] += dot(t, [x[j], y[j], z[j]]);
            }
        }
    }
    Array1::from_vec(sums)
}

fn fft(tangents: &[f64], b: usize) -> Result<Array1<f64>, ComputeError> {
    let p = tangents.len() / (3 * b);
    let a = ArrayView3::from_shape((p, 3, b), tangents).expect("complete chains");
    let curve = Correlator::new(LagKernel::Product, b - 1).compute(CorrelatorInput {
        a: a.permuted_axes([2, 0, 1]),
        b: None,
        dt: 1.,
        boxes: None,
    })?;
    // Undo the per-frame mean before pooling with the integer pair counts.
    Ok(Array1::from_shape_fn(b, |k| {
        curve.values[[k, 0]] * ((b - k) * p) as f64
    }))
}

impl Accumulate for PersistenceLengthAccumulator {
    type Item<'a> = PersistenceLengthFrame<'a>;
    type Output = PersistenceLengthResult;

    fn push(&mut self, frame: Self::Item<'_>) -> Result<(), ComputeError> {
        let r = frame.positions;
        if r.ncols() != 3 || (self.n_samples != 0 && r.nrows() != self.paths.n_atoms) {
            return Err(ComputeError::BadShape {
                expected: "fixed (N, 3) positions".into(),
                got: format!("{:?}", r.dim()),
            });
        }
        if let Some(index) = r.iter().position(|x| !x.is_finite()) {
            return Err(ComputeError::NonFinite {
                where_: "positions",
                index,
            });
        }
        let supplied = match (frame.chains, frame.bonds) {
            (Some(c), Some(b)) => Some(Backbones::validate(r.nrows(), c, b)?),
            (None, None) if self.n_samples != 0 => None,
            _ => {
                return Err(ComputeError::BadShape {
                    expected: "chains and bonds together on the first frame and whenever repeated"
                        .into(),
                    got: "incomplete topology".into(),
                });
            }
        };
        let paths = supplied.as_ref().unwrap_or(&self.paths);
        if supplied.is_some() && self.n_samples != 0 && paths != &self.paths {
            return Err(ComputeError::BadShape {
                expected: "fixed chains and bonds".into(),
                got: "changed topology".into(),
            });
        }
        let b = paths.chains[0].len() - 1;
        let p = paths.chains.len();
        let n_samples = self
            .n_samples
            .checked_add(p as u64)
            .filter(|n| n.checked_mul(b as u64).is_some())
            .ok_or_else(|| ComputeError::OutOfRange {
                field: "origin count",
                value: "overflow".into(),
            })?;
        // Keep each component contiguous along the contour for both dot products and FFTs.
        let mut tangents = vec![0.; 3 * b * p];
        let mut length = 0.;
        for (chain, block) in paths.chains.iter().zip(tangents.chunks_exact_mut(3 * b)) {
            let (x, yz) = block.split_at_mut(b);
            let (y, z) = yz.split_at_mut(b);
            for (i, w) in chain.windows(2).enumerate() {
                let d = std::array::from_fn(|j| r[[w[1], j]] - r[[w[0], j]]);
                let l = norm(d);
                let l = if l.is_finite() && l >= f64::MIN_POSITIVE.sqrt() {
                    l
                } else {
                    d[0].hypot(d[1]).hypot(d[2])
                };
                if l == 0. || !l.is_finite() {
                    return Err(ComputeError::OutOfRange {
                        field: "finite nonzero backbone bond length",
                        value: l.to_string(),
                    });
                }
                length += l;
                [x[i], y[i], z[i]] = d.map(|v| v / l);
            }
        }
        let spacing = length / (b * p) as f64;
        if !(spacing * b as f64).is_finite() {
            return Err(ComputeError::NonFinite {
                where_: "contour length",
                index: b,
            });
        }
        let sums = if b < 128 {
            direct(&tangents, b)
        } else {
            fft(&tangents, b)?
        };
        if self.n_samples == 0 {
            self.paths = supplied.expect("first frame has topology");
            self.spacing = spacing;
            self.sums = sums;
        } else {
            self.sums += &sums;
        }
        self.n_samples = n_samples;
        Ok(())
    }

    fn finish(&self) -> Result<Self::Output, ComputeError> {
        if self.n_samples == 0 {
            return Err(ComputeError::EmptyInput);
        }
        let b = self.sums.len();
        let counts = Array1::from_shape_fn(b, |k| self.n_samples * (b - k) as u64);
        Ok(PersistenceLengthResult {
            correlation: &self.sums / &counts.mapv(|n| n as f64),
            counts,
            spacing: self.spacing,
            distances: Array1::from_shape_fn(b, |k| k as f64 * self.spacing),
        })
    }
}

// The forward difference amplifies one ulp in exp by roughly 1/sqrt(eps).
// Use the same range reduction and polynomial as NumPy's high-accuracy
// vector exp (Intel SVML __svml_exp8_ha), even on scalar targets.
fn decay(x: f64) -> f64 {
    use std::f64::consts::{LN_2, LOG2_E, SQRT_2};

    // 2^(i/16) = hi * (1 + lo), with lo retaining the rounding error.
    const POWERS: [(f64, f64); 16] = [
        (1., 0.),
        (1.0442737824274138, 8.189317638195515e-17),
        (1.0905077326652577, -2.7939114859515733e-17),
        (1.1387886347566916, 7.826573258636076e-17),
        (1.189207115002721, 3.3484623336251524e-17),
        (1.241857812073484, 3.750854201303127e-17),
        (1.2968395546510096, 1.9572585293112036e-17),
        (1.3542555469368927, 5.68648095791174e-17),
        (SQRT_2, -6.835808657661922e-17),
        (1.4768261459394993, -2.3591094770850053e-17),
        (1.5422108254079407, 5.1548301170786783e-17),
        (1.6104903319492543, 1.5341410053603723e-17),
        (1.681792830507429, 4.875160526227062e-17),
        (1.7562521603732995, 1.685487290628973e-17),
        (1.8340080864093424, 1.790126907604513e-17),
        (1.9152065613971474, -5.545065618639427e-17),
    ];
    if !(-707.0..=0.).contains(&x) {
        return x.exp();
    }
    // x = k ln(2)/16 + r, 0 <= r < ln(2)/16.
    let k = (x * (16. * LOG2_E)).floor() as i32;
    let t = -(k as f64) / 16.;
    let r = t.mul_add(2.3190468138462996e-17, t.mul_add(LN_2, x));
    let (hi, lo) = POWERS[k.rem_euclid(16) as usize];
    let p = r.mul_add(0.0014193283516881214, 0.008331512908898442);
    let q = r.mul_add(0.0416667205488057, 0.1666666658485894);
    let s = r.mul_add(0.5000000000059126, 0.999999999999984);
    let poly = p.mul_add(r * r, q).mul_add(r * r, s);
    libm::scalbn(hi.mul_add(r.mul_add(poly, lo), hi), k.div_euclid(16))
}

impl PersistenceLengthResult {
    /// Fit exp(−distance / length) by unweighted least squares over every lag.
    /// Returns the length in Å and the fitted values at the sampled distances.
    ///
    /// # Errors
    /// Requires at least two paired distances and correlations. Returns a
    /// domain error if no finite positive decay is resolved.
    pub fn fit(&self) -> Result<(f64, Array1<f64>), ComputeError> {
        const TOL: f64 = 1.49012e-8;
        let n = self.distances.len();
        let m = self.correlation.len();
        if n < 2 || n != m {
            return Err(ComputeError::BadShape {
                expected: "at least two paired distances and correlations".into(),
                got: format!("{n} distances and {m} correlations"),
            });
        }
        let undefined = || ComputeError::OutOfRange {
            field: "persistence length",
            value: "no identifiable finite positive exponential fit".into(),
        };
        let curve = |a: f64| self.distances.mapv(|x| decay(-x / a));
        let residual = |a| curve(a) - &self.correlation;
        let mut a: f64 = 1.;
        let mut r = residual(a);
        let mut cost = r.dot(&r);
        let mut evals = 1;
        let mut scale: f64 = 0.;
        let mut radius = 0.;
        // MINPACK lmdif in one dimension. The damped normal equation
        // (JᵀJ + λ scale²) step = −Jᵀr can be solved by clipping the
        // Gauss–Newton step to the scaled trust radius.
        'outer: while evals < 400 {
            let h = f64::EPSILON.sqrt() * a.abs();
            let j = (residual(a + h) - &r) / h;
            evals += 1;
            let curvature = j.iter().map(|v| v * v).sum::<f64>();
            // At 1 Å both residuals can round to the same value for long bonds.
            // Retry once before initializing the trust radius or Jacobian scale.
            if evals == 2 && curvature == 0. {
                a = self
                    .distances
                    .iter()
                    .copied()
                    .find(|x| *x > 0. && x.is_finite())
                    .ok_or_else(undefined)?;
                r = residual(a);
                cost = r.dot(&r);
                evals += 1;
                continue;
            }
            let norm = curvature.sqrt();
            if curvature == 0. || !curvature.is_finite() {
                return Err(undefined());
            }
            // Project onto the normalized Jacobian before solving R step = −Qᵀr.
            // Forming Jᵀr first changes the rounding of subsequent differences.
            let projection = j.iter().zip(&r).map(|(v, y)| (v / norm) * y).sum::<f64>();
            if projection == 0. {
                break;
            }
            let first = scale == 0.;
            scale = scale.max(norm);
            if first {
                radius = 100. * scale * a;
            }
            let free = -projection / norm;
            loop {
                if evals >= 400 {
                    return Err(undefined());
                }
                let bound = radius / scale;
                let step = if free.abs() <= 1.1 * bound {
                    free
                } else {
                    free.signum() * bound
                };
                let size = scale * step.abs();
                if first {
                    radius = radius.min(size);
                }
                let trial = residual(a + step);
                evals += 1;
                let next = trial.dot(&trial);
                let actual = if next < 100. * cost {
                    1. - next / cost
                } else {
                    -1.
                };
                let slope = step * projection * norm / cost;
                let predicted = -2. * slope - curvature * step * step / cost;
                let ratio = actual / predicted;
                if ratio <= 0.25 {
                    let factor = if next >= 100. * cost || !next.is_finite() {
                        0.1
                    } else if actual < 0. {
                        (0.5 * slope / (slope + 0.5 * actual)).max(0.1)
                    } else {
                        0.5
                    };
                    radius = factor * radius.min(10. * size);
                } else if step == free || ratio >= 0.75 {
                    radius = 2. * size;
                }
                let accepted = ratio >= 1e-4;
                if accepted {
                    a += step;
                    cost = next;
                    r = trial;
                }
                if (actual.abs() <= TOL && predicted <= TOL && ratio <= 2.)
                    || radius <= TOL * scale * a.abs()
                {
                    break 'outer;
                }
                if accepted {
                    continue 'outer;
                }
            }
        }
        // At either boundary (zero or infinite length) there is no finite decay.
        let zero = self.correlation.iter().skip(1).map(|c| c * c).sum::<f64>();
        let flat = self
            .correlation
            .iter()
            .skip(1)
            .map(|c| (1. - c).powi(2))
            .sum::<f64>();
        if evals >= 400
            || !a.is_finite()
            || a <= 0.
            || !cost.is_finite()
            || cost >= (1. - self.correlation[0]).powi(2) + zero.min(flat)
        {
            return Err(undefined());
        }
        Ok((a, curve(a)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{Array2, array};

    #[test]
    fn decay_resolves_each_fractional_power_of_two() {
        for i in 0..=1024 {
            let x = -(i as f64) / 32.;
            assert!((decay(x) - x.exp()).abs() <= f64::EPSILON * x.exp());
        }
    }

    #[test]
    fn fit_requires_at_least_two_paired_samples() {
        for (n, m) in [(2, 3), (2, 1), (1, 2), (1, 1), (0, 0)] {
            let result = PersistenceLengthResult {
                distances: Array1::from_shape_fn(n, |i| i as f64),
                correlation: Array1::from_elem(m, 0.5),
                counts: Array1::ones(m),
                spacing: 1.,
            };
            assert!(matches!(result.fit(), Err(ComputeError::BadShape { .. })));
        }
    }

    #[test]
    fn shallow_decay_follows_the_projected_least_squares_steps() {
        // An ensemble of 75% straight chains and 25% uncorrelated
        // tangents gives 3/4 at each nonzero lag. The zero lag is constant.
        let result = PersistenceLengthResult {
            correlation: array![1., 0.75, 0.75, 0.75],
            distances: array![0., 1., 2., 3.],
            counts: array![128, 96, 64, 32],
            spacing: 1.,
        };
        // All seven steps are unconstrained. Solve the three-row linearized
        // problem by projecting the residual onto the unit tangent.
        let residual = |a: f64| [1., 2., 3.].map(|x| decay(-x / a) - 0.75);
        let mut a = 1.;
        for _ in 0..7 {
            let h = a * f64::EPSILON.sqrt();
            let y = residual(a);
            let z = residual(a + h);
            let [u, v, w] = [0, 1, 2].map(|i| (z[i] - y[i]) / h);
            let n = (u * u + v * v + w * w).sqrt();
            a -= (u / n * y[0] + v / n * y[1] + w / n * y[2]) / n;
        }
        let (length, _) = result.fit().unwrap();
        assert!((length - a).abs() <= 1e-9 * a);
    }

    #[test]
    fn paths_pool_by_lag_and_keep_first_spacing() {
        let mut acc = PersistenceLength.accumulator();
        assert!(acc.finish().is_err());
        let mut r = array![
            [0., 0., 0.],
            [1., 0., 0.],
            [3., 0., 0.],
            [6., 0., 0.],
            [0., 0., 0.]
        ];
        let chains = [vec![3, 2, 1, 0]];
        let bonds = [[0, 1], [2, 1], [2, 3], [1, 4]];
        acc.push(PersistenceLengthFrame {
            positions: r.view(),
            chains: Some(&chains),
            bonds: Some(&bonds),
        })
        .unwrap();
        let straight = acc.finish().unwrap();
        assert_eq!(straight.correlation, array![1., 1., 1.]);
        assert!(straight.fit().is_err());
        r[[2, 0]] = 0.;
        r[[3, 0]] = 1.;
        acc.push(PersistenceLengthFrame {
            positions: r.view(),
            chains: None,
            bonds: None,
        })
        .unwrap();
        let pooled = acc.finish().unwrap();
        assert_eq!(pooled.counts, array![6, 4, 2]);
        assert_eq!(pooled.distances, array![0., 2., 4.]);
        assert_eq!(pooled.correlation, array![1., 0., 1.]);
    }

    #[test]
    fn independent_turns_have_exponential_correlation() {
        // At each step three of four choices keep direction and one flips.
        let mut r = Array2::zeros((320, 3));
        let mut chains = vec![];
        let mut bonds = vec![];
        for i in 0..64 {
            let start = 5 * i;
            let mut t = 1.;
            for j in 0..4 {
                let k = start + j;
                bonds.push([k, k + 1]);
                r[[k + 1, 0]] = r[[k, 0]] + t;
                if (i >> (2 * j)) & 3 == 3 {
                    t = -t;
                }
            }
            chains.push((start..start + 5).collect());
        }
        let result = PersistenceLength
            .accumulator()
            .fold([PersistenceLengthFrame {
                positions: r.view(),
                chains: Some(&chains),
                bonds: Some(&bonds),
            }])
            .unwrap();
        assert_eq!(result.correlation, array![1., 0.5, 0.25, 0.125]);
        let (length, curve) = result.fit().unwrap();
        assert!((length - 1. / std::f64::consts::LN_2).abs() < 1e-10);
        assert!(
            (&curve - &result.correlation)
                .iter()
                .all(|v| v.abs() < 1e-10)
        );
    }

    #[test]
    fn fft_matches_triangle_for_independent_chains() {
        let b = 157;
        let mut v = vec![0.; 3 * 3 * b];
        for (chain, block) in v.chunks_exact_mut(3 * b).enumerate() {
            for i in 0..b {
                (block[i], block[b + i]) = ((chain * b + i) as f64 * 0.12).sin_cos();
            }
        }
        let sums = fft(&v, b).unwrap();
        for (i, x) in direct(&v, b).iter().enumerate() {
            assert!((x - sums[i]).abs() < 1e-11);
        }
    }

    #[test]
    fn fit_includes_the_zero_tail() {
        let positions = array![[0., 0., 0.], [1., 0., 0.], [2., 0., 0.], [2., 1., 0.]];
        let result = PersistenceLength
            .accumulator()
            .fold([PersistenceLengthFrame {
                positions: positions.view(),
                chains: Some(&[vec![0, 1, 2, 3]]),
                bonds: Some(&[[0, 1], [1, 2], [2, 3]]),
            }])
            .unwrap();
        assert_eq!(result.correlation, array![1., 0.5, 0.]);
        // The minimum of (q - 1/2)^2 + q^4 satisfies q + 2q^3 = 1/2.
        let (_, curve) = result.fit().unwrap();
        let q = curve[1];
        assert!((q + 2. * q.powi(3) - 0.5).abs() < 1e-5);
    }

    #[test]
    fn topology_must_induce_the_ordered_paths() {
        let r = Array2::from_shape_fn((6, 3), |(i, _)| i as f64);
        let mut a = PersistenceLength.accumulator();
        let chain = vec![0, 1, 2, 3];
        let edges = vec![[0, 1], [1, 2], [2, 3]];
        for (chains, bonds) in [
            (vec![], edges.clone()),
            (vec![vec![0, 1]], edges.clone()),
            (vec![vec![0, 1, 2], vec![3, 4, 5, 0]], edges.clone()),
            (vec![vec![0, 1, 2], vec![2, 3, 4]], edges.clone()),
            (vec![vec![0, 1, 6]], edges.clone()),
            (vec![vec![0, 2, 1, 3]], edges.clone()),
            (vec![chain.clone()], vec![[0, 1], [2, 3]]),
            (vec![chain.clone()], vec![[0, 1], [1, 2], [1, 3]]),
            (vec![chain.clone()], vec![[0, 1], [1, 2], [2, 3], [3, 0]]),
            (vec![chain], vec![[0, 1], [1, 2], [2, 3], [4, 6]]),
        ] {
            assert!(
                a.push(PersistenceLengthFrame {
                    positions: r.view(),
                    chains: Some(&chains),
                    bonds: Some(&bonds)
                })
                .is_err()
            );
        }
        assert!(a.finish().is_err());
    }

    #[test]
    fn rejected_push_does_not_change_the_curve() {
        let mut a = PersistenceLength.accumulator();
        let r = array![[0., 0., 0.], [1., 0., 0.], [1., 1., 0.]];
        let chains = [vec![0, 1, 2]];
        let bonds = [[0, 1], [1, 2]];
        let frame = PersistenceLengthFrame {
            positions: r.view(),
            chains: Some(&chains),
            bonds: Some(&bonds),
        };
        a.push(frame).unwrap();
        for invalid in [
            Array2::zeros((3, 3)),
            Array2::from_elem((3, 3), f64::NAN),
            Array2::zeros((4, 3)),
            Array2::zeros((3, 2)),
        ] {
            assert!(
                a.push(PersistenceLengthFrame {
                    positions: invalid.view(),
                    chains: None,
                    bonds: None
                })
                .is_err()
            );
        }
        let result = a.finish().unwrap();
        assert_eq!(result.counts, array![2, 1]);
        assert_eq!(result.correlation, array![1., 0.]);
        assert!(result.fit().is_err());
    }
}
