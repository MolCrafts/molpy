//! Closed-form Debye static structure factor.

use crate::core::{Mic, SimBox};
use crate::op::F;
use crate::op::vec3::norm;
use ndarray::{Array1, ArrayView2};

use crate::compute::{Compute, ComputeError};

/// Debye structure-factor calculator.
///
/// Uses the 3D pair sum of `freud.diffraction.StaticStructureFactorDebye`
/// ([source](https://github.com/glotzerlab/freud/blob/v3.6.1/freud/diffraction/StaticStructureFactorDebye.cc)).
///
/// The spherically-averaged Debye scattering equation reads
///
/// ```text
///   S(k) = (1/N) Σ_{i, j} sin(k r_ij) / (k r_ij)
/// ```
///
/// where the sum runs over **all ordered pairs** including `i = j`
/// (each self pair contributes one). Each unordered pair is visited once
/// and contributes twice. The cost is O(N² n_k), with no distance cutoff.
///
/// Supply magnitudes in Å⁻¹. Without a box, distances are Cartesian.
/// With a box, the minimum image is taken along its periodic axes.
/// The sum requires N > 0 and gives S(0) = N exactly. Coincident pairs
/// contribute unity even at zero [tolerance](Self::with_sinc_tolerance).
///
/// For many snapshots, wrap in [`Batch`](crate::compute::Batch).
#[derive(Debug, Clone, PartialEq)]
pub struct StaticStructureFactorDebye {
    k_values: Array1<F>,
    sinc_tolerance: F,
}

/// The data a [`StaticStructureFactorDebye`] analyses.
#[derive(Debug, Clone, Copy)]
pub struct StaticStructureFactorDebyeInput<'a> {
    /// Positions, `N × 3`, Å.
    pub positions: ArrayView2<'a, F>,
    /// Optional box for minimum-image distances.
    pub simbox: Option<&'a SimBox>,
}

impl StaticStructureFactorDebye {
    /// Construct from an explicit array of k magnitudes (Å⁻¹). Must be
    /// non-empty.
    pub fn new(k_values: &[F]) -> Result<Self, ComputeError> {
        if k_values.is_empty() {
            return Err(ComputeError::OutOfRange {
                field: "StaticStructureFactorDebye::k_values",
                value: "empty".into(),
            });
        }
        Ok(Self {
            k_values: Array1::from_vec(k_values.to_vec()),
            sinc_tolerance: Self::DEFAULT_SINC_TOLERANCE,
        })
    }

    /// The `|kr|` below which `sin(kr)/(kr)` is taken as 1.
    pub const DEFAULT_SINC_TOLERANCE: F = 1e-9;

    /// Take `sin(kr)/(kr)` as its limit 1 below `|kr| = tolerance`.
    ///
    /// # Errors
    /// [`ComputeError::OutOfRange`] for a negative or non-finite tolerance.
    pub fn with_sinc_tolerance(mut self, tolerance: F) -> Result<Self, ComputeError> {
        if !(tolerance.is_finite() && tolerance >= 0.0) {
            return Err(ComputeError::OutOfRange {
                field: "StaticStructureFactorDebye::sinc_tolerance",
                value: tolerance.to_string(),
            });
        }
        self.sinc_tolerance = tolerance;
        Ok(self)
    }

    /// Convenience: build a linearly-spaced k grid `[k_min, k_max]` with
    /// `n` points (inclusive of both endpoints).
    pub fn linspace(k_min: F, k_max: F, n: usize) -> Result<Self, ComputeError> {
        if n == 0 {
            return Err(ComputeError::OutOfRange {
                field: "StaticStructureFactorDebye::linspace::n",
                value: "0".into(),
            });
        }
        if k_max < k_min {
            return Err(ComputeError::OutOfRange {
                field: "StaticStructureFactorDebye::linspace::k_max",
                value: format!("k_max={k_max} < k_min={k_min}"),
            });
        }
        let step = if n == 1 {
            0.0
        } else {
            (k_max - k_min) / (n - 1) as F
        };
        let v: Vec<F> = (0..n).map(|i| k_min + i as F * step).collect();
        Self::new(&v)
    }

    pub fn k_values(&self) -> &Array1<F> {
        &self.k_values
    }
}

enum DebyeImage<'a> {
    Diagonal { lengths: [F; 3], inverse: [F; 3] },
    General(&'a Mic),
}

impl DebyeImage<'_> {
    fn apply(&self, dr: [F; 3]) -> [F; 3] {
        match self {
            // For a diagonal cell each axis independently minimizes distance.
            Self::Diagonal { lengths, inverse } => {
                std::array::from_fn(|i| dr[i] - (dr[i] * inverse[i]).round() * lengths[i])
            }
            Self::General(mic) => mic.apply(dr),
        }
    }
}

impl Compute for StaticStructureFactorDebye {
    type Input<'a> = StaticStructureFactorDebyeInput<'a>;
    type Output = StaticStructureFactorDebyeResult;

    /// # Errors
    /// [`ComputeError::BadShape`] for positions without 3 columns and
    /// [`ComputeError::EmptyInput`] for zero particles.
    fn compute(
        &self,
        input: StaticStructureFactorDebyeInput<'_>,
    ) -> Result<StaticStructureFactorDebyeResult, ComputeError> {
        let positions = input.positions;
        super::validate_scatterers(positions)?;
        let n = positions.nrows();
        let n_k = self.k_values.len();
        // The diagonal contributes N. For a zero-only grid the normalized
        // result is already N, regardless of the pair distances.
        let mut sk = Array1::from_elem(n_k, n as F);
        if self.k_values.iter().any(|&k| k != 0.0) {
            let general;
            let mic = match input.simbox.filter(|b| !b.is_free()) {
                None => None,
                Some(b) => match b.matrix() {
                    // BoxKind allows small tilts. Only an exactly diagonal cell
                    // permits independent rounding, with zero inverse on free axes.
                    [[x, 0.0, 0.0], [0.0, y, 0.0], [0.0, 0.0, z]] => {
                        let lengths = [x, y, z];
                        let pbc = b.pbc();
                        let inverse =
                            std::array::from_fn(|i| if pbc[i] { 1.0 / lengths[i] } else { 0.0 });
                        Some(DebyeImage::Diagonal { lengths, inverse })
                    }
                    _ => {
                        general = b.mic();
                        Some(DebyeImage::General(&general))
                    }
                },
            };
            // Each unordered pair contributes twice. Thread-local sums
            // avoid locking, though reduction order can affect rounding.
            let inv_n = 1.0 / n as F;
            #[cfg(feature = "rayon")]
            {
                use rayon::prelude::*;
                let off = (0..n)
                    .into_par_iter()
                    .fold(
                        || Array1::<F>::zeros(n_k),
                        |mut acc, i| {
                            self.accumulate_row(&mut acc, positions, i, mic.as_ref());
                            acc
                        },
                    )
                    .reduce(
                        || Array1::<F>::zeros(n_k),
                        |mut a, b| {
                            a += &b;
                            a
                        },
                    );
                sk += &off;
            }
            #[cfg(not(feature = "rayon"))]
            for i in 0..n {
                self.accumulate_row(&mut sk, positions, i, mic.as_ref());
            }

            // Normalise by N: S(k) = (1/N) Σ_{i, j} sin(k r_ij) / (k r_ij)
            for (v, &k) in sk.iter_mut().zip(&self.k_values) {
                *v = if k == 0.0 { n as F } else { *v * inv_n };
            }
        }

        Ok(StaticStructureFactorDebyeResult {
            k_values: self.k_values.clone(),
            sk,
            n_particles: n,
        })
    }
}

impl StaticStructureFactorDebye {
    /// Accumulate particle `i`'s off-diagonal Debye contributions (all pairs
    /// `j > i`) into `acc`, one term per k value. Shared verbatim by the
    /// serial and rayon-parallel paths so the pair math lives in exactly one
    /// place.
    fn accumulate_row(
        &self,
        acc: &mut Array1<F>,
        positions: ArrayView2<'_, F>,
        i: usize,
        mic: Option<&DebyeImage<'_>>,
    ) {
        let n = positions.nrows();
        for j in (i + 1)..n {
            let dr = std::array::from_fn(|axis| positions[[i, axis]] - positions[[j, axis]]);
            let r = norm(mic.map_or(dr, |m| m.apply(dr)));
            for (v, &k) in acc.iter_mut().zip(&self.k_values) {
                let kr = k * r;
                let term = if kr == 0.0 || kr.abs() < self.sinc_tolerance {
                    1.0
                } else {
                    kr.sin() / kr
                };
                *v += 2.0 * term;
            }
        }
    }
}

/// One snapshot's Debye structure factor.
#[derive(Debug, Clone, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct StaticStructureFactorDebyeResult {
    /// k values (Å⁻¹), copied from input.
    pub k_values: Array1<F>,
    /// `S(k)` at each k.
    pub sk: Array1<F>,
    /// Particle count used in the normalisation.
    pub n_particles: usize,
}

crate::compute::spec::compute_spec! {
    StaticStructureFactorDebye as "StaticStructureFactorDebye";
    params |s| {
        k_values: FloatList;
        sinc_tolerance: Float
            = StaticStructureFactorDebye::DEFAULT_SINC_TOLERANCE
            => s.sinc_tolerance;
    }
    inputs {
        positions: Positions;
        simbox: SimBox, optional;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;

    fn frame_with(positions: &[[F; 3]]) -> Array2<F> {
        Array2::from_shape_fn((positions.len(), 3), |(i, c)| positions[i][c])
    }

    fn sk(
        s: &StaticStructureFactorDebye,
        positions: &Array2<F>,
    ) -> StaticStructureFactorDebyeResult {
        s.compute(StaticStructureFactorDebyeInput {
            positions: positions.view(),
            simbox: None,
        })
        .unwrap()
    }

    const TOL: F = 1e-10;

    #[test]
    fn s_at_k_zero_equals_n() {
        let positions = [[0.0_f64, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]];
        let frame = frame_with(&positions);
        let s = StaticStructureFactorDebye::new(&[0.0]).unwrap();
        let r = sk(&s, &frame);
        // S(0) = (1/N) · N² = N
        assert!((r.sk[0] - 3.0).abs() < TOL);
        assert_eq!(r.n_particles, 3);
    }

    #[test]
    fn s_large_k_approaches_one() {
        // For random-ish positions and large k, the oscillating sin(k r)/(k r)
        // off-diagonal terms average to ≈ 0 → S(k) → 1.
        use rand::RngExt;
        use rand::SeedableRng;
        use rand::rngs::StdRng;
        let mut rng = StdRng::seed_from_u64(7);
        let n = 30;
        let positions: Vec<[F; 3]> = (0..n)
            .map(|_| {
                [
                    rng.random::<F>() * 10.0,
                    rng.random::<F>() * 10.0,
                    rng.random::<F>() * 10.0,
                ]
            })
            .collect();
        let frame = frame_with(&positions);
        let s = StaticStructureFactorDebye::linspace(50.0, 60.0, 11).unwrap();
        let r = sk(&s, &frame);
        let mean: F = r.sk.iter().copied().sum::<F>() / r.sk.len() as F;
        assert!(
            (mean - 1.0).abs() < 0.2,
            "S(k → ∞) should average to ≈ 1; got {mean}"
        );
    }

    #[test]
    fn two_particle_analytic() {
        // For two particles at distance d: S(k) = 1 + sin(k d) / (k d).
        // (Factor 1 from each diagonal; factor 2·sin/(kd)/2 = sin/(kd) from
        // the single unordered pair after dividing by N = 2.)
        let d: F = 1.5;
        let frame = frame_with(&[[0.0, 0.0, 0.0], [d, 0.0, 0.0]]);
        let k_vals = [0.5_f64, 1.0, 2.0, 5.0];
        let s = StaticStructureFactorDebye::new(&k_vals).unwrap();
        let r = sk(&s, &frame);
        for (i, &k) in k_vals.iter().enumerate() {
            let expected = 1.0 + (k * d).sin() / (k * d);
            assert!(
                (r.sk[i] - expected).abs() < 1e-12,
                "k={k}: got {}, expected {expected}",
                r.sk[i]
            );
        }
    }

    #[test]
    fn coincident_particles_at_zero_tolerance() {
        // Two coincident particles: every off-diagonal term contributes
        // sinc(0) = 1. S(k) = (1/2)(2 + 2·1) = 2 for any k.
        let frame = frame_with(&[[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]);
        let s = StaticStructureFactorDebye::new(&[1.0, 5.0, 10.0])
            .unwrap()
            .with_sinc_tolerance(0.0)
            .unwrap();
        let r = sk(&s, &frame);
        for &v in r.sk.iter() {
            assert!((v - 2.0).abs() < TOL);
        }
    }

    #[test]
    fn empty_frame_is_undefined() {
        let frame = frame_with(&[]);
        let s = StaticStructureFactorDebye::new(&[0.0]).unwrap();
        assert!(matches!(
            s.compute(StaticStructureFactorDebyeInput {
                positions: frame.view(),
                simbox: None,
            }),
            Err(ComputeError::EmptyInput)
        ));
    }

    #[test]
    fn zero_tolerance_preserves_repeated_origins() {
        let s = StaticStructureFactorDebye::new(&[0.0, 1.0, 0.0])
            .unwrap()
            .with_sinc_tolerance(0.0)
            .unwrap();
        assert_eq!(sk(&s, &frame_with(&[[0.0; 3]])).sk.to_vec(), [1.0; 3]);
        let pair = frame_with(&[[-3.5, 0.0, 0.0], [3.5, 0.0, 0.0]]);
        let result = sk(&s, &pair);
        assert_eq!(result.sk[0], 2.0);
        assert_eq!(result.sk[2], 2.0);
        assert!((result.sk[1] - (1.0 + 7.0_f64.sin() / 7.0)).abs() < TOL);
    }

    #[test]
    fn only_periodic_axes_wrap() {
        let frame = frame_with(&[[0.0; 3], [7.0, 7.0, 0.0]]);
        let cell = crate::core::Cell::Lengths([8.0; 3]);
        let simbox = SimBox::new(cell, [0.0; 3], [true, false, false]).unwrap();
        let s = StaticStructureFactorDebye::new(&[1.0]).unwrap();
        let result = s
            .compute(StaticStructureFactorDebyeInput {
                positions: frame.view(),
                simbox: Some(&simbox),
            })
            .unwrap();
        let r = 50.0_f64.sqrt();
        assert!((result.sk[0] - (1.0 + r.sin() / r)).abs() < TOL);
    }

    #[test]
    fn periodic_distance_across_multiple_cells_includes_tilt() {
        let s = StaticStructureFactorDebye::new(&[1.0]).unwrap();
        for tilt in [0.0, 2.0] {
            let cell =
                crate::core::Cell::Matrix([[8.0, tilt, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 4.0]]);
            let simbox = SimBox::new(cell, [0.0; 3], [true; 3]).unwrap();
            // Two translations along b and one backwards along c leave a unit offset.
            let frame = frame_with(&[[0.0; 3], [2.0 * tilt + 1.0, 12.0, -4.0]]);
            let result = s
                .compute(StaticStructureFactorDebyeInput {
                    positions: frame.view(),
                    simbox: Some(&simbox),
                })
                .unwrap();
            assert!((result.sk[0] - (1.0 + 1.0_f64.sin())).abs() < TOL);
        }
    }

    #[test]
    fn invalid_k_array_errors() {
        assert!(StaticStructureFactorDebye::new(&[]).is_err());
        assert!(StaticStructureFactorDebye::linspace(2.0, 1.0, 10).is_err());
        assert!(StaticStructureFactorDebye::linspace(0.0, 1.0, 0).is_err());
    }

    #[test]
    fn linspace_n_one_returns_single_k() {
        let s = StaticStructureFactorDebye::linspace(2.5, 7.0, 1).unwrap();
        assert_eq!(s.k_values().len(), 1);
        assert_eq!(s.k_values()[0], 2.5);
    }

    #[test]
    fn batch_returns_one_result_per_snapshot() {
        let f1 = frame_with(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]);
        let f2 = frame_with(&[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]]);
        let s = StaticStructureFactorDebye::new(&[1.0]).unwrap();
        let r = crate::compute::Batch(s)
            .compute(vec![
                StaticStructureFactorDebyeInput {
                    positions: f1.view(),
                    simbox: None,
                },
                StaticStructureFactorDebyeInput {
                    positions: f2.view(),
                    simbox: None,
                },
            ])
            .unwrap();
        assert_eq!(r.len(), 2);
        // Different distances → different S(k) values.
        assert!((r[0].sk[0] - r[1].sk[0]).abs() > 1e-3);
    }

    /// The `1e-9` small-`kr` cut is configuration; a larger one takes the
    /// limit for a pair whose `kr` falls below it.
    #[test]
    fn sinc_tolerance_is_configurable() {
        let frame = frame_with(&[[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]]);
        let s = StaticStructureFactorDebye::new(&[1.0]).unwrap();
        assert_eq!(s.clone().with_sinc_tolerance(1e-9).unwrap(), s);
        let exact = sk(&s, &frame);
        let cut = sk(&s.clone().with_sinc_tolerance(0.5).unwrap(), &frame);
        assert!((exact.sk[0] - (1.0 + 0.1_f64.sin() / 0.1)).abs() < 1e-12);
        assert_eq!(cut.sk[0], 2.0);
        assert!(matches!(
            s.with_sinc_tolerance(-1.0),
            Err(ComputeError::OutOfRange { .. })
        ));
    }
}
