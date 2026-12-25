//! Cubatic order of complete orientation frames.

mod tensor;

use std::f64::consts::{FRAC_PI_4, FRAC_PI_8};

use molrs::op::{
    F, Mat3, Quat, Vec3, direction, quat_mul, quat_to_matrix, unit_vector_from_uniform,
};
use ndarray::{Array4, ArrayView2};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

use crate::compute::{Compute, ComputeError, require_quaternions};
use tensor::Tensor;

/// Cubatic order of scalar-first quaternions, following
/// [freud's fourth-rank definition](https://github.com/glotzerlab/freud/blob/v3.6.1/freud/order/Cubatic.cc).
///
/// Each frame contributes H = twice the sum of the three axes' fourth
/// tensor powers minus the isotropic part. For G = mean H, fit a frame
/// maximising S(q) = 1 − ‖G − H(q)‖² / ‖H(q)‖² using Frobenius norms.
/// Each seeded chain refines its best sample by plane rotations.
#[derive(Debug, Clone, Copy)]
pub struct Cubatic {
    seed: u64,
    initial_temp: F,
    cooling_rate: F,
    min_temp: F,
    n_steps: usize,
    /// Number of independent SA chains run from different random initial
    /// bases; the best score across chains is returned.
    n_chains: usize,
}

/// The data a [`Cubatic`] analyses.
#[derive(Debug, Clone, Copy)]
pub struct CubaticInput<'a> {
    /// One snapshot's scalar-first quaternions, `N × 4` (any non-zero length).
    pub orientations: ArrayView2<'a, F>,
}

impl Default for Cubatic {
    fn default() -> Self {
        Self::new()
    }
}

impl Cubatic {
    /// Defaults: seed 0, initial temperature 1.0, cooling rate 0.95, stop
    /// below temperature 1e-6, 500 steps, 4 chains.
    pub fn new() -> Self {
        Self {
            seed: 0,
            initial_temp: 1.0,
            cooling_rate: 0.95,
            min_temp: 1e-6,
            n_steps: 500,
            n_chains: 4,
        }
    }

    /// RNG seed for the annealing chains.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Initial annealing temperature (dimensionless, default 1.0).
    ///
    /// # Errors
    /// [`ComputeError::OutOfRange`] unless finite and positive.
    pub fn with_initial_temp(mut self, t: F) -> Result<Self, ComputeError> {
        self.initial_temp = positive("Cubatic::initial_temp", t)?;
        Ok(self)
    }

    /// Multiplicative cooling rate per accepted proposal (default 0.95).
    ///
    /// # Errors
    /// [`ComputeError::OutOfRange`] unless `0 < r < 1`: a rate of 1 never
    /// cools, a rate of 0 freezes after one step.
    pub fn with_cooling_rate(mut self, r: F) -> Result<Self, ComputeError> {
        if !(r > 0.0 && r < 1.0) {
            return Err(ComputeError::OutOfRange {
                field: "Cubatic::cooling_rate",
                value: r.to_string(),
            });
        }
        self.cooling_rate = r;
        Ok(self)
    }

    /// The temperature below which a chain stops early (default 1e-6).
    ///
    /// # Errors
    /// [`ComputeError::OutOfRange`] unless finite and positive.
    pub fn with_min_temp(mut self, t: F) -> Result<Self, ComputeError> {
        self.min_temp = positive("Cubatic::min_temp", t)?;
        Ok(self)
    }

    /// Maximum annealing proposals per chain (default 500).
    ///
    /// # Errors
    /// [`ComputeError::OutOfRange`] for 0.
    pub fn with_n_steps(mut self, n: usize) -> Result<Self, ComputeError> {
        self.n_steps = at_least_one("Cubatic::n_steps", n)?;
        Ok(self)
    }

    /// Independent annealing chains; the best result wins (default 4).
    ///
    /// # Errors
    /// [`ComputeError::OutOfRange`] for 0 (it used to become 1 silently).
    pub fn with_n_chains(mut self, n: usize) -> Result<Self, ComputeError> {
        self.n_chains = at_least_one("Cubatic::n_chains", n)?;
        Ok(self)
    }

    fn fit(&self, score: &impl Fn(Quat) -> F, rng: &mut StdRng) -> (F, Quat) {
        let mut q = rotation(unit_vector_from_uniform(rng.random()), rng.random());
        let mut value = score(q);
        let mut best = (value, q);
        let mut temp = self.initial_temp;
        for _ in 0..self.n_steps {
            if temp <= self.min_temp {
                break;
            }
            let step = rotation(
                unit_vector_from_uniform(rng.random()),
                0.1 * rng.random::<F>(),
            );
            let trial = quat_mul(step, q);
            let next = score(trial);
            if next > value || rng.random::<F>() < ((next - value) / temp).exp() {
                q = trial;
                value = next;
                temp *= self.cooling_rate;
                if value > best.0 {
                    best = (value, q);
                }
            }
        }

        // Right multiplication mixes two columns. Their quartic sum has
        // period π/2, hence only A + B cos(4θ) + C sin(4θ) can remain.
        let (mut value, mut q) = best;
        for _ in 0..32 {
            let before = value;
            for axis in [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]] {
                let turn = |angle| quat_mul(q, rotation(axis, angle));
                let opposite = score(turn(FRAC_PI_4));
                let b = (value - opposite) * 0.5;
                let c = score(turn(FRAC_PI_8)) - (value + opposite) * 0.5;
                let trial = turn(c.atan2(b) * 0.25);
                let next = score(trial);
                if next > value {
                    q = trial;
                    value = next;
                }
            }
            if value - before <= F::EPSILON {
                break;
            }
        }
        (value, q)
    }
}

fn rotation([x, y, z]: Vec3, angle: F) -> Quat {
    let (s, c) = (0.5 * angle).sin_cos();
    [c, s * x, s * y, s * z]
}

impl Compute for Cubatic {
    type Input<'a> = CubaticInput<'a>;
    type Output = CubaticResult;

    /// # Errors
    /// Rejects empty inputs, shapes other than N × 4, zero quaternions
    /// and non-finite components.
    fn compute(&self, input: CubaticInput<'_>) -> Result<CubaticResult, ComputeError> {
        let frames = require_quaternions(input.orientations, "orientations")?;
        if frames.is_empty() {
            return Err(ComputeError::EmptyInput);
        }
        let global = Tensor::mean(&frames);
        let score = global.objective();
        let (_, q) = (0..self.n_chains)
            .map(|chain| {
                let mut rng = StdRng::seed_from_u64(self.seed.wrapping_add(chain as u64));
                self.fit(&score, &mut rng)
            })
            .max_by(|a, b| a.0.total_cmp(&b.0))
            .expect("at least one chain");
        let orientation = direction(q).expect("product of unit rotations");
        Ok(CubaticResult {
            order: score(orientation),
            orientation,
            director_basis: quat_to_matrix(orientation),
            global_tensor: global.expanded(),
            cubatic_tensor: Tensor::mean(&[orientation]).expanded(),
            particle_order: frames.into_iter().map(score).collect(),
        })
    }
}

/// `value` when finite and positive, else [`ComputeError::OutOfRange`].
fn positive(field: &'static str, value: F) -> Result<F, ComputeError> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(ComputeError::OutOfRange {
            field,
            value: value.to_string(),
        })
    }
}

/// `n` when at least 1, else [`ComputeError::OutOfRange`].
fn at_least_one(field: &'static str, n: usize) -> Result<usize, ComputeError> {
    if n == 0 {
        Err(ComputeError::OutOfRange {
            field,
            value: "0".into(),
        })
    } else {
        Ok(n)
    }
}

/// One snapshot's cubatic order parameter.
#[derive(Debug, Clone, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct CubaticResult {
    /// Fitted score S(q).
    pub order: F,
    /// Scalar-first unit quaternion of the fitted frame.
    pub orientation: Quat,
    /// Columns are the fitted axes in the lab frame.
    pub director_basis: Mat3,
    /// Mean fourth-rank tensor G.
    pub global_tensor: Array4<F>,
    /// Fourth-rank tensor H(q) of the fitted frame.
    pub cubatic_tensor: Array4<F>,
    /// S evaluated at each particle's own orientation against G.
    pub particle_order: Vec<F>,
}

crate::compute::spec::compute_spec! {
    Cubatic as "Cubatic";
    params |s| {
        seed: Int = Cubatic::new().seed => s.seed;
        initial_temp: Float = Cubatic::new().initial_temp => s.initial_temp;
        cooling_rate: Float = Cubatic::new().cooling_rate => s.cooling_rate;
        min_temp: Float = Cubatic::new().min_temp => s.min_temp;
        n_steps: Int = Cubatic::new().n_steps => s.n_steps;
        n_chains: Int = Cubatic::new().n_chains => s.n_chains;
    }
    inputs {
        orientations: Quaternions;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;

    const ID: Quat = [1., 0., 0., 0.];

    fn cubatic(q: &[Quat]) -> Result<CubaticResult, ComputeError> {
        let orientations = Array2::from(q.to_vec());
        Cubatic::new().with_seed(7).compute(CubaticInput {
            orientations: orientations.view(),
        })
    }

    #[test]
    fn equivalent_frames_have_unit_order() {
        let r = cubatic(&[
            ID,
            [-1., 0., 0., 0.],
            [0.5; 4],
            [F::MAX, 0., 0., 0.],
            [F::MIN_POSITIVE, 0., 0., 0.],
        ])
        .unwrap();
        assert!((r.order - 1.).abs() < 1e-12);
        assert!(r.order <= 1.);
        assert!(r.particle_order.iter().all(|&s| s <= 1.));
        assert!(r.particle_order.iter().all(|s| (s - 1.).abs() < 1e-12));
        assert!((r.global_tensor[[0, 0, 0, 0]] - 0.8).abs() < 1e-12);
        assert_eq!(r.global_tensor[[0, 0, 1, 1]], -0.4);
    }

    #[test]
    fn fitted_frame_recovers_a_rotated_cube() {
        use molrs::op::{det3, quat_conj};

        let q = [1., 2., 3., 4.];
        let fit = cubatic(&[q, quat_mul(q, [0.5; 4])]).unwrap();
        let relative = quat_to_matrix(quat_mul(quat_conj(q), fit.orientation));
        // The 24 proper cubic rotations are signed permutations with det +1.
        let symmetry = relative.map(|row| row.map(F::round));
        assert_eq!(det3(&symmetry), 1.);
        for (row, expected) in relative.into_iter().zip(symmetry) {
            assert_eq!(expected.map(F::abs).iter().sum::<F>(), 1.);
            for (value, target) in row.into_iter().zip(expected) {
                assert!((value - target).abs() < 1e-7);
            }
        }
    }

    #[test]
    fn twist_about_common_axis() {
        let twist = rotation([0., 0., 1.], 30_f64.to_radians());
        let r = cubatic(&[ID, twist]).unwrap();
        assert!((r.global_tensor[[0, 0, 0, 0]] - 17. / 40.).abs() < 1e-12);
        assert!(
            r.particle_order
                .iter()
                .all(|s| (s - 11. / 16.).abs() < 1e-12)
        );
        assert!((r.order - 43. / 48.).abs() < 1e-12);
        // The fitted axes bisect the twist, so H_xxxx = 4/5 - sin²(30°).
        assert!((r.cubatic_tensor[[0, 0, 0, 0]] - 11. / 20.).abs() < 1e-7);
        assert_eq!(r.orientation, cubatic(&[ID, twist]).unwrap().orientation);

        let q = [0.1, 0.2, 0.3, 0.4];
        let rotated = cubatic(&[q, quat_mul(q, twist)]).unwrap();
        assert!((rotated.order - r.order).abs() < 1e-12);
        for t in [&rotated.global_tensor, &rotated.cubatic_tensor] {
            for ((i, j, k, l), &v) in t.indexed_iter() {
                assert_eq!(v, t[[l, k, i, j]]);
                assert!((0..3).map(|a| t[[a, a, k, l]]).sum::<F>().abs() < 1e-12);
            }
        }
    }

    #[test]
    fn particle_scores_follow_input_rows() {
        let twist = rotation([0., 0., 1.], 30_f64.to_radians());
        let r = cubatic(&[twist, ID, ID]).unwrap();
        // Squared distances from the mean scale as (2/3)² and (1/3)²
        // of the pair distance, whose normalized square is 5/4.
        assert_eq!(r.particle_order.len(), 3);
        for (score, expected) in r.particle_order.iter().zip([4. / 9., 31. / 36., 31. / 36.]) {
            assert!((score - expected).abs() < 1e-12);
        }
    }

    #[test]
    fn invalid_frames_are_refused() {
        assert!(matches!(cubatic(&[]), Err(ComputeError::EmptyInput)));
        assert!(matches!(
            cubatic(&[ID, [0.; 4]]),
            Err(ComputeError::OutOfRange { .. })
        ));
        assert!(matches!(
            cubatic(&[[F::NAN; 4]]),
            Err(ComputeError::NonFinite { .. })
        ));
    }

    /// `with_n_chains(0)` used to become 1 silently; every schedule constant
    /// is validated where it is set.
    #[test]
    fn schedule_out_of_range_is_an_error() {
        let out_of_range =
            |r: Result<Cubatic, ComputeError>| matches!(r, Err(ComputeError::OutOfRange { .. }));
        assert!(out_of_range(Cubatic::new().with_n_chains(0)));
        assert!(out_of_range(Cubatic::new().with_n_steps(0)));
        assert!(out_of_range(Cubatic::new().with_cooling_rate(1.0)));
        assert!(out_of_range(Cubatic::new().with_cooling_rate(0.0)));
        assert!(out_of_range(Cubatic::new().with_initial_temp(0.0)));
        assert!(out_of_range(Cubatic::new().with_initial_temp(F::NAN)));
        assert!(out_of_range(Cubatic::new().with_min_temp(-1.0)));
        assert!(Cubatic::new().with_n_chains(1).is_ok());
    }
}
