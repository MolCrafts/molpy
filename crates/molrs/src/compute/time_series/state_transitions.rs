//! Lagged transition kinetics and Chapman–Kolmogorov diagnostics.
use crate::compute::{Compute, ComputeError};
use crate::op::F;
use ndarray::{Array1, Array2, ArrayView2};
/// Lagged transition kinetics and Chapman–Kolmogorov diagnostics.
/// Count all origins independently at τ, 2τ and 4τ. CK uses the empirical
/// transition matrix. For the spectrum only, enforce detailed balance by
/// averaging forward and reverse counts. Rates and lifetimes at one sample
/// describe observed jumps; larger lags can hide intervening recrossings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StateTransitions {
    n_states: usize,
    n_groups: usize,
}

/// Borrowed data for [`StateTransitions`].
#[derive(Clone, Copy)]
pub struct StateTransitionsInput<'a> {
    /// Frames × items, integer conformational labels from zero.
    pub states: ndarray::ArrayView2<'a, F>,
    /// Matching environmental labels from zero.
    pub groups: ndarray::ArrayView2<'a, F>,
    /// Positive lag in samples, with four lags available.
    pub lag: usize,
    /// Time per sample.
    pub dt: F,
}

/// Measurements from [`StateTransitions`].
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct StateTransitionsResult {
    /// Joint transition counts, joint index = group · n_states + state.
    pub counts: ndarray::Array2<F>,
    /// Row-normalized joint counts. Unobserved rows are zero.
    pub probabilities: ndarray::Array2<F>,
    /// Joint origin to final conformation, summing over final environments.
    pub conditional: ndarray::Array2<F>,
    /// Probability of a conformational change given the initial group.
    pub jump_probability: ndarray::Array1<F>,
    /// Observed joint exits per unit origin exposure by state.
    pub exit_rate: ndarray::Array1<F>,
    /// Origin exposure per observed exit, zero if no exit was seen.
    pub lifetime: ndarray::Array1<F>,
    /// Observed changes per item per time.
    pub rate: F,
    /// Eigenvalues of the symmetrized count estimate, descending.
    pub eigenvalues: ndarray::Array1<F>,
    /// Positive relaxation times after the stationary mode. Zero flags unresolved modes.
    pub implied: ndarray::Array1<F>,
    /// Relative slowest time change on doubling the lag, one when unresolved.
    pub its_change: F,
    /// Origin-weighted row total variation at twice the lag.
    pub ck2: F,
    /// Origin-weighted row total variation at four times the lag.
    pub ck4: F,
    /// Empirical transition probabilities at twice the lag.
    pub direct2: ndarray::Array2<F>,
    /// Empirical transition probabilities at four times the lag.
    pub direct4: ndarray::Array2<F>,
}

impl StateTransitions {
    /// Configure lagged transition kinetics and Chapman–Kolmogorov diagnostics.
    pub fn new(n_states: usize, n_groups: usize) -> Result<Self, ComputeError> {
        if n_states < 2
            || n_groups == 0
            || n_states
                .checked_mul(n_groups)
                .and_then(|n| n.checked_mul(n))
                .is_none()
        {
            return Err(ComputeError::OutOfRange {
                field: "state dimensions",
                value: format!("{n_states}, {n_groups}"),
            });
        }

        Ok(Self { n_states, n_groups })
    }
}

impl StateTransitions {
    /// Split each group by time since the last change of residence class.
    /// The first observation has age zero. Discard the first largest-cut
    /// frames if the history before the first frame is unknown. The output
    /// group index is original + n_groups × number of reached thresholds.
    pub fn residence_groups(
        &self,
        groups: ArrayView2<'_, F>,
        classes: &[usize],
        thresholds: &[usize],
    ) -> Result<Array2<F>, ComputeError> {
        if groups.is_empty()
            || classes.len() != self.n_groups
            || thresholds.is_empty()
            || thresholds[0] == 0
            || thresholds.windows(2).any(|p| p[0] >= p[1])
            || self.n_groups.checked_mul(thresholds.len() + 1).is_none()
        {
            return Err(ComputeError::BadShape{expected:"nonempty labels, one class per group and strictly increasing positive age thresholds".into(),got:format!("{:?}, {} classes, {thresholds:?}",groups.dim(),classes.len())});
        }
        let mut last = vec![None; groups.ncols()];
        let mut age = vec![0usize; groups.ncols()];
        let mut out = Array2::zeros(groups.dim());
        for ((i, j), &g) in groups.indexed_iter() {
            if g.fract() != 0. || g < 0. || g >= self.n_groups as F {
                return Err(ComputeError::OutOfRange {
                    field: "group index",
                    value: g.to_string(),
                });
            }
            let class = Some(classes[g as usize]);
            age[j] = if class == last[j] { age[j] + 1 } else { 0 };
            last[j] = class;
            out[[i, j]] =
                g + (self.n_groups * thresholds.partition_point(|&cut| cut <= age[j])) as F;
        }
        Ok(out)
    }

    fn relaxation(counts: &Array2<F>, span: F) -> (Array1<F>, Array1<F>) {
        let sym = counts + &counts.t();
        let pop = sym.sum_axis(ndarray::Axis(1));
        let matrix = Array2::from_shape_fn(sym.dim(), |(i, j)| {
            let w = (pop[i] * pop[j]).sqrt();
            if w > 0. { sym[[i, j]] / w } else { 0. }
        });
        let (values, _) =
            crate::op::linalg::eigh_sym(matrix.as_slice().expect("standard layout"), pop.len());
        let times = Array1::from_iter(values.iter().skip(1).map(|&v| {
            if v > 0. && v < 1. - 1e-12 {
                -span / v.ln()
            } else {
                0.
            }
        }));
        (Array1::from(values), times)
    }
}
impl StateTransitionsResult {
    /// Observed origin exposures in joint state order at the requested lag.
    pub fn origin_counts(&self) -> Array1<F> {
        self.counts.sum_axis(ndarray::Axis(1))
    }

    /// Pool transition counts before normalizing rows. Empty rows stay zero.
    pub fn pooled(counts: ArrayView2<'_, F>) -> Result<Array2<F>, ComputeError> {
        if counts.nrows() != counts.ncols()
            || counts.is_empty()
            || counts.iter().any(|&v| !v.is_finite() || v < 0.)
        {
            return Err(ComputeError::BadShape {
                expected: "square nonnegative finite counts".into(),
                got: format!("{:?}", counts.dim()),
            });
        }
        Ok(Self::normalize_rows(counts))
    }
    fn normalize_rows(counts: ArrayView2<'_, F>) -> Array2<F> {
        let mut p = counts.to_owned();
        for mut row in p.rows_mut() {
            let w = row.sum();
            if w > 0. {
                row /= w;
            }
        }
        p
    }

    fn weighted_tv(
        counts: ArrayView2<'_, F>,
        observed: ArrayView2<'_, F>,
        reference: ArrayView2<'_, F>,
    ) -> F {
        let mut sum = 0.;
        for (i, row) in counts.rows().into_iter().enumerate() {
            sum += row.sum()
                * observed
                    .row(i)
                    .iter()
                    .zip(reference.row(i))
                    .map(|(x, y)| (x - y).abs())
                    .sum::<F>();
        }
        sum / (2. * counts.sum())
    }

    /// Compare to a fixed reference, weighting row TV by the observed origins.
    /// A zero reference row is allowed only for a state absent in this sample.
    pub fn distance(&self, reference: ArrayView2<'_, F>) -> Result<F, ComputeError> {
        if reference.dim() != self.counts.dim() {
            return Err(ComputeError::BadShape {
                expected: format!("{:?}", self.counts.dim()),
                got: format!("{:?}", reference.dim()),
            });
        }
        for (i, row) in reference.rows().into_iter().enumerate() {
            if row.iter().any(|&v| !v.is_finite() || v < 0.)
                || (self.counts.row(i).sum() > 0. && (row.sum() - 1.).abs() > 1e-8)
            {
                return Err(ComputeError::OutOfRange {
                    field: "reference probability row",
                    value: i.to_string(),
                });
            }
        }
        Ok(Self::weighted_tv(
            self.counts.view(),
            self.probabilities.view(),
            reference,
        ))
    }
}
impl Compute for StateTransitions {
    type Input<'a> = StateTransitionsInput<'a>;
    type Output = StateTransitionsResult;
    fn compute(&self, input: StateTransitionsInput<'_>) -> Result<Self::Output, ComputeError> {
        let StateTransitionsInput {
            states,
            groups,
            lag,
            dt,
        } = input;
        let Self { n_states, n_groups } = *self;

        let (t, n) = states.dim();
        if t < 5
            || n == 0
            || groups.dim() != (t, n)
            || lag == 0
            || lag > (t - 1) / 4
            || !(dt > 0. && dt.is_finite())
        {
            return Err(ComputeError::BadShape {
                expected: "matching series with positive dt and at least four lags".into(),
                got: format!("{t} × {n}, lag {lag}, dt {dt}"),
            });
        }
        let size = n_states * n_groups;
        let mut joint = Array2::zeros((t, n));
        for (idx, &s) in states.indexed_iter() {
            let g = groups[idx];
            if s.fract() != 0.
                || g.fract() != 0.
                || s < 0.
                || g < 0.
                || s >= n_states as F
                || g >= n_groups as F
            {
                return Err(ComputeError::OutOfRange {
                    field: "discrete labels",
                    value: format!("{s}, {g}"),
                });
            }
            joint[idx] = g as usize * n_states + s as usize;
        }
        let estimate = |step: usize| {
            let mut counts = Array2::<F>::zeros((size, size));
            for i in 0..t - step {
                for j in 0..n {
                    counts[[joint[[i, j]], joint[[i + step, j]]]] += 1.;
                }
            }
            let p = StateTransitionsResult::normalize_rows(counts.view());
            (counts, p)
        };
        let (counts, probabilities) = estimate(lag);
        let (twice, direct2) = estimate(2 * lag);
        let (four, direct4) = estimate(4 * lag);
        let square = probabilities.dot(&probabilities);
        let ck2 = StateTransitionsResult::weighted_tv(twice.view(), direct2.view(), square.view());
        let ck4 = StateTransitionsResult::weighted_tv(
            four.view(),
            direct4.view(),
            square.dot(&square).view(),
        );
        let mut conditional = Array2::zeros((size, n_states));
        let mut jump_probability = Array1::<F>::zeros(n_groups);
        let mut population = Array1::<F>::zeros(n_groups);
        let mut exit_rate = Array1::zeros(size);
        let mut lifetime = Array1::zeros(size);
        let span = dt * lag as F;
        for (i, row) in counts.rows().into_iter().enumerate() {
            let exposure = row.sum();
            let exits = exposure - row[i];
            if exits > 0. {
                exit_rate[i] = exits / (exposure * span);
                lifetime[i] = 1. / exit_rate[i];
            }
            population[i / n_states] += exposure;
            for j in 0..size {
                conditional[[i, j % n_states]] += probabilities[[i, j]];
                if i % n_states != j % n_states {
                    jump_probability[i / n_states] += row[j];
                }
            }
        }
        let rate = jump_probability.sum() / (population.sum() * span);
        for (p, &w) in jump_probability.iter_mut().zip(&population) {
            if w > 0. {
                *p /= w;
            }
        }
        let (eigenvalues, implied) = Self::relaxation(&counts, span);
        let (_, next) = Self::relaxation(&twice, 2. * span);
        let its_change = if implied[0] > 0. && next[0] > 0. {
            (next[0] / implied[0] - 1.).abs()
        } else {
            1.
        };
        Ok(StateTransitionsResult {
            counts,
            probabilities,
            conditional,
            jump_probability,
            exit_rate,
            lifetime,
            rate,
            eigenvalues,
            implied,
            its_change,
            ck2,
            ck4,
            direct2,
            direct4,
        })
    }
}

crate::compute::spec::compute_spec! {
    StateTransitions as "StateTransitions";
    params |s| {n_states: Int; n_groups: Int; }
    inputs {states: Series; groups: Series; lag: Count; dt: Scalar; }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn residence_age_follows_each_item_and_resets_only_on_class_change() {
        let g = array![[0., 1.], [0., 2.], [1., 2.], [2., 0.]];
        let model = StateTransitions::new(3, 3).unwrap();
        let split = model
            .residence_groups(g.view(), &[0, 1, 1], &[1, 2])
            .unwrap();
        assert_eq!(split, array![[0., 1.], [3., 5.], [1., 8.], [5., 0.]]);
        assert!(
            model
                .residence_groups(g.view(), &[0, 1, 1], &[1, 1])
                .is_err()
        );
    }
    #[test]
    fn periodic_chain_has_exact_ck_but_no_slow_positive_mode() {
        let s = array![[0.], [1.], [0.], [1.], [0.], [1.], [0.], [1.]];
        let g = Array2::zeros(s.dim());
        let r = StateTransitions::new(2, 1)
            .unwrap()
            .compute(StateTransitionsInput {
                states: s.view(),
                groups: g.view(),
                lag: 1,
                dt: 0.5,
            })
            .unwrap();
        assert_eq!(r.origin_counts(), array![4., 3.]);
        assert_eq!(r.rate, 2.);
        assert_eq!(r.lifetime, array![0.5, 0.5]);
        assert_eq!(r.ck2 + r.ck4, 0.);
        assert_eq!(r.implied[0], 0.);
        assert_eq!(r.distance(r.probabilities.view()).unwrap(), 0.);
        assert_eq!(r.distance(r.direct2.view()).unwrap(), 1.);
    }
    #[test]
    fn reversible_mode_has_known_timescale() {
        let (_, times) = StateTransitions::relaxation(&array![[3., 1.], [1., 3.]], 2.);
        assert!((times[0] - 2. / 2_f64.ln()).abs() < 1e-12);
    }
}
