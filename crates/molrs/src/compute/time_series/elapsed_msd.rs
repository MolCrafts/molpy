//! All-origin displacement curves for irregularly sampled trajectories.

use std::collections::HashMap;

use molrs::core::SimBox;
use molrs::op::F;
use ndarray::{Array1, Array2, ArrayView2};

use super::LagKernel;
use super::correlator::linear_term;
use super::guards::{first_wrapped_item, require_finite};
use crate::compute::{Accumulate, ComputeError, Stream};

/// Group all pairs by their exact floating-point time difference.
/// For T frames of N particles with D components and K distinct lags this
/// takes O(T²ND) work plus O(K log K) sorting and O(TND + KN) memory.
///
/// ```
/// use molrs::compute::{Accumulate, ElapsedMsd, ElapsedMsdFrame, Stream};
/// use ndarray::array;
/// let mut acc = ElapsedMsd.accumulator();
/// for time in [1., 2., 4.] {
///     acc.push(ElapsedMsdFrame { time, a: array![[time]].view(), simbox: None })?;
/// }
/// assert_eq!(acc.finish()?.mean.to_vec(), [0., 1., 4., 9.]);
/// # Ok::<(), molrs::compute::ComputeError>(())
/// ```
#[derive(Debug, Clone, Copy, Default)]
pub struct ElapsedMsd;

/// One observation with a physical timestamp.
pub struct ElapsedMsdFrame<'a> {
    /// Continuous positions in stable particle order (N × D).
    pub a: ArrayView2<'a, F>,
    /// Finite, strictly increasing, with finite differences.
    pub time: F,
    /// Optional periodic box for detecting wrapped steps in three dimensions.
    pub simbox: Option<&'a SimBox>,
}

/// Both MSD reductions at every observed elapsed time.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct ElapsedMsdResult {
    /// Increasing differences, starting at zero.
    pub lag_times: Array1<F>,
    /// Origin counts, including one self-pair per frame at zero.
    pub counts: Array1<usize>,
    /// MSD averaged over origins and particles.
    pub mean: Array1<F>,
    /// MSD averaged over origins, indexed by lag and particle.
    pub per_item: Array2<F>,
}

struct Lag {
    count: usize,
    sums: Vec<F>,
}

/// Retains every frame as an origin for later observations.
#[derive(Default)]
pub struct ElapsedMsdAccumulator {
    frames: Vec<(F, Array2<F>)>,
    lags: HashMap<u64, Lag>,
}

impl Stream for ElapsedMsd {
    type Accumulator = ElapsedMsdAccumulator;

    fn accumulator(&self) -> Self::Accumulator {
        ElapsedMsdAccumulator::default()
    }
}

impl Accumulate for ElapsedMsdAccumulator {
    type Item<'a> = ElapsedMsdFrame<'a>;
    type Output = ElapsedMsdResult;

    fn push(&mut self, frame: ElapsedMsdFrame<'_>) -> Result<(), ComputeError> {
        let ElapsedMsdFrame { a, time, simbox } = frame;
        if a.is_empty() {
            return Err(ComputeError::EmptyInput);
        }
        require_finite([&time], "time")?;
        require_finite(a.iter(), "a")?;
        if let Some((last, prev)) = self.frames.last() {
            // The first origin gives the largest possible difference.
            if time <= *last || !(time - self.frames[0].0).is_finite() {
                return Err(ComputeError::OutOfRange {
                    field: "time",
                    value: format!("{time} must follow {last} with finite elapsed times"),
                });
            }
            if a.dim() != prev.dim() {
                return Err(ComputeError::BadShape {
                    expected: format!("{:?}", prev.shape()),
                    got: format!("{:?}", a.shape()),
                });
            }
        }
        if let Some(cell) = simbox {
            let prev = self.frames.last().map_or(a, |(_, x)| x.view());
            if let Some(item) = first_wrapped_item(prev, a, cell)? {
                return Err(ComputeError::Wrapped {
                    frame: self.frames.len(),
                    item,
                });
            }
        }

        let now = a.as_standard_layout().into_owned();
        let components = now.ncols();
        let current = now
            .as_slice()
            .expect("standard layout")
            .chunks_exact(components);
        for (origin, before) in &self.frames {
            let lag = self
                .lags
                .entry((time - origin).to_bits())
                .or_insert_with(|| Lag {
                    count: 0,
                    sums: vec![0.; a.nrows()],
                });
            lag.count += 1;
            let previous = before
                .as_slice()
                .expect("standard layout")
                .chunks_exact(components);
            for ((x, y), sum) in previous.zip(current.clone()).zip(&mut lag.sums) {
                *sum += x
                    .iter()
                    .zip(y)
                    .map(|(&u, &v)| linear_term(LagKernel::SquaredDisplacement, [u, v], [u, v]))
                    .sum::<F>();
            }
        }
        self.frames.push((time, now));
        Ok(())
    }

    fn finish(&self) -> Result<Self::Output, ComputeError> {
        let (_, first) = self.frames.first().ok_or(ComputeError::EmptyInput)?;
        let mut sorted: Vec<_> = self
            .lags
            .iter()
            .map(|(&bits, lag)| (F::from_bits(bits), lag))
            .collect();
        sorted.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let n = sorted.len() + 1;
        let mut result = ElapsedMsdResult {
            lag_times: Array1::zeros(n),
            counts: Array1::zeros(n),
            mean: Array1::zeros(n),
            per_item: Array2::zeros((n, first.nrows())),
        };
        result.counts[0] = self.frames.len();
        for (k, (time, lag)) in (1..).zip(sorted) {
            result.lag_times[k] = time;
            result.counts[k] = lag.count;
            let mut row = result.per_item.row_mut(k);
            for (value, sum) in row.iter_mut().zip(&lag.sums) {
                *value = sum / lag.count as F;
            }
            result.mean[k] = row.sum() / first.nrows() as F;
        }
        Ok(result)
    }
}

crate::compute::spec::compute_spec! {
    ElapsedMsd as "ElapsedMsd", Frames;
    params |_s| {}
    inputs {
        a: Positions;
        time: Scalar;
        simbox: SimBox, optional;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use molrs::core::Cell;
    use ndarray::array;

    #[test]
    fn pairs_at_different_offsets_share_a_lag() {
        let mut acc = ElapsedMsd.accumulator();
        assert!(acc.finish().is_err());
        for (time, x) in [(5., 0.), (6., 1.), (7., 3.), (9., 7.)] {
            acc.push(ElapsedMsdFrame {
                a: array![[x], [2.]].view(),
                time,
                simbox: None,
            })
            .unwrap();
            if time == 5. {
                let single = acc.finish().unwrap();
                assert_eq!(single.counts, array![1]);
                assert_eq!(single.per_item, array![[0., 0.]]);
            }
        }
        let result = acc.finish().unwrap();
        assert_eq!(result, acc.finish().unwrap());
        assert_eq!(result.lag_times, array![0., 1., 2., 3., 4.]);
        assert_eq!(result.counts, array![4, 2, 2, 1, 1]);
        // Lag two includes both 5→7 and 7→9.
        assert_eq!(
            result.per_item,
            array![[0., 0.], [2.5, 0.], [12.5, 0.], [36., 0.], [49., 0.]]
        );
        assert_eq!(result.mean, array![0., 1.25, 6.25, 18., 24.5]);
    }

    #[test]
    fn adjacent_lags_stay_distinct() {
        let next = 1.0_f64.next_up();
        let a = array![[1.]];
        let result = ElapsedMsd
            .accumulator()
            .fold([0., 1., next].map(|time| ElapsedMsdFrame {
                time,
                a: a.view(),
                simbox: None,
            }))
            .unwrap();
        assert_eq!(result.lag_times, array![0., F::EPSILON, 1., next]);
    }

    #[test]
    fn uniform_ballistic_motion() {
        let mut acc = ElapsedMsd.accumulator();
        for k in 0..6 {
            let time = k as F / 2.;
            acc.push(ElapsedMsdFrame {
                a: array![[3. * time, 4. * time]].view(),
                time,
                simbox: None,
            })
            .unwrap();
        }
        let result = acc.finish().unwrap();
        for k in 0..6 {
            assert_eq!(result.counts[k], 6 - k);
            assert_eq!(result.mean[k], 25. * (k as F / 2.).powi(2));
        }
    }

    #[test]
    fn rejection_preserves_origins_and_sums() {
        let cube = SimBox::new(Cell::Lengths([10.; 3]), [0.; 3], [true; 3]).unwrap();
        let mut acc = ElapsedMsd.accumulator();
        let a = array![[0., 0., 0.]];
        for time in [-F::MAX, 0.] {
            acc.push(ElapsedMsdFrame {
                a: a.view(),
                time,
                simbox: Some(&cube),
            })
            .unwrap();
        }
        let before = acc.finish().unwrap();
        for time in [F::NAN, F::INFINITY, -1., 0., F::MAX] {
            assert!(
                acc.push(ElapsedMsdFrame {
                    a: a.view(),
                    time,
                    simbox: None
                })
                .is_err()
            );
        }
        for bad in [
            array![[9., 0., 0.]],
            array![[F::NAN, 0., 0.]],
            array![[0.]],
            Array2::zeros((0, 3)),
        ] {
            assert!(
                acc.push(ElapsedMsdFrame {
                    a: bad.view(),
                    time: 1.,
                    simbox: Some(&cube)
                })
                .is_err()
            );
        }
        assert_eq!(acc.finish().unwrap(), before);
        acc.push(ElapsedMsdFrame {
            a: a.view(),
            time: 1.,
            simbox: None,
        })
        .unwrap();
        assert_eq!(acc.finish().unwrap().counts[0], 3);
    }
}
