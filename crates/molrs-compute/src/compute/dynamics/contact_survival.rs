//! Continuous survival of a sparse set of transient contacts.
use std::collections::{HashMap, VecDeque};

use super::PairPresence;
use crate::compute::{Accumulate, ComputeError, Stream, TimeCorrelation};
use crate::core::{PairSource, QueryMode};
use crate::op::F;
use ndarray::{Array1, Array2};

/// Probability that a pair at distance strictly below the cutoff remains
/// there at every sample through lag k. Each occupied pair-origin counts
/// once if its full observation window fits in the trajectory. Unlike
/// [`Survival`](crate::compute::Survival), no dense presence table or fixed
/// population of pairs is required.
///
/// ```
/// use molrs::compute::{Accumulate, ContactFrame, ContactSurvival, Stream};
/// use molrs::core::{Cell, NeighborQuery, SimBox};
/// use ndarray::array;
/// let cell = SimBox::new(Cell::Lengths([10.; 3]), [0.; 3], [true; 3]).unwrap();
/// let points = array![[0., 0., 0.]];
/// let query = NeighborQuery::new(&cell, points.view(), 3.).unwrap();
/// let mut contacts = ContactSurvival::new(1., 1)?.accumulator();
/// for x in [0.5, 2.] {
///     let pairs = query.query(array![[x, 0., 0.]].view());
///     contacts.push(ContactFrame { pairs: &pairs, dt: 1. })?;
/// }
/// assert_eq!(contacts.finish()?.values[[1, 0]], 0.);
/// # Ok::<(), molrs::compute::ComputeError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContactSurvival {
    presence: PairPresence,
    max_lag: usize,
}

impl ContactSurvival {
    /// Set the strict separation cutoff and largest lag in frames.
    pub fn new(cutoff: F, max_lag: usize) -> Result<Self, ComputeError> {
        if max_lag == usize::MAX {
            return Err(ComputeError::OutOfRange {
                field: "max_lag",
                value: max_lag.to_string(),
            });
        }
        Ok(Self {
            presence: PairPresence::new(cutoff, false)?,
            max_lag,
        })
    }
}

/// One sparse contact snapshot.
pub struct ContactFrame<'a> {
    /// Stable particle indices and squared separations through the cutoff.
    pub pairs: &'a dyn PairSource,
    /// Uniform frame interval.
    pub dt: F,
}

/// Histogram of run ages, capped at the requested lag. Memory is linear
/// in the number of active pairs plus the number of lags.
#[derive(Debug, Clone)]
pub struct ContactSurvivalAccumulator {
    config: ContactSurvival,
    active: HashMap<(u32, u32), usize>,
    counts: Vec<u64>,
    trailing: VecDeque<u64>,
    grid: Option<(QueryMode, F)>,
}
impl Stream for ContactSurvival {
    type Accumulator = ContactSurvivalAccumulator;
    fn accumulator(&self) -> Self::Accumulator {
        ContactSurvivalAccumulator {
            config: *self,
            active: HashMap::new(),
            counts: vec![0; self.max_lag + 1],
            trailing: VecDeque::new(),
            grid: None,
        }
    }
}
impl Accumulate for ContactSurvivalAccumulator {
    type Item<'a> = ContactFrame<'a>;
    type Output = TimeCorrelation;
    fn push(&mut self, frame: ContactFrame<'_>) -> Result<(), ComputeError> {
        let grid = (frame.pairs.mode(), frame.dt);
        if frame.dt <= 0. || !frame.dt.is_finite() || self.grid.is_some_and(|g| g != grid) {
            return Err(ComputeError::OutOfRange {
                field: "pair mode or frame interval",
                value: format!("{grid:?}"),
            });
        }
        let presence = self.config.presence;
        let pairs = presence.frame_pairs(frame.pairs)?;
        let mut next = HashMap::with_capacity(pairs.len());
        for (pair, d2) in pairs {
            if d2 < presence.r0().powi(2) {
                let age = self
                    .active
                    .get(&pair)
                    .map_or(0, |age| (age + 1).min(self.config.max_lag));
                next.insert(pair, age);
                self.counts[age] += 1;
            }
        }
        self.grid = Some(grid);
        self.trailing.push_front(next.len() as u64);
        self.trailing.truncate(self.config.max_lag);
        self.active = next;
        Ok(())
    }

    fn finish(&self) -> Result<TimeCorrelation, ComputeError> {
        let (_, dt) = self.grid.ok_or(ComputeError::EmptyInput)?;
        let mut surviving = self.counts.iter().sum::<u64>();
        let mut eligible = surviving;
        let mut values = Array2::zeros((self.counts.len(), 1));
        for (k, &count) in self.counts.iter().enumerate() {
            if eligible == 0 {
                return Err(ComputeError::OutOfRange {
                    field: "lag without eligible contacts",
                    value: k.to_string(),
                });
            }
            values[[k, 0]] = surviving as F / eligible as F;
            // Each pair at age a contributes one survivor to every lag <= a.
            surviving -= count;
            if let Some(n) = self.trailing.get(k) {
                eligible -= n;
            }
        }
        Ok(TimeCorrelation {
            lag_times: Array1::from_shape_fn(self.counts.len(), |i| i as F * dt),
            values,
        })
    }
}

crate::compute::spec::compute_spec! {
    ContactSurvival as "ContactSurvival", Frames;
    params |s| {cutoff: Float; max_lag: Int;}
    inputs {pairs: PairSource; dt: Scalar;}
}
