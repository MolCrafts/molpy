//! [`Axis`] — one binned coordinate: a validated `(min, max, n_bins)`.

use std::f64::consts::PI;

use molrs::op::F;
use ndarray::Array1;

use crate::compute::ComputeError;
use crate::compute::named_enum::named_enum;

named_enum! {
    /// Whether a binned range includes its upper edge `max`.
    #[derive(Default)]
    pub enum UpperEdge {
        /// Half-open bins, `[min, max)`: [`Axis::index`].
        #[default]
        Open => "open",
        /// The last bin closed, `[min, max]`: [`Axis::index_closed`].
        Closed => "closed",
    }
}

/// A linear (cloud-in-cell) split: two bins and their weights.
pub(crate) type LinearSplit = ([usize; 2], [F; 2]);

/// One binned coordinate: `n_bins` equal-width bins over `[min, max)`.
///
/// Bin `i` is the half-open interval `[edges[i], edges[i + 1])`, with
/// `edges[i] = min + i · width`; a sample equal to `max` lies outside the
/// axis. [`index`](Self::index) is the one place a sample becomes a bin
/// number in `compute`, so every histogram, radial distribution and grid
/// bins the same way.
///
/// An `Axis` is configuration: it is validated once, in [`new`](Self::new),
/// and handed to an analysis's constructor.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct Axis {
    min: F,
    max: F,
    n_bins: usize,
    width: F,
}

impl Axis {
    /// `n_bins` equal bins over `[min, max)`.
    ///
    /// # Errors
    /// [`ComputeError::OutOfRange`] for `n_bins == 0`, a non-finite bound or
    /// `max ≤ min`.
    pub fn new(min: F, max: F, n_bins: usize) -> Result<Self, ComputeError> {
        if n_bins == 0 {
            return Err(ComputeError::OutOfRange {
                field: "Axis::n_bins",
                value: n_bins.to_string(),
            });
        }
        if !(min.is_finite() && max.is_finite()) || max <= min {
            return Err(ComputeError::OutOfRange {
                field: "Axis::range",
                value: format!("min={min}, max={max}"),
            });
        }
        Ok(Self {
            min,
            max,
            n_bins,
            width: (max - min) / n_bins as F,
        })
    }

    /// Build from lattice spacing. Recovering it from the rounded upper
    /// edge can shift internal faces by one or more representable values.
    pub(crate) fn from_spacing(min: F, width: F, n_bins: usize) -> Result<Self, ComputeError> {
        let max = min + n_bins as F * width;
        let axis = Self::new(min, max, n_bins)?;
        // Rounding the upper face can shrink the effective voxel width.
        for step in [width, axis.width] {
            if !step.is_finite() || min + step <= min || max - step >= max {
                return Err(ComputeError::OutOfRange {
                    field: "LabDensity voxel width",
                    value: step.to_string(),
                });
            }
        }
        Ok(Self { width, ..axis })
    }

    /// Lower edge of bin 0.
    pub fn min(&self) -> F {
        self.min
    }

    /// Upper edge of the last bin.
    pub fn max(&self) -> F {
        self.max
    }

    /// Number of bins.
    pub fn n_bins(&self) -> usize {
        self.n_bins
    }

    /// Bin width, supplied directly or computed as `(max − min) / n_bins`.
    pub fn width(&self) -> F {
        self.width
    }

    /// The lower edge of bin `i` (`i = n_bins` gives the last upper edge).
    #[inline]
    fn edge(&self, i: usize) -> F {
        self.min + i as F * self.width
    }

    /// The `n_bins + 1` bin edges, `min + i · width`.
    pub fn edges(&self) -> Array1<F> {
        Array1::from_iter((0..=self.n_bins).map(|i| self.edge(i)))
    }

    /// The `n_bins` bin centres, `min + (i + ½) · width`.
    pub fn centers(&self) -> Array1<F> {
        Array1::from_iter((0..self.n_bins).map(|i| self.min + (i as F + 0.5) * self.width))
    }

    /// The bin holding `x`: `Some(i)` with `edges[i] ≤ x < edges[i + 1]`, or
    /// `None` when `x` lies outside `[min, max)`.
    ///
    /// # Errors
    /// [`ComputeError::NonFinite`] for a NaN or infinite sample (`index` 0:
    /// the axis sees one sample at a time). A non-finite sample never lands
    /// in a bin.
    ///
    /// `#[inline]` so that, inside a caller's per-sample loop, the
    /// sample-independent part of the bin lookup (the inverse bin
    /// scale) is hoisted out of the loop.
    #[inline]
    pub fn index(&self, x: F) -> Result<Option<usize>, ComputeError> {
        self.indexer(UpperEdge::Open)(x)
    }

    /// Prepare the lookup once when a dynamic visitor prevents
    /// the compiler from hoisting the two divisions out of the pair loop.
    #[inline]
    pub(crate) fn indexer(
        &self,
        upper: UpperEdge,
    ) -> impl Fn(F) -> Result<Option<usize>, ComputeError> {
        let scale = self.n_bins as F / (self.max - self.min);
        let margin = self.guess_margin();
        move |x| {
            if x >= self.min && (x < self.max || (upper == UpperEdge::Closed && x == self.max)) {
                return Ok(Some(self.locate(x, scale, margin)));
            }
            if !x.is_finite() {
                return Err(Self::non_finite());
            }
            Ok(None)
        }
    }

    /// Like [`index`](Self::index), with the upper edge closed: `x = max` is
    /// in the last bin. For a coordinate whose range is attained at both
    /// ends — a polar angle in `[0, π]`, an azimuth in `[−π, π]`, a
    /// reciprocal-lattice magnitude up to `k_max`.
    ///
    /// # Errors
    /// [`ComputeError::NonFinite`] for a NaN or infinite sample.
    #[inline]
    pub fn index_closed(&self, x: F) -> Result<Option<usize>, ComputeError> {
        self.indexer(UpperEdge::Closed)(x)
    }

    /// The bin holding `x` under the `upper` edge rule: [`index`](Self::index)
    /// or [`index_closed`](Self::index_closed).
    ///
    /// # Errors
    /// [`ComputeError::NonFinite`] for a NaN or infinite sample.
    #[inline]
    pub fn index_by(&self, x: F, upper: UpperEdge) -> Result<Option<usize>, ComputeError> {
        match upper {
            UpperEdge::Open => self.index(x),
            UpperEdge::Closed => self.index_closed(x),
        }
    }

    /// Bin of an in-range `x`. The proportional guess is corrected against
    /// the edges, so the bins are exactly the half-open intervals
    /// [`edges`](Self::edges) reports.
    ///
    /// The guess is `⌊t⌋` with `t = (x − min) · n_bins / (max − min)`; the
    /// inverse scale depends on the axis alone, so an inlined caller's loop
    /// computes it once. The guess is returned without consulting the edges
    /// when `t` lies more than [`guess_margin`](Self::guess_margin) from an
    /// integer — the rounding of `t` and of every edge cannot then put `x` on
    /// the other side of either edge of bin `⌊t⌋`. Otherwise the edge
    /// correction decides, which makes the result independent of how the
    /// guess rounds.
    #[inline]
    fn locate(&self, x: F, scale: F, margin: F) -> usize {
        let last = self.n_bins - 1;
        let t = (x - self.min) * scale;
        let guess = (t as usize).min(last);
        // Exact: `guess as F` is an integer in `[t − 1, t]` (Sterbenz), so
        // the subtraction does not round. A clamped guess (`t ≥ n_bins`) has
        // `frac ≥ 1` and takes the edge path.
        let frac = t - guess as F;
        if frac > margin && frac < 1.0 - margin {
            return guess;
        }
        let mut i = guess;
        if x >= self.edge(i) && (i == last || x < self.edge(i + 1)) {
            return i;
        }
        while i > 0 && x < self.edge(i) {
            i -= 1;
        }
        while i < last && x >= self.edge(i + 1) {
            i += 1;
        }
        i
    }

    /// How far (in bins) `t` must lie from an integer for `⌊t⌋` to be the
    /// bin [`locate`](Self::locate) would find by comparing against the
    /// edges.
    ///
    /// With unit roundoff `u = 2⁻⁵³`, `n = n_bins` and `τ(y) = (y − min) · n
    /// / (max − min)` the exact scale: the computed `t` differs from `τ(x)`
    /// by at most `4.01 · n · u` (three roundings and that of `max − min`),
    /// and the computed edge `min + i · width` from `τ⁻¹(i)` by at most
    /// `n · u · (4.01 + |min| / (max − min))` bins. A margin above their sum
    /// orders `x` against both edges of `⌊t⌋` the way the comparison would.
    /// This returns `n · 2u · (8 + (|min| + |max|) / (max − min))`, over
    /// twice the sum for a bounds-derived width. With supplied spacing,
    /// rounding `min + n · width` instead adds at most another `n · u ·
    /// (2 + |max| / (max − min))` bins, also covered by this margin.
    /// A margin of ½ or more disables the shortcut.
    #[inline]
    fn guess_margin(&self) -> F {
        self.n_bins as F
            * F::EPSILON
            * (8.0 + (self.min.abs() + self.max.abs()) / (self.max - self.min))
    }

    /// The cloud-in-cell (linear) split of a sample between the two bins
    /// whose centres straddle it: `([i, i + 1], [1 − f, f])`.
    ///
    /// With `p = (x − min) · n_bins / (max − min) − ½` (the centre of bin `i`
    /// sits at `p = i`), `i = ⌊p⌋` clamped to `[0, n_bins − 2]` and
    /// `f = p − i`; a sample in the first or last half-bin goes wholly to bin
    /// 0 or `n_bins − 1`. A single-bin axis deposits everything in bin 0. The
    /// support is the closed range `[min, max]` — the linear deposit of the
    /// reference implementation's `CDF::AddToBin` (`src/df.cpp`), whose last
    /// half-bin includes `max`. `None` outside it.
    ///
    /// # Errors
    /// [`ComputeError::NonFinite`] for a NaN or infinite sample.
    pub(crate) fn linear(&self, x: F) -> Result<Option<LinearSplit>, ComputeError> {
        if !x.is_finite() {
            return Err(Self::non_finite());
        }
        if x < self.min || x > self.max {
            return Ok(None);
        }
        if self.n_bins == 1 {
            return Ok(Some(([0, 0], [1.0, 0.0])));
        }
        let fac = self.n_bins as F / (self.max - self.min);
        let p = (x - self.min) * fac - 0.5;
        let floor = p.floor();
        let (i, frac) = if floor < 0.0 {
            (0usize, 0.0)
        } else if floor > (self.n_bins - 2) as F {
            (self.n_bins - 2, 1.0)
        } else {
            (floor as usize, p - floor)
        };
        Ok(Some(([i, i + 1], [1.0 - frac, frac])))
    }

    /// The volume of each radial shell `[edges[i], edges[i + 1])` in `dim`
    /// dimensions: `π (r_o² − r_i²)` for `dim = 2`, `(4/3) π (r_o³ − r_i³)`
    /// for `dim = 3`.
    ///
    /// # Errors
    /// [`ComputeError::OutOfRange`] for a dimensionality other than 2 or 3,
    /// or an axis starting below zero (not a radius).
    pub fn shell_volumes(&self, dim: u8) -> Result<Array1<F>, ComputeError> {
        if self.min < 0.0 {
            return Err(ComputeError::OutOfRange {
                field: "Axis::min (a radial axis starts at r ≥ 0)",
                value: self.min.to_string(),
            });
        }
        let shell: fn(F, F) -> F = match dim {
            2 => |r_inner, r_outer| PI * (r_outer.powi(2) - r_inner.powi(2)),
            3 => |r_inner, r_outer| (4.0 / 3.0) * PI * (r_outer.powi(3) - r_inner.powi(3)),
            _ => {
                return Err(ComputeError::OutOfRange {
                    field: "dimensionality (2 or 3)",
                    value: dim.to_string(),
                });
            }
        };
        Ok(Array1::from_iter(
            (0..self.n_bins).map(|i| shell(self.edge(i), self.edge(i + 1))),
        ))
    }

    fn non_finite() -> ComputeError {
        ComputeError::NonFinite {
            where_: "histogram sample",
            index: 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_rejects_degenerate_axes() {
        for (min, max, n) in [
            (0.0, 1.0, 0),
            (1.0, 1.0, 4),
            (2.0, 1.0, 4),
            (F::NAN, 1.0, 4),
            (0.0, F::INFINITY, 4),
        ] {
            assert!(
                matches!(Axis::new(min, max, n), Err(ComputeError::OutOfRange { .. })),
                "({min}, {max}, {n}) must be rejected"
            );
        }
    }

    #[test]
    fn edges_and_centers() {
        let axis = Axis::new(1.0, 3.0, 4).unwrap();
        assert_eq!(axis.width(), 0.5);
        assert_eq!(axis.edges().to_vec(), vec![1.0, 1.5, 2.0, 2.5, 3.0]);
        assert_eq!(axis.centers().to_vec(), vec![1.25, 1.75, 2.25, 2.75]);
    }

    /// Bins are `[lo, hi)`: every edge belongs to the bin above it, `max` to
    /// no bin.
    #[test]
    fn bins_are_half_open() {
        let axis = Axis::new(0.0, 1.0, 10).unwrap();
        let edges = axis.edges();
        for i in 0..10 {
            assert_eq!(axis.index(edges[i]).unwrap(), Some(i), "edge {i}");
            let below = edges[i + 1] - 1e-12;
            assert_eq!(axis.index(below).unwrap(), Some(i), "below edge {}", i + 1);
        }
        assert_eq!(axis.index(1.0).unwrap(), None);
        assert_eq!(axis.index(-1e-15).unwrap(), None);
        assert_eq!(axis.index_closed(1.0).unwrap(), Some(9));
        assert_eq!(axis.index_closed(1.0 + 1e-12).unwrap(), None);
    }

    /// `locate`'s shortcut (return `⌊t⌋` without consulting the edges) never
    /// disagrees with the edge comparison it skips: the bin is the largest
    /// `i` with `edges[i] ≤ x`, for samples on and a few ulps either side of
    /// every edge, and uniform ones, over axes with and without an offset.
    #[test]
    fn locate_shortcut_matches_the_edges() {
        fn by_edges(axis: &Axis, x: F) -> Option<usize> {
            if !(x >= axis.min() && x < axis.max()) {
                return None;
            }
            let edges = axis.edges();
            let i = edges.iter().rposition(|&e| e <= x).unwrap();
            Some(i.min(axis.n_bins() - 1))
        }
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut uniform = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as F / (1u64 << 53) as F
        };
        for (min, max, n) in [
            (0.0, 8.0, 200),
            (0.0, 1.0, 10),
            (0.0, 0.3, 3),
            (-3.0, 5.0, 7),
            (1.0e6, 1.0e6 + 1.0, 1000),
            (-1.0e-3, 2.0e9, 4096),
            (0.0, 1.0, 1),
        ] {
            let axis = Axis::new(min, max, n).unwrap();
            let mut samples: Vec<F> = Vec::new();
            for &e in axis.edges().iter() {
                let (mut up, mut down) = (e, e);
                for _ in 0..4 {
                    samples.extend([up, down]);
                    up = up.next_up();
                    down = down.next_down();
                }
            }
            samples.extend((0..20_000).map(|_| min + uniform() * (max - min)));
            for x in samples {
                assert_eq!(
                    axis.index(x).unwrap(),
                    by_edges(&axis, x),
                    "axis ({min}, {max}, {n}), x = {x:e}"
                );
            }
        }
    }

    #[test]
    fn supplied_spacing_matches_explicit_faces() {
        for (min, width) in [(0., 0.1), (-1.3, 0.2), (1.0e6, 0.07)] {
            let axis = Axis::from_spacing(min, width, 3).unwrap();
            for i in 1..3 {
                let face = min + i as F * width;
                assert_eq!(axis.index_closed(face.next_down()).unwrap(), Some(i - 1));
                assert_eq!(axis.index_closed(face).unwrap(), Some(i));
                assert_eq!(axis.index_closed(face.next_up()).unwrap(), Some(i));
            }
        }
    }

    #[test]
    fn non_finite_samples_are_errors() {
        let axis = Axis::new(0.0, 1.0, 4).unwrap();
        for x in [F::NAN, F::INFINITY, F::NEG_INFINITY] {
            assert!(matches!(axis.index(x), Err(ComputeError::NonFinite { .. })));
            assert!(matches!(
                axis.index_closed(x),
                Err(ComputeError::NonFinite { .. })
            ));
            assert!(matches!(
                axis.linear(x),
                Err(ComputeError::NonFinite { .. })
            ));
        }
    }

    /// Cloud-in-cell: centre-aligned samples stay whole, a midpoint splits
    /// evenly, the outer half-bins clamp, and `max` is inside.
    #[test]
    fn linear_split_matches_reference_rule() {
        let axis = Axis::new(0.0, 4.0, 4).unwrap();
        assert_eq!(axis.linear(0.5).unwrap(), Some(([0, 1], [1.0, 0.0])));
        assert_eq!(axis.linear(1.0).unwrap(), Some(([0, 1], [0.5, 0.5])));
        assert_eq!(axis.linear(1.75).unwrap(), Some(([1, 2], [0.75, 0.25])));
        assert_eq!(axis.linear(3.9).unwrap(), Some(([2, 3], [0.0, 1.0])));
        assert_eq!(axis.linear(4.0).unwrap(), Some(([2, 3], [0.0, 1.0])));
        assert_eq!(axis.linear(4.5).unwrap(), None);
        let single = Axis::new(0.0, 1.0, 1).unwrap();
        assert_eq!(single.linear(0.7).unwrap(), Some(([0, 0], [1.0, 0.0])));
    }

    #[test]
    fn shell_volumes_match_closed_forms() {
        let axis = Axis::new(0.0, 2.0, 2).unwrap();
        let v3 = axis.shell_volumes(3).unwrap();
        assert!((v3[0] - 4.0 / 3.0 * PI).abs() < 1e-12);
        assert!((v3[1] - 4.0 / 3.0 * PI * 7.0).abs() < 1e-12);
        let v2 = axis.shell_volumes(2).unwrap();
        assert!((v2[0] - PI).abs() < 1e-12);
        assert!((v2[1] - 3.0 * PI).abs() < 1e-12);
        // The shells tile the ball.
        assert!((v3.sum() - 4.0 / 3.0 * PI * 8.0).abs() < 1e-12);

        assert!(matches!(
            axis.shell_volumes(4),
            Err(ComputeError::OutOfRange { .. })
        ));
        assert!(matches!(
            Axis::new(-1.0, 1.0, 2).unwrap().shell_volumes(3),
            Err(ComputeError::OutOfRange { .. })
        ));
    }
}
