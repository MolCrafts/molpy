//! Result type for the radial distribution function [`Rdf`](super::Rdf):
//! binned pair counts plus the normalized `g(r)` curve (bin edges/centers in
//! Å).

use molrs::op::F;
use ndarray::Array1;

/// The radial distribution function over one or more frames.
///
/// `g(r)` is the ratio of the number of pairs found at separation `r` to the
/// number an ideal gas of the same number density would have there, so it is
/// dimensionless and tends to 1 at large `r`. It is normalized when the
/// result is produced; there is no later step.
///
/// The normalization depends on how the pairs were searched, which the pair
/// source's [`QueryMode`](molrs::core::QueryMode) records:
///
/// - a **self-query** is half-shell — each unordered pair `{i, j}` stored
///   once — while the ideal-gas reference counts ordered pairs, so the
///   histogram is doubled: `g = 2 n(r) / (ρ V_shell N n_frames)`;
/// - a **cross-query** is directed — every query point reports all of its
///   reference neighbours, both orderings present — so it is not:
///   `g = n(r) / (N_a N_b V_shell / V · n_frames)`.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct RdfResult {
    /// Bin edges in angstrom (n_bins + 1).
    pub bin_edges: Array1<F>,
    /// Bin centers in angstrom (n_bins).
    pub bin_centers: Array1<F>,
    /// Normalized g(r), dimensionless.
    pub rdf: Array1<F>,
    /// Raw pair count per bin (dimensionless), summed across frames.
    pub n_r: Array1<F>,
    /// Number of reference points, summed across frames.
    pub n_points: usize,
    /// Number of query points, summed across frames (equal to `n_points` for
    /// a self-query).
    pub n_query_points: usize,
    /// Whether the pairs were a half-shell self-query (`true`) or a directed
    /// cross-query (`false`).
    pub self_query: bool,
    /// Total normalization volume in Å³, summed across frames (divided by
    /// `n_frames` before use, giving the mean box volume).
    pub volume: F,
    /// Inner cutoff (lower edge of bin 0), Å.
    pub r_min: F,
    /// Number of frames fed into `n_r` / `volume` / `n_points`.
    pub n_frames: usize,
    /// Dimensionality used for the shell-volume normalization (2 or 3).
    pub dimensionality: u8,
}

impl RdfResult {
    /// Index of the first minimum after the dominant peak of a possibly
    /// block-averaged RDF. Smooth with a centered box of half-width `radius`
    /// bins. Require a resolved peak and minimum away from the boundary.
    pub fn first_minimum(
        rdf: ndarray::ArrayView1<'_, F>,
        radius: usize,
    ) -> Result<usize, crate::compute::ComputeError> {
        use crate::compute::ComputeError;
        if radius >= rdf.len() / 2 || rdf.iter().any(|v| !v.is_finite()) {
            return Err(ComputeError::OutOfRange {
                field: "RDF smoothing",
                value: format!("radius {radius} for {} bins", rdf.len()),
            });
        }
        let smoothed = Array1::from_iter(rdf.windows(2 * radius + 1).into_iter().map(|w| w.sum()));
        let maximum = smoothed.iter().copied().fold(0., F::max);
        let peak = smoothed
            .iter()
            .position(|&x| x > 0. && x == maximum)
            .ok_or(ComputeError::EmptyInput)?;
        (peak + 1..smoothed.len() - 1)
            .find(|&i| smoothed[i] < smoothed[i - 1] && smoothed[i] <= smoothed[i + 1])
            .map(|i| i + radius)
            .ok_or(ComputeError::OutOfRange {
                field: "RDF",
                value: "no minimum after the peak".into(),
            })
    }

    /// Neighbours per query through each bin's upper edge, counting both
    /// directions of each half-shell pair. Requires a range starting at zero.
    pub fn coordination(&self) -> Result<Array1<F>, crate::compute::ComputeError> {
        if self.r_min != 0. || self.n_query_points == 0 {
            return Err(crate::compute::ComputeError::BadShape {
                expected: "nonempty RDF starting at zero".into(),
                got: format!("r_min={}, queries={}", self.r_min, self.n_query_points),
            });
        }
        let factor = if self.self_query { 2. } else { 1. } / self.n_query_points as f64;
        let mut sum = 0.;
        Ok(self
            .n_r
            .iter()
            .map(|count| {
                sum += count;
                sum * factor
            })
            .collect())
    }
}
