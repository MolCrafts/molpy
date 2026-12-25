//! Radial distributions resolved by ordered site pair.

use molrs::core::{PairSource, QueryMode};
use molrs::op::F;
use ndarray::{Array1, Array3};

use super::Rdf;
use crate::compute::{Accumulate, Axis, ComputeError, Stream};

/// One 3-D distribution per ordered (query, reference) site pair.
/// Push directed cross queries in stable selection order across all frames.
/// Shared identities and distinct coincident sites both contribute at zero.
///
/// ```
/// use molrs::compute::{Accumulate, SiteRdf, Stream};
/// use molrs::core::{Cell, NeighborQuery, SimBox};
/// let cell = SimBox::new(Cell::Lengths([8.; 3]), [0.; 3], [true; 3])?;
/// let points = ndarray::array![[0., 0., 0.], [1.25, 0., 0.]];
/// let search = NeighborQuery::new(&cell, points.view(), 2.)?;
/// let mut acc = SiteRdf::new(4, 2., 0.)?.accumulator();
/// acc.push(&search.query(points.view()))?;
/// assert_eq!(acc.finish()?.cdf[[0, 1, 2]], 1.);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SiteRdf {
    axis: Axis,
}

impl SiteRdf {
    /// Divide the half-open radial interval in Å into equal bins.
    ///
    /// # Errors
    /// Rejects invalid bin counts and ranges as in [`Rdf::new`].
    pub fn new(n_bins: usize, r_max: F, r_min: F) -> Result<Self, ComputeError> {
        Ok(Self {
            axis: Rdf::new(n_bins, r_max, r_min)?.axis(),
        })
    }
}

crate::compute::spec::compute_spec! {
    SiteRdf as "SiteRdf", Frames;
    params |s| {
        n_bins: Int;
        r_max: Float;
        r_min: Float;
    }
    inputs {
        pairs: PairSource;
    }
}

impl Stream for SiteRdf {
    type Accumulator = SiteRdfAccumulator;

    fn accumulator(&self) -> SiteRdfAccumulator {
        SiteRdfAccumulator {
            axis: self.axis,
            counts: None,
            offsets: Vec::new(),
            volume: 0.,
            n_frames: 0,
        }
    }
}

/// Running dense site histogram and reusable scratch space for one frame.
#[derive(Debug, Clone)]
pub struct SiteRdfAccumulator {
    axis: Axis,
    counts: Option<Array3<u64>>,
    offsets: Vec<usize>,
    volume: F,
    n_frames: usize,
}

impl SiteRdfAccumulator {
    /// Number of accepted frames.
    pub fn n_frames(&self) -> usize {
        self.n_frames
    }
}

/// Snapshot with tensor axes (query site, reference site, radial bin).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct SiteRdfResult {
    /// Radial edges in Å.
    pub bin_edges: Array1<F>,
    /// Radial centers in Å.
    pub bin_centers: Array1<F>,
    /// Raw counts summed over frames.
    pub n_r: Array3<F>,
    /// Mean counts times mean box volume divided by shell volume.
    pub rdf: Array3<F>,
    /// Inclusive cumulative counts from the lower bound, divided by frame count.
    pub cdf: Array3<F>,
    /// Sum of box volumes in Å³.
    pub volume: F,
    /// Number of accepted frames.
    pub n_frames: usize,
}

impl Accumulate for SiteRdfAccumulator {
    type Item<'a> = &'a (dyn PairSource + Sync);
    type Output = SiteRdfResult;

    fn push(&mut self, source: &(dyn PairSource + Sync)) -> Result<(), ComputeError> {
        let QueryMode::CrossQuery {
            n_query_points,
            n_points,
        } = source.mode()
        else {
            return Err(ComputeError::BadShape {
                expected: "directed pairs from NeighborQuery.query".into(),
                got: "half-shell self-query".into(),
            });
        };
        let bins = self.axis.n_bins();
        let shape = (n_query_points, n_points, bins);
        let size_error = || ComputeError::OutOfRange {
            field: "SiteRdf::histogram size",
            value: format!("{shape:?}"),
        };
        let len = n_query_points
            .max(1)
            .checked_mul(n_points.max(1))
            .and_then(|n| n.checked_mul(bins))
            .filter(|&n| n < isize::MAX as usize / size_of::<u64>())
            .ok_or_else(size_error)?;
        if let Some(counts) = &self.counts
            && counts.dim() != shape
        {
            return Err(ComputeError::BadShape {
                expected: format!("site dimensions {:?} from frame 0", counts.dim()),
                got: format!("{shape:?}"),
            });
        }
        let volume = self.volume + super::frame_volume(source)?;
        if !volume.is_finite() {
            return Err(ComputeError::OutOfRange {
                field: "SiteRdf::total volume",
                value: volume.to_string(),
            });
        }

        // Stage only occupied offsets. No dense per-frame clear or rollback.
        self.offsets.clear();
        let mut error = None;
        let mut index = 0;
        source.visit_pairs(&mut |i, j, d2, _| {
            if error.is_some() {
                return;
            }
            let (i, j) = (i as usize, j as usize);
            if i >= n_query_points || j >= n_points {
                error = Some(ComputeError::OutOfRange {
                    field: "SiteRdf::pair",
                    value: format!("({i}, {j}) outside ({n_query_points}, {n_points})"),
                });
                return;
            }
            let Some(d2) = d2 else {
                error = Some(ComputeError::BadShape {
                    expected: "dist_sq".into(),
                    got: format!("missing distance at pair {index}"),
                });
                return;
            };
            match self.axis.index(d2.sqrt()) {
                Ok(Some(k)) => self.offsets.push((i * n_points + j) * bins + k),
                Ok(None) => {}
                Err(_) => {
                    error = Some(ComputeError::NonFinite {
                        where_: "pair distance",
                        index,
                    })
                }
            }
            index += 1;
        });
        if let Some(err) = error {
            return Err(err);
        }
        let counts = match &mut self.counts {
            Some(counts) => counts,
            None => {
                let mut storage = Vec::new();
                let len = if n_query_points == 0 || n_points == 0 {
                    0
                } else {
                    len
                };
                storage.try_reserve_exact(len).map_err(|_| size_error())?;
                storage.resize(len, 0);
                self.counts
                    .insert(Array3::from_shape_vec(shape, storage).map_err(|_| size_error())?)
            }
        };
        let flat = counts.as_slice_mut().expect("row-major histogram");
        for &offset in &self.offsets {
            flat[offset] += 1;
        }
        self.volume = volume;
        self.n_frames += 1;
        Ok(())
    }

    fn finish(&self) -> Result<SiteRdfResult, ComputeError> {
        let counts = self.counts.as_ref().ok_or(ComputeError::EmptyInput)?;
        let nf = self.n_frames as F;
        let mean_volume = self.volume / nf;
        let factors = self
            .axis
            .shell_volumes(3)?
            .mapv_into(|shell| mean_volume / (nf * shell));
        let mut rdf = Array3::zeros(counts.dim());
        let mut cdf = Array3::zeros(counts.dim());
        for ((row, mut g), mut cumulative) in counts
            .rows()
            .into_iter()
            .zip(rdf.rows_mut())
            .zip(cdf.rows_mut())
        {
            let mut prefix = 0;
            for (k, &count) in row.iter().enumerate() {
                prefix += count;
                g[k] = count as F * factors[k];
                cumulative[k] = prefix as F / nf;
            }
        }
        Ok(SiteRdfResult {
            bin_edges: self.axis.edges(),
            bin_centers: self.axis.centers(),
            n_r: counts.mapv(|v| v as F),
            rdf,
            cdf,
            volume: self.volume,
            n_frames: self.n_frames,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::cube;
    use super::*;
    use molrs::core::{NeighborColumns, NeighborPair, NeighborQuery, Neighbors};
    use ndarray::array;

    #[test]
    fn directed_identities_and_half_shell() {
        let points = array![[0., 0., 0.], [1.25, 0., 0.]];
        let search = NeighborQuery::new(&cube(8.), points.view(), 2.).unwrap();
        let cross = search.query(points.view());
        let half = search.query_self();
        let rdf = Rdf::new(4, 2., 0.).unwrap();
        for (table, expected) in [(&cross, [2., 0., 2., 0.]), (&half, [0., 0., 1., 0.])] {
            let mut acc = rdf.accumulator();
            acc.push(table).unwrap();
            assert_eq!(acc.finish().unwrap().n_r.to_vec(), expected);
        }
        let mut acc = SiteRdf::new(4, 2., 0.).unwrap().accumulator();
        assert!(acc.finish().is_err());
        assert!(acc.push(&half).is_err());
        acc.push(&cross).unwrap();
        let result = acc.finish().unwrap();
        assert_eq!(
            result.n_r,
            array![
                [[1., 0., 0., 0.], [0., 0., 1., 0.]],
                [[0., 0., 1., 0.], [1., 0., 0., 0.]]
            ]
        );
        assert_eq!(result.cdf[[1, 0, 1]], 0.);
        assert_eq!(result.cdf[[1, 0, 2]], 1.);
    }

    #[test]
    fn half_open_shells_and_mean_volume() {
        let mut acc = SiteRdf::new(2, 3., 1.).unwrap().accumulator();
        let reference = array![[0.75, 0., 0.], [1., 0., 0.], [3., 0., 0.]];
        for (length, x) in [(8., 0.), (10., -2.5)] {
            let search = NeighborQuery::new(&cube(length), reference.view(), 3.5).unwrap();
            acc.push(&search.query(array![[x, 0., 0.]].view())).unwrap();
        }
        let result = acc.finish().unwrap();
        assert_eq!(result.n_r, array![[[0., 0.], [1., 0.], [0., 0.]]]);
        assert_eq!(result.cdf, array![[[0., 0.], [0.5, 0.5], [0., 0.]]]);
        let shell = 28. * std::f64::consts::PI / 3.;
        assert!((result.rdf[[0, 1, 0]] - 756. / (2. * shell)).abs() < 1e-12);
        assert_eq!(result.volume, 1512.);
    }

    #[test]
    fn invalid_frames_leave_counts_and_dimensions_unchanged() {
        let mut acc = SiteRdf::new(2, 2., 0.).unwrap().accumulator();
        let pair = |i, j, dist_sq| NeighborPair {
            i,
            j,
            dist_sq,
            disp: [0.; 3],
        };
        let table = |n, last| {
            Neighbors::from_pairs(
                [pair(0, 0, 0.), last],
                NeighborColumns::DIST_SQ,
                QueryMode::CrossQuery {
                    n_query_points: n,
                    n_points: 2,
                },
            )
        };
        let valid = table(1, pair(0, 1, 1.));
        assert!(acc.push(&valid).is_err());
        assert!(
            acc.push(&table(usize::MAX, pair(0, 1, 1.)).with_simbox(cube(8.)))
                .is_err()
        );
        let valid = valid.with_simbox(cube(8.));
        acc.push(&valid).unwrap();
        let snapshot = acc.finish().unwrap();
        for invalid in [
            table(1, pair(0, 1, F::NAN)),
            table(1, pair(0, 1, -1.)),
            table(1, pair(1, 0, 0.)),
            table(1, pair(0, 2, 0.)),
            table(2, pair(0, 1, 1.)),
            valid.repack(NeighborColumns::INDICES_ONLY),
        ] {
            assert!(acc.push(&invalid.with_simbox(cube(10.))).is_err());
            assert_eq!(acc.finish().unwrap(), snapshot);
        }
        acc.push(&valid).unwrap();
        assert_eq!(acc.n_frames(), 2);
        assert_eq!(snapshot.n_r[[0, 0, 0]], 1.);
        assert_eq!(acc.finish().unwrap().n_r[[0, 0, 0]], 2.);
    }
}
