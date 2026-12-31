//! Radial distribution function (`molrs::compute::SiteRdf`) and its output
//! `SiteRdfResult`.

use molrs::compute::{Accumulate, SiteRdf, SiteRdfAccumulator, SiteRdfResult, Stream};
use pyo3::prelude::*;

use super::args::PairSourceArg;
use super::error::Result;
use super::output::py_result;
use super::spec::described;

py_result! {
    /// Tensors indexed by query site, reference site and bin.
    /// n_r sums counts over frames, rdf uses the mean box volume,
    /// and cdf is the inclusive cumulative count per frame.
    /// Volume is the sum of frame volumes in cubic angstroms.
    PySiteRdfResult(SiteRdfResult) as "SiteRdfResult" {
        bin_edges,
        bin_centers,
        rdf,
        n_r,
        cdf,
        volume,
        n_frames,
    }
}

/// Radial distribution for each ordered pair of sites in two selections.
///
/// Args:
///     n_bins: Number of equal radial bins.
///     r_max: Exclusive upper distance in angstroms.
///     r_min: Inclusive lower distance in angstroms.
#[pyclass(module = "molpy.compute", name = "SiteRdf", frozen)]
pub(crate) struct PySiteRdf {
    inner: SiteRdf,
}

#[pymethods]
impl PySiteRdf {
    #[new]
    fn new(n_bins: usize, r_max: f64, r_min: f64) -> Result<Self> {
        Ok(Self {
            inner: SiteRdf::new(n_bins, r_max, r_min)?,
        })
    }

    /// Start a stream for one ordered pair of selections.
    fn accumulator(&self) -> PySiteRdfAccumulator {
        PySiteRdfAccumulator {
            inner: self.inner.accumulator(),
        }
    }
}

/// Dense site-pair histogram with stable selection order across frames.
#[pyclass(module = "molpy.compute", name = "SiteRdfAccumulator")]
pub(crate) struct PySiteRdfAccumulator {
    inner: SiteRdfAccumulator,
}

#[pymethods]
impl PySiteRdfAccumulator {
    /// Add one directed cross-query table, including shared identities.
    ///
    /// Args:
    ///     pairs: Output of NeighborQuery.query with box and squared distances.
    ///
    /// Raises:
    ///     ValueError: Invalid pairs, half-shell input or changed dimensions.
    fn push(&mut self, pairs: &Bound<'_, PyAny>) -> Result<()> {
        let pairs = PairSourceArg::extract(pairs)?;
        self.inner.push(pairs.source()?)?;
        Ok(())
    }

    /// Return a snapshot over accepted frames without ending the stream.
    fn finish(&self) -> Result<PySiteRdfResult> {
        Ok(self.inner.finish()?.into())
    }

    /// Number of frames pushed so far.
    #[getter]
    fn n_frames(&self) -> usize {
        self.inner.n_frames()
    }
}

described!(PySiteRdf, SiteRdf);

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySiteRdfResult>()?;
    m.add_class::<PySiteRdf>()?;
    m.add_class::<PySiteRdfAccumulator>()?;
    Ok(())
}
