//! Cartesian mass and charge density over a trajectory.
use super::args::PartitionArg;
use super::distribution::same_frames;
use super::error::Result;
use super::output::py_result;
use super::spec::described;
use crate::array::{ArrayArg1, ArrayArg2};
use crate::core::simbox::PyBox;
use molrs::compute::{
    Accumulate, LinearDensity, LinearDensityAccumulator, LinearDensityFrame, LinearDensityResult,
    Stream,
};
use pyo3::prelude::*;

py_result! {
    /// Cartesian slab profiles in x, y, z row order.
    PyLinearDensityResult(LinearDensityResult) as "LinearDensityResult" {
        bin_edges, slice_volumes, mass_density, mass_density_stddev,
        charge_density, charge_density_stddev, n_frames,
    }
}

/// Mass and charge profiles of atoms or compound mass centers.
///
/// Compound masses and charges use pairwise summation. Weighted coordinates
/// accumulate in member order, which can affect binning at slab edges.
///
/// Args:
///     bin_size: Requested slab width in Å (default 0.25).
#[pyclass(module = "molpy.compute", name = "LinearDensity", frozen)]
pub(crate) struct PyLinearDensity {
    inner: LinearDensity,
}

#[pymethods]
impl PyLinearDensity {
    #[new]
    #[pyo3(signature = (*, bin_size = None))]
    fn new(bin_size: Option<f64>) -> Result<Self> {
        Ok(Self {
            inner: LinearDensity::new(bin_size.unwrap_or(LinearDensity::DEFAULT_BIN_SIZE))?,
        })
    }

    /// Start a new trajectory.
    fn accumulator(&self) -> PyLinearDensityAccumulator {
        PyLinearDensityAccumulator {
            inner: self.inner.accumulator(),
        }
    }

    /// Compute profiles from one sequence per frame field.
    ///
    /// Args:
    ///     positions: Cartesian arrays of shape (N, 3) in Å.
    ///     simbox: Fixed periodic orthorhombic boxes.
    ///     masses: Atomic masses in daltons.
    ///     charges: Signed elementary charges.
    ///     partition: Optional compound labels per frame.
    #[pyo3(signature=(*,positions,simbox,masses,charges,partition=None))]
    fn compute(
        &self,
        positions: Vec<ArrayArg2<'_, f64>>,
        simbox: Vec<PyRef<'_, PyBox>>,
        masses: Vec<ArrayArg1<'_, f64>>,
        charges: Vec<ArrayArg1<'_, f64>>,
        partition: Option<Vec<Bound<'_, PyAny>>>,
    ) -> Result<PyLinearDensityResult> {
        let n = positions.len();
        same_frames(n, simbox.len(), "simbox")?;
        same_frames(n, masses.len(), "masses")?;
        same_frames(n, charges.len(), "charges")?;
        if let Some(labels) = &partition {
            same_frames(n, labels.len(), "partition")?;
        }
        let mut stream = self.accumulator();
        for (i, (((p, b), m), q)) in positions
            .into_iter()
            .zip(simbox)
            .zip(masses)
            .zip(charges)
            .enumerate()
        {
            stream.push(p, b, m, q, partition.as_ref().map(|labels| &labels[i]))?;
        }
        stream.finish()
    }
}

described!(PyLinearDensity, LinearDensity);

/// Running slab profiles for a fixed periodic box.
#[pyclass(module = "molpy.compute", name = "LinearDensityAccumulator")]
pub(crate) struct PyLinearDensityAccumulator {
    inner: LinearDensityAccumulator,
}

#[pymethods]
impl PyLinearDensityAccumulator {
    /// Add one frame, optionally reducing selected atoms by compound.
    ///
    /// Args:
    ///     positions: Cartesian (N, 3) array in Å.
    ///     simbox: Periodic orthorhombic box.
    ///     masses: N masses in daltons.
    ///     charges: N signed elementary charges.
    ///     partition: Optional compound labels.
    #[pyo3(signature=(*,positions,simbox,masses,charges,partition=None))]
    fn push(
        &mut self,
        positions: ArrayArg2<'_, f64>,
        simbox: PyRef<'_, PyBox>,
        masses: ArrayArg1<'_, f64>,
        charges: ArrayArg1<'_, f64>,
        partition: Option<&Bound<'_, PyAny>>,
    ) -> Result<()> {
        let labels = partition.map(PartitionArg::extract).transpose()?;
        self.inner.push(LinearDensityFrame {
            positions: positions.as_array(),
            simbox: &simbox.inner,
            masses: masses.as_array(),
            charges: charges.as_array(),
            partition: labels.as_ref().map(PartitionArg::partition),
        })?;
        Ok(())
    }
    /// Return the current means and population deviations without resetting.
    fn finish(&self) -> Result<PyLinearDensityResult> {
        Ok(self.inner.finish()?.into())
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyLinearDensity>()?;
    m.add_class::<PyLinearDensityAccumulator>()?;
    m.add_class::<PyLinearDensityResult>()
}
