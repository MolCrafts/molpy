//! HELANAL geometry of alpha-carbon trajectories.
use molrs::compute::{Compute, HelixGeometry, HelixGeometryInput, HelixGeometryResult};
use pyo3::prelude::*;

use super::error::Result;
use super::output::py_result;
use super::spec::described;
use crate::array::ArrayArg3;

py_result! {
    /// Retained and skipped selection ranges and frame-major helix geometry.
    /// For segment lengths N, origins have Σ(N−2) rows, axes, twists and
    /// heights Σ(N−3), bends Σ(N−6). Global axes and tilts keep one row per
    /// segment. Lengths are in Å and angles in degrees.
    PyHelixGeometryResult(HelixGeometryResult) as "HelixGeometryResult" {
        segments, skipped, local_origins, local_axes, local_twists, local_heights,
        local_bends, global_axes, global_tilts
    }
}

/// Measure local and global geometry of ordered alpha-carbon segments.
///
/// Args:
///     ref_axis: Finite nonzero tilt reference, defaulting to positive z.
#[pyclass(module = "molpy.compute", name = "HelixGeometry", frozen)]
struct PyHelixGeometry {
    inner: HelixGeometry,
}

#[pymethods]
impl PyHelixGeometry {
    #[new]
    #[pyo3(signature = (*, ref_axis=None))]
    fn new(ref_axis: Option<Vec<f64>>) -> Result<Self> {
        Ok(Self {
            inner: match ref_axis {
                Some(axis) => HelixGeometry::new(&axis)?,
                None => HelixGeometry::default(),
            },
        })
    }

    /// Fit each retained segment independently in each frame.
    ///
    /// Args:
    ///     positions: Whole, unwrapped coordinates (frames, residues, 3) in Å.
    ///     residue_indices: Strictly increasing topology indices. Gaps split
    ///         the selection. Omit for a single segment.
    ///
    /// Returns:
    ///     HelixGeometryResult with half-open ranges and concatenated local arrays.
    ///
    /// Raises:
    ///     ValueError: Invalid inputs, no segment of nine or more residues,
    ///         a zero bisector or an undefined oriented fit.
    #[pyo3(signature = (*, positions, residue_indices=None))]
    fn compute(
        &self,
        positions: ArrayArg3<'_, f64>,
        residue_indices: Option<Vec<usize>>,
    ) -> Result<PyHelixGeometryResult> {
        Ok(self
            .inner
            .compute(HelixGeometryInput {
                positions: positions.as_array(),
                residue_indices: residue_indices.as_deref(),
            })?
            .into())
    }
}
described!(PyHelixGeometry, HelixGeometry);

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyHelixGeometry>()?;
    m.add_class::<PyHelixGeometryResult>()
}
