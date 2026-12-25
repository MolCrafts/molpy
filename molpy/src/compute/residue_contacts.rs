//! Topology-based residue distances.
use molrs::compute::{Compute, ResidueContacts, ResidueContactsInput, ResidueContactsResult};
use pyo3::prelude::*;

use super::args;
use super::error::Result;
use super::output::py_result;
use super::spec::described;
use crate::array::ArrayArg3;
use crate::core::frame::FrameArg;
use crate::core::simbox::PyBox;

py_result! {
    /// Distances (Å) by frame and retained residue pair, with candidate and atom masks.
    PyResidueContactsResult(ResidueContactsResult) as "ResidueContactsResult" {
        distances, residue_pairs, retained, selected
    }
}

/// Reduce inter-residue distances over selected atom pairs.
///
/// Args:
///     scheme: ca, closest, closest-heavy (default), sidechain or sidechain-heavy.
///     ignore_nonprotein: Require CA names for automatic pairs (default true).
///     soft_min_beta: Positive length in Å, or None for the hard minimum.
#[pyclass(module = "molpy.compute", name = "ResidueContacts", frozen)]
pub(crate) struct PyResidueContacts {
    inner: ResidueContacts,
}

#[pymethods]
impl PyResidueContacts {
    #[new]
    #[pyo3(signature = (*, scheme=None, ignore_nonprotein=None, soft_min_beta=None))]
    fn new(
        scheme: Option<&str>,
        ignore_nonprotein: Option<bool>,
        soft_min_beta: Option<f64>,
    ) -> Result<Self> {
        Ok(Self {
            inner: ResidueContacts::new(
                scheme
                    .map(str::parse)
                    .transpose()?
                    .unwrap_or(ResidueContacts::DEFAULT_SCHEME),
                ignore_nonprotein.unwrap_or(ResidueContacts::DEFAULT_IGNORE_NONPROTEIN),
                soft_min_beta,
            )?,
        })
    }

    /// Measure each pair in every frame.
    ///
    /// Args:
    ///     topology: Frame containing atom metadata.
    ///     positions: (T, N, 3) coordinates in Å.
    ///     residue_pairs: Ordered hierarchy index pairs, or None for automatic selection.
    ///     boxes: One box per frame, omitted for free boundaries.
    ///     protein: Per-residue flags for side-chain schemes only.
    ///
    /// Returns:
    ///     ResidueContactsResult with distances, residue_pairs, retained and selected.
    #[pyo3(signature = (*, topology, positions, residue_pairs=None, boxes=None, protein=None))]
    fn compute(
        &self,
        topology: FrameArg<'_>,
        positions: ArrayArg3<'_, f64>,
        residue_pairs: Option<Vec<[usize; 2]>>,
        boxes: Option<Vec<PyRef<'_, PyBox>>>,
        protein: Option<Vec<bool>>,
    ) -> Result<PyResidueContactsResult> {
        let boxes = boxes.as_deref().map(args::boxes);
        let positions = positions.as_array();
        let out = topology.with_frame(|topology| {
            self.inner.compute(ResidueContactsInput {
                topology,
                positions,
                residue_pairs: residue_pairs.as_deref(),
                boxes: boxes.as_deref(),
                protein: protein.as_deref(),
            })
        })??;
        Ok(out.into())
    }
}

described!(PyResidueContacts, ResidueContacts);

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyResidueContactsResult>()?;
    m.add_class::<PyResidueContacts>()
}
