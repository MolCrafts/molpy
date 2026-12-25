//! Nonperiodic solvent-accessible areas.

use molrs::compute::{Compute, Sasa, SasaInput, SasaResult};
use pyo3::prelude::*;

use super::error::Result;
use super::output::py_result;
use super::spec::described;
use crate::array::{ArrayArg1, ArrayArg2};

py_result! {
    /// Areas in Å² (−1 for excluded groups), atom mapping, exposed sample
    /// counts and the boolean atom selection.
    PySasaResult(SasaResult) as "SasaResult" {
        areas,
        mapping,
        n_exposed,
        selection,
    }
}

/// Nonperiodic Shrake–Rupley solvent-accessible surface area.
///
/// Args:
///     probe_radius: Probe radius in Å (default 1.4).
///     n_sphere_points: Samples per atom (default 960).
#[pyclass(module = "molpy.compute", name = "Sasa", frozen)]
pub(crate) struct PySasa {
    inner: Sasa,
}

#[pymethods]
impl PySasa {
    #[new]
    #[pyo3(signature = (*, probe_radius = None, n_sphere_points = None))]
    fn new(probe_radius: Option<f64>, n_sphere_points: Option<usize>) -> Result<Self> {
        Ok(Self {
            inner: Sasa::new(
                probe_radius.unwrap_or(Sasa::DEFAULT_PROBE_RADIUS),
                n_sphere_points.unwrap_or(Sasa::DEFAULT_N_SPHERE_POINTS),
            )?,
        })
    }

    /// Sample one snapshot. All atoms can occlude selected atoms.
    ///
    /// Args:
    ///     positions: Cartesian coordinates in Å, shape (N, 3).
    ///     radii: Van der Waals radii in Å, shape (N,).
    ///     residues: Dense zero-based residue indices, one per atom.
    ///         Omit for atom areas.
    ///     selection: Boolean atom mask. Omit to include all atoms.
    ///
    /// Returns:
    ///     Areas in Å² and per-atom sampling details.
    #[pyo3(signature = (*, positions, radii, residues=None, selection=None))]
    fn compute(
        &self,
        py: Python<'_>,
        positions: ArrayArg2<'_, f64>,
        radii: ArrayArg1<'_, f64>,
        residues: Option<Vec<usize>>,
        selection: Option<ArrayArg1<'_, bool>>,
    ) -> Result<PySasaResult> {
        let selection = selection.map(|mask| mask.as_array().to_vec());
        let input = SasaInput {
            positions: positions.as_array(),
            radii: radii.as_array(),
            residues: residues.as_deref(),
            selection: selection.as_deref(),
        };
        Ok(py.detach(|| self.inner.compute(input))?.into())
    }
}

described!(PySasa, Sasa);

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySasaResult>()?;
    m.add_class::<PySasa>()
}
