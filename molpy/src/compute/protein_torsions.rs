//! Topology-resolved backbone and side-chain torsions.
use molrs::compute::{Compute, ProteinTorsions, ProteinTorsionsInput, ProteinTorsionsResult};
use pyo3::prelude::*;

use super::args;
use super::error::Result;
use super::output::py_result;
use super::spec::described;
use crate::array::ArrayArg3;
use crate::core::simbox::PyBox;

py_result! {
    /// Atom quartets, global residue ordinals and frame-major signed radians.
    PyProteinTorsionsResult(ProteinTorsionsResult) as "ProteinTorsionsResult" { quartets, residues, angles }
}

/// Resolve and measure backbone or side-chain torsions.
///
/// Args:
///     family: One of phi, psi, omega, chi1 through chi5, or janin.
#[pyclass(module = "molpy.compute", name = "ProteinTorsions", frozen)]
struct PyProteinTorsions {
    inner: ProteinTorsions,
}

#[pymethods]
impl PyProteinTorsions {
    #[new]
    fn new(family: &str) -> Result<Self> {
        Ok(Self {
            inner: ProteinTorsions::new(family.parse()?),
        })
    }

    /// Measure all complete matches in topology order.
    ///
    /// Args:
    ///     atom_names: Exact atom labels in coordinate order.
    ///     atom_residues: Zero-based global residue row per atom.
    ///     residue_names: One label per residue.
    ///     residue_chains: Ordered chain ordinals per residue.
    ///     positions: Coordinates shaped (frames, atoms, 3).
    ///     boxes: Optional simulation box for each frame.
    ///
    /// Returns:
    ///     ProteinTorsionsResult with one angle column per quartet.
    ///     Janin pairs occupy consecutive chi1, chi2 columns.
    #[pyo3(signature=(*, atom_names, atom_residues, residue_names, residue_chains, positions, boxes=None))]
    fn compute(
        &self,
        atom_names: Vec<String>,
        atom_residues: Vec<usize>,
        residue_names: Vec<String>,
        residue_chains: Vec<usize>,
        positions: ArrayArg3<'_, f64>,
        boxes: Option<Vec<PyRef<'_, PyBox>>>,
    ) -> Result<PyProteinTorsionsResult> {
        let boxes = boxes.as_deref().map(args::boxes);
        Ok(self
            .inner
            .compute(ProteinTorsionsInput {
                atom_names: &atom_names,
                atom_residues: &atom_residues,
                residue_names: &residue_names,
                residue_chains: &residue_chains,
                positions: positions.as_array(),
                boxes: boxes.as_deref(),
            })?
            .into())
    }
}
described!(PyProteinTorsions, ProteinTorsions);

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyProteinTorsions>()?;
    m.add_class::<PyProteinTorsionsResult>()
}
