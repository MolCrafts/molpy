//! Bond and atom side tables. Each query preserves the graph's live row order.

use molrs::perceive::{self, Hybridization, RingBasis};
use numpy::{IntoPyArray, PyArray2};
use pyo3::prelude::*;

use crate::core::molgraph::PyAtomistic;
use crate::error::molrs_error_to_pyerr;

/// Orbital hybridization of a perceived atom.
#[pyclass(
    module = "molpy.perceive",
    name = "Hybridization",
    eq,
    frozen,
    hash,
    from_py_object
)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PyHybridization {
    S,
    Sp,
    Sp2,
    Sp3,
    Sp3d,
    Sp3d2,
    Other,
}

impl From<Hybridization> for PyHybridization {
    fn from(value: Hybridization) -> Self {
        match value {
            Hybridization::S => Self::S,
            Hybridization::Sp => Self::Sp,
            Hybridization::Sp2 => Self::Sp2,
            Hybridization::Sp3 => Self::Sp3,
            Hybridization::Sp3d => Self::Sp3d,
            Hybridization::Sp3d2 => Self::Sp3d2,
            Hybridization::Other => Self::Other,
        }
    }
}

/// Perceive local atom features in the current atom-table order.
///
/// Args:
///     mol: Molecular graph with aromaticity assigned.
///     elements: Distinct atomic numbers in the desired column order.
///     ring_sizes: Distinct ring sizes to flag, each at least three.
///     degree_scale: Positive multiplier for degree and explicit hydrogen count.
///     ring_basis: "relevant" for the union of all minimum cycle bases,
///         "minimum" for a single basis with input-order tie breaking.
///
/// Returns:
///     Float64 rows of element indicators, formal charge, degree, explicit
///     hydrogen count, aromatic and ring flags, requested ring-size flags
///     and sp, sp² and sp³ indicators.
///
/// Raises:
///     ValueError: Invalid vocabulary, missing element, invalid basis, scale or atom flags.
#[pyfunction(signature=(mol, elements, *, ring_sizes=None, degree_scale=1.0, ring_basis="relevant"))]
fn perceive_atom_features<'py>(
    py: Python<'py>,
    mol: &PyAtomistic,
    elements: Vec<u8>,
    ring_sizes: Option<Vec<usize>>,
    degree_scale: f64,
    ring_basis: &str,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let basis = match ring_basis {
        "relevant" => RingBasis::Relevant,
        "minimum" => RingBasis::Minimum,
        _ => {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "ring_basis must be 'relevant' or 'minimum'",
            ));
        }
    };
    perceive::perceive_atom_features(
        mol.core(),
        &elements,
        ring_sizes.as_deref().unwrap_or_default(),
        degree_scale,
        basis,
    )
    .map(|a| a.into_pyarray(py))
    .map_err(molrs_error_to_pyerr)
}

/// Perceive bond-class, conjugation and ring indicators.
///
/// Args:
///     mol: Molecular graph with aromaticity assigned.
///
/// Returns:
///     Float64 columns for single, double, triple, aromatic, conjugated
///     and ring bonds in bond-table order.
///
/// Raises:
///     ValueError: A bond has no assigned class.
#[pyfunction]
fn perceive_bond_features<'py>(
    py: Python<'py>,
    mol: &PyAtomistic,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    perceive::perceive_bond_features(mol.core())
        .map(|a| a.into_pyarray(py))
        .map_err(molrs_error_to_pyerr)
}

/// Return the hybridization of every atom in atom-table order.
#[pyfunction]
fn perceive_hybridizations(mol: &PyAtomistic) -> Vec<PyHybridization> {
    perceive::perceive_hybridizations(mol.core())
        .into_iter()
        .map(Into::into)
        .collect()
}

/// Return conjugation flags in bond-table order, including aromatic bonds.
#[pyfunction]
fn perceive_conjugated_bonds(mol: &PyAtomistic) -> Vec<bool> {
    perceive::perceive_conjugated_bonds(mol.core())
}

/// Return the first row of each atom's isotope-sensitive connectivity class.
/// The partition ignores charges, atom map numbers and bond orders.
#[pyfunction]
fn perceive_symmetry_classes(mol: &PyAtomistic) -> Vec<usize> {
    perceive::perceive_symmetry_classes(mol.core())
}

/// Rank atom environments independently of atom and bond row order.
///
/// Args:
///     mol: Molecular graph. Use explicit hydrogen atoms for explicit-degree ranks.
///
/// Returns:
///     Dense zero-based ranks in atom-table order. The ordering uses degree,
///     element, isotope, declared hydrogen count and neighbouring ranks.
///     Ring-bond counts refine remaining ties. Charges, bond classes, stereo
///     and atom maps are ignored.
#[pyfunction]
fn perceive_symmetry_ranks(mol: &PyAtomistic) -> Vec<usize> {
    perceive::perceive_symmetry_ranks(mol.core())
}

/// Return the first row of each atom's class, respecting formal charges and bond classes.
#[pyfunction]
fn perceive_chemical_classes(mol: &PyAtomistic) -> Vec<usize> {
    perceive::perceive_chemical_classes(mol.core())
}

/// Sum localized bond numbers in atom-table order.
///
/// Args:
///     mol: Molecular graph. Only drawn bonds contribute.
///
/// Returns:
///     An integer for each atom, or None for an unlocalized incident bond.
#[pyfunction]
fn perceive_explicit_valences(mol: &PyAtomistic) -> Vec<Option<i32>> {
    perceive::perceive_explicit_valences(mol.core())
}

/// Return each atom's drawn valence deficit, or None if a bond is not localized
/// or the charge-adjusted element has no valence model.
#[pyfunction]
fn perceive_valence_deficits(mol: &PyAtomistic) -> Vec<Option<i32>> {
    perceive::perceive_valence_deficits(mol.core())
}

/// Count undrawn hydrogens in atom-table order. A bracket count takes precedence.
#[pyfunction]
fn perceive_implicit_hydrogens(mol: &PyAtomistic) -> Vec<Option<u32>> {
    let graph = mol.core();
    graph
        .atom_ids()
        .map(|id| perceive::n_implicit_hydrogens(graph, id))
        .collect()
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyHybridization>()?;
    for f in [
        wrap_pyfunction!(perceive_atom_features, m)?,
        wrap_pyfunction!(perceive_bond_features, m)?,
        wrap_pyfunction!(perceive_hybridizations, m)?,
        wrap_pyfunction!(perceive_conjugated_bonds, m)?,
        wrap_pyfunction!(perceive_symmetry_classes, m)?,
        wrap_pyfunction!(perceive_symmetry_ranks, m)?,
        wrap_pyfunction!(perceive_chemical_classes, m)?,
        wrap_pyfunction!(perceive_explicit_valences, m)?,
        wrap_pyfunction!(perceive_valence_deficits, m)?,
        wrap_pyfunction!(perceive_implicit_hydrogens, m)?,
    ] {
        crate::add_function(m, "molpy.perceive", f)?;
    }
    Ok(())
}
