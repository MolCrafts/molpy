//! Ring facts (`molrs::perceive::perceive_rings`): [`PyRingSet`] reports the SSSR
//! rings of a molecule and the systems they fuse into, without touching it.

use molrs::core::NodeId;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use crate::core::graph_views::{Leaf, PyNodeRef};
use crate::core::molgraph::PyAtomistic;

/// The ring facts of a molecule: SSSR rings and the systems they fuse into.
///
/// Returned by :func:`perceive_rings`, which runs the perception once; every
/// method reads the result. Atoms are the molecule's own views: a ring is a
/// list of :class:`~molpy.core.Atom`, and an atom argument must be an atom
/// of that molecule.
///
/// Not to be confused with :func:`assign_rings`, which answers a
/// different question — it *decorates* the graph with ring flags, in place.
/// This type *reports*, and never touches the molecule.
///
/// Examples
/// --------
/// >>> rings = molpy.perceive.perceive_rings(molpy.io.smiles.read_smiles("c1ccccc1").to_atomistic())
/// >>> rings.n_rings()
/// 1
/// >>> rings.ring_sizes()
/// [6]
#[pyclass(module = "molpy.perceive", name = "RingSet", subclass)]
pub struct PyRingSet {
    inner: molrs::perceive::RingSet,
    /// The molecule the rings were perceived on: the world of every view.
    mol: Py<PyAtomistic>,
}

impl PyRingSet {
    /// `groups` as views on the perceived molecule.
    fn views<'py>(
        &self,
        py: Python<'py>,
        groups: &[Vec<NodeId>],
    ) -> PyResult<Vec<Vec<Bound<'py, PyAny>>>> {
        let leaf = Leaf::of(self.mol.bind(py).as_any())?;
        groups
            .iter()
            .map(|group| super::atom_views(&leaf, group))
            .collect()
    }

    /// The node `atom` names, checked to be an atom of the perceived molecule.
    fn own(&self, atom: &Bound<'_, PyNodeRef>) -> PyResult<NodeId> {
        Leaf::of(self.mol.bind(atom.py()).as_any())?.own_node(atom)
    }
}

#[pymethods]
impl PyRingSet {
    /// Distinct ring sizes at each atom in the molecule's row order.
    ///
    /// Returns:
    ///     Sorted sizes for each atom. Acyclic atoms have an empty list.
    fn atom_ring_sizes(&self, py: Python<'_>) -> PyResult<Vec<Vec<usize>>> {
        let mol = self.mol.bind(py).try_borrow()?;
        Ok(mol
            .core()
            .atom_ids()
            .map(|id| self.inner.atom_ring_sizes(id))
            .collect())
    }

    /// Minimum ring size containing each consecutive path in a single ring.
    ///
    /// Args:
    ///     max_atoms: Maximum number of distinct atoms along a path.
    ///
    /// Returns:
    ///     Sizes keyed by tuples of atom rows in both directions. Lengths
    ///     two, three and four describe bonds, angles and proper torsions.
    ///
    /// Raises:
    ///     ValueError: A bound below two or a removed ring atom.
    fn path_ring_sizes<'py>(
        &self,
        py: Python<'py>,
        max_atoms: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        let mol = self.mol.bind(py).try_borrow()?;
        let atoms = mol.core().atom_table();
        let result = PyDict::new(py);
        let paths = self
            .inner
            .path_ring_sizes(max_atoms)
            .map_err(crate::error::py_value_err)?;
        let mut rows = Vec::with_capacity(paths.len());
        for (path, size) in paths {
            let indices = path
                .into_iter()
                .map(|id| {
                    atoms.row(id).ok_or_else(|| {
                        pyo3::exceptions::PyValueError::new_err("ring atom no longer exists")
                    })
                })
                .collect::<PyResult<Vec<_>>>()?;
            rows.push((indices, size));
        }
        rows.sort_unstable();
        for (indices, size) in rows {
            result.set_item(PyTuple::new(py, indices)?, size)?;
        }
        Ok(result)
    }

    /// Every ring, as the atoms of a closed path.
    fn rings<'py>(&self, py: Python<'py>) -> PyResult<Vec<Vec<Bound<'py, PyAny>>>> {
        self.views(py, self.inner.rings())
    }

    /// Number of rings.
    fn n_rings(&self) -> usize {
        self.inner.n_rings()
    }

    /// Atom count of every ring, ascending.
    fn ring_sizes(&self) -> Vec<usize> {
        self.inner.ring_sizes()
    }

    /// Rings that share at least one atom, unioned: benzene → one system of 6,
    /// naphthalene → one of 10, biphenyl → two of 6.
    fn ring_systems<'py>(&self, py: Python<'py>) -> PyResult<Vec<Vec<Bound<'py, PyAny>>>> {
        self.views(py, &self.inner.ring_systems())
    }

    /// Atom count of the largest fused / bridged ring system (naphthalene →
    /// 10); ``0`` for an acyclic molecule.
    fn max_ring_system_size(&self) -> usize {
        self.inner.max_ring_system_size()
    }

    /// Whether `atom` belongs to any ring.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If `atom` is not an atom of the perceived molecule.
    fn is_atom_in_ring(&self, atom: &Bound<'_, PyNodeRef>) -> PyResult<bool> {
        Ok(self.inner.is_atom_in_ring(self.own(atom)?))
    }

    /// Number of rings containing `atom`.
    fn n_atom_rings(&self, atom: &Bound<'_, PyNodeRef>) -> PyResult<usize> {
        Ok(self.inner.n_atom_rings(self.own(atom)?))
    }

    /// Size of the smallest ring containing `atom`, or ``None``.
    fn smallest_ring_containing_atom(
        &self,
        atom: &Bound<'_, PyNodeRef>,
    ) -> PyResult<Option<usize>> {
        Ok(self.inner.smallest_ring_containing_atom(self.own(atom)?))
    }

    fn __repr__(&self) -> String {
        format!(
            "RingSet(n_rings={}, sizes={:?})",
            self.inner.n_rings(),
            self.inner.ring_sizes()
        )
    }
}

/// Perceive the rings of ``mol`` (SSSR / minimum cycle basis) as a
/// :class:`RingSet` side table — a query: ``mol`` is left untouched.
#[pyfunction(name = "perceive_rings")]
pub(super) fn perceive_rings_py(mol: &Bound<'_, PyAtomistic>) -> PyResult<PyRingSet> {
    Ok(PyRingSet {
        inner: molrs::perceive::perceive_rings(mol.try_borrow()?.core()),
        mol: mol.clone().unbind(),
    })
}

/// The union of minimum cycle bases, including symmetry-related alternatives.
#[pyfunction]
pub(super) fn perceive_relevant_rings(mol: &Bound<'_, PyAtomistic>) -> PyResult<PyRingSet> {
    Ok(PyRingSet {
        inner: molrs::perceive::perceive_relevant_rings(mol.try_borrow()?.core()),
        mol: mol.clone().unbind(),
    })
}

type SignatureRows = (Vec<(u8, i32, bool)>, Vec<(usize, usize, u32)>);

/// Canonical labels and edges of the ring and linker scaffold.
///
/// Args:
///     mol: Molecular graph with aromaticity assigned.
///     acyclic_heavy: For an empty scaffold, use the non-hydrogen atoms.
///         Retain every atom of a hydrogen-only graph in this mode.
///
/// Returns:
///     Atom tuples (atomic number, formal charge, aromatic flag) and
///     sorted bond tuples (lower row, upper row, bond class). Atom maps,
///     stereo, isotope labels and the aromatic Kekulé phase are ignored.
///
/// Raises:
///     ValueError: Invalid scaffold, atom properties or bond class.
#[pyfunction(signature=(mol, *, acyclic_heavy=false))]
pub(super) fn perceive_scaffold_signature(
    mol: &PyAtomistic,
    acyclic_heavy: bool,
) -> PyResult<SignatureRows> {
    molrs::perceive::perceive_scaffold_signature(mol.core(), acyclic_heavy)
        .map(|key| (key.atoms, key.bonds))
        .map_err(crate::error::molrs_error_to_pyerr)
}

/// The Bemis–Murcko ring and linker scaffold, as views on the input molecule.
#[pyfunction]
pub(super) fn perceive_scaffold<'py>(
    mol: &Bound<'py, PyAtomistic>,
) -> PyResult<Vec<Bound<'py, PyAny>>> {
    let ids = molrs::perceive::perceive_scaffold(mol.try_borrow()?.core());
    super::atom_views(&Leaf::of(mol.as_any())?, &ids)
}
