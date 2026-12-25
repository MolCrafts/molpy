//! Geometric hydrogen bonds (`molrs::compute::HBonds`): the bonds of every
//! frame, their presence series and per-frame networks.

use crate::array::{ArrayArg1, ArrayArg2, ArrayArg3};
use molrs::compute::{Compute, HBond, HBondCriterion, HBonds, HBondsInput, HBondsResult};
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::prelude::*;

use super::dynamics::PyPresence;
use super::error::Result;
use super::output::{ToPy, list, py_result};
use super::spec::described;
use crate::core::neighborlist::PyNeighbors;
use crate::core::topology::PyTopology;

py_result! {
    /// One hydrogen bond (``molrs::compute::HBond``): donor, hydrogen and
    /// acceptor indices, the D···A distance (Å) and the D–H···A angle (deg).
    PyHBond(HBond) as "HBond" { donor, hydrogen, acceptor, distance, angle }
}

impl ToPy for Vec<HBond> {
    fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        list(py, self)
    }
}

impl ToPy for Vec<Vec<HBond>> {
    fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        list(py, self)
    }
}

py_result! {
    /// The hydrogen bonds of every frame (``molrs::compute::HBondsResult``):
    /// ``per_frame[t]`` lists frame ``t``'s ``HBond``s, ``counts[t]`` their
    /// number.
    PyHBondsResult(HBondsResult) as "HBondsResult" { per_frame, counts, n_atoms }
}

#[pymethods]
impl PyHBondsResult {
    /// The (donor, acceptor) presence series, for ``Survival``; ``None`` when
    /// no bond is ever present.
    fn presence(&self) -> Option<PyPresence> {
        self.inner.presence().map(PyPresence::from)
    }

    /// The hydrogen-bond network component label of every atom in ``frame``.
    fn components<'py>(&self, py: Python<'py>, frame: usize) -> Result<Bound<'py, PyArray1<u32>>> {
        Ok(PyArray1::from_vec(py, self.inner.components(frame)?))
    }
}

/// Geometric hydrogen-bond detection, frame by frame
/// (``molrs::compute::HBonds``).
///
/// Parameters
/// ----------
/// dist_cutoff : float, optional
/// dist_kind : str, optional
///     ``"donor_acceptor"`` or ``"hydrogen_acceptor"``.
/// angle_cutoff : float, optional
/// donor_acceptor_margin : float, optional
///     The criterion fields; each ``None`` keeps the core default criterion.
///
/// ``compute(positions=, donors=, acceptors=, pairs=)``: a ``(T, N, 3)``
/// trajectory, ``(donor, hydrogen)`` index pairs, acceptor indices and one
/// ``Neighbors`` cross-query per frame (donor sites against acceptors).
#[pyclass(module = "molpy.compute", name = "HBonds", frozen)]
pub(crate) struct PyHBonds {
    inner: HBonds,
}

#[pymethods]
impl PyHBonds {
    /// Select hydrogens by strict mass and charge bounds.
    ///
    /// Args:
    ///     masses: Per-atom float64 masses in daltons.
    ///     charges: Per-atom float64 charges in elementary charges.
    ///     categories: Optional uint64 IDs. Include every member of a matching category.
    ///     min_mass: Exclusive lower mass bound.
    ///     max_mass: Exclusive upper mass bound.
    ///     min_charge: Exclusive lower charge bound.
    ///
    /// Returns:
    ///     Matching uint32 atom indices in ascending order.
    #[staticmethod]
    #[pyo3(
        signature = (masses, charges, *, categories=None, min_mass=HBonds::DEFAULT_MIN_MASS,
                     max_mass=HBonds::DEFAULT_MAX_MASS, min_charge=HBonds::DEFAULT_MIN_CHARGE),
        text_signature = "(masses, charges, *, categories=None, min_mass=0.9, max_mass=1.1, min_charge=0.3)"
    )]
    fn guess_hydrogens<'py>(
        py: Python<'py>,
        masses: ArrayArg1<'_, f64>,
        charges: ArrayArg1<'_, f64>,
        categories: Option<ArrayArg1<'_, u64>>,
        min_mass: f64,
        max_mass: f64,
        min_charge: f64,
    ) -> Result<Bound<'py, PyArray1<u32>>> {
        let sites = HBonds::guess_hydrogens(
            masses.as_array(),
            charges.as_array(),
            categories.as_ref().map(|ids| ids.as_array()),
            min_mass,
            max_mass,
            min_charge,
        )?;
        Ok(PyArray1::from_vec(py, sites))
    }

    /// Select acceptors below the charge threshold.
    ///
    /// Args:
    ///     charges: Per-atom float64 charges in elementary charges.
    ///     categories: Optional uint64 IDs. Include every member of a matching category.
    ///     max_charge: Exclusive upper charge bound.
    ///
    /// Returns:
    ///     Matching uint32 atom indices in ascending order.
    #[staticmethod]
    #[pyo3(
        signature = (charges, *, categories=None, max_charge=HBonds::DEFAULT_MAX_CHARGE),
        text_signature = "(charges, *, categories=None, max_charge=-0.5)"
    )]
    fn guess_acceptors<'py>(
        py: Python<'py>,
        charges: ArrayArg1<'_, f64>,
        categories: Option<ArrayArg1<'_, u64>>,
        max_charge: f64,
    ) -> Result<Bound<'py, PyArray1<u32>>> {
        let sites = HBonds::guess_acceptors(
            charges.as_array(),
            categories.as_ref().map(|ids| ids.as_array()),
            max_charge,
        )?;
        Ok(PyArray1::from_vec(py, sites))
    }

    /// Pair hydrogens with their lowest-index bonded partners.
    ///
    /// Args:
    ///     topology: Atom graph with at least one bond.
    ///     hydrogens: Ordered uint32 indices of bonded hydrogens.
    ///
    /// Returns:
    ///     A uint32 array of shape (H, 2) in donor, hydrogen order.
    #[staticmethod]
    fn donor_hydrogen_pairs<'py>(
        py: Python<'py>,
        topology: &PyTopology,
        hydrogens: ArrayArg1<'_, u32>,
    ) -> Result<Bound<'py, PyArray2<u32>>> {
        let pairs = HBonds::donor_hydrogen_pairs(&topology.inner, hydrogens.as_array())?;
        Ok(ndarray::Array2::from(pairs).into_pyarray(py))
    }

    #[new]
    #[pyo3(signature = (
        *,
        dist_cutoff = None,
        dist_kind = None,
        angle_cutoff = None,
        donor_acceptor_margin = None,
    ))]
    fn new(
        dist_cutoff: Option<f64>,
        dist_kind: Option<&str>,
        angle_cutoff: Option<f64>,
        donor_acceptor_margin: Option<f64>,
    ) -> Result<Self> {
        let mut criterion = HBondCriterion::default();
        if let Some(dist_cutoff) = dist_cutoff {
            criterion.dist_cutoff = dist_cutoff;
        }
        if let Some(dist_kind) = dist_kind {
            criterion.dist_kind = dist_kind.parse()?;
        }
        if let Some(angle_cutoff) = angle_cutoff {
            criterion.angle_cutoff = angle_cutoff;
        }
        if let Some(margin) = donor_acceptor_margin {
            criterion = criterion.with_donor_acceptor_margin(margin);
        }
        Ok(Self {
            inner: HBonds::new(criterion)?,
        })
    }

    #[pyo3(signature = (*, positions, donors, acceptors, pairs))]
    fn compute(
        &self,
        py: Python<'_>,
        positions: ArrayArg3<'_, f64>,
        donors: &Bound<'_, PyAny>,
        acceptors: Vec<u32>,
        pairs: Vec<PyRef<'_, PyNeighbors>>,
    ) -> Result<PyHBondsResult> {
        // Read donor_hydrogen_pairs output without creating Python objects per row.
        let donors: Vec<(u32, u32)> = if let Ok(array) = donors.extract::<ArrayArg2<'_, u32>>()
            && array.as_array().ncols() == 2
        {
            array
                .as_array()
                .outer_iter()
                .map(|row| (row[0], row[1]))
                .collect()
        } else {
            donors
                .extract::<Vec<[u32; 2]>>()?
                .into_iter()
                .map(|[d, h]| (d, h))
                .collect()
        };
        let pairs: Vec<_> = pairs.iter().map(|table| &table.inner).collect();
        let out = {
            let input = HBondsInput {
                positions: positions.as_array(),
                donors: &donors,
                acceptors: &acceptors,
                pairs: &pairs,
            };
            py.detach(|| self.inner.compute(input))
        }?;
        Ok(out.into())
    }
}

described!(PyHBonds, HBonds);

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyHBond>()?;
    m.add_class::<PyHBondsResult>()?;
    m.add_class::<PyHBonds>()?;
    Ok(())
}
