//! Local environments (`molrs::compute::environment`):
//! `BondOrientationalOrder`, `LocalDescriptors`, `LocalBondProjection`,
//! `EnvironmentMatch`, `AngularSeparationGlobal` and
//! `AngularSeparationNeighbor`.

use crate::array::ArrayArg2;
use molrs::compute::{
    AngularSeparationGlobal, AngularSeparationGlobalInput, AngularSeparationGlobalResult,
    AngularSeparationNeighbor, AngularSeparationNeighborInput, AngularSeparationNeighborResult,
    BondOrientationalOrder, BondOrientationalOrderInput, BondOrientationalOrderResult, Compute,
    EnvironmentMatch, EnvironmentMatchInput, EnvironmentMatchResult, LocalBondProjection,
    LocalBondProjectionInput, LocalBondProjectionResult, LocalDescriptors, LocalDescriptorsInput,
    LocalDescriptorsResult,
};
use numpy::PyArray2;
use pyo3::prelude::*;
use pyo3::types::PyComplex;

use super::error::Result;
use super::output::py_result;
use super::spec::described;
use crate::core::neighborlist::PyNeighbors;

py_result! {
    /// Environment clusters (``molrs::compute::EnvironmentMatchResult``); a
    /// partition.
    PyEnvironmentMatchResult(EnvironmentMatchResult) as "EnvironmentMatchResult" {
        cluster_idx, n_clusters, fingerprints
    }
}

py_result! {
    /// Per-bond spherical-harmonic descriptors
    /// (``molrs::compute::LocalDescriptorsResult``); a feature matrix.
    PyLocalDescriptorsResult(LocalDescriptorsResult) as "LocalDescriptorsResult" { l_max, n_sphs }
}

#[pymethods]
impl PyLocalDescriptorsResult {
    /// Read-only view of the ``(n_bonds, 2 * n_sphs)`` feature matrix, one row
    /// per bond with real and imaginary parts interleaved.
    #[getter]
    fn features(slf: Bound<'_, Self>) -> PyResult<Bound<'_, PyArray2<f64>>> {
        // SAFETY: NumPy retains the frozen result as its base. Its owned matrix
        // never moves or resizes, and Python gets no writable access.
        let matrix = slf.get().inner.features();
        let view = unsafe { PyArray2::borrow_from_array(matrix, slf.clone().into_any()) };
        view.call_method1("setflags", (false,))?;
        Ok(view)
    }

    /// The descriptor of bond ``pair`` at ``(l, m)``, or ``None`` out of range.
    fn descriptor<'py>(
        &self,
        py: Python<'py>,
        pair: usize,
        l: u32,
        m: i32,
    ) -> Option<Bound<'py, PyComplex>> {
        self.inner
            .descriptor(pair, l, m)
            .map(|z| PyComplex::from_doubles(py, z.re, z.im))
    }
}

py_result! {
    /// Bond counts and density (``bond_order``, bonds per steradian) on a
    /// ``(polar theta, azimuth phi)`` grid (``molrs::compute::BondOrientationalOrderResult``).
    PyBondOrientationalOrderResult(BondOrientationalOrderResult) as "BondOrientationalOrderResult" {
        bond_order, raw_counts, theta_edges, phi_edges
    }
}

py_result! {
    /// Both arrays have shape ``(n_pairs, n_axes)`` in neighbor table order.
    /// ``projections`` holds signed dot products. ``normed_projections`` divides
    /// them by bond length and contains NaN for zero-length bonds.
    PyLocalBondProjectionResult(LocalBondProjectionResult) as "LocalBondProjectionResult" {
        projections, normed_projections
    }
}

py_result! {
    /// Angles between query and reference orientations
    /// (``molrs::compute::AngularSeparationGlobalResult``).
    PyAngularSeparationGlobalResult(AngularSeparationGlobalResult) as "AngularSeparationGlobalResult" {
        angles
    }
}

py_result! {
    /// Angles between neighbouring orientations
    /// (``molrs::compute::AngularSeparationNeighborResult``).
    PyAngularSeparationNeighborResult(AngularSeparationNeighborResult) as "AngularSeparationNeighborResult" {
        angles
    }
}

/// Bond-orientational order diagram on a ``(theta, phi)`` grid
/// (``molrs::compute::BondOrientationalOrder``).
///
/// ``compute(neighbors=)``.
#[pyclass(module = "molpy.compute", name = "BondOrientationalOrder", frozen)]
pub(crate) struct PyBondOrientationalOrder {
    inner: BondOrientationalOrder,
}

#[pymethods]
impl PyBondOrientationalOrder {
    #[new]
    fn new(n_theta: usize, n_phi: usize) -> Result<Self> {
        Ok(Self {
            inner: BondOrientationalOrder::new(n_theta, n_phi)?,
        })
    }

    #[pyo3(signature = (*, neighbors))]
    fn compute(
        &self,
        py: Python<'_>,
        neighbors: PyRef<'_, PyNeighbors>,
    ) -> Result<PyBondOrientationalOrderResult> {
        let out = {
            let input = BondOrientationalOrderInput {
                neighbors: &neighbors.inner,
            };
            py.detach(|| self.inner.compute(input))
        }?;
        Ok(out.into())
    }
}

described!(PyBondOrientationalOrder, BondOrientationalOrder);

/// Spherical-harmonic descriptors of every bond up to ``l_max``
/// (``molrs::compute::LocalDescriptors``).
///
/// ``compute(neighbors=, orientations=None)``.
#[pyclass(module = "molpy.compute", name = "LocalDescriptors", frozen)]
pub(crate) struct PyLocalDescriptors {
    inner: LocalDescriptors,
}

#[pymethods]
impl PyLocalDescriptors {
    #[new]
    #[pyo3(signature = (l_max, *, mode = None, max_num_neighbors = None))]
    fn new(l_max: u32, mode: Option<&str>, max_num_neighbors: Option<usize>) -> Result<Self> {
        let mut inner = LocalDescriptors::new(l_max);
        if let Some(mode) = mode {
            inner = inner.with_mode(mode.parse()?);
        }
        if let Some(k) = max_num_neighbors {
            inner = inner.with_max_num_neighbors(k);
        }
        Ok(Self { inner })
    }

    #[pyo3(signature = (*, neighbors, orientations = None))]
    fn compute(
        &self,
        py: Python<'_>,
        neighbors: PyRef<'_, PyNeighbors>,
        orientations: Option<ArrayArg2<'_, f64>>,
    ) -> Result<PyLocalDescriptorsResult> {
        let out = {
            let input = LocalDescriptorsInput {
                neighbors: &neighbors.inner,
                orientations: orientations.as_ref().map(|q| q.as_array()),
            };
            py.detach(|| self.inner.compute(input))
        }?;
        Ok(out.into())
    }
}

described!(PyLocalDescriptors, LocalDescriptors);

/// Project directed bonds onto finite nonzero ``(M, 3)`` axes at their supplied scale.
/// Optional ``(n_points, 4)`` quaternions ``(w, x, y, z)`` express each bond
/// ``(i, j)`` in point ``j``'s frame. Omit them for lab coordinates.
///
/// ``compute(neighbors=, proj_vectors=, orientations=None)``.
#[pyclass(module = "molpy.compute", name = "LocalBondProjection", frozen)]
pub(crate) struct PyLocalBondProjection {
    inner: LocalBondProjection,
}

#[pymethods]
impl PyLocalBondProjection {
    #[new]
    fn new() -> Self {
        Self {
            inner: LocalBondProjection::new(),
        }
    }

    #[pyo3(signature = (*, neighbors, proj_vectors, orientations = None))]
    fn compute(
        &self,
        py: Python<'_>,
        neighbors: PyRef<'_, PyNeighbors>,
        proj_vectors: ArrayArg2<'_, f64>,
        orientations: Option<ArrayArg2<'_, f64>>,
    ) -> Result<PyLocalBondProjectionResult> {
        let out = {
            let input = LocalBondProjectionInput {
                neighbors: &neighbors.inner,
                proj_vectors: proj_vectors.as_array(),
                orientations: orientations.as_ref().map(|o| o.as_array()),
            };
            py.detach(|| self.inner.compute(input))
        }?;
        Ok(out.into())
    }
}

described!(PyLocalBondProjection, LocalBondProjection);

/// Cluster nonempty environments by one-to-one bond vector matches.
///
/// Args:
///     threshold: Every paired vector distance must be strictly below this value (Å).
///     registration: Fit a proper rotation about the origin per assignment (default False).
///     max_neighbors_for_registration: Refuse larger registered environments (default 8).
///
/// ``compute(neighbors=)`` returns the connected components as an ``EnvironmentMatchResult``.
#[pyclass(module = "molpy.compute", name = "EnvironmentMatch", frozen)]
pub(crate) struct PyEnvironmentMatch {
    inner: EnvironmentMatch,
}

#[pymethods]
impl PyEnvironmentMatch {
    #[new]
    #[pyo3(signature = (threshold, *, registration = None, max_neighbors_for_registration = None))]
    fn new(
        threshold: f64,
        registration: Option<bool>,
        max_neighbors_for_registration: Option<usize>,
    ) -> Result<Self> {
        let mut inner = EnvironmentMatch::new(threshold)?;
        if let Some(registration) = registration {
            inner = inner.with_registration(registration);
        }
        if let Some(n) = max_neighbors_for_registration {
            inner = inner.with_max_neighbors_for_registration(n)?;
        }
        Ok(Self { inner })
    }

    #[pyo3(signature = (*, neighbors))]
    fn compute(
        &self,
        py: Python<'_>,
        neighbors: PyRef<'_, PyNeighbors>,
    ) -> Result<PyEnvironmentMatchResult> {
        let out = {
            let input = EnvironmentMatchInput {
                neighbors: &neighbors.inner,
            };
            py.detach(|| self.inner.compute(input))
        }?;
        Ok(out.into())
    }
}

described!(PyEnvironmentMatch, EnvironmentMatch);

/// Angles between ``(N, 4)`` query quaternions and ``(M, 4)`` reference ones
/// (``molrs::compute::AngularSeparationGlobal``).
///
/// ``compute(query=, reference=)``.
#[pyclass(module = "molpy.compute", name = "AngularSeparationGlobal", frozen)]
pub(crate) struct PyAngularSeparationGlobal {
    inner: AngularSeparationGlobal,
}

#[pymethods]
impl PyAngularSeparationGlobal {
    #[new]
    #[pyo3(signature = (*, equivalent_orientations = None))]
    fn new(equivalent_orientations: Option<bool>) -> Self {
        let mut inner = AngularSeparationGlobal::new();
        if let Some(on) = equivalent_orientations {
            inner = inner.with_equivalent_orientations(on);
        }
        Self { inner }
    }

    #[pyo3(signature = (*, query, reference))]
    fn compute(
        &self,
        py: Python<'_>,
        query: ArrayArg2<'_, f64>,
        reference: ArrayArg2<'_, f64>,
    ) -> Result<PyAngularSeparationGlobalResult> {
        let out = {
            let input = AngularSeparationGlobalInput {
                query: query.as_array(),
                reference: reference.as_array(),
            };
            py.detach(|| self.inner.compute(input))
        }?;
        Ok(out.into())
    }
}

described!(PyAngularSeparationGlobal, AngularSeparationGlobal);

/// Angles between the orientations of neighbouring particles
/// (``molrs::compute::AngularSeparationNeighbor``).
///
/// ``compute(neighbors=, query_orientations=, point_orientations=)``.
#[pyclass(module = "molpy.compute", name = "AngularSeparationNeighbor", frozen)]
pub(crate) struct PyAngularSeparationNeighbor {
    inner: AngularSeparationNeighbor,
}

#[pymethods]
impl PyAngularSeparationNeighbor {
    #[new]
    #[pyo3(signature = (*, equivalent_orientations = None))]
    fn new(equivalent_orientations: Option<bool>) -> Self {
        let mut inner = AngularSeparationNeighbor::new();
        if let Some(on) = equivalent_orientations {
            inner = inner.with_equivalent_orientations(on);
        }
        Self { inner }
    }

    #[pyo3(signature = (*, neighbors, query_orientations, point_orientations))]
    fn compute(
        &self,
        py: Python<'_>,
        neighbors: PyRef<'_, PyNeighbors>,
        query_orientations: ArrayArg2<'_, f64>,
        point_orientations: ArrayArg2<'_, f64>,
    ) -> Result<PyAngularSeparationNeighborResult> {
        let out = {
            let input = AngularSeparationNeighborInput {
                neighbors: &neighbors.inner,
                query_orientations: query_orientations.as_array(),
                point_orientations: point_orientations.as_array(),
            };
            py.detach(|| self.inner.compute(input))
        }?;
        Ok(out.into())
    }
}

described!(PyAngularSeparationNeighbor, AngularSeparationNeighbor);

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyEnvironmentMatchResult>()?;
    m.add_class::<PyLocalDescriptorsResult>()?;
    m.add_class::<PyBondOrientationalOrderResult>()?;
    m.add_class::<PyLocalBondProjectionResult>()?;
    m.add_class::<PyAngularSeparationGlobalResult>()?;
    m.add_class::<PyAngularSeparationNeighborResult>()?;
    m.add_class::<PyBondOrientationalOrder>()?;
    m.add_class::<PyLocalDescriptors>()?;
    m.add_class::<PyLocalBondProjection>()?;
    m.add_class::<PyEnvironmentMatch>()?;
    m.add_class::<PyAngularSeparationGlobal>()?;
    m.add_class::<PyAngularSeparationNeighbor>()?;
    Ok(())
}
