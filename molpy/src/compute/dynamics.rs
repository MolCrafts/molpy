//! Pair dynamics (`molrs::compute::dynamics`): `PairPresence` (which pairs
//! are bound at each frame, with hysteresis) and the van Hove correlation
//! `VanHove`; the `Presence` series `Survival` consumes.

use crate::array::ArrayArg3;
use molrs::compute::{
    Accumulate, Compute, ContactFrame, ContactSurvival, ContactSurvivalAccumulator,
    CoordinationEnvironment, CoordinationEnvironmentInput, CoordinationEnvironmentResult,
    PairPresence, PairPresenceInput, Presence, SiteExchange, SiteExchangeInput, SiteExchangeResult,
    Stream, VanHove, VanHoveInput, VanHoveResult,
};
use ndarray::Array2;
use pyo3::prelude::*;

use super::args::{self, PairSourceArg};
use super::error::Result;
use super::output::{ToPy, py_result};
use super::spec::described;
use super::values::PyAxis;
use crate::core::simbox::PyBox;

/// A list of index pairs is an ``(n, 2)`` uint32 array.
impl ToPy for Vec<(u32, u32)> {
    fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let flat: Vec<u32> = self.iter().flat_map(|&(i, j)| [i, j]).collect();
        Array2::from_shape_vec((self.len(), 2), flat)
            .expect("two columns per pair")
            .to_py(py)
    }
}

py_result! {
    /// A presence series (``molrs::compute::Presence``): ``values[t, k]`` is
    /// 1 when pair ``pairs[k]`` is present at frame ``t``. Pass ``values`` to
    /// ``Survival`` as its ``presence``.
    PyPresence(Presence) as "Presence" { pairs, values }
}

py_result! {
    /// The self and distinct van Hove functions at each lag
    /// (``molrs::compute::VanHoveResult``).
    PyVanHoveResult(VanHoveResult) as "VanHoveResult" {
        r_edges,
        r_centers,
        lags,
        g_self,
        g_distinct,
        dr,
    }
}

/// Pair presence with hysteresis over frames
/// (``molrs::compute::PairPresence``): a pair enters at distance ``≤ r0`` and
/// stays while within ``r1``.
///
/// Parameters
/// ----------
/// r0 : float
/// exclude_self : bool
///     Drop ``i == j`` pairs.
/// r1 : float, optional
///     The exit distance (``≥ r0``).
///
/// ``compute(frames=)`` takes one pair source (``Neighbors`` or
/// ``NeighborList``) per frame and returns a ``Presence``, or ``None`` when no
/// pair is ever present.
#[pyclass(module = "molpy.compute", name = "PairPresence", frozen)]
pub(crate) struct PyPairPresence {
    inner: PairPresence,
}

#[pymethods]
impl PyPairPresence {
    #[new]
    #[pyo3(signature = (r0, exclude_self, *, r1 = None))]
    fn new(r0: f64, exclude_self: bool, r1: Option<f64>) -> Result<Self> {
        let mut inner = PairPresence::new(r0, exclude_self)?;
        if let Some(r1) = r1 {
            inner = inner.with_r1(r1)?;
        }
        Ok(Self { inner })
    }

    #[pyo3(signature = (*, frames))]
    fn compute(&self, py: Python<'_>, frames: Vec<Bound<'_, PyAny>>) -> Result<Option<PyPresence>> {
        let frames = PairSourceArg::extract_all(&frames)?;
        let frames = args::sources(&frames)?;
        let out = {
            let input = PairPresenceInput { frames: &frames };
            py.detach(|| self.inner.compute(input))
        }?;
        Ok(out.map(PyPresence::from))
    }
}

described!(PyPairPresence, PairPresence);

/// The van Hove correlation G(r, t) over a trajectory
/// (``molrs::compute::VanHove``).
///
/// Parameters
/// ----------
/// axis : Axis
///     The distance bins.
/// lags : list[int]
///     The lags, in frames.
/// origins : str, optional
///     ``"all"`` or ``"first"``.
/// stride : int, optional
///     Origin stride.
/// upper_edge : str, optional
///     ``"open"`` (half-open bins) or ``"closed"`` (``r_max`` in the last
///     bin).
///
/// ``compute(positions=, boxes=)``: an unwrapped ``(T, N, 3)`` trajectory
/// and one box per frame.
#[pyclass(module = "molpy.compute", name = "VanHove", frozen)]
pub(crate) struct PyVanHove {
    inner: VanHove,
}

#[pymethods]
impl PyVanHove {
    #[new]
    #[pyo3(signature = (axis, lags, *, origins = None, stride = None, upper_edge = None))]
    fn new(
        axis: PyRef<'_, PyAxis>,
        lags: Vec<usize>,
        origins: Option<&str>,
        stride: Option<usize>,
        upper_edge: Option<&str>,
    ) -> Result<Self> {
        let mut inner = VanHove::new(axis.inner, lags)?;
        if let Some(origins) = origins {
            inner = inner.with_origins(origins.parse()?)?;
        }
        if let Some(stride) = stride {
            inner = inner.with_stride(stride)?;
        }
        if let Some(upper_edge) = upper_edge {
            inner = inner.with_upper_edge(upper_edge.parse()?);
        }
        Ok(Self { inner })
    }

    #[pyo3(signature = (*, positions, boxes))]
    fn compute(
        &self,
        py: Python<'_>,
        positions: ArrayArg3<'_, f64>,
        boxes: Vec<PyRef<'_, PyBox>>,
    ) -> Result<PyVanHoveResult> {
        let boxes = args::boxes(&boxes);
        let out = {
            let input = VanHoveInput {
                positions: positions.as_array(),
                boxes: &boxes,
            };
            py.detach(|| self.inner.compute(input))
        }?;
        Ok(out.into())
    }
}

described!(PyVanHove, VanHove);

/// Continuous pair survival, conditioned on fully observed occupied origins.
///
/// Args:
///     cutoff: Strict upper bound on the pair separation.
///     max_lag: Largest lag in frames, inclusive.
#[pyclass(module = "molpy.compute", name = "ContactSurvival", frozen)]
struct PyContactSurvival {
    inner: ContactSurvival,
}
#[pymethods]
impl PyContactSurvival {
    #[new]
    fn new(cutoff: f64, max_lag: usize) -> Result<Self> {
        Ok(Self {
            inner: ContactSurvival::new(cutoff, max_lag)?,
        })
    }
    /// Start an independent block with no active contacts.
    fn accumulator(&self) -> PyContactSurvivalAccumulator {
        PyContactSurvivalAccumulator {
            inner: self.inner.accumulator(),
        }
    }
}
described!(PyContactSurvival, ContactSurvival);

/// Active contacts and capped age counts.
#[pyclass(module = "molpy.compute", name = "ContactSurvivalAccumulator")]
struct PyContactSurvivalAccumulator {
    inner: ContactSurvivalAccumulator,
}
#[pymethods]
impl PyContactSurvivalAccumulator {
    /// Add one neighbor table with stable indices and squared separations.
    #[pyo3(signature=(pairs,*,dt))]
    fn push(&mut self, pairs: &Bound<'_, PyAny>, dt: f64) -> Result<()> {
        let source = PairSourceArg::extract(pairs)?;
        self.inner.push(ContactFrame {
            pairs: source.source()?,
            dt,
        })?;
        Ok(())
    }
    /// Return a single-channel curve. Each lag must have eligible origins.
    fn finish(&self) -> Result<super::time_series::PyTimeCorrelation> {
        Ok(self.inner.finish()?.into())
    }
}

py_result! {
    /// Classify polymer donor sites by their bound ions and co-ligands.
    PyCoordinationEnvironmentResult(CoordinationEnvironmentResult) as "CoordinationEnvironmentResult" {labels,nearest,coordination,ion_counts}
}
/// Classify polymer donor sites by their bound ions and co-ligands.
#[pyclass(module = "molpy.compute", name = "CoordinationEnvironment", frozen)]
struct PyCoordinationEnvironment {
    inner: CoordinationEnvironment,
}
#[pymethods]
impl PyCoordinationEnvironment {
    #[new]
    fn new(chain_length: usize, donor_cutoff: f64, ligand_cutoff: f64) -> Result<Self> {
        Ok(Self {
            inner: CoordinationEnvironment::new(chain_length, donor_cutoff, ligand_cutoff)?,
        })
    }
    /// Classify polymer donor sites by their bound ions and co-ligands.
    ///
    /// Args:
    ///     donors: Ion queries against chain-major donor sites.
    ///     ligands: The same ion queries against co-ligands.
    ///
    /// Returns:
    ///     CoordinationEnvironmentResult with labels, nearest, coordination, ion_counts.
    #[pyo3(signature=(*,donors,ligands))]
    fn compute(
        &self,
        donors: &Bound<'_, PyAny>,
        ligands: &Bound<'_, PyAny>,
    ) -> Result<PyCoordinationEnvironmentResult> {
        let donors = PairSourceArg::extract(donors)?;
        let ligands = PairSourceArg::extract(ligands)?;
        Ok(self
            .inner
            .compute(CoordinationEnvironmentInput {
                donors: donors.source()?,
                ligands: ligands.source()?,
            })?
            .into())
    }
}
described!(PyCoordinationEnvironment, CoordinationEnvironment);

py_result! {
    /// Count persistent site changes within and between linear chains.
    PySiteExchangeResult(SiteExchangeResult) as "SiteExchangeResult" {intra,inter,intra_rate,inter_rate,unbound}
}
/// Count persistent site changes within and between linear chains.
#[pyclass(module = "molpy.compute", name = "SiteExchange", frozen)]
struct PySiteExchange {
    inner: SiteExchange,
}
#[pymethods]
impl PySiteExchange {
    #[new]
    fn new(chain_length: usize, min_frames: usize) -> Result<Self> {
        Ok(Self {
            inner: SiteExchange::new(chain_length, min_frames)?,
        })
    }
    /// Count persistent site changes within and between linear chains.
    ///
    /// Args:
    ///     nearest: Frames × ions, nearest donor indices or −1.
    ///     dt: Time between frames.
    ///
    /// Returns:
    ///     SiteExchangeResult with intra, inter, intra_rate, inter_rate, unbound.
    #[pyo3(signature=(*,nearest,dt))]
    fn compute(
        &self,
        nearest: crate::array::ArrayArg2<'_, f64>,
        dt: f64,
    ) -> Result<PySiteExchangeResult> {
        Ok(self
            .inner
            .compute(SiteExchangeInput {
                nearest: nearest.as_array(),
                dt,
            })?
            .into())
    }
}
described!(PySiteExchange, SiteExchange);

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySiteExchange>()?;
    m.add_class::<PySiteExchangeResult>()?;

    m.add_class::<PyCoordinationEnvironment>()?;
    m.add_class::<PyCoordinationEnvironmentResult>()?;

    m.add_class::<PyContactSurvival>()?;
    m.add_class::<PyContactSurvivalAccumulator>()?;

    m.add_class::<PyPresence>()?;
    m.add_class::<PyVanHoveResult>()?;
    m.add_class::<PyPairPresence>()?;
    m.add_class::<PyVanHove>()?;
    Ok(())
}
