//! Time series (`molrs::compute::time_series`): the one estimator
//! `Correlator`, its fixed-configuration surfaces (`Msd`, `Vacf`,
//! `OnsagerCorrelation`, `DipoleAcf`, `CurrentAcf`, `ReorientationAcf`,
//! `RotationalAutocorrelation`, `Survival`), the series operations
//! `Derivative` and `Unwrap`, and the transform `Spectrum`; their outputs
//! `TimeCorrelation` and `OneSidedSpectrum`.

use crate::array::{ArrayArg1, ArrayArg2, ArrayArg3};
use molrs::compute::{
    Accumulate, BinaryTransport, BinaryTransportInput, BinaryTransportResult, Compute, Correlator,
    CorrelatorAccumulator, CorrelatorFrame, CorrelatorInput, CurrentAcf, CurrentAcfInput,
    Derivative, DerivativeInput, DipoleAcf, DipoleAcfInput, DisplacementShells,
    DisplacementShellsInput, DisplacementShellsResult, EnergyDrift, EnergyDriftAccumulator,
    EnergyDriftResult, EnergyDriftSample, LagKernel, Msd, OneSidedSpectrum, OnsagerCorrelation,
    OnsagerInput, OriginMoments, OriginMomentsInput, OriginMomentsResult, ReorientationAcf,
    ReorientationAcfInput, RotationalAutocorrelation, RotationalAutocorrelationInput, RouseModes,
    RouseModesInput, RouseModesResult, Spectrum, SpectrumInput, StateTransitions,
    StateTransitionsInput, StateTransitionsResult, Stream, Survival, SurvivalInput,
    TimeCorrelation, TorsionStates, TorsionStatesInput, TorsionStatesResult, Ttcf, TtcfInput,
    Unwrap, UnwrapAccumulator, UnwrapInput, Vacf,
};
use molrs::compute::{ElapsedMsd, ElapsedMsdAccumulator, ElapsedMsdFrame, ElapsedMsdResult};
use numpy::{IntoPyArray, PyArray2, PyArray3};
use pyo3::IntoPyObjectExt;
use pyo3::prelude::*;

use super::args;
use super::error::Result;
use super::output::{ToPy, py_result};
use super::spec::described;
use crate::core::simbox::PyBox;

py_result! {
    /// A correlation curve (``molrs::compute::TimeCorrelation``):
    /// ``values[lag, channel]`` at ``lag_times[lag]``.
    ///
    /// The output of ``Correlator`` and its surfaces, and the input of the
    /// fits, ``Spectrum``-based routes and checks. Build one from your own
    /// curve with ``TimeCorrelation(lag_times, values)``.
    PyTimeCorrelation(TimeCorrelation) as "TimeCorrelation" { lag_times, values }
}

#[pymethods]
impl PyTimeCorrelation {
    /// Difference of two identically sampled curves.
    fn difference(&self, other: &Self) -> Result<Self> {
        Ok(self.inner.difference(&other.inner)?.into())
    }
    #[new]
    fn new(lag_times: ArrayArg1<'_, f64>, values: ArrayArg2<'_, f64>) -> Self {
        Self {
            inner: TimeCorrelation {
                lag_times: lag_times.as_array().to_owned(),
                values: values.as_array().to_owned(),
            },
        }
    }

    #[getter]
    fn n_lags(&self) -> usize {
        self.inner.n_lags()
    }

    #[getter]
    fn n_channels(&self) -> usize {
        self.inner.n_channels()
    }

    /// Divide each channel by its nonzero first sample.
    fn normalized(&self) -> Result<Self> {
        Ok(self.inner.normalized()?.into())
    }
    /// Take natural logs of positive times and values for a power-law fit.
    fn log_log(&self) -> Result<Self> {
        Ok(self.inner.log_log()?.into())
    }
    /// First sampled e-fold lag, or None if the observation window ends first.
    fn decay_crossing(&self, channel: usize) -> Result<Option<f64>> {
        Ok(self.inner.decay_crossing(channel)?)
    }

    /// First lag at or below 1/e of the initial value. Raises on right censoring.
    fn decay_time(&self, channel: usize) -> Result<f64> {
        Ok(self.inner.decay_time(channel)?)
    }

    /// Pickle as ``TimeCorrelation(lag_times, values)``.
    fn __reduce__<'py>(slf: &Bound<'py, Self>, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let inner = &slf.get().inner;
        let args = (inner.lag_times.to_py(py)?, inner.values.to_py(py)?);
        (slf.get_type(), args).into_bound_py_any(py)
    }

    /// The curve of one channel.
    fn channel<'py>(&self, py: Python<'py>, channel: usize) -> Result<Bound<'py, PyAny>> {
        Ok(self.inner.channel(channel)?.to_owned().to_py(py)?)
    }
}

py_result! {
    /// A one-sided spectrum (``molrs::compute::OneSidedSpectrum``):
    /// ``real`` and ``imag`` parts at ``frequencies``, from an ``n_fft``-point
    /// transform.
    PyOneSidedSpectrum(OneSidedSpectrum) as "OneSidedSpectrum" { frequencies, real, imag, n_fft }
}

/// The one time-correlation estimator (``molrs::compute::Correlator``).
///
/// Parameters
/// ----------
/// kernel : str
///     ``"product"``, ``"squared_displacement"``, ``"legendre"``,
///     ``"wigner_d"`` or ``"persistence"`` (the core ``LagKernelKind``).
/// max_lag : int
///     The last lag, in frames.
/// l : int, optional
///     The order ``legendre`` / ``wigner_d`` require and the others refuse.
/// origins, mean, normalization, reduction : str, optional
///     The core choices (``Origins``, ``MeanPolicy``, ``Normalization`` —
///     ``"unbiased"``, ``"biased"`` or ``"none"`` —, ``Reduction``); ``None``
///     keeps the core default.
/// stride : int, optional
///     Take every ``stride``-th frame as a time origin (``origins="all"``).
/// dimension : int, optional
///     Use only the first ``dimension`` components.
///
/// ``compute(a=, b=None, dt=, boxes=None)`` correlates the ``(T, N, D)``
/// stack ``a`` (with ``b`` for a cross-correlation) at frame spacing ``dt``.
#[pyclass(module = "molpy.compute", name = "Correlator", frozen)]
pub(crate) struct PyCorrelator {
    inner: Correlator,
}

#[pymethods]
impl PyCorrelator {
    #[new]
    #[pyo3(signature = (
        kernel,
        max_lag,
        *,
        l = None,
        origins = None,
        mean = None,
        normalization = None,
        reduction = None,
        stride = None,
        dimension = None,
    ))]
    #[allow(clippy::too_many_arguments, reason = "Public Python keyword arguments")]
    fn new(
        kernel: &str,
        max_lag: usize,
        l: Option<u32>,
        origins: Option<&str>,
        mean: Option<&str>,
        normalization: Option<&str>,
        reduction: Option<&str>,
        stride: Option<usize>,
        dimension: Option<usize>,
    ) -> Result<Self> {
        let mut inner = Correlator::new(LagKernel::new(kernel.parse()?, l)?, max_lag);
        if let Some(origins) = origins {
            inner = inner.with_origins(origins.parse()?);
        }
        if let Some(mean) = mean {
            inner = inner.with_mean(mean.parse()?);
        }
        if let Some(normalization) = normalization {
            inner = inner.with_normalization(normalization.parse()?);
        }
        if let Some(reduction) = reduction {
            inner = inner.with_reduction(reduction.parse()?);
        }
        if let Some(stride) = stride {
            inner = inner.with_stride(stride)?;
        }
        if let Some(dimension) = dimension {
            inner = inner.with_dimension(dimension);
        }
        Ok(Self { inner })
    }

    #[pyo3(signature = (*, a, b = None, dt, boxes = None))]
    fn compute(
        &self,
        py: Python<'_>,
        a: ArrayArg3<'_, f64>,
        b: Option<ArrayArg3<'_, f64>>,
        dt: f64,
        boxes: Option<Vec<PyRef<'_, PyBox>>>,
    ) -> Result<PyTimeCorrelation> {
        let boxes = boxes.as_deref().map(args::boxes);
        let out = {
            let input = CorrelatorInput {
                a: a.as_array(),
                b: b.as_ref().map(|b| b.as_array()),
                dt,
                boxes: boxes.as_deref(),
            };
            py.detach(|| self.inner.compute(input))
        }?;
        Ok(out.into())
    }
}

described!(PyCorrelator, Correlator);

/// Mean-squared displacement (``molrs::compute::Msd``), the
/// ``squared_displacement`` correlator — a stream only.
///
/// Parameters
/// ----------
/// max_lag : int
/// origins, reduction : str, optional
/// stride : int, optional
///     Every ``stride``-th frame is an origin (``origins="all"`` only).
///
/// :meth:`accumulator` hands out a :class:`CorrelatorAccumulator`; push each
/// frame's unwrapped ``(N, 3)`` positions (``push(positions, dt=…,
/// simbox=…)``; with a box a wrapped trajectory is refused) and
/// :meth:`CorrelatorAccumulator.finish` reads the curve.
#[pyclass(module = "molpy.compute", name = "Msd", frozen)]
pub(crate) struct PyMsd {
    inner: Msd,
}

#[pymethods]
impl PyMsd {
    #[new]
    #[pyo3(signature = (max_lag, *, origins = None, reduction = None, stride = None))]
    fn new(
        max_lag: usize,
        origins: Option<&str>,
        reduction: Option<&str>,
        stride: Option<usize>,
    ) -> Result<Self> {
        let mut inner = Msd::new(max_lag);
        if let Some(origins) = origins {
            inner = inner.with_origins(origins.parse()?);
        }
        if let Some(reduction) = reduction {
            inner = inner.with_reduction(reduction.parse()?);
        }
        if let Some(stride) = stride {
            inner = inner.with_stride(stride)?;
        }
        Ok(Self { inner })
    }

    /// A fresh accumulator configured like this ``Msd``
    /// (``Stream::accumulator``).
    fn accumulator(&self) -> PyCorrelatorAccumulator {
        PyCorrelatorAccumulator {
            inner: self.inner.accumulator(),
        }
    }
}

described!(PyMsd, Msd);

/// Velocity autocorrelation (``molrs::compute::Vacf``).
///
/// Parameters
/// ----------
/// max_lag : int
/// normalization : str, optional
///     ``"unbiased"``, ``"biased"`` or ``"none"``.
/// stride : int, optional
///     Every ``stride``-th frame is an origin.
/// mean : str, optional
///     ``"subtract"`` (default) correlates each component's fluctuation about
///     its time mean; ``"keep"`` correlates the velocities as given.
///
/// A stream only: :meth:`accumulator` hands out a
/// :class:`CorrelatorAccumulator`; push each frame's velocities as an
/// ``(n_dof, 1)`` column (one degree of freedom per row: ``v.reshape(-1,
/// 1)``) and :meth:`CorrelatorAccumulator.finish` reads the curve.
#[pyclass(module = "molpy.compute", name = "Vacf", frozen)]
pub(crate) struct PyVacf {
    inner: Vacf,
}

#[pymethods]
impl PyVacf {
    #[new]
    #[pyo3(signature = (max_lag, *, normalization = None, stride = None, mean = None))]
    fn new(
        max_lag: usize,
        normalization: Option<&str>,
        stride: Option<usize>,
        mean: Option<&str>,
    ) -> Result<Self> {
        let mut inner = Vacf::new(max_lag);
        if let Some(normalization) = normalization {
            inner = inner.with_normalization(normalization.parse()?);
        }
        if let Some(stride) = stride {
            inner = inner.with_stride(stride)?;
        }
        if let Some(mean) = mean {
            inner = inner.with_mean(mean.parse()?);
        }
        Ok(Self { inner })
    }

    /// A fresh accumulator configured like this ``Vacf``
    /// (``Stream::accumulator``).
    fn accumulator(&self) -> PyCorrelatorAccumulator {
        PyCorrelatorAccumulator {
            inner: self.inner.accumulator(),
        }
    }
}

/// The streaming correlator (``molrs::compute::CorrelatorAccumulator``),
/// made by :meth:`Msd.accumulator` / :meth:`Vacf.accumulator`.
///
/// :meth:`push` folds one frame; :meth:`finish` reads the curve over every
/// frame pushed so far without consuming the accumulator. Memory is
/// ``O(max_lag · N · D)`` whatever the trajectory length.
#[pyclass(module = "molpy.compute", name = "CorrelatorAccumulator")]
pub(crate) struct PyCorrelatorAccumulator {
    inner: CorrelatorAccumulator,
}

#[pymethods]
impl PyCorrelatorAccumulator {
    /// Fold one frame (``CorrelatorFrame``): ``a`` this frame of the series,
    /// ``(N, D)``; ``b`` the second series of a cross-correlation (on every
    /// frame or on none); ``dt`` the sample interval, identical on every
    /// frame; ``simbox`` this frame's box, for the displacement kernel's
    /// wrapped-trajectory check (``None`` skips it). A rejected frame leaves
    /// the state unchanged.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     The frame's shape, ``b`` presence or ``dt`` differs from frame
    ///     0's, or the trajectory is wrapped under ``simbox``.
    #[pyo3(signature = (a, *, b = None, dt, simbox = None))]
    fn push(
        &mut self,
        a: ArrayArg2<'_, f64>,
        b: Option<ArrayArg2<'_, f64>>,
        dt: f64,
        simbox: Option<PyRef<'_, PyBox>>,
    ) -> Result<()> {
        self.inner.push(CorrelatorFrame {
            a: a.as_array(),
            b: b.as_ref().map(|b| b.as_array()),
            dt,
            simbox: simbox.as_ref().map(|b| &b.inner),
        })?;
        Ok(())
    }

    /// The correlation over every frame pushed so far.
    fn finish(&self) -> Result<PyTimeCorrelation> {
        Ok(self.inner.finish()?.into())
    }

    /// Number of frames pushed so far.
    #[getter]
    fn n_frames(&self) -> usize {
        self.inner.n_frames()
    }
}

described!(PyVacf, Vacf);

/// Onsager cross-correlation of two ``(T, C)`` series
/// (``molrs::compute::OnsagerCorrelation``).
///
/// ``stride`` (optional): every ``stride``-th frame is an origin.
///
/// ``compute(a=, b=, dt=, boxes=None)``.
#[pyclass(module = "molpy.compute", name = "OnsagerCorrelation", frozen)]
pub(crate) struct PyOnsagerCorrelation {
    inner: OnsagerCorrelation,
}

#[pymethods]
impl PyOnsagerCorrelation {
    #[new]
    #[pyo3(signature = (max_lag, *, stride = None))]
    fn new(max_lag: usize, stride: Option<usize>) -> Result<Self> {
        let mut inner = OnsagerCorrelation::new(max_lag);
        if let Some(stride) = stride {
            inner = inner.with_stride(stride)?;
        }
        Ok(Self { inner })
    }

    #[pyo3(signature = (*, a, b, dt, boxes = None))]
    fn compute(
        &self,
        py: Python<'_>,
        a: ArrayArg2<'_, f64>,
        b: ArrayArg2<'_, f64>,
        dt: f64,
        boxes: Option<Vec<PyRef<'_, PyBox>>>,
    ) -> Result<PyTimeCorrelation> {
        let boxes = boxes.as_deref().map(args::boxes);
        let out = {
            let input = OnsagerInput {
                a: a.as_array(),
                b: b.as_array(),
                dt,
                boxes: boxes.as_deref(),
            };
            py.detach(|| self.inner.compute(input))
        }?;
        Ok(out.into())
    }
}

described!(PyOnsagerCorrelation, OnsagerCorrelation);

/// Dipole autocorrelation of a ``(T, 3)`` dipole series
/// (``molrs::compute::DipoleAcf``).
///
/// Parameters
/// ----------
/// max_lag : int
/// normalization : str, optional
///     ``"unbiased"``, ``"biased"`` or ``"none"`` (the raw lagged sum).
/// stride : int, optional
///     Every ``stride``-th frame is an origin.
/// mean : str, optional
///     ``"subtract"`` (default, the fluctuation ``δM``) or ``"keep"``.
///
/// ``compute(dipoles=, dt=)``.
#[pyclass(module = "molpy.compute", name = "DipoleAcf", frozen)]
pub(crate) struct PyDipoleAcf {
    inner: DipoleAcf,
}

#[pymethods]
impl PyDipoleAcf {
    #[new]
    #[pyo3(signature = (max_lag, *, normalization = None, stride = None, mean = None))]
    fn new(
        max_lag: usize,
        normalization: Option<&str>,
        stride: Option<usize>,
        mean: Option<&str>,
    ) -> Result<Self> {
        let mut inner = DipoleAcf::new(max_lag);
        if let Some(normalization) = normalization {
            inner = inner.with_normalization(normalization.parse()?);
        }
        if let Some(stride) = stride {
            inner = inner.with_stride(stride)?;
        }
        if let Some(mean) = mean {
            inner = inner.with_mean(mean.parse()?);
        }
        Ok(Self { inner })
    }

    #[pyo3(signature = (*, dipoles, dt))]
    fn compute(
        &self,
        py: Python<'_>,
        dipoles: ArrayArg2<'_, f64>,
        dt: f64,
    ) -> Result<PyTimeCorrelation> {
        let out = {
            let input = DipoleAcfInput {
                dipoles: dipoles.as_array(),
                dt,
            };
            py.detach(|| self.inner.compute(input))
        }?;
        Ok(out.into())
    }
}

described!(PyDipoleAcf, DipoleAcf);

/// Current autocorrelation of a ``(T, 3)`` current series
/// (``molrs::compute::CurrentAcf``).
///
/// Parameters
/// ----------
/// max_lag : int
/// normalization : str, optional
///     ``"unbiased"``, ``"biased"`` or ``"none"`` (the raw lagged sum, the
///     former IR flux correlation).
/// stride : int, optional
///     Every ``stride``-th frame is an origin.
/// mean : str, optional
///     ``"keep"`` (default) or ``"subtract"`` (the fluctuation ``δJ``).
///
/// ``compute(current=, dt=)``.
#[pyclass(module = "molpy.compute", name = "CurrentAcf", frozen)]
pub(crate) struct PyCurrentAcf {
    inner: CurrentAcf,
}

#[pymethods]
impl PyCurrentAcf {
    #[new]
    #[pyo3(signature = (max_lag, *, normalization = None, stride = None, mean = None))]
    fn new(
        max_lag: usize,
        normalization: Option<&str>,
        stride: Option<usize>,
        mean: Option<&str>,
    ) -> Result<Self> {
        let mut inner = CurrentAcf::new(max_lag);
        if let Some(normalization) = normalization {
            inner = inner.with_normalization(normalization.parse()?);
        }
        if let Some(stride) = stride {
            inner = inner.with_stride(stride)?;
        }
        if let Some(mean) = mean {
            inner = inner.with_mean(mean.parse()?);
        }
        Ok(Self { inner })
    }

    #[pyo3(signature = (*, current, dt))]
    fn compute(
        &self,
        py: Python<'_>,
        current: ArrayArg2<'_, f64>,
        dt: f64,
    ) -> Result<PyTimeCorrelation> {
        let out = {
            let input = CurrentAcfInput {
                current: current.as_array(),
                dt,
            };
            py.detach(|| self.inner.compute(input))
        }?;
        Ok(out.into())
    }
}

described!(PyCurrentAcf, CurrentAcf);

/// Transient time-correlation function of switch-on trajectories.
///
/// Args:
///     max_lag: Last lag to include, in frames (inclusive).
#[pyclass(module = "molpy.compute", name = "Ttcf", frozen)]
pub(crate) struct PyTtcf {
    inner: Ttcf,
}

#[pymethods]
impl PyTtcf {
    #[new]
    fn new(max_lag: usize) -> Self {
        Self {
            inner: Ttcf::new(max_lag),
        }
    }

    /// Return the raw, single-channel ensemble correlation on the lag grid.
    ///
    /// Args:
    ///     flux: Float64 (frames, trajectories) array. Row zero is the
    ///         equilibrium sample at switch-on for each trajectory.
    ///     observable: Driven scalar on the same grid; defaults to flux.
    ///     dt: Positive spacing of the saved samples.
    #[pyo3(signature = (*, flux, observable = None, dt))]
    fn compute(
        &self,
        py: Python<'_>,
        flux: ArrayArg2<'_, f64>,
        observable: Option<ArrayArg2<'_, f64>>,
        dt: f64,
    ) -> Result<PyTimeCorrelation> {
        let input = TtcfInput {
            flux: flux.as_array(),
            observable: observable.as_ref().map(|obs| obs.as_array()),
            dt,
        };
        Ok(py.detach(|| self.inner.compute(input))?.into())
    }
}

described!(PyTtcf, Ttcf);

/// Legendre reorientation correlation ``⟨P_l(u(0)·u(t))⟩`` of ``(T, N, D)``
/// vectors, each normalised (``molrs::compute::ReorientationAcf``) — the
/// orientational autocorrelation (OACF); ``l <= 2`` runs by FFT.
///
/// Parameters
/// ----------
/// l : int
/// max_lag : int
/// reduction : str, optional
///     ``"mean"`` over vectors or ``"per_item"`` (one curve per vector).
/// stride : int, optional
///     Every ``stride``-th frame is an origin.
///
/// ``compute(vectors=, dt=)``.
#[pyclass(module = "molpy.compute", name = "ReorientationAcf", frozen)]
pub(crate) struct PyReorientationAcf {
    inner: ReorientationAcf,
}

#[pymethods]
impl PyReorientationAcf {
    #[new]
    #[pyo3(signature = (l, max_lag, *, reduction = None, stride = None))]
    fn new(l: u32, max_lag: usize, reduction: Option<&str>, stride: Option<usize>) -> Result<Self> {
        let mut inner = ReorientationAcf::new(l, max_lag);
        if let Some(reduction) = reduction {
            inner = inner.with_reduction(reduction.parse()?);
        }
        if let Some(stride) = stride {
            inner = inner.with_stride(stride)?;
        }
        Ok(Self { inner })
    }

    #[pyo3(signature = (*, vectors, dt))]
    fn compute(
        &self,
        py: Python<'_>,
        vectors: ArrayArg3<'_, f64>,
        dt: f64,
    ) -> Result<PyTimeCorrelation> {
        let out = {
            let input = ReorientationAcfInput {
                vectors: vectors.as_array(),
                dt,
            };
            py.detach(|| self.inner.compute(input))
        }?;
        Ok(out.into())
    }
}

described!(PyReorientationAcf, ReorientationAcf);

/// Rotational autocorrelation of ``(T, N, 4)`` unit quaternions
/// (``molrs::compute::RotationalAutocorrelation``).
///
/// ``compute(orientations=, dt=)``.
#[pyclass(module = "molpy.compute", name = "RotationalAutocorrelation", frozen)]
pub(crate) struct PyRotationalAutocorrelation {
    inner: RotationalAutocorrelation,
}

#[pymethods]
impl PyRotationalAutocorrelation {
    #[new]
    #[pyo3(signature = (l, max_lag, *, reduction = None))]
    fn new(l: u32, max_lag: usize, reduction: Option<&str>) -> Result<Self> {
        let mut inner = RotationalAutocorrelation::new(l, max_lag);
        if let Some(reduction) = reduction {
            inner = inner.with_reduction(reduction.parse()?);
        }
        Ok(Self { inner })
    }

    #[pyo3(signature = (*, orientations, dt))]
    fn compute(
        &self,
        py: Python<'_>,
        orientations: ArrayArg3<'_, f64>,
        dt: f64,
    ) -> Result<PyTimeCorrelation> {
        let out = {
            let input = RotationalAutocorrelationInput {
                orientations: orientations.as_array(),
                dt,
            };
            py.detach(|| self.inner.compute(input))
        }?;
        Ok(out.into())
    }
}

described!(PyRotationalAutocorrelation, RotationalAutocorrelation);

/// Survival correlation of a ``(T, C)`` presence series
/// (``molrs::compute::Survival``), e.g. ``PairPresence``'s ``values``.
///
/// Parameters
/// ----------
/// kind : str
///     ``"continuous"`` or ``"intermittent"``.
/// max_lag : int
/// normalization : str, optional
///     ``"per_pair"`` or ``"per_reference"`` (``C(0)`` the coordination
///     number; ``compute`` then takes ``n_reference``).
/// origin : str, optional
///     ``"present"`` or ``"inner"`` (runs start only where ``inner`` is 1,
///     e.g. a ``PairPresence`` with ``r1 = r0``).
///
/// ``compute(presence=, dt=, inner=None, n_reference=None)``.
#[pyclass(module = "molpy.compute", name = "Survival", frozen)]
pub(crate) struct PySurvival {
    inner: Survival,
}

#[pymethods]
impl PySurvival {
    #[new]
    #[pyo3(signature = (kind, max_lag, *, normalization = None, origin = None))]
    fn new(
        kind: &str,
        max_lag: usize,
        normalization: Option<&str>,
        origin: Option<&str>,
    ) -> Result<Self> {
        let mut inner = Survival::new(kind.parse()?, max_lag);
        if let Some(normalization) = normalization {
            inner = inner.with_normalization(normalization.parse()?);
        }
        if let Some(origin) = origin {
            inner = inner.with_origin(origin.parse()?);
        }
        Ok(Self { inner })
    }

    #[pyo3(signature = (*, presence, dt, inner = None, n_reference = None))]
    fn compute(
        &self,
        py: Python<'_>,
        presence: ArrayArg2<'_, f64>,
        dt: f64,
        inner: Option<ArrayArg2<'_, f64>>,
        n_reference: Option<usize>,
    ) -> Result<PyTimeCorrelation> {
        let out = {
            let input = SurvivalInput {
                presence: presence.as_array(),
                dt,
                inner: inner.as_ref().map(|i| i.as_array()),
                n_reference,
            };
            py.detach(|| self.inner.compute(input))
        }?;
        Ok(out.into())
    }
}

described!(PySurvival, Survival);

/// Finite-difference time derivative of a ``(T, C)`` series
/// (``molrs::compute::Derivative``).
///
/// Parameters
/// ----------
/// stencil : str
///     ``"central"``, ``"gradient"`` or ``"backward"``.
///
/// ``compute(series=, dt=)`` returns the ``(T, C)`` derivative.
#[pyclass(module = "molpy.compute", name = "Derivative", frozen)]
pub(crate) struct PyDerivative {
    inner: Derivative,
}

#[pymethods]
impl PyDerivative {
    #[new]
    fn new(stencil: &str) -> Result<Self> {
        Ok(Self {
            inner: Derivative::new(stencil.parse()?),
        })
    }

    #[pyo3(signature = (*, series, dt))]
    fn compute<'py>(
        &self,
        py: Python<'py>,
        series: ArrayArg2<'py, f64>,
        dt: f64,
    ) -> Result<Bound<'py, PyArray2<f64>>> {
        let out = {
            let input = DerivativeInput {
                series: series.as_array(),
                dt,
            };
            py.detach(|| self.inner.compute(input))
        }?;
        Ok(out.into_pyarray(py))
    }
}

described!(PyDerivative, Derivative);

/// Unwrap a wrapped ``(T, N, 3)`` trajectory (``molrs::compute::Unwrap``),
/// from int32 image flags when given, else by minimum image between frames.
///
/// ``compute(positions=, images=None, boxes=)`` returns the unwrapped
/// ``(T, N, 3)`` positions.
#[pyclass(module = "molpy.compute", name = "Unwrap", frozen)]
pub(crate) struct PyUnwrap {
    inner: Unwrap,
}

#[pymethods]
impl PyUnwrap {
    #[new]
    fn new() -> Self {
        Self {
            inner: Unwrap::new(),
        }
    }

    /// Start an independent continuous trajectory.
    fn accumulator(&self) -> PyUnwrapAccumulator {
        PyUnwrapAccumulator {
            inner: self.inner.accumulator(),
        }
    }

    #[pyo3(signature = (*, positions, images = None, boxes))]
    fn compute<'py>(
        &self,
        py: Python<'py>,
        positions: ArrayArg3<'py, f64>,
        images: Option<ArrayArg3<'py, i32>>,
        boxes: Vec<PyRef<'py, PyBox>>,
    ) -> Result<Bound<'py, PyArray3<f64>>> {
        let boxes = args::boxes(&boxes);
        let out = {
            let input = UnwrapInput {
                positions: positions.as_array(),
                images: images.as_ref().map(|images| images.as_array()),
                boxes: &boxes,
            };
            py.detach(|| self.inner.compute(input))
        }?;
        Ok(out.into_pyarray(py))
    }
}

described!(PyUnwrap, Unwrap);

/// Streaming unwrapping with one previous sample per item.
#[pyclass(module = "molpy.compute", name = "UnwrapAccumulator")]
pub(crate) struct PyUnwrapAccumulator {
    inner: UnwrapAccumulator,
}

#[pymethods]
impl PyUnwrapAccumulator {
    /// Return this frame's continuous coordinates.
    ///
    /// Args:
    ///     positions: Wrapped (N, 3) coordinates.
    ///     simbox: Current cell for the minimum image of each Cartesian
    ///         step. Accumulated displacements retain their original scale.
    ///     images: Optional (N, 3) int32 image flags for an absolute position.
    ///
    /// Returns:
    ///     A new (N, 3) array. The first unflagged sample starts at its
    ///     input coordinates when there is no preceding frame.
    #[pyo3(signature = (positions, *, simbox, images=None))]
    fn push<'py>(
        &mut self,
        py: Python<'py>,
        positions: ArrayArg2<'py, f64>,
        simbox: PyRef<'py, PyBox>,
        images: Option<ArrayArg2<'py, i32>>,
    ) -> Result<Bound<'py, PyArray2<f64>>> {
        let out = self.inner.push(
            positions.as_array(),
            &simbox.inner,
            images.as_ref().map(|i| i.as_array()),
        )?;
        Ok(out.into_pyarray(py))
    }
}

/// The one-sided Fourier transform of a real signal
/// (``molrs::compute::Spectrum``).
///
/// Parameters
/// ----------
/// window : str
///     ``"hann"``, ``"blackman"``, ``"cosine_sq"`` or ``"none"``.
/// pad : int
///     Zero-pad to ``pad`` times the signal length (rounded up to a power of
///     two).
///
/// ``compute(signal=, dt=)`` returns a ``OneSidedSpectrum``.
#[pyclass(module = "molpy.compute", name = "Spectrum", frozen)]
pub(crate) struct PySpectrum {
    inner: Spectrum,
}

#[pymethods]
impl PySpectrum {
    #[new]
    fn new(window: &str, pad: usize) -> Result<Self> {
        Ok(Self {
            inner: Spectrum::new(window.parse()?, pad)?,
        })
    }

    #[pyo3(signature = (*, signal, dt))]
    fn compute(
        &self,
        py: Python<'_>,
        signal: ArrayArg1<'_, f64>,
        dt: f64,
    ) -> Result<PyOneSidedSpectrum> {
        let out = {
            let input = SpectrumInput {
                signal: signal.as_array(),
                dt,
            };
            py.detach(|| self.inner.compute(input))
        }?;
        Ok(out.into())
    }
}

described!(PySpectrum, Spectrum);

py_result! {
    /// Sorted ``lag_times``, origin ``counts``, particle ``mean`` and ``per_item``
    /// MSDs (lags by particles). Zero lag counts one self-pair per frame.
    PyElapsedMsdResult(ElapsedMsdResult) as "ElapsedMsdResult" { lag_times, counts, mean, per_item }
}

/// All-origin MSD at every exact elapsed time, retaining all frames.
#[pyclass(module = "molpy.compute", name = "ElapsedMsd", frozen)]
struct PyElapsedMsd {
    inner: ElapsedMsd,
}

#[pymethods]
impl PyElapsedMsd {
    #[new]
    fn new() -> Self {
        Self { inner: ElapsedMsd }
    }

    /// Start an independent trajectory.
    fn accumulator(&self) -> PyElapsedMsdAccumulator {
        PyElapsedMsdAccumulator {
            inner: self.inner.accumulator(),
        }
    }
}

/// Accumulates squared displacements by elapsed time.
#[pyclass(module = "molpy.compute", name = "ElapsedMsdAccumulator")]
struct PyElapsedMsdAccumulator {
    inner: ElapsedMsdAccumulator,
}

#[pymethods]
impl PyElapsedMsdAccumulator {
    /// Add one observation.
    ///
    /// Args:
    ///     a: Continuous positions of shape (N, D) in stable particle order.
    ///     time: Finite, strictly increasing physical timestamp.
    ///     simbox: Optional box for detecting wrapped steps in 3D.
    ///
    /// Raises:
    ///     ValueError: Invalid positions, time, elapsed interval or wrapped step.
    #[pyo3(signature = (a, *, time, simbox = None))]
    fn push(
        &mut self,
        a: ArrayArg2<'_, f64>,
        time: f64,
        simbox: Option<PyRef<'_, PyBox>>,
    ) -> Result<()> {
        self.inner.push(ElapsedMsdFrame {
            a: a.as_array(),
            time,
            simbox: simbox.as_ref().map(|b| &b.inner),
        })?;
        Ok(())
    }

    /// Read both curves without consuming the trajectory. Requires at least one frame.
    fn finish(&self) -> Result<PyElapsedMsdResult> {
        Ok(self.inner.finish()?.into())
    }
}

described!(PyElapsedMsd, ElapsedMsd);

py_result! {
    /// The drift of a conserved energy (``molrs::compute::EnergyDriftResult``):
    /// ``drift`` the least-squares slope per atom (energy per atom per time
    /// unit), ``rms`` the fluctuation per atom about that line.
    PyEnergyDriftResult(EnergyDriftResult) as "EnergyDriftResult" { drift, rms, n_samples, duration }
}

/// Energy drift per atom (``molrs::compute::EnergyDrift``): the
/// least-squares slope of a conserved energy over time, divided by the atom
/// count — the number an NVE gate bounds, rather than a drift relative to
/// ``|E₀|``.
///
/// Parameters
/// ----------
/// n_atoms : int
///
/// A stream only: :meth:`accumulator` hands out an
/// :class:`EnergyDriftAccumulator`; push ``(time, energy)`` once per sample
/// and :meth:`EnergyDriftAccumulator.finish` reads the drift.
#[pyclass(module = "molpy.compute", name = "EnergyDrift", frozen)]
pub(crate) struct PyEnergyDrift {
    inner: EnergyDrift,
}

#[pymethods]
impl PyEnergyDrift {
    #[new]
    fn new(n_atoms: usize) -> Result<Self> {
        Ok(Self {
            inner: EnergyDrift::new(n_atoms)?,
        })
    }

    /// A fresh accumulator configured like this ``EnergyDrift``
    /// (``Stream::accumulator``).
    fn accumulator(&self) -> PyEnergyDriftAccumulator {
        PyEnergyDriftAccumulator {
            inner: self.inner.accumulator(),
        }
    }
}

/// The running fit of an :class:`EnergyDrift`
/// (``molrs::compute::EnergyDriftAccumulator``): ``O(1)`` memory.
#[pyclass(module = "molpy.compute", name = "EnergyDriftAccumulator")]
pub(crate) struct PyEnergyDriftAccumulator {
    inner: EnergyDriftAccumulator,
}

#[pymethods]
impl PyEnergyDriftAccumulator {
    /// Fold one sample: the conserved ``energy`` (the total, not per atom)
    /// at ``time``, which must come after the previous sample's.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     A non-finite value, or a time not after the previous one.
    #[pyo3(signature = (*, time, energy))]
    fn push(&mut self, time: f64, energy: f64) -> Result<()> {
        self.inner.push(EnergyDriftSample { time, energy })?;
        Ok(())
    }

    /// The drift over every sample pushed so far (at least two).
    fn finish(&self) -> Result<PyEnergyDriftResult> {
        Ok(self.inner.finish()?.into())
    }
}

described!(PyEnergyDrift, EnergyDrift);

py_result! {
    /// Diffusion and collective terms in m²/s, sigma and sigma_ne in mS/cm.
    PyBinaryTransportResult(BinaryTransportResult) as "BinaryTransportResult" { d_plus, d_minus, pp, mm, pm, self_pp, self_mm, distinct_pp, distinct_mm, sigma, sigma_ne, t_plus }
}
/// Einstein transport of a 1:1 salt with charge magnitude in elementary charges.
#[pyclass(module = "molpy.compute", name = "BinaryTransport", frozen)]
struct PyBinaryTransport {
    inner: BinaryTransport,
}
#[pymethods]
impl PyBinaryTransport {
    #[new]
    fn new(charge: f64) -> Result<Self> {
        Ok(Self {
            inner: BinaryTransport::new(charge)?,
        })
    }
    /// Supply the selected lag window in ps with self +, self -, ++, --, +-
    /// displacement channels in Å², volume in nm³ and temperature in K.
    #[pyo3(signature=(*,correlation,pairs,volume,temperature))]
    fn compute(
        &self,
        correlation: &PyTimeCorrelation,
        pairs: usize,
        volume: f64,
        temperature: f64,
    ) -> Result<PyBinaryTransportResult> {
        Ok(self
            .inner
            .compute(BinaryTransportInput {
                correlation: &correlation.inner,
                pairs,
                volume,
                temperature,
            })?
            .into())
    }
}
described!(PyBinaryTransport, BinaryTransport);

py_result! {
    /// Cosine modes of contiguous equal-length linear chains.
    PyRouseModesResult(RouseModesResult) as "RouseModesResult" {amplitudes}
}
/// Cosine modes of contiguous equal-length linear chains.
#[pyclass(module = "molpy.compute", name = "RouseModes", frozen)]
struct PyRouseModes {
    inner: RouseModes,
}
#[pymethods]
impl PyRouseModes {
    #[new]
    fn new(beads: usize, modes: usize) -> Result<Self> {
        Ok(Self {
            inner: RouseModes::new(beads, modes)?,
        })
    }
    /// Cosine modes of contiguous equal-length linear chains.
    ///
    /// Args:
    ///     positions: Whole chain coordinates, frames × (chains · beads) × 3.
    ///
    /// Returns:
    ///     RouseModesResult with amplitudes.
    #[pyo3(signature=(*,positions))]
    fn compute(&self, positions: crate::array::ArrayArg3<'_, f64>) -> Result<PyRouseModesResult> {
        Ok(self
            .inner
            .compute(RouseModesInput {
                positions: positions.as_array(),
            })?
            .into())
    }
}
described!(PyRouseModes, RouseModes);

py_result! {
    /// Lagged vector moments grouped by the label at each time origin.
    PyOriginMomentsResult(OriginMomentsResult) as "OriginMomentsResult" {counts,product,normalized,msd,fourth,alpha2}
}
/// Lagged vector moments grouped by the label at each time origin.
#[pyclass(module = "molpy.compute", name = "OriginMoments", frozen)]
struct PyOriginMoments {
    inner: OriginMoments,
}
#[pymethods]
impl PyOriginMoments {
    #[new]
    fn new(n_groups: usize, stride: usize) -> Result<Self> {
        Ok(Self {
            inner: OriginMoments::new(n_groups, stride)?,
        })
    }
    /// Lagged vector moments grouped by the label at each time origin.
    ///
    /// Args:
    ///     vectors: Frames × items × components, unwrapped for displacements.
    ///     groups: Frame-by-item integer labels starting at zero.
    ///     lags: Requested lags in frames.
    ///
    /// Returns:
    ///     OriginMomentsResult with counts, product, normalized, msd, fourth, alpha2.
    #[pyo3(signature=(*,vectors,groups,lags))]
    fn compute(
        &self,
        vectors: crate::array::ArrayArg3<'_, f64>,
        groups: crate::array::ArrayArg2<'_, f64>,
        lags: Vec<usize>,
    ) -> Result<PyOriginMomentsResult> {
        Ok(self
            .inner
            .compute(OriginMomentsInput {
                vectors: vectors.as_array(),
                groups: groups.as_array(),
                lags: &lags,
            })?
            .into())
    }
}
described!(PyOriginMoments, OriginMoments);

py_result! {
    /// Signed rotamers, unit-circle coordinates and adjacent simultaneous jumps.
    PyTorsionStatesResult(TorsionStatesResult) as "TorsionStatesResult" {states,binary,rotors,fractions,joint_jump,independent_jump,neighbor_given_jump}
}
/// Signed rotamers, unit-circle coordinates and adjacent simultaneous jumps.
#[pyclass(module = "molpy.compute", name = "TorsionStates", frozen)]
struct PyTorsionStates {
    inner: TorsionStates,
}
#[pymethods]
impl PyTorsionStates {
    #[new]
    fn new(trans_cutoff: f64, chain_length: usize) -> Result<Self> {
        Ok(Self {
            inner: TorsionStates::new(trans_cutoff, chain_length)?,
        })
    }
    /// Signed rotamers, unit-circle coordinates and adjacent simultaneous jumps.
    ///
    /// Args:
    ///     angles: Frames × ordered torsions, radians in [−π, π].
    ///
    /// Returns:
    ///     TorsionStatesResult with states, binary, rotors, fractions, joint_jump, independent_jump, neighbor_given_jump.
    #[pyo3(signature=(*,angles))]
    fn compute(&self, angles: crate::array::ArrayArg2<'_, f64>) -> Result<PyTorsionStatesResult> {
        Ok(self
            .inner
            .compute(TorsionStatesInput {
                angles: angles.as_array(),
            })?
            .into())
    }
}
described!(PyTorsionStates, TorsionStates);

py_result! {
    /// Lagged transition kinetics and Chapman–Kolmogorov diagnostics.
    PyStateTransitionsResult(StateTransitionsResult) as "StateTransitionsResult" {counts,probabilities,conditional,jump_probability,exit_rate,lifetime,rate,eigenvalues,implied,its_change,ck2,ck4,direct2,direct4}
}
/// Lagged transition kinetics and Chapman–Kolmogorov diagnostics.
#[pyclass(module = "molpy.compute", name = "StateTransitions", frozen)]
struct PyStateTransitions {
    inner: StateTransitions,
}
#[pymethods]
impl PyStateTransitions {
    /// Split current labels by elapsed samples in the current residence class.
    fn residence_groups<'py>(
        &self,
        py: Python<'py>,
        groups: ArrayArg2<'_, f64>,
        classes: Vec<usize>,
        thresholds: Vec<usize>,
    ) -> Result<Bound<'py, PyAny>> {
        Ok(self
            .inner
            .residence_groups(groups.as_array(), &classes, &thresholds)?
            .to_py(py)?)
    }
    #[new]
    fn new(n_states: usize, n_groups: usize) -> Result<Self> {
        Ok(Self {
            inner: StateTransitions::new(n_states, n_groups)?,
        })
    }
    /// Lagged transition kinetics and Chapman–Kolmogorov diagnostics.
    ///
    /// Args:
    ///     states: Frames × items, integer conformational labels from zero.
    ///     groups: Matching environmental labels from zero.
    ///     lag: Positive lag in samples, with four lags available.
    ///     dt: Time per sample.
    ///
    /// Returns:
    ///     StateTransitionsResult with counts, probabilities, conditional, jump_probability, exit_rate, lifetime, rate, eigenvalues, implied, its_change, ck2, ck4, direct2, direct4.
    #[pyo3(signature=(*,states,groups,lag,dt))]
    fn compute(
        &self,
        states: crate::array::ArrayArg2<'_, f64>,
        groups: crate::array::ArrayArg2<'_, f64>,
        lag: usize,
        dt: f64,
    ) -> Result<PyStateTransitionsResult> {
        Ok(self
            .inner
            .compute(StateTransitionsInput {
                states: states.as_array(),
                groups: groups.as_array(),
                lag,
                dt,
            })?
            .into())
    }
}
described!(PyStateTransitions, StateTransitions);

#[pymethods]
impl PyStateTransitionsResult {
    /// Number of eligible origins per state.
    #[getter]
    fn origin_counts<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.inner.origin_counts().to_py(py)
    }
    /// Normalize a pooled count matrix row by row.
    #[staticmethod]
    fn pooled<'py>(py: Python<'py>, counts: ArrayArg2<'_, f64>) -> Result<Bound<'py, PyAny>> {
        Ok(StateTransitionsResult::pooled(counts.as_array())?.to_py(py)?)
    }

    /// Weighted row total variation against a reference kernel.
    fn distance(&self, reference: ArrayArg2<'_, f64>) -> Result<f64> {
        Ok(self.inner.distance(reference.as_array())?)
    }
}

py_result! {
    /// Distinct displacement dot products by initial radial or chain separation.
    PyDisplacementShellsResult(DisplacementShellsResult) as "DisplacementShellsResult" {edges,half_box,counts,correlation,cumulative,tail,tail_pairs,tail_mean,full,origins}
}
/// Distinct displacement dot products by initial radial or chain separation.
#[pyclass(module = "molpy.compute", name = "DisplacementShells", frozen)]
struct PyDisplacementShells {
    inner: DisplacementShells,
}
#[pymethods]
impl PyDisplacementShells {
    #[new]
    fn new(n_bins: usize, stride: usize, self_query: bool, chain_length: usize) -> Result<Self> {
        Ok(Self {
            inner: DisplacementShells::new(n_bins, stride, self_query, chain_length)?,
        })
    }
    /// Distinct displacement dot products by initial radial or chain separation.
    ///
    /// Args:
    ///     a: Unwrapped first population in a common frame.
    ///     b: Unwrapped second population in that frame.
    ///     initial_a: Physical first-population coordinates for initial distances.
    ///     initial_b: Physical second-population coordinates for initial distances.
    ///     boxes: One periodic cell per sample.
    ///     lags: Lags in frames.
    ///
    /// Returns:
    ///     DisplacementShellsResult with edges, half_box, counts, correlation, cumulative, tail, full, origins.
    #[pyo3(signature=(*,a,b,initial_a,initial_b,boxes,lags))]
    fn compute(
        &self,
        a: crate::array::ArrayArg3<'_, f64>,
        b: crate::array::ArrayArg3<'_, f64>,
        initial_a: crate::array::ArrayArg3<'_, f64>,
        initial_b: crate::array::ArrayArg3<'_, f64>,
        boxes: Vec<PyRef<'_, crate::core::simbox::PyBox>>,
        lags: Vec<usize>,
    ) -> Result<PyDisplacementShellsResult> {
        let boxes = args::boxes(&boxes);
        Ok(self
            .inner
            .compute(DisplacementShellsInput {
                a: a.as_array(),
                b: b.as_array(),
                initial_a: initial_a.as_array(),
                initial_b: initial_b.as_array(),
                boxes: &boxes,
                lags: &lags,
            })?
            .into())
    }
}
described!(PyDisplacementShells, DisplacementShells);

#[pymethods]
impl PyDisplacementShellsResult {
    /// Convert one per-pair value per lag to a predicted sum outside each cutoff.
    fn uniform_tail<'py>(
        &self,
        py: Python<'py>,
        background: ArrayArg1<'_, f64>,
    ) -> Result<Bound<'py, PyAny>> {
        Ok(self.inner.uniform_tail(background.as_array())?.to_py(py)?)
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyDisplacementShells>()?;
    m.add_class::<PyDisplacementShellsResult>()?;

    m.add_class::<PyStateTransitions>()?;
    m.add_class::<PyStateTransitionsResult>()?;

    m.add_class::<PyTorsionStates>()?;
    m.add_class::<PyTorsionStatesResult>()?;

    m.add_class::<PyOriginMoments>()?;
    m.add_class::<PyOriginMomentsResult>()?;

    m.add_class::<PyRouseModes>()?;
    m.add_class::<PyRouseModesResult>()?;

    m.add_class::<PyBinaryTransport>()?;
    m.add_class::<PyBinaryTransportResult>()?;

    m.add_class::<PyTimeCorrelation>()?;
    m.add_class::<PyEnergyDriftResult>()?;
    m.add_class::<PyEnergyDrift>()?;
    m.add_class::<PyEnergyDriftAccumulator>()?;
    m.add_class::<PyOneSidedSpectrum>()?;
    m.add_class::<PyCorrelator>()?;
    m.add_class::<PyElapsedMsd>()?;
    m.add_class::<PyElapsedMsdAccumulator>()?;
    m.add_class::<PyElapsedMsdResult>()?;
    m.add_class::<PyMsd>()?;
    m.add_class::<PyVacf>()?;
    m.add_class::<PyCorrelatorAccumulator>()?;
    m.add_class::<PyOnsagerCorrelation>()?;
    m.add_class::<PyDipoleAcf>()?;
    m.add_class::<PyCurrentAcf>()?;
    m.add_class::<PyTtcf>()?;
    m.add_class::<PyReorientationAcf>()?;
    m.add_class::<PyRotationalAutocorrelation>()?;
    m.add_class::<PySurvival>()?;
    m.add_class::<PyDerivative>()?;
    m.add_class::<PyUnwrap>()?;
    m.add_class::<PyUnwrapAccumulator>()?;
    m.add_class::<PySpectrum>()?;
    Ok(())
}
