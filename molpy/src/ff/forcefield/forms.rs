//! `ForceField.canonical`, `ForceField.to_form`, `ForceField.fit_form`,
//! `ForceField.fit_mixing`, `ForceField.absorb_one_four`: the conversions of
//! `molrs::ff::form_conversion` on the Python force field.

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use molrs::ff::form_conversion::{FitMetric, FitResidual};
use molrs::ff::ir::CombiningRule;

use crate::core::frame::PyFrame;

use super::PyForceField;
use crate::ff::ir::refuse;

fn residual_dict<'py>(py: Python<'py>, residual: &FitResidual) -> PyResult<Bound<'py, PyDict>> {
    let types = PyList::empty(py);
    for t in &residual.types {
        let d = PyDict::new(py);
        d.set_item("style", &t.style)?;
        d.set_item("type", &t.type_)?;
        d.set_item("exact", t.exact)?;
        d.set_item("sum_sq", t.sum_sq)?;
        d.set_item("rms", t.rms())?;
        d.set_item("max_abs", t.max_abs)?;
        d.set_item("offset", t.offset)?;
        types.append(d)?;
    }
    let out = PyDict::new(py);
    out.set_item("sum_sq", residual.sum_sq())?;
    out.set_item("rms", residual.rms())?;
    out.set_item("max_abs", residual.max_abs())?;
    out.set_item("types", types)?;
    Ok(out)
}

#[pymethods]
impl PyForceField {
    /// The force field in canonical form: every style of a form family in
    /// its canonical style's category mapped onto that style, exactly
    /// (``dihedral opls``/``charmm``/``rb``/… → ``dihedral periodic``,
    /// ``bond class2`` → ``bond harmonic``, ``pair lj/class2`` →
    /// ``pair lj/cut``). Raises ``ValueError`` naming the type and the
    /// condition for a row the canonical style cannot hold.
    fn canonical(&self) -> PyResult<PyForceField> {
        let inner = self.inner.canonical().map_err(refuse)?;
        Ok(PyForceField { inner })
    }

    /// The force field with every style of ``category`` in the form family
    /// of ``style`` converted to ``style``, exactly; raises ``ValueError``
    /// naming the first row outside ``style``'s image and the condition.
    fn to_form(&self, category: &str, style: &str) -> PyResult<PyForceField> {
        let inner = self.inner.to_form(category, style).map_err(refuse)?;
        Ok(PyForceField { inner })
    }

    /// Fit every other style of ``category`` to ``style`` by least squares
    /// over the sample points ``q`` of the category's coordinate (``r``;
    /// ``θ``, ``φ`` in radians) with weights ``w`` (default 1), Boltzmann
    /// factors of each row's source energy at ``kt`` when given, and a free
    /// constant offset when ``offset``. Returns ``(forcefield, residual)``,
    /// ``residual`` a dict: ``sum_sq``, ``rms``, ``max_abs`` and ``types``
    /// (per fitted row: ``style``, ``type``, ``exact``, ``sum_sq``, ``rms``,
    /// ``max_abs``, ``offset``).
    #[pyo3(signature = (category, style, q, w=None, *, kt=None, offset=false))]
    #[allow(clippy::too_many_arguments)]
    fn fit_form<'py>(
        &self,
        py: Python<'py>,
        category: &str,
        style: &str,
        q: Vec<f64>,
        w: Option<Vec<f64>>,
        kt: Option<f64>,
        offset: bool,
    ) -> PyResult<(PyForceField, Bound<'py, PyDict>)> {
        let mut metric = FitMetric::new(q);
        if let Some(w) = w {
            metric = metric.weights(w);
        }
        metric.kt = kt;
        metric.offset = offset;
        let (inner, residual) = self
            .inner
            .fit_form(category, style, &metric)
            .map_err(refuse)?;
        Ok((PyForceField { inner }, residual_dict(py, &residual)?))
    }

    /// The force field under the combining rule ``mixing`` (``"arithmetic"``
    /// or ``"geometric"``): every pair style that states a ``mixing`` gets
    /// it, and its self rows' ``sigma`` are refitted by weighted least
    /// squares so that the new rule reproduces the pair sigma the old one
    /// gave over every pair of self rows (weight ``epsilon_i * epsilon_j``;
    /// a pair with its own cross row is left out; a row with zero epsilon
    /// keeps its sigma). Returns ``(forcefield, residual)``, ``residual`` a
    /// dict: ``rms_before`` / ``rms_after`` / ``max_before`` / ``max_after``
    /// (relative error of the unlike pair sigma with sigma kept, and fitted)
    /// and ``types`` (per moved row: ``style``, ``type``, ``from``, ``to``).
    fn fit_mixing<'py>(
        &self,
        py: Python<'py>,
        mixing: &str,
    ) -> PyResult<(PyForceField, Bound<'py, PyDict>)> {
        let rule = CombiningRule::parse(mixing).map_err(pyo3::exceptions::PyValueError::new_err)?;
        let (inner, residual) = self.inner.fit_mixing(rule).map_err(refuse)?;
        let types = PyList::empty(py);
        for t in &residual.types {
            let d = PyDict::new(py);
            d.set_item("style", &t.style)?;
            d.set_item("type", &t.type_)?;
            d.set_item("from", t.from)?;
            d.set_item("to", t.to)?;
            types.append(d)?;
        }
        let out = PyDict::new(py);
        out.set_item("rms_before", residual.rms_before)?;
        out.set_item("rms_after", residual.rms_after)?;
        out.set_item("max_before", residual.max_before)?;
        out.set_item("max_after", residual.max_after)?;
        out.set_item("types", types)?;
        Ok((PyForceField { inner }, out))
    }

    /// This force field with the 1-4 pair energy by which ``reference``
    /// differs from it on ``frame`` moved into its bonded rows, to first
    /// order: per dihedral row ending on a 1-4 pair, the cosine coefficients
    /// (orders 1 to 4) of the difference along the dihedral go into the
    /// row's ``dihedral periodic`` series, and its dihedral-averaged gradient
    /// shifts the ``r0`` of the three bonds and the ``theta0`` of the two
    /// angles on the path. Both fields type ``frame`` alike; this one holds
    /// ``bond harmonic``, ``angle harmonic`` and ``dihedral periodic`` rows
    /// (``canonical()`` first). Returns ``(forcefield, residual)``,
    /// ``residual`` a dict: ``folded`` / ``unfolded`` (1-4 pairs),
    /// ``unrepresented_rms`` (the difference outside the series),
    /// ``bond_strain_rms`` / ``angle_strain_rms`` (the gradient its dihedral
    /// average does not hold) and ``shifts`` (per moved row: ``category``,
    /// ``type``, ``param``, ``shift``).
    fn absorb_one_four<'py>(
        &self,
        py: Python<'py>,
        frame: &PyFrame,
        reference: &PyForceField,
    ) -> PyResult<(PyForceField, Bound<'py, PyDict>)> {
        let (inner, residual) = frame
            .with_frame(|core| self.inner.absorb_one_four(core, &reference.inner))?
            .map_err(refuse)?;
        let shifts = PyList::empty(py);
        for s in &residual.shifts {
            let d = PyDict::new(py);
            d.set_item("category", &s.category)?;
            d.set_item("type", &s.type_)?;
            d.set_item("param", &s.param)?;
            d.set_item("shift", s.shift)?;
            shifts.append(d)?;
        }
        let out = PyDict::new(py);
        out.set_item("folded", residual.folded)?;
        out.set_item("unfolded", residual.unfolded)?;
        out.set_item("unrepresented_rms", residual.unrepresented_rms)?;
        out.set_item("bond_strain_rms", residual.bond_strain_rms)?;
        out.set_item("angle_strain_rms", residual.angle_strain_rms)?;
        out.set_item("shifts", shifts)?;
        Ok((PyForceField { inner }, out))
    }
}
