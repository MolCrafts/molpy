//! Python bindings for `molrs::ff::forcefield` (`molpy.ff.forcefield`): the
//! [`ForceField`] container, its style / type handles ([`handles`]), its
//! IR-form conversions ([`forms`]) and per-row parameter columns
//! ([`param_columns`]). Force-field files are `molpy.io`'s
//! (`molrs::io`).
//!
//! The Python `dict` ↔ [`Params`](molrs::ff::ir::Params) conversions
//! every force-field binding uses ([`params_from_dict`], [`params_to_dict`],
//! [`array_param`]) live here, beside the type they convert.

mod forms;
pub mod handles;
mod param_columns;

use crate::array::ArrayArgDyn;
use pyo3::exceptions::PyTypeError;
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyCapsule, PyDict, PyList, PyString, PyTuple};

use molrs::ff::forcefield::ForceField;
use molrs_ffi::ForceFieldRef;

use crate::error::py_value_err;
use crate::ff::ir;

use numpy::ToPyArray;

/// Force-field definition metadata exposed to Python as `molpy.ff.forcefield.ForceField`.
///
/// Subclassable, like every core data class (molnex's `ForceField` extends it).
/// Styles and types
/// are read and written through their handles (:mod:`handles`).
#[pyclass(module = "molpy.ff.forcefield", name = "ForceField", subclass)]
pub struct PyForceField {
    pub(crate) inner: ForceField,
}

/// A Python force-field argument borrowed from its protocol provider.
pub(crate) struct ForceFieldArg<'py>(PyRef<'py, PyForceField>);

impl<'a, 'py> FromPyObject<'a, 'py> for ForceFieldArg<'py> {
    type Error = PyErr;

    fn extract(value: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        let native = crate::protocol::native::<PyForceField>(&value, "__molpy_forcefield__")?;
        Ok(Self(native.try_borrow()?))
    }
}

impl std::ops::Deref for ForceFieldArg<'_> {
    type Target = PyForceField;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

/// `value` as an array param: a numpy array of at least one dimension, or a
/// list or tuple of numbers (any nesting), converted to float64 by
/// ``numpy.asarray``; `None` for any other value (a 0-d array is a number). A
/// sequence numpy cannot make a numeric array of (strings, ragged nesting)
/// raises ``TypeError``.
pub(crate) fn array_param(value: &Bound<'_, PyAny>) -> PyResult<Option<ndarray::ArrayD<f64>>> {
    let py = value.py();
    let np = py.import("numpy")?;
    let is_array = if value.is_instance(&np.getattr("ndarray")?)? {
        value.getattr("ndim")?.extract::<usize>()? > 0
    } else {
        value.cast::<PyList>().is_ok() || value.cast::<PyTuple>().is_ok()
    };
    if !is_array {
        return Ok(None);
    }
    let converted = np
        .call_method1("asarray", (value, np.getattr("float64")?))
        .map_err(|e| {
            PyTypeError::new_err(format!(
                "an array param must be numbers of one rectangular shape: {e}"
            ))
        })?;
    let array: ArrayArgDyn<'_, f64> = converted.extract()?;
    Ok(Some(array.as_array().to_owned()))
}

/// `value` as a [`ParamValue`](molrs::ff::ir::ParamValue): a ``str`` is
/// text, an array (a numpy array or a nested list / tuple of numbers, stored
/// as float64) is an array, a number is a number; anything else raises
/// ``TypeError`` naming `key`.
pub(crate) fn param_from_py(
    key: &str,
    value: &Bound<'_, PyAny>,
) -> PyResult<molrs::ff::ir::ParamValue> {
    if let Ok(text) = value.cast::<PyString>() {
        Ok(text.to_str()?.into())
    } else if let Some(array) = array_param(value)? {
        Ok(array.into())
    } else if let Ok(number) = value.extract::<f64>() {
        Ok(number.into())
    } else {
        Err(PyTypeError::new_err(format!(
            "param '{key}' must be a number, a str or an array of numbers, got {}",
            value.get_type().name()?
        )))
    }
}

/// `value` as Python: a float, a str, or a new float64 numpy array.
pub(crate) fn param_to_py<'py>(
    py: Python<'py>,
    value: &molrs::ff::ir::ParamValue,
) -> PyResult<Bound<'py, PyAny>> {
    use molrs::ff::ir::ParamValue;
    Ok(match value {
        ParamValue::Num(v) => v.into_pyobject(py)?.into_any(),
        ParamValue::Text(s) => PyString::new(py, s).into_any(),
        ParamValue::Array(a) => a.to_pyarray(py).into_any(),
    })
}

/// Convert an optional Python ``dict[str, float | str | array]`` of parameters
/// into [`Params`](molrs::ff::ir::Params), one [`param_from_py`] per value.
/// A missing dict yields no params.
pub(crate) fn params_from_dict(
    params: Option<&Bound<'_, PyDict>>,
) -> PyResult<molrs::ff::ir::Params> {
    let mut out = molrs::ff::ir::Params::new();
    let Some(d) = params else {
        return Ok(out);
    };
    for (k, v) in d.iter() {
        let key = k.extract::<String>()?;
        let value = param_from_py(&key, &v)?;
        out.set(&key, value);
    }
    Ok(out)
}

/// `Send` wrapper around a `*mut ForceFieldRef` so it can ride inside a
/// `PyCapsule` (whose payload must be `Send`).
///
/// `ForceFieldRef` is `!Send` (it holds an `Rc`) and raw pointers are `!Send`,
/// but the capsule is only ever created, read, and destroyed while the Python
/// GIL is held, so no cross-thread `Rc` access occurs. `#[repr(transparent)]`
/// makes the capsule's `void*` reinterpretable as `*mut *mut ForceFieldRef`,
/// matching the frame convention a consumer resolves (mirrors
/// [`crate::core::frame`]'s `FrameRefPtr`).
#[repr(transparent)]
struct ForceFieldRefPtr(*mut ForceFieldRef);

// SAFETY: GIL-guarded, single-threaded use only — see the type-level doc.
unsafe impl Send for ForceFieldRefPtr {}

impl PyForceField {
    /// A new Python ``ForceField`` holding `inner`.
    pub(crate) fn from_core(py: Python<'_>, inner: ForceField) -> PyResult<Py<PyForceField>> {
        Py::new(py, PyForceField { inner })
    }

    /// Every style handle whose category `selection` names, in definition
    /// order.
    fn style_handles(
        slf: &Bound<'_, Self>,
        selection: &handles::Selection,
    ) -> PyResult<Vec<Py<PyAny>>> {
        let py = slf.py();
        let styles: Vec<(handles::Category, String)> = slf
            .try_borrow()?
            .inner
            .styles()
            .iter()
            .filter_map(|style| {
                let category = handles::Category::of_style(style);
                selection
                    .contains(&category)
                    .then(|| (category, style.name().to_owned()))
            })
            .collect();
        let ff = slf.clone().unbind();
        styles
            .iter()
            .map(|(category, name)| category.style_handle(py, &ff, name))
            .collect()
    }

    /// The pickled definition: `(name, declared units, declared special
    /// bonds, [(category, arity, style, params, [(type, endpoints,
    /// params)])])`.
    fn definition<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let styles = PyList::empty(py);
        for style in self.inner.styles() {
            let types = PyList::empty(py);
            for (name, endpoints, params) in style.type_rows() {
                types.append((name, endpoints, params_to_dict(py, params)?))?;
            }
            styles.append((
                style.category(),
                style.arity(),
                style.name(),
                params_to_dict(py, style.params())?,
                types,
            ))?;
        }
        let special_bonds = self
            .inner
            .special_bonds()
            .map(|sb| (sb.lj.to_vec(), sb.coul.to_vec()));
        (
            self.inner.name.clone(),
            self.inner.units().map(str::to_owned),
            special_bonds,
            styles,
        )
            .into_pyobject(py)
    }

    /// The force field a [`definition`](Self::definition) describes.
    #[allow(
        clippy::type_complexity,
        reason = "the pickled definition, see `definition`"
    )]
    fn from_definition(definition: &Bound<'_, PyAny>) -> PyResult<ForceField> {
        let (name, units, special_bonds, styles): (
            String,
            Option<String>,
            Option<([f64; 3], [f64; 3])>,
            Vec<(
                String,
                usize,
                String,
                Bound<'_, PyDict>,
                Vec<(String, Vec<String>, Bound<'_, PyDict>)>,
            )>,
        ) = definition.extract()?;
        let mut inner = ForceField::new(&name);
        if let Some(units) = units {
            inner.set_units(&units);
        }
        if let Some((lj, coul)) = special_bonds {
            inner.set_special_bonds(molrs::ff::ir::SpecialBonds { lj, coul });
        }
        for (category, arity, style_name, params, types) in styles {
            // The arity travels with the style: a category no registry of
            // the unpickling process declares is still a relation of it.
            let style = inner
                .def_style_with_arity(
                    &category,
                    arity,
                    &style_name,
                    params_from_dict(Some(&params))?,
                )
                .map_err(ir::def_err)?;
            for (type_name, endpoints, params) in types {
                let endpoints: Vec<&str> = endpoints.iter().map(String::as_str).collect();
                style
                    .def_type(&type_name, &endpoints, params_from_dict(Some(&params))?)
                    .map_err(ir::def_err)?;
            }
        }
        Ok(inner)
    }
}

/// `params` as a dict: numbers, strings, and arrays as new float64 numpy
/// arrays.
pub(crate) fn params_to_dict<'py>(
    py: Python<'py>,
    params: &molrs::ff::ir::Params,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    for (key, value) in params.iter() {
        out.set_item(key, param_to_py(py, value)?)?;
    }
    Ok(out)
}

#[pymethods]
impl PyForceField {
    /// Construct an empty force field. Populate it with :meth:`def_style` and
    /// the style handles' ``def_type``, or load one with a reader
    /// (:func:`molpy.io.read_openmm_forcefield`, …). ``units`` declares the unit system
    /// when given; left out, the force field declares none and :attr:`units`
    /// reads ``"real"``.
    #[new]
    #[pyo3(signature = (name = "forcefield", units = None))]
    fn new(name: &str, units: Option<&str>) -> Self {
        let mut inner = ForceField::new(name);
        if let Some(units) = units {
            inner.set_units(units);
        }
        Self { inner }
    }

    #[getter]
    fn name(&self) -> String {
        self.inner.name.clone()
    }

    /// An independent copy of the native definition, with the same registry,
    /// styles, parameter rows, units and special-bond scales.
    fn copy(&self) -> Self {
        Self {
            inner: self.inner.clone(),
        }
    }

    /// Borrow this definition through the MolPy force-field protocol.
    fn __molpy_forcefield__(slf: Py<Self>) -> Py<Self> {
        slf
    }

    /// The unit system the parameters are expressed in (a LAMMPS ``units``
    /// name), or ``None`` when none is declared.
    #[getter]
    fn units(&self) -> Option<String> {
        self.inner.units().map(str::to_owned)
    }

    /// The nonbonded treatment this force field's pair styles state, each
    /// read by its declared role (molrs ``ForceField::nonbonded``).
    ///
    /// Parameters
    /// ----------
    /// length_unit
    ///     The unit the cutoffs are returned in (a unit-registry name such as
    ///     ``"nanometer"``), converted from the length unit of the declared
    ///     ``units``; ``None`` keeps the force field's own unit.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     An unregistered pair style, a non-numeric ``cutoff``, or a cutoff
    ///     that cannot be converted (undeclared or reduced ``units``).
    #[pyo3(signature = (length_unit=None))]
    fn nonbonded(&self, length_unit: Option<&str>) -> PyResult<PyNonbonded> {
        let nb = self
            .inner
            .nonbonded(length_unit)
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        Ok(PyNonbonded {
            coulomb: nb.coulomb.map(|range| match range {
                molrs::ff::ir::CoulombRange::Cut => "cut",
                molrs::ff::ir::CoulombRange::Long => "long",
            }),
            coulomb_cutoff: nb.coulomb_cutoff,
            vdw_cutoff: nb.vdw_cutoff,
        })
    }

    /// Merge ``other`` into this force field, in place, and return ``self``.
    ///
    /// The union of both definitions: ``other``'s new styles and types are
    /// defined through the same primitives. A style or type both define is
    /// one definition when the two price alike — the parameters the style's
    /// spec declares, defaults filled in, numbers equal within a relative
    /// 1e-6 (annotations, estimate provenance and a reader's bookkeeping such
    /// as a prmtop atom type's ``id`` take no part) — and this force field's
    /// is kept; otherwise it raises ``ValueError``. Declared ``units`` and
    /// ``special_bonds`` are adopted when this force field declares none; two
    /// declared values that differ raise ``ValueError``. On error nothing
    /// changes.
    fn merge<'py>(
        slf: &Bound<'py, Self>,
        other: &Bound<'py, PyForceField>,
    ) -> PyResult<Bound<'py, Self>> {
        // Merging a force field into itself is the identical overlap: a no-op
        // (and borrowing it both ways at once would fail).
        if !slf.is(other) {
            let other = other.borrow();
            slf.borrow_mut()
                .inner
                .merge(&other.inner)
                .map_err(py_value_err)?;
        }
        Ok(slf.clone())
    }

    /// The special-bond triples ``(lj, coul)``, each ``[1-2, 1-3, 1-4]`` —
    /// what :meth:`set_special_bonds` declared, or ``None`` when the force
    /// field declares none (compiling a pair style then raises).
    #[getter]
    fn special_bonds(&self) -> Option<([f64; 3], [f64; 3])> {
        self.inner.special_bonds().map(|sb| (sb.lj, sb.coul))
    }

    /// Replace ``mol``'s ``cmaps`` terms, in place, by the CMAP crossterms its
    /// dihedrals and this force field's ``cmap`` rows define; return their
    /// number.
    ///
    /// A crossterm is five atoms ``(a, b, c, d, e)`` whose dihedrals
    /// ``(a, b, c, d)`` and ``(b, c, d, e)`` are both dihedrals of ``mol`` (in
    /// either stored direction) and whose atom ``type`` labels equal a
    /// ``cmap`` row's ``itom`` … ``mtom`` in that order — never reversed. Each
    /// is one ``cmaps`` term with ``type`` = the row's name; ``mol.to_frame()``
    /// writes them as the ``cmaps`` block.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     Cmap rows in two styles, two rows on the same five types, a path
    ///     that matches one row forward and another backward, or an untyped
    ///     dihedral atom. ``mol`` is unchanged.
    fn assign_cmaps(&self, mol: &Bound<'_, crate::core::molgraph::PyAtomistic>) -> PyResult<usize> {
        self.inner
            .assign_cmaps(mol.try_borrow_mut()?.core_mut())
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))
    }

    /// Declare both LJ and Coulomb special-bond triples (1-2, 1-3, 1-4).
    ///
    /// Length-3 sequences required; a wrong length raises ``ValueError``.
    /// Entry ``[k]`` weighs the frame's special pairs (``pairs`` rows) of
    /// ``n_bonds`` ``k + 1``, a row's own ``lj_scale`` / ``coul_scale`` cell
    /// aside.
    fn set_special_bonds(&mut self, lj: [f64; 3], coul: [f64; 3]) {
        self.inner
            .set_special_bonds(molrs::ff::ir::SpecialBonds { lj, coul });
    }

    /// Export this force field's FFI handle as a ``PyCapsule``.
    ///
    /// The force-field analogue of :meth:`Frame._ffi_frameref_capsule`. The
    /// capsule wraps a :class:`molrs_ffi.ForceFieldRef` that **shares** this
    /// force field's parameters (one ``Rc`` clone — no deep copy), so a
    /// downstream Rust consumer (e.g. the molpack relaxer) can resolve it and
    /// compile potentials with **no marshalling**. The capsule's ``void*`` is
    /// ``*mut *mut`` :class:`molrs_ffi.ForceFieldRef`, matching the frame
    /// convention; its name is ``molrs_ffi::abi::forcefield_capsule_name()``
    /// — ``"molrs.ForceFieldRef/<fingerprint>"``, carrying the build
    /// fingerprint so a consumer with another handle layout fails the name
    /// check cleanly. The capsule's
    /// destructor reclaims the boxed handle, dropping its ``Rc``.
    ///
    /// Returns
    /// -------
    /// capsule
    ///     A ``PyCapsule`` named ``"molrs.ForceFieldRef/<fingerprint>"``.
    fn _ffi_forcefield_capsule<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyCapsule>> {
        // Box a shared handle (Rc clone of this force field) and hand the raw
        // pointer to the capsule. See `ForceFieldRefPtr` for the Send / layout
        // contract.
        let raw = ForceFieldRefPtr(Box::into_raw(Box::new(ForceFieldRef::new(
            self.inner.clone(),
        ))));
        let name = molrs_ffi::abi::forcefield_capsule_name().to_owned();
        PyCapsule::new_with_destructor(py, raw, Some(name), |ptr: ForceFieldRefPtr, _ctx| {
            // SAFETY: `ptr.0` came from `Box::into_raw` above and is reclaimed
            // exactly once when the capsule dies.
            drop(unsafe { Box::from_raw(ptr.0) });
        })
    }

    // -- styles: defined here, read and written through their handles ----------

    /// Define the ``category`` style ``name`` with style-level ``params``
    /// (numbers and strings, e.g. ``{"cutoff": 10.0, "mixing": "geometric"}``)
    /// and return its handle (``AtomStyle`` … ``PairStyle``, ``CmapStyle``),
    /// whose typed ``def_type`` defines types. Any other category the
    /// force-field IR registry declares (``drude``, a registered custom
    /// category, …), or one this force field holds already, returns a
    /// ``RelationStyle``, whose ``def_type(name, *endpoints, **params)``
    /// takes as many endpoints as the category's arity. Re-defining it with
    /// equal ``params`` keeps the existing style.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     On different ``params`` for an existing style, or an unknown
    ///     category.
    #[pyo3(signature = (category, name, params = None))]
    fn def_style(
        slf: &Bound<'_, Self>,
        category: &str,
        name: &str,
        params: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let params = params_from_dict(params)?;
        let category = {
            let mut ff = slf.try_borrow_mut()?;
            let style = ff
                .inner
                .def_style(category, name, params)
                .map_err(ir::def_err)?;
            handles::Category::of_style(style)
        };
        category.style_handle(slf.py(), &slf.clone().unbind(), name)
    }

    /// The ``category`` style ``name``, or ``None``.
    fn get_style(slf: &Bound<'_, Self>, category: &str, name: &str) -> PyResult<Option<Py<PyAny>>> {
        let Some(category) = slf
            .try_borrow()?
            .inner
            .get_style(category, name)
            .map(handles::Category::of_style)
        else {
            return Ok(None);
        };
        category
            .style_handle(slf.py(), &slf.clone().unbind(), name)
            .map(Some)
    }

    /// The styles of a category, in definition order — a name (``"bond"``)
    /// or a style class (``BondStyle``; ``RelationStyle`` selects every
    /// category beyond the seven, ``Style`` every category). The one listing
    /// door: every style is ``get_styles(Style)``.
    fn get_styles(slf: &Bound<'_, Self>, category: &Bound<'_, PyAny>) -> PyResult<Vec<Py<PyAny>>> {
        let selection = handles::Category::selected(category, &slf.try_borrow()?.inner)?;
        Self::style_handles(slf, &selection)
    }

    /// The types of a category — a name (``"bond"``) or a type class
    /// (``BondType``; ``RelationType`` selects every category beyond the
    /// seven, ``ForceFieldType`` every category) — style by style.
    fn get_types(slf: &Bound<'_, Self>, category: &Bound<'_, PyAny>) -> PyResult<Vec<Py<PyAny>>> {
        let py = slf.py();
        let mut types = Vec::new();
        let selection = handles::Category::selected(category, &slf.try_borrow()?.inner)?;
        for style in Self::style_handles(slf, &selection)? {
            types.extend(
                style
                    .bind(py)
                    .call_method0(intern!(py, "get_types"))?
                    .extract::<Vec<Py<PyAny>>>()?,
            );
        }
        Ok(types)
    }

    // -- pickling ----------------------------------------------------------------

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyTuple>> {
        let py = slf.py();
        let definition = slf.try_borrow()?.definition(py)?;
        crate::pickle::reduce_with_state(
            slf.as_any(),
            PyTuple::empty(py),
            PyTuple::new(py, [definition])?.into_any(),
        )
    }

    fn __setstate__(&mut self, state: (Bound<'_, PyAny>,)) -> PyResult<()> {
        self.inner = Self::from_definition(&state.0)?;
        Ok(())
    }

    fn __repr__(&self) -> String {
        format!(
            "ForceField(name='{}', styles={})",
            self.inner.name,
            self.inner.styles().len()
        )
    }
}

/// The nonbonded treatment a force field's pair styles state
/// (``ForceField.nonbonded``).
///
/// Attributes
/// ----------
/// coulomb : str | None
///     ``"long"`` (Ewald / PME), ``"cut"`` (truncated), or ``None`` when the
///     force field has no Coulomb style.
/// coulomb_cutoff : float | None
///     The Coulomb styles' largest ``cutoff``.
/// vdw_cutoff : float | None
///     The dispersion styles' largest ``cutoff``.
#[pyclass(
    module = "molpy.ff.forcefield",
    name = "Nonbonded",
    frozen,
    skip_from_py_object
)]
pub struct PyNonbonded {
    #[pyo3(get)]
    coulomb: Option<&'static str>,
    #[pyo3(get)]
    coulomb_cutoff: Option<f64>,
    #[pyo3(get)]
    vdw_cutoff: Option<f64>,
}

/// Register `molpy.ff.forcefield`: the container and its handles.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyForceField>()?;
    m.add_class::<PyNonbonded>()?;
    handles::register(m)?;
    Ok(())
}
