//! The ``missing`` argument of the table typifiers, and the estimators it takes
//! (`molrs::ff::typifier::{MissingPolicy, Parmchk, Analogy}`).

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use pyo3::{Borrowed, FromPyObject};

use molrs::ff::typifier::{Analogy, MissingPolicy, Parmchk};

/// What ``missing`` was given: ``"error"``, ``"skip"``, a :class:`Parmchk` or
/// an :class:`Analogy`.
#[derive(Default)]
pub(super) struct PyMissing(pub(super) MissingPolicy);

impl<'a, 'py> FromPyObject<'a, 'py> for PyMissing {
    type Error = PyErr;

    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        if let Ok(parmchk) = obj.cast::<PyParmchk>() {
            return Ok(Self(parmchk.get().0.into()));
        }
        if let Ok(analogy) = obj.cast::<PyAnalogy>() {
            return Ok(Self(analogy.get().0.clone().into()));
        }
        let Ok(name) = obj.extract::<&str>() else {
            return Err(PyTypeError::new_err(format!(
                "missing must be 'error', 'skip', a Parmchk or an Analogy, got {}",
                obj.get_type().name()?
            )));
        };
        match name {
            "error" => Ok(Self(MissingPolicy::Error)),
            "skip" => Ok(Self(MissingPolicy::Skip)),
            _ => Err(PyValueError::new_err(format!(
                "missing must be 'error', 'skip', a Parmchk or an Analogy, got '{name}'"
            ))),
        }
    }
}

/// Estimate the bonded terms GAFF lacks as AmberTools' ``parmchk2`` does —
/// ``molpy.ff.typifier.Parmchk``.
///
/// For ``GaffTypifier(missing=...)`` and ``Gaff2Typifier(missing=...)``: the
/// result is what antechamber, parmchk2 and tleap would build. No program is
/// run. An estimated term's type carries ``estimated``, ``estimate_penalty``,
/// ``estimate_method`` and ``estimate_analog``.
///
/// Parameters
/// ----------
/// max_penalty : float, optional
///     Refuse a molecule with an estimate above this penalty; one equal to it
///     is accepted. ``None`` (default) accepts any. Below 10 is reliable, 10
///     to 50 wants a look, above 50 is poor.
///
/// Raises
/// ------
/// ValueError
///     If ``max_penalty`` is negative or not a number.
///
/// Examples
/// --------
/// >>> gaff2 = molpy.ff.typifier.Gaff2Typifier(missing=Parmchk(max_penalty=50.0))
#[pyclass(module = "molpy.ff.typifier", name = "Parmchk", frozen)]
pub struct PyParmchk(Parmchk);

#[pymethods]
impl PyParmchk {
    #[new]
    #[pyo3(signature = (*, max_penalty = None))]
    fn new(max_penalty: Option<f64>) -> PyResult<Self> {
        let parmchk = match max_penalty {
            Some(limit) => Parmchk::with_max_penalty(limit).map_err(PyValueError::new_err)?,
            None => Parmchk::new(),
        };
        Ok(Self(parmchk))
    }

    /// The highest penalty accepted; ``None`` for no limit.
    #[getter]
    fn max_penalty(&self) -> Option<f64> {
        self.0.max_penalty()
    }

    fn __repr__(&self) -> String {
        match self.0.max_penalty() {
            Some(limit) => format!("Parmchk(max_penalty={limit:?})"),
            None => "Parmchk()".to_owned(),
        }
    }
}

/// Give missing bonded terms the parameters of rows you name —
/// ``molpy.ff.typifier.Analogy``.
///
/// Nothing is searched or scored. A borrowed term's type carries
/// ``estimated``, ``estimate_method`` and ``estimate_analog``, and no
/// ``estimate_penalty``. A term the table covers borrows nothing.
///
/// Parameters
/// ----------
/// borrow : dict[str, str]
///     Missing type name → the type name whose parameters it takes, both of
///     the same force field, by atom type or by class, read from either end.
///
/// Raises
/// ------
/// ValueError
///     If a name is not that of a bond, angle, dihedral or improper, or a pair
///     differs in length. A row the force field does not have is refused by
///     the typifier the analogy is given to.
///
/// Examples
/// --------
/// >>> borrow = Analogy({"CT-SB_clp": "CT-SO_clp"})
/// >>> typifier = molpy.ff.typifier.OplsAaTypifier.clp(missing=borrow)
#[pyclass(module = "molpy.ff.typifier", name = "Analogy", frozen)]
pub struct PyAnalogy(Analogy);

#[pymethods]
impl PyAnalogy {
    #[new]
    fn new(borrow: &Bound<'_, PyDict>) -> PyResult<Self> {
        let pairs = borrow
            .iter()
            .map(|(missing, row)| Ok((missing.extract::<String>()?, row.extract::<String>()?)))
            .collect::<PyResult<Vec<_>>>()?;
        Analogy::new(pairs).map(Self).map_err(PyValueError::new_err)
    }

    /// The published rows lent to the terms CL&P does not publish: an alkyl
    /// group on a sulfonylimide sulfur, and an ester oxygen two carbons from a
    /// nitrogen. For :meth:`OplsAaTypifier.clp`.
    #[staticmethod]
    fn clp() -> Self {
        Self(Analogy::clp())
    }

    fn __repr__(&self) -> String {
        let pairs: Vec<String> = self
            .0
            .pairs()
            .map(|(missing, borrowed)| format!("'{missing}': '{borrowed}'"))
            .collect();
        format!("Analogy({{{}}})", pairs.join(", "))
    }
}
