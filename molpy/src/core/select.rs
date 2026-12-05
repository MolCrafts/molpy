//! Python face of the molrs selection language
//! (`molrs::core::Selection` / `Formula`).
//!
//! `molpy.core.Selection` (in `molpy/core/selector.py`) composes these with
//! regions; the native classes parse and evaluate.

use std::collections::HashMap;

use ndarray::Array1;
use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;

use molrs::core::Frame as CoreFrame;

use crate::array::ArrayArg1;
use crate::core::block::PyBlock;
use crate::core::frame::PyFrame;
use crate::error::select_error_to_pyerr;

/// Run `f` on the frame `target` is, or on a frame whose `atoms` block is
/// the block `target` is (sharing its columns, not copying them).
fn with_atoms<R>(target: &Bound<'_, PyAny>, f: impl FnOnce(&CoreFrame) -> R) -> PyResult<R> {
    if let Ok(frame) = target.cast::<PyFrame>() {
        return frame.borrow().with_frame(f);
    }
    if let Ok(block) = target.cast::<PyBlock>() {
        return block.borrow().with_block(|atoms| {
            let mut frame = CoreFrame::new();
            frame.insert("atoms", atoms.clone());
            f(&frame)
        });
    }
    Err(PyTypeError::new_err(format!(
        "expected a Frame or a Block, got {}",
        target.get_type().name()?
    )))
}

/// A parsed selection expression, evaluated by molrs.
///
/// The language is the one every molrs binding shares (see
/// ``molpy.core.Selection``): ``Selection("within 5 of (res_name LIG)")``
/// selects the same atoms here as in the browser.
///
/// Raises
/// ------
/// SelectError
///     If the text does not parse or is no condition.
#[pyclass(
    module = "molpy._core",
    name = "Selection",
    frozen,
    skip_from_py_object
)]
pub struct PySelection {
    inner: molrs::core::Selection,
}

#[pymethods]
impl PySelection {
    #[new]
    fn new(text: &str) -> PyResult<Self> {
        molrs::core::Selection::parse(text)
            .map(|inner| Self { inner })
            .map_err(select_error_to_pyerr)
    }

    /// The expression text.
    #[getter]
    fn text(&self) -> &str {
        self.inner.text()
    }

    /// One flag per atom of ``target`` (a Frame, or a Block of atoms).
    ///
    /// Parameters
    /// ----------
    /// target : Frame | Block
    ///     A frame (its ``atoms`` block; ``bonds`` and the box feed
    ///     ``bonded`` / ``within``) or a block of atoms.
    /// named : dict[str, numpy.ndarray] | None
    ///     The boolean masks ``$name`` refers to.
    ///
    /// Raises
    /// ------
    /// SelectError
    ///     If the expression cannot be evaluated on ``target``.
    #[pyo3(signature = (target, named=None))]
    fn mask<'py>(
        &self,
        py: Python<'py>,
        target: &Bound<'py, PyAny>,
        named: Option<HashMap<String, ArrayArg1<'py, bool>>>,
    ) -> PyResult<Bound<'py, PyArray1<bool>>> {
        let named: HashMap<String, Vec<bool>> = named
            .unwrap_or_default()
            .into_iter()
            .map(|(name, mask)| (name, mask.as_array().to_vec()))
            .collect();
        let mask = with_atoms(target, |frame| self.inner.mask(frame, &named))?
            .map_err(select_error_to_pyerr)?;
        Ok(Array1::from_vec(mask).into_pyarray(py))
    }

    fn __repr__(&self) -> String {
        format!("Selection({:?})", self.inner.text())
    }
}

/// A parsed formula: one number per atom, for a computed column.
///
/// Raises
/// ------
/// SelectError
///     If the text does not parse.
#[pyclass(module = "molpy.core", name = "Formula", frozen, skip_from_py_object)]
pub struct PyFormula {
    inner: molrs::core::Formula,
}

#[pymethods]
impl PyFormula {
    #[new]
    fn new(text: &str) -> PyResult<Self> {
        molrs::core::Formula::parse(text)
            .map(|inner| Self { inner })
            .map_err(select_error_to_pyerr)
    }

    /// The expression text.
    #[getter]
    fn text(&self) -> &str {
        self.inner.text()
    }

    /// One value per atom of ``target`` (a Frame, or a Block of atoms); a
    /// condition counts 1 where it holds, a null cell yields NaN.
    ///
    /// Raises
    /// ------
    /// SelectError
    ///     If the formula cannot be evaluated on ``target``.
    fn values<'py>(
        &self,
        py: Python<'py>,
        target: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let values =
            with_atoms(target, |frame| self.inner.values(frame))?.map_err(select_error_to_pyerr)?;
        Ok(Array1::from_vec(values).into_pyarray(py))
    }

    fn __repr__(&self) -> String {
        format!("Formula({:?})", self.inner.text())
    }
}
