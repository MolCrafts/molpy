//! Borrow the native object supplied by a molecular-data protocol.

use pyo3::PyTypeInfo;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;

/// `None` means this object has no such protocol. A provider's exception or
/// an invalid return type is an error, including at coordinate-array overloads.
pub(crate) fn try_native<'py, T: PyTypeInfo>(
    obj: &Bound<'py, PyAny>,
    hook: &str,
) -> PyResult<Option<Bound<'py, T>>> {
    if let Ok(native) = obj.cast::<T>() {
        return Ok(Some(native.clone()));
    }
    let Some(method) = obj.getattr_opt(hook)? else {
        return Ok(None);
    };
    if !method.is_callable() {
        return Err(PyTypeError::new_err(format!("{hook} must be callable")));
    }
    let value = method.call0()?;
    match value.cast_into::<T>() {
        Ok(native) => Ok(Some(native)),
        Err(err) => Err(PyTypeError::new_err(format!(
            "{hook}() must return a native {}: {err}",
            T::type_object(obj.py()).qualname()?
        ))),
    }
}

pub(crate) fn native<'py, T: PyTypeInfo>(
    obj: &Bound<'py, PyAny>,
    hook: &str,
) -> PyResult<Bound<'py, T>> {
    if let Some(native) = try_native(obj, hook)? {
        return Ok(native);
    }
    Err(PyTypeError::new_err(format!(
        "expected a {} or an object implementing {hook}(), got {}",
        T::type_object(obj.py()).qualname()?,
        obj.get_type().qualname()?
    )))
}
