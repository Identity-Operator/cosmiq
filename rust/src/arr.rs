//! The boundary with Python: every array comes in as a numpy array (torch's `.numpy()` view of a
//! CPU tensor, so no copy), borrowed through `numpy`'s checked borrows (a read-write array
//! can't alias another argument), and is used here only as a slice whose dtype, C-contiguity
//! and length have been checked against the call's own sizes. A mismatch raises ValueError
//! before any kernel runs; no address crosses the boundary as an integer.

use numpy::{Element, PyReadonlyArrayDyn, PyReadwriteArrayDyn};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

fn shape_error(name: &str, got: usize, want: usize) -> PyErr {
    PyValueError::new_err(format!(
        "cosmiq._rs: {name} has {got} elements, expected {want}"
    ))
}

/// A read-only array as a slice of exactly `len` elements.
pub(crate) fn ro<'a, T: Element>(
    a: &'a PyReadonlyArrayDyn<'_, T>,
    name: &str,
    len: usize,
) -> PyResult<&'a [T]> {
    let s = a
        .as_slice()
        .map_err(|_| PyValueError::new_err(format!("cosmiq._rs: {name} is not C-contiguous")))?;
    if s.len() != len {
        return Err(shape_error(name, s.len(), len));
    }
    Ok(s)
}

/// A read-only array of any length as a slice.
pub(crate) fn ro_all<'a, T: Element>(
    a: &'a PyReadonlyArrayDyn<'_, T>,
    name: &str,
) -> PyResult<&'a [T]> {
    a.as_slice()
        .map_err(|_| PyValueError::new_err(format!("cosmiq._rs: {name} is not C-contiguous")))
}

/// A read-write array as a mutable slice of exactly `len` elements.
pub(crate) fn rw<'a, T: Element>(
    a: &'a mut PyReadwriteArrayDyn<'_, T>,
    name: &str,
    len: usize,
) -> PyResult<&'a mut [T]> {
    let s = a
        .as_slice_mut()
        .map_err(|_| PyValueError::new_err(format!("cosmiq._rs: {name} is not C-contiguous")))?;
    if s.len() != len {
        return Err(shape_error(name, s.len(), len));
    }
    Ok(s)
}

/// ValueError unless `ok`.
pub(crate) fn check(ok: bool, what: &str) -> PyResult<()> {
    if ok {
        Ok(())
    } else {
        Err(PyValueError::new_err(format!("cosmiq._rs: {what}")))
    }
}
