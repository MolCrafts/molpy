//! `molpy.op` — the pure numeric base (`molrs::op`): weighted superposition,
//! centroids, NeRF placement and axis–angle rotations over `float64` numpy
//! arrays.
//!
//! Registered as a submodule of `_core`, like `md`. Points cross as `(k, 3)`
//! arrays and rotations as `(3, 3)` row-major matrices. A
//! wrong shape is a `ValueError` naming the argument; a
//! [`SuperpositionError`](molrs::op::SuperpositionError) is a `ValueError`
//! carrying the Rust message.

use crate::array::ArrayArgDyn;
use molrs::op;
use molrs::op::Rigid;
use molrs::op::{DEFAULT_GAP_TOL, Freedom, Superposition};
use molrs::op::{Mat3, Vec3};
use ndarray::{Array1, Array2, Array3};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArray3, PyArrayDyn};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::error::py_value_err;

// ---------------------------------------------------------------------------
// Array seams shared with the leaf `replicate`
// ---------------------------------------------------------------------------

/// Read an `(n, 3)` float64 array as points, refusing any other shape.
pub(crate) fn points_from_array(array: &ArrayArgDyn<'_, f64>, name: &str) -> PyResult<Vec<Vec3>> {
    let view = array.as_array();
    let shape = view.shape();
    if shape.len() != 2 || shape[1] != 3 {
        return Err(PyValueError::new_err(format!(
            "{name} must have shape (n, 3), got {shape:?}"
        )));
    }
    Ok(view
        .rows()
        .into_iter()
        .map(|row| [row[0], row[1], row[2]])
        .collect())
}

/// Read an `(n, 3, 3)` float64 array as row-major rotation matrices.
pub(crate) fn matrices_from_array(array: &ArrayArgDyn<'_, f64>, name: &str) -> PyResult<Vec<Mat3>> {
    let view = array.as_array();
    let shape = view.shape();
    if shape.len() != 3 || shape[1] != 3 || shape[2] != 3 {
        return Err(PyValueError::new_err(format!(
            "{name} must have shape (n, 3, 3), got {shape:?}"
        )));
    }
    Ok((0..shape[0])
        .map(|c| std::array::from_fn(|i| std::array::from_fn(|j| view[[c, i, j]])))
        .collect())
}

/// Pair `rotations (N, 3, 3)` with `translations (N, 3)` into rigid motions.
pub(crate) fn rigids_from_arrays(
    rotations: &ArrayArgDyn<'_, f64>,
    translations: &ArrayArgDyn<'_, f64>,
) -> PyResult<Vec<Rigid>> {
    let rotations = matrices_from_array(rotations, "rotations")?;
    let translations = points_from_array(translations, "translations")?;
    if rotations.len() != translations.len() {
        return Err(PyValueError::new_err(format!(
            "rotations and translations disagree in count: {} vs {}",
            rotations.len(),
            translations.len()
        )));
    }
    Ok(rotations
        .into_iter()
        .zip(translations)
        .map(|(rotation, translation)| Rigid {
            rotation,
            translation,
        })
        .collect())
}

pub(crate) fn points_to_py<'py>(py: Python<'py>, points: &[Vec3]) -> Bound<'py, PyArray2<f64>> {
    Array2::from_shape_fn((points.len(), 3), |(i, j)| points[i][j]).into_pyarray(py)
}

fn rotation_from_array(rotation: &ArrayArgDyn<'_, f64>) -> PyResult<Mat3> {
    let view = rotation.as_array();
    if view.shape() != [3, 3] {
        return Err(PyValueError::new_err(format!(
            "rotation must have shape (3, 3), got {:?}",
            view.shape()
        )));
    }
    Ok(std::array::from_fn(|i| {
        std::array::from_fn(|j| view[[i, j]])
    }))
}

/// Apply a proper rigid motion to all points in input order.
///
/// Args:
///     points: A float64 array of shape (N, 3).
///     rotation: A proper (3, 3) rotation acting on column vectors.
///     translation: Three components to add after rotation.
///
/// Returns:
///     A new float64 array (N, 3) in the same length unit as the points.
///
/// Raises:
///     ValueError: Invalid shape, reflection, non-orthogonal rotation
///         or non-finite translation or result.
#[pyfunction(name = "transform_points")]
fn py_transform_points<'py>(
    py: Python<'py>,
    points: ArrayArgDyn<'_, f64>,
    rotation: ArrayArgDyn<'_, f64>,
    translation: Vec3,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let motion = Rigid {
        rotation: rotation_from_array(&rotation)?,
        translation,
    };
    let points = points_from_array(&points, "points")?;
    let result = motion.transform_points(&points).map_err(py_value_err)?;
    Ok(points_to_py(py, &result))
}

/// Reflect selected points across the plane through the given origin.
///
/// Args:
///     points: Cartesian float64 array of shape (N, 3).
///     normal: A finite nonzero vector perpendicular to the plane.
///     origin: Three Cartesian coordinates of a point in the plane.
///
/// Returns:
///     A new float64 array (N, 3) in input order. The sign and length
///     of the normal do not affect which plane is used.
///
/// Raises:
///     ValueError: Invalid point shape, undefined plane or non-finite result.
#[pyfunction(name = "reflect_points")]
fn py_reflect_points<'py>(
    py: Python<'py>,
    points: ArrayArgDyn<'_, f64>,
    normal: Vec3,
    origin: Vec3,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let points = points_from_array(&points, "points")?;
    let result = op::reflect_points(&points, normal, origin).map_err(py_value_err)?;
    Ok(points_to_py(py, &result))
}

pub(crate) fn matrix_to_py<'py>(py: Python<'py>, m: &Mat3) -> Bound<'py, PyArray2<f64>> {
    Array2::from_shape_fn((3, 3), |(i, j)| m[i][j]).into_pyarray(py)
}

pub(crate) fn vector_to_py<'py>(py: Python<'py>, v: &Vec3) -> Bound<'py, PyArray1<f64>> {
    Array1::from(v.to_vec()).into_pyarray(py)
}

/// Validate the weight axis and copy a potentially strided vector.
fn read_weights(weights: ArrayArgDyn<'_, f64>) -> PyResult<Vec<f64>> {
    let view = weights.as_array();
    if view.ndim() != 1 {
        return Err(PyValueError::new_err(format!(
            "weights must have shape (k,), got {:?}",
            view.shape()
        )));
    }
    Ok(view.iter().copied().collect())
}

/// Read `weights`, or `k` ones when `None`.
fn weights_or_uniform(weights: Option<ArrayArgDyn<'_, f64>>, k: usize) -> PyResult<Vec<f64>> {
    weights.map_or_else(|| Ok(vec![1.; k]), read_weights)
}

// ---------------------------------------------------------------------------
// Superposition
// ---------------------------------------------------------------------------

/// The best-fit proper rigid motion ``target ≈ rotation @ reference + translation``
/// returned by :func:`molpy.op.superpose`. Frozen.
///
/// Attributes
/// ----------
/// rotation : ndarray, shape (3, 3), float64
///     A proper rotation (orthogonal, determinant +1), row-major.
/// translation : ndarray, shape (3,), float64
///     In the coordinates' length unit (Å in molrs), applied after the
///     rotation.
/// rmsd : float
///     Weighted root-mean-square deviation of the fit, in the coordinates'
///     length unit (Å).
/// singular_values : ndarray, shape (3,), float64
///     Decreasing singular values of the centered cross-covariance sum,
///     including weights without division by their sum.
/// rho : float
///     Scale-free eigen-gap (dimensionless); 0 when ``freedom == "free"``.
/// center : ndarray, shape (3,), float64
///     Weighted target centroid in Å (the point a spin axis passes through).
/// freedom : str
///     ``"unique"``, ``"spin"`` (rotation about ``axis`` is undetermined) or
///     ``"free"`` (no rotation determined; ``rotation`` is the identity).
/// axis : ndarray, shape (3,), float64, or None
///     The unit spin axis; ``None`` unless ``freedom == "spin"``.
#[pyclass(
    module = "molpy.op",
    name = "Superposition",
    frozen,
    skip_from_py_object
)]
pub struct PySuperposition {
    pub(crate) inner: Superposition,
}

impl PySuperposition {
    pub(crate) fn from_core(inner: Superposition) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PySuperposition {
    #[getter]
    fn rotation<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        matrix_to_py(py, &self.inner.rigid.rotation)
    }

    #[getter]
    fn translation<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vector_to_py(py, &self.inner.rigid.translation)
    }

    #[getter]
    fn rmsd(&self) -> f64 {
        self.inner.rmsd
    }

    #[getter]
    fn singular_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vector_to_py(py, &self.inner.singular_values)
    }

    #[getter]
    fn rho(&self) -> f64 {
        self.inner.rho
    }

    #[getter]
    fn center<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vector_to_py(py, &self.inner.center)
    }

    #[getter]
    fn freedom(&self) -> &'static str {
        match self.inner.freedom {
            Freedom::Unique => "unique",
            Freedom::Spin { .. } => "spin",
            Freedom::Free => "free",
        }
    }

    #[getter]
    fn axis<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        match self.inner.freedom {
            Freedom::Spin { axis } => Some(vector_to_py(py, &axis)),
            Freedom::Unique | Freedom::Free => None,
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "Superposition(freedom='{}', rmsd={}, rho={})",
            self.freedom(),
            self.inner.rmsd,
            self.inner.rho
        )
    }
}

// ---------------------------------------------------------------------------
// Free operations
// ---------------------------------------------------------------------------

/// Best-fit proper rigid motion mapping ``reference`` onto ``target``.
///
/// Parameters
/// ----------
/// reference, target : ndarray, shape (k, 3), float64
/// weights : ndarray, shape (k,), float64, optional
///     Per-point weights; uniform when omitted. Zero-weight points are dropped.
/// gap_tol : float, keyword-only
///     Eigen-gap below which the rotation is reported ``"spin"``;
///     :data:`DEFAULT_GAP_TOL` by default.
///
/// Returns
/// -------
/// Superposition
///
/// Raises
/// ------
/// ValueError
///     On a shape other than ``(k, 3)``, a length mismatch, a negative or
///     non-finite weight, a non-finite coordinate, or no positive weight.
#[pyfunction(name = "superpose")]
#[pyo3(signature = (reference, target, weights=None, *, gap_tol=DEFAULT_GAP_TOL))]
fn py_superpose(
    reference: ArrayArgDyn<'_, f64>,
    target: ArrayArgDyn<'_, f64>,
    weights: Option<ArrayArgDyn<'_, f64>>,
    gap_tol: f64,
) -> PyResult<PySuperposition> {
    let reference = points_from_array(&reference, "reference")?;
    let target = points_from_array(&target, "target")?;
    let weights = weights_or_uniform(weights, reference.len())?;
    op::superpose(&reference, &target, &weights, gap_tol)
        .map(PySuperposition::from_core)
        .map_err(py_value_err)
}

type FloatArrayPair<'py> = (Bound<'py, PyArrayDyn<f64>>, Bound<'py, PyArrayDyn<f64>>);

/// Subtract a centroid from each frame without changing the input.
///
/// Args:
///     points: Finite coordinates (N, 3) or (frames, N, 3).
///     weights: Shared nonnegative weights (N,), uniform when omitted.
///
/// Returns:
///     The centered coordinates and the removed centers (3,) or (frames, 3).
///
/// Raises:
///     ValueError: Empty or malformed input, invalid values or no positive weight.
#[pyfunction(name = "center_points", signature=(points, weights=None))]
fn py_center_points<'py>(
    py: Python<'py>,
    points: ArrayArgDyn<'_, f64>,
    weights: Option<ArrayArgDyn<'_, f64>>,
) -> PyResult<FloatArrayPair<'py>> {
    let weights = weights.map(read_weights).transpose()?;
    let (positions, centers) =
        op::center_points(points.as_array(), weights.as_deref()).map_err(py_value_err)?;
    Ok((positions.into_pyarray(py), centers.into_pyarray(py)))
}

/// Compute a net force and a torque per sample about the chosen origin.
///
/// Args:
///     positions: Unwrapped lever arms of shape (..., atoms, 3) relative to the origin.
///     forces: Cartesian forces of the same shape and in the same atom order.
///
/// Returns:
///     Arrays of net forces and torques, each shaped (..., 3).
///
/// Raises:
///     ValueError: Invalid or mismatched shapes, empty atom sets or nonfinite values.
#[pyfunction(name = "force_resultants")]
fn py_force_resultants<'py>(
    py: Python<'py>,
    positions: ArrayArgDyn<'_, f64>,
    forces: ArrayArgDyn<'_, f64>,
) -> PyResult<FloatArrayPair<'py>> {
    let (force, torque) =
        op::force_resultants(positions.as_array(), forces.as_array()).map_err(py_value_err)?;
    Ok((force.into_pyarray(py), torque.into_pyarray(py)))
}

/// Construct all frames tied for the longest radial and transverse directions.
///
/// Args:
///     points: Finite (N, 3) coordinates relative to the chosen origin.
///     atol: Absolute length tolerance for ties and vanishing axes.
///     rtol: Relative length tolerance for ties, in [0, 1).
///
/// Returns:
///     Orthonormal column axes (M, 3, 3) in anchor order. Both signs of
///     the y axis are included, right-handed first. The z axis is radial.
///
/// Raises:
///     ValueError: Invalid input or no radial direction.
#[pyfunction(name = "radial_frames",signature=(points, *, atol=1e-10, rtol=1e-10))]
fn py_radial_frames<'py>(
    py: Python<'py>,
    points: ArrayArgDyn<'_, f64>,
    atol: f64,
    rtol: f64,
) -> PyResult<Bound<'py, PyArray3<f64>>> {
    let points = points_from_array(&points, "points")?;
    let frames = py
        .detach(move || op::radial_frames(&points, atol, rtol))
        .map_err(py_value_err)?;
    Ok(Array3::from_shape_fn((frames.len(), 3, 3), |(k, i, j)| frames[k][i][j]).into_pyarray(py))
}

type PrincipalAxes<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray2<f64>>);

/// Return unit principal axes and their variances for a weighted cloud.
///
/// Args:
///     points: Finite float64 array (N, 3), in Å.
///     weights: Nonnegative per-point weights, uniform when omitted.
///
/// Returns:
///     Variances in decreasing order (Å²) and a right-handed (3, 3)
///     matrix of corresponding column axes. Repeated variances have
///     no unique axes within their common subspace.
///
/// Raises:
///     ValueError: Invalid coordinates or weights, or no positive weight.
#[pyfunction(name = "principal_axes")]
#[pyo3(signature=(points, weights=None))]
fn py_principal_axes<'py>(
    py: Python<'py>,
    points: ArrayArgDyn<'_, f64>,
    weights: Option<ArrayArgDyn<'_, f64>>,
) -> PyResult<PrincipalAxes<'py>> {
    let points = points_from_array(&points, "points")?;
    let weights = weights_or_uniform(weights, points.len())?;
    let (values, vectors) = op::principal_axes(&points, &weights).map_err(py_value_err)?;
    Ok((vector_to_py(py, &values), matrix_to_py(py, &vectors)))
}

/// Construct a right-handed orthonormal frame from two directions.
///
/// Args:
///     primary: Vector defining the first axis.
///     secondary: Its component normal to the first axis defines the second.
///
/// Returns:
///     A (3, 3) matrix whose columns are the three unit axes.
///
/// Raises:
///     ValueError: The vectors do not define two independent directions.
#[pyfunction(name = "orthonormal_frame")]
fn py_orthonormal_frame<'py>(
    py: Python<'py>,
    primary: Vec3,
    secondary: Vec3,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    op::orthonormal_frame(primary, secondary)
        .map(|m| matrix_to_py(py, &m))
        .ok_or_else(|| PyValueError::new_err("expected two independent directions"))
}

/// Length of each Cartesian vector, retaining all leading dimensions.
///
/// Args:
///     vectors: Float64 array of shape (..., 3).
///
/// Returns:
///     The lengths as a float64 array, including zero for a zero vector.
///
/// Raises:
///     ValueError: Malformed vectors or non-finite lengths.
#[pyfunction(name = "vector_lengths")]
fn py_vector_lengths<'py>(
    py: Python<'py>,
    vectors: ArrayArgDyn<'_, f64>,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    Ok(op::vector_lengths(vectors.as_array())
        .map_err(py_value_err)?
        .into_pyarray(py))
}

/// Right-handed Cartesian cross products.
///
/// Args:
///     left: Float64 array of shape (..., 3).
///     right: Float64 array of shape (..., 3).
///
/// Returns:
///     The vectors left × right with the leading dimensions broadcast.
///
/// Raises:
///     ValueError: Incompatible shapes or nonfinite inputs or results.
#[pyfunction(name = "cross_products")]
fn py_cross_products<'py>(
    py: Python<'py>,
    left: ArrayArgDyn<'_, f64>,
    right: ArrayArgDyn<'_, f64>,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    Ok(op::cross_products(left.as_array(), right.as_array())
        .map_err(py_value_err)?
        .into_pyarray(py))
}

/// Unit directions and original lengths of a Cartesian vector array.
///
/// Args:
///     vectors: Float64 array of shape (..., 3).
///     min_length: Every vector must be longer than this nonnegative threshold.
///
/// Returns:
///     A pair of float64 arrays of shapes (..., 3) and (...,).
///
/// Raises:
///     ValueError: Invalid length, shape, threshold or undefined direction.
#[pyfunction(name = "normalize_vectors", signature=(vectors, *, min_length=op::vec3::MIN_DIRECTION_LENGTH))]
fn py_normalize_vectors<'py>(
    py: Python<'py>,
    vectors: ArrayArgDyn<'_, f64>,
    min_length: f64,
) -> PyResult<FloatArrayPair<'py>> {
    let (units, lengths) =
        op::normalize_vectors(vectors.as_array(), min_length).map_err(py_value_err)?;
    Ok((units.into_pyarray(py), lengths.into_pyarray(py)))
}

/// Construct right-handed local axes from pairs of bonds.
///
/// Args:
///     vectors: Pairs of outward bond vectors of shape (..., 2, 3).
///     bisector: Use the bisector of the two directions as z. By default
///         z follows the first bond. The second bond defines positive x.
///     min_length: Lower bound for each bond length in the input unit.
///     min_direction: Lower bound for the dimensionless bisector sum and
///         the transverse component of the second direction.
///
/// Returns:
///     Axes x, y and z as rows of an array of shape (..., 3, 3).
///
/// Raises:
///     ValueError: Invalid vectors or thresholds, or undefined local axes.
#[pyfunction(name = "bond_frames", signature=(vectors, *, bisector=false, min_length=op::vec3::MIN_DIRECTION_LENGTH, min_direction=op::vec3::MIN_DIRECTION_LENGTH))]
fn py_bond_frames<'py>(
    py: Python<'py>,
    vectors: ArrayArgDyn<'_, f64>,
    bisector: bool,
    min_length: f64,
    min_direction: f64,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let axes = op::bond_frames(vectors.as_array(), bisector, min_length, min_direction)
        .map_err(py_value_err)?;
    Ok(axes.into_pyarray(py))
}

/// Return oriented area vectors and centroids of unit bond endpoints.
///
/// Args:
///     vectors: Float64 outward bond vectors of shape (..., 3, 3).
///     paired: Use the first bond and the difference of the last two
///         directions for the plane and average only the last two endpoints.
///     min_length: Each bond length must exceed this nonnegative threshold.
///
/// Returns:
///     Unnormalized normals and means, both of shape (..., 3).
///     Collapsed planes have zero normals.
///
/// Raises:
///     ValueError: Invalid triad shape, threshold or bond direction.
#[pyfunction(name = "pyramidal_geometry", signature=(vectors, *, paired=false, min_length=op::vec3::MIN_DIRECTION_LENGTH))]
fn py_pyramidal_geometry<'py>(
    py: Python<'py>,
    vectors: ArrayArgDyn<'_, f64>,
    paired: bool,
    min_length: f64,
) -> PyResult<FloatArrayPair<'py>> {
    let (n, mean) =
        op::pyramidal_geometry(vectors.as_array(), paired, min_length).map_err(py_value_err)?;
    Ok((n.into_pyarray(py), mean.into_pyarray(py)))
}

/// Return a unit normal and signed pyramidal height for each bond triad.
///
/// Args:
///     vectors: Float64 outward bond vectors of shape (..., 3, 3).
///     paired: Use the first bond and the difference of the last two
///         directions for the plane. Otherwise use the three unit endpoints.
///
/// Returns:
///     Unit normals (..., 3) and dimensionless signed heights (...,).
///     Exchanging the last two bonds reverses both signs.
///
/// Raises:
///     ValueError: Invalid triad, zero bond or degenerate plane.
#[pyfunction(name = "pyramidal_projection",signature=(vectors,*,paired=false))]
fn py_pyramidal_projection<'py>(
    py: Python<'py>,
    vectors: ArrayArgDyn<'_, f64>,
    paired: bool,
) -> PyResult<FloatArrayPair<'py>> {
    let (axes, heights) =
        op::pyramidal_projection(vectors.as_array(), paired).map_err(py_value_err)?;
    Ok((axes.into_pyarray(py), heights.into_pyarray(py)))
}

/// Return a unit direction.
///
/// Args:
///     vector: A three-component displacement.
///
/// Returns:
///     A float64 unit vector of length three.
///
/// Raises:
///     ValueError: The displacement is shorter than the geometry threshold
///         or its squared length is non-finite.
#[pyfunction(name = "normalize")]
fn py_normalize<'py>(py: Python<'py>, vector: Vec3) -> PyResult<Bound<'py, PyArray1<f64>>> {
    op::vec3::normalize(vector)
        .map(|v| vector_to_py(py, &v))
        .ok_or_else(|| PyValueError::new_err("invalid direction for normalization"))
}

/// Weighted centroid ``Σ wᵢ pᵢ / Σ wᵢ``.
///
/// Parameters
/// ----------
/// points : ndarray, shape (k, 3), float64
/// weights : ndarray, shape (k,), float64, optional
///     Uniform when omitted.
///
/// Returns
/// -------
/// ndarray, shape (3,), float64, or None
///     The centroid in the length unit of ``points`` (Å in molrs); ``None``
///     when the lengths differ or the total weight is not positive and
///     finite.
///
/// Raises
/// ------
/// ValueError
///     If ``points`` is not shape ``(k, 3)`` or ``weights`` is not 1-D.
#[pyfunction(name = "centroid")]
#[pyo3(signature = (points, weights=None))]
fn py_centroid<'py>(
    py: Python<'py>,
    points: ArrayArgDyn<'_, f64>,
    weights: Option<ArrayArgDyn<'_, f64>>,
) -> PyResult<Option<Bound<'py, PyArray1<f64>>>> {
    let points = points_from_array(&points, "points")?;
    let weights = weights_or_uniform(weights, points.len())?;
    Ok(op::centroid(&points, &weights).map(|c| vector_to_py(py, &c)))
}

/// The point ``d`` at distance ``bond`` from ``c`` that makes the angle
/// ``angle`` at ``c`` with ``b`` (∠b–c–d) and the dihedral ``torsion`` about
/// ``b → c`` with ``a`` (a–b–c–d): the natural-extension reference frame
/// (NeRF; Parsons et al., *J. Comput. Chem.* **26** (2005) 1063).
///
/// The inverse of the bond angle and the IUPAC dihedral: for the returned
/// ``d`` they are ``angle`` and ``torsion`` to rounding. Collinear
/// ``a, b, c`` leave the dihedral plane undefined; every off-axis component
/// then vanishes.
///
/// Parameters
/// ----------
/// a, b, c : array_like, shape (3,), float64
///     The three placed points, in any one length unit.
/// bond : float
///     Distance ``|d − c|``, in the points' length unit.
/// angle, torsion : float
///     In radians (``molpy.core.UnitRegistry().factor("deg", "rad")`` takes
///     degrees there).
///
/// Returns
/// -------
/// ndarray, shape (3,), float64
#[pyfunction(name = "place_from_internal_coords")]
fn py_place_from_internal_coords<'py>(
    py: Python<'py>,
    a: [f64; 3],
    b: [f64; 3],
    c: [f64; 3],
    bond: f64,
    angle: f64,
    torsion: f64,
) -> Bound<'py, PyArray1<f64>> {
    vector_to_py(
        py,
        &op::place_from_internal_coords(a, b, c, bond, angle, torsion),
    )
}

/// Convert a rotation vector to a proper rotation matrix.
///
/// Args:
///     vector: Three components along the right-handed rotation axis.
///         The length is the angle in radians. Zero gives the identity.
///
/// Returns:
///     The (3, 3) float64 matrix acting on column vectors.
///
/// Raises:
///     ValueError: The length of the rotation vector is non-finite.
#[pyfunction(name = "rotvec_to_matrix")]
fn py_rotvec_to_matrix<'py>(
    py: Python<'py>,
    vector: [f64; 3],
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    op::rotvec_to_matrix(vector)
        .map(|m| matrix_to_py(py, &m))
        .ok_or_else(|| PyValueError::new_err("rotation vector must have finite length"))
}

/// The proper rotation matrix for a scalar-first quaternion.
///
/// Args:
///     q: Four numbers in (w, x, y, z) order. The norm need not be one.
///
/// Returns:
///     The (3, 3) float64 matrix acting on column vectors.
///
/// Raises:
///     ValueError: The quaternion is zero or has a non-finite component.
#[pyfunction(name = "quat_to_matrix")]
fn py_quat_to_matrix<'py>(py: Python<'py>, q: [f64; 4]) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let matrix = op::quat_to_matrix(q);
    if !matrix[0][0].is_finite() {
        return Err(PyValueError::new_err(
            "expected a finite nonzero quaternion",
        ));
    }
    Ok(matrix_to_py(py, &matrix))
}

/// ``points`` (``(k, 3)``) turned by ``angle`` radians (right-handed) about
/// ``axis``, pivoting on ``about`` (``None``: the origin) — the rigid motion
/// a torsion or a molecule's reorientation applies to its atoms.
///
/// Raises:
///     ValueError: ``points`` is not ``(k, 3)``, ``axis`` has no direction or
///         ``angle`` is not finite.
#[pyfunction(name = "rotate", signature = (points, axis, angle, about = None))]
fn py_rotate<'py>(
    py: Python<'py>,
    points: ArrayArgDyn<'_, f64>,
    axis: [f64; 3],
    angle: f64,
    about: Option<[f64; 3]>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let points = points_from_array(&points, "points")?;
    if !angle.is_finite() {
        return Err(PyValueError::new_err(format!(
            "angle {angle} is not finite"
        )));
    }
    let rotation = op::axis_angle(axis, angle)
        .ok_or_else(|| PyValueError::new_err(format!("axis {axis:?} has no direction")))?;
    let motion = op::rotation_about(rotation, about.unwrap_or([0.0; 3]));
    let moved: Vec<Vec3> = points
        .iter()
        .map(|&p| op::transform_point(&motion, p))
        .collect();
    Ok(Array2::from_shape_fn((moved.len(), 3), |(i, d)| moved[i][d]).into_pyarray(py))
}

/// The IUPAC dihedral ``a``–``b``–``c``–``d`` in radians, in ``(−π, π]``.
#[pyfunction(name = "dihedral")]
fn py_dihedral(a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3]) -> f64 {
    op::vec3::dihedral(a, b, c, d)
}

/// The rotation matrix by ``angle`` radians (right-handed) about ``axis``
/// (Rodrigues' formula); only the direction of ``axis`` matters.
///
/// Returns
/// -------
/// ndarray, shape (3, 3), float64
///
/// Raises
/// ------
/// ValueError
///     If ``axis`` is zero or either argument is not finite.
#[pyfunction(name = "axis_angle")]
fn py_axis_angle<'py>(
    py: Python<'py>,
    axis: [f64; 3],
    angle: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    op::axis_angle(axis, angle)
        .map(|m| matrix_to_py(py, &m))
        .ok_or_else(|| {
            if angle.is_finite() {
                PyValueError::new_err(format!("axis {axis:?} has no direction"))
            } else {
                PyValueError::new_err("angle must be finite")
            }
        })
}

/// The unit axis and the angle in ``[0, π]`` (radians) that turn ``source``
/// onto ``target``; antiparallel directions give a half turn about a
/// perpendicular.
///
/// Returns
/// -------
/// tuple[ndarray, float] or None
///     ``None`` when the two already point the same way, or either is not a
///     direction.
#[pyfunction(name = "alignment_axis_angle")]
fn py_alignment_axis_angle<'py>(
    py: Python<'py>,
    source: [f64; 3],
    target: [f64; 3],
) -> Option<(Bound<'py, PyArray1<f64>>, f64)> {
    op::alignment_axis_angle(source, target).map(|(axis, angle)| (vector_to_py(py, &axis), angle))
}

/// The unit axis and the angle in ``[0, π]`` (radians) of a proper rotation
/// matrix — the inverse of :func:`axis_angle`.
///
/// Returns
/// -------
/// tuple[ndarray, float] or None
///     ``None`` for the identity, which turns about no axis, and for a
///     non-finite entry.
///
/// Raises
/// ------
/// ValueError
///     If ``rotation`` is not shape ``(3, 3)``.
#[pyfunction(name = "rotation_axis_angle")]
fn py_rotation_axis_angle<'py>(
    py: Python<'py>,
    rotation: ArrayArgDyn<'_, f64>,
) -> PyResult<Option<(Bound<'py, PyArray1<f64>>, f64)>> {
    let matrix = rotation_from_array(&rotation)?;
    Ok(op::rotation_axis_angle(matrix).map(|(axis, angle)| (vector_to_py(py, &axis), angle)))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySuperposition>()?;
    m.add("DEFAULT_GAP_TOL", DEFAULT_GAP_TOL)?;
    m.add_function(wrap_pyfunction!(py_transform_points, m)?)?;
    m.add_function(wrap_pyfunction!(py_reflect_points, m)?)?;
    m.add_function(wrap_pyfunction!(py_superpose, m)?)?;
    m.add_function(wrap_pyfunction!(py_centroid, m)?)?;
    m.add_function(wrap_pyfunction!(py_center_points, m)?)?;
    m.add_function(wrap_pyfunction!(py_force_resultants, m)?)?;
    m.add_function(wrap_pyfunction!(py_radial_frames, m)?)?;
    m.add_function(wrap_pyfunction!(py_normalize, m)?)?;
    m.add_function(wrap_pyfunction!(py_vector_lengths, m)?)?;
    m.add_function(wrap_pyfunction!(py_normalize_vectors, m)?)?;
    m.add_function(wrap_pyfunction!(py_bond_frames, m)?)?;
    m.add_function(wrap_pyfunction!(py_cross_products, m)?)?;
    m.add_function(wrap_pyfunction!(py_pyramidal_geometry, m)?)?;
    m.add_function(wrap_pyfunction!(py_pyramidal_projection, m)?)?;
    m.add_function(wrap_pyfunction!(py_orthonormal_frame, m)?)?;
    m.add_function(wrap_pyfunction!(py_principal_axes, m)?)?;
    m.add_function(wrap_pyfunction!(py_place_from_internal_coords, m)?)?;
    m.add_function(wrap_pyfunction!(py_axis_angle, m)?)?;
    m.add_function(wrap_pyfunction!(py_quat_to_matrix, m)?)?;
    m.add_function(wrap_pyfunction!(py_rotvec_to_matrix, m)?)?;
    m.add_function(wrap_pyfunction!(py_alignment_axis_angle, m)?)?;
    m.add_function(wrap_pyfunction!(py_rotation_axis_angle, m)?)?;
    m.add_function(wrap_pyfunction!(py_rotate, m)?)?;
    m.add_function(wrap_pyfunction!(py_dihedral, m)?)?;
    Ok(())
}
