//! Python bindings for the charge models (`molrs::ff::charge`).
//!
//! Three classes — `molpy.ff.charge.BccModel`, `MullikenModel`, `GasteigerModel`
//! — behind the one Rust trait, and behind **one Python calling convention**:
//!
//! ```text
//! model.needs_equivalencing() -> bool
//! model.assign(mol, qm=None)  -> ndarray[float64], shape (n_atoms,)
//! ```
//!
//! `GasteigerModel` takes the `qm` argument and ignores it. That is the row that
//! keeps the trait honest — a binding that gave it a different method name would put
//! the branch the trait exists to remove back into every caller — so the argument is
//! optional on every model here, and a model that *needs* QM charges refuses when it
//! has none rather than inventing a base to correct.
//!
//! # Precision
//!
//! Charges cross as `f64` end to end: in as a `float64` numpy array (read, never
//! written), out as a fresh `float64` one. Nothing here narrows to `f32`, and nothing
//! renormalizes. Both matter and neither is visible against antechamber's six printed
//! decimals: BCC increments are pairwise antisymmetric, so the corrected charges sum
//! to `sum(am1)` to ~1e-16 in `f64` and to ~1e-8 through an `f32` — and antechamber
//! itself carries the AM1 rounding residual straight through rather than rescaling to
//! the integer net charge.
//!
//! # Nothing is written into the molecule
//!
//! Every model takes the graph by shared borrow and returns an array. The models'
//! internal atom types (BCC codes like `11` / `91`) stay internal, so a caller keeps
//! their GAFF or OPLS types in `keys.TYPE` *and* gets BCC charges — which is exactly
//! what the standard AM1-BCC workflow needs.

use crate::array::{ArrayArg1, ArrayArg2, ArrayArg3, ArrayArgDyn};
use crate::core::topology::PyTopology;
use crate::error::py_value_err;
use crate::op::{matrix_to_py, points_from_array, vector_to_py};
use ndarray::Array2;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArray3, PyArrayDyn};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use molrs::ff::charge::{
    AtomicMultipoles, BccModel, BccParameterSet, ChargeError, ChargeModel, EspGrid, GasteigerModel,
    MullikenModel, MultipoleAxis, MultipoleFrames, SlaterShells,
};

use crate::core::molgraph::PyAtomistic;

/// The correction family named by an antechamber `-c` flag
/// ([`BccParameterSet::from_name`]), as a Python `ValueError` when it names none.
fn bcc_set_from_name(name: &str) -> PyResult<BccParameterSet> {
    BccParameterSet::from_name(name).map_err(PyValueError::new_err)
}

/// A charge failure, as a Python `ValueError`.
///
/// Every [`ChargeError`] variant is a refusal — a missing QM base, a count mismatch,
/// an atom the table cannot name, a bond it cannot correct — so all of them are the
/// caller's to see, and none of them may become a plausible-looking charge.
fn charge_err(e: ChargeError) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// The QM charges a model was handed, as an owned `f64` vector.
///
/// `as_array().to_vec()` rather than `as_slice()`: a non-contiguous view is a legal
/// argument (a strided slice of a bigger charge table), and copying is what keeps the
/// caller's array read-only — `correct` must not consume the buffer it was given.
fn qm_charges(qm: Option<ArrayArg1<'_, f64>>) -> Option<Vec<f64>> {
    qm.map(|array| array.as_array().to_vec())
}

/// One charge per atom, as a fresh `float64` numpy array of shape `(n_atoms,)`.
fn charges_out(py: Python<'_>, charges: Vec<f64>) -> Bound<'_, PyArray1<f64>> {
    charges.into_pyarray(py)
}

/// AM1-BCC / ABCG2 bond-charge corrections — `molpy.ff.charge.BccModel`.
///
/// The correction stage of AM1-BCC: base QM charges in, corrected charges out. The
/// increments are pairwise antisymmetric, so the total charge is conserved to machine
/// precision — this model does not renormalize, and neither does antechamber.
///
/// Parameters
/// ----------
/// parameter_set : str
///     The antechamber ``-c`` flag naming the correction family: ``"bcc"``
///     (``BCCPARM.DAT``) or ``"abcg2"`` (``BCCPARM_ABCG2.DAT``). Required — there is
///     no default table, and the two disagree.
///
/// Raises
/// ------
/// ValueError
///     If ``parameter_set`` names no correction family.
///
/// Examples
/// --------
/// >>> model = molpy.ff.charge.BccModel(parameter_set="bcc")
/// >>> model.correct(methane, np.zeros(5))[0]     # 4 x the C-H increment
/// 0.1572
/// >>> model.assign(methanol, raw_sqm_charges)    # equivalences first, then corrects
#[pyclass(module = "molpy.ff.charge", name = "BccModel", subclass)]
#[derive(Debug)]
pub struct PyBccModel {
    inner: BccModel,
}

#[pymethods]
impl PyBccModel {
    /// Bind the model to the correction family `parameter_set` names.
    #[new]
    #[pyo3(signature = (*, parameter_set))]
    fn new(parameter_set: &str) -> PyResult<Self> {
        let inner = BccModel::new(bcc_set_from_name(parameter_set)?);
        Ok(Self { inner })
    }

    /// The antechamber ``-c`` flag of this model's correction family.
    #[getter]
    fn parameter_set(&self) -> &'static str {
        self.inner.parameter_set().name()
    }

    /// ``True`` — AM1-BCC averages its base charges over the topological-equivalence
    /// classes before correcting them (antechamber's ``-eq 1``, whose default is per
    /// charge *method*).
    fn needs_equivalencing(&self) -> bool {
        ChargeModel::needs_equivalencing(&self.inner)
    }

    /// The final AM1-BCC charges: equivalence the QM base charges, then correct them.
    ///
    /// This is the **whole** model — the raw Mulliken charges an AM1 backend really
    /// hands over (un-averaged, one conformer) in, final charges out. Use
    /// :meth:`correct` when the caller has already applied the class-mean.
    ///
    /// Parameters
    /// ----------
    /// mol : Atomistic
    ///     The molecule; left untouched, including its ``type`` column.
    /// qm : ndarray of float64, optional
    ///     Raw QM base charges in graph atom order.
    ///
    /// Returns
    /// -------
    /// ndarray of float64, shape (n_atoms,)
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If ``qm`` is absent, is not one charge per atom, or the molecule carries an
    ///     atom the parameter set cannot type or a bond it cannot correct.
    #[pyo3(signature = (mol, qm=None))]
    fn assign<'py>(
        &self,
        py: Python<'py>,
        mol: &PyAtomistic,
        qm: Option<ArrayArg1<'_, f64>>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let qm = qm_charges(qm);
        let charges = self
            .inner
            .assign(mol.core(), qm.as_deref())
            .map_err(charge_err)?;
        Ok(charges_out(py, charges))
    }

    /// Correct base charges that are already equivalenced.
    ///
    /// The stage AM1-BCC *is*: one bond-charge increment per bond, added to the atom
    /// at one end and subtracted at the other. It does **not** equivalence — feeding
    /// it raw `sqm` charges gives a different (and asymmetric) answer, which is what
    /// :meth:`assign` exists for.
    ///
    /// Parameters
    /// ----------
    /// mol : Atomistic
    ///     The molecule; left untouched, including its ``type`` column.
    /// am1 : ndarray of float64
    ///     Equivalenced AM1 base charges in graph atom order. Read, never written.
    ///
    /// Returns
    /// -------
    /// ndarray of float64, shape (n_atoms,)
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If ``am1`` is not one charge per atom, or the molecule carries an atom the
    ///     parameter set cannot type or a bond it cannot correct.
    fn correct<'py>(
        &self,
        py: Python<'py>,
        mol: &PyAtomistic,
        am1: ArrayArg1<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let am1 = am1.as_array().to_vec();
        let charges = self.inner.correct(mol.core(), &am1).map_err(charge_err)?;
        Ok(charges_out(py, charges))
    }

    fn __repr__(&self) -> String {
        format!("BccModel(parameter_set='{}')", self.parameter_set())
    }
}

/// Mulliken population charges, unchanged — `molpy.ff.charge.MullikenModel`.
///
/// The pass-through: it hands back the QM charges it was given, bit for bit. No
/// correction, and no equivalencing (antechamber's ``-eq`` default is ``0`` for every
/// method but ``bcc`` / ``abcg2`` / ``resp``).
///
/// Examples
/// --------
/// >>> molpy.ff.charge.MullikenModel().assign(mol, am1)
#[pyclass(module = "molpy.ff.charge", name = "MullikenModel", subclass)]
#[derive(Debug)]
pub struct PyMullikenModel;

#[pymethods]
impl PyMullikenModel {
    /// Create the pass-through model. It has no parameter table.
    #[new]
    fn new() -> Self {
        Self
    }

    /// ``False`` — Mulliken charges are handed back as they arrived.
    fn needs_equivalencing(&self) -> bool {
        ChargeModel::needs_equivalencing(&MullikenModel)
    }

    /// The QM charges, unchanged.
    ///
    /// Parameters
    /// ----------
    /// mol : Atomistic
    ///     The molecule; used only for its atom count.
    /// qm : ndarray of float64, optional
    ///     QM charges in graph atom order.
    ///
    /// Returns
    /// -------
    /// ndarray of float64, shape (n_atoms,)
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If ``qm`` is absent or is not one charge per atom.
    #[pyo3(signature = (mol, qm=None))]
    fn assign<'py>(
        &self,
        py: Python<'py>,
        mol: &PyAtomistic,
        qm: Option<ArrayArg1<'_, f64>>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let qm = qm_charges(qm);
        let charges = MullikenModel
            .assign(mol.core(), qm.as_deref())
            .map_err(charge_err)?;
        Ok(charges_out(py, charges))
    }

    fn __repr__(&self) -> String {
        "MullikenModel()".to_string()
    }
}

/// Gasteiger / PEOE partial charges — `molpy.ff.charge.GasteigerModel`.
///
/// The model with **no QM input**: it is handed a molecule and nothing else, and
/// still lands on antechamber's ``-c gas`` column. The ``qm`` argument exists so that
/// a caller holding an unknown model can call every model the same way; this one
/// ignores it.
///
/// The loop runs to convergence (antechamber's ``CONVERG`` 1e-5, ``GASMAXITER`` 500)
/// — a sweep count is not a knob, because the damping is geometric and where the loop
/// stops *is* the answer.
///
/// Examples
/// --------
/// >>> molpy.ff.charge.GasteigerModel().assign(mol)
#[pyclass(module = "molpy.ff.charge", name = "GasteigerModel", subclass)]
#[derive(Debug)]
pub struct PyGasteigerModel;

#[pymethods]
impl PyGasteigerModel {
    /// Create the PEOE model. It reads ``ATOMTYPE_GAS.DEF`` and ``GASPARM.DAT``.
    #[new]
    fn new() -> Self {
        Self
    }

    /// ``False`` — the PEOE charges are already symmetric by construction.
    fn needs_equivalencing(&self) -> bool {
        ChargeModel::needs_equivalencing(&GasteigerModel)
    }

    /// The Gasteiger/PEOE charges of every atom, hydrogens included.
    ///
    /// Parameters
    /// ----------
    /// mol : Atomistic
    ///     The molecule; left untouched.
    /// qm : ndarray of float64, optional
    ///     Ignored — this model needs no QM base charges. The argument exists only so
    ///     that every charge model answers the same call.
    ///
    /// Returns
    /// -------
    /// ndarray of float64, shape (n_atoms,)
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If ``ATOMTYPE_GAS.DEF`` cannot type an atom, or ``GASPARM.DAT`` has no row
    ///     for the type it assigned. An atom with no χ curve has no charge — it is not
    ///     defaulted to zero.
    #[pyo3(signature = (mol, qm=None))]
    fn assign<'py>(
        &self,
        py: Python<'py>,
        mol: &PyAtomistic,
        qm: Option<ArrayArg1<'_, f64>>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let qm = qm_charges(qm);
        let charges = GasteigerModel
            .assign(mol.core(), qm.as_deref())
            .map_err(charge_err)?;
        Ok(charges_out(py, charges))
    }

    fn __repr__(&self) -> String {
        "GasteigerModel()".to_string()
    }
}

/// Electron populations and Slater inverse widths, one row per site.
///
/// Args:
///     populations: Nonnegative shell populations (N, S) in electrons.
///     inverse_widths: Positive inverse widths (N, S) in reciprocal Å.
///
/// Raises:
///     ValueError: Matrices do not match or contain invalid shell values.
#[pyclass(module = "molpy.ff.charge", name = "SlaterShells", frozen)]
pub struct PySlaterShells {
    inner: SlaterShells,
}

type ShellMatrices<'py> = (Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>);

#[pymethods]
impl PySlaterShells {
    #[new]
    fn new(populations: ArrayArg2<'_, f64>, inverse_widths: ArrayArg2<'_, f64>) -> PyResult<Self> {
        let inner = SlaterShells::new(
            populations.as_array().to_owned(),
            inverse_widths.as_array().to_owned(),
        )
        .map_err(py_value_err)?;
        Ok(Self { inner })
    }

    /// Pack a shell table into site rows in input order.
    ///
    /// Args:
    ///     n_sites: Number of sites. Each must have at least one shell.
    ///     rows: Sorted rows of site index, population and inverse width.
    ///         Site indices start at zero.
    ///     slots: Number of columns, defaulting to the largest shell count.
    ///
    /// Returns:
    ///     Shells padded with zero populations and unit inverse widths.
    ///
    /// Raises:
    ///     ValueError: Invalid rows, missing sites or insufficient slots.
    #[staticmethod]
    #[pyo3(signature=(n_sites,rows,*,slots=None))]
    fn from_rows(n_sites: usize, rows: ArrayArg2<'_, f64>, slots: Option<usize>) -> PyResult<Self> {
        let inner =
            SlaterShells::from_rows(n_sites, rows.as_array(), slots).map_err(py_value_err)?;
        Ok(Self { inner })
    }

    /// Shell counts before adding padding (N,).
    #[getter]
    fn counts<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        self.inner
            .counts()
            .iter()
            .map(|&n| n as i64)
            .collect::<Vec<_>>()
            .into_pyarray(py)
    }

    /// Dense electron populations (N, S).
    #[getter]
    fn populations<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.inner.populations().to_owned().into_pyarray(py)
    }

    /// Dense inverse widths (N, S) in reciprocal Å.
    #[getter]
    fn inverse_widths<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.inner.inverse_widths().to_owned().into_pyarray(py)
    }

    /// Export occupied shells in order from the outermost to the innermost.
    ///
    /// Returns:
    ///     Population and inverse-width matrices trimmed to the largest occupied
    ///     shell count. Short rows have zero electrons and the innermost
    ///     inverse width in the remaining slots.
    ///
    /// Raises:
    ///     ValueError: A site has no occupied shell or a gap in its populations.
    fn valence_first<'py>(&self, py: Python<'py>) -> PyResult<ShellMatrices<'py>> {
        let (populations, widths) = self.inner.valence_first().map_err(py_value_err)?;
        Ok((populations.into_pyarray(py), widths.into_pyarray(py)))
    }

    /// Collapse all inner shells into the core and retain one valence shell per site.
    ///
    /// Args:
    ///     core: Original core charges (N,) in e. Input shells run from the inside out.
    ///     step: Optional positive inverse-width grid step in reciprocal Å.
    ///         Widths halfway between two multiples round to the even one.
    ///
    /// Returns:
    ///     Effective core charges and a new single-shell density with the
    ///     original net site charges.
    ///
    /// Raises:
    ///     ValueError: Invalid charges, shell occupation, grid step or rounded widths.
    #[pyo3(signature = (core, *, step=None))]
    fn valence<'py>(
        &self,
        py: Python<'py>,
        core: ArrayArg1<'_, f64>,
        step: Option<f64>,
    ) -> PyResult<(Bound<'py, PyArray1<f64>>, Self)> {
        let (cores, inner) = self
            .inner
            .valence(&core.as_array().to_vec(), step)
            .map_err(py_value_err)?;
        Ok((charges_out(py, cores), Self { inner }))
    }

    /// Subtract the total electron populations from the core charges.
    ///
    /// Args:
    ///     core: Core charges (N,) in e.
    ///
    /// Returns:
    ///     Net charges in e in the input site order.
    ///
    /// Raises:
    ///     ValueError: Wrong number of sites or non-finite charges.
    fn charges<'py>(
        &self,
        py: Python<'py>,
        core: ArrayArg1<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let out = self
            .inner
            .charges(&core.as_array().to_vec())
            .map_err(py_value_err)?;
        Ok(charges_out(py, out))
    }

    /// Recover core charges by adding back each site's shell populations.
    ///
    /// Args:
    ///     charges: Net site charges (N,) in e.
    ///
    /// Returns:
    ///     Unscreened charges (N,) in e in site order.
    ///
    /// Raises:
    ///     ValueError: Wrong number of sites or nonfinite values.
    fn core_charges<'py>(
        &self,
        py: Python<'py>,
        charges: ArrayArg1<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let out = self
            .inner
            .core_charges(&charges.as_array().to_vec())
            .map_err(py_value_err)?;
        Ok(charges_out(py, out))
    }

    /// Compare supplied atomic charges with the integrated shell populations.
    ///
    /// Args:
    ///     core: Core charges (N,) in e.
    ///     charges: Independently supplied site charges (N,) in e.
    ///
    /// Returns:
    ///     Total supplied charge and maximum absolute local discrepancy,
    ///     both in e. No tolerance or correction is applied.
    ///
    /// Raises:
    ///     ValueError: Inconsistent counts, nonfinite values or overflow.
    fn charge_balance(
        &self,
        core: ArrayArg1<'_, f64>,
        charges: ArrayArg1<'_, f64>,
    ) -> PyResult<(f64, f64)> {
        self.inner
            .charge_balance(&core.as_array().to_vec(), &charges.as_array().to_vec())
            .map_err(py_value_err)
    }
}

/// Physical moments in Cartesian coordinates.
///
/// Args:
///     dipoles: Dipoles (N, 3) in e Å.
///     quadrupoles: Buckingham quadrupoles (N, 3, 3) in e Å².
///     electron_density: Negate both arrays when the source represents
///         the number density of electrons with positive weights.
///
/// Raises:
///     ValueError: Non-finite values or inconsistent moment shapes.
#[pyclass(module = "molpy.ff.charge", name = "AtomicMultipoles", frozen)]
pub struct PyAtomicMultipoles {
    inner: AtomicMultipoles,
}

#[pymethods]
impl PyAtomicMultipoles {
    #[new]
    #[pyo3(signature=(dipoles,quadrupoles,*,electron_density=false))]
    fn new(
        dipoles: ArrayArg2<'_, f64>,
        quadrupoles: ArrayArg3<'_, f64>,
        electron_density: bool,
    ) -> PyResult<Self> {
        let inner = AtomicMultipoles::new(
            dipoles.as_array().to_owned(),
            quadrupoles.as_array().to_owned(),
            electron_density,
        )
        .map_err(py_value_err)?;
        Ok(Self { inner })
    }
    /// Convert local coefficients to Cartesian moments in the supplied basis.
    ///
    /// Args:
    ///     coefficients: Site rows of μx, μz, axial, biaxial and xz coefficients.
    ///     axes: Local x, y and z unit vectors as rows, shape (N, 3, 3).
    ///     masks: Boolean array of shape (N, 5) selecting allowed components.
    ///
    /// Returns:
    ///     Physical dipoles and traceless quadrupoles in the lab frame.
    ///
    /// Raises:
    ///     ValueError: Invalid basis, shape or non-finite input or result.
    #[staticmethod]
    fn from_local(
        coefficients: ArrayArg2<'_, f64>,
        axes: ArrayArg3<'_, f64>,
        masks: ArrayArg2<'_, bool>,
    ) -> PyResult<Self> {
        let inner = AtomicMultipoles::from_local(
            coefficients.as_array(),
            axes.as_array(),
            masks.as_array(),
        )
        .map_err(py_value_err)?;
        Ok(Self { inner })
    }

    /// Project onto the allowed dipole and quadrupole components.
    ///
    /// Args:
    ///     axes: Local axes (N, 3, 3) as returned by MultipoleFrames.basis.
    ///     masks: Boolean array of shape (N, 5) selecting allowed components.
    ///
    /// Returns:
    ///     Rows of μx, μz, 3 Θzz / 2, (Θxx − Θyy) / 2 and Θxz with
    ///     forbidden components set to zero.
    ///
    /// Raises:
    ///     ValueError: Invalid basis, shape or non-finite result.
    fn local_components<'py>(
        &self,
        py: Python<'py>,
        axes: ArrayArg3<'_, f64>,
        masks: ArrayArg2<'_, bool>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        Ok(self
            .inner
            .local_components(axes.as_array(), masks.as_array())
            .map_err(py_value_err)?
            .into_pyarray(py))
    }

    /// Physical dipoles (N, 3).
    #[getter]
    fn dipoles<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.inner.dipoles().to_owned().into_pyarray(py)
    }
    /// Physical quadrupoles (N, 3, 3).
    #[getter]
    fn quadrupoles<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray3<f64>> {
        self.inner.quadrupoles().to_owned().into_pyarray(py)
    }

    /// Measure deviations from traceless, symmetric site quadrupoles.
    ///
    /// Returns:
    ///     Maximum absolute trace and maximum absolute difference between
    ///     a component and its transpose, in e Å².
    fn quadrupole_residuals(&self) -> (f64, f64) {
        self.inner.quadrupole_residuals()
    }
}

type MolecularMoments<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray2<f64>>);
type SiteField<'py> = (Bound<'py, PyArray2<f64>>, Bound<'py, PyArray3<f64>>);
type ChargeQuadratic<'py> = (Bound<'py, PyArray2<f64>>, Bound<'py, PyArray1<f64>>, f64);

/// Combine site charges and optional physical dipoles across conformations.
///
/// Args:
///     positions: Site positions (N, 3).
///     charges: Site charges (N,) in e.
///     dipoles: Optional site dipoles (N, 3) in e times the position unit.
///     origin: Optional three coordinates in the position unit, default zero.
///
/// Returns:
///     A vector (3,) or one vector per frame (frames, 3) if any argument
///     has a leading frame axis. A single frame is shared across frames.
///
/// Raises:
///     ValueError: Empty, inconsistent or non-finite input or result.
#[pyfunction]
#[pyo3(signature=(positions, charges, dipoles=None, *, origin=None))]
fn molecular_dipoles<'py>(
    py: Python<'py>,
    positions: ArrayArgDyn<'_, f64>,
    charges: ArrayArgDyn<'_, f64>,
    dipoles: Option<ArrayArgDyn<'_, f64>>,
    origin: Option<ArrayArgDyn<'_, f64>>,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    Ok(molrs::ff::charge::molecular_dipoles(
        positions.as_array(),
        charges.as_array(),
        dipoles.as_ref().map(|m| m.as_array()),
        origin.as_ref().map(|v| v.as_array()),
    )
    .map_err(py_value_err)?
    .into_pyarray(py))
}

/// Combine site multipoles in one Cartesian frame about a common origin.
///
/// Args:
///     positions: Site coordinates (N, 3) in Å.
///     charges: Site charges (N,) in e.
///     dipoles: Optional physical dipoles (N, 3) in e Å.
///     quadrupoles: Optional Buckingham quadrupoles (N, 3, 3) in e Å².
///     origin: Three coordinates in Å. Default is the coordinate origin.
///
/// Returns:
///     Molecular dipole (3,) and Buckingham quadrupole (3, 3) in e Å and e Å².
///
/// Raises:
///     ValueError: Empty, inconsistent or non-finite input or result.
#[pyfunction]
#[pyo3(signature=(positions, charges, dipoles=None, quadrupoles=None, *, origin=None))]
fn molecular_moments<'py>(
    py: Python<'py>,
    positions: ArrayArgDyn<'_, f64>,
    charges: ArrayArg1<'_, f64>,
    dipoles: Option<ArrayArg2<'_, f64>>,
    quadrupoles: Option<ArrayArg3<'_, f64>>,
    origin: Option<[f64; 3]>,
) -> PyResult<MolecularMoments<'py>> {
    let x = points_from_array(&positions, "positions")?;
    let (mu, theta) = molrs::ff::charge::molecular_moments(
        &x,
        &charges.as_array().to_vec(),
        dipoles.as_ref().map(|m| m.as_array()),
        quadrupoles.as_ref().map(|t| t.as_array()),
        origin.unwrap_or([0.; 3]),
    )
    .map_err(py_value_err)?;
    Ok((vector_to_py(py, &mu), matrix_to_py(py, &theta)))
}

/// Electrostatic potential on a fixed set of probes in free space.
///
/// Args:
///     probes: Cartesian probe coordinates (P, 3) in Å.
///     positions: Cartesian site positions (N, 3) in Å.
///     coulomb: Positive scale factor for the potential.
///
/// Raises:
///     ValueError: Empty or invalid coordinates, coincident site and probe
///         or invalid Coulomb scale.
#[pyclass(module = "molpy.ff.charge", name = "EspGrid", frozen)]
pub struct PyEspGrid {
    inner: EspGrid,
}

#[pymethods]
impl PyEspGrid {
    #[new]
    #[pyo3(signature=(probes,positions,*,coulomb=1.0))]
    fn new(
        py: Python<'_>,
        probes: ArrayArgDyn<'_, f64>,
        positions: ArrayArgDyn<'_, f64>,
        coulomb: f64,
    ) -> PyResult<Self> {
        let p = points_from_array(&probes, "probes")?;
        let x = points_from_array(&positions, "positions")?;
        let inner = py
            .detach(|| EspGrid::new(&p, &x, coulomb))
            .map_err(py_value_err)?;
        Ok(Self { inner })
    }

    /// Coulomb coefficients as a fresh float64 array of shape (P, N).
    #[getter]
    fn charge_design<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.inner.charge_design().to_owned().into_pyarray(py)
    }

    /// Compress the mean squared potential error into a quadratic in charges.
    ///
    /// Args:
    ///     target: Reference potential (P,) in probe order.
    ///
    /// Returns:
    ///     Gram matrix G, right-hand side b and constant c such that the
    ///     mean squared residual at site charges q is qᵀGq − 2bᵀq + c.
    ///
    /// Raises:
    ///     ValueError: Wrong probe count or non-finite data or result.
    fn charge_quadratic<'py>(
        &self,
        py: Python<'py>,
        target: ArrayArg1<'_, f64>,
    ) -> PyResult<ChargeQuadratic<'py>> {
        let v = target.as_array().to_vec();
        let (gram, rhs, constant) = py
            .detach(|| self.inner.charge_quadratic(&v))
            .map_err(py_value_err)?;
        Ok((gram.into_pyarray(py), rhs.into_pyarray(py), constant))
    }

    /// Compress the residual for one adjustable dipole amplitude per site.
    ///
    /// Args:
    ///     target: Reference or residual potential (P,) in probe order.
    ///     directions: Dipole vectors (N, 3) before multiplication by the amplitudes.
    ///
    /// Returns:
    ///     The Gram matrix, right-hand side and constant of the mean square.
    ///
    /// Raises:
    ///     ValueError: Incompatible arrays or non-finite inputs or result.
    fn dipole_quadratic<'py>(
        &self,
        py: Python<'py>,
        target: ArrayArg1<'_, f64>,
        directions: ArrayArgDyn<'_, f64>,
    ) -> PyResult<ChargeQuadratic<'py>> {
        let v = target.as_array().to_vec();
        let mu = points_from_array(&directions, "directions")?;
        let (gram, rhs, constant) = py
            .detach(|| self.inner.dipole_quadratic(&v, &mu))
            .map_err(py_value_err)?;
        Ok((gram.into_pyarray(py), rhs.into_pyarray(py), constant))
    }

    /// Compute the potential from atomic charges and optional dipoles.
    ///
    /// Args:
    ///     charges: Site charges (N,) in e.
    ///     dipoles: Optional Cartesian dipoles (N, 3) in e Å.
    ///
    /// Returns:
    ///     One potential per probe in the supplied order.
    ///
    /// Raises:
    ///     ValueError: Invalid site arrays or non-finite potentials.
    #[pyo3(signature=(charges,dipoles=None))]
    fn potential<'py>(
        &self,
        py: Python<'py>,
        charges: ArrayArg1<'_, f64>,
        dipoles: Option<ArrayArgDyn<'_, f64>>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let q = charges.as_array().to_vec();
        let mu = dipoles
            .map(|a| points_from_array(&a, "dipoles"))
            .transpose()?;
        let values = py
            .detach(|| self.inner.potential(&q, mu.as_deref()))
            .map_err(py_value_err)?;
        Ok(values.into_pyarray(py))
    }

    /// Calculate each site's potential and electric field at each probe.
    ///
    /// Args:
    ///     core: Point charges (N,) in e, before electron shell screening.
    ///     shells: Optional Slater electron shells in site order.
    ///     moments: Optional Cartesian dipoles and Buckingham quadrupoles.
    ///
    /// Returns:
    ///     Potential (P, N) and electric field (P, N, 3) including the grid's
    ///     Coulomb factor. The field is minus the gradient at the probe.
    ///
    /// Raises:
    ///     ValueError: Mismatched sites or nonfinite input or result.
    #[pyo3(signature=(core,*,shells=None,moments=None))]
    fn site_potential_field<'py>(
        &self,
        py: Python<'py>,
        core: ArrayArg1<'_, f64>,
        shells: Option<&PySlaterShells>,
        moments: Option<&PyAtomicMultipoles>,
    ) -> PyResult<SiteField<'py>> {
        let charges = core.as_array().to_vec();
        let (v, e) = py
            .detach(|| {
                self.inner.site_potential_field(
                    &charges,
                    shells.map(|s| &s.inner),
                    moments.map(|m| &m.inner),
                )
            })
            .map_err(py_value_err)?;
        Ok((v.into_pyarray(py), e.into_pyarray(py)))
    }

    /// Evaluate a Slater density with Cartesian multipoles at all probes.
    ///
    /// Args:
    ///     core: Core charges (N,) in e, or net site charges without shells.
    ///     shells: Spherical electron shells in site order or None for point multipoles.
    ///     moments: Physical dipole and Buckingham quadrupole at each site.
    ///
    /// Returns:
    ///     Potential (P,) in probe order, including the grid Coulomb factor.
    ///
    /// Raises:
    ///     ValueError: Incompatible site counts or non-finite values.
    #[pyo3(signature=(core, shells, moments))]
    fn density_potential<'py>(
        &self,
        py: Python<'py>,
        core: ArrayArg1<'_, f64>,
        shells: Option<&PySlaterShells>,
        moments: &PyAtomicMultipoles,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let z = core.as_array().to_vec();
        let out = py
            .detach(|| {
                self.inner
                    .density_potential(&z, shells.map(|s| &s.inner), &moments.inner)
            })
            .map_err(py_value_err)?;
        Ok(out.into_pyarray(py))
    }

    /// Fit symmetry-equivalent charges at fixed total charge.
    ///
    /// Args:
    ///     target: Potential (P,) in the same units as this grid.
    ///     classes: One zero-based class ID per site, without unused IDs.
    ///     total_charge: Sum of the site charges, in e.
    ///     prior: Optional site charges (N,). The restraint uses their
    ///         per-class means or zero when omitted.
    ///     restraint: Nonnegative weight in inverse square Å for the mean
    ///         squared deviation from the class prior.
    ///     rcond: Relative rank cutoff for the pivoted QR factorization.
    ///
    /// Returns:
    ///     Fitted site charges (N,). In a deficient, unrestrained fit
    ///     the vector of class charges has minimum Euclidean norm.
    ///
    /// Raises:
    ///     ValueError: Invalid parameters, classes, targets or fitted charges.
    #[pyo3(signature=(target,classes,total_charge,*,prior=None,restraint=0.0,rcond=1e-12))]
    #[allow(clippy::too_many_arguments)]
    fn fit_charges<'py>(
        &self,
        py: Python<'py>,
        target: ArrayArg1<'_, f64>,
        classes: Vec<usize>,
        total_charge: f64,
        prior: Option<ArrayArg1<'_, f64>>,
        restraint: f64,
        rcond: f64,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let v = target.as_array().to_vec();
        let q = qm_charges(prior);
        let out = py
            .detach(|| {
                self.inner
                    .fit_charges(&v, &classes, total_charge, q.as_deref(), restraint, rcond)
            })
            .map_err(py_value_err)?;
        Ok(charges_out(py, out))
    }
}

type MultipoleBasis<'py> = (Bound<'py, PyArrayDyn<f64>>, Bound<'py, PyArrayDyn<bool>>);

/// Geometry-independent recipes for local atomic multipole axes.
///
/// Args:
///     recipes: Int64 array (N, 4) of kind and three zero-based atom rows.
///         For unused slots use the central atom's index.
///
/// Raises:
///     ValueError: Invalid kind, reference or recipe shape.
#[pyclass(module = "molpy.ff.charge", name = "MultipoleFrames", frozen)]
pub struct PyMultipoleFrames {
    inner: MultipoleFrames,
}

#[pymethods]
impl PyMultipoleFrames {
    #[classattr]
    const NONE: usize = MultipoleAxis::None as usize;
    #[classattr]
    const ZX: usize = MultipoleAxis::Zx as usize;
    #[classattr]
    const AXIAL: usize = MultipoleAxis::Axial as usize;
    #[classattr]
    const BISECT: usize = MultipoleAxis::Bisect as usize;
    #[classattr]
    const PAIR: usize = MultipoleAxis::Pair as usize;
    #[classattr]
    const THREE: usize = MultipoleAxis::Three as usize;
    #[classattr]
    const NORMAL: usize = MultipoleAxis::Normal as usize;
    #[classattr]
    const LINE: usize = MultipoleAxis::Line as usize;

    #[new]
    fn new(recipes: ArrayArg2<'_, i64>) -> PyResult<Self> {
        let view = recipes.as_array();
        if view.ncols() != 4 {
            return Err(PyValueError::new_err("expected (N, 4) recipes"));
        }
        let mut rows = Vec::with_capacity(view.nrows());
        for row in view.outer_iter() {
            let mut values = [0; 4];
            for (dest, &item) in values.iter_mut().zip(row) {
                *dest = usize::try_from(item)
                    .map_err(|_| PyValueError::new_err("invalid multipole index"))?;
            }
            rows.push(values);
        }
        Ok(Self {
            inner: MultipoleFrames::new(&rows).map_err(py_value_err)?,
        })
    }

    /// Assign reference atoms using topology and integer symmetry ranks.
    ///
    /// Args:
    ///     topology: Undirected bonds in atom-row order.
    ///     atomic_numbers: One element number per atom.
    ///     ranks: Larger ranks take precedence within an element. Equal
    ///         ranks of the same element form a symmetry class.
    ///     linear: Optional per-atom flags for linear centers.
    ///     planar: Optional per-atom flags for planar centers with three
    ///         equivalent references. Omitted flags default to false.
    ///
    /// Returns:
    ///     A reusable set of multipole frames.
    ///
    /// Raises:
    ///     ValueError: Mismatched lengths, invalid atom, self-bond or
    ///         contradictory flags.
    #[staticmethod]
    #[pyo3(signature=(topology, atomic_numbers, ranks, *, linear=None, planar=None))]
    fn from_topology(
        topology: &PyTopology,
        atomic_numbers: Vec<u8>,
        ranks: Vec<usize>,
        linear: Option<Vec<bool>>,
        planar: Option<Vec<bool>>,
    ) -> PyResult<Self> {
        let inner = MultipoleFrames::from_topology(
            &topology.inner,
            &atomic_numbers,
            &ranks,
            linear.as_deref(),
            planar.as_deref(),
        )
        .map_err(py_value_err)?;
        Ok(Self { inner })
    }

    /// Copy the recipes (N, 4) as int64, with zero-based atom rows.
    #[getter]
    fn recipes<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<i64>> {
        let rows = self.inner.recipes();
        Array2::from_shape_fn((rows.len(), 4), |(i, j)| rows[i][j] as i64).into_pyarray(py)
    }

    /// Evaluate row axes and symmetry masks for each site.
    ///
    /// Args:
    ///     positions: Float64 positions (N, 3) or (frames, N, 3) in Å.
    ///
    /// Returns:
    ///     Axes (N, 3, 3) with x, y and z as rows, and boolean masks
    ///     (N, 5) for x dipole, z dipole, axial, biaxial and xz
    ///     quadrupoles. A leading frame dimension is preserved.
    ///
    /// Raises:
    ///     ValueError: Wrong shape, non-finite input or invalid lengths.
    fn basis<'py>(
        &self,
        py: Python<'py>,
        positions: ArrayArgDyn<'_, f64>,
    ) -> PyResult<MultipoleBasis<'py>> {
        let (axes, masks) = self
            .inner
            .basis(positions.as_array())
            .map_err(py_value_err)?;
        Ok((axes.into_pyarray(py), masks.into_pyarray(py)))
    }
}

/// Register `molpy.ff.charge`.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyBccModel>()?;
    m.add_class::<PyMullikenModel>()?;
    m.add_class::<PyGasteigerModel>()?;
    m.add_class::<PySlaterShells>()?;
    m.add_class::<PyAtomicMultipoles>()?;
    m.add_function(wrap_pyfunction!(molecular_dipoles, m)?)?;
    m.add_function(wrap_pyfunction!(molecular_moments, m)?)?;
    m.add_class::<PyEspGrid>()?;
    m.add_class::<PyMultipoleFrames>()?;
    Ok(())
}
