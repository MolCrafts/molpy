//! Python bindings for `molrs::builder`: the structure generators
//! `CarbonTubeBuilder` and `GrapheneBuilder`, each building a fresh `Frame`,
//! and site-graph assembly — `Assembler(library, SitePlacer(),
//! AxisOrienter()).assemble(sites)`, which orients, places and links one world
//! `Fragment` — and coarse-graining: `Coarsener(source).coarsen(groups,
//! names)` maps disjoint node groups of a held `CoarseGrain` or `Atomistic`
//! onto the sites of a new `CoarseGrain` (centre of mass, summed mass, one
//! type per group).

use std::collections::HashMap;

use crate::array::ArrayArgDyn;
use crate::op::{matrices_from_array, points_from_array, points_to_py, vector_to_py};
use molrs::builder::{
    AssembleError, Assembler, AxisOrienter, GrowthPlacer, Orienter, Placer, RigidPacker, SitePlacer,
};
use molrs::builder::{
    CarbonTubeBuilder, Coarsener, GrapheneBuilder, JunctionReport, Patch, Perceive, Retype,
    TubeExtent,
};
use molrs::builder::{ContactPoses, ContactScan, SurfaceGrid};
use molrs::core::{Atomistic, CoarseGrain, Graph, MolGraph, NodeId, SimBox};
use molrs::op::Vec3;
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyMapping;

use crate::core::frame::PyFrame;
use crate::core::graph_views::{Leaf, PyRefs};
use crate::core::molgraph::{PyAtomistic, PyCoarseGrain, PyJunction, PyMolGraph};
use crate::core::simbox::PyBox;
use crate::ff::typifier::PyTypifier;

/// Unit directions shared across all atom-centered shells.
///
/// Args:
///     directions: Finite unit vectors in a float64 array of shape (K, 3).
///         Their components and ordering are preserved.
///
/// Raises:
///     ValueError: The list is empty or contains a non-unit vector.
#[pyclass(module = "molpy.builder", name = "SurfaceGrid", frozen)]
pub struct PySurfaceGrid {
    inner: SurfaceGrid,
}

#[pymethods]
impl PySurfaceGrid {
    #[new]
    fn new(directions: ArrayArgDyn<'_, f64>) -> PyResult<Self> {
        let rays = points_from_array(&directions, "directions")?;
        let inner = SurfaceGrid::new(&rays).map_err(crate::error::py_value_err)?;
        Ok(Self { inner })
    }

    /// Sample one point in each of count equal-area latitude bands.
    ///
    /// Args:
    ///     count: Positive number of directions.
    ///     phase: Azimuthal rotation in radians about the z axis.
    ///
    /// Returns:
    ///     The grid of Fibonacci sphere directions.
    ///
    /// Raises:
    ///     ValueError: An invalid count or non-finite phase.
    #[staticmethod]
    #[pyo3(signature=(count, *, phase=0.0))]
    fn fibonacci(count: usize, phase: f64) -> PyResult<Self> {
        let inner = SurfaceGrid::fibonacci(count, phase).map_err(crate::error::py_value_err)?;
        Ok(Self { inner })
    }

    /// Unit vectors in sampling order, shape (K, 3).
    #[getter]
    fn directions<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        points_to_py(py, self.inner.directions())
    }

    /// Sample the exposed surface at the supplied radii in Å.
    ///
    /// Args:
    ///     centers: Finite atom coordinates (N, 3) in Å.
    ///     radii: One positive shell radius per atom in Å.
    ///     margin: Absolute length in Å to subtract from each burial radius.
    ///
    /// Returns:
    ///     Float64 points (M, 3) in atom and direction order, in Å.
    ///
    /// Raises:
    ///     ValueError: Invalid inputs, margin outside [0, min(radii)) or
    ///         a point that cannot be resolved.
    #[pyo3(signature=(centers, radii, *, margin=0.0))]
    fn shell<'py>(
        &self,
        py: Python<'py>,
        centers: ArrayArgDyn<'_, f64>,
        radii: Vec<f64>,
        margin: f64,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let x = points_from_array(&centers, "centers")?;
        let points = py
            .detach(move || self.inner.shell(&x, &radii, margin))
            .map_err(crate::error::py_value_err)?;
        Ok(points_to_py(py, &points))
    }

    /// Place the grid around each atom and remove buried points.
    ///
    /// Args:
    ///     centers: Finite atom coordinates (N, 3) in Å.
    ///     radii: Positive radii in Å in atom order.
    ///     scales: Positive shell multipliers in sampling order.
    ///     tolerance: Dimensionless tolerance subtracted from the smallest
    ///         multiplier to obtain the burial threshold.
    ///     count: Optional positive sample count, evenly spaced in the
    ///         exposed order. Repeats points when more samples are requested.
    ///
    /// Returns:
    ///     Float64 points (M, 3) in shell, atom, direction order, in Å.
    ///
    /// Raises:
    ///     ValueError: Invalid or incompatible inputs, or unresolved points.
    #[pyo3(signature=(centers, radii, scales, *, tolerance=0.0, count=None))]
    fn points<'py>(
        &self,
        py: Python<'py>,
        centers: ArrayArgDyn<'_, f64>,
        radii: Vec<f64>,
        scales: Vec<f64>,
        tolerance: f64,
        count: Option<usize>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let x = points_from_array(&centers, "centers")?;
        let points = py
            .detach(move || {
                let points = self.inner.points(&x, &radii, &scales, tolerance)?;
                match count {
                    Some(k) => SurfaceGrid::resample(&points, k),
                    None => Ok(points),
                }
            })
            .map_err(crate::error::py_value_err)?;
        Ok(points_to_py(py, &points))
    }
}

/// Approach a target with a rigidly rotated probe along several directions.
///
/// Args:
///     target: Float64 array of target coordinates (N, 3) in Å.
///     target_radii: Positive radii in Å, one per target atom.
///     probe: Float64 array of probe coordinates (M, 3) in Å. The rotation
///         is about the origin of these coordinates.
///     probe_radii: Positive radii in Å, one per probe atom.
///
/// Raises:
///     ValueError: Either body is empty, or its coordinates or radii are invalid.
#[pyclass(module = "molpy.builder", name = "ContactScan", frozen)]
pub struct PyContactScan {
    inner: ContactScan,
}

#[pymethods]
impl PyContactScan {
    #[new]
    fn new(
        target: ArrayArgDyn<'_, f64>,
        target_radii: Vec<f64>,
        probe: ArrayArgDyn<'_, f64>,
        probe_radii: Vec<f64>,
    ) -> PyResult<Self> {
        let inner = ContactScan::new(
            &points_from_array(&target, "target")?,
            &target_radii,
            &points_from_array(&probe, "probe")?,
            &probe_radii,
        )
        .map_err(crate::error::py_value_err)?;
        Ok(Self { inner })
    }

    /// Translate an unrotated probe towards the target on a single ray.
    ///
    /// Args:
    ///     direction: Outward direction. Only its orientation is used.
    ///     scale: Positive multiplier of the sums of atomic radii.
    ///     offset: Translation at the ray endpoint in Å. Defaults to zero.
    ///
    /// Returns:
    ///     Full translation in Å including the offset, or None for a miss.
    ///
    /// Raises:
    ///     ValueError: Invalid input or numerically unresolved geometry.
    #[pyo3(signature=(direction, *, scale, offset=None))]
    fn first_contact<'py>(
        &self,
        py: Python<'py>,
        direction: Vec3,
        scale: f64,
        offset: Option<Vec3>,
    ) -> PyResult<Option<Bound<'py, PyArray1<f64>>>> {
        let shift = py
            .detach(move || {
                self.inner
                    .first_contact(direction, offset.unwrap_or([0.; 3]), scale)
            })
            .map_err(crate::error::py_value_err)?;
        Ok(shift.map(|v| vector_to_py(py, &v)))
    }

    /// Stop at the first contact on each ray, starting from infinity.
    ///
    /// Args:
    ///     directions: Float64 array (K, 3) of rays pointing from the
    ///         origin towards the approaching probe. Lengths are ignored.
    ///     rotations: Float64 array (K, 3, 3) of proper rotations acting
    ///         on column vectors, one per direction.
    ///     scale: Positive multiplier of the sums of atomic radii.
    ///     site: Zero-based target atom row for reporting distance ratios.
    ///
    /// Returns:
    ///     ContactPoses in input order. All atoms constrain the translation.
    ///
    /// Raises:
    ///     ValueError: A ray misses the target, the site is out of range,
    ///         or any of the inputs or resulting coordinates is invalid.
    #[pyo3(signature=(directions, rotations, *, scale, site))]
    fn approach(
        &self,
        py: Python<'_>,
        directions: ArrayArgDyn<'_, f64>,
        rotations: ArrayArgDyn<'_, f64>,
        scale: f64,
        site: usize,
    ) -> PyResult<PyContactPoses> {
        let rays = points_from_array(&directions, "directions")?;
        let matrices = matrices_from_array(&rotations, "rotations")?;
        let inner = py
            .detach(move || self.inner.approach(&rays, &matrices, scale, site))
            .map_err(crate::error::py_value_err)?;
        Ok(PyContactPoses { inner })
    }
}

/// Translations and closest site distance ratios from a ContactScan.
#[pyclass(module = "molpy.builder", name = "ContactPoses", frozen)]
pub struct PyContactPoses {
    inner: ContactPoses,
}

#[pymethods]
impl PyContactPoses {
    /// One translation in Å per rotation, as a (K, 3) array.
    #[getter]
    fn translations<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        points_to_py(py, self.inner.translations())
    }

    /// Minimum distance divided by the sum of radii from the chosen
    /// target atom to any probe atom, as a (K,) array.
    #[getter]
    fn ratios<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.ratios().to_vec().into_pyarray(py)
    }

    /// Rank directions by increasing site ratio with stable ties.
    ///
    /// Args:
    ///     atol: Absolute tolerance from each tie group's minimum ratio.
    ///
    /// Returns:
    ///     Zero-based input rows. Tied rows retain their input order.
    ///
    /// Raises:
    ///     ValueError: The tolerance is negative or non-finite.
    #[pyo3(signature=(*,atol=0.0))]
    fn order(&self, atol: f64) -> PyResult<Vec<usize>> {
        self.inner.order(atol).map_err(crate::error::py_value_err)
    }
}

/// Pack whole molecules into an orthorhombic periodic box by rigid motions.
///
/// Args:
///     min_distance: Minimum distance between atoms of different molecules
///         and periodic images in Å.
///     seed: Seed of the initial placement and rotations.
///     max_steps: Maximum number of relaxation steps.
///
/// Raises:
///     ValueError: The distance is nonpositive or not finite, or the budget is zero.
#[pyclass(module = "molpy.builder", name = "RigidPacker", frozen)]
pub struct PyRigidPacker {
    inner: RigidPacker,
}

#[pymethods]
impl PyRigidPacker {
    #[new]
    #[pyo3(signature=(min_distance, *, seed=0, max_steps=2000))]
    fn new(min_distance: f64, seed: u64, max_steps: usize) -> PyResult<Self> {
        let inner =
            RigidPacker::new(min_distance, seed, max_steps).map_err(crate::error::py_value_err)?;
        Ok(Self { inner })
    }

    /// Place each distinct ``mol_id`` group as one rigid body.
    ///
    /// Args:
    ///     frame: Whole molecules with unwrapped coordinates, an unsigned
    ///         ``atoms.mol_id`` column and a fully periodic orthorhombic box.
    ///
    /// Returns:
    ///     Float64 coordinates (N, 3) in Å in input row order. Centroids are
    ///     inside the primary cell. Molecules crossing a face remain whole.
    ///     The input frame is unchanged.
    ///
    /// Raises:
    ///     ValueError: Invalid input, a bond between groups or unresolved contacts.
    fn pack<'py>(&self, py: Python<'py>, frame: &PyFrame) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let source = frame.clone_core_frame()?;
        let xyz = py
            .detach(move || self.inner.pack(&source))
            .map_err(crate::error::py_value_err)?;
        Ok(xyz.into_pyarray(py))
    }
}

/// Exact single-wall carbon nanotube builder.
#[pyclass(module = "molpy.builder", name = "CarbonTubeBuilder", subclass)]
pub struct PyCarbonTubeBuilder {
    inner: CarbonTubeBuilder,
}

#[pymethods]
impl PyCarbonTubeBuilder {
    #[new]
    #[pyo3(signature = (n, m, *, length=None, cells=None, bond_length=1.42, periodic=false, vacuum=10.0))]
    fn new(
        n: u32,
        m: u32,
        length: Option<f64>,
        cells: Option<usize>,
        bond_length: f64,
        periodic: bool,
        vacuum: f64,
    ) -> PyResult<Self> {
        if length.is_some() && cells.is_some() {
            return Err(PyTypeError::new_err(
                "length and cells are mutually exclusive",
            ));
        }

        let mut inner = CarbonTubeBuilder::new(n, m)
            .map_err(|error| PyValueError::new_err(error.to_string()))?
            .with_bond_length(bond_length)
            .map_err(|error| PyValueError::new_err(error.to_string()))?
            .with_periodic(periodic)
            .with_vacuum(vacuum)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        let extent = match (cells, length) {
            (Some(cells), _) => Some(TubeExtent::Cells(cells)),
            (None, Some(length)) => Some(TubeExtent::Length(length)),
            (None, None) => None,
        };
        if let Some(extent) = extent {
            inner = inner
                .with_extent(extent)
                .map_err(|error| PyValueError::new_err(error.to_string()))?;
        }
        inner
            .validate()
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        Ok(Self { inner })
    }

    /// Build a fresh frame containing atoms, bonds, and the simulation box.
    #[pyo3(signature = (*, atom_type=None, charge=0.0))]
    fn build(&self, atom_type: Option<String>, charge: f64) -> PyResult<PyFrame> {
        let mut builder = self
            .inner
            .clone()
            .with_charge(charge)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        if let Some(atom_type) = atom_type {
            builder = builder
                .with_atom_type(atom_type)
                .map_err(|error| PyValueError::new_err(error.to_string()))?;
        }
        PyFrame::from_core_frame(
            builder
                .build()
                .map_err(|error| PyValueError::new_err(error.to_string()))?,
        )
    }

    /// Return the matching simulation cell, optionally overriding vacuum.
    #[pyo3(signature = (*, vacuum=None))]
    fn cell(&self, vacuum: Option<f64>) -> PyResult<PyBox> {
        let builder = match vacuum {
            Some(vacuum) => self
                .inner
                .clone()
                .with_vacuum(vacuum)
                .map_err(|error| PyValueError::new_err(error.to_string()))?,
            None => self.inner.clone(),
        };
        Ok(PyBox {
            inner: builder
                .cell()
                .map_err(|error| PyValueError::new_err(error.to_string()))?,
        })
    }

    #[getter]
    fn n(&self) -> u32 {
        self.inner.n()
    }

    #[getter]
    fn m(&self) -> u32 {
        self.inner.m()
    }

    #[getter]
    fn cells(&self) -> usize {
        self.inner.cells()
    }

    #[getter]
    fn bond_length(&self) -> f64 {
        self.inner.bond_length()
    }

    #[getter]
    fn periodic(&self) -> bool {
        self.inner.periodic()
    }
}

/// Rectangular graphene (honeycomb) sheet builder.
#[pyclass(module = "molpy.builder", name = "GrapheneBuilder", subclass)]
pub struct PyGrapheneBuilder {
    inner: GrapheneBuilder,
}

#[pymethods]
impl PyGrapheneBuilder {
    #[new]
    #[pyo3(signature = (nx, ny, *, bond_length=1.42, vacuum=10.0, periodic_xy=true))]
    fn new(nx: u32, ny: u32, bond_length: f64, vacuum: f64, periodic_xy: bool) -> PyResult<Self> {
        let inner = GrapheneBuilder::new(nx, ny)
            .map_err(|e| PyValueError::new_err(e.to_string()))?
            .with_bond_length(bond_length)
            .map_err(|e| PyValueError::new_err(e.to_string()))?
            .with_vacuum(vacuum)
            .map_err(|e| PyValueError::new_err(e.to_string()))?
            .with_periodic_xy(periodic_xy);
        Ok(Self { inner })
    }

    #[pyo3(signature = (*, atom_type=None, charge=0.0))]
    fn build(&self, atom_type: Option<String>, charge: f64) -> PyResult<PyFrame> {
        let mut builder = self
            .inner
            .clone()
            .with_charge(charge)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        if let Some(atom_type) = atom_type {
            builder = builder
                .with_atom_type(atom_type)
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
        }
        PyFrame::from_core_frame(
            builder
                .build()
                .map_err(|e| PyValueError::new_err(e.to_string()))?,
        )
    }

    #[pyo3(signature = (*, vacuum=None))]
    fn cell(&self, vacuum: Option<f64>) -> PyResult<PyBox> {
        let builder = match vacuum {
            Some(v) => self
                .inner
                .clone()
                .with_vacuum(v)
                .map_err(|e| PyValueError::new_err(e.to_string()))?,
            None => self.inner.clone(),
        };
        Ok(PyBox {
            inner: builder
                .cell()
                .map_err(|e| PyValueError::new_err(e.to_string()))?,
        })
    }

    #[getter]
    fn nx(&self) -> u32 {
        self.inner.nx()
    }

    #[getter]
    fn ny(&self) -> u32 {
        self.inner.ny()
    }

    #[getter]
    fn bond_length(&self) -> f64 {
        self.inner.bond_length()
    }

    #[getter]
    fn periodic_xy(&self) -> bool {
        self.inner.periodic_xy()
    }
}

/// The translation-only placer — ``molpy.builder.SitePlacer``.
///
/// Each copy's centroid (the mean of its atom positions, Å) lands on its site;
/// rotation is the orienter's job. Takes no arguments.
///
/// Examples
/// --------
/// >>> assembler = molpy.builder.Assembler(
/// ...     library, molpy.builder.SitePlacer(), molpy.builder.AxisOrienter()
/// ... )
#[pyclass(module = "molpy.builder", name = "SitePlacer", frozen)]
pub struct PySitePlacer;

#[pymethods]
impl PySitePlacer {
    #[new]
    fn new() -> Self {
        Self
    }

    fn __repr__(&self) -> String {
        "SitePlacer()".to_owned()
    }
}

/// The growth placer — ``molpy.builder.GrowthPlacer``.
///
/// Grows each molecule copy by copy in the assembler's walk order: the first
/// copy keeps its template pose (its centroid on the site when the
/// site graph has positions), and every later copy is rotated and moved so
/// the anchor of its port toward its parent points back along the parent's
/// leaving bond, one covalent bond length (the two anchors' covalent radii)
/// from the parent's anchor. Needs no site positions; bond angles and
/// overlaps are left to a later minimisation.
///
/// A site with more than one bond to sites placed before it — a ladder, a
/// ring, crosslink or periodic closure, a bridge between two placed sites —
/// is placed by one rigid least-squares fit closing them all: the best
/// geometry a rigid copy gives. A rigid copy cannot always close them, and a
/// later minimisation relaxes what the fit leaves; when the geometry must
/// close, ``max_fit_rmsd`` refuses a fit that misses its targets by more.
///
/// Parameters
/// ----------
/// max_fit_rmsd : float, optional
///     The misfit allowed (Å, root mean square). ``None`` accepts every fit.
///
/// Raises
/// ------
/// ValueError
///     If ``max_fit_rmsd`` is negative or not finite.
#[pyclass(module = "molpy.builder", name = "GrowthPlacer", frozen)]
pub struct PyGrowthPlacer {
    inner: GrowthPlacer,
}

#[pymethods]
impl PyGrowthPlacer {
    #[new]
    #[pyo3(signature = (*, max_fit_rmsd=None))]
    fn new(max_fit_rmsd: Option<f64>) -> PyResult<Self> {
        let inner = match max_fit_rmsd {
            Some(max) => GrowthPlacer::new()
                .with_max_fit_rmsd(max)
                .map_err(|e| PyValueError::new_err(e.to_string()))?,
            None => GrowthPlacer::new(),
        };
        Ok(Self { inner })
    }

    /// The misfit a several-bond fit may have (Å); ``None`` accepts any.
    #[getter]
    fn max_fit_rmsd(&self) -> Option<f64> {
        self.inner.max_fit_rmsd()
    }

    fn __repr__(&self) -> String {
        match self.inner.max_fit_rmsd() {
            Some(max) => format!("GrowthPlacer(max_fit_rmsd={max})"),
            None => "GrowthPlacer()".to_owned(),
        }
    }
}

/// The axis orienter — ``molpy.builder.AxisOrienter``.
///
/// Turns each copy about its template's centroid. A chain site (only
/// ``<`` / ``>`` ports, a two-port template) matches the template's
/// backbone-to-centre direction to the site axis (``CoarseGrain.axes``) and
/// its two joining atoms to the site's bond line. Any other bonded site fits
/// the template's port directions to its bond directions. A site with no
/// bond is not turned. Takes no arguments.
#[pyclass(module = "molpy.builder", name = "AxisOrienter", frozen)]
pub struct PyAxisOrienter;

#[pymethods]
impl PyAxisOrienter {
    #[new]
    fn new() -> Self {
        Self
    }

    fn __repr__(&self) -> String {
        "AxisOrienter()".to_owned()
    }
}

/// One placed, linked world from a site graph — ``molpy.builder.Assembler``.
///
/// Each bead of the site graph is one unit: a copy of
/// ``library[bead_type]``, turned by the orienter (when given) and given its
/// pose by the placer.
/// Each site bond joins one port of each end's copy (``<`` with ``>``, ``$``
/// with ``$``); the leaving groups are removed. Any topology works: chains,
/// branches, rings. Every atom gets ``frag_id`` (the site's ordinal),
/// ``mol_id`` (its connected component's ordinal + 1), ``template`` (the
/// library name it was copied from) and ``template_atom`` (its row in that
/// template, never renumbered).
///
/// Parameters
/// ----------
/// library : Mapping[str, MolGraph | Atomistic | CoarseGrain]
///     Name → template, copied at construction, every template of ONE graph
///     type — the type :meth:`assemble` builds the world as — with ports
///     where a site bonds. A template without ports can only fill an
///     unbonded site.
/// placer : SitePlacer | GrowthPlacer
///     ``SitePlacer`` moves each copy's centroid onto its site;
///     ``GrowthPlacer`` grows each molecule onto its parents' ports and needs
///     no site positions.
/// orienter : AxisOrienter, optional
///     Turns each copy about its centroid before it is placed; needs
///     site positions.
/// cell : Box, optional
///     The periodic cell a site bond's image is counted in. A site bond with
///     ``ix`` / ``iy`` / ``iz`` joins its second site in the image
///     ``H · (ix, iy, iz)`` away, so a chain or network closes through the
///     cell's faces; such a bond without a cell is refused.
/// retype : Patch | Perceive, optional
///     For an ``Atomistic`` library: how atom types follow the junctions.
///     ``None`` keeps every type; a ``Patch`` writes the types it declares
///     for each linked anchor's copy; a ``Perceive`` the types its typifier
///     perceives over the whole world. Either way the junction stage brings
///     the world's angles, dihedrals and pair rows up to the new bonds.
///
/// Raises
/// ------
/// TypeError
///     If ``library`` is not a mapping of ``str`` to graphs of one type,
///     ``placer`` is not a :class:`SitePlacer` or :class:`GrowthPlacer`,
///     ``orienter`` is not an :class:`AxisOrienter`, or ``retype`` is given
///     for a library that is not of ``Atomistic`` templates.
/// ValueError
///     If ``library`` is empty (it names the world's graph type).
///
/// Examples
/// --------
/// >>> sites = molpy.builder.Coarsener(cg).coarsen(groups, names)
/// >>> world = molpy.builder.Assembler(
/// ...     {"PMA": pma, "Li": li},
/// ...     molpy.builder.SitePlacer(),
/// ...     molpy.builder.AxisOrienter(),
/// ... ).assemble(sites)
#[pyclass(module = "molpy.builder", name = "Assembler", frozen)]
pub struct PyAssembler {
    inner: AnyAssembler,
}

/// An assembler over one graph type: the library's.
enum AnyAssembler {
    MolGraph(Assembler<MolGraph>),
    Atomistic(Assembler<Atomistic>),
    CoarseGrain(Assembler<CoarseGrain>),
}

/// Which placer an `Assembler` was given: the type is the whole choice.
#[derive(Clone, Copy)]
enum PlacerKind {
    Site,
    Growth(GrowthPlacer),
}

impl PlacerKind {
    fn of(placer: &Bound<'_, PyAny>) -> PyResult<Self> {
        if placer.cast::<PySitePlacer>().is_ok() {
            Ok(Self::Site)
        } else if let Ok(growth) = placer.cast::<PyGrowthPlacer>() {
            Ok(Self::Growth(growth.get().inner))
        } else {
            Err(PyTypeError::new_err(format!(
                "placer must be a SitePlacer or a GrowthPlacer, not {}",
                placer.get_type().name()?
            )))
        }
    }

    fn build<G: Graph>(self) -> Box<dyn Placer<G>> {
        match self {
            Self::Site => Box::new(SitePlacer::new()),
            Self::Growth(placer) => Box::new(placer),
        }
    }
}

/// The library's templates as one graph type, copied.
fn templates<G>(
    library: &[(String, Bound<'_, PyAny>)],
    copy: impl Fn(&Bound<'_, PyAny>) -> Option<PyResult<G>>,
    class: &str,
) -> PyResult<HashMap<String, G>> {
    library
        .iter()
        .map(|(name, value)| {
            let template = copy(value).ok_or_else(|| {
                PyTypeError::new_err(format!(
                    "library['{name}'] must be a {class} like the rest of the library: \
                     every template is of the world's one graph type"
                ))
            })??;
            Ok((name.clone(), template))
        })
        .collect()
}

fn assembler<G: Graph>(
    library: HashMap<String, G>,
    placer: PlacerKind,
    orienter: bool,
    cell: Option<&SimBox>,
) -> Assembler<G> {
    let orienter = orienter.then(|| Box::new(AxisOrienter::new()) as Box<dyn Orienter<G>>);
    let assembler = Assembler::new(library, placer.build(), orienter);
    match cell {
        Some(cell) => assembler.with_cell(cell.clone()),
        None => assembler,
    }
}

#[pymethods]
impl PyAssembler {
    #[new]
    #[pyo3(signature = (library, placer, orienter=None, *, retype=None, cell=None))]
    fn new(
        library: &Bound<'_, PyMapping>,
        placer: &Bound<'_, PyAny>,
        orienter: Option<&Bound<'_, PyAxisOrienter>>,
        retype: Option<&Bound<'_, PyAny>>,
        cell: Option<PyRef<'_, PyBox>>,
    ) -> PyResult<Self> {
        let cell = cell.as_ref().map(|b| &b.inner);
        let placer = PlacerKind::of(placer)?;
        let orienter = orienter.is_some();
        let library: Vec<(String, Bound<'_, PyAny>)> = library
            .items()?
            .iter()
            .map(|item| item.extract())
            .collect::<PyResult<_>>()?;
        let Some((_, first)) = library.first() else {
            return Err(PyValueError::new_err(
                "an Assembler needs at least one template: the library's graph type is the world's",
            ));
        };
        let inner = if first.cast::<PyAtomistic>().is_ok() {
            let copy = |value: &Bound<'_, PyAny>| {
                let graph = value.cast::<PyAtomistic>().ok()?;
                Some(
                    graph
                        .try_borrow()
                        .map(|g| g.core().clone())
                        .map_err(PyErr::from),
                )
            };
            AnyAssembler::Atomistic(
                assembler(
                    templates(&library, copy, "Atomistic")?,
                    placer,
                    orienter,
                    cell,
                )
                .with_retype(retype_of(retype)?),
            )
        } else if retype.is_some() {
            return Err(PyTypeError::new_err(
                "retype changes atom types: it needs a library of Atomistic templates",
            ));
        } else if first.cast::<PyCoarseGrain>().is_ok() {
            let copy = |value: &Bound<'_, PyAny>| {
                let graph = value.cast::<PyCoarseGrain>().ok()?;
                Some(
                    graph
                        .try_borrow()
                        .map(|g| g.core().clone())
                        .map_err(PyErr::from),
                )
            };
            AnyAssembler::CoarseGrain(assembler(
                templates(&library, copy, "CoarseGrain")?,
                placer,
                orienter,
                cell,
            ))
        } else if first.cast::<PyMolGraph>().is_ok() {
            let copy = |value: &Bound<'_, PyAny>| {
                let graph = value.cast::<PyMolGraph>().ok()?;
                Some(
                    graph
                        .try_borrow()
                        .map(|g| g.core().clone())
                        .map_err(PyErr::from),
                )
            };
            AnyAssembler::MolGraph(assembler(
                templates(&library, copy, "MolGraph")?,
                placer,
                orienter,
                cell,
            ))
        } else {
            return Err(PyTypeError::new_err(format!(
                "library values must be graphs (MolGraph, Atomistic, CoarseGrain), not {}",
                first.get_type().name()?
            )));
        };
        Ok(Self { inner })
    }

    /// Place and join one copy per site; return the world.
    ///
    /// The GIL is released while assembling.
    ///
    /// Parameters
    /// ----------
    /// sites : CoarseGrain
    ///     The site graph: each bead's ``bead_type`` names its template and
    ///     each bond joins two copies; its optional position (Å) and axis
    ///     are read by the placer and the orienter.
    ///
    /// Returns
    /// -------
    /// MolGraph | Atomistic | CoarseGrain
    ///     The world, of the library's graph type; ports without a site bond
    ///     stay on it. Empty when ``sites`` is empty.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     Naming the site at fault: a bead lacks its type or position, a name
    ///     is not in the library, no accepting port exists for every bond of
    ///     a site, a site cannot be oriented or placed, a join is refused, or
    ///     the world breaks the graph type's invariant.
    fn assemble(&self, py: Python<'_>, sites: PyRef<'_, PyCoarseGrain>) -> PyResult<Py<PyAny>> {
        let sites = sites.core().clone();
        let refuse = |e: AssembleError| PyValueError::new_err(e.to_string());
        Ok(match &self.inner {
            AnyAssembler::MolGraph(a) => {
                let world = py.detach(|| a.assemble(&sites)).map_err(refuse)?;
                PyMolGraph::from_core(py, world)?.into_any()
            }
            AnyAssembler::Atomistic(a) => {
                let world = py.detach(|| a.assemble(&sites)).map_err(refuse)?;
                PyAtomistic::from_core(py, world)?.into_any()
            }
            AnyAssembler::CoarseGrain(a) => {
                let world = py.detach(|| a.assemble(&sites)).map_err(refuse)?;
                PyCoarseGrain::from_core(py, world)?.into_any()
            }
        })
    }

    /// :meth:`assemble`, and what its junction stage did.
    ///
    /// For an ``Atomistic`` library only: the junction stage brings the
    /// linked world's graph-derived terms up to its new bonds — the angles,
    /// dihedrals and pair rows of every kind the templates carry, the pairs a
    /// ring closure shortens reclassified and stripped to their ``n_bonds`` —
    /// and changes no atom type.
    ///
    /// Returns
    /// -------
    /// tuple[Atomistic, JunctionReport]
    ///
    /// Raises
    /// ------
    /// TypeError
    ///     If the library is not of ``Atomistic`` templates.
    /// ValueError
    ///     As :meth:`assemble`.
    fn assemble_with_report<'py>(
        &self,
        py: Python<'py>,
        sites: PyRef<'_, PyCoarseGrain>,
    ) -> PyResult<(Py<PyAny>, PyJunctionReport)> {
        let AnyAssembler::Atomistic(a) = &self.inner else {
            return Err(PyTypeError::new_err(
                "assemble_with_report needs a library of Atomistic templates",
            ));
        };
        let sites = sites.core().clone();
        let (world, report) = py
            .detach(|| a.assemble_with_report(&sites))
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let world = PyAtomistic::from_core(py, world)?.into_any();
        Ok((
            world.clone_ref(py),
            PyJunctionReport {
                world,
                inner: report,
            },
        ))
    }

    fn __repr__(&self) -> String {
        let class = match self.inner {
            AnyAssembler::MolGraph(_) => "MolGraph",
            AnyAssembler::Atomistic(_) => "Atomistic",
            AnyAssembler::CoarseGrain(_) => "CoarseGrain",
        };
        format!("Assembler(<{class} library>)")
    }
}

/// The graph a [`PyCoarsener`] holds: either public leaf that carries nodes
/// with positions and masses.
enum CoarsenSource {
    CoarseGrain(Py<PyCoarseGrain>),
    Atomistic(Py<PyAtomistic>),
}

impl CoarsenSource {
    fn object<'py>(&self, py: Python<'py>) -> &Bound<'py, PyAny> {
        match self {
            Self::CoarseGrain(cg) => cg.bind(py).as_any(),
            Self::Atomistic(mol) => mol.bind(py).as_any(),
        }
    }
}

/// Coarse-graining of a held source graph — `molpy.builder.Coarsener`.
///
/// Site ``I`` of the result stands for ``groups[I]``: it sits at the group's
/// mass-weighted centre (Å; no periodic imaging, so unwrap first), carries the
/// group's summed ``mass`` and ``bead_type = names[I]``, and records the
/// group's handles as its members. Two sites are bonded once when a source
/// bond joins their groups. The groups must be disjoint; ``SubgraphMatcher``
/// returns overlapping ones, so the caller selects first.
///
/// Parameters
/// ----------
/// source : CoarseGrain or Atomistic
///     The graph whose nodes are grouped. The object is held, not copied, and
///     read at each :meth:`coarsen` call.
///
/// Raises
/// ------
/// TypeError
///     If ``source`` is neither a :class:`~molpy.core.CoarseGrain` nor an
///     :class:`~molpy.core.Atomistic`.
///
/// Examples
/// --------
/// >>> groups = molpy.perceive.SubgraphMatcher(pattern).find(cg)
/// >>> sites = molpy.builder.Coarsener(cg).coarsen(groups, ["PMA"] * len(groups))
#[pyclass(module = "molpy.builder", name = "Coarsener", frozen)]
pub struct PyCoarsener {
    source: CoarsenSource,
}

#[pymethods]
impl PyCoarsener {
    #[new]
    fn new(source: &Bound<'_, PyAny>) -> PyResult<Self> {
        let source = if let Ok(cg) = source.cast::<PyCoarseGrain>() {
            CoarsenSource::CoarseGrain(cg.clone().unbind())
        } else if let Ok(mol) = source.cast::<PyAtomistic>() {
            CoarsenSource::Atomistic(mol.clone().unbind())
        } else {
            return Err(PyTypeError::new_err(format!(
                "Coarsener source must be a CoarseGrain or an Atomistic, not {}",
                source.get_type().name()?
            )));
        };
        Ok(Self { source })
    }

    /// A new :class:`~molpy.core.CoarseGrain` with one site per group.
    ///
    /// The GIL is released while mapping.
    ///
    /// Parameters
    /// ----------
    /// groups : Sequence[Iterable[Atom | Bead]]
    ///     Disjoint, non-empty node groups of the source (views or ``Refs``).
    /// names : Sequence[str]
    ///     One site ``bead_type`` per group.
    ///
    /// Returns
    /// -------
    /// CoarseGrain
    ///     The sites, in group order; empty when ``groups`` is empty. Each
    ///     site's members (:meth:`CoarseGrain.bead_members`) are its group's
    ///     nodes of the source.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If ``groups`` and ``names`` differ in length, a group is empty, a
    ///     node belongs to another graph or is listed twice, or a group has
    ///     no centre (a missing coordinate or mass, a non-positive total
    ///     mass); nodes are named by their handle.
    fn coarsen(
        &self,
        py: Python<'_>,
        groups: Vec<Bound<'_, PyAny>>,
        names: Vec<String>,
    ) -> PyResult<Py<PyCoarseGrain>> {
        let source = self.source.object(py);
        let leaf = Leaf::of(source)?;
        let groups: Vec<Vec<NodeId>> = groups
            .iter()
            .map(|group| leaf.own_nodes(group))
            .collect::<PyResult<_>>()?;
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        let sites = match &self.source {
            CoarsenSource::CoarseGrain(cg) => {
                let cg = cg.bind(py).try_borrow()?;
                let graph = cg.core();
                py.detach(|| Coarsener::new(graph).coarsen(&groups, &names))
            }
            CoarsenSource::Atomistic(mol) => {
                let mol = mol.bind(py).try_borrow()?;
                let graph = mol.core();
                py.detach(|| Coarsener::new(graph).coarsen(&groups, &names))
            }
        }
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
        PyCoarseGrain::with_member_world(py, sites, Some(source.clone().unbind()))
    }

    fn __repr__(&self) -> String {
        let source = match self.source {
            CoarsenSource::CoarseGrain(_) => "CoarseGrain",
            CoarsenSource::Atomistic(_) => "Atomistic",
        };
        format!("Coarsener(<{source}>)")
    }
}

/// Register `molpy.builder`.
/// Atom types a link gives a copy of a template, declared per anchor
/// (``molrs::builder::Patch``).
///
/// ``Patch({(template, anchor_row): {row: type, ...}, ...})``: when the
/// anchor at ``anchor_row`` of ``template`` gains a junction bond, the atoms
/// of the same copy at each ``row`` take ``type``. Atoms are found by their
/// ``frag_id``, ``template`` and ``template_atom``, which the ``Assembler``
/// stamps.
///
/// An entry is per anchor: the same types apply whatever the anchor is linked
/// to. Only types change — no charge, atom or term. An anchor no entry names,
/// and a copy with no linked anchor (a chain end), keep their types.
#[pyclass(module = "molpy.builder", name = "Patch", frozen)]
pub(crate) struct PyPatch {
    inner: Patch,
}

#[pymethods]
impl PyPatch {
    #[new]
    fn new(entries: HashMap<(String, usize), HashMap<usize, String>>) -> Self {
        let mut inner = Patch::new();
        for ((template, anchor), types) in entries {
            inner.insert(template, anchor, types);
        }
        Self { inner }
    }
}

/// One retyped atom as Python sees it: the atom, its type before and after.
type RetypedRow<'py> = (Bound<'py, PyAny>, Option<String>, String);

/// Atom types perceived again over the whole linked graph by a native
/// typifier (``molrs::builder::Perceive``).
///
/// ``Perceive(typifier, radius=None)``: the typifier's ``assign`` runs on a
/// copy of the whole world; only each atom's ``type`` is read and written back
/// where it changes. Its bonded terms, parameters and output force field are
/// not used — the parameter assignment that follows overwrites what the old
/// types left.
///
/// With ``radius``, only atoms at most ``radius`` bonds from a junction anchor
/// may change: the perception is still of the whole world (a type can depend
/// on far atoms), and the call is refused when it would change any atom
/// beyond the radius — the rest of the world is verified, not assumed, to be
/// typed already.
///
/// Raises
/// ------
/// TypeError
///     If ``typifier`` is not a native typifier (``AtdTypifier``,
///     ``OplsAaTypifier``, ``Mmff94Typifier``, ``ElementTypifier``, …): a
///     Python subclass's ``assign`` cannot run while the GIL is released.
#[pyclass(module = "molpy.builder", name = "Perceive", frozen)]
pub(crate) struct PyPerceive {
    inner: Perceive,
}

#[pymethods]
impl PyPerceive {
    #[new]
    #[pyo3(signature = (typifier, *, radius=None))]
    fn new(typifier: &Bound<'_, PyTypifier>, radius: Option<usize>) -> PyResult<Self> {
        let shared = typifier.try_borrow()?.shared().ok_or_else(|| {
            PyTypeError::new_err("Perceive needs a native typifier, not a Python subclass")
        })?;
        let inner = Perceive::new(shared);
        Ok(Self {
            inner: match radius {
                Some(radius) => inner.within(radius),
                None => inner,
            },
        })
    }
}

/// The core policy of a ``retype=`` argument: ``None`` keeps every type.
fn retype_of(retype: Option<&Bound<'_, PyAny>>) -> PyResult<Retype> {
    let Some(retype) = retype else {
        return Ok(Retype::Keep);
    };
    if let Ok(patch) = retype.cast::<PyPatch>() {
        return Ok(Retype::Patch(patch.get().inner.clone()));
    }
    if let Ok(perceive) = retype.cast::<PyPerceive>() {
        return Ok(Retype::Perceive(perceive.get().inner.clone()));
    }
    Err(PyTypeError::new_err(format!(
        "retype must be a Patch or a Perceive, not {}",
        retype.get_type().name()?
    )))
}

/// What a junction stage did (``molrs::builder::JunctionReport``), as views
/// of the world it was made for.
///
/// ``junctions`` are the ``Junction``s it was given. ``reclassified_pairs``
/// are the pair rows whose bond distance the new bonds shortened (a closed
/// ring's former 1-4 pair); each now holds only its ``n_bonds``.
#[pyclass(module = "molpy.builder", name = "JunctionReport", frozen)]
pub(crate) struct PyJunctionReport {
    world: Py<PyAny>,
    inner: JunctionReport,
}

#[pymethods]
impl PyJunctionReport {
    /// The junctions: the new bonds, their anchors and the charge folded
    /// onto each anchor.
    #[getter]
    fn junctions(&self, py: Python<'_>) -> Vec<PyJunction> {
        self.inner
            .junctions
            .iter()
            .map(|&inner| PyJunction {
                world: self.world.clone_ref(py),
                inner,
            })
            .collect()
    }

    /// The atoms whose type the policy changed, as ``(atom, before, after)``;
    /// ``before`` is ``None`` for an atom that had no type.
    #[getter]
    fn retyped<'py>(&self, py: Python<'py>) -> PyResult<Vec<RetypedRow<'py>>> {
        let leaf = Leaf::of(self.world.bind(py))?;
        self.inner
            .retyped
            .iter()
            .map(|r| Ok((leaf.node(u64::from(r.atom))?, r.from.clone(), r.to.clone())))
            .collect()
    }

    /// Pair rows whose bond distance the new bonds shortened.
    #[getter]
    fn reclassified_pairs(&self, py: Python<'_>) -> PyRefs {
        let handles = self
            .inner
            .reclassified_pairs
            .iter()
            .map(|&id| u64::from(id))
            .collect();
        PyRefs::of_relations(self.world.bind(py), "pairs", handles)
    }

    /// Angles added through the new bonds.
    #[getter]
    fn n_added_angles(&self) -> usize {
        self.inner.added_angles
    }

    /// Dihedrals added through the new bonds.
    #[getter]
    fn n_added_dihedrals(&self) -> usize {
        self.inner.added_dihedrals
    }

    /// Pair rows added through the new bonds.
    #[getter]
    fn n_added_pairs(&self) -> usize {
        self.inner.added_pairs
    }

    fn __repr__(&self) -> String {
        format!(
            "JunctionReport(junctions={}, n_added_angles={}, n_added_dihedrals={}, \
             n_added_pairs={}, reclassified_pairs={})",
            self.inner.junctions.len(),
            self.inner.added_angles,
            self.inner.added_dihedrals,
            self.inner.added_pairs,
            self.inner.reclassified_pairs.len()
        )
    }
}

/// Bring ``world``'s atom types and graph-derived terms up to the bonds of
/// ``junctions`` (``molrs::builder::update_junctions``): types by ``retype``,
/// then the angles, dihedrals and pair rows of every kind ``world`` carries,
/// the pairs a ring closure shortens reclassified and stripped to their
/// ``n_bonds``. Calling it again changes nothing.
///
/// Parameters
/// ----------
/// world : Atomistic
/// junctions : list[Junction]
///     What ``world.link`` returned, one per call.
/// retype : Patch | Perceive, optional
///     ``None`` changes no atom type; a ``Patch`` writes the types it
///     declares for each linked anchor's copy; a ``Perceive`` the types its
///     typifier perceives over the whole world.
///
/// Returns
/// -------
/// JunctionReport
///
/// Raises
/// ------
/// ValueError
///     If a junction was made on another graph, its bond is no longer a live
///     bond between its anchors, the patch cannot be applied (an anchor
///     without provenance, a patched atom gone or claimed by two copies, two
///     types for one atom), the typifier refuses the world or leaves an atom
///     untyped, or (with a radius) it would change an atom beyond the radius;
///     nothing is written then.
#[pyfunction(name = "update_junctions")]
#[pyo3(signature = (world, junctions, *, retype=None))]
fn py_update_junctions(
    world: &Bound<'_, PyAtomistic>,
    junctions: Vec<PyRef<'_, PyJunction>>,
    retype: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyJunctionReport> {
    if let Some(k) = junctions
        .iter()
        .position(|j| !j.world.bind(world.py()).is(world))
    {
        return Err(PyValueError::new_err(format!(
            "junction {k} was made on another graph"
        )));
    }
    let core: Vec<molrs::core::Junction> = junctions.iter().map(|j| j.inner).collect();
    let retype = retype_of(retype)?;
    let report =
        molrs::builder::update_junctions(world.try_borrow_mut()?.core_mut(), &core, &retype)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(PyJunctionReport {
        world: world.clone().into_any().unbind(),
        inner: report,
    })
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySurfaceGrid>()?;
    m.add_class::<PyContactScan>()?;
    m.add_class::<PyContactPoses>()?;
    m.add_class::<PyRigidPacker>()?;
    m.add_class::<PyCarbonTubeBuilder>()?;
    m.add_class::<PyGrapheneBuilder>()?;
    m.add_class::<PySitePlacer>()?;
    m.add_class::<PyGrowthPlacer>()?;
    m.add_class::<PyAxisOrienter>()?;
    m.add_class::<PyAssembler>()?;
    m.add_class::<PyJunctionReport>()?;
    m.add_class::<PyPatch>()?;
    m.add_class::<PyPerceive>()?;
    m.add_function(wrap_pyfunction!(py_update_junctions, m)?)?;
    m.add_class::<PyCoarsener>()?;
    crate::polymer::register(m)?;
    crate::symmetry::register(m)?;
    crate::lattice::register(m)?;
    crate::virtual_sites::register(m)
}
