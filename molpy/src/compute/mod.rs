//! Python bindings for `molrs::compute` (`molpy.compute`).
//!
//! Every entry of `ComputeSpec::all()` is one class here, under its core
//! name, and every class has the same two-step shape the core has:
//!
//! - `__init__` takes **configuration only** — the constructor arguments and
//!   `with_*` settings of the core type, by their spec names. An optional one
//!   is `None` in the signature, and the core setter is called only when it is
//!   given, so every default lives in the core.
//! - `compute(...)` takes **the data**, as keyword arguments named after the
//!   fields of the core `Input` struct. A compute whose core input is a slice
//!   of per-frame records (`Rdf`, `DistributionFunction`,
//!   `CombinedDistribution`, `SpatialDistribution`) takes one list per field.
//!
//! Each core output is a frozen class with read-only getters ([`py_result!`]),
//! and an output another compute consumes is passed back as that object
//! (`TimeCorrelation` into the fits, `SteinhardtResult` into `Pca`, …).
//!
//! Shared plumbing has one home each: the error mapping in [`error`], the
//! adapters from Python arguments to core inputs in [`args`], the output
//! conversion in [`output`], the descriptor classes in [`spec`] and the
//! configuration value types (`Axis`, `RegularGrid`, `Histogram`) in
//! [`values`].
//!
//! [`py_result!`]: output::py_result

mod args;
mod error;
mod output;
mod spec;
mod values;

mod bat;
mod cluster;
mod contacts;
mod decomposition;
mod density;
mod dielectric;
mod diffraction;
mod distribution;
mod dynamics;
mod environment;
mod fitting;
mod hbond;
mod helix;
mod kinetic;
mod kmeans;
mod linear_density;
mod order;
mod percolation;
mod piercing;
mod pmft;
mod polymer;
mod porosity;
mod protein_torsions;
mod rdf;
mod residue_contacts;
mod rmsd;
mod rmsf;
mod sasa;
mod shape;
mod site_rdf;
mod spectroscopy;
mod time_series;
mod voronoi;

use pyo3::prelude::*;

/// Register every compute class on the native module.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    spec::register(m)?;
    values::register(m)?;
    bat::register(m)?;
    protein_torsions::register(m)?;
    time_series::register(m)?;
    rmsd::register(m)?;
    rmsf::register(m)?;
    fitting::register(m)?;
    kinetic::register(m)?;
    dielectric::register(m)?;
    spectroscopy::register(m)?;
    rdf::register(m)?;
    site_rdf::register(m)?;
    density::register(m)?;
    linear_density::register(m)?;
    distribution::register(m)?;
    diffraction::register(m)?;
    dynamics::register(m)?;
    hbond::register(m)?;
    helix::register(m)?;
    order::register(m)?;
    environment::register(m)?;
    pmft::register(m)?;
    cluster::register(m)?;
    percolation::register(m)?;
    piercing::register(m)?;
    polymer::register(m)?;
    contacts::register(m)?;
    residue_contacts::register(m)?;
    shape::register(m)?;
    decomposition::register(m)?;
    kmeans::register(m)?;
    porosity::register(m)?;
    sasa::register(m)?;
    voronoi::register(m)?;
    Ok(())
}
