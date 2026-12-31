//! Python binding for the GAFF and GAFF2 typifiers (`molrs::ff::typifier::gaff`).
//!
//! `GaffTypifier` and `Gaff2Typifier` match the bonded terms of a molecule whose
//! atoms already carry GAFF atom types — what `AtdTypifier(parameter_set="gaff")` /
//! `"gaff2"` stamps — against the compiled `gaff.dat` / `gaff2.dat` table. Typing
//! atoms is the ATD typifier's job; the two compose, as in Rust:
//!
//! ```text
//! labelled = AtdTypifier(parameter_set="gaff2").typify(mol)
//! typed = Gaff2Typifier(missing=Parmchk()).typify(labelled)
//! ```

use pyo3::prelude::*;

use molrs::ff::typifier::{Gaff2Typifier, GaffTypifier};

use super::missing::PyMissing;
use super::{PyTypifier, typing_err};

/// Bind one GAFF door.
macro_rules! gaff_typifier {
    (
        $(#[$doc:meta])*
        $py_ty:ident, $core:ty, $name:literal
    ) => {
        $(#[$doc])*
        #[pyclass(module = "molpy.ff.typifier", name = $name, extends = PyTypifier, subclass)]
        #[derive(Debug)]
        pub struct $py_ty;

        #[pymethods]
        impl $py_ty {
            #[new]
            #[pyo3(
                signature = (*, missing = PyMissing::default()),
                text_signature = "(*, missing='error')"
            )]
            fn new(missing: PyMissing) -> PyResult<(Self, PyTypifier)> {
                let typifier = <$core>::new().with_missing(missing.0).map_err(typing_err)?;
                Ok((Self, PyTypifier::native(typifier)))
            }

            fn __repr__(&self) -> String {
                concat!($name, "()").to_owned()
            }
        }
    };
}

gaff_typifier! {
    /// GAFF bonded-term typifier (``gaff.dat``, GAFF 1.81) —
    /// ``molpy.ff.typifier.GaffTypifier``.
    ///
    /// Matches a molecule whose atoms already carry GAFF atom types
    /// (``keys.TYPE``, as ``AtdTypifier(parameter_set="gaff")`` stamps them)
    /// against the AMBER table compiled into molrs. Angles and dihedrals are
    /// regenerated from the bond graph; impropers are built as tleap builds
    /// them, in its atom order (centre third).
    ///
    /// A term takes the row of its own atom types, or else the wildcard row
    /// that covers it. What neither covers is missing: by default the molecule
    /// is refused and every such term named. An improper is missing where
    /// ``PARMCHK.DAT`` flags the centre as planar and tleap would find no row.
    ///
    /// The output (:meth:`forcefield`) holds the styles ``atom full``,
    /// ``pair lj/cut``, ``pair coul/cut`` (AMBER's Coulomb constant),
    /// ``bond harmonic``, ``angle harmonic``, ``dihedral periodic`` and
    /// ``improper periodic`` with AMBER's 1-4 weights (1/2 Lennard-Jones,
    /// 1/1.2 Coulomb), in the force-field IR's units. Charges are not a GAFF
    /// parameter: set ``atoms.charge`` with a charge model (:class:`BccModel`,
    /// :class:`GasteigerModel`) before pricing Coulomb.
    ///
    /// Parameters
    /// ----------
    /// missing : {"error", "skip"} or Parmchk or Analogy, default "error"
    ///     What is done with a missing term: refuse the molecule, leave the
    ///     term without a type, estimate it as parmchk2 does
    ///     (:class:`Parmchk`), or borrow a row you name (:class:`Analogy`). An
    ///     estimated term's type carries ``estimated``, ``estimate_method``,
    ///     ``estimate_analog`` and, where scored, ``estimate_penalty``; they
    ///     price nothing, so every engine writer passes them over (the frcmod
    ///     writer as the row's comment) and ``ForceField.merge`` ignores them.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     An :class:`Analogy` borrowing a row the table does not have; from
    ///     :meth:`typify`, an atom without a type, a type the table does not
    ///     declare, or a term ``missing`` refuses (every such term is listed).
    ///
    /// Examples
    /// --------
    /// >>> labelled = molpy.ff.typifier.AtdTypifier(parameter_set="gaff").typify(mol)
    /// >>> gaff = molpy.ff.typifier.GaffTypifier(missing=molpy.ff.typifier.Parmchk())
    /// >>> frame = gaff.typify(labelled).to_frame()
    /// >>> pots = molpy.ff.PotentialCompiler(gaff.forcefield()).compile(frame)
    PyGaffTypifier, GaffTypifier, "GaffTypifier"
}

gaff_typifier! {
    /// GAFF 2 bonded-term typifier (``gaff2.dat``) —
    /// ``molpy.ff.typifier.Gaff2Typifier``.
    ///
    /// As :class:`GaffTypifier`, for the atom types
    /// ``AtdTypifier(parameter_set="gaff2")`` stamps. The variant is the class,
    /// never a flag; ``gaff2.dat`` declares atom types ``gaff.dat`` does not.
    ///
    /// Parameters
    /// ----------
    /// missing : {"error", "skip"} or Parmchk or Analogy, default "error"
    ///     As for :class:`GaffTypifier`.
    PyGaff2Typifier, Gaff2Typifier, "Gaff2Typifier"
}
