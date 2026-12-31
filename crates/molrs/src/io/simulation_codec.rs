//! What the simulation codecs share: how a frame's box reads to an engine,
//! the refusal they raise, and the exact conversions between force norms.
//!
//! The codecs themselves are the engines' modules'
//! ([`LammpsInputWriter`](crate::io::lammps::LammpsInputWriter),
//! [`GromacsMdpWriter`](crate::io::gromacs::GromacsMdpWriter),
//! [`OpenmmScriptWriter`](crate::io::openmm_script::OpenmmScriptWriter)).

use crate::core::Frame;
use crate::ff::forcefield::ForceField;
use crate::ff::ir::IrError;
use crate::io::writer::ForceFieldWriteError;
use crate::op::F;
use crate::simulation::ForceTolerance;

/// How the frame's box reads to an engine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Periodicity {
    /// Periodic on all three axes.
    Periodic,
    /// No box, or a box periodic on no axis: a system in vacuum.
    Free,
}

/// The frame's [`Periodicity`]; a box periodic on some axes and not others is
/// refused by `engine`, which states either all or none.
pub(crate) fn periodicity(
    frame: &Frame,
    engine: &str,
) -> Result<Periodicity, ForceFieldWriteError> {
    let Some(simbox) = &frame.simbox else {
        return Ok(Periodicity::Free);
    };
    match simbox.pbc() {
        [true, true, true] => Ok(Periodicity::Periodic),
        [false, false, false] => Ok(Periodicity::Free),
        pbc => Err(refuse(
            engine,
            "box",
            "partially periodic",
            format!(
                "the frame's box is periodic on axes {pbc:?} only; the simulation codecs \
                 write a system periodic on all three axes or on none"
            ),
        )),
    }
}

/// The number of atoms in `frame`'s `atoms` block; a frame without any is
/// refused, since there is nothing to simulate.
pub(crate) fn n_atoms(frame: &Frame) -> Result<usize, ForceFieldWriteError> {
    match frame.get("atoms").and_then(|b| b.n_rows()) {
        Some(n) if n > 0 => Ok(n),
        _ => Err("the frame has no atoms to simulate".into()),
    }
}

/// The refusal of `category` `name` by `engine`, for `reason`: a typed
/// [`IrError::NoEngineForm`], so a caller learns what was refused by field,
/// not by parsing the message.
pub(crate) fn refuse(
    engine: &str,
    category: &str,
    name: &str,
    reason: impl Into<String>,
) -> ForceFieldWriteError {
    IrError::NoEngineForm {
        engine: engine.to_owned(),
        category: category.to_owned(),
        style: name.to_owned(),
        reason: reason.into(),
    }
    .into()
}

/// The tolerance as the 2-norm of the `3N` force vector: exact from `Norm`
/// and `Rms` (`|F| = rms·√(3N)`), `None` from `MaxAtom`, whose largest
/// per-atom force bounds neither.
pub(crate) fn as_norm(tolerance: ForceTolerance, n_atoms: usize) -> Option<F> {
    match tolerance {
        ForceTolerance::Norm(v) => Some(v),
        ForceTolerance::Rms(v) => Some(v * dof(n_atoms).sqrt()),
        ForceTolerance::MaxAtom(_) => None,
    }
}

/// The `3N` force components of `n_atoms` atoms.
fn dof(n_atoms: usize) -> F {
    3.0 * n_atoms as F
}

/// Refuse a pair style that switches its potential off between `inner` and
/// its `cutoff` (`lj/charmm`, `coul/charmm`): that is CHARMM's switching
/// function, and GROMACS's and OpenMM's switch is another polynomial
/// (`1 − 10x³ + 15x⁴ − 6x⁵`), so writing one for the other changes the force.
pub(crate) fn refuse_switched_pairs(
    ff: &ForceField,
    engine: &str,
) -> Result<(), ForceFieldWriteError> {
    for style in ff.get_styles("pair") {
        let num = |key| style.params().get(key).and_then(|v| v.as_num());
        if let Some(inner) = num("inner")
            && num("cutoff").is_none_or(|cutoff| inner < cutoff)
        {
            return Err(refuse(
                engine,
                "pair",
                style.name(),
                format!(
                    "the style switches its potential off from inner = {inner} with CHARMM's \
                     switching function, and {engine}'s switch is another polynomial"
                ),
            ));
        }
    }
    Ok(())
}

/// The frame, force field and stages the simulation codecs' tests share.
#[cfg(test)]
pub(crate) mod fixtures {
    use ndarray::Array1;

    use crate::core::{Block, Cell, Frame, SimBox};
    use crate::ff::forcefield::ForceField;
    use crate::ff::ir::Params;
    use crate::io::writer::ForceFieldWriteError;
    use crate::op::{F, Idx};

    /// One water molecule (O, H, H; charges −0.8, +0.4, +0.4; molecule 1),
    /// in a 30 Å periodic cube when `periodic`, without a box otherwise.
    pub(crate) fn water(periodic: bool) -> Frame {
        water_with_charges(periodic, [-0.8, 0.4, 0.4])
    }

    /// [`water`] with the given charges.
    pub(crate) fn water_with_charges(periodic: bool, charges: [F; 3]) -> Frame {
        let mut atoms = Block::new();
        let columns: [(&str, Vec<F>); 4] = [
            ("x", vec![0.0, 0.9572, -0.2400]),
            ("y", vec![0.0, 0.0, 0.9266]),
            ("z", vec![0.0, 0.0, 0.0]),
            ("charge", charges.to_vec()),
        ];
        for (key, values) in columns {
            atoms
                .insert(key, Array1::from_vec(values).into_dyn(), None)
                .unwrap();
        }
        atoms
            .insert(
                "type",
                Array1::from_vec(vec!["OW".to_owned(), "HW".into(), "HW".into()]).into_dyn(),
                None,
            )
            .unwrap();
        atoms
            .insert(
                "mol_id",
                Array1::from_vec(vec![1 as Idx, 1, 1]).into_dyn(),
                None,
            )
            .unwrap();
        let mut frame = Frame::new();
        frame.insert("atoms", atoms);
        if periodic {
            frame.simbox =
                Some(SimBox::new(Cell::Lengths([30.0; 3]), [0.0; 3], [true; 3]).unwrap());
        }
        frame
    }

    /// A force field in `real` units: `lj/cut` and, when given, the Coulomb
    /// style `coulomb`, each with a `cutoff` of `cutoff` Å.
    pub(crate) fn forcefield(coulomb: Option<&str>, cutoff: F) -> ForceField {
        let mut ff = ForceField::new("water");
        ff.set_units("real");
        ff.def_style("pair", "lj/cut", Params::from_iter([("cutoff", cutoff)]))
            .unwrap();
        if let Some(style) = coulomb {
            ff.def_style("pair", style, Params::from_iter([("cutoff", cutoff)]))
                .unwrap();
        }
        ff
    }

    /// What a writer wrote into a buffer, as text.
    pub(crate) fn text(
        write: impl FnOnce(&mut Vec<u8>) -> Result<(), ForceFieldWriteError>,
    ) -> String {
        let mut out = Vec::new();
        write(&mut out).unwrap_or_else(|e| panic!("the writer refused: {e}"));
        String::from_utf8(out).unwrap()
    }

    /// The refusal a writer raised, asserting it wrote nothing: `(engine,
    /// category, style, reason)`.
    pub(crate) fn refusal(
        write: impl FnOnce(&mut Vec<u8>) -> Result<(), ForceFieldWriteError>,
    ) -> (String, String, String, String) {
        let mut out = Vec::new();
        let err = write(&mut out).expect_err("the writer should refuse");
        assert!(out.is_empty(), "a refusal wrote {} bytes", out.len());
        match err.ir() {
            Some(crate::ff::ir::IrError::NoEngineForm {
                engine,
                category,
                style,
                reason,
            }) => (
                engine.clone(),
                category.clone(),
                style.clone(),
                reason.clone(),
            ),
            _ => panic!("expected a NoEngineForm refusal, got {err:?}"),
        }
    }

    /// The message of an error that is not a refusal, asserting the writer
    /// wrote nothing.
    pub(crate) fn error(
        write: impl FnOnce(&mut Vec<u8>) -> Result<(), ForceFieldWriteError>,
    ) -> String {
        let mut out = Vec::new();
        let err = write(&mut out).expect_err("the writer should fail");
        assert!(out.is_empty(), "a failed write wrote {} bytes", out.len());
        err.to_string()
    }
}
