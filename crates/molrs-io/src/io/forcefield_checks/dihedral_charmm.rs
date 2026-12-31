//! `dihedral_style charmm` as read from LAMMPS input.

use crate::ff::potential::fixtures::OneShot;
use molrs::core::Frame;
use molrs::op::F;

fn quad(phi: F) -> Vec<F> {
    let (s, c) = phi.sin_cos();
    vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, c, s]
}

/// A LAMMPS-read `dihedral_style charmm` field and a frame with its one
/// dihedral at φ = 60°.
fn lammps_charmm(w: &str) -> (crate::ff::forcefield::ForceField, Frame) {
    use crate::io::reader::ForceFieldReader;
    use molrs::core::Block;
    use molrs::op::Idx;
    use ndarray::Array1;
    let text = format!(
        "special_bonds charmm\ndihedral_style charmm\ndihedral_coeff a-b-c-d 0.2 3 180 {w}\n"
    );
    let ff = crate::io::lammps::forcefield_reader::LammpsForcefieldReader::new()
        .read(text.as_bytes())
        .unwrap();
    let mut dihedrals = Block::new();
    for (key, atom) in [("atomi", 0), ("atomj", 1), ("atomk", 2), ("atoml", 3)] {
        dihedrals
            .insert(key, Array1::from_vec(vec![atom as Idx]).into_dyn(), None)
            .unwrap();
    }
    dihedrals
        .insert(
            "type",
            Array1::from_vec(vec!["a-b-c-d".to_owned()]).into_dyn(),
            None,
        )
        .unwrap();
    let mut frame = Frame::new();
    frame.insert("dihedrals", dihedrals);
    (ff, frame)
}

/// A non-zero `w` prices its pair with `lj/charmm`'s `epsilon14` /
/// `sigma14`; a field without that pair style is refused, as LAMMPS
/// refuses it ("Dihedral charmm is incompatible with Pair style"), and so
/// is a `w` outside `[0, 1]`.
#[test]
fn a_nonzero_weight_needs_lj_charmm_and_a_weight_in_range() {
    let (ff, frame) = lammps_charmm("1.0");
    let err = crate::ff::compile::PotentialCompiler::new(&ff)
        .compile(&frame)
        .unwrap_err();
    assert!(err.to_string().contains("lj/charmm"), "{err}");
    let (ff, frame) = lammps_charmm("1.5");
    let err = crate::ff::compile::PotentialCompiler::new(&ff)
        .compile(&frame)
        .unwrap_err();
    assert!(
        err.to_string().contains("a-b-c-d") && err.to_string().contains("[0, 1]"),
        "{err}"
    );
}

/// `w = 0` is the AMBER use of the style and prices LAMMPS's
/// `K[1 + cos(nφ − d)]`, `d` in degrees.
#[test]
fn a_zero_weight_compiles_to_the_lammps_energy() {
    let (ff, frame) = lammps_charmm("0.0");
    let pots = crate::ff::compile::PotentialCompiler::new(&ff)
        .compile(&frame)
        .unwrap();
    let phi = 60.0_f64.to_radians();
    let want = 0.2 * (1.0 + (3.0 * phi - std::f64::consts::PI).cos());
    let got = pots.energy_at(&quad(phi));
    assert!((got - want).abs() < 1e-12, "{got} vs {want}");
}
