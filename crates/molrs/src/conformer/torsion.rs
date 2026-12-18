//! Rigid torsion edits about a bridge in an explicit molecular graph.

use crate::core::{Atomistic, MolRsError};
use crate::op::vec3::{cross, dihedral, normalize, sub};
use crate::op::{F, Fnx3, Vec3};
use crate::op::{Rigid, axis_angle, transform_point};

fn point(coords: &Fnx3, i: usize) -> Vec3 {
    [coords[[i, 0]], coords[[i, 1]], coords[[i, 2]]]
}

fn rotate(
    mol: &mut Atomistic,
    mut x: Fnx3,
    j: usize,
    k: usize,
    angle: F,
) -> Result<(), MolRsError> {
    if !angle.is_finite() || !x.iter().all(|v| v.is_finite()) {
        return Err(MolRsError::validation("non-finite rotation or coordinates"));
    }
    let mut top = mol.topology();
    let index = top
        .bonds()
        .iter()
        .position(|&p| p == [j, k] || p == [k, j])
        .ok_or_else(|| MolRsError::validation("rotation axis is not a bond"))?;
    top.del_bond(index);
    let d = top.distances(k);
    if d[j] >= 0 {
        return Err(MolRsError::validation("cannot rotate a ring bond"));
    }
    let origin = point(&x, k);
    let axis = sub(origin, point(&x, j));
    let transform = Rigid {
        rotation: axis_angle(axis, angle)
            .ok_or_else(|| MolRsError::validation("degenerate rotation axis"))?,
        translation: origin,
    };
    for (i, &distance) in d.iter().enumerate() {
        if distance > 0 {
            let xyz = transform_point(&transform, sub(point(&x, i), origin));
            for axis in 0..3 {
                x[[i, axis]] = xyz[axis];
            }
        }
    }
    if !x.iter().all(|v| v.is_finite()) {
        return Err(MolRsError::validation("rotation overflows coordinates"));
    }
    mol.set_coords(x.view())
}

/// Rotate the entire k side of bond j–k by a signed angle in radians
/// about j → k, in place. The axis atoms and unrelated components are fixed.
/// Atom indices are zero-based rows of the current atom table.
///
/// # Errors
///
/// Rejects missing or non-finite coordinates, an invalid angle, or a
/// missing, cyclic or zero-length axis. No coordinates are changed on error.
pub fn rotate_bond(mol: &mut Atomistic, j: usize, k: usize, angle: F) -> Result<(), MolRsError> {
    let x = mol.coords()?;
    rotate(mol, x, j, k, angle)
}

/// Set the signed IUPAC dihedral angle of four successive atom rows
/// (radians), rotating the component on the third atom's side rigidly.
///
/// # Errors
///
/// Returns the errors of `rotate_bond`. All four atoms must be distinct
/// and consecutively bonded. Both planes must have a defined normal.
pub fn set_dihedral(mol: &mut Atomistic, rows: [usize; 4], angle: F) -> Result<(), MolRsError> {
    let mut unique = rows;
    unique.sort_unstable();
    let top = mol.topology();
    if unique[3] >= top.n_atoms()
        || unique.windows(2).any(|p| p[0] == p[1])
        || rows.windows(2).any(|p| !top.are_bonded(p[0], p[1]))
    {
        return Err(MolRsError::validation(
            "dihedral needs four distinct consecutively bonded atoms",
        ));
    }
    let x = mol.coords()?;
    let [a, b, c, d] = rows.map(|i| point(&x, i));
    let axis = sub(c, b);
    if normalize(cross(sub(b, a), axis)).is_none() || normalize(cross(axis, sub(d, c))).is_none() {
        return Err(MolRsError::validation("undefined dihedral plane"));
    }
    rotate(mol, x, rows[1], rows[2], angle - dihedral(a, b, c, d))
}

#[cfg(all(test, feature = "smiles"))]
mod tests {
    use super::*;
    use crate::io::smiles::SmilesIr;
    use ndarray::array;
    use std::f64::consts::FRAC_PI_2;
    fn molecule() -> Atomistic {
        let mut m = SmilesIr::parse("CCC(C)F.O")
            .unwrap()
            .to_atomistic()
            .unwrap();
        m.set_coords(
            array![
                [0., 1., 0.],
                [0., 0., 0.],
                [1., 0., 0.],
                [1., 1., 0.],
                [1., 0., 1.],
                [4., 4., 4.]
            ]
            .view(),
        )
        .unwrap();
        m
    }

    #[test]
    fn targets_both_signs_and_preserves_the_entire_branch() {
        let mut mol = molecule();
        for sign in [1., -1.] {
            set_dihedral(&mut mol, [0, 1, 2, 3], sign * FRAC_PI_2).unwrap();
            let coords = mol.coords().unwrap();
            assert!((coords[[3, 2]] - sign).abs() < 1e-12);
            assert!((coords[[4, 1]] + sign).abs() < 1e-12);
            assert_eq!(point(&coords, 0), [0., 1., 0.]);
            assert_eq!(point(&coords, 5), [4., 4., 4.]);
        }
    }

    #[test]
    fn invalid_edits_leave_the_input_unchanged() {
        let mut mol = molecule();
        let before = mol.coords().unwrap();
        for rows in [[0, 1, 2, 1], [0, 1, 2, 5], [0, 1, 2, 9]] {
            assert!(set_dihedral(&mut mol, rows, 0.).is_err());
        }
        assert!(rotate_bond(&mut mol, 1, 2, F::NAN).is_err());
        let ids: Vec<_> = mol.atom_ids().collect();
        mol.add_bond(ids[0], ids[3], crate::core::Props::new())
            .unwrap();
        assert!(set_dihedral(&mut mol, [0, 1, 2, 3], 1.).is_err());
        assert_eq!(mol.coords().unwrap(), before);
    }
}
