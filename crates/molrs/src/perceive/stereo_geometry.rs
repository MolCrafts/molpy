//! Row references shared by the embedder and the check of supplied coordinates.

use std::collections::{BTreeMap, HashSet};

use crate::core::stereo::{AlkeneStereo, TetrahedralSite, alkene_sites, tetrahedral_reference};
use crate::core::{Atomistic, MolRsError, keys};
use crate::op::Vec3;
use crate::op::vec3::{cross, dot, normalize, sub};

/// A stated stereochemical configuration in the molecule's current row order.
pub(crate) struct StereoGeometry {
    /// Centre → (reference rows, clockwise). The centre stands for an implicit H or lone pair.
    tetrahedra: BTreeMap<usize, ([usize; 4], bool)>,
    /// [a, b, left, right] with a < b → trans for this explicit path.
    alkenes: BTreeMap<[usize; 4], bool>,
}

/// Relative side of a single four-site path, undefined at a degeneracy.
pub(super) fn trans_path([l, p, q, r]: [Vec3; 4]) -> Option<bool> {
    let axis = sub(q, p);
    let u = normalize(cross(axis, sub(l, p)))?;
    let v = normalize(cross(axis, sub(r, q)))?;
    let cosine = dot(u, v);
    (cosine.abs() > 1e-9).then_some(cosine < 0.)
}

impl StereoGeometry {
    pub(crate) fn from_graph(mol: &Atomistic) -> Result<Self, MolRsError> {
        let rows = mol.atom_table();
        let row = |id| rows.row(id).expect("live stereochemical reference");
        let mut tetrahedra = BTreeMap::new();
        let mut alkenes = BTreeMap::new();
        for (id, atom) in mol.atoms() {
            let clockwise = match atom.get_str(keys::STEREO) {
                Some("CW") => true,
                Some("CCW") => false,
                _ => continue,
            };
            let center = row(id);
            let reference = tetrahedral_reference(mol, id).ok_or_else(|| {
                MolRsError::validation(format!(
                    "invalid tetrahedral reference at atom row {center}"
                ))
            })?;
            let sites = reference.map(|site| match site {
                TetrahedralSite::Atom(atom) => row(atom),
                TetrahedralSite::Hydrogen | TetrahedralSite::LonePair => center,
            });
            tetrahedra.insert(center, (sites, clockwise));
        }
        for bond in AlkeneStereo::capture(mol, &HashSet::new())? {
            let [a, b] = bond.ends;
            let (Some(left), Some(right)) = (alkene_sites(mol, a, b), alkene_sites(mol, b, a))
            else {
                return Err(MolRsError::validation(format!(
                    "invalid double-bond stereo at atom rows {} and {}",
                    row(a),
                    row(b)
                )));
            };
            // A twisted geometry may satisfy the reference path alone. A
            // change of atom order can change which tied carbon is first.
            for l in left {
                for &r in &right {
                    let trans =
                        bond.opposite ^ (l != bond.references[0]) ^ (r != bond.references[1]);
                    let path = if row(a) < row(b) {
                        [a, b, l, r]
                    } else {
                        [b, a, r, l]
                    };
                    alkenes.insert(path.map(row), trans);
                }
            }
        }
        Ok(Self {
            tetrahedra,
            alkenes,
        })
    }

    #[cfg(feature = "conformer")]
    pub(crate) fn tetrahedron(&self, center: usize) -> Option<([usize; 4], bool)> {
        self.tetrahedra.get(&center).copied()
    }

    /// Is this four-site path across a stereospecified bond trans?
    #[cfg(feature = "conformer")]
    pub(crate) fn trans(&self, [i, j, k, l]: [usize; 4]) -> Option<bool> {
        let path = if j < k { [j, k, i, l] } else { [k, j, l, i] };
        self.alkenes.get(&path).copied()
    }

    pub(crate) fn check(&self, position: impl Fn(usize) -> Vec3) -> Result<(), MolRsError> {
        for (&center, &(sites, clockwise)) in &self.tetrahedra {
            let volume = super::stereo::volume(sites.map(&position));
            if !volume.is_finite() || volume.abs() <= 1e-9 || (volume < 0.) != clockwise {
                return Err(MolRsError::validation(format!(
                    "coordinates contradict tetrahedral stereo at atom row {center}"
                )));
            }
        }
        for (&[a, b, left, right], &opposite) in &self.alkenes {
            if trans_path([left, a, b, right].map(&position)) != Some(opposite) {
                return Err(MolRsError::validation(format!(
                    "coordinates contradict double-bond stereo at atom rows {a} and {b}"
                )));
            }
        }
        Ok(())
    }
}

/// Check explicit tetrahedral and double-bond descriptors against Cartesian
/// positions without replacing the graph's labels. Unspecified sites impose
/// no constraint. A stated implicit H or lone pair uses the centre as its volume reference.
/// Each explicit path across a specified double bond must agree with its label.
///
/// # Errors
///
/// Returns a validation error on a missing reference, inconsistent handedness,
/// inverted E/Z configuration, or missing or degenerate coordinates at a
/// constrained site.
pub fn validate_stereo(mol: &Atomistic) -> Result<(), MolRsError> {
    let stereo = StereoGeometry::from_graph(mol)?;
    if stereo.tetrahedra.is_empty() && stereo.alkenes.is_empty() {
        return Ok(());
    }
    let xyz = mol.coords()?;
    stereo.check(|i| [xyz[[i, 0]], xyz[[i, 1]], xyz[[i, 2]]])
}

/// Check one Cartesian array or a batch in the graph's atom-table order.
/// Positions are independent of coordinates stored on the graph. The
/// stereochemical references are resolved once for the whole batch.
///
/// # Errors
///
/// Returns a validation error unless the array is finite, has shape
/// `(atoms, 3)` or `(frames, atoms, 3)` with at least one frame, and agrees
/// with every declared site. Frame numbers in errors are zero-based.
pub fn validate_stereo_positions(
    mol: &Atomistic,
    positions: ndarray::ArrayViewD<'_, f64>,
) -> Result<(), MolRsError> {
    let points = crate::core::position_frames(positions)?;
    if points.dim().1 != mol.n_atoms() {
        return Err(MolRsError::validation(format!(
            "expected {} atom rows per frame",
            mol.n_atoms()
        )));
    }
    let stereo = StereoGeometry::from_graph(mol)?;
    for (i, xyz) in points.outer_iter().enumerate() {
        if !xyz.iter().all(|x| x.is_finite()) {
            return Err(MolRsError::validation(format!(
                "nonfinite coordinates in frame {i}"
            )));
        }
        stereo
            .check(|j| [xyz[[j, 0]], xyz[[j, 1]], xyz[[j, 2]]])
            .map_err(|err| MolRsError::validation(format!("frame {i}: {err}")))?;
    }
    Ok(())
}

#[cfg(all(test, feature = "smiles"))]
mod tests {
    use super::*;
    use crate::io::smiles::SmilesIr;

    #[test]
    fn check_each_frame_of_an_alkene_without_assigning_positions() {
        let g = SmilesIr::parse("F/C=C/F").unwrap().to_atomistic().unwrap();
        let mut pos = ndarray::array![
            [
                [-0.6, 1.1, 0.],
                [0., 0., 0.],
                [1.3, 0., 0.],
                [1.9, -1.1, 0.]
            ],
            [
                [-0.6, 1.1, 0.],
                [0., 0., 0.],
                [1.3, 0., 0.],
                [1.9, -1.1, 0.]
            ]
        ];
        validate_stereo_positions(&g, pos.view().into_dyn()).unwrap();
        pos[[1, 3, 1]] = 1.1;
        let err = validate_stereo_positions(&g, pos.view().into_dyn()).unwrap_err();
        assert!(err.to_string().contains("frame 1"));
        validate_stereo_positions(&g, pos.index_axis(ndarray::Axis(0), 0).into_dyn()).unwrap();
        assert!(validate_stereo(&g).is_err());
    }

    #[test]
    fn alkene_checks_both_substituents_before_and_after_reordering() {
        // The first carbon on each side is the reference among tied elements.
        // Swapping the two right-hand rows changes the label but not the geometry.
        let g = SmilesIr::parse("C/C=C(/C)CC")
            .unwrap()
            .to_atomistic()
            .unwrap();
        let order = crate::core::AtomMap::from_rows(&[0, 1, 2, 4, 3, 5]).unwrap();
        let swapped = order.reorder(&g).unwrap();
        let mut pos = ndarray::array![
            [-0.6, 1.1, 0.],
            [0., 0., 0.],
            [1.3, 0., 0.],
            [1.9, -1.1, 0.],
            [1.9, 1.1, 0.],
            [3.4, 1.1, 0.]
        ];
        for (y, correct) in [(1.1, true), (-0.2, false), (0., false)] {
            pos[[4, 1]] = y;
            let other = pos.select(ndarray::Axis(0), order.rows());
            for (graph, xyz) in [(&g, &pos), (&swapped, &other)] {
                assert_eq!(
                    validate_stereo_positions(graph, xyz.view().into_dyn()).is_ok(),
                    correct
                );
            }
        }
    }

    #[test]
    fn lone_pair_constrains_the_sulfur_instead_of_planar_double_bond_paths() {
        let read = |text| SmilesIr::parse(text).unwrap().to_atomistic().unwrap();
        let mut xyz = ndarray::array![
            [2., 1., 0.],
            [1., 0., 0.],
            [0., 0., 0.],
            [-1., -1., 0.],
            [0., -1., -1.]
        ];
        // Both substituents project to the same side of N=S. The sulfur
        // bears a lone pair and its three bond directions fix a clock.
        for (text, allowed) in [
            ("C/N=[S@](/C)Cl", true),
            ("C/N=[S@@](/C)Cl", false),
            ("C/N=S(/C)Cl", true),
        ] {
            let g = read(text);
            assert!(
                g.bonds()
                    .all(|(_, b)| !matches!(b.props.get_str(keys::STEREO), Some("E" | "Z")))
            );
            let permutation = crate::core::AtomMap::from_rows(&[4, 3, 0, 2, 1]).unwrap();
            let swapped = permutation.reorder(&g).unwrap();
            for (z, expected) in [(-1., allowed), (1., !text.contains('@') || !allowed)] {
                xyz[[4, 2]] = z;
                let other = xyz.select(ndarray::Axis(0), permutation.rows());
                for (mol, positions) in [(&g, &xyz), (&swapped, &other)] {
                    assert_eq!(
                        validate_stereo_positions(mol, positions.view().into_dyn()).is_ok(),
                        expected,
                        "{text}, z={z}"
                    );
                }
            }
        }
    }

    #[test]
    fn pyramidal_assignment_and_mapping_agree_with_winding() {
        let read = |text| SmilesIr::parse(text).unwrap().to_atomistic().unwrap();
        let mut g = read("C[S+](F)Cl");
        let ids = g.atom_ids().collect::<Vec<_>>();
        let points = [[1., 0., 0.], [0., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
        for (&id, point) in ids.iter().zip(points) {
            for (key, value) in keys::COORDS.into_iter().zip(point) {
                g.set_atom(id, key, value).unwrap();
            }
        }
        crate::perceive::assign_stereo(&mut g).unwrap();
        validate_stereo(&g).unwrap();
        assert_eq!(
            g.get_atom(ids[1]).unwrap().get_str(keys::STEREO),
            Some("CW")
        );
        for (text, expected) in [("F[S@@+](C)Cl", 1), ("F[S@+](C)Cl", 0)] {
            let alternate = read(text);
            let mappings =
                |stereo| crate::perceive::perceive_atom_mappings(&g, &alternate, stereo, 2);
            assert_eq!(mappings(false).len(), 1);
            assert_eq!(mappings(true).len(), expected, "{text}");
        }
        g.set_atom(ids[3], keys::Z, 0.).unwrap();
        assert!(validate_stereo(&g).is_err());
    }

    #[test]
    fn implicit_site_uses_the_center_and_keeps_the_declared_clock() {
        let read = |text| SmilesIr::parse(text).unwrap().to_atomistic().unwrap();
        let mut left = read("F[C@H](Cl)Br");
        let mut right = read("F[C@@H](Cl)Br");
        assert!(validate_stereo(&left).is_err());
        let points = [[1., 0., 0.], [0., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
        for g in [&mut left, &mut right] {
            for (id, p) in g.atom_ids().collect::<Vec<_>>().into_iter().zip(points) {
                for (key, value) in keys::COORDS.into_iter().zip(p) {
                    g.set_atom(id, key, value).unwrap();
                }
            }
        }
        assert_ne!(
            validate_stereo(&left).is_ok(),
            validate_stereo(&right).is_ok()
        );
        for g in [&mut left, &mut right] {
            let last = g.atom_ids().last().unwrap();
            g.set_atom(last, keys::Z, 0.).unwrap();
            assert!(validate_stereo(g).is_err());
        }
        assert!(validate_stereo(&read("FC(Cl)Br")).is_ok());
    }
}
