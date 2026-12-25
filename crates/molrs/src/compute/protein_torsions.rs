//! Protein torsions resolved from ordered topology rows.
use crate::compute::image::DiagonalImage;
use crate::compute::named_enum::named_enum;
use crate::compute::{Compute, ComputeError};
use crate::core::{MolRsError, SimBox, position_frames};
use crate::op::F;
use crate::op::vec3::{add, cross, dihedral, normalize, sub};
use ndarray::{Array2, ArrayView3};

named_enum! {
    /// Backbone, side-chain or paired side-chain measurement.
    pub enum ProteinTorsion {
        /// Previous C, N, CA, C.
        Phi => "phi",
        /// N, CA, C, next N.
        Psi => "psi",
        /// CA, C, next N, next CA.
        Omega => "omega",
        /// First side-chain angle.
        Chi1 => "chi1",
        /// Second side-chain angle.
        Chi2 => "chi2",
        /// Third side-chain angle.
        Chi3 => "chi3",
        /// Fourth side-chain angle.
        Chi4 => "chi4",
        /// Fifth side-chain angle.
        Chi5 => "chi5",
        /// Adjacent chi1 and chi2 columns for each selected protein residue.
        Janin => "janin",
    }
}

/// Resolve one torsion family independently of bonds and author residue numbers.
///
/// ```
/// use molrs::compute::{ProteinTorsions, ProteinTorsion};
/// let phi = ProteinTorsions::new(ProteinTorsion::Phi);
/// ```
#[derive(Clone, Copy, Debug)]
pub struct ProteinTorsions {
    family: ProteinTorsion,
}

/// Ordered topology and trajectory for [`ProteinTorsions`].
#[derive(Clone, Copy)]
pub struct ProteinTorsionsInput<'a> {
    /// Exact names in coordinate order.
    pub atom_names: &'a [String],
    /// Global residue row per atom, in nondecreasing order.
    pub atom_residues: &'a [usize],
    /// Residue name per global residue row.
    pub residue_names: &'a [String],
    /// Chain ordinal per residue, in nondecreasing order.
    pub residue_chains: &'a [usize],
    /// Frames × atoms × 3.
    pub positions: ArrayView3<'a, F>,
    /// One space per frame, or free space when omitted.
    pub boxes: Option<&'a [SimBox]>,
}

/// One quartet and one owning residue per angle column.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct ProteinTorsionsResult {
    /// Zero-based atom rows, shape (torsions, 4).
    pub quartets: Array2<usize>,
    /// Global residue rows, repeated for Janin pairs.
    pub residues: Vec<usize>,
    /// Frames × torsions in signed radians.
    pub angles: Array2<F>,
}

impl ProteinTorsions {
    /// Choose the family independently of the topology.
    pub fn new(family: ProteinTorsion) -> Self {
        Self { family }
    }
}

// MDAnalysis ProteinSelection.prot_res includes terminal and force-field variants.
const PROTEIN: &[&str] = &[
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HSD", "HSE", "HSP", "ILE", "LEU",
    "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL", "ALAD", "HIS", "MSE", "ARGN",
    "ASPH", "CYS2", "CYSH", "QLN", "PGLU", "GLUH", "HIS1", "HISD", "HISE", "HISH", "LYSH", "ASN1",
    "CYS1", "HISA", "HISB", "HIS2", "HID", "HIE", "HIP", "ORN", "DAB", "LYN", "HYP", "CYM", "CYX",
    "ASH", "GLH", "ACE", "NME", "NALA", "NGLY", "NSER", "NTHR", "NLEU", "NILE", "NVAL", "NASN",
    "NGLN", "NARG", "NHID", "NHIE", "NHIP", "NTRP", "NPHE", "NTYR", "NGLU", "NASP", "NLYS", "NPRO",
    "NCYS", "NCYX", "NMET", "CALA", "CGLY", "CSER", "CTHR", "CLEU", "CILE", "CVAL", "CASF", "CASN",
    "CGLN", "CARG", "CHID", "CHIE", "CHIP", "CTRP", "CPHE", "CTYR", "CGLU", "CASP", "CLYS", "CPRO",
    "CCYS", "CCYX", "CMET", "CME", "ASF",
];

struct Selection {
    paths: Vec<[usize; 4]>,
    residues: Vec<usize>,
}

impl ProteinTorsions {
    fn resolve(&self, input: ProteinTorsionsInput<'_>) -> Result<Selection, ComputeError> {
        use ProteinTorsion::*;
        let ProteinTorsionsInput {
            atom_names,
            atom_residues,
            residue_names,
            residue_chains,
            positions,
            boxes,
        } = input;
        let (frames, atoms, _) = positions.dim();
        let n = residue_names.len();
        for (what, expected, got) in [
            ("atom_names", atoms, atom_names.len()),
            ("atom_residues", atoms, atom_residues.len()),
            ("residue_chains", n, residue_chains.len()),
            ("boxes", frames, boxes.map_or(frames, <[SimBox]>::len)),
        ] {
            if expected != got {
                return Err(ComputeError::DimensionMismatch {
                    what,
                    expected,
                    got,
                });
            }
        }
        if !atom_residues.is_sorted()
            || !residue_chains.is_sorted()
            || atom_residues.last().is_some_and(|&r| r >= n)
        {
            return Err(ComputeError::BadShape {
                expected: "ordered atom and residue rows".into(),
                got: "unordered or out-of-range topology".into(),
            });
        }

        let mut paths = Vec::with_capacity(n);
        let mut residues = Vec::with_capacity(n);
        let mut first = 0;
        // Only backbone neighbours cross residue boundaries. Cache their last
        // matching atom just as for duplicate names within a residue.
        let backbone = if matches!(self.family, Phi | Psi | Omega) {
            let mut backbone = vec![[None; 3]; n];
            for (i, (&r, name)) in atom_residues.iter().zip(atom_names).enumerate() {
                let slot = match name.as_str() {
                    "N" => 0,
                    "CA" => 1,
                    "C" => 2,
                    _ => continue,
                };
                backbone[r][slot] = Some(i);
            }
            Some(backbone)
        } else {
            None
        };
        for (r, name) in residue_names.iter().enumerate() {
            let mut emit = |q: [Option<usize>; 4]| {
                if let [Some(a), Some(b), Some(c), Some(d)] = q {
                    paths.push([a, b, c, d]);
                    residues.push(r);
                }
            };
            if let Some(backbone) = &backbone {
                let [nitrogen, ca, c] = backbone[r];
                if self.family == Phi {
                    if r > 0 && residue_chains[r - 1] == residue_chains[r] {
                        emit([backbone[r - 1][2], nitrogen, ca, c]);
                    }
                } else if r + 1 < n && residue_chains[r + 1] == residue_chains[r] {
                    let [next_n, next_ca, _] = backbone[r + 1];
                    if self.family == Psi {
                        emit([nitrogen, ca, c, next_n]);
                    } else {
                        emit([ca, c, next_n, next_ca]);
                    }
                }
                continue;
            }
            let start = first;
            while first < atoms && atom_residues[first] == r {
                first += 1;
            }
            let atoms_in_residue = atom_names.iter().enumerate().take(first).skip(start);
            if self.family == Janin {
                if !PROTEIN.contains(&name.as_str()) {
                    return Err(ComputeError::OutOfRange {
                        field: "Janin protein residue",
                        value: format!("{r} ({name})"),
                    });
                }
                if matches!(name.as_str(), "ALA" | "GLY" | "PRO" | "SER" | "THR" | "VAL")
                    || name.starts_with("CYS")
                {
                    continue;
                }
                let mut groups = [None; 5];
                for (i, atom) in atoms_in_residue {
                    let slot = match atom.as_str() {
                        "N" => 0,
                        "CA" => 1,
                        "CB" => 2,
                        "CG" | "CG1" => 3,
                        "CD" | "CD1" | "OD1" | "ND1" | "SD" => 4,
                        _ => continue,
                    };
                    if groups[slot].replace(i).is_some() {
                        return Err(ComputeError::BadShape {
                            expected: "one atom per Janin group".into(),
                            got: format!("duplicate in residue {r}"),
                        });
                    }
                }
                if groups.contains(&None) {
                    return Err(ComputeError::BadShape {
                        expected: "one atom per Janin group".into(),
                        got: format!("missing atom in residue {r}"),
                    });
                }
                let [a, b, c, d, e] = groups;
                emit([a, b, c, d]);
                emit([b, c, d, e]);
                continue;
            }
            let mut slots = [None; SideAtom::ALL.len()];
            for (i, atom) in atoms_in_residue {
                if let Some(slot) = SideAtom::NAMES.iter().position(|&name| name == atom) {
                    slots[slot] = Some(i);
                }
            }
            for template in self.family.templates() {
                emit(template.map(|slot| slots[slot as usize]));
            }
        }
        Ok(Selection { paths, residues })
    }
}

named_enum! {
    enum SideAtom {
        N => "N", Ca => "CA", Cb => "CB", Cg => "CG", Cg1 => "CG1", Sg => "SG", Og => "OG", Og1 => "OG1",
        Cd => "CD", Cd1 => "CD1", Od1 => "OD1", Nd1 => "ND1", Sd => "SD", Ne => "NE", Ce => "CE",
        Oe1 => "OE1", Cz => "CZ", Nz => "NZ", Nh1 => "NH1",
    }
}

impl ProteinTorsion {
    fn templates(self) -> &'static [[SideAtom; 4]] {
        use SideAtom::*;
        match self {
            Self::Chi1 => &[
                [N, Ca, Cb, Cg],
                [N, Ca, Cb, Cg1],
                [N, Ca, Cb, Sg],
                [N, Ca, Cb, Og],
                [N, Ca, Cb, Og1],
            ],
            Self::Chi2 => &[
                [Ca, Cb, Cg, Cd],
                [Ca, Cb, Cg, Cd1],
                [Ca, Cb, Cg1, Cd1],
                [Ca, Cb, Cg, Od1],
                [Ca, Cb, Cg, Nd1],
                [Ca, Cb, Cg, Sd],
            ],
            Self::Chi3 => &[
                [Cb, Cg, Cd, Ne],
                [Cb, Cg, Cd, Ce],
                [Cb, Cg, Cd, Oe1],
                [Cb, Cg, Sd, Ce],
            ],
            Self::Chi4 => &[[Cg, Cd, Ne, Cz], [Cg, Cd, Ce, Nz]],
            Self::Chi5 => &[[Cd, Ne, Cz, Nh1]],
            _ => unreachable!("only independent side chains have templates"),
        }
    }
}

impl Compute for ProteinTorsions {
    type Input<'a> = ProteinTorsionsInput<'a>;
    type Output = ProteinTorsionsResult;
    fn compute(&self, input: Self::Input<'_>) -> Result<Self::Output, ComputeError> {
        let Selection { paths, residues } = self.resolve(input)?;
        let positions = input.positions;
        let frames = positions.dim().0;
        let boxes = input.boxes;
        let error = |got| ComputeError::BadShape {
            expected: "defined protein dihedrals".into(),
            got,
        };
        let invalid = |message: String| error(MolRsError::validation(message).to_string());
        let positions = position_frames(positions.into_dyn()).map_err(|e| error(e.to_string()))?;
        let mut angles = Array2::zeros((frames, paths.len()));
        for (i, (frame, mut row)) in positions.outer_iter().zip(angles.rows_mut()).enumerate() {
            let cell = boxes.map(|b| &b[i]).filter(|b| !b.is_free());
            let image = cell.and_then(DiagonalImage::new);
            if let Some(cell) = cell.filter(|_| image.is_none()) {
                let values = cell
                    .dihedral_angles(frame.into_dyn(), &paths)
                    .map_err(|e| {
                        let message = e.to_string();
                        let detail = message.trim_end_matches(" in frame 0");
                        error(format!("{detail} in frame {i}"))
                    })?;
                row.assign(&values);
                continue;
            }
            if !frame.iter().all(|v| v.is_finite()) {
                return Err(invalid(format!("nonfinite positions in frame {i}")));
            }
            // Resolution guarantees distinct in-range rows. Use the same arm and
            // plane checks as SimBox::dihedral_angles, without a lattice search.
            let arm = |a, b| {
                let dr = sub(a, b);
                normalize(image.as_ref().map_or(dr, |m| m.apply(dr)))
            };
            let angle = |[a, b, c, d]: [[F; 3]; 4]| {
                let u = arm(a, b)?;
                let v = arm(c, b)?;
                let w = arm(d, c)?;
                normalize(cross(u, v))?;
                normalize(cross(v, w))?;
                Some(dihedral(u, [0.; 3], v, add(v, w)))
            };
            for (j, path) in paths.iter().enumerate() {
                let points = path.map(|k| [frame[[k, 0]], frame[[k, 1]], frame[[k, 2]]]);
                row[j] = angle(points)
                    .filter(|v| v.is_finite())
                    .ok_or_else(|| invalid(format!("undefined dihedral {j} in frame {i}")))?;
            }
        }
        let quartets = Array2::from_shape_vec((paths.len(), 4), paths.into_flattened())
            .expect("four atoms per quartet");
        Ok(ProteinTorsionsResult {
            quartets,
            residues,
            angles,
        })
    }
}

crate::compute::spec::compute_spec! {
    ProteinTorsions as "ProteinTorsions";
    params |s| { family: Choice(ProteinTorsion::NAMES); }
    inputs {
        atom_names: Strings;
        atom_residues: Indices;
        residue_names: Strings;
        residue_chains: Indices;
        positions: Trajectory;
        boxes: Boxes, optional;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::Cell;
    use ProteinTorsion::*;
    use ndarray::{Array3, array};
    use std::f64::consts::{FRAC_PI_2, PI};

    #[test]
    fn backbone_stops_at_chain_boundaries_and_missing_atoms() {
        let names = "C N CA C N CA C N"
            .split_whitespace()
            .map(String::from)
            .collect::<Vec<_>>();
        let x = Array3::from_shape_fn((1, 8, 3), |(_, i, k)| (i as F).powi(k as i32 + 1));
        let input = ProteinTorsionsInput {
            atom_names: &names,
            atom_residues: &[0, 1, 1, 1, 2, 2, 2, 3],
            residue_names: &std::array::from_fn::<_, 4, _>(|_| "ALA".into()),
            residue_chains: &[0, 0, 1, 1],
            positions: x.view(),
            boxes: None,
        };
        let phi = ProteinTorsions::new(Phi).compute(input).unwrap();
        assert_eq!(phi.quartets, array![[0, 1, 2, 3]]);
        assert_eq!(phi.residues, [1]);
        let psi = ProteinTorsions::new(Psi).compute(input).unwrap();
        assert_eq!(psi.quartets, array![[4, 5, 6, 7]]);
        assert_eq!(psi.residues, [2]);
        let omega = ProteinTorsions::new(Omega).compute(input).unwrap();
        assert_eq!(omega.angles.dim(), (1, 0));
        assert_eq!(omega.quartets.dim(), (0, 4));
        let joined = ProteinTorsionsInput {
            residue_chains: &[0; 4],
            ..input
        };
        assert_eq!(
            ProteinTorsions::new(Omega)
                .compute(joined)
                .unwrap()
                .quartets,
            array![[2, 3, 4, 5]]
        );
        assert!(
            ProteinTorsions::new(Phi)
                .compute(ProteinTorsionsInput {
                    residue_chains: &[0, 1, 0, 0],
                    ..input
                })
                .is_err()
        );
    }

    #[test]
    fn independent_side_chain_templates_and_duplicate_names() {
        let names = "N CA CB CG CG1 SG OG OG1 CD CD1 OD1 ND1 SD NE CE OE1 CZ NZ NH1 N"
            .split_whitespace()
            .map(String::from)
            .collect::<Vec<_>>();
        let x = Array3::from_shape_fn((1, 20, 3), |(_, i, k)| (i as F).powi(k as i32 + 1));
        let input = ProteinTorsionsInput {
            atom_names: &names,
            atom_residues: &[0; 20],
            residue_names: &["PRO".into()],
            residue_chains: &[0],
            positions: x.view(),
            boxes: None,
        };
        let paths = |family| {
            ProteinTorsions::new(family)
                .compute(input)
                .unwrap()
                .quartets
        };
        assert_eq!(
            paths(Chi1),
            array![
                [19, 1, 2, 3],
                [19, 1, 2, 4],
                [19, 1, 2, 5],
                [19, 1, 2, 6],
                [19, 1, 2, 7]
            ]
        );
        assert_eq!(
            paths(Chi2),
            array![
                [1, 2, 3, 8],
                [1, 2, 3, 9],
                [1, 2, 4, 9],
                [1, 2, 3, 10],
                [1, 2, 3, 11],
                [1, 2, 3, 12]
            ]
        );
        assert_eq!(
            paths(Chi3),
            array![[2, 3, 8, 13], [2, 3, 8, 14], [2, 3, 8, 15], [2, 3, 12, 14]]
        );
        assert_eq!(paths(Chi4), array![[3, 8, 13, 16], [3, 8, 14, 17]]);
        assert_eq!(paths(Chi5), array![[8, 13, 16, 18]]);
        assert_eq!(paths(Janin).dim(), (0, 4));
        assert!(
            ProteinTorsions::new(Janin)
                .compute(ProteinTorsionsInput {
                    residue_names: &["ARG".into()],
                    ..input
                })
                .is_err()
        );
    }

    #[test]
    fn signed_angles_with_independent_images() {
        let x = array![
            [[0., 1., 0.], [0., 0., 0.], [1., 0., 0.], [1., 0., -9.]],
            [[2., 11., 0.], [0., 0., 0.], [1., 0., 0.], [1., 0., -1.]],
            [[0., 1., 0.], [0., 0., 0.], [1., 0., 0.], [1., -1., 0.]]
        ];
        let cell = |xy| {
            SimBox::new(
                Cell::LengthsTilts {
                    lengths: [10.; 3],
                    tilts: [xy, 0., 0.],
                },
                [0.; 3],
                [true; 3],
            )
            .unwrap()
        };
        let input = ProteinTorsionsInput {
            atom_names: &["CD".into(), "NE".into(), "CZ".into(), "NH1".into()],
            atom_residues: &[0; 4],
            residue_names: &["ARG".into()],
            residue_chains: &[0],
            positions: x.view(),
            boxes: Some(&[cell(0.), cell(2.), cell(0.)]),
        };
        let a = ProteinTorsions::new(Chi5).compute(input).unwrap().angles;
        assert_eq!(a[[0, 0]], FRAC_PI_2);
        assert_eq!(a[[1, 0]], -FRAC_PI_2);
        assert_eq!(a[[2, 0]].abs(), PI);

        let mut invalid = x.clone();
        invalid[[1, 3, 2]] = 0.; // Last two atoms coincide only in frame 1.
        let error = ProteinTorsions::new(Chi5)
            .compute(ProteinTorsionsInput {
                positions: invalid.view(),
                ..input
            })
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("undefined dihedral 0 in frame 1")
        );
    }

    #[test]
    fn diagonal_images_respect_free_axes_and_half_cell_ties() {
        let x = array![[[0., 9., 0.], [0., 0., 0.], [1., 0., 0.], [1., 0., 5.]]];
        let cell = SimBox::new(Cell::Lengths([10.; 3]), [0.; 3], [false, false, true]).unwrap();
        let input = ProteinTorsionsInput {
            atom_names: &["N".into(), "CA".into(), "CB".into(), "CG".into()],
            atom_residues: &[0; 4],
            residue_names: &["ARG".into()],
            residue_chains: &[0],
            positions: x.view(),
            boxes: Some(&[cell]),
        };
        let chi = ProteinTorsions::new(Chi1);
        // The y arm stays positive and +5 wraps to -5 on the periodic z axis.
        assert_eq!(chi.compute(input).unwrap().angles[[0, 0]], -FRAC_PI_2);
        let free = ProteinTorsionsInput {
            boxes: None,
            ..input
        };
        assert_eq!(chi.compute(free).unwrap().angles[[0, 0]], FRAC_PI_2);
    }
}
