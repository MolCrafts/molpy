//! Residue distances following MDTraj geometry/contact.py compute_contacts.
use crate::compute::{Compute, ComputeError, ParamDefault};
use crate::core::{Block, Frame, Hierarchy, Mic, Points, SimBox, keys};
use crate::op::{
    F,
    vec3::{dot, sub},
};
use ndarray::{Array2, ArrayView3};

crate::compute::named_enum::named_enum! {
    /// Atom selection on each side of a residue pair.
    pub enum ResidueContactScheme {
        /// A unique alpha carbon by name.
        Ca => "ca",
        /// All atoms.
        Closest => "closest",
        /// All atoms except hydrogen.
        ClosestHeavy => "closest-heavy",
        /// Protein side chains, including hydrogen.
        Sidechain => "sidechain",
        /// Protein side chains without hydrogen except on glycine.
        SidechainHeavy => "sidechain-heavy",
    }
}

/// Minimum or soft minimum over every selected inter-residue atom distance.
///
/// ```
/// use molrs::compute::{Compute, ResidueContacts, ResidueContactsInput};
/// use molrs::core::{Block, Frame};
/// use ndarray::array;
/// let mut atoms = Block::new();
/// atoms.insert("res_id", array![1_u64, 2].into_dyn(), None)?;
/// let mut topology = Frame::new();
/// topology.insert("atoms", atoms);
/// let contacts = ResidueContacts::new("closest".parse()?, true, None)?;
/// let result = contacts.compute(ResidueContactsInput {
///     topology: &topology, positions: array![[[0.,0.,0.],[3.,4.,0.]]].view(),
///     residue_pairs: Some(&[[0,1]]), boxes: None, protein: None,
/// })?;
/// assert_eq!(result.distances[[0,0]], 5.);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResidueContacts {
    scheme: ResidueContactScheme,
    ignore_nonprotein: bool,
    soft_min_beta: Option<F>,
}

impl Default for ResidueContacts {
    fn default() -> Self {
        Self {
            scheme: Self::DEFAULT_SCHEME,
            ignore_nonprotein: Self::DEFAULT_IGNORE_NONPROTEIN,
            soft_min_beta: None,
        }
    }
}

/// Topology and trajectory in matching atom order.
#[derive(Clone, Copy)]
pub struct ResidueContactsInput<'a> {
    /// Atom metadata grouped by chain, residue id and insertion code.
    pub topology: &'a Frame,
    /// T × N × 3 coordinates in Å.
    pub positions: ArrayView3<'a, F>,
    /// Ordered zero-based hierarchy indices. Omit for same-chain pairs j ≥ i+3.
    pub residue_pairs: Option<&'a [[usize; 2]]>,
    /// One cell per frame, or no periodic images.
    pub boxes: Option<&'a [SimBox]>,
    /// Protein membership by residue, required only for side-chain schemes.
    pub protein: Option<&'a [bool]>,
}

/// Each distance column corresponds to one row of residue_pairs.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct ResidueContactsResult {
    /// Frames × retained pairs, Å.
    pub distances: Array2<F>,
    /// Retained residue indices in candidate order.
    pub residue_pairs: Array2<usize>,
    /// One flag per candidate, false for missing alpha carbons.
    pub retained: Vec<bool>,
    /// One flag per atom row, independent of the pairs requested.
    pub selected: Vec<bool>,
}

crate::compute::spec::compute_spec! {
    ResidueContacts as "ResidueContacts";
    params |s| {
        scheme: Choice(ResidueContactScheme::NAMES) = ResidueContacts::default().scheme => s.scheme;
        ignore_nonprotein: Bool = ResidueContacts::default().ignore_nonprotein => s.ignore_nonprotein;
        soft_min_beta: Float = ParamDefault::UNSET => s.soft_min_beta;
    }
    inputs {
        topology: Frame;
        positions: Trajectory;
        residue_pairs: IndexPairs, optional;
        boxes: Boxes, optional;
        protein: Mask, optional;
    }
}

fn text_column<'a>(
    atoms: &'a Block,
    key: &'static str,
) -> Result<&'a ndarray::ArrayD<String>, ComputeError> {
    atoms
        .get(key)
        .and_then(|c| c.get::<String>())
        .filter(|a| {
            a.ndim() == 1
                && a.iter().all(|s| !s.is_empty())
                && atoms.validity(key).is_none_or(|v| v.iter().all(|&b| b))
        })
        .ok_or_else(|| ComputeError::BadShape {
            expected: format!("one nonempty {key} per atom"),
            got: "missing or invalid column".into(),
        })
}

impl ResidueContacts {
    /// Default selection of heavy atoms.
    pub const DEFAULT_SCHEME: ResidueContactScheme = ResidueContactScheme::ClosestHeavy;
    /// Require CA names for automatic candidates by default.
    pub const DEFAULT_IGNORE_NONPROTEIN: bool = true;

    /// A positive beta (Å) requests the unnormalised reciprocal soft minimum.
    /// The CA filter applies only to automatic pairs.
    ///
    /// # Errors
    /// Refuses nonpositive or nonfinite beta.
    pub fn new(
        scheme: ResidueContactScheme,
        ignore_nonprotein: bool,
        soft_min_beta: Option<F>,
    ) -> Result<Self, ComputeError> {
        if let Some(beta) = soft_min_beta
            && !(beta.is_finite() && beta > 0.)
        {
            return Err(ComputeError::OutOfRange {
                field: "soft_min_beta",
                value: beta.to_string(),
            });
        }
        Ok(Self {
            scheme,
            ignore_nonprotein,
            soft_min_beta,
        })
    }

    fn reduce(
        &self,
        points: &Points<'_>,
        mic: Option<&Mic>,
        left: &[usize],
        right: &[usize],
        scratch: &mut [F],
    ) -> F {
        let squared = |i, j| {
            let d = sub(points.point(i), points.point(j));
            match mic {
                None => dot(d, d),
                Some(m) => {
                    let image = m.apply(d);
                    dot(image, image)
                }
            }
        };
        if left.len() == 1 && right.len() == 1 {
            return squared(left[0], right[0]).sqrt();
        }
        let mut best = F::INFINITY;
        let Some(beta) = self.soft_min_beta else {
            for &i in left {
                for &j in right {
                    best = best.min(squared(i, j));
                }
            }
            return best.sqrt();
        };
        // Scale each batch by the largest beta/d seen so far. Only a new
        // minimum between batches requires rescaling the previous sum.
        let (mut peak, mut sum) = (0., 0.);
        let mut accumulate = |values: &[F], best: F| {
            let next = beta / best;
            if next.is_infinite() {
                peak = next;
                return;
            }
            if next > peak {
                if sum != 0. {
                    sum *= (peak - next).exp();
                }
                peak = next;
            }
            let (chunks, tail) = values.as_chunks::<4>();
            let mut lanes = [0.; 4];
            for chunk in chunks {
                for k in 0..4 {
                    lanes[k] += (chunk[k] - peak).exp();
                }
            }
            sum += lanes.iter().sum::<F>();
            for &x in tail {
                sum += (x - peak).exp();
            }
        };
        let mut used = 0;
        for &i in left {
            for &j in right {
                if used == scratch.len() {
                    accumulate(scratch, best);
                    used = 0;
                }
                let d = squared(i, j).sqrt();
                if d == 0. {
                    return 0.;
                }
                best = best.min(d);
                scratch[used] = beta / d;
                used += 1;
            }
        }
        accumulate(&scratch[..used], best);
        // If beta/d overflows, the logarithmic correction is negligible.
        if peak.is_infinite() {
            best
        } else {
            beta / (peak + sum.ln())
        }
    }
}

impl Compute for ResidueContacts {
    type Input<'a> = ResidueContactsInput<'a>;
    type Output = ResidueContactsResult;

    fn compute(&self, input: Self::Input<'_>) -> Result<Self::Output, ComputeError> {
        use ResidueContactScheme::*;
        let (t, n, d) = input.positions.dim();
        let hierarchy = Hierarchy::from_frame(input.topology);
        let residues = hierarchy.residues();
        let atoms = input
            .topology
            .get("atoms")
            .ok_or_else(|| ComputeError::BadShape {
                expected: "atoms block".into(),
                got: "missing topology".into(),
            })?;
        if n == 0
            || t == 0
            || d != 3
            || atoms.n_rows() != Some(n)
            || residues.iter().map(|r| r.atoms.len()).sum::<usize>() != n
        {
            return Err(ComputeError::BadShape {
                expected: "nonempty (frames, atoms, 3) with res_id for every atom".into(),
                got: format!("{t} × {n} × {d} with {} residues", residues.len()),
            });
        }
        if let Some(index) = input.positions.iter().position(|x| !x.is_finite()) {
            return Err(ComputeError::NonFinite {
                where_: "positions",
                index,
            });
        }
        if let Some(boxes) = input.boxes
            && boxes.len() != t
        {
            return Err(ComputeError::DimensionMismatch {
                expected: t,
                got: boxes.len(),
                what: "boxes",
            });
        }
        let side = matches!(self.scheme, Sidechain | SidechainHeavy);
        if input.protein.map(<[bool]>::len) != side.then_some(residues.len()) {
            return Err(ComputeError::BadShape {
                expected: "protein mask per residue only for side-chain schemes".into(),
                got: format!("{:?} flags", input.protein.map(<[bool]>::len)),
            });
        }
        let filter = input.residue_pairs.is_none() && self.ignore_nonprotein;
        let names = (filter || side || self.scheme == Ca)
            .then(|| text_column(atoms, keys::NAME))
            .transpose()?;
        let elements = matches!(self.scheme, ClosestHeavy | SidechainHeavy)
            .then(|| text_column(atoms, keys::ELEMENT))
            .transpose()?;
        let res_names = (self.scheme == SidechainHeavy)
            .then(|| text_column(atoms, keys::RES_NAME))
            .transpose()?;
        let mut selected = vec![false; n];
        let mut members = Vec::with_capacity(n);
        let mut offsets = vec![0];
        let mut has_ca = vec![false; residues.len()];
        for (i, r) in residues.iter().enumerate() {
            for &a in &r.atoms {
                if res_names.is_some_and(|v| v[a] != r.name) {
                    return Err(ComputeError::OutOfRange {
                        field: "inconsistent res_name in residue",
                        value: i.to_string(),
                    });
                }
                let name = names.map_or("", |v| v[a].as_str());
                let ca = name.eq_ignore_ascii_case("CA");
                has_ca[i] |= ca;
                let hydrogen = elements.is_some_and(|v| v[a].eq_ignore_ascii_case("H"));
                let sidechain = input.protein.is_some_and(|p| p[i])
                    && !matches!(name, "C" | "CA" | "N" | "O" | "HA" | "H");
                selected[a] = match self.scheme {
                    Ca => ca,
                    Closest => true,
                    ClosestHeavy => !hydrogen,
                    Sidechain => sidechain,
                    SidechainHeavy => sidechain && (!hydrogen || r.name == "GLY"),
                };
                if selected[a] {
                    members.push(a);
                }
            }
            offsets.push(members.len());
        }
        let group = |i: usize| &members[offsets[i]..offsets[i + 1]];
        let mut retained = Vec::new();
        let mut pairs = Vec::new();
        let mut consider = |[i, j]: [usize; 2]| -> Result<(), ComputeError> {
            if i >= residues.len() || j >= residues.len() {
                return Err(ComputeError::OutOfRange {
                    field: "residue_pairs",
                    value: format!("({i}, {j})"),
                });
            }
            let (a, b) = (group(i), group(j));
            if self.scheme == Ca && (a.is_empty() || b.is_empty()) {
                retained.push(false);
                return Ok(());
            }
            if a.is_empty() || b.is_empty() || self.scheme == Ca && (a.len() != 1 || b.len() != 1) {
                return Err(ComputeError::OutOfRange {
                    field: "atom selection",
                    value: format!(
                        "{} pair ({i}, {j}) has {} × {} atoms",
                        self.scheme,
                        a.len(),
                        b.len()
                    ),
                });
            }
            retained.push(true);
            pairs.push([i, j]);
            Ok(())
        };
        if let Some(explicit) = input.residue_pairs {
            for &pair in explicit {
                consider(pair)?;
            }
        } else {
            for (i, r) in residues.iter().enumerate() {
                if filter && !has_ca[i] {
                    continue;
                }
                for j in i + 3..residues.len() {
                    if r.chain == residues[j].chain && (!filter || has_ca[j]) {
                        consider([i, j])?;
                    }
                }
            }
        }
        if retained.is_empty() {
            return Err(ComputeError::OutOfRange {
                field: "residue_pairs",
                value: "no candidate pairs".into(),
            });
        }
        let mut distances = Array2::zeros((t, pairs.len()));
        let mut scratch = [0.; 256];
        for (k, frame) in input.positions.outer_iter().enumerate() {
            let points = Points::Rows(frame);
            let mic = input
                .boxes
                .map(|b| &b[k])
                .filter(|b| !b.is_free())
                .map(SimBox::mic);
            for (out, &[i, j]) in distances.row_mut(k).iter_mut().zip(&pairs) {
                *out = self.reduce(&points, mic.as_ref(), group(i), group(j), &mut scratch);
            }
        }
        let residue_pairs = Array2::from_shape_fn((pairs.len(), 2), |(i, j)| pairs[i][j]);
        Ok(ResidueContactsResult {
            distances,
            residue_pairs,
            retained,
            selected,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::Cell;
    use ndarray::{Array1, array};

    fn topology() -> Frame {
        let mut atoms = Block::new();
        atoms
            .insert(
                "res_id",
                array![7_u64, 7, 7, 8, 8, 9, 10, 10].into_dyn(),
                None,
            )
            .unwrap();
        for (key, values) in [
            ("name", ["CA", "HA2", "HA3", "ca", "CB", "O", "CA", "CA"]),
            ("element", ["C", "H", "H", "C", "C", "O", "C", "C"]),
            (
                "res_name",
                ["GLY", "GLY", "GLY", "ALA", "ALA", "HOH", "VAL", "VAL"],
            ),
        ] {
            atoms
                .insert(
                    key,
                    Array1::from_vec(values.map(String::from).to_vec()).into_dyn(),
                    None,
                )
                .unwrap();
        }
        let mut frame = Frame::new();
        frame.insert("atoms", atoms);
        frame
    }

    #[test]
    fn missing_ca_precedes_ambiguity_and_keeps_pair_identity() {
        let frame = topology();
        let mut positions = ndarray::Array3::zeros((1, 8, 3));
        positions[[0, 3, 0]] = 3.;
        positions[[0, 3, 1]] = 9.;
        let boxes = [SimBox::new(
            Cell::LengthsTilts {
                lengths: [10.; 3],
                tilts: [3., 0., 0.],
            },
            [0.; 3],
            [true; 3],
        )
        .unwrap()];
        let input = ResidueContactsInput {
            topology: &frame,
            positions: positions.view(),
            boxes: Some(&boxes),
            protein: None,
            residue_pairs: Some(&[[1, 0], [2, 3], [0, 1], [1, 0]]),
        };
        let calc = ResidueContacts::new(ResidueContactScheme::Ca, true, Some(200.)).unwrap();
        let out = calc.compute(input).unwrap();
        assert_eq!(out.retained, [true, false, true, true]);
        assert_eq!(out.residue_pairs, array![[1, 0], [0, 1], [1, 0]]);
        assert_eq!(out.distances, array![[1., 1., 1.]]);
        assert!(
            calc.compute(ResidueContactsInput {
                residue_pairs: Some(&[[3, 0]]),
                ..input
            })
            .is_err()
        );
    }

    #[test]
    fn glycine_hydrogens_contribute_to_the_full_soft_sum() {
        let frame = topology();
        let mut positions = ndarray::Array3::zeros((2, 8, 3));
        positions[[0, 1, 0]] = 2.;
        positions[[0, 2, 0]] = -2.;
        let input = ResidueContactsInput {
            topology: &frame,
            positions: positions.view(),
            boxes: None,
            protein: Some(&[true, true, false, true]),
            residue_pairs: Some(&[[0, 1]]),
        };
        let calc =
            ResidueContacts::new(ResidueContactScheme::SidechainHeavy, true, Some(200.)).unwrap();
        let out = calc.compute(input).unwrap();
        assert_eq!(
            out.selected,
            [false, true, true, true, true, false, false, false]
        );
        assert!((out.distances[[0, 0]] - 200. / (100. + 4_f64.ln())).abs() < 1e-14);
        assert_eq!(out.distances[[1, 0]], 0.);
        assert!(
            calc.compute(ResidueContactsInput {
                residue_pairs: Some(&[[0, 2]]),
                ..input
            })
            .is_err()
        );
        assert!(
            calc.compute(ResidueContactsInput {
                protein: None,
                ..input
            })
            .is_err()
        );
    }

    #[test]
    fn hard_minimum_excludes_hydrogen_and_requires_element_metadata() {
        let mut frame = topology();
        let mut positions = ndarray::Array3::zeros((1, 8, 3));
        positions[[0, 3, 0]] = 5.;
        positions[[0, 4, 0]] = 3.;
        positions[[0, 1, 0]] = 3.;
        let compute = |topology: &Frame| {
            ResidueContacts::default().compute(ResidueContactsInput {
                topology,
                positions: positions.view(),
                boxes: None,
                protein: None,
                residue_pairs: Some(&[[0, 1]]),
            })
        };
        assert_eq!(compute(&frame).unwrap().distances[[0, 0]], 3.);
        frame.get_mut("atoms").unwrap().remove("element");
        assert!(compute(&frame).is_err());
    }
}
