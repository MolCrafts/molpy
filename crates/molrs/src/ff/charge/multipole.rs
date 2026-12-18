//! Local axes and symmetry masks for atom-centered multipoles.

use crate::core::{Element, MolRsError, Topology, position_frames};
use crate::op::vec3::{add, cross, dot, norm, scale, sub};
use crate::op::{F, Mat3, Vec3};
use ndarray::{Array3, Array4, ArrayD, ArrayViewD, Axis};
use std::collections::BTreeMap;

/// Construction of the z axis and, when the local symmetry permits, the
/// in-plane x axis. All references are directions from the site itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub enum MultipoleAxis {
    /// No nontrivial direction, for example an isolated atom.
    None = 0,
    /// First direction defines z, the projection of the second defines x.
    Zx = 1,
    /// A single signed z direction.
    Axial = 2,
    /// Bisect two equivalent directions. Their difference defines unsigned x.
    Bisect = 3,
    /// A unique z and an equivalent pair defining unsigned x by difference.
    Pair = 4,
    /// Sum of three equivalent unit directions.
    Three = 5,
    /// Unsigned normal to the plane of three equivalent unit endpoints.
    Normal = 6,
    /// Unsigned difference of two equivalent directions at a linear center.
    Line = 7,
}

impl MultipoleAxis {
    fn arity(self) -> usize {
        match self {
            Self::None => 0,
            Self::Axial => 1,
            Self::Zx | Self::Bisect | Self::Line => 2,
            Self::Pair | Self::Three | Self::Normal => 3,
        }
    }

    fn from_code(code: usize) -> Result<Self, MolRsError> {
        use MultipoleAxis::*;
        match code {
            0 => Ok(None),
            1 => Ok(Zx),
            2 => Ok(Axial),
            3 => Ok(Bisect),
            4 => Ok(Pair),
            5 => Ok(Three),
            6 => Ok(Normal),
            7 => Ok(Line),
            _ => Err(MolRsError::validation("unknown multipole axis kind")),
        }
    }

    fn basis(self, origin: Vec3, positions: [Vec3; 3]) -> Result<(Mat3, [bool; 5]), MolRsError> {
        // A coincident reference has zero direction. Keep the normalized
        // directions continuous below 1e-10 Å, then apply the dimensionless
        // thresholds to their sums, differences and projections.
        let mut unit = [[0.; 3]; 3];
        for i in 0..self.arity() {
            let d = sub(positions[i], origin);
            let r = norm(d);
            if !r.is_finite() {
                return Err(MolRsError::validation("unrepresentable reference length"));
            }
            unit[i] = d.map(|v| v / r.max(1e-10));
        }
        let [a, b, c] = unit;
        let primary = match self {
            Self::None => return Ok(([[0.; 3]; 3], [false; 5])),
            Self::Bisect => add(a, b),
            Self::Line => sub(a, b),
            Self::Three => add(add(a, b), c),
            Self::Normal => cross(sub(a, b), sub(c, b)),
            _ => a,
        };
        let length = norm(primary);
        if length <= 1e-6 {
            return Ok(([[0.; 3]; 3], [false; 5]));
        }
        let z = primary.map(|v| v / length);
        let dipole = !matches!(self, Self::Normal | Self::Line);
        let secondary = match self {
            Self::Zx => b,
            Self::Pair => sub(b, c),
            Self::Bisect => sub(a, b),
            _ => [0.; 3],
        };
        let v = sub(secondary, scale(z, dot(secondary, z)));
        let width = norm(v);
        let transverse = width > 1e-6;
        let x = if transverse {
            v.map(|t| t / width)
        } else {
            [0.; 3]
        };
        let signed = transverse && self == Self::Zx;
        Ok((
            [x, cross(z, x), z],
            [signed, dipole, true, transverse, signed],
        ))
    }
}

struct Sites<'a> {
    top: &'a Topology,
    z: &'a [u8],
    ranks: &'a [usize],
    linear: Option<&'a [bool]>,
    planar: Option<&'a [bool]>,
}

impl Sites<'_> {
    fn linear(&self, i: usize) -> bool {
        self.linear.is_some_and(|flags| flags[i])
    }

    // Stable within each class, preserving the supplied bond order even
    // for the unsigned axes of equivalent sites.
    fn ranked(&self, atoms: impl IntoIterator<Item = usize>) -> Vec<Vec<usize>> {
        let mut groups = BTreeMap::<_, Vec<usize>>::new();
        for i in atoms {
            groups
                .entry((self.z[i], self.ranks[i]))
                .or_default()
                .push(i);
        }
        groups.into_values().rev().collect()
    }

    fn axis(&self, i: usize) -> (MultipoleAxis, [usize; 3]) {
        use MultipoleAxis as A;
        let adjacent = self.top.neighbors(i);
        if adjacent.is_empty() {
            return (A::None, [i; 3]);
        }
        if let &[a] = adjacent.as_slice() {
            if !self.linear(a) {
                let others = self.ranked(self.top.neighbors(a).into_iter().filter(|&j| j != i));
                if let Some(v) = others.iter().find(|v| v.len() == 1) {
                    return (A::Zx, [a, v[0], i]);
                }
                if let Some(&[b, c]) = others.first().map(Vec::as_slice) {
                    return (A::Pair, [a, b, c]);
                }
            }
            return (A::Axial, [a, i, i]);
        }
        let groups = self.ranked(adjacent.iter().copied());
        let mut unique = groups.iter().filter(|v| v.len() == 1).map(|v| v[0]);
        let pair = groups.iter().find(|v| v.len() == 2);
        if let &[a, b] = adjacent.as_slice()
            && self.linear(i)
        {
            return unique
                .next()
                .map_or((A::Line, [a, b, i]), |j| (A::Axial, [j, i, i]));
        }
        if let Some(a) = unique.next() {
            if let Some(b) = unique.next() {
                return (A::Zx, [a, b, i]);
            }
            if let Some(p) = pair {
                return (A::Pair, [a, p[0], p[1]]);
            }
            return (A::Axial, [a, i, i]);
        }
        if let Some(p) = pair {
            return (A::Bisect, [p[0], p[1], i]);
        }
        if let &[a, b, c] = adjacent.as_slice() {
            let mode = if self.planar.is_some_and(|v| v[i]) {
                A::Normal
            } else {
                A::Three
            };
            return (mode, [a, b, c]);
        }
        (A::None, [i; 3])
    }
}

/// A geometry-independent recipe for each site's permanent multipole axes.
/// References are zero-based and kept in topology row order. A recipe can
/// be evaluated on different conformations without repeating graph analysis.
///
/// ```
/// use molrs::core::Topology;
/// use molrs::ff::charge::MultipoleFrames;
/// let mut top = Topology::with_atoms(3);
/// top.add_bonds(&[[0, 1], [0, 2]]);
/// let frames = MultipoleFrames::from_topology(&top, &[8, 1, 1], &[0, 1, 1], None, None)?;
/// let x = ndarray::array![[0., 0., 0.], [1., 0., 1.], [-1., 0., 1.]];
/// let (axes, mask) = frames.basis(x.view().into_dyn())?;
/// assert_eq!(axes[[0, 2, 2]], 1.);
/// assert!(!mask[[0, 0]] && mask[[0, 1]]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Debug)]
pub struct MultipoleFrames {
    sites: Vec<(MultipoleAxis, [usize; 3])>,
}

impl MultipoleFrames {
    /// Read rows [kind, first, second, third] with the numeric codes of
    /// [`MultipoleAxis`]. Unused slots must also be in range.
    ///
    /// # Errors
    ///
    /// Unknown kind, out-of-range reference, a repeated active reference
    /// or an active reference to the site itself.
    pub fn new(recipes: &[[usize; 4]]) -> Result<Self, MolRsError> {
        let mut sites = Vec::with_capacity(recipes.len());
        for (i, &[kind, a, b, c]) in recipes.iter().enumerate() {
            let axis = MultipoleAxis::from_code(kind)?;
            let refs = [a, b, c];
            for (j, &index) in refs.iter().enumerate() {
                if index >= recipes.len()
                    || (j < axis.arity() && (i == index || refs[..j].contains(&index)))
                {
                    return Err(MolRsError::validation(format!(
                        "invalid multipole reference at site {i}"
                    )));
                }
            }
            sites.push((axis, refs));
        }
        Ok(Self { sites })
    }

    /// Choose axes once, prioritizing larger atomic number then larger
    /// symmetry rank. Equal keys form a class. A signed x requires two
    /// distinct singleton classes. A terminal site can borrow references
    /// from its neighbor unless that neighbor is marked linear. Use `planar`
    /// for centers with three equivalent directions and an unsigned normal.
    ///
    /// # Errors
    ///
    /// Invalid element, wrong number of entries, self-bond or site marked
    /// both linear and planar.
    pub fn from_topology(
        topology: &Topology,
        atomic_numbers: &[u8],
        ranks: &[usize],
        linear: Option<&[bool]>,
        planar: Option<&[bool]>,
    ) -> Result<Self, MolRsError> {
        let n = topology.n_atoms();
        if atomic_numbers.len() != n
            || ranks.len() != n
            || linear.is_some_and(|v| v.len() != n)
            || planar.is_some_and(|v| v.len() != n)
        {
            return Err(MolRsError::validation(
                "expected one entry per topology atom",
            ));
        }
        if topology.bonds().iter().any(|[i, j]| i == j) {
            return Err(MolRsError::validation("self bond in multipole topology"));
        }
        let graph = Sites {
            top: topology,
            z: atomic_numbers,
            ranks,
            linear,
            planar,
        };
        let mut sites = Vec::with_capacity(n);
        for (i, &z) in atomic_numbers.iter().enumerate() {
            if Element::by_number(z).is_none() || (graph.linear(i) && planar.is_some_and(|v| v[i]))
            {
                return Err(MolRsError::validation(format!(
                    "invalid element or hybridization flags at site {i}"
                )));
            }
            sites.push(graph.axis(i));
        }
        Ok(Self { sites })
    }

    /// Four integers per site. The last three are atom rows, padded
    /// with the site index for axes selected by [`Self::from_topology`].
    pub fn recipes(&self) -> Vec<[usize; 4]> {
        self.sites
            .iter()
            .map(|&(kind, [a, b, c])| [kind as usize, a, b, c])
            .collect()
    }

    /// Return local axes as **rows** (x, y, z) and five masks, in the order
    /// (x dipole, z dipole, axial quadrupole, biaxial quadrupole, xz).
    /// Input `(N, 3)` gives `(N, 3, 3)` and `(N, 5)`. A leading frame
    /// dimension is preserved. Zero directions and their components are
    /// suppressed when the defining unit-vector combination is at most 1e-6.
    ///
    /// # Errors
    ///
    /// Incorrect shapes, zero frames, non-finite coordinates, or a
    /// reference distance outside the representable range.
    pub fn basis(
        &self,
        points: ArrayViewD<'_, F>,
    ) -> Result<(ArrayD<F>, ArrayD<bool>), MolRsError> {
        let single = points.ndim() == 2;
        let frames = position_frames(points)?;
        let (k, n, _) = frames.dim();
        if self.sites.len() != n || !frames.iter().all(|v| v.is_finite()) {
            return Err(MolRsError::validation(
                "expected finite positions for every multipole site",
            ));
        }
        let mut axes = Array4::zeros((k, n, 3, 3));
        let mut mask = Array3::from_elem((k, n, 5), false);
        for (frame, x) in frames.outer_iter().enumerate() {
            let coord = |i: usize| [x[[i, 0]], x[[i, 1]], x[[i, 2]]];
            for (i, &(kind, refs)) in self.sites.iter().enumerate() {
                let (a, m) = kind.basis(coord(i), refs.map(coord))?;
                for j in 0..3 {
                    for d in 0..3 {
                        axes[[frame, i, j, d]] = a[j][d];
                    }
                }
                for d in 0..5 {
                    mask[[frame, i, d]] = m[d];
                }
            }
        }
        if single {
            Ok((
                axes.index_axis_move(Axis(0), 0).into_dyn(),
                mask.index_axis_move(Axis(0), 0).into_dyn(),
            ))
        } else {
            Ok((axes.into_dyn(), mask.into_dyn()))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    fn star(z: &[u8], ranks: &[usize], linear: bool, planar: bool) -> MultipoleFrames {
        let mut g = Topology::with_atoms(z.len());
        g.add_bonds(&(1..z.len()).map(|j| [0, j]).collect::<Vec<_>>());
        let mut sp = vec![false; z.len()];
        let mut sp2 = sp.clone();
        sp[0] = linear;
        sp2[0] = planar;
        MultipoleFrames::from_topology(&g, z, ranks, Some(&sp), Some(&sp2)).unwrap()
    }

    #[test]
    fn all_eight_rules_respect_element_rank_and_ties() {
        let water = star(&[8, 1, 1], &[0, 1, 1], false, false);
        assert_eq!(water.recipes(), [[3, 1, 2, 0], [1, 0, 2, 1], [1, 0, 1, 2]]);
        let co2 = star(&[6, 8, 8], &[0, 1, 1], true, false);
        assert_eq!(co2.recipes(), [[7, 1, 2, 0], [2, 0, 1, 1], [2, 0, 2, 2]]);
        let linear = star(&[6, 7, 8], &[0, 8, 1], true, false);
        assert_eq!(linear.recipes()[0], [2, 2, 0, 0]);
        let xyz = star(&[6, 1, 8, 8], &[0, 9, 1, 2], false, false);
        assert_eq!(xyz.recipes()[0], [1, 3, 2, 0]);
        let ammonia = star(&[7, 1, 1, 1], &[0, 1, 1, 1], false, false);
        assert_eq!(ammonia.recipes()[0], [5, 1, 2, 3]);
        assert_eq!(ammonia.recipes()[1], [4, 0, 2, 3]);
        let flat = star(&[5, 9, 9, 9], &[0, 1, 1, 1], false, true);
        assert_eq!(flat.recipes()[0], [6, 1, 2, 3]);
        let pair = star(&[7, 1, 1, 6], &[0, 1, 1, 2], false, false);
        assert_eq!(pair.recipes()[0], [4, 3, 1, 2]);
        let methane = star(&[6, 1, 1, 1, 1], &[0, 1, 1, 1, 1], false, false);
        assert_eq!(methane.recipes()[0], [0, 0, 0, 0]);
        assert_eq!(methane.recipes()[4], [2, 0, 4, 4]);
        assert_eq!(star(&[2], &[0], false, false).recipes(), [[0; 4]]);
    }

    #[test]
    fn bisector_frame_flips_only_the_unsigned_axes_under_exchange() {
        let water = star(&[8, 1, 1], &[0, 1, 1], false, false);
        let x = array![
            [[0., 0., 0.], [1., 0., 1.], [-1., 0., 1.]],
            [[2., 1., 1.], [1., 1., 2.], [3., 1., 2.]]
        ];
        let (a, mask) = water.basis(x.view().into_dyn()).unwrap();
        assert_eq!(a.shape(), [2, 3, 3, 3]);
        assert_eq!(mask.shape(), [2, 3, 5]);
        for k in 0..3 {
            for j in 0..3 {
                assert_eq!(a[[0, 0, k, j]], if j == k { 1. } else { 0. });
                assert_eq!(
                    a[[1, 0, k, j]],
                    if k == 2 { 1. } else { -1. } * a[[0, 0, k, j]]
                );
            }
        }
        for (k, v) in [false, true, true, true, false].into_iter().enumerate() {
            assert_eq!(mask[[0, 0, k]], v);
            assert!(mask[[0, 1, k]]);
        }
    }

    #[test]
    fn reject_unusable_frame_definitions_and_nonfinite_geometry() {
        for row in [[8, 0, 0, 0], [2, 1, 0, 0], [1, 0, 0, 0]] {
            assert!(MultipoleFrames::new(&[row]).is_err());
        }
        assert!(MultipoleFrames::new(&[[3, 1, 1, 0], [0, 1, 1, 1]]).is_err());
        let co2 = star(&[6, 8, 8], &[0, 1, 1], true, false);
        assert!(co2.basis(array![[0., 1., 2.]].view().into_dyn()).is_err());
        assert!(
            co2.basis(ndarray::Array2::from_elem((3, 3), F::NAN).view().into_dyn())
                .is_err()
        );
        let x = array![[0., 0., 0.], [0., 0., 1.], [0., 0., -1.]];
        let (axes, mask) = co2.basis(x.view().into_dyn()).unwrap();
        assert_eq!(axes[[0, 2, 2]], 1.);
        assert_eq!(
            mask.into_iter().take(5).collect::<Vec<_>>(),
            [false, false, true, false, false]
        );
    }
}
