//! Pairwise checks against a fixed topology and supplied radii.

use super::{MolRsError, SimBox, Topology, position_frames};
use crate::op::F;
use crate::op::vec3::{norm, sub};
use ndarray::ArrayViewD;

/// User-selected bounds for checking a covalent geometry. A ratio is a
/// distance divided by the sum of the two atoms' radii.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CovalentLimits {
    /// Inclusive bounds on bonded distance ratios.
    pub bond_ratio: [F; 2],
    /// Inclusive lower bound on the ratio for nonbonded pairs.
    pub min_contact_ratio: F,
    /// Optional exclusive bounds in the same units as the coordinates.
    pub bond_length: Option<[F; 2]>,
}

/// Which condition failed for a single pair.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CovalentIssue {
    /// A bond below the ratio bound or at or below the length bound.
    ShortBond,
    /// A bond above the ratio bound or at or above the length bound.
    LongBond,
    /// A nonbonded pair closer than the required ratio.
    ShortContact,
}

/// A failed pair check, with the measurements used for that decision.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CovalentViolation {
    /// Frame row, zero for a single structure.
    pub frame: usize,
    /// Two zero-based atom rows, lower row first.
    pub pair: [usize; 2],
    /// Condition that failed.
    pub kind: CovalentIssue,
    /// Minimum-image pair separation.
    pub distance: F,
    /// Distance divided by the sum of the two supplied radii.
    pub ratio: F,
}

impl CovalentLimits {
    fn validate(self) -> Result<(), MolRsError> {
        let valid = |[lo, hi]: [F; 2]| lo.is_finite() && lo >= 0. && lo < hi && hi.is_finite();
        if !valid(self.bond_ratio)
            || self.bond_length.is_some_and(|range| !valid(range))
            || !self.min_contact_ratio.is_finite()
            || self.min_contact_ratio < 0.
        {
            return Err(MolRsError::validation(
                "expected finite nonnegative covalent limits with strictly increasing bounds",
            ));
        }
        Ok(())
    }

    fn classify(self, bonded: bool, distance: F, ratio: F) -> Option<CovalentIssue> {
        if !bonded {
            return (ratio < self.min_contact_ratio).then_some(CovalentIssue::ShortContact);
        }
        if ratio < self.bond_ratio[0] || self.bond_length.is_some_and(|r| distance <= r[0]) {
            Some(CovalentIssue::ShortBond)
        } else if ratio > self.bond_ratio[1] || self.bond_length.is_some_and(|r| distance >= r[1]) {
            Some(CovalentIssue::LongBond)
        } else {
            None
        }
    }
}

impl SimBox {
    /// Check a known graph in one structure or across frames. Supplied radii
    /// and topology use the same rows as the coordinates. Returns only
    /// violations, in frame and then lexicographic pair order. Each distinct
    /// pair uses the minimum image on periodic axes. A pair in different
    /// components is nonbonded. No edges are added or removed.
    ///
    /// # Examples
    ///
    /// ```
    /// use molrs::core::{Cell, CovalentIssue, CovalentLimits, SimBox, Topology};
    /// let cell=SimBox::new(Cell::Undefined,[0.;3],[false;3]).unwrap();
    /// let mut graph=Topology::with_atoms(2);
    /// graph.add_bonds(&[[0,1]]);
    /// let x=ndarray::array![[0.,0.,0.],[2.,0.,0.]];
    /// let limits=CovalentLimits{bond_ratio:[0.7,1.3],min_contact_ratio:1.1,bond_length:None};
    /// let issues=cell.covalent_violations(x.view().into_dyn(),&graph,&[0.5,0.5],limits).unwrap();
    /// assert_eq!(issues[0].kind,CovalentIssue::LongBond);
    /// ```
    ///
    /// # Errors
    /// Rejects invalid shapes, non-finite inputs, nonpositive radii,
    /// self-bonds, inconsistent limits and non-finite measurements.
    pub fn covalent_violations(
        &self,
        positions: ArrayViewD<'_, F>,
        topology: &Topology,
        radii: &[F],
        limits: CovalentLimits,
    ) -> Result<Vec<CovalentViolation>, MolRsError> {
        limits.validate()?;
        let mut out = Vec::new();
        self.visit_covalent_pairs(
            positions,
            topology,
            radii,
            Some(limits),
            |frame, pair, bonded, distance, ratio| {
                if let Some(kind) = limits.classify(bonded, distance, ratio) {
                    out.push(CovalentViolation {
                        frame,
                        pair,
                        kind,
                        distance,
                        ratio,
                    });
                }
            },
        )?;
        Ok(out)
    }

    /// Extrema of distance divided by the sum of the two covalent radii.
    ///
    /// Returns the minimum and maximum over all supplied frames, first for
    /// bonds and then for all other distinct pairs. A category containing
    /// no pairs has no bounds. Periodic axes use the minimum image.
    ///
    /// # Errors
    /// Invalid positions, topology, radii or nonfinite measurements.
    ///
    /// ```
    /// use molrs::core::{Cell, SimBox, Topology};
    /// let cell = SimBox::new(Cell::Undefined, [0.; 3], [false; 3]).unwrap();
    /// let mut graph = Topology::with_atoms(3);
    /// graph.add_bonds(&[[0, 1]]);
    /// let x = ndarray::array![[0.,0.,0.],[1.,0.,0.],[3.,0.,0.]];
    /// let ranges = cell.covalent_ratio_bounds(x.view().into_dyn(), &graph, &[0.5; 3]).unwrap();
    /// assert_eq!(ranges, [Some([1., 1.]), Some([2., 3.])]);
    /// ```
    pub fn covalent_ratio_bounds(
        &self,
        positions: ArrayViewD<'_, F>,
        topology: &Topology,
        radii: &[F],
    ) -> Result<[Option<[F; 2]>; 2], MolRsError> {
        let mut bounds = [None; 2];
        self.visit_covalent_pairs(
            positions,
            topology,
            radii,
            None,
            |_, _, bonded, _, ratio| {
                let [low, high] = bounds[usize::from(!bonded)].get_or_insert([ratio, ratio]);
                *low = low.min(ratio);
                *high = high.max(ratio);
            },
        )?;
        Ok(bounds)
    }

    fn visit_covalent_pairs(
        &self,
        positions: ArrayViewD<'_, F>,
        topology: &Topology,
        radii: &[F],
        limits: Option<CovalentLimits>,
        mut visit: impl FnMut(usize, [usize; 2], bool, F, F),
    ) -> Result<(), MolRsError> {
        let positions = position_frames(positions)?;
        let n = positions.dim().1;
        if topology.n_atoms() != n {
            return Err(MolRsError::validation(
                "topology and positions have different atom counts",
            ));
        }
        if radii.len() != n
            || !radii
                .iter()
                .all(|&r| r.is_finite() && r > 0. && (r + r).is_finite())
        {
            return Err(MolRsError::validation(
                "expected one positive radius per atom and finite sums of radii",
            ));
        }
        for [i, j] in topology.bonds() {
            if i == j {
                return Err(MolRsError::validation("invalid self-bond"));
            }
            if let Some(CovalentLimits {
                bond_length: Some([lo, hi]),
                bond_ratio,
                ..
            }) = limits
            {
                let scale = radii[i] + radii[j];
                if lo / scale >= bond_ratio[1] || hi / scale <= bond_ratio[0] {
                    return Err(MolRsError::validation(format!(
                        "incompatible length and ratio limits for bond {i}-{j}"
                    )));
                }
            }
        }
        let mic = self.mic();
        for (frame, x) in positions.outer_iter().enumerate() {
            if !x.iter().all(|v| v.is_finite()) {
                return Err(MolRsError::validation(format!(
                    "nonfinite positions in frame {frame}"
                )));
            }
            let point = |i: usize| [x[[i, 0]], x[[i, 1]], x[[i, 2]]];
            for i in 0..n {
                let a = point(i);
                for j in i + 1..n {
                    let distance = norm(mic.apply(sub(point(j), a)));
                    let ratio = distance / (radii[i] + radii[j]);
                    if !ratio.is_finite() {
                        return Err(MolRsError::validation(format!(
                            "nonfinite measurement for atoms {i}-{j} in frame {frame}"
                        )));
                    }
                    visit(frame, [i, j], topology.are_bonded(i, j), distance, ratio);
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{Cell, SimBox, Topology};
    use ndarray::array;

    fn limits() -> CovalentLimits {
        CovalentLimits {
            bond_ratio: [0.5, 1.5],
            min_contact_ratio: 1.,
            bond_length: None,
        }
    }

    #[test]
    fn inclusive_ratios_and_open_lengths() {
        let mut top = Topology::with_atoms(2);
        top.add_bonds(&[[1, 0]]);
        let space = SimBox::new(Cell::Undefined, [0.; 3], [false; 3]).unwrap();
        let data = array![[[0., 0., 0.], [0.5, 0., 0.]], [[1.5, 0., 0.], [0., 0., 0.]]];
        let query = |limits| {
            space
                .covalent_violations(data.view().into_dyn(), &top, &[0.25, 0.75], limits)
                .unwrap()
        };
        assert!(query(limits()).is_empty());
        assert_eq!(
            space
                .covalent_ratio_bounds(data.view().into_dyn(), &top, &[0.25, 0.75])
                .unwrap(),
            [Some([0.5, 1.5]), None]
        );
        let result = query(CovalentLimits {
            bond_length: Some([0.5, 1.5]),
            ..limits()
        });
        assert_eq!(result.len(), 2);
        assert_eq!(result[0].kind, CovalentIssue::ShortBond);
        assert_eq!(result[1].kind, CovalentIssue::LongBond);
        assert_eq!(result[1].frame, 1);
        assert_eq!(result[1].pair, [0, 1]);
    }

    #[test]
    fn minimum_image_across_fragments_and_unequal_radii() {
        let mut top = Topology::with_atoms(3);
        top.add_bonds(&[[1, 2]]);
        let space = SimBox::new(Cell::Lengths([8.; 3]), [0.; 3], [true, false, false]).unwrap();
        let data = array![[0., 0., 0.], [7.5, 0., 0.], [7.5, 1., 0.]];
        let [bonds, other] = space
            .covalent_ratio_bounds(data.view().into_dyn(), &top, &[0.5, 0.25, 0.5])
            .unwrap();
        assert_eq!(bonds.unwrap(), [4. / 3., 4. / 3.]);
        let contact = other.unwrap();
        assert!((contact[0] - 2. / 3.).abs() < 1e-12);
        assert!((contact[1] - 1.25_f64.sqrt()).abs() < 1e-12);
        let results = space
            .covalent_violations(data.view().into_dyn(), &top, &[0.5, 0.25, 0.5], limits())
            .unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].kind, CovalentIssue::ShortContact);
        assert_eq!(results[0].pair, [0, 1]);
        assert!((results[0].ratio - 2. / 3.).abs() < 1e-12);
        assert!((results[0].distance - 0.5).abs() < 1e-12);
    }
}
