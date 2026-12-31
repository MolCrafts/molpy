//! First contact between rigid sets of spheres along prescribed rays.

use crate::core::MolRsError;
use crate::op::vec3::{add, cross, dot, scale, sub};
use crate::op::{F, Mat3, Rigid, Vec3, direction};

/// Two rigid bodies with one positive radius per atom.
///
/// A probe at `R p + t u` travels from positive infinity towards the
/// target along the unit direction `u`, stopping at the first pair whose
/// separation is the chosen multiple of its sum of radii. The rotation
/// acts about the origin. Center each body before constructing the scan
/// when the origins should be specific atoms.
///
/// ```
/// use molrs::builder::ContactScan;
/// use molrs::op::Rigid;
/// let p = [[0.; 3]];
/// let scan = ContactScan::new(&p, &[1.5], &p, &[1.])?;
/// let poses = scan.approach(&[[2.,0.,0.]], &[Rigid::IDENTITY.rotation], 1., 0)?;
/// assert_eq!(poses.translations(), &[[2.5,0.,0.]]);
/// assert_eq!(poses.ratios(), &[1.]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Debug)]
pub struct ContactScan {
    target: Vec<Vec3>,
    target_radii: Vec<F>,
    probe: Vec<Vec3>,
    probe_radii: Vec<F>,
}

/// Translations and minimum distance ratios of a selected target atom,
/// in the input order of directions.
#[derive(Clone, Debug)]
pub struct ContactPoses {
    translations: Vec<Vec3>,
    ratios: Vec<F>,
}

impl ContactPoses {
    /// Translation of the rotated probe for each direction, in Å.
    pub fn translations(&self) -> &[Vec3] {
        &self.translations
    }

    /// Smallest distance from the chosen site to a probe atom divided
    /// by the corresponding sum of radii, for each direction.
    pub fn ratios(&self) -> &[F] {
        &self.ratios
    }

    /// Row indices in order of increasing site ratio. Within each group
    /// whose ratios differ from the group minimum by at most `atol`,
    /// preserve input order. Comparing to the minimum prevents chains
    /// of near ties from merging genuinely different contacts.
    ///
    /// # Errors
    ///
    /// A negative or non-finite absolute tolerance.
    pub fn order(&self, atol: F) -> Result<Vec<usize>, MolRsError> {
        if !atol.is_finite() || atol < 0. {
            return Err(MolRsError::validation(
                "atol must be finite and nonnegative",
            ));
        }
        let mut order: Vec<_> = (0..self.ratios.len()).collect();
        order.sort_unstable_by(|&i, &j| self.ratios[i].total_cmp(&self.ratios[j]));
        let mut start = 0;
        while start < order.len() {
            let low = self.ratios[order[start]];
            let mut end = start + 1;
            while end < order.len() && self.ratios[order[end]] - low <= atol {
                end += 1;
            }
            order[start..end].sort_unstable();
            start = end;
        }
        Ok(order)
    }
}

impl ContactScan {
    /// Copy target and probe points and their radii, all in Å.
    ///
    /// # Errors
    ///
    /// Empty bodies, non-finite coordinates, missing or nonpositive radii.
    pub fn new(
        target: &[Vec3],
        target_radii: &[F],
        probe: &[Vec3],
        probe_radii: &[F],
    ) -> Result<Self, MolRsError> {
        for (points, radii) in [(target, target_radii), (probe, probe_radii)] {
            if points.is_empty() || !points.iter().flatten().all(|x| x.is_finite()) {
                return Err(MolRsError::validation(
                    "each body requires finite coordinates and at least one atom",
                ));
            }
            if radii.len() != points.len() || radii.iter().any(|r| !r.is_finite() || *r <= 0.) {
                return Err(MolRsError::validation(
                    "expected finite positive radii, one per atom",
                ));
            }
        }
        Ok(Self {
            target: target.to_vec(),
            target_radii: target_radii.to_vec(),
            probe: probe.to_vec(),
            probe_radii: probe_radii.to_vec(),
        })
    }

    /// Translate the unrotated probe along a single ray towards the target.
    /// Its displacement is `offset + t * unit(ray)` for decreasing `t >= 0`.
    /// Returns the full translation in Å at first contact, or `None` if no
    /// pair touches on this ray. A tangency is a contact.
    ///
    /// # Errors
    ///
    /// A zero or invalid direction, non-finite offset, nonpositive or
    /// non-finite scale, overflow, or a numerically unresolved contact.
    pub fn first_contact(
        &self,
        ray: Vec3,
        offset: Vec3,
        scale: F,
    ) -> Result<Option<Vec3>, MolRsError> {
        let unit = direction(ray).ok_or_else(|| MolRsError::validation("invalid direction"))?;
        if !offset.iter().all(|x| x.is_finite()) {
            return Err(MolRsError::validation("expected a finite offset"));
        }
        if !scale.is_finite() || scale <= 0. {
            return Err(MolRsError::validation("scale must be finite and positive"));
        }
        let shift = self.offset(&self.probe, unit, offset, scale)?;
        if let Some(motion) = shift {
            self.check_contact(&self.probe, motion, scale, 0)?;
        }
        Ok(shift)
    }

    /// Pair each approach direction with a proper rotation of the probe.
    /// The first contact uses all atoms. The reported ratio uses only
    /// the target atom at zero-based row `site` and all probe atoms.
    ///
    /// # Errors
    ///
    /// Empty or unpaired arrays, a zero or non-finite direction, invalid
    /// rotation, invalid site, nonpositive or non-finite scale, a ray with
    /// no contact at nonnegative distance, or unresolved numerical geometry.
    pub fn approach(
        &self,
        directions: &[Vec3],
        rotations: &[Mat3],
        scale: F,
        site: usize,
    ) -> Result<ContactPoses, MolRsError> {
        if directions.is_empty() || directions.len() != rotations.len() {
            return Err(MolRsError::validation(
                "expected one or more paired directions and rotations",
            ));
        }
        if !scale.is_finite() || scale <= 0. {
            return Err(MolRsError::validation("scale must be finite and positive"));
        }
        if site >= self.target.len() {
            return Err(MolRsError::validation("target site is out of bounds"));
        }
        let mut translations = Vec::with_capacity(directions.len());
        let mut ratios = Vec::with_capacity(directions.len());
        for (index, (&ray, &rotation)) in directions.iter().zip(rotations).enumerate() {
            let unit = direction(ray).ok_or_else(|| {
                MolRsError::validation(format!("invalid direction at row {index}"))
            })?;
            let probe = Rigid {
                rotation,
                translation: [0.; 3],
            }
            .transform_points(&self.probe)
            .map_err(MolRsError::validation)?;
            let shift = self.offset(&probe, unit, [0.; 3], scale)?.ok_or_else(|| {
                MolRsError::validation(format!("no finite contact on positive ray at row {index}"))
            })?;
            let ratio = self.check_contact(&probe, shift, scale, site)?;
            translations.push(shift);
            ratios.push(ratio);
        }
        Ok(ContactPoses {
            translations,
            ratios,
        })
    }

    // Check the actual translated coordinates, including loss of precision
    // when large coordinates or offsets almost cancel.
    fn check_contact(
        &self,
        probe: &[Vec3],
        shift: Vec3,
        scale: F,
        site: usize,
    ) -> Result<F, MolRsError> {
        let mut minimum = F::INFINITY;
        let mut ratio = F::INFINITY;
        for (i, &x) in self.target.iter().enumerate() {
            for (&y, &radius) in probe.iter().zip(&self.probe_radii) {
                let r = length(sub(add(y, shift), x)) / (self.target_radii[i] + radius);
                if !r.is_finite() {
                    return Err(MolRsError::validation("non-finite contact distance"));
                }
                minimum = minimum.min(r);
                if i == site {
                    ratio = ratio.min(r);
                }
            }
        }
        if (minimum - scale).abs() > 1e-10 * scale {
            return Err(MolRsError::validation("cannot resolve first contact"));
        }
        Ok(ratio)
    }

    // The outer root is the first intersection on approach from infinity.
    // Use the cross product for the perpendicular distance to avoid subtracting
    // nearly equal squared lengths of an almost collinear displacement.
    fn offset(
        &self,
        probe: &[Vec3],
        unit: Vec3,
        offset: Vec3,
        factor: F,
    ) -> Result<Option<Vec3>, MolRsError> {
        let mut outer = F::NEG_INFINITY;
        for (&x, &rx) in self.target.iter().zip(&self.target_radii) {
            for (&y, &ry) in probe.iter().zip(&self.probe_radii) {
                let delta = sub(add(y, offset), x);
                let radius = factor * (rx + ry);
                let perp = length(cross(delta, unit));
                if !radius.is_finite() || radius <= 0. || !perp.is_finite() {
                    return Err(MolRsError::validation("unrepresentable contact geometry"));
                }
                if perp > radius && perp - radius > 16. * F::EPSILON * radius {
                    continue;
                }
                let s = (perp / radius).min(1.);
                let t = radius * ((1. - s) * (1. + s)).sqrt() - dot(delta, unit);
                if !t.is_finite() {
                    return Err(MolRsError::validation("unrepresentable contact geometry"));
                }
                outer = outer.max(t);
            }
        }
        Ok((outer >= 0.).then(|| add(offset, scale(unit, outer))))
    }
}

fn length([x, y, z]: Vec3) -> F {
    x.hypot(y).hypot(z)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::op::Rigid;
    const ID: Mat3 = Rigid::IDENTITY.rotation;
    const O: Vec3 = [0.; 3];
    const X: Vec3 = [1., 0., 0.];

    #[test]
    fn outer_root_across_all_pairs_sets_the_first_contact() {
        let scan = ContactScan::new(&[O, [2., 0., 0.]], &[0.5, 0.5], &[O, X], &[0.5, 0.5]).unwrap();
        let p = scan
            .approach(&[X, [-1., 0., 0.]], &[ID, ID], 1., 0)
            .unwrap();
        assert_eq!(p.translations(), &[[3., 0., 0.], [-2., 0., 0.]]);
        assert_eq!(p.ratios(), &[3., 1.]);
        assert_eq!(p.order(0.).unwrap(), [1, 0]);
        let p = scan.approach(&[[3., 0., 0.]], &[ID], 2., 1).unwrap();
        assert_eq!(p.translations(), &[[4., 0., 0.]]);
        assert_eq!(p.ratios(), &[2.]);
    }

    #[test]
    fn single_ray_includes_the_offset_and_separates_a_miss_from_bad_input() {
        let scan = ContactScan::new(&[O], &[2.], &[O], &[3.]).unwrap();
        let shift = scan
            .first_contact([5., 0., 0.], [1., 4., 0.], 1.)
            .unwrap()
            .unwrap();
        assert!((shift[0] - 3.).abs() < 1e-14);
        assert_eq!(&shift[1..], &[4., 0.]);
        assert_eq!(
            scan.first_contact(X, [0., 5., 0.], 1.).unwrap(),
            Some([0., 5., 0.])
        );
        assert_eq!(scan.first_contact(X, [0., 6., 0.], 1.).unwrap(), None);
        assert_eq!(scan.first_contact(X, [6., 0., 0.], 1.).unwrap(), None);
        assert!(scan.first_contact(O, O, 1.).is_err());
        assert!(scan.first_contact(X, [F::INFINITY; 3], 1.).is_err());
        for factor in [0., -1., F::NAN, F::MAX] {
            assert!(scan.first_contact(X, O, factor).is_err());
        }
        // An unresolvable result must never masquerade as a geometrical miss.
        assert!(scan.first_contact(X, [-1e100, 0., 0.], 1.).is_err());
    }

    #[test]
    fn a_grazing_contact_and_an_oblique_hit() {
        let scan = ContactScan::new(&[[1., 4., 0.]], &[2.], &[O], &[3.]).unwrap();
        let p = scan.approach(&[X], &[ID], 1., 0).unwrap();
        assert!((p.translations()[0][0] - 4.).abs() < 1e-14);
        let tangent = scan.approach(&[X], &[ID], 0.8, 0).unwrap();
        assert_eq!(tangent.translations(), &[X]);
        assert!(scan.approach(&[X], &[ID], 0.7, 0).is_err());
        let behind = ContactScan::new(&[[-6., 0., 0.]], &[2.], &[O], &[3.]).unwrap();
        assert!(behind.approach(&[X], &[ID], 1., 0).is_err());
    }

    #[test]
    fn rotate_probe_before_translating_and_preserve_its_shape() {
        let rot = [[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]];
        let scan = ContactScan::new(&[O], &[0.5], &[O, X], &[0.5, 0.5]).unwrap();
        let p = scan
            .approach(&[[0., -4., 0.], [0., -4., 0.]], &[ID, rot], 1., 0)
            .unwrap();
        assert_eq!(p.translations(), &[[0., -1., 0.], [0., -2., 0.]]);
        assert_eq!(p.ratios(), &[1., 1.]);
        assert_eq!(p.order(0.).unwrap(), [0, 1]);
    }

    #[test]
    fn ties_are_anchored_at_the_group_minimum_without_chaining() {
        let eps = F::EPSILON;
        let p = ContactPoses {
            translations: vec![O; 5],
            ratios: vec![1. + 5. * eps, 1. + 2. * eps, 1., 1. + 4. * eps, 1. + eps],
        };
        assert_eq!(p.order(0.).unwrap(), [2, 4, 1, 3, 0]);
        assert_eq!(p.order(2. * eps).unwrap(), [1, 2, 4, 0, 3]);
        for invalid in [-1., F::NAN, F::INFINITY] {
            assert!(p.order(invalid).is_err());
        }
    }

    #[test]
    fn reject_invalid_geometry_and_non_rotations() {
        assert!(ContactScan::new(&[], &[], &[O], &[1.]).is_err());
        assert!(ContactScan::new(&[O], &[], &[O], &[1.]).is_err());
        assert!(ContactScan::new(&[O], &[1.], &[[F::NAN; 3]], &[1.]).is_err());
        for bad in [F::NAN, F::INFINITY, 0., -1.] {
            assert!(ContactScan::new(&[O], &[1.], &[O], &[bad]).is_err());
        }
        let scan = ContactScan::new(&[O], &[1.], &[O], &[1.]).unwrap();
        assert!(scan.approach(&[], &[], 1., 0).is_err());
        assert!(scan.approach(&[X], &[], 1., 0).is_err());
        assert!(scan.approach(&[X], &[ID], 1., 1).is_err());
        assert!(scan.approach(&[X], &[ID], 0., 0).is_err());
        assert!(scan.approach(&[X], &[ID], F::NAN, 0).is_err());
        assert!(scan.approach(&[O], &[ID], 1., 0).is_err());
        assert!(scan.approach(&[[F::INFINITY; 3]], &[ID], 1., 0).is_err());
        let mut mirror = ID;
        mirror[2][2] = -1.;
        let mut shear = ID;
        shear[0][1] = 0.02;
        for m in [mirror, shear, [[F::NAN; 3]; 3]] {
            assert!(scan.approach(&[X], &[m], 1., 0).is_err());
        }
    }
}
