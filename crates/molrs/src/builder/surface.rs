//! Atom-centered molecular surfaces.

use crate::core::MolRsError;
use crate::op::vec3::{add, norm, scale, sub};
use crate::op::{F, Vec3};

/// A repeatable set of unit directions for atom-centered molecular surfaces.
/// Use the same directions for each center, then filter out buried points.
///
/// ```
/// use molrs::builder::SurfaceGrid;
/// let grid = SurfaceGrid::new(&[[1., 0., 0.], [-1., 0., 0.]])?;
/// let x = [[0.; 3], [1.5, 0., 0.]];
/// let points = grid.points(&x, &[1., 1.], &[1.], 1e-9)?;
/// assert_eq!(points, [[-1., 0., 0.], [2.5, 0., 0.]]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Debug)]
pub struct SurfaceGrid {
    directions: Vec<Vec3>,
}

impl SurfaceGrid {
    /// Retain the supplied direction components and their exact row order.
    ///
    /// # Errors
    ///
    /// An empty set, a non-finite vector or a length differing from one
    /// by more than 1e-12.
    pub fn new(directions: &[Vec3]) -> Result<Self, MolRsError> {
        if directions.is_empty()
            || directions.iter().any(|&v| {
                let n = norm(v);
                !n.is_finite() || (n - 1.).abs() > 1e-12
            })
        {
            return Err(MolRsError::validation("expected finite unit directions"));
        }
        Ok(Self {
            directions: directions.to_vec(),
        })
    }

    /// Equal-area latitude bands sampled at their midpoints. At index i,
    /// the azimuth in radians is π (1 + √5) (i + 1/2) + phase.
    ///
    /// # Errors
    ///
    /// Zero or unrepresentable count, or a non-finite angular phase.
    pub fn fibonacci(count: usize, phase: F) -> Result<Self, MolRsError> {
        if count == 0 || !phase.is_finite() {
            return Err(MolRsError::validation(
                "expected positive count and finite phase",
            ));
        }
        let mut directions = Vec::new();
        directions
            .try_reserve_exact(count)
            .map_err(|_| MolRsError::validation("direction count exceeds available storage"))?;
        let angle = std::f64::consts::PI * (1. + 5_f64.sqrt());
        for i in 0..count {
            let k = i as F + 0.5;
            let polar = (1. - 2. * k / count as F).acos();
            let turn = angle * k + phase;
            directions.push([
                turn.cos() * polar.sin(),
                turn.sin() * polar.sin(),
                polar.cos(),
            ]);
        }
        Ok(Self { directions })
    }

    /// Unit vectors in sampling order.
    pub fn directions(&self) -> &[Vec3] {
        &self.directions
    }

    /// Sample shells in scale, atom and direction order. For scale s,
    /// an atom of radius r contributes points at distance s r from its
    /// center. Radii and coordinates are in Å. Discard a point if its
    /// distance to another center, divided by that atom's radius, is
    /// below the smallest scale minus the dimensionless tolerance.
    /// Points on this boundary remain. No periodic images are implied.
    ///
    /// # Errors
    ///
    /// Empty or invalid inputs, incompatible counts, nonpositive radii or
    /// scales, tolerance outside [0, min(scales)), or unrepresentable points.
    pub fn points(
        &self,
        centers: &[Vec3],
        radii: &[F],
        scales: &[F],
        tolerance: F,
    ) -> Result<Vec<Vec3>, MolRsError> {
        if scales.is_empty() || scales.iter().any(|&s| !s.is_finite() || s <= 0.) {
            return Err(MolRsError::validation(
                "expected finite positive shell scales",
            ));
        }
        let minimum = scales.iter().copied().fold(F::INFINITY, F::min);
        if !(0.0..minimum).contains(&tolerance) {
            return Err(MolRsError::validation("invalid surface tolerance"));
        }
        let cutoff = minimum - tolerance;
        self.sample(centers, radii, scales, |distance, r| distance / r < cutoff)
    }

    /// Select a fixed number of exposed points in sampling order. For
    /// M points and K samples, sample i reads row floor(i M / K).
    /// Repetitions are intentional when K exceeds M.
    ///
    /// # Errors
    ///
    /// Empty input or output, invalid points, or excessive allocation.
    pub fn resample(points: &[Vec3], count: usize) -> Result<Vec<Vec3>, MolRsError> {
        if count == 0 || points.is_empty() || points.iter().flatten().any(|x| !x.is_finite()) {
            return Err(MolRsError::validation(
                "expected finite surface points and a positive sample count",
            ));
        }
        let mut result = Vec::new();
        result
            .try_reserve_exact(count)
            .map_err(|_| MolRsError::validation("too many surface points"))?;
        result.extend(
            (0..count).map(|i| points[(i as u128 * points.len() as u128 / count as u128) as usize]),
        );
        Ok(result)
    }

    /// Sample one shell at the supplied radii, in atom and direction order.
    /// Keep a point if its distance to each other atom j is at least
    /// `radii[j] - margin`. All lengths, including the margin, are in Å.
    ///
    /// # Errors
    ///
    /// Invalid centers or radii, incompatible counts, an absolute margin
    /// outside [0, min(radii)) or a point that cannot be resolved.
    pub fn shell(&self, centers: &[Vec3], radii: &[F], margin: F) -> Result<Vec<Vec3>, MolRsError> {
        if !margin.is_finite() || margin < 0. || radii.iter().any(|&r| margin >= r) {
            return Err(MolRsError::validation("invalid shell margin"));
        }
        self.sample(centers, radii, &[1.], |distance, r| distance < r - margin)
    }

    fn sample(
        &self,
        centers: &[Vec3],
        radii: &[F],
        scales: &[F],
        inside: impl Fn(F, F) -> bool,
    ) -> Result<Vec<Vec3>, MolRsError> {
        if centers.is_empty()
            || radii.len() != centers.len()
            || !centers.iter().flatten().all(|x| x.is_finite())
            || radii.iter().any(|&r| !r.is_finite() || r <= 0.)
        {
            return Err(MolRsError::validation(
                "expected one positive radius per finite center",
            ));
        }
        let mut points = Vec::new();
        for &factor in scales {
            for (i, (&center, &radius)) in centers.iter().zip(radii).enumerate() {
                let distance = factor * radius;
                if !distance.is_finite() || distance <= 0. {
                    return Err(MolRsError::validation("unrepresentable shell radius"));
                }
                for &direction in &self.directions {
                    let p = add(center, scale(direction, distance));
                    let length = norm(sub(p, center));
                    if !length.is_finite() || (length - distance).abs() > 1e-10 * distance {
                        return Err(MolRsError::validation("cannot resolve surface point"));
                    }
                    let buried = centers
                        .iter()
                        .zip(radii)
                        .enumerate()
                        .any(|(j, (&other, &r))| i != j && inside(norm(sub(p, other)), r));
                    if !buried {
                        points.push(p);
                    }
                }
            }
        }
        Ok(points)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const O: [f64; 3] = [0.; 3];
    const X: [f64; 3] = [1., 0., 0.];
    const BACK: [f64; 3] = [-1., 0., 0.];

    #[test]
    fn shell_order_and_occlusion_use_the_smallest_radius_multiplier() {
        let grid = SurfaceGrid::new(&[X, BACK]).unwrap();
        let pos = [O, [1.5, 0., 0.]];
        let points = grid.points(&pos, &[1., 1.], &[2., 1.], 1e-9).unwrap();
        assert_eq!(points, [[-2., 0., 0.], [3.5, 0., 0.], BACK, [2.5, 0., 0.]]);
        let pos = [O, [3.25, 0., 0.]];
        let points = grid.points(&pos, &[1., 1.], &[1., 2.], 1e-9).unwrap();
        assert_eq!(points.len(), 8);
        assert_eq!(points[4], [2., 0., 0.]);
        assert_eq!(grid.points(&pos, &[1., 1.], &[2.], 1e-9).unwrap().len(), 2);
        assert_eq!(
            grid.points(&[O], &[1.5], &[2.], 0.).unwrap(),
            [[3., 0., 0.], [-3., 0., 0.]]
        );
    }

    #[test]
    fn keep_a_point_on_another_boundary_and_clip_interior_points() {
        let grid = SurfaceGrid::new(&[X]).unwrap();
        let points = |x, tol| {
            grid.points(&[O, [x, 0., 0.]], &[1., 0.5], &[1.], tol)
                .unwrap()
        };
        assert_eq!(points(1.5, 0.).len(), 2);
        assert_eq!(points(1.5 - 1e-11, 1e-9).len(), 2);
        assert_eq!(points(1.5 - 1e-11, 0.).len(), 1);
        assert_eq!(points(1.25, 1e-9), [[1.75, 0., 0.]]);
    }

    #[test]
    fn single_shell_clips_against_each_radius_minus_a_length() {
        let grid = SurfaceGrid::new(&[X, BACK]).unwrap();
        let pos = [O, [2.875, 0., 0.]];
        let radii = [1., 2.];
        assert_eq!(
            grid.shell(&pos, &radii, 0.125).unwrap(),
            [X, BACK, [4.875, 0., 0.], [0.875, 0., 0.]]
        );
        assert_eq!(
            grid.shell(&pos, &radii, 0.1).unwrap(),
            [BACK, [4.875, 0., 0.]]
        );
        for bad in [-1., 1., F::NAN, F::INFINITY] {
            assert!(grid.shell(&pos, &radii, bad).is_err());
        }
        assert!(grid.shell(&[], &[], 0.).is_err());
        assert!(grid.shell(&pos, &[1., F::NAN], 0.).is_err());
    }

    #[test]
    fn resampling_uses_the_open_right_boundary() {
        let points = [[1.; 3], [2.; 3], [3.; 3]];
        assert_eq!(
            SurfaceGrid::resample(&points, 4).unwrap(),
            [points[0], points[0], points[1], points[2]]
        );
        assert!(SurfaceGrid::resample(&points, 0).is_err());
        assert!(SurfaceGrid::resample(&[], 1).is_err());
        assert!(SurfaceGrid::resample(&points, usize::MAX).is_err());
    }

    #[test]
    fn fibonacci_grid_has_uniform_heights_and_a_phase_about_z() {
        let a = SurfaceGrid::fibonacci(8, 0.).unwrap();
        let b = SurfaceGrid::fibonacci(8, std::f64::consts::FRAC_PI_2).unwrap();
        let mut z = 0.875;
        for (&[x, y, h], &[u, v, w]) in a.directions().iter().zip(b.directions()) {
            assert!((h - z).abs() < 1e-14 && (w - z).abs() < 1e-14);
            assert!((u + y).abs() < 1e-14 && (v - x).abs() < 1e-14);
            assert!((x * x + y * y + h * h - 1.).abs() < 1e-14);
            z -= 0.25;
        }
        assert_eq!(a.directions().len(), 8);
    }

    #[test]
    fn reject_invalid_spheres_rays_and_unresolved_coordinates() {
        assert!(SurfaceGrid::new(&[]).is_err());
        assert!(SurfaceGrid::new(&[O]).is_err());
        assert!(SurfaceGrid::new(&[[2., 0., 0.]]).is_err());
        assert!(SurfaceGrid::new(&[[f64::NAN; 3]]).is_err());
        assert!(SurfaceGrid::fibonacci(0, 0.).is_err());
        assert!(SurfaceGrid::fibonacci(usize::MAX, 0.).is_err());
        assert!(SurfaceGrid::fibonacci(2, f64::NAN).is_err());
        let grid = SurfaceGrid::new(&[X]).unwrap();
        for bad in [0., -1., f64::NAN, f64::INFINITY] {
            assert!(grid.points(&[O], &[bad], &[1.], 0.).is_err());
            assert!(grid.points(&[O], &[1.], &[bad], 0.).is_err());
        }
        for tol in [-1., 1., f64::NAN, f64::INFINITY] {
            assert!(grid.points(&[O], &[1.], &[1.], tol).is_err());
        }
        assert!(grid.points(&[O], &[], &[1.], 0.).is_err());
        assert!(grid.points(&[], &[], &[1.], 0.).is_err());
        assert!(grid.points(&[O], &[1.], &[], 0.).is_err());
        assert!(grid.points(&[O], &[f64::MAX], &[2.], 0.).is_err());
        assert!(grid.points(&[[1e55, 0., 0.]], &[1.], &[1.], 0.).is_err());
        assert!(grid.points(&[[f64::NAN; 3]], &[1.], &[1.], 0.).is_err());
    }
}
