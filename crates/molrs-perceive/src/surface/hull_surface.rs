//! Convex envelope of a molecule: the convex hull of its atoms' spheres.
//!
//! The classical convex hull is defined over points, but the other surface
//! algorithms respect atom radii, and a hull of bare centres sits visibly
//! inside the molecule. Worse, a planar molecule such as benzene has a
//! zero-volume hull of centres, so its surface would draw nothing.
//!
//! So the hull runs over [`SAMPLES_PER_ATOM`] points spread on each atom's
//! sphere. That keeps it consistent with the other algorithms and makes flat
//! molecules solid for free. The cost is a faceting error of at most
//! `r·(1 − cos(θ/2))` for sample spacing `θ`: under 0.1 Å at van der Waals
//! radii.
//!
//! # Example
//!
//! ```
//! use molrs::surface::hull_surface;
//! use ndarray::array;
//!
//! // One atom: every sample is a hull corner, on the sphere of radius 1.7.
//! let mesh = hull_surface(array![[0.0, 0.0, 0.0]].view(), &[1.7])?;
//! assert!(!mesh.is_empty());
//! assert!(mesh.positions.iter().all(|p| {
//!     ((p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt() - 1.7).abs() < 1e-12
//! }));
//! # Ok::<(), molrs::core::MolRsError>(())
//! ```

use super::SurfaceMesh;
use super::convex_hull::{ConvexHull, finite_rows};
use crate::core::MolRsError;
use crate::op::{F, Fnx3View};

/// Fibonacci-sphere directions sampled per atom; 42 keeps the faceting
/// error under about 0.1 Å.
pub const SAMPLES_PER_ATOM: usize = 42;

/// The convex hull of the spheres of radius `radii[i]` (Å) around each row
/// of `positions` (`N × 3`, Å), each sampled at [`SAMPLES_PER_ATOM`]
/// Fibonacci-sphere points, flat-shaded as in [`ConvexHull::mesh`].
///
/// Scale the radii first for a `radiusScale`-style knob. The mesh is empty
/// when the samples bound no volume: no atoms, or every radius zero over
/// collinear or coplanar centres.
///
/// # Errors
///
/// [`MolRsError::Validation`] when `positions` does not have three columns
/// or holds a non-finite coordinate, `radii` does not have one entry per
/// row, or a radius is negative or not finite.
pub fn hull_surface(positions: Fnx3View<'_>, radii: &[F]) -> Result<SurfaceMesh, MolRsError> {
    let centres = finite_rows(positions)?;
    if radii.len() != centres.len() {
        return Err(MolRsError::validation(format!(
            "{} radii for {} atoms",
            radii.len(),
            centres.len()
        )));
    }
    if let Some((i, r)) = radii
        .iter()
        .enumerate()
        .find(|(_, r)| !(r.is_finite() && **r >= 0.0))
    {
        return Err(MolRsError::validation(format!(
            "radius {i} must be finite and not negative, got {r}"
        )));
    }
    let samples = sample_spheres(&centres, radii);
    Ok(ConvexHull::of_rows(&samples)?
        .map(|hull| hull.mesh)
        .unwrap_or_default())
}

/// Evenly spread directions on the unit sphere, offset from each centre.
fn sample_spheres(centres: &[[F; 3]], radii: &[F]) -> Vec<[F; 3]> {
    let directions = fibonacci_sphere(SAMPLES_PER_ATOM);
    centres
        .iter()
        .zip(radii)
        .flat_map(|(c, &r)| {
            directions
                .iter()
                .map(move |d| std::array::from_fn(|k| c[k] + r * d[k]))
        })
        .collect()
}

/// `count` unit vectors spiralled by the golden angle.
fn fibonacci_sphere(count: usize) -> Vec<[F; 3]> {
    let golden_angle = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
    (0..count)
        .map(|i| {
            let z = 1.0 - (2 * i + 1) as F / count as F;
            let r = (1.0 - z * z).max(0.0).sqrt();
            let theta = i as F * golden_angle;
            [r * theta.cos(), r * theta.sin(), z]
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::super::convex_hull::{cross, dot, signed_volume, sub};
    use super::*;
    use ndarray::{Array2, array};
    use std::f64::consts::PI;

    fn sphere_volume(r: F) -> F {
        4.0 / 3.0 * PI * r * r * r
    }

    #[test]
    fn one_atom_puts_all_42_samples_on_its_sphere() {
        let centre = [1.0, -2.0, 0.5];
        let r = 1.7;
        let mesh = hull_surface(array![centre].view(), &[r]).unwrap();
        // Points on a sphere are all extreme, so every sample is a corner;
        // a closed triangulated sphere has F = 2V − 4 = 80 faces.
        assert_eq!(mesh.triangles.len(), 80);
        let mut corners = mesh.positions.clone();
        corners.sort_by(|a, b| a.partial_cmp(b).unwrap());
        corners.dedup();
        assert_eq!(corners.len(), SAMPLES_PER_ATOM);
        for p in &mesh.positions {
            let d = sub(*p, centre);
            assert!((dot(d, d).sqrt() - r).abs() < 1e-12);
        }
        for (t, tri) in mesh.triangles.iter().enumerate() {
            let [a, b, c] = tri.map(|v| mesh.positions[v as usize]);
            let mid: [F; 3] = std::array::from_fn(|k| (a[k] + b[k] + c[k]) / 3.0);
            assert!(dot(mesh.normals[3 * t], sub(mid, centre)) > 0.0);
            assert!(dot(cross(sub(b, a), sub(c, a)), mesh.normals[3 * t]) > 0.0);
        }
        // An inscribed polyhedron: below the sphere, not far below.
        let v = signed_volume(&mesh);
        assert!(v < sphere_volume(r) && v > 0.85 * sphere_volume(r), "{v}");
    }

    #[test]
    fn halving_the_radii_scales_the_volume_by_an_eighth() {
        let at = array![[0.0, 0.0, 0.0]];
        let full = signed_volume(&hull_surface(at.view(), &[1.9]).unwrap());
        let half = signed_volume(&hull_surface(at.view(), &[0.95]).unwrap());
        assert!((half - full / 8.0).abs() < 1e-12);
    }

    #[test]
    fn zero_radii_hull_the_bare_centres() {
        // 42 coincident samples per atom collapse onto the centre, so the
        // envelope is the tetrahedron of the centres.
        let centres = array![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0]
        ];
        let mesh = hull_surface(centres.view(), &[0.0; 4]).unwrap();
        assert_eq!(mesh.triangles.len(), 4);
        assert!((signed_volume(&mesh) - 1.0 / 6.0).abs() < 1e-12);
    }

    #[test]
    fn a_flat_ring_still_gets_a_solid_envelope() {
        // Benzene's carbons are coplanar: their bare hull has no volume.
        let ring = Array2::from_shape_fn((6, 3), |(i, k)| {
            let angle = i as F * PI / 3.0;
            [1.39 * angle.cos(), 1.39 * angle.sin(), 0.0][k]
        });
        let mesh = hull_surface(ring.view(), &[1.7; 6]).unwrap();
        let v = signed_volume(&mesh);
        // Inside the slab |z| ≤ 1.7 around a disc of radius 1.39 + 1.7.
        assert!(v > 0.0 && v < PI * 3.09 * 3.09 * 3.4, "{v}");
    }

    #[test]
    fn two_atoms_reach_to_within_the_faceting_error_of_the_far_side() {
        let r = 1.91;
        let pair = array![[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]];
        let mesh = hull_surface(pair.view(), &[r, r]).unwrap();
        let max_x = mesh
            .positions
            .iter()
            .fold(F::NEG_INFINITY, |m, p| m.max(p[0]));
        // No sample lands exactly on +x, so the hull falls short of the true
        // extent by at most r·(1 − cos(θ/2)) < 0.06 r.
        assert!(max_x <= 5.0 + r && max_x > 5.0 + r - 0.06 * r, "{max_x}");
    }

    #[test]
    fn no_atoms_is_an_empty_mesh() {
        let none = Array2::<F>::zeros((0, 3));
        assert!(hull_surface(none.view(), &[]).unwrap().is_empty());
    }

    #[test]
    fn bad_radii_or_positions_are_refused() {
        let one = array![[0.0, 0.0, 0.0]];
        assert!(hull_surface(one.view(), &[]).is_err());
        assert!(hull_surface(one.view(), &[1.0, 1.0]).is_err());
        assert!(hull_surface(one.view(), &[-1.0]).is_err());
        assert!(hull_surface(one.view(), &[F::NAN]).is_err());
        assert!(hull_surface(one.view(), &[F::INFINITY]).is_err());
        let nan = array![[0.0, F::NAN, 0.0]];
        assert!(hull_surface(nan.view(), &[1.0]).is_err());
    }
}
