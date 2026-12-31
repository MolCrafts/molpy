//! The distance-geometry error function: how far an embedding violates its
//! distance bounds and chiral volumes.
//!
//! Crippen & Havel's error function (*Distance Geometry and Molecular
//! Conformation*, 1988), as RDKit evaluates it (BSD-3, Copyright (C)
//! 2004-2025 Greg Landrum / Sereina Riniker and other RDKit contributors):
//!   * `$RDBASE/Code/DistGeom/DistViolationContribs.cpp` — distance-bound
//!     violations ([`DistanceViolations`]),
//!   * `$RDBASE/Code/DistGeom/ChiralViolationContribs.cpp` — signed
//!     chiral-volume violations (`calcChiralVolume`, [`chiral_volume`]),
//!   * `$RDBASE/Code/DistGeom/FourthDimContribs.h` — the fourth-dimension
//!     penalty that squeezes a 4D embedding back to 3D.
//!
//! It is not a force field: its terms are squared violations of geometric
//! constraints (bounds, volumes, a dimension), with no physical parameters
//! and no unit of energy, and they are only defined against a
//! [`BoundsMatrix`]. So it lives with the bounds it measures, here in
//! distance geometry, not in `ff::potential`. Every function takes a flat
//! coordinate buffer of stride `dim` (3 or 4).

use crate::conformer::distgeom::{BoundsMatrix, ChiralConstraint};
use crate::op::vec3::{cross, dot};

/// One distance-bound violation term (RDKit `DistViolationContribs`).
#[derive(Clone, Copy)]
struct BoundPair {
    i: usize,
    j: usize,
    ub2: f64,
    lb2: f64,
    weight: f64,
}

/// The distance-bound violations of every atom pair of a bounds matrix:
/// `(d²/u² − 1)²` above the upper bound `u`, `(2l²/(l² + d²) − 1)²` below the
/// lower bound `l`, zero between.
struct DistanceViolations {
    dim: usize,
    pairs: Vec<BoundPair>,
}

impl DistanceViolations {
    /// Every pair `j < i` of `bounds` whose range `u - l` is at most
    /// `basin`, unit weight, on coordinates of stride `dim` (RDKit
    /// `constructForceField`'s `basinSizeTol`: a wide range constrains
    /// nothing worth a term).
    fn new(bounds: &BoundsMatrix, dim: usize, basin: f64) -> Self {
        let n = bounds.len();
        let mut pairs = Vec::new();
        for i in 1..n {
            for j in 0..i {
                let u = bounds.upper(i, j);
                let l = bounds.lower(i, j);
                if u - l > basin {
                    continue;
                }
                pairs.push(BoundPair {
                    i,
                    j,
                    ub2: u * u,
                    lb2: l * l,
                    weight: 1.0,
                });
            }
        }
        Self { dim, pairs }
    }

    /// The violation energy at `p`; its gradient is added into `grad`.
    fn energy_grad(&self, p: &[f64], grad: &mut [f64]) -> f64 {
        let dim = self.dim;
        let mut energy = 0.0;
        for c in &self.pairs {
            let mut d2 = 0.0;
            for k in 0..dim {
                let d = p[c.i * dim + k] - p[c.j * dim + k];
                d2 += d * d;
            }
            let mut val = 0.0;
            if d2 > c.ub2 {
                val = d2 / c.ub2 - 1.0;
            } else if d2 < c.lb2 {
                val = 2.0 * c.lb2 / (c.lb2 + d2) - 1.0;
            }
            if val > 0.0 {
                energy += c.weight * val * val;
            }
            // Gradient (RDKit DistViolationContribs::getGrad).
            let mut pre = 0.0;
            let mut d = 0.0;
            if d2 > c.ub2 {
                d = d2.sqrt();
                pre = 4.0 * (d2 / c.ub2 - 1.0) * (d / c.ub2);
            } else if d2 < c.lb2 {
                d = d2.sqrt();
                let l2d2 = d2 + c.lb2;
                pre = 8.0 * c.lb2 * d * (1.0 - 2.0 * c.lb2 / l2d2) / (l2d2 * l2d2);
            }
            if pre != 0.0 {
                for k in 0..dim {
                    let p1 = c.i * dim + k;
                    let p2 = c.j * dim + k;
                    let dgrad = if d > 0.0 {
                        c.weight * pre * (p[p1] - p[p2]) / d
                    } else {
                        c.weight * pre * (p[p1] - p[p2])
                    };
                    grad[p1] += dgrad;
                    grad[p2] -= dgrad;
                }
            }
        }
        energy
    }
}

/// The first-stage error function of an ETKDG embedding: distance-bound
/// violations, chiral-volume violations and the fourth-dimension penalty
/// (RDKit `DistGeom::constructForceField` with `weightChiral`,
/// `weightFourthDim`).
pub(crate) struct ViolationEnergy {
    n: usize,
    dim: usize,
    distances: DistanceViolations,
    chiral: Vec<ChiralConstraint>,
    chiral_weight: f64,
    fourth_weight: f64,
}

impl ViolationEnergy {
    /// The error function of `bounds` and the `chiral` constraints on
    /// coordinates of stride `dim`; the distance terms cover the pairs whose
    /// range is at most `basin`, the chiral terms weigh `weight_chiral`
    /// (none at or below `1e-8`), the fourth dimension `weight_fourth` (only
    /// when `dim == 4`).
    pub(crate) fn new(
        bounds: &BoundsMatrix,
        chiral: &[ChiralConstraint],
        dim: usize,
        basin: f64,
        weight_chiral: f64,
        weight_fourth: f64,
    ) -> Self {
        Self {
            n: bounds.len(),
            dim,
            distances: DistanceViolations::new(bounds, dim, basin),
            chiral: if weight_chiral > 1e-8 {
                chiral.to_vec()
            } else {
                Vec::new()
            },
            chiral_weight: weight_chiral,
            fourth_weight: if dim == 4 { weight_fourth } else { 0.0 },
        }
    }

    /// The error at `p` (a flat `n*dim` buffer); its gradient overwrites
    /// `grad`.
    pub(crate) fn energy_grad(&self, p: &[f64], grad: &mut [f64]) -> f64 {
        for g in grad.iter_mut() {
            *g = 0.0;
        }
        let dim = self.dim;
        let mut energy = self.distances.energy_grad(p, grad);

        // Chiral-volume violations (computed using only the first 3 dims).
        for c in &self.chiral {
            energy += chiral_violation(p, dim, c, self.chiral_weight, grad);
        }

        // Fourth-dimension penalty.
        if self.fourth_weight > 1e-8 && dim == 4 {
            for i in 0..self.n {
                let pid = i * dim + 3;
                energy += self.fourth_weight * p[pid] * p[pid];
                grad[pid] += 2.0 * self.fourth_weight * p[pid];
            }
        }
        energy
    }
}

/// The three edge vectors `p_a − p_4` (`a` = 1, 2, 3) of a chiral quadruple,
/// in the first three dimensions of stride `dim`.
fn edges(p: &[f64], idx: [usize; 4], dim: usize) -> [[f64; 3]; 3] {
    let [i1, i2, i3, i4] = idx;
    let edge = |a: usize| {
        [
            p[a * dim] - p[i4 * dim],
            p[a * dim + 1] - p[i4 * dim + 1],
            p[a * dim + 2] - p[i4 * dim + 2],
        ]
    };
    [edge(i1), edge(i2), edge(i3)]
}

/// The penalty is w (V − V_bound)². The derivative of the triple product
/// with respect to each edge is the cross product of the other two. The
/// fourth vertex enters all three edges with a minus sign.
fn chiral_violation(
    p: &[f64],
    dim: usize,
    c: &ChiralConstraint,
    weight: f64,
    grad: &mut [f64],
) -> f64 {
    let [i, j, k, origin] = c.neighbors;
    let [a, b, d] = edges(p, c.neighbors, dim);
    let da = cross(b, d);
    let vol = dot(a, da);
    let (lower, upper) = c.signed_bounds(vol);
    let error = vol - vol.clamp(lower, upper);
    if error == 0.0 {
        return 0.0;
    }
    let factor = 2.0 * weight * error;
    for (row, derivative) in [(i, da), (j, cross(d, a)), (k, cross(a, b))] {
        for (axis, value) in derivative.into_iter().enumerate() {
            let delta = factor * value;
            grad[dim * row + axis] += delta;
            grad[dim * origin + axis] -= delta;
        }
    }
    weight * error * error
}

/// Signed chiral volume `v₁ · (v₂ × v₃)`, `v_a = p_a − p₄`, of four points in
/// their first three dimensions (RDKit `DistGeom::calcChiralVolume`). `dim`
/// is the coordinate stride.
pub(crate) fn chiral_volume(p: &[f64], idx: [usize; 4], dim: usize) -> f64 {
    let [v1, v2, v3] = edges(p, idx, dim);
    dot(v1, cross(v2, v3))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::conformer::distgeom::ChiralSign;

    /// A right-handed tetrahedron: apex above the origin, base on the axes.
    fn tetrahedron(dim: usize) -> Vec<f64> {
        let pts = [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0],
        ];
        let mut p = vec![0.0; 4 * dim];
        for (a, xyz) in pts.iter().enumerate() {
            p[a * dim..a * dim + 3].copy_from_slice(xyz);
        }
        p
    }

    #[test]
    fn the_chiral_volume_is_the_triple_product_about_the_fourth_point() {
        // v1 = e_x, v2 = e_y, v3 = e_z relative to the origin: e_x · (e_y × e_z) = 1.
        assert_eq!(chiral_volume(&tetrahedron(3), [0, 1, 2, 3], 3), 1.0);
        // Swapping two substituents flips the sign.
        assert_eq!(chiral_volume(&tetrahedron(3), [1, 0, 2, 3], 3), -1.0);
    }

    #[test]
    fn the_stride_skips_the_fourth_dimension() {
        let mut p = tetrahedron(4);
        for a in 0..4 {
            p[a * 4 + 3] = 9.0 * a as f64; // anything in dimension 4 is ignored
        }
        assert_eq!(chiral_volume(&p, [0, 1, 2, 3], 4), 1.0);
    }

    fn objective(sign: ChiralSign, dim: usize) -> ViolationEnergy {
        let (lo, hi) = match sign {
            ChiralSign::Negative => (-8., -2.),
            _ => (2., 8.),
        };
        let centre = ChiralConstraint {
            center: 0,
            neighbors: [0, 1, 2, 3],
            volume_lower: lo,
            volume_upper: hi,
            sign,
        };
        let mut bounds = BoundsMatrix::new(4, 0.);
        for i in 1..4 {
            for j in 0..i {
                bounds.set_raw(j, i, 10.);
            }
        }
        ViolationEnergy::new(&bounds, &[centre], dim, 20., 0.75, 0.5)
    }

    #[test]
    fn unspecified_centres_penalize_flatness_without_imposing_handedness() {
        use ChiralSign::*;
        let mut p = tetrahedron(3);
        let mut g = [0.; 12];
        for scale in [0.5_f64, 3., 9.] {
            let expected = 0.75 * (scale - scale.clamp(2., 8.)).powi(2);
            for sign in [-1., 1.] {
                p[0] = sign * scale;
                assert_eq!(objective(Unknown, 3).energy_grad(&p, &mut g), expected);
                for (hand, direction) in [(Positive, 1.), (Negative, -1.)] {
                    let signed = direction * p[0];
                    let error = signed - signed.clamp(2., 8.);
                    assert_eq!(
                        objective(hand, 3).energy_grad(&p, &mut g),
                        0.75 * error * error
                    );
                }
            }
        }
    }

    #[test]
    fn chiral_and_fourth_dimension_gradients_match_energy_differences() {
        use ChiralSign::*;
        for dim in [3, 4] {
            let mut p = tetrahedron(dim);
            p[dim] = 0.31;
            p[2 * dim + 1] = -0.43;
            p[3 * dim] = 0.15;
            if dim == 4 {
                p[3] = 0.57;
                p[7] = -0.16;
            }
            let mut g = vec![0.; p.len()];
            let mut tmp = g.clone();
            for sign in [Positive, Negative, Unknown] {
                let obj = objective(sign, dim);
                for x in [-1., 1.] {
                    p[0] = x;
                    obj.energy_grad(&p, &mut g);
                    for k in 0..p.len() {
                        let h = 1e-6;
                        let saved = p[k];
                        p[k] = saved + h;
                        let ep = obj.energy_grad(&p, &mut tmp);
                        p[k] = saved - h;
                        let em = obj.energy_grad(&p, &mut tmp);
                        p[k] = saved;
                        let numeric = (ep - em) / (2. * h);
                        assert!(
                            (numeric - g[k]).abs() < 1e-7,
                            "{dim}D {sign:?} {k}: {numeric} vs {}",
                            g[k]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn coplanar_points_have_no_volume() {
        let mut p = tetrahedron(3);
        p[2] = 0.0; // put the apex into the z = 0 plane
        p[8] = 0.0;
        assert_eq!(chiral_volume(&p, [0, 1, 2, 3], 3), 0.0);
    }
}
