use std::f64::consts::{PI, TAU};

use ndarray::{Array2, Array3, ArrayView2, ArrayView3};

use super::BatOrderResult;
use crate::compute::{Compute, ComputeError, time_series::guards::require_finite};
use crate::core::SimBox;
use crate::op::vec3::{add, cross, dihedral, dot, norm, sub};
use crate::op::{F, Rigid, Vec3, place_from_internal_coords, to_vec3, transform_point};

/// Convert a Cartesian trajectory to bond-angle-torsion coordinates.
#[derive(Clone, Copy, Debug, Default)]
pub struct Bat;

/// Cartesian frames for a fixed molecular topology.
pub struct BatInput<'a> {
    /// Precomputed placement order.
    pub order: &'a BatOrderResult,
    /// Frames × atoms × 3, in Å.
    pub positions: ArrayView3<'a, F>,
    /// Optional cell per frame for minimum-image bonds.
    pub boxes: Option<&'a [SimBox]>,
}

/// A BAT row per frame.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct BatResult {
    /// Origin, φ, θ, ω, two lengths, root angle, then blocks of lengths,
    /// angles and torsions (Å and radians). Dependent torsions are relative.
    pub coordinates: Array2<F>,
}

/// Reconstruct whole Cartesian frames anchored at the first root atom.
#[derive(Clone, Copy, Debug, Default)]
pub struct BatCartesian;

/// BAT rows, possibly edited, and the order that defines them.
pub struct BatCartesianInput<'a> {
    /// The same order used for encoding.
    pub order: &'a BatOrderResult,
    /// Frames × 3N, in Å and radians.
    pub coordinates: ArrayView2<'a, F>,
}

/// Reconstructed coordinates in input atom order.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct BatCartesianResult {
    /// Frames × atoms × 3, in Å.
    pub positions: Array3<F>,
}

fn wrap(t: F) -> F {
    (t + PI).rem_euclid(TAU) - PI
}

// NeRF normalizes the central bond and the perpendicular part of its
// reference bond with a sqrt(epsilon) floor. Reject undefined frames.
fn check_plane(arm: Vec3, axis: Vec3) -> Result<F, ComputeError> {
    let length = norm(axis);
    let area = norm(cross(arm, axis));
    let height = area / length;
    if !(length >= F::EPSILON.sqrt() && height >= F::EPSILON.sqrt() && height.is_finite()) {
        return Err(ComputeError::OutOfRange {
            field: "BAT reference plane",
            value: format!("axis length {length}, height {height}"),
        });
    }
    Ok(area)
}

impl Compute for Bat {
    type Input<'a> = BatInput<'a>;
    type Output = BatResult;
    fn compute(&self, input: BatInput<'_>) -> Result<BatResult, ComputeError> {
        let BatInput {
            order,
            positions,
            boxes,
        } = input;
        let k = order.placements().len();
        let (frames, n, d) = positions.dim();
        if frames == 0 || n != k + 3 || d != 3 {
            return Err(ComputeError::BadShape {
                expected: format!("T × {} × 3, T > 0", k + 3),
                got: format!("{frames} × {n} × {d}"),
            });
        }
        if let Some(cells) = boxes
            && cells.len() != frames
        {
            return Err(ComputeError::DimensionMismatch {
                what: "boxes",
                expected: frames,
                got: cells.len(),
            });
        }
        require_finite(positions, "positions")?;
        let mut coordinates = Array2::zeros((frames, 3 * n));
        let [i, j, l] = order.root();
        for (f, frame) in positions.outer_iter().enumerate() {
            let mic = boxes.map(|cells| cells[f].mic());
            let delta = |a, b| {
                let v = sub(to_vec3(frame.row(a)), to_vec3(frame.row(b)));
                mic.as_ref().map_or(v, |cell| cell.apply(v))
            };
            let u = delta(j, i);
            let v = delta(l, j);
            let area = check_plane(v, u)?;
            let phi = u[1].atan2(u[0]);
            let theta = u[0].hypot(u[1]).atan2(u[2]);
            let (sp, cp) = phi.sin_cos();
            let (st, ct) = theta.sin_cos();
            let omega = dot([-sp, cp, 0.], v).atan2(dot([cp * ct, sp * ct, -st], v));
            let alpha = area.atan2(-dot(u, v));
            let mut row = coordinates.row_mut(f);
            let out = row.as_slice_mut().unwrap();
            out[..3].copy_from_slice(&to_vec3(frame.row(i)));
            out[3..9].copy_from_slice(&[phi, theta, omega, norm(u), norm(v), alpha]);
            for (p, &[a, b, c, d]) in order.placements().iter().enumerate() {
                let x = delta(a, b);
                let y = delta(c, b);
                let z = delta(d, c);
                let area = check_plane(x, y)?;
                check_plane(z, y)?;
                out[9 + p] = norm(x);
                out[9 + k + p] = area.atan2(dot(x, y));
                let t = dihedral(x, [0.; 3], y, add(y, z));
                let primary = order.primary()[p];
                let shift = if primary == p {
                    0.
                } else {
                    out[9 + 2 * k + primary]
                };
                out[9 + 2 * k + p] = wrap(t - shift);
            }
        }
        require_finite(&coordinates, "BAT coordinates")?;
        Ok(BatResult { coordinates })
    }
}

impl Compute for BatCartesian {
    type Input<'a> = BatCartesianInput<'a>;
    type Output = BatCartesianResult;
    fn compute(&self, input: BatCartesianInput<'_>) -> Result<BatCartesianResult, ComputeError> {
        let BatCartesianInput { order, coordinates } = input;
        let k = order.placements().len();
        let n = k + 3;
        if coordinates.nrows() == 0 || coordinates.ncols() != 3 * n {
            return Err(ComputeError::BadShape {
                expected: format!("T × {}, T > 0", 3 * n),
                got: format!("{:?}", coordinates.dim()),
            });
        }
        require_finite(coordinates, "coordinates")?;
        let mut positions = Array3::zeros((coordinates.nrows(), n, 3));
        let [i, j, l] = order.root();
        for (row, mut frame) in coordinates.outer_iter().zip(positions.outer_iter_mut()) {
            for idx in [6, 7].into_iter().chain(9..9 + k) {
                if row[idx] <= 0. {
                    return Err(ComputeError::OutOfRange {
                        field: "bond length",
                        value: row[idx].to_string(),
                    });
                }
            }
            for idx in std::iter::once(8).chain(9 + k..9 + 2 * k) {
                if row[idx] <= 0. || row[idx] >= PI {
                    return Err(ComputeError::OutOfRange {
                        field: "bond angle",
                        value: row[idx].to_string(),
                    });
                }
            }
            let (sp, cp) = row[3].sin_cos();
            let (st, ct) = row[4].sin_cos();
            let (sw, cw) = row[5].sin_cos();
            let (sa, ca) = row[8].sin_cos();
            // Build the root in its local frame before translating either
            // bond. Using the translated second atom rounds the origin twice.
            let pose = Rigid {
                rotation: [
                    [cp * ct, -sp, cp * st],
                    [sp * ct, cp, sp * st],
                    [-st, 0., ct],
                ],
                translation: [row[0], row[1], row[2]],
            };
            let radius = row[7] * sa;
            let third = [radius * cw, radius * sw, row[6] - row[7] * ca];
            let (xyz, _) = frame.as_slice_mut().unwrap().as_chunks_mut::<3>();
            xyz[i] = pose.translation;
            xyz[j] = transform_point(&pose, [0., 0., row[6]]);
            xyz[l] = transform_point(&pose, third);
            check_plane(sub(xyz[l], xyz[j]), sub(xyz[j], xyz[i]))?;
            for (p, &[a, b, c, d]) in order.placements().iter().enumerate() {
                let axis = sub(xyz[c], xyz[b]);
                check_plane(sub(xyz[d], xyz[c]), axis)?;
                let primary = order.primary()[p];
                let shift = if primary == p {
                    0.
                } else {
                    row[9 + 2 * k + primary]
                };
                let t = wrap(row[9 + 2 * k + p] + shift);
                xyz[a] = place_from_internal_coords(
                    xyz[d],
                    xyz[c],
                    xyz[b],
                    row[9 + p],
                    row[9 + k + p],
                    t,
                );
                check_plane(sub(xyz[a], xyz[b]), axis)?;
            }
        }
        require_finite(&positions, "reconstructed positions")?;
        Ok(BatCartesianResult { positions })
    }
}

crate::compute::spec::compute_spec! {
    Bat as "Bat";
    params |_s| {}
    inputs { order: Upstream("BatOrderResult"); positions: Trajectory; boxes: Boxes, optional; }
}
crate::compute::spec::compute_spec! {
    BatCartesian as "BatCartesian";
    params |_s| {}
    inputs { order: Upstream("BatOrderResult"); coordinates: Series; }
}
