//! Signed principal axes for the neighborhood descriptor. Eigenvector signs
//! are observable here. Follow the tridiagonal reduction and shifted QR
//! convention of Eigen's SelfAdjointEigenSolver used by freud 3.6.1.

use molrs::op::{F, Mat3, Vec3, vec3};

#[derive(Clone, Default)]
pub(super) struct Inertia {
    diag: Vec3,
    off: Vec3,
    scale: F,
}

impl Inertia {
    // A power-of-two scale protects the squares from overflow without rounding
    // the bonds. Exact cancellation in xz selects the signed QR frame below.
    pub(super) fn add(&mut self, bond: Vec3) {
        let scale = bond.iter().map(|x| x.abs()).fold(0., F::max);
        if scale == 0. {
            return;
        }
        let scale = libm::scalbn(1., libm::ilogb(scale));
        if scale > self.scale {
            let ratio = (self.scale / scale).powi(2);
            self.diag = vec3::scale(self.diag, ratio);
            self.off = vec3::scale(self.off, ratio);
            self.scale = scale;
        }
        let [x, y, z] = bond.map(|v| v / self.scale);
        self.diag[0] += y * y + z * z;
        self.diag[1] += x * x + z * z;
        self.diag[2] += x * x + y * y;
        self.off[0] -= x * y;
        self.off[1] -= x * z;
        self.off[2] -= y * z;
    }

    pub(super) fn axes(self) -> Mat3 {
        let mut rows = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
        let scale = self.diag.into_iter().fold(0., F::max);
        if scale == 0. {
            return rows;
        }
        // Only the signed QR path uses single precision. The Wilkinson root
        // at a tie and the step at which an edge deflates both determine
        // axis signs. Use Eigen's scaled tensor for those discrete choices.
        let scaled = |x: F| (x as f32) / (scale as f32);
        let mut d = self.diag.map(scaled);
        let [xy, xz, yz] = self.off.map(scaled);
        let mut e = [xy, yz];
        if xz * xz > f32::MIN_POSITIVE {
            let length = (xy * xy + xz * xz).sqrt();
            let inv = length.recip();
            let (c, s) = (xy * inv, xz * inv);
            let t = 2. * c * yz + s * (d[2] - d[1]);
            d[1] += s * t;
            d[2] -= s * t;
            e = [length, yz - c * t];
            let (c, s) = unit_rotation(c, s);
            rows[1] = [0., c, s];
            rows[2] = [0., s, -c];
        }
        let rotate = |rows: &mut Mat3, i: usize, j: usize, c: F, s: F| {
            let (u, v) = (rows[i], rows[j]);
            rows[i] = vec3::add(vec3::scale(u, c), vec3::scale(v, s));
            rows[j] = vec3::sub(vec3::scale(v, c), vec3::scale(u, s));
        };
        for _ in 0..90 {
            for k in 0..2 {
                if e[k].abs() <= 2. * f32::EPSILON * (d[k].abs() + d[k + 1].abs()) {
                    e[k] = 0.;
                }
            }
            let end = if e[1] != 0. {
                2
            } else if e[0] != 0. {
                1
            } else {
                break;
            };
            let start = usize::from(e[0] == 0.);
            let delta = (d[end - 1] - d[end]) * 0.5;
            let edge = e[end - 1];
            let shift = d[end]
                - if delta == 0. {
                    edge.abs()
                } else {
                    edge * edge / (delta + delta.hypot(edge).copysign(delta))
                };
            let (mut x, mut z) = (d[start] - shift, e[start]);
            for k in start..end {
                let swap = z.abs() >= x.abs();
                let (large, small) = if swap { (z, x) } else { (x, z) };
                if large == 0. {
                    break;
                }
                let ratio = small / large;
                let major = (1. + ratio * ratio).sqrt().recip().copysign(large);
                let minor = major * ratio;
                let (c, s) = if swap { (minor, major) } else { (major, minor) };
                let (a, b, h) = (d[k], e[k], d[k + 1]);
                d[k] = c * (c * a + s * b) + s * (c * b + s * h);
                d[k + 1] = -s * (c * b - s * a) + c * (c * h - s * b);
                e[k] = c * (c * b - s * a) + s * (c * h - s * b);
                if k > start {
                    e[k - 1] = c * x + s * z;
                }
                x = e[k];
                if k + 1 < end {
                    z = s * e[k + 1];
                    e[k + 1] *= c;
                }
                let (c, s) = unit_rotation(c, s);
                rotate(&mut rows, k, k + 1, c, s);
            }
        }
        // Recompute residuals from the original tensor. Small-angle Jacobi
        // rotations refine the QR frame without flipping either axis.
        let [a, b, c] = self.diag;
        let [xy, xz, yz] = self.off;
        let tensor = [[a, xy, xz], [xy, b, yz], [xz, yz, c]];
        let apply = |v| tensor.map(|row| vec3::dot(row, v));
        let tolerance = 4. * F::EPSILON * (a + b + c);
        for _ in 0..8 {
            let mut changed = false;
            for (i, j) in [(0, 1), (0, 2), (1, 2)] {
                let (u, v) = (rows[i], rows[j]);
                let au = apply(u);
                let residual = vec3::dot(au, v);
                if residual.abs() <= tolerance {
                    continue;
                }
                let av = apply(v);
                let diff = (vec3::dot(au, u) - vec3::dot(av, v)) * 0.5;
                let tangent = residual / (diff + diff.hypot(residual).copysign(diff));
                let cos = (1. + tangent * tangent).sqrt().recip();
                let sin = tangent * cos;
                rotate(&mut rows, i, j, cos, sin);
                changed = true;
            }
            if !changed {
                break;
            }
        }
        let mut d = rows.map(|u| vec3::dot(apply(u), u));
        for i in 0..2 {
            let mut least = i;
            for j in i + 1..3 {
                if d[j] < d[least] {
                    least = j;
                }
            }
            d.swap(i, least);
            rows.swap(i, least);
        }
        rows
    }
}

// Keep the accumulated frame orthonormal to double precision.
fn unit_rotation(c: f32, s: f32) -> (F, F) {
    let (c, s) = (F::from(c), F::from(s));
    let norm = (c * c + s * s).sqrt();
    (c / norm, s / norm)
}

#[cfg(test)]
mod tests {
    use super::*;
    use molrs::op::{eigh_sym_3x3, vec3};

    #[test]
    fn signed_axes_at_shift_and_deflation_boundaries() {
        // Equal yz-block diagonals after reflection in exact arithmetic.
        // The scaled QR shift selects the upper root. The largest moment
        // exceeds 40, so its eigenvector has opposite x and z signs.
        let tied = Inertia {
            diag: [21., 33., 40.],
            off: [5., -5., 0.],
            scale: 1.,
        };
        let z = tied.axes()[2];
        assert!(z[0] > 0. && z[2] < 0.);

        // After one QR step the trailing edge rounds below the deflation
        // threshold. An extra shift reverses the two lower axes.
        let near = Inertia {
            diag: [32., 44., 32.],
            off: [-1., -3., -4.],
            scale: 1.,
        };
        let x = near.axes()[0];
        assert!(x.into_iter().all(|v| v > 0.));
    }

    #[test]
    fn perpendicular_bond_lies_on_the_polar_axis() {
        let pole = [-1., 0., 1.];
        let mut inertia = Inertia::default();
        for v in [[1., 2., 1.], pole, [-3., 1., -3.], [-1., -4., -1.]] {
            inertia.add(v);
        }
        // The other three bonds are perpendicular to the pole, giving it
        // moment 6 + 19 + 18 = 43. Both transverse components vanish.
        let [x, y, z] = inertia.axes();
        assert!(vec3::dot(x, pole).abs() < 1e-14);
        assert!(vec3::dot(y, pole).abs() < 1e-14);
        assert!((vec3::dot(z, pole).abs() - 2_f64.sqrt()).abs() < 1e-14);
    }

    #[test]
    fn cancelling_xz_preserves_the_signed_frame() {
        let bonds = [[-2., -2., 3.], [3., -1., 3.], [-1., 3., -3.], [3., 1., -2.]];
        for factor in [1., 2.0_f64.powi(600), 2.0_f64.powi(-600)] {
            let mut inertia = Inertia::default();
            for bond in bonds {
                inertia.add(bond.map(|x| factor * x));
            }
            // I_xz = 6 - 9 - 3 + 6. The third bond projects onto positive x.
            assert_eq!(inertia.off[1], 0.);
            assert!(vec3::dot(inertia.axes()[0], bonds[2]) > 0.);
        }
    }

    #[test]
    fn principal_axes_diagonalize_the_tensor() {
        let mut inertia = Inertia::default();
        assert_eq!(
            inertia.clone().axes(),
            [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]
        );
        for v in [[1., 2., 3.], [0., 1., -2.], [3., -1., 0.]] {
            inertia.add(v);
        }
        let [a, b, c] = inertia.diag;
        let [x, y, z] = inertia.off;
        let tensor = [[a, x, y], [x, b, z], [y, z, c]];
        let (values, columns) = eigh_sym_3x3(&tensor);
        for (i, axis) in inertia.axes().into_iter().enumerate() {
            let reference = columns.map(|row| row[2 - i]);
            assert!((vec3::dot(axis, reference).abs() - 1.).abs() < 1e-13);
            for j in 0..3 {
                assert!((vec3::dot(tensor[j], axis) - values[2 - i] * axis[j]).abs() < 1e-13);
            }
        }
    }
}
