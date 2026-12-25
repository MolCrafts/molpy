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
            self.diag = self.diag.map(|v| v * ratio);
            self.off = self.off.map(|v| v * ratio);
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
        let mut d = self.diag;
        let [xy, xz, yz] = self.off;
        let mut e = [xy, yz];
        let mut rows = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
        if xz != 0. {
            let length = xy.hypot(xz);
            let (c, s) = (xy / length, xz / length);
            rows[1] = [0., c, s];
            rows[2] = [0., s, -c];
            let t = 2. * c * yz + s * (d[2] - d[1]);
            d[1] += s * t;
            d[2] -= s * t;
            e = [length, yz - c * t];
        }
        // The sign of a Givens rotation depends on the shift. Finish small
        // residuals with rotations close to identity, preserving the signs
        // at the reference solver's single-precision deflation threshold.
        for _ in 0..90 {
            for k in 0..2 {
                if e[k].abs() <= 2. * F::from(f32::EPSILON) * (d[k].abs() + d[k + 1].abs()) {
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
                    edge * (edge / (delta + delta.hypot(edge).copysign(delta)))
                };
            let (mut x, mut z) = (d[start] - shift, e[start]);
            for k in start..end {
                let norm = x.hypot(z);
                if norm == 0. {
                    break;
                }
                let (c, s) = (x / norm, z / norm);
                let (a, b, h) = (d[k], e[k], d[k + 1]);
                d[k] = c * (c * a + s * b) + s * (c * b + s * h);
                d[k + 1] = -s * (c * b - s * a) + c * (c * h - s * b);
                e[k] = c * (c * b - s * a) + s * (c * h - s * b);
                if k > start {
                    e[k - 1] = norm;
                }
                x = e[k];
                if k + 1 < end {
                    z = s * e[k + 1];
                    e[k + 1] *= c;
                }
                let (u, v) = (rows[k], rows[k + 1]);
                rows[k] = std::array::from_fn(|j| c * u[j] + s * v[j]);
                rows[k + 1] = std::array::from_fn(|j| c * v[j] - s * u[j]);
            }
        }
        // Recompute residuals from the original tensor. Small-angle Jacobi
        // rotations refine the QR frame without flipping either axis.
        let [a, b, c] = self.diag;
        let tensor = [[a, xy, xz], [xy, b, yz], [xz, yz, c]];
        let tolerance = 4. * F::EPSILON * (a + b + c);
        for _ in 0..8 {
            let mut changed = false;
            for (i, j) in [(0, 1), (0, 2), (1, 2)] {
                let (u, v) = (rows[i], rows[j]);
                let au = tensor.map(|r| vec3::dot(r, u));
                let residual = vec3::dot(au, v);
                if residual.abs() <= tolerance {
                    continue;
                }
                let av = tensor.map(|r| vec3::dot(r, v));
                let diff = (vec3::dot(au, u) - vec3::dot(av, v)) * 0.5;
                let tangent = residual / (diff + diff.hypot(residual).copysign(diff));
                let cos = (1. + tangent * tangent).sqrt().recip();
                let sin = tangent * cos;
                rows[i] = std::array::from_fn(|k| cos * u[k] + sin * v[k]);
                rows[j] = std::array::from_fn(|k| cos * v[k] - sin * u[k]);
                d[i] = vec3::dot(au, u) + tangent * residual;
                d[j] = vec3::dot(av, v) - tangent * residual;
                changed = true;
            }
            if !changed {
                break;
            }
        }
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

#[cfg(test)]
mod tests {
    use super::*;
    use molrs::op::{eigh_sym_3x3, vec3};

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
