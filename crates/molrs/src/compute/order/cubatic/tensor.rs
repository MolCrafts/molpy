//! Symmetric rank-four tensors. Group terms by total degree in y and z,
//! then by degree in z. The same order is used for expansion and contraction.

use molrs::op::{F, Quat, quat_to_matrix};
use ndarray::Array4;

const MULTIPLICITY: [F; 15] = [
    1., 4., 4., 6., 12., 6., 4., 12., 12., 4., 1., 4., 6., 4., 1.,
];
const ISOTROPIC: [F; 15] = [
    1.2, 0., 0., 0.4, 0., 0.4, 0., 0., 0., 0., 1.2, 0., 0.4, 0., 1.2,
];

pub(super) struct Tensor([F; 15]);

impl Tensor {
    /// Sum the fourth powers of the three columns of the rotation.
    fn moment(q: Quat) -> [F; 15] {
        let r = quat_to_matrix(q);
        let mut sum = [0.; 15];
        for a in 0..3 {
            let [x, y, z] = r.map(|row| row[a]);
            let (xx, yy, zz, xy, xz, yz) = (x * x, y * y, z * z, x * y, x * z, y * z);
            let terms = [
                xx * xx,
                xx * xy,
                xx * xz,
                xx * yy,
                xx * yz,
                xx * zz,
                xy * yy,
                xz * yy,
                xy * zz,
                xz * zz,
                yy * yy,
                yy * yz,
                yy * zz,
                yz * zz,
                zz * zz,
            ];
            for (v, term) in sum.iter_mut().zip(terms) {
                *v += term;
            }
        }
        sum
    }

    pub(super) fn mean(frames: &[Quat]) -> Self {
        let mut sum = [0.; 15];
        for &q in frames {
            for (v, term) in sum.iter_mut().zip(Self::moment(q)) {
                *v += term;
            }
        }
        let scale = 2. / frames.len() as F;
        Self(std::array::from_fn(|i| scale * sum[i] - ISOTROPIC[i]))
    }

    pub(super) fn expanded(&self) -> Array4<F> {
        Array4::from_shape_fn([3; 4], |(i, j, k, l)| {
            let indices = [i, j, k, l];
            let degree = indices.iter().filter(|&&a| a != 0).count();
            let z = indices.iter().filter(|&&a| a == 2).count();
            self.0[degree * (degree + 1) / 2 + z]
        })
    }

    /// S = (2 G:H - G:G) / (24/5). Fold the constant part of H and
    /// permutation counts into the coefficients once per snapshot.
    pub(super) fn objective(&self) -> impl Fn(Quat) -> F {
        let mut weights = [0.; 15];
        let mut offset = 0.;
        for (i, &g) in self.0.iter().enumerate() {
            let w = MULTIPLICITY[i] * g / 4.8;
            offset -= w * (g + 2. * ISOTROPIC[i]);
            weights[i] = 4. * w;
        }
        move |q| {
            let terms = Self::moment(q);
            // Roundoff in the expanded square can exceed the exact upper bound.
            let score = offset + weights.iter().zip(terms).map(|(w, t)| w * t).sum::<F>();
            score.min(1.)
        }
    }
}
