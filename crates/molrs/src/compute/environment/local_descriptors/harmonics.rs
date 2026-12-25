use molrs::core::Complex;
use molrs::op::{F, Vec3};

/// Normalized associated Legendre recurrence, grouped by nonnegative order.
/// Each column starts with the diagonal multiplier and then (a_lm, b_lm).
pub(super) struct Bands {
    factors: Vec<Vec<(F, F)>>,
}

impl Bands {
    pub(super) fn new(limit: usize) -> Self {
        let factors = (0..=limit)
            .map(|m| {
                let order = m as F;
                let mut column = Vec::with_capacity(limit - m + 1);
                column.push((
                    if m == 0 {
                        molrs::core::ylm_normalization(0, 0)
                    } else {
                        -((2. * order + 1.) / (2. * order)).sqrt()
                    },
                    0.,
                ));
                let mut b = 0.;
                for l in m + 1..=limit {
                    let degree = l as F;
                    let a =
                        ((4. * degree * degree - 1.) / (degree * degree - order * order)).sqrt();
                    column.push((a, b));
                    b = a.recip();
                }
                column
            })
            .collect();
        Self { factors }
    }

    pub(super) fn write(&self, [x, y, z]: Vec3, row: &mut [F]) {
        let w = Complex::new(x, y);
        let mut diagonal = Complex::new(1., 0.);
        for (m, column) in self.factors.iter().enumerate() {
            if m > 0 {
                diagonal = diagonal * w;
            }
            diagonal = diagonal * column[0].0;
            let mut prev = Complex::ZERO;
            let mut value = diagonal;
            for (offset, &(a, b)) in column.iter().enumerate() {
                let l = m + offset;
                if offset > 0 {
                    (prev, value) = (value, (value * z - prev * b) * a);
                }
                let center = l * (l + 1);
                let pos = 2 * (center + m);
                row[pos] = value.re;
                row[pos + 1] = value.im;
                if m != 0 {
                    let neg = 2 * (center - m);
                    let sign = if m % 2 == 0 { 1. } else { -1. };
                    row[neg] = sign * value.re;
                    row[neg + 1] = -sign * value.im;
                }
            }
        }
    }
}
