//! Dense class indices and averages for sets of equivalent atoms.

use super::MolRsError;
use crate::op::F;
use ndarray::Array2;

/// An assignment of atom rows to classes, ordered by increasing input label.
///
/// A label names a class, not an atom handle or a unique atom map. Labels may
/// repeat and need not be consecutive. The representation takes space linear
/// in the atom count, independently of the largest label.
///
/// ```
/// use molrs::core::AtomPartition;
/// let groups = AtomPartition::new(&[8, 1, 1]).unwrap();
/// assert_eq!(groups.indices(), [1, 0, 0]);
/// assert_eq!(groups.means(&[-0.8, 0.3, 0.5]).unwrap(), [0.4, -0.8]);
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AtomPartition {
    labels: Vec<i64>,
    indices: Vec<usize>,
    first_rows: Vec<usize>,
    counts: Vec<usize>,
}

impl AtomPartition {
    /// Group rows with identical integer labels.
    ///
    /// # Errors
    /// A label is negative.
    pub fn new(input: &[i64]) -> Result<Self, MolRsError> {
        if input.iter().any(|&x| x < 0) {
            return Err(MolRsError::validation("negative atom class label"));
        }
        let mut labels = input.to_vec();
        labels.sort_unstable();
        labels.dedup();
        let mut indices = Vec::with_capacity(input.len());
        let mut first_rows = vec![0; labels.len()];
        let mut counts = vec![0; labels.len()];
        for (i, label) in input.iter().enumerate() {
            let c = labels.binary_search(label).expect("label came from input");
            if counts[c] == 0 {
                first_rows[c] = i;
            }
            counts[c] += 1;
            indices.push(c);
        }
        Ok(Self {
            labels,
            indices,
            first_rows,
            counts,
        })
    }

    /// Number of input rows.
    pub fn n_atoms(&self) -> usize {
        self.indices.len()
    }

    /// Number of distinct labels.
    pub fn n_classes(&self) -> usize {
        self.labels.len()
    }

    /// The original label of each class in ascending order.
    pub fn labels(&self) -> &[i64] {
        &self.labels
    }

    /// Zero-based class index of each input row.
    pub fn indices(&self) -> &[usize] {
        &self.indices
    }

    /// The first input row of each class.
    pub fn first_rows(&self) -> &[usize] {
        &self.first_rows
    }

    /// Number of atoms in each class.
    pub fn counts(&self) -> &[usize] {
        &self.counts
    }

    /// One column per class with a one at every row in the class and zeros elsewhere.
    pub fn membership_matrix(&self) -> Array2<F> {
        let mut out = Array2::zeros((self.n_atoms(), self.n_classes()));
        for (i, &c) in self.indices.iter().enumerate() {
            out[[i, c]] = 1.;
        }
        out
    }

    /// Orthogonal projection onto the space of values constant within classes.
    ///
    /// This dense matrix uses quadratic storage. For a single scalar per atom
    /// use [`Self::means`] and [`Self::indices`] to keep storage linear.
    pub fn averaging_matrix(&self) -> Array2<F> {
        Array2::from_shape_fn((self.n_atoms(), self.n_atoms()), |(i, j)| {
            let c = self.indices[i];
            if self.indices[j] == c {
                1. / self.counts[c] as F
            } else {
                0.
            }
        })
    }

    /// Return a mean for each class, summing values in input order.
    ///
    /// # Errors
    /// The input length differs from the atom count or a sum is not finite.
    pub fn means(&self, values: &[F]) -> Result<Vec<F>, MolRsError> {
        if values.len() != self.n_atoms() {
            return Err(MolRsError::validation("expected one value per atom"));
        }
        let mut sums = vec![0.; self.n_classes()];
        for (&x, &c) in values.iter().zip(&self.indices) {
            sums[c] += x;
        }
        for (value, &n) in sums.iter_mut().zip(&self.counts) {
            if !value.is_finite() {
                return Err(MolRsError::validation("nonfinite atom class sum"));
            }
            *value /= n as F;
        }
        Ok(sums)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn labels_need_not_name_rows_or_be_dense() {
        let part = AtomPartition::new(&[i64::MAX, 0, i64::MAX, 12]).unwrap();
        assert_eq!(part.labels(), [0, 12, i64::MAX]);
        assert_eq!(part.indices(), [2, 0, 2, 1]);
        assert_eq!(part.first_rows(), [1, 3, 0]);
        assert_eq!(part.counts(), [1, 1, 2]);
        assert_eq!(
            part.membership_matrix(),
            array![[0., 0., 1.], [1., 0., 0.], [0., 0., 1.], [0., 1., 0.]]
        );
        let p = part.averaging_matrix();
        assert_eq!(
            p,
            array![
                [0.5, 0., 0.5, 0.],
                [0., 1., 0., 0.],
                [0.5, 0., 0.5, 0.],
                [0., 0., 0., 1.]
            ]
        );
        assert_eq!(p.dot(&p), p);
        assert_eq!(part.means(&[1., 5., 3., 4.]).unwrap(), [5., 4., 2.]);
        assert_eq!(
            part.averaging_matrix().dot(&array![1., 5., 3., 4.]),
            array![2., 5., 2., 4.]
        );
    }

    #[test]
    fn handles_empty_inputs_and_refuses_invalid_reductions() {
        let empty = AtomPartition::new(&[]).unwrap();
        assert_eq!(empty.membership_matrix().dim(), (0, 0));
        assert_eq!(empty.averaging_matrix().dim(), (0, 0));
        assert!(empty.means(&[]).unwrap().is_empty());
        assert!(AtomPartition::new(&[-1]).is_err());
        let p = AtomPartition::new(&[0, 0]).unwrap();
        assert!(p.means(&[1.]).is_err());
        assert!(p.means(&[1., F::NAN]).is_err());
        assert!(p.means(&[F::MAX, F::MAX]).is_err());
    }
}
