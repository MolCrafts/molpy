//! Minimum images for independent Cartesian axes.

use crate::core::SimBox;
use crate::op::Vec3;

pub(super) struct DiagonalImage {
    lengths: Vec3,
    inverse: Vec3,
}

impl DiagonalImage {
    pub(super) fn new(cell: &SimBox) -> Option<Self> {
        // BoxKind tolerates small tilts. Independent rounding requires exact zeros.
        let [[x, 0.0, 0.0], [0.0, y, 0.0], [0.0, 0.0, z]] = cell.matrix() else {
            return None;
        };
        let lengths = [x, y, z];
        let pbc = cell.pbc();
        let inverse = std::array::from_fn(|i| if pbc[i] { 1.0 / lengths[i] } else { 0.0 });
        Some(Self { lengths, inverse })
    }

    #[inline]
    pub(super) fn apply(&self, dr: Vec3) -> Vec3 {
        std::array::from_fn(|i| dr[i] - (dr[i] * self.inverse[i]).round() * self.lengths[i])
    }
}
