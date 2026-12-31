//! Minimum images for pair distances and torsion arms.

use crate::core::SimBox;
use crate::op::Vec3;

pub(super) enum Image<'a> {
    Free,
    Diagonal { lengths: Vec3, inverse: Vec3 },
    General(&'a SimBox),
}

impl<'a> Image<'a> {
    pub(super) fn new(cell: Option<&'a SimBox>) -> Self {
        let Some(cell) = cell.filter(|b| !b.is_free()) else {
            return Self::Free;
        };
        // BoxKind tolerates small tilts. Independent rounding requires exact zeros.
        let [[x, 0.0, 0.0], [0.0, y, 0.0], [0.0, 0.0, z]] = cell.matrix() else {
            return Self::General(cell);
        };
        let lengths = [x, y, z];
        let pbc = cell.pbc();
        let inverse = std::array::from_fn(|i| if pbc[i] { 1.0 / lengths[i] } else { 0.0 });
        Self::Diagonal { lengths, inverse }
    }

    #[inline]
    pub(super) fn apply(&self, dr: Vec3) -> Vec3 {
        match self {
            Self::Free => dr,
            Self::Diagonal { lengths, inverse } => {
                std::array::from_fn(|i| dr[i] - (dr[i] * inverse[i]).round() * lengths[i])
            }
            Self::General(cell) => cell.mic().apply(dr),
        }
    }
}
