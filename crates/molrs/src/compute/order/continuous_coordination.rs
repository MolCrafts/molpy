//! Continuous coordination from individual Voronoi facet pyramids.

use crate::compute::{Compute, ComputeError, ParamValue, VoronoiCells};
use molrs::op::F;
use ndarray::Array2;

/// Continuous coordination as in freud 3.6.1, order/ContinuousCoordination.cc.
///
/// Each of k faces contributes its signed pyramid volume divided by the
/// supplied cell volume. Ordinary cells use the bisector height r/2.
/// Radical cells use their actual plane heights and require positive fractions.
#[derive(Debug, Clone)]
pub struct ContinuousCoordination {
    powers: Vec<F>,
    compute_log: bool,
    compute_exp: bool,
}

/// The individual faces (including periodic images) of one tessellation.
#[derive(Debug, Clone, Copy)]
pub struct ContinuousCoordinationInput<'a> {
    /// One cell per generator.
    pub cells: &'a VoronoiCells,
}

impl ContinuousCoordination {
    const DEFAULT_POWERS: [F; 1] = [2.0];
    const DEFAULT_LOG: bool = true;
    const DEFAULT_EXP: bool = true;

    /// Request powers in order (default `[2]`), then log and exp (both on by default).
    ///
    /// # Errors
    /// Rejects nonfinite powers.
    pub fn new(
        powers: Option<Vec<F>>,
        compute_log: Option<bool>,
        compute_exp: Option<bool>,
    ) -> Result<Self, ComputeError> {
        let powers = powers.unwrap_or_else(|| Self::DEFAULT_POWERS.to_vec());
        if let Some(index) = powers.iter().position(|p| !p.is_finite()) {
            return Err(ComputeError::NonFinite {
                where_: "powers",
                index,
            });
        }
        Ok(Self {
            powers,
            compute_log: compute_log.unwrap_or(Self::DEFAULT_LOG),
            compute_exp: compute_exp.unwrap_or(Self::DEFAULT_EXP),
        })
    }

    fn row(&self, cells: &VoronoiCells, i: usize, row: &mut [F]) -> Result<(), ComputeError> {
        let faces = &cells.faces[i];
        let volume = cells.volumes[i];
        let k = faces.len() as F;
        if !volume.is_finite()
            || volume <= 0.0
            || faces.is_empty()
            || (self.compute_log && faces.len() == 1)
        {
            return Err(ComputeError::OutOfRange {
                field: "Voronoi cell",
                value: format!("cell {i}: volume {volume}, {} faces", faces.len()),
            });
        }
        let inv_volume = volume.recip();
        let mean = k.recip();
        let mut log = 0.0;
        let mut exp = 0.0;
        let (powers, extra) = row.split_at_mut(self.powers.len());
        for face in faces {
            let f = face.pyramid_volume * inv_volume;
            if !f.is_finite() || f <= 0.0 {
                return Err(ComputeError::OutOfRange {
                    field: "pyramid fraction",
                    value: format!("cell {i}: {f}"),
                });
            }
            // k² / sum((k f)^m) avoids raising both k and 1/f to large powers.
            let scaled = k * f;
            for (sum, &m) in powers.iter_mut().zip(&self.powers) {
                *sum += match m {
                    0.0 => 1.0,
                    1.0 => scaled,
                    2.0 => scaled * scaled,
                    4.0 => scaled.powi(4),
                    -1.0 => scaled.recip(),
                    0.5 => scaled.sqrt(),
                    _ => scaled.powf(m),
                };
            }
            if self.compute_log {
                log -= f.ln();
            }
            if self.compute_exp {
                exp += (f - mean).exp();
            }
        }
        for sum in powers {
            *sum = k * k / *sum;
        }
        if self.compute_log {
            extra[0] = log / k.ln();
        }
        if self.compute_exp {
            extra[usize::from(self.compute_log)] = exp;
        }
        if row.iter().any(|x| !x.is_finite()) || row[..self.powers.len()].contains(&0.0) {
            return Err(ComputeError::OutOfRange {
                field: "coordination",
                value: format!("unrepresentable result for cell {i}"),
            });
        }
        Ok(())
    }
}

impl Compute for ContinuousCoordination {
    type Input<'a> = ContinuousCoordinationInput<'a>;
    type Output = ContinuousCoordinationResult;

    /// # Errors
    /// Refuses inconsistent cells, nonpositive volumes or fractions, missing
    /// faces, logarithmic coordination with fewer than two faces, and overflow.
    fn compute(
        &self,
        input: ContinuousCoordinationInput<'_>,
    ) -> Result<Self::Output, ComputeError> {
        let cells = input.cells;
        if cells.len() != cells.faces.len() {
            return Err(ComputeError::DimensionMismatch {
                what: "cell face rows",
                expected: cells.len(),
                got: cells.faces.len(),
            });
        }
        let width =
            self.powers.len() + usize::from(self.compute_log) + usize::from(self.compute_exp);
        let mut coord = Array2::zeros((cells.len(), width));
        #[cfg(feature = "rayon")]
        if width > 0 && cells.len() >= 1024 && rayon::current_num_threads() > 1 {
            use rayon::prelude::*;
            coord
                .as_slice_mut()
                .expect("standard layout")
                .par_chunks_mut(width)
                .enumerate()
                .try_for_each(|(i, row)| self.row(cells, i, row))?;
            return Ok(ContinuousCoordinationResult { coord });
        }
        for (i, mut row) in coord.outer_iter_mut().enumerate() {
            self.row(cells, i, row.as_slice_mut().expect("standard layout"))?;
        }
        Ok(ContinuousCoordinationResult { coord })
    }
}

/// One snapshot's continuous coordination numbers.
#[derive(Debug, Clone, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct ContinuousCoordinationResult {
    /// Particle rows, power columns in request order followed by enabled log and exp.
    pub coord: Array2<F>,
}

crate::compute::spec::compute_spec! {
    ContinuousCoordination as "ContinuousCoordination";
    params |s| {
        powers: FloatList = ParamValue::FloatList(ContinuousCoordination::DEFAULT_POWERS.to_vec()) => ParamValue::FloatList(s.powers.clone());
        compute_log: Bool = ContinuousCoordination::DEFAULT_LOG => s.compute_log;
        compute_exp: Bool = ContinuousCoordination::DEFAULT_EXP => s.compute_exp;
    }
    inputs {
        cells: Upstream("VoronoiCells");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn isolated_generator_counts_its_own_periodic_images() {
        let cells = VoronoiCells::from_faces(
            array![1.].view(),
            array![0, 4].view(),
            array![0, 0, 0, 0].view(),
            array![1., 1., 1., 1.].view(),
            array![1., 1., 1., 1.].view(),
            2,
        )
        .unwrap();
        let result = ContinuousCoordination::new(None, None, None)
            .unwrap()
            .compute(ContinuousCoordinationInput { cells: &cells })
            .unwrap();
        assert_eq!(result.coord, array![[4., 4., 4.]]);
    }

    #[test]
    fn equivalent_cells_count_each_directed_face_at_power_zero() {
        // Two unit squares in a periodic 2 × 1 rectangle. Each sees two
        // images of the other generator and two of itself.
        let cells = VoronoiCells::from_faces(
            array![1., 1.].view(),
            array![0, 4, 8].view(),
            array![1, 1, 0, 0, 0, 0, 1, 1].view(),
            (&[1.; 8][..]).into(),
            (&[1.; 8][..]).into(),
            2,
        )
        .unwrap();
        let result = ContinuousCoordination::new(Some(vec![0., -1.]), None, None)
            .unwrap()
            .compute(ContinuousCoordinationInput { cells: &cells })
            .unwrap();
        assert_eq!(result.coord, array![[4., 4., 4., 4.], [4., 4., 4., 4.]]);
    }

    #[test]
    fn nonfinite_powers_are_rejected_at_their_index() {
        for power in [F::NEG_INFINITY, F::INFINITY, F::NAN] {
            assert!(matches!(
                ContinuousCoordination::new(Some(vec![-1., power]), None, None),
                Err(ComputeError::NonFinite {
                    where_: "powers",
                    index: 1
                })
            ));
        }
    }

    #[test]
    fn image_pyramids_give_distinct_indices() {
        let cells = VoronoiCells::from_faces(
            array![32.].view(),
            array![0, 6].view(),
            array![0, 0, 0, 0, 0, 0].view(),
            array![8., 8., 8., 8., 16., 16.].view(),
            array![4., 4., 4., 4., 1., 3.].view(),
            3,
        )
        .unwrap();
        let calc =
            ContinuousCoordination::new(Some(vec![2., 4., 0., 1., -1., 0.5, 2.]), None, None)
                .unwrap();
        let result = calc
            .compute(ContinuousCoordinationInput { cells: &cells })
            .unwrap();
        // k f equals 1 four times, 1/2 and 3/2.
        let expected = [
            72. / 13.,
            36. / (4. + 82. / 16.),
            6.,
            6.,
            36. / (6. + 2. / 3.),
            36. / (4. + 0.5_f64.sqrt() + 1.5_f64.sqrt()),
            72. / 13.,
            6. - 0.75_f64.ln() / 6_f64.ln(),
            4. + (-1_f64 / 12.).exp() + (1_f64 / 12.).exp(),
        ];
        assert_eq!(result.coord.dim(), (1, expected.len()));
        for (&got, want) in result.coord.iter().zip(expected) {
            assert!((got - want).abs() < 1e-12, "{got} vs {want}");
        }
    }

    #[test]
    fn supplied_volume_and_undefined_cells() {
        let mut cells = VoronoiCells::from_faces(
            array![2.].view(),
            array![0, 1].view(),
            array![0].view(),
            array![2.].view(),
            array![2.].view(),
            2,
        )
        .unwrap();
        let calc = ContinuousCoordination::new(Some(vec![1.]), Some(false), Some(false)).unwrap();
        assert_eq!(
            calc.compute(ContinuousCoordinationInput { cells: &cells })
                .unwrap()
                .coord[[0, 0]],
            2.
        );
        assert!(
            ContinuousCoordination::new(None, None, None)
                .unwrap()
                .compute(ContinuousCoordinationInput { cells: &cells })
                .is_err()
        );
        cells.faces[0][0].pyramid_volume = -1.;
        assert!(
            calc.compute(ContinuousCoordinationInput { cells: &cells })
                .is_err()
        );
        cells.faces[0].clear();
        assert!(
            calc.compute(ContinuousCoordinationInput { cells: &cells })
                .is_err()
        );
        cells.faces.clear();
        assert!(
            calc.compute(ContinuousCoordinationInput { cells: &cells })
                .is_err()
        );
    }
}
