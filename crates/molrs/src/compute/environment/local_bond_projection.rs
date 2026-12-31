//! Projection of neighbor bond vectors onto a set of reference directions.

use molrs::core::Neighbors;
use molrs::op::{F, quat_conj, rotate_by_quat, to_vec3, vec3};
use ndarray::{Array2, ArrayView2};

use crate::compute::{Compute, ComputeError, require_disp, require_quaternions};
use crate::op::direction;

/// Signed projections on reference vectors in lab or point coordinates.
///
/// For each directed pair `(i, j)`, express its displacement in point `j`'s
/// frame by applying the inverse rotation once. Dot that vector with each
/// supplied axis, preserving the axis length. The normalized result divides
/// only by the bond length, so it is a cosine for unit axes.
///
/// This implements the default symmetry of
/// [freud LocalBondProjection](https://github.com/glotzerlab/freud/blob/v3.6.1/freud/environment/LocalBondProjection.cc).
#[derive(Debug, Clone, Copy, Default)]
pub struct LocalBondProjection;

/// The data a [`LocalBondProjection`] analyses.
#[derive(Debug, Clone, Copy)]
pub struct LocalBondProjectionInput<'a> {
    /// One snapshot's neighbor table with the `disp` column.
    pub neighbors: &'a Neighbors,
    /// Finite, nonzero reference vectors, `n_proj × 3`.
    pub proj_vectors: ArrayView2<'a, F>,
    /// System-point orientations, quaternions `(w, x, y, z)`,
    /// `n_points × 4`; `None` projects in the lab frame.
    pub orientations: Option<ArrayView2<'a, F>>,
}

impl LocalBondProjection {
    /// No parameters — every datum is `compute` input.
    pub fn new() -> Self {
        Self
    }
}

impl Compute for LocalBondProjection {
    type Input<'a> = LocalBondProjectionInput<'a>;
    type Output = LocalBondProjectionResult;

    /// # Errors
    /// [`ComputeError::EmptyInput`] for no reference direction;
    /// [`ComputeError::BadShape`] for a table without `disp`;
    /// [`ComputeError::DimensionMismatch`] for a reference or orientation
    /// array of the wrong shape, or orientations not one per point;
    /// [`ComputeError::NonFinite`] for a non-finite axis or quaternion component;
    /// [`ComputeError::OutOfRange`] for a zero axis, zero quaternion or
    /// missing point orientation at a bond endpoint.
    fn compute(
        &self,
        input: LocalBondProjectionInput<'_>,
    ) -> Result<LocalBondProjectionResult, ComputeError> {
        let axes = input.proj_vectors;
        if axes.ncols() != 3 {
            return Err(ComputeError::DimensionMismatch {
                expected: 3,
                got: axes.ncols(),
                what: "proj_vectors",
            });
        }
        let mut refs = Vec::with_capacity(axes.nrows());
        for (k, axis) in axes.outer_iter().map(to_vec3).enumerate() {
            if let Some(c) = axis.iter().position(|v| !v.is_finite()) {
                return Err(ComputeError::NonFinite {
                    where_: "proj_vectors",
                    index: 3 * k + c,
                });
            }
            if axis == [0.0; 3] {
                return Err(ComputeError::OutOfRange {
                    field: "proj_vectors",
                    value: format!("row {k} has zero norm"),
                });
            }
            refs.push(axis);
        }
        if refs.is_empty() {
            return Err(ComputeError::EmptyInput);
        }
        let normal_axis_norms = refs.iter().all(|&axis| vec3::dot(axis, axis).is_normal());
        let nlist = input.neighbors;
        let orientations = match input.orientations {
            Some(q) => {
                let q = require_quaternions(q, "point quaternions")?;
                if q.len() != nlist.n_points() {
                    return Err(ComputeError::DimensionMismatch {
                        expected: nlist.n_points(),
                        got: q.len(),
                        what: "orientations (one per point)",
                    });
                }
                Some(q)
            }
            None => None,
        };
        let disp = require_disp(nlist)?;
        let mut projections = Array2::zeros((nlist.n_pairs(), refs.len()));
        let mut normed_projections = Array2::zeros(projections.dim());
        // Neighbors stores packed triples and both outputs are row-major.
        let bonds = disp
            .as_slice()
            .expect("packed displacements")
            .as_chunks::<3>()
            .0;
        let raw_rows = projections
            .as_slice_mut()
            .expect("row-major projections")
            .chunks_exact_mut(refs.len());
        let normed_rows = normed_projections
            .as_slice_mut()
            .expect("row-major normalized projections")
            .chunks_exact_mut(refs.len());
        for ((&bond, &point), (raw, normed)) in bonds
            .iter()
            .zip(nlist.point_indices())
            .zip(raw_rows.zip(normed_rows))
        {
            let rotation = if let Some(q) = &orientations {
                let j = point as usize;
                let &rotation = q.get(j).ok_or_else(|| ComputeError::OutOfRange {
                    field: "point index",
                    value: j.to_string(),
                })?;
                Some(quat_conj(rotation))
            } else {
                None
            };
            let project = |v, row: &mut [F]| {
                let local = rotation.map_or(v, |q| rotate_by_quat(q, v));
                for (slot, &axis) in row.iter_mut().zip(&refs) {
                    *slot = vec3::dot(local, axis);
                }
            };
            project(bond, raw);
            let squared = vec3::dot(bond, bond);
            if squared.is_normal() && normal_axis_norms {
                let length = squared.sqrt();
                for (slot, &value) in normed.iter_mut().zip(raw.iter()) {
                    *slot = value / length;
                }
            } else if let Some(unit) = direction(bond) {
                // A raw product can overflow or underflow even for a finite bond.
                project(unit, normed);
            } else {
                normed.fill(F::NAN);
            }
        }
        Ok(LocalBondProjectionResult {
            projections,
            normed_projections,
        })
    }
}

/// One snapshot's projections, both `(n_pairs, n_proj_vectors)` in table order.
#[derive(Debug, Clone, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct LocalBondProjectionResult {
    /// Signed dot products, zero for coincident points.
    pub projections: Array2<F>,
    /// Dot products divided by bond length, NaN for coincident points.
    pub normed_projections: Array2<F>,
}

crate::compute::spec::compute_spec! {
    LocalBondProjection as "LocalBondProjection";
    params |s| {}
    inputs {
        neighbors: Neighbors;
        proj_vectors: Vectors;
        orientations: Quaternions, optional;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compute::fixtures::neighbors_of;
    use crate::core::Cell;
    use molrs::core::{NeighborColumns, NeighborPair, QueryMode, SimBox};
    use ndarray::array;

    const TOL: F = 1e-12;

    /// A self-query table over `positions` in an open cube of side `box_len`.
    fn table(positions: &[[F; 3]], box_len: F, cutoff: F) -> Neighbors {
        let simbox = SimBox::new(
            Cell::Lengths([box_len; 3]),
            [0.0 as F, 0.0 as F, 0.0 as F],
            [false; 3],
        )
        .unwrap();
        neighbors_of(positions, &simbox, cutoff)
    }

    fn project(
        nl: &Neighbors,
        proj: ArrayView2<'_, F>,
        orientations: Option<ArrayView2<'_, F>>,
    ) -> Result<LocalBondProjectionResult, ComputeError> {
        LocalBondProjection::new().compute(LocalBondProjectionInput {
            neighbors: nl,
            proj_vectors: proj,
            orientations,
        })
    }

    #[test]
    fn bond_along_x_projects_to_one_on_x_axis() {
        let nl = table(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], 10.0, 1.5);
        let proj = array![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let r = &project(&nl, proj.view(), None).unwrap();
        assert_eq!(r.projections.dim(), (1, 2));
        // Bond r̂ = (1, 0, 0). Project on +x → 1, on +y → 0.
        assert!((r.projections[[0, 0]] - 1.0).abs() < TOL);
        assert!((r.projections[[0, 1]]).abs() < TOL);
    }

    #[test]
    fn rotation_changes_projection() {
        let nl = table(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], 10.0, 1.5);
        // 90° rotation about z: q = (cos(45°), 0, 0, sin(45°))
        let q = [
            std::f64::consts::FRAC_PI_4.cos(),
            0.0,
            0.0,
            std::f64::consts::FRAC_PI_4.sin(),
        ];
        // Without rotation: bond=(1,0,0) projected on +x → 1.
        // With rotation: +x ref becomes +y in lab frame → dot with (1,0,0) → 0.
        let orientations = array![[q[0], q[1], q[2], q[3]], [q[0], q[1], q[2], q[3]]];
        let proj = array![[1.0, 0.0, 0.0]];
        let r = &project(&nl, proj.view(), Some(orientations.view())).unwrap();
        assert!(r.projections[[0, 0]].abs() < 1e-12);
    }

    #[test]
    fn directed_components_preserve_scale_and_zero_bond_mask() {
        let pairs = [2.0, 0.0, -2.0, 1e200, 1e-200]
            .into_iter()
            .enumerate()
            .map(|(j, x)| NeighborPair {
                i: 0,
                j: j as u32,
                disp: [x, 0.0, 0.0],
                dist_sq: x * x,
            });
        let nl = Neighbors::from_pairs(
            pairs,
            NeighborColumns::DISP,
            QueryMode::CrossQuery {
                n_query_points: 1,
                n_points: 5,
            },
        );
        let axes = array![[3.0, 0.0, 0.0], [0.0, -2.0, 0.0]];
        let result = project(&nl, axes.view(), None).unwrap();
        assert_eq!(
            result.projections,
            array![
                [6.0, 0.0],
                [0.0, 0.0],
                [-6.0, 0.0],
                [3.0 * 1e200, 0.0],
                [3.0 * 1e-200, 0.0]
            ]
        );
        assert_eq!(result.normed_projections.row(0).to_vec(), [3.0, 0.0]);
        assert!(result.normed_projections.row(1).iter().all(|v| v.is_nan()));
        assert_eq!(result.normed_projections.row(2).to_vec(), [-3.0, 0.0]);

        // The raw product can overflow or underflow while the direction is exact.
        let axes = array![[1e200, 0.0, 0.0], [1e-200, 0.0, 0.0]];
        let result = project(&nl, axes.view(), None).unwrap();
        assert_eq!(result.projections[[3, 0]], F::INFINITY);
        assert_eq!(result.projections[[4, 1]], 0.0);
        assert_eq!(result.normed_projections[[3, 0]], 1e200);
        assert_eq!(result.normed_projections[[4, 1]], 1e-200);
    }

    #[test]
    fn empty_pairs_keep_axis_count_and_validate_axes() {
        let nl = table(&[[0.0; 3]], 10.0, 1.0);
        let result = project(&nl, Array2::eye(3).view(), None).unwrap();
        assert_eq!(result.projections.dim(), (0, 3));
        assert_eq!(result.normed_projections.dim(), (0, 3));
        assert!(matches!(
            project(&nl, array![[1.0, 2.0]].view(), None),
            Err(ComputeError::DimensionMismatch { .. })
        ));
        assert!(matches!(
            project(&nl, array![[1.0, F::INFINITY, 0.0]].view(), None),
            Err(ComputeError::NonFinite { index: 1, .. })
        ));
    }

    #[test]
    fn empty_proj_vectors_error() {
        let nl = table(&[[0.0, 0.0, 0.0]], 10.0, 1.0);
        let proj = Array2::<F>::zeros((0, 3));
        let err = project(&nl, proj.view(), None).unwrap_err();
        assert!(matches!(err, ComputeError::EmptyInput));
    }

    /// A zero reference direction used to project to 0 silently; a zero
    /// quaternion is no rotation. Both are errors now.
    #[test]
    fn zero_reference_or_quaternion_is_out_of_range() {
        let nl = table(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], 10.0, 1.5);
        let zero_ref = array![[0.0, 0.0, 0.0]];
        assert!(matches!(
            project(&nl, zero_ref.view(), None),
            Err(ComputeError::OutOfRange { .. })
        ));
        let proj = array![[1.0, 0.0, 0.0]];
        let zero_q = array![[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]];
        assert!(matches!(
            project(&nl, proj.view(), Some(zero_q.view())),
            Err(ComputeError::OutOfRange { .. })
        ));
    }

    #[test]
    fn orientations_cover_system_points() {
        let nl = Neighbors::from_pairs(
            [NeighborPair {
                i: 0,
                j: 1,
                dist_sq: 25.0,
                disp: [3.0, 4.0, 0.0],
            }],
            NeighborColumns::DISP,
            QueryMode::CrossQuery {
                n_query_points: 1,
                n_points: 2,
            },
        );
        // Point 1 rotates x to y, y to z and z to x. The local bond is (4, 0, 3).
        let q = array![[1.0, 0.0, 0.0, 0.0], [0.5, 0.5, 0.5, 0.5]];
        let axes = array![[1.0, -1.0, -2.0]];
        let result = project(&nl, axes.view(), Some(q.view())).unwrap();
        assert_eq!(result.projections, array![[-2.0]]);
        assert_eq!(result.normed_projections, array![[-0.4]]);
        let proj = array![[1.0, 0.0, 0.0]];
        let one = array![[1.0, 0.0, 0.0, 0.0]];
        assert!(matches!(
            project(&nl, proj.view(), Some(one.view())),
            Err(ComputeError::DimensionMismatch { .. })
        ));
    }
}
