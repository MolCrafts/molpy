//! Trajectory RMSD with one common rigid fit per frame.
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, ArrayView3};

use super::guards::require_finite;
use crate::compute::{Compute, ComputeError};
use crate::op::vec3::{dot, sub};
use crate::op::{DEFAULT_GAP_TOL, F, Freedom, Vec3, superpose, to_vec3, transform_point};

/// Fit each frame to a reference and measure groups without refitting.
/// Coordinates must be whole and consistently imaged.
///
/// ```
/// use molrs::compute::{Compute, Rmsd, RmsdInput};
/// use ndarray::{array, Axis};
/// let r = array![[0.,0.,0.], [1.,0.,0.], [0.,1.,0.]];
/// let out = Rmsd::new().compute(RmsdInput {
///     positions: r.view().insert_axis(Axis(0)), reference: r.view(),
///     fit: &[0,1,2], groups: &[vec![2]], weights: None, group_weights: None,
/// }).unwrap();
/// assert_eq!(out.groups[[0,0]], 0.);
/// ```
#[derive(Debug, Clone, Copy, Default)]
pub struct Rmsd;

/// Atom indices address the same rows in both coordinate arrays.
#[derive(Clone, Copy)]
pub struct RmsdInput<'a> {
    /// Mobile frames × atoms × 3.
    pub positions: ArrayView3<'a, F>,
    /// Reference atoms × 3.
    pub reference: ArrayView2<'a, F>,
    /// Ordered fitting indices, sufficient to determine a unique rotation.
    pub fit: &'a [usize],
    /// Ordered reporting groups, possibly overlapping.
    pub groups: &'a [Vec<usize>],
    /// Nonnegative weights in fitting order, uniform if omitted.
    pub weights: Option<ArrayView1<'a, F>>,
    /// Nonnegative weights concatenated in group order, uniform if omitted.
    pub group_weights: Option<ArrayView1<'a, F>>,
}

/// RMSDs in the input length unit.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct RmsdResult {
    /// Minimum weighted RMSD for each frame.
    pub fitted: Array1<F>,
    /// Frames × reporting groups after the common transform.
    pub groups: Array2<F>,
}

impl Rmsd {
    /// Configure a trajectory fit.
    pub fn new() -> Self {
        Self
    }
}

fn weights(
    values: Option<ArrayView1<'_, F>>,
    n: usize,
    field: &'static str,
) -> Result<Vec<F>, ComputeError> {
    let Some(values) = values else {
        return Ok(vec![1.; n]);
    };
    if values.len() != n {
        return Err(ComputeError::DimensionMismatch {
            expected: n,
            got: values.len(),
            what: field,
        });
    }
    require_finite(values.iter(), field)?;
    if let Some(w) = values.iter().find(|&&w| w < 0.) {
        return Err(ComputeError::OutOfRange {
            field,
            value: w.to_string(),
        });
    }
    Ok(values.to_vec())
}

// Scale each selection independently before forming moments or squared residuals.
fn normalize(weights: &mut [F], field: &'static str) -> Result<(), ComputeError> {
    let total = weights.iter().sum::<F>();
    if !total.is_finite() || total == 0. {
        return Err(ComputeError::OutOfRange {
            field,
            value: format!("invalid weight total {total}"),
        });
    }
    for w in weights {
        *w /= total;
    }
    Ok(())
}

#[inline]
fn checked_point(
    row: ArrayView1<'_, F>,
    where_: &'static str,
    i: usize,
) -> Result<Vec3, ComputeError> {
    let p = to_vec3(row);
    require_finite(&p, where_).map_err(|mut error| {
        if let ComputeError::NonFinite { index, .. } = &mut error {
            *index += 3 * i;
        }
        error
    })?;
    Ok(p)
}

impl Compute for Rmsd {
    type Input<'a> = RmsdInput<'a>;
    type Output = RmsdResult;

    fn compute(&self, input: RmsdInput<'_>) -> Result<RmsdResult, ComputeError> {
        let (frames, n, d) = input.positions.dim();
        if frames == 0 || d != 3 || input.reference.dim() != (n, 3) {
            return Err(ComputeError::BadShape {
                expected: "positions (T,N,3), reference (N,3), T > 0".into(),
                got: format!("{:?}, {:?}", input.positions.dim(), input.reference.dim()),
            });
        }
        if input.fit.is_empty() || input.groups.is_empty() || input.groups.iter().any(Vec::is_empty)
        {
            return Err(ComputeError::BadShape {
                expected: "nonempty fit and reporting groups".into(),
                got: "empty selection".into(),
            });
        }
        let reference = |&i: &usize| {
            if i >= n {
                return Err(ComputeError::OutOfRange {
                    field: "atom index",
                    value: i.to_string(),
                });
            }
            checked_point(input.reference.row(i), "reference", i)
        };
        let template = input
            .fit
            .iter()
            .map(reference)
            .collect::<Result<Vec<_>, _>>()?;
        let mut fit_weights = weights(input.weights, input.fit.len(), "weights")?;
        normalize(&mut fit_weights, "weights")?;
        let n_members = input.groups.iter().map(Vec::len).sum();
        let mut group_weights = weights(input.group_weights, n_members, "group_weights")?;
        let mut remaining = group_weights.as_mut_slice();
        let mut reports = Vec::with_capacity(input.groups.len());
        for group in input.groups {
            let (w, rest) = remaining.split_at_mut(group.len());
            remaining = rest;
            normalize(w, "group_weights")?;
            let points = group.iter().map(reference).collect::<Result<Vec<_>, _>>()?;
            reports.push((group, points, &*w));
        }

        let mut mobile = vec![[0.; 3]; input.fit.len()];
        let mut fitted = Array1::zeros(frames);
        let mut groups = Array2::zeros((frames, reports.len()));
        for (t, frame) in input.positions.outer_iter().enumerate() {
            let point = |i| checked_point(frame.row(i), "positions", t * n + i);
            for (p, &i) in mobile.iter_mut().zip(input.fit) {
                *p = point(i)?;
            }
            let fit =
                superpose(&mobile, &template, &fit_weights, DEFAULT_GAP_TOL).map_err(|e| {
                    ComputeError::OutOfRange {
                        field: "fit",
                        value: e.to_string(),
                    }
                })?;
            if fit.freedom != Freedom::Unique {
                return Err(ComputeError::OutOfRange {
                    field: "fit",
                    value: format!("undetermined rotation in frame {t}"),
                });
            }
            fitted[t] = fit.rmsd;
            for (g, (indices, reference, w)) in reports.iter().enumerate() {
                let mut residual = 0.;
                for ((&i, &r), &weight) in indices.iter().zip(reference).zip(*w) {
                    let delta = sub(transform_point(&fit.rigid, point(i)?), r);
                    residual += weight * dot(delta, delta);
                }
                groups[[t, g]] = residual.sqrt();
            }
        }
        require_finite(&fitted, "fitted")?;
        require_finite(&groups, "groups")?;
        Ok(RmsdResult { fitted, groups })
    }
}

crate::compute::spec::compute_spec! {
    Rmsd as "Rmsd";
    params |s| {}
    inputs {
        positions: Trajectory;
        reference: Positions;
        fit: Indices;
        groups: IndexLists;
        weights: Scalars, optional;
        group_weights: Scalars, optional;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{Axis, array};

    #[test]
    fn one_rotation_preserves_reporting_displacements() {
        let reference = array![
            [0., 0., 0.],
            [1., 0., 0.],
            [0., 1., 0.],
            [2., 0., 0.],
            [3., 0., 0.]
        ];
        // Rotate +90 degrees about z and translate. The reporting atoms
        // moved along the original x by (2,2), (0,0), then (1,3).
        let mut positions = ndarray::Array3::from_shape_fn((3, 5, 3), |(_, i, k)| {
            [4. - reference[[i, 1]], 6. + reference[[i, 0]], 8.][k]
        });
        for (t, shifts) in [[2., 2.], [0., 0.], [1., 3.]].iter().enumerate() {
            for (j, &dx) in shifts.iter().enumerate() {
                positions[[t, 3 + j, 1]] += dx;
            }
        }
        let expected = array![
            [2., 2., 2_f64.sqrt()],
            [0., 0., 0.],
            [7_f64.sqrt(), 1., 3. / 2_f64.sqrt()]
        ];
        for scale in [1., 1e200, 1e-300] {
            let out = Rmsd::new()
                .compute(RmsdInput {
                    positions: positions.view(),
                    reference: reference.view(),
                    fit: &[2, 0, 1],
                    groups: &[vec![4, 3], vec![3], vec![0, 4]],
                    weights: Some(array![scale, 2. * scale, 3. * scale].view()),
                    group_weights: Some(array![3. * scale, scale, 1e308, 1., 1.].view()),
                })
                .unwrap();
            assert!(out.fitted.iter().all(|&v| v < 1e-12));
            assert!((&out.groups - &expected).iter().all(|v| v.abs() < 1e-12));
        }
    }

    #[test]
    fn invalid_selections_and_undefined_rotations_fail() {
        let r = array![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [F::NAN, 0., 0.]];
        let input = RmsdInput {
            positions: r.view().insert_axis(Axis(0)),
            reference: r.view(),
            fit: &[0, 1, 2],
            groups: &[vec![0]],
            weights: None,
            group_weights: None,
        };
        assert_eq!(Rmsd::new().compute(input).unwrap().fitted[0], 0.);
        let selected = RmsdInput {
            groups: &[vec![3]],
            ..input
        };
        assert!(matches!(
            Rmsd::new().compute(selected),
            Err(ComputeError::NonFinite {
                where_: "reference",
                index: 9
            })
        ));
        let mut reference = r.clone();
        reference[[3, 0]] = 0.;
        let mut positions = ndarray::stack![Axis(0), reference, reference];
        positions[[1, 3, 2]] = F::INFINITY;
        assert!(matches!(
            Rmsd::new().compute(RmsdInput {
                positions: positions.view(),
                reference: reference.view(),
                ..selected
            }),
            Err(ComputeError::NonFinite {
                where_: "positions",
                index: 23
            })
        ));
        for bad in [
            RmsdInput {
                fit: &[0, 1],
                ..input
            },
            RmsdInput { fit: &[], ..input },
            RmsdInput {
                fit: &[0, 1, 4],
                ..input
            },
            RmsdInput {
                groups: &[],
                ..input
            },
            RmsdInput {
                groups: &[vec![]],
                ..input
            },
            RmsdInput {
                groups: &[vec![4]],
                ..input
            },
            RmsdInput {
                weights: Some(array![1., 0., 1.].view()),
                ..input
            },
            RmsdInput {
                weights: Some(Array1::from_elem(3, F::MAX).view()),
                ..input
            },
            RmsdInput {
                group_weights: Some(array![0.].view()),
                ..input
            },
            RmsdInput {
                group_weights: Some(array![-1.].view()),
                ..input
            },
            RmsdInput {
                group_weights: Some(array![F::INFINITY].view()),
                ..input
            },
        ] {
            assert!(Rmsd::new().compute(bad).is_err());
        }
    }
}
