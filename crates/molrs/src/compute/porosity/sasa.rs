//! Nonperiodic Shrake–Rupley solvent-accessible areas.

use std::f64::consts::PI;

use molrs::core::neighbors::Backend;
use molrs::core::{LinkCell, Points, SimBox};
use molrs::op::vec3::{dot, scale, sub};
use molrs::op::{F, Vec3};
use ndarray::{ArrayView1, ArrayView2};
#[cfg(feature = "rayon")]
use rayon::prelude::*;

use super::geometry::read_spheres;
use crate::compute::{Compute, ComputeError};

/// Sample a golden spiral on each probe-expanded sphere. Tangent points
/// remain exposed. All atoms can block the probe, regardless of selection.
///
/// ```
/// use molrs::compute::{Compute, Sasa, SasaInput};
/// use ndarray::array;
/// let result = Sasa::new(1.4, 960)?.compute(SasaInput {
///     positions: array![[0., 0., 0.]].view(), radii: array![1.7].view(),
///     residues: None, selection: None,
/// })?;
/// assert_eq!(result.n_exposed, [960]);
/// # Ok::<(), molrs::compute::ComputeError>(())
/// ```
#[derive(Debug, Clone)]
pub struct Sasa {
    probe_radius: F,
    directions: Vec<Vec3>,
}

/// One nonperiodic snapshot.
#[derive(Clone, Copy)]
pub struct SasaInput<'a> {
    /// Cartesian coordinates in Å, shape (N, 3).
    pub positions: ArrayView2<'a, F>,
    /// Van der Waals radii in Å.
    pub radii: ArrayView1<'a, F>,
    /// Dense zero-based residue indices. Omit for atom areas.
    pub residues: Option<&'a [usize]>,
    /// One flag per atom. Omit to include every atom.
    pub selection: Option<&'a [bool]>,
}

/// Areas and the atom-level observations that produced them.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct SasaResult {
    /// Area in Å² per atom or residue, −1 for groups without selected atoms.
    pub areas: Vec<F>,
    /// Output index for every atom.
    pub mapping: Vec<usize>,
    /// Exposed sample counts per atom, zero for excluded atoms.
    pub n_exposed: Vec<usize>,
    /// Atoms contributing to the areas.
    pub selection: Vec<bool>,
}

impl Sasa {
    /// Water probe radius in Å.
    pub const DEFAULT_PROBE_RADIUS: F = 1.4;
    /// Number of samples per atom by default.
    pub const DEFAULT_N_SPHERE_POINTS: usize = 960;

    /// Prepare the direction table for reuse across snapshots.
    ///
    /// # Errors
    /// Refuses negative or nonfinite probe radii and sample counts outside
    /// 1..=2²⁴ (the consecutive integer range of the spiral’s float index).
    pub fn new(probe_radius: F, n_sphere_points: usize) -> Result<Self, ComputeError> {
        if !probe_radius.is_finite() || probe_radius < 0.0 {
            return Err(ComputeError::OutOfRange {
                field: "probe_radius",
                value: probe_radius.to_string(),
            });
        }
        if !(1..=1 << 24).contains(&n_sphere_points) {
            return Err(ComputeError::OutOfRange {
                field: "n_sphere_points",
                value: n_sphere_points.to_string(),
            });
        }
        // MDTraj geometry/src/sasa.cpp generate_sphere_points rounds y, r
        // and phi to float before evaluating the trigonometry in double.
        let inc = (PI * (3.0 - 5.0_f64.sqrt())) as f32;
        let offset = (2.0 / n_sphere_points as F) as f32;
        // A Fibonacci stride gives nearly whole turns of the golden angle.
        // Near sqrt(N), both azimuth and height steps are O(1/sqrt(N)),
        // so consecutive samples often share the first blocker in exposed().
        let (mut prev, mut stride) = (0, 1);
        while stride * stride < n_sphere_points {
            (prev, stride) = (stride, prev + stride);
        }
        let mut directions = Vec::with_capacity(n_sphere_points);
        for start in 0..stride {
            for k in (start..n_sphere_points).step_by(stride) {
                let y = (F::from(k as f32 * offset) - 1.0 + F::from(offset) / 2.0) as f32;
                let r = F::from((1.0 - F::from(y * y)).sqrt() as f32);
                let (sin, cos) = F::from(k as f32 * inc).sin_cos();
                directions.push([
                    F::from((cos * r) as f32),
                    F::from(y),
                    F::from((sin * r) as f32),
                ]);
            }
        }
        Ok(Self {
            probe_radius,
            directions,
        })
    }

    // Blockers are relative to the sampled centre to avoid translating
    // each point into world coordinates.
    fn exposed(&self, radius: F, blockers: &mut [(Vec3, F)]) -> usize {
        if blockers.is_empty() {
            return self.directions.len();
        }
        let mut count = 0;
        for &u in &self.directions {
            let point = scale(u, radius);
            let blocks = |&(center, r2): &(Vec3, F)| {
                let delta = sub(point, center);
                dot(delta, delta) < r2
            };
            // Keep frequent blockers near the front as the spiral advances.
            if let Some(k) = blockers.iter().position(blocks) {
                blockers.swap(0, k);
            } else {
                count += 1;
            }
        }
        count
    }
}

impl Compute for Sasa {
    type Input<'a> = SasaInput<'a>;
    type Output = SasaResult;

    fn compute(&self, input: SasaInput<'_>) -> Result<SasaResult, ComputeError> {
        let mut spheres = read_spheres(input.positions, input.radii)?;
        let n = spheres.pos.len();
        for (what, len) in [
            ("residues", input.residues.map(<[_]>::len)),
            ("selection", input.selection.map(<[_]>::len)),
        ] {
            if let Some(got) = len
                && got != n
            {
                return Err(ComputeError::DimensionMismatch {
                    expected: n,
                    got,
                    what,
                });
            }
        }
        let mapping: Vec<_> = input
            .residues
            .map_or_else(|| (0..n).collect(), <[_]>::to_vec);
        let mut seen = vec![false; n];
        let invalid = || ComputeError::OutOfRange {
            field: "residues",
            value: "expected dense zero-based indices".into(),
        };
        for &group in &mapping {
            *seen.get_mut(group).ok_or_else(invalid)? = true;
        }
        let n_groups = seen.iter().take_while(|&&used| used).count();
        if seen[n_groups..].contains(&true) {
            return Err(invalid());
        }
        let mut areas = vec![-1.0; n_groups];
        let selection = input.selection.map_or_else(|| vec![true; n], <[_]>::to_vec);
        for (i, r) in spheres.rad.iter_mut().enumerate() {
            *r += self.probe_radius;
            if *r <= 0.0 || !(4.0 * PI * *r * *r).is_finite() {
                return Err(ComputeError::OutOfRange {
                    field: "effective radius",
                    value: i.to_string(),
                });
            }
        }

        // Scale padding and cell width together to bound both aspect ratio
        // and grid storage (at most 2 cbrt(N) + 2 cells on each axis).
        // The coincidence guard also applies to arbitrarily small spheres.
        let cutoff = (2.0 * (spheres.max_r + self.probe_radius)).max(1e-4);
        let extent = spheres
            .pos
            .iter()
            .flat_map(|&p| sub(p, spheres.pos[0]))
            .map(F::abs)
            .fold(0.0, F::max);
        let width = cutoff.max(extent / (n as F).cbrt());
        let bounds = SimBox::bounding(input.positions, [width; 3], [false; 3]).map_err(|e| {
            ComputeError::OutOfRange {
                field: "positions",
                value: e.to_string(),
            }
        })?;
        let mut index = LinkCell::new().cutoff(width);
        index.build_index(Points::Rows(input.positions), &bounds);

        let sample = |blockers: &mut Vec<(Vec3, F)>, i: usize| {
            if !selection[i] {
                return Ok(0);
            }
            blockers.clear();
            let radius = spheres.rad[i];
            let mut coincident = None;
            index.visit_neighbors_of_pt(spheres.pos[i], &bounds, |j, d2, dr| {
                let j = j as usize;
                if j == i {
                    return;
                }
                let other = spheres.rad[j];
                if d2 < 1e-8 {
                    coincident = Some(j);
                }
                if d2 < (radius + other).powi(2) {
                    blockers.push((dr, other * other));
                }
            });
            if let Some(j) = coincident {
                return Err(ComputeError::OutOfRange {
                    field: "coincident atoms",
                    value: format!("{i}, {j}"),
                });
            }
            Ok(self.exposed(radius, blockers))
        };
        #[cfg(feature = "rayon")]
        let counts = (0..n).into_par_iter().map_init(Vec::new, sample);
        #[cfg(not(feature = "rayon"))]
        let counts = {
            let mut blockers = Vec::new();
            (0..n).map(move |i| sample(&mut blockers, i))
        };
        let n_exposed: Vec<usize> = counts.collect::<Result<_, _>>()?;
        for (i, &group) in mapping.iter().enumerate() {
            if selection[i] {
                let area = 4.0
                    * PI
                    * spheres.rad[i].powi(2)
                    * (n_exposed[i] as F / self.directions.len() as F);
                areas[group] = F::max(areas[group], 0.0) + area;
            }
        }
        Ok(SasaResult {
            areas,
            mapping,
            n_exposed,
            selection,
        })
    }
}

crate::compute::spec::compute_spec! {
    Sasa as "Sasa";
    params |s| {
        probe_radius: Float = Sasa::DEFAULT_PROBE_RADIUS => s.probe_radius;
        n_sphere_points: Int = Sasa::DEFAULT_N_SPHERE_POINTS => s.directions.len();
    }
    inputs {
        positions: Positions;
        radii: Scalars;
        residues: Indices, optional;
        selection: Mask, optional;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{Array1, Array2, array};

    #[test]
    fn internal_tangency_is_exposed() {
        let calc = Sasa::new(0., 1).unwrap();
        let out = calc
            .compute(SasaInput {
                positions: array![[0., 0., 0.], [-1., 0., 0.]].view(),
                radii: array![1., 2.].view(),
                residues: None,
                selection: None,
            })
            .unwrap();
        assert_eq!(out.n_exposed, [1, 1]);
    }

    #[test]
    fn positive_x_sample_distinguishes_tangency_burial_and_exclusion() {
        let calc = Sasa::new(0., 1).unwrap();
        let positions = array![
            [0., 0., 0.],
            [1., 0., 0.],
            [4., 0., 0.],
            [6., 0., 0.],
            [12., 0., 0.],
            [12.5, 0., 0.]
        ];
        let radii = array![1., 1., 1., 1., 1., 2.];
        let input = SasaInput {
            positions: positions.view(),
            radii: radii.view(),
            residues: Some(&[0, 1, 0, 2, 3, 4]),
            selection: Some(&[true, false, true, true, true, false]),
        };
        let out = calc.compute(input).unwrap();
        assert_eq!(out.n_exposed, [0, 0, 1, 1, 0, 0]);
        assert_eq!(out.areas, [4. * PI, -1., 4. * PI, 0., -1.]);
        assert_eq!(
            calc.compute(SasaInput {
                selection: Some(&[false; 6]),
                ..input
            })
            .unwrap()
            .areas,
            [-1.; 5]
        );
        assert_eq!(calc.compute(input).unwrap(), out);
    }

    #[test]
    fn indexed_counts_match_all_pairs_in_a_sparse_cloud() {
        let calc = Sasa::new(0.25, 96).unwrap();
        let mut positions =
            Array2::from_shape_fn((100, 3), |(i, k)| ((i * (11 + 2 * k)) % 101) as F / 10.);
        positions[[99, 0]] = 1e10;
        let radii = Array1::from_shape_fn(100, |i| 0.6 + (i % 5) as F / 4.);
        let out = calc
            .compute(SasaInput {
                positions: positions.view(),
                radii: radii.view(),
                residues: None,
                selection: None,
            })
            .unwrap();
        for i in 0..100 {
            let expected = calc
                .directions
                .iter()
                .filter(|u| {
                    (0..100).all(|j| {
                        i == j
                            || (0..3)
                                .map(|k| {
                                    (positions[[i, k]] + (radii[i] + 0.25) * u[k]
                                        - positions[[j, k]])
                                    .powi(2)
                                })
                                .sum::<F>()
                                >= (radii[j] + 0.25).powi(2)
                    })
                })
                .count();
            assert_eq!(out.n_exposed[i], expected);
        }
        assert_eq!(out.n_exposed[99], 96);
    }

    #[test]
    fn small_radii_do_not_hide_coincident_blockers() {
        let calc = Sasa::new(0., 2).unwrap();
        let positions = array![[0., 0., 0.], [0.00001, 0., 0.]];
        let radii = array![1e-6, 1e-6];
        let input = SasaInput {
            positions: positions.view(),
            radii: radii.view(),
            residues: None,
            selection: Some(&[true, false]),
        };
        assert!(matches!(
            calc.compute(input),
            Err(ComputeError::OutOfRange {
                field: "coincident atoms",
                ..
            })
        ));
    }
}
