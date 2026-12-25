//! Per-bond spherical harmonics in a query's coordinate frame.

mod frame;
mod harmonics;

use molrs::core::{Complex, Neighbors};
use molrs::op::{F, quat_conj, quat_to_matrix, vec3};
use ndarray::{Array2, ArrayView1, ArrayView2};

use crate::compute::{Compute, ComputeError, FeatureMatrix, require_disp, require_quaternions};
use crate::op::direction;

crate::compute::named_enum::named_enum! {
    /// Coordinate axes for each directed bond.
    pub enum LocalDescriptorMode {
        /// Laboratory coordinates.
        Global => "global",
        /// Principal axes of inertia about the query.
        Neighborhood => "neighborhood",
        /// Axes carried by the query quaternion.
        ParticleLocal => "particle_local",
    }
}

/// Complex spherical harmonics through `l_max` for each supplied directed bond.
/// A coincident bond points to the south pole by convention. Rows beyond
/// the per-query limit stay zero and do not contribute to the inertia tensor.
#[derive(Debug, Clone, Copy)]
pub struct LocalDescriptors {
    l_max: u32,
    mode: LocalDescriptorMode,
    max_num_neighbors: usize,
}

/// One snapshot's directed bonds and optional query frames.
#[derive(Debug, Clone, Copy)]
pub struct LocalDescriptorsInput<'a> {
    /// Neighbor table with the displacement column.
    pub neighbors: &'a Neighbors,
    /// Scalar-first quaternions, one per query, only for particle-local axes.
    pub orientations: Option<ArrayView2<'a, F>>,
}

impl LocalDescriptors {
    /// All supplied bonds in the laboratory frame.
    pub fn new(l_max: u32) -> Self {
        Self {
            l_max,
            mode: LocalDescriptorMode::Global,
            max_num_neighbors: 0,
        }
    }

    /// Choose the coordinate axes.
    pub fn with_mode(mut self, mode: LocalDescriptorMode) -> Self {
        self.mode = mode;
        self
    }

    /// Keep the first K rows per query in table order. Zero means unlimited.
    pub fn with_max_num_neighbors(mut self, k: usize) -> Self {
        self.max_num_neighbors = k;
        self
    }

    /// The band limit.
    pub fn l_max(&self) -> u32 {
        self.l_max
    }

    /// Coefficients per pair, saturated if the count exceeds address space.
    pub fn n_sphs(&self) -> usize {
        (self.l_max as usize).saturating_add(1).saturating_pow(2)
    }
}

impl Compute for LocalDescriptors {
    type Input<'a> = LocalDescriptorsInput<'a>;
    type Output = LocalDescriptorsResult;

    fn compute(
        &self,
        input: LocalDescriptorsInput<'_>,
    ) -> Result<LocalDescriptorsResult, ComputeError> {
        let nl = input.neighbors;
        let disp = require_disp(nl)?;
        let n = nl.n_query_points();
        let n_sphs = self.n_sphs();
        if n_sphs > isize::MAX as usize / size_of::<Complex>() / nl.n_pairs().max(1) {
            return Err(ComputeError::OutOfRange {
                field: "l_max",
                value: self.l_max.to_string(),
            });
        }
        let bonds = disp
            .as_slice()
            .expect("packed displacements")
            .as_chunks::<3>()
            .0;
        let mut counts = if self.max_num_neighbors == 0 {
            Vec::new()
        } else {
            vec![0; n]
        };
        let mut selected = Vec::with_capacity(bonds.len());
        for (k, ((&i, &j), bond)) in nl
            .query_point_indices()
            .iter()
            .zip(nl.point_indices())
            .zip(bonds)
            .enumerate()
        {
            let i = i as usize;
            if i >= n || j as usize >= nl.n_points() {
                return Err(ComputeError::OutOfRange {
                    field: "neighbor indices",
                    value: format!("({i}, {j})"),
                });
            }
            if let Some(c) = bond.iter().position(|x| !x.is_finite()) {
                return Err(ComputeError::NonFinite {
                    where_: "disp",
                    index: 3 * k + c,
                });
            }
            if self.max_num_neighbors != 0 {
                if counts[i] == self.max_num_neighbors {
                    continue;
                }
                counts[i] += 1;
            }
            selected.push((k, i));
        }
        let frames = match (self.mode, input.orientations) {
            (LocalDescriptorMode::Global, None) => None,
            (LocalDescriptorMode::Neighborhood, None) => {
                let mut tensors = vec![frame::Inertia::default(); n];
                for &(k, i) in &selected {
                    tensors[i].add(bonds[k]);
                }
                Some(
                    tensors
                        .into_iter()
                        .map(frame::Inertia::axes)
                        .collect::<Vec<_>>(),
                )
            }
            (LocalDescriptorMode::ParticleLocal, Some(q)) => {
                if q.nrows() != n {
                    return Err(ComputeError::DimensionMismatch {
                        what: "orientations (one per query)",
                        expected: n,
                        got: q.nrows(),
                    });
                }
                Some(
                    require_quaternions(q, "orientations")?
                        .into_iter()
                        .map(|q| quat_to_matrix(quat_conj(q)))
                        .collect(),
                )
            }
            _ => {
                return Err(ComputeError::BadShape {
                    expected: "orientations exactly for particle_local mode".into(),
                    got: self.mode.to_string(),
                });
            }
        };
        let mut features = Array2::zeros((bonds.len(), 2 * n_sphs));
        if !selected.is_empty() {
            let basis = harmonics::Bands::new(self.l_max as usize);
            let output = features.as_slice_mut().expect("row-major features");
            for (k, i) in selected {
                let unit = direction(bonds[k])
                    .map(|v| match &frames {
                        Some(axes) => axes[i].map(|axis| vec3::dot(axis, v)),
                        None => v,
                    })
                    .unwrap_or([0., 0., -1.]);
                basis.write(unit, &mut output[k * 2 * n_sphs..(k + 1) * 2 * n_sphs]);
            }
        }
        Ok(LocalDescriptorsResult {
            l_max: self.l_max,
            n_sphs,
            features,
        })
    }
}

/// One snapshot's descriptors, one row per neighbor pair (table order).
///
/// As a [`FeatureMatrix`] each row holds the pair's `n_sphs` coefficients as
/// `(Re, Im)` column pairs, in `(ℓ, m)` order: `Y_00`, `Y_1,−1`, `Y_10`,
/// `Y_11`, `Y_2,−2`, ….
#[derive(Debug, Clone, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct LocalDescriptorsResult {
    /// `l_max` used for this run.
    pub l_max: u32,
    /// `n_sphs = (l_max + 1)²`.
    pub n_sphs: usize,
    /// `n_pairs × 2·n_sphs`, `(Re, Im)` interleaved.
    features: Array2<F>,
}

impl LocalDescriptorsResult {
    /// Read-only interleaved feature matrix.
    pub fn features(&self) -> &Array2<F> {
        &self.features
    }

    /// The coefficient `Y_ℓm` of pair `pair`, `ℓ ≤ l_max`, `|m| ≤ ℓ`; `None`
    /// outside those ranges or past the pair count.
    pub fn descriptor(&self, pair: usize, l: u32, m: i32) -> Option<Complex> {
        if l > self.l_max || m.unsigned_abs() > l || pair >= self.features.nrows() {
            return None;
        }
        let sph = (l as usize).pow(2) + (i64::from(m) + i64::from(l)) as usize;
        Some(Complex::new(
            self.features[[pair, 2 * sph]],
            self.features[[pair, 2 * sph + 1]],
        ))
    }
}

impl FeatureMatrix for LocalDescriptorsResult {
    fn n_rows(&self) -> usize {
        self.features.nrows()
    }

    fn n_cols(&self) -> usize {
        self.features.ncols()
    }

    fn row(&self, row: usize) -> ArrayView1<'_, F> {
        self.features.row(row)
    }
}

crate::compute::spec::compute_spec! {
    LocalDescriptors as "LocalDescriptors";
    params |s| {
        l_max: Int;
        mode: Choice(LocalDescriptorMode::NAMES) = LocalDescriptorMode::Global => s.mode;
        max_num_neighbors: Int = 0usize => s.max_num_neighbors;
    }
    inputs {
        neighbors: Neighbors;
        orientations: Quaternions, optional;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compute::fixtures::neighbors_of;
    use crate::core::Cell;
    use molrs::core::SimBox;
    use molrs::core::ylm_complex;
    #[test]
    fn south_pole_and_omitted_bonds_are_distinct() {
        let result = describe(4, &[[0.; 3], [0.; 3]], 10., 1.);
        for l in 0..=4i32 {
            for m in -l..=l {
                let expected = if m == 0 {
                    (-1.0_f64).powi(l) * ((2 * l + 1) as F / molrs::core::FOUR_PI).sqrt()
                } else {
                    0.
                };
                let y = result.descriptor(0, l as u32, m).unwrap();
                assert!((y.re - expected).abs() < 1e-14);
                assert_eq!(y.im, 0.);
            }
        }
        assert_eq!(describe(0, &[[0.; 3]], 10., 1.).features().dim(), (0, 2));
    }

    #[test]
    fn directed_prefix_sets_inertia_and_preserves_rows() {
        use molrs::core::{NeighborColumns, NeighborPair, QueryMode};
        let pairs = [
            (0, [0., 3., 0.]),
            (1, [0.; 3]),
            (0, [2., 0., 0.]),
            (0, [1., 0., 8.]),
            (1, [1., 0., 0.]),
            (1, [0., 1., 0.]),
        ];
        let nl = Neighbors::from_pairs(
            pairs
                .into_iter()
                .enumerate()
                .map(|(j, (i, disp))| NeighborPair {
                    i,
                    j: j as u32,
                    disp,
                    dist_sq: vec3::dot(disp, disp),
                }),
            NeighborColumns::DISP,
            QueryMode::CrossQuery {
                n_points: 6,
                n_query_points: 3,
            },
        );
        let input = LocalDescriptorsInput {
            neighbors: &nl,
            orientations: None,
        };
        let r = LocalDescriptors::new(1)
            .with_mode(LocalDescriptorMode::Neighborhood)
            .with_max_num_neighbors(2)
            .compute(input)
            .unwrap();
        // The first two axes are y then x, without a handedness correction.
        let a = (1.5 / molrs::core::FOUR_PI).sqrt();
        assert!((r.descriptor(0, 1, 1).unwrap().re + a).abs() < 1e-14);
        assert!((r.descriptor(2, 1, 1).unwrap().im + a).abs() < 1e-14);
        assert!(r.descriptor(1, 1, 0).unwrap().re < 0.);
        assert!(r.row(3).iter().chain(r.row(5)).all(|&x| x == 0.));
        assert!(LocalDescriptors::new(u32::MAX).compute(input).is_err());
    }

    #[test]
    fn query_quaternion_is_inverted() {
        let simbox = SimBox::new(Cell::Lengths([10.; 3]), [0.; 3], [false; 3]).unwrap();
        let nl = neighbors_of(&[[0.; 3], [1., 0., 0.]], &simbox, 1.5);
        let q = ndarray::array![[1., 0., 0., 1.], [1., 0., 0., 0.]];
        let calc = LocalDescriptors::new(1).with_mode(LocalDescriptorMode::ParticleLocal);
        let r = calc
            .compute(LocalDescriptorsInput {
                neighbors: &nl,
                orientations: Some(q.view()),
            })
            .unwrap();
        let y = r.descriptor(0, 1, 1).unwrap();
        assert!(y.re.abs() < 1e-14);
        assert!((y.im - (1.5 / molrs::core::FOUR_PI).sqrt()).abs() < 1e-14);
    }

    /// Descriptors of the self-query table over `positions` in an open cube.
    fn describe(l_max: u32, positions: &[[F; 3]], box_len: F, cutoff: F) -> LocalDescriptorsResult {
        let simbox = SimBox::new(
            Cell::Lengths([box_len; 3]),
            [0.0 as F, 0.0 as F, 0.0 as F],
            [false; 3],
        )
        .unwrap();
        let nl = neighbors_of(positions, &simbox, cutoff);
        LocalDescriptors::new(l_max)
            .compute(LocalDescriptorsInput {
                neighbors: &nl,
                orientations: None,
            })
            .unwrap()
    }

    #[test]
    fn descriptor_at_l0_is_constant() {
        // For a single bond pointing in +x, the Y_0^0 component is
        // 1/(2√π) regardless of bond direction.
        let r = &describe(2, &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], 10.0, 1.5);
        assert_eq!(r.n_sphs, 9); // (2+1)² = 9
        // Pair 0, ℓ=0, m=0.
        let y00 = 1.0 / (2.0 * std::f64::consts::PI.sqrt());
        let d00 = r.descriptor(0, 0, 0).unwrap();
        assert!((d00.re - y00).abs() < 1e-12);
        assert!(d00.im.abs() < 1e-12);
    }

    #[test]
    fn descriptor_matches_direct_ylm_call() {
        // Sanity: the descriptor for a single bond equals ylm_complex
        // evaluated directly at the bond's (θ, φ).
        let dx = 0.6;
        let dy = 0.5;
        let dz = 0.7;
        let r = &describe(3, &[[0.0, 0.0, 0.0], [dx, dy, dz]], 10.0, 2.0);
        let r2 = (dx * dx + dy * dy + dz * dz).sqrt();
        let theta = (dz / r2).acos();
        let phi = dy.atan2(dx);
        // ℓ = 2 sits after ℓ = 0 [1] and ℓ = 1 [3]: features 8..18.
        for m in -2..=2 {
            let expected = ylm_complex(2, m, theta, phi);
            let got = r.descriptor(0, 2, m).unwrap();
            let sph = 4 + (m + 2) as usize;
            assert_eq!(r.row(0)[2 * sph], got.re);
            assert_eq!(r.row(0)[2 * sph + 1], got.im);
            assert!(
                (expected.re - got.re).abs() < 1e-12 && (expected.im - got.im).abs() < 1e-12,
                "ℓ=2 m={m} mismatch"
            );
        }
    }

    /// One row per pair, `2 · n_sphs` real columns.
    #[test]
    fn result_is_a_feature_matrix() {
        let r = describe(
            2,
            &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            10.0,
            1.2,
        );
        let f: &dyn FeatureMatrix = &r;
        assert_eq!((f.n_rows(), f.n_cols()), (2, 18));
        assert!(r.descriptor(0, 3, 0).is_none(), "ℓ = 3 is past l_max");
    }

    #[test]
    fn table_without_disp_is_bad_shape() {
        use molrs::core::NeighborColumns;
        let simbox = SimBox::new(Cell::Lengths([10.0; 3]), [0.0, 0.0, 0.0], [false; 3]).unwrap();
        let nl = neighbors_of(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], &simbox, 1.5)
            .repack(NeighborColumns::INDICES_ONLY);
        let err = LocalDescriptors::new(2)
            .compute(LocalDescriptorsInput {
                neighbors: &nl,
                orientations: None,
            })
            .unwrap_err();
        assert!(matches!(err, ComputeError::BadShape { .. }));
    }

    #[test]
    fn n_sphs_helper_is_correct() {
        assert_eq!(LocalDescriptors::new(0).n_sphs(), 1);
        assert_eq!(LocalDescriptors::new(2).n_sphs(), 9);
        assert_eq!(LocalDescriptors::new(6).n_sphs(), 49);
    }
}
