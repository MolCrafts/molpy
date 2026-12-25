//! Potentials of mean force and torque (PMFT): one engine, four coordinate
//! systems.
//!
//! A PMFT bins every neighbor pair's bond in a reference frame attached to
//! one of the two particles and reports the free-energy surface
//! `−ln(ρ / ρ_ref)` of the binned pair density. Ported from `freud.pmft`
//! ([source](https://github.com/glotzerlab/freud/blob/main/freud/pmft/)).
//! What changes between the four is only the coordinate system — what a bond
//! *is* in that frame — so the analysis is one generic type, [`Pmft<C>`], over
//! a [`PairCoordinate`]:
//!
//! | Coordinate | Bins a bond as | Orientations |
//! |------------|----------------|--------------|
//! | [`R12`] | `(r, θ₁, θ₂)` — distance + the bond angle in each particle's frame (2-D) | planar angles, required |
//! | [`Xy`] | `(x, y)` — the bond in the query particle's frame (2-D) | planar angles, or the lab frame |
//! | [`Xyt`] | `(x, y, θ)` — the bond in the query frame + the point angle from the reverse bond (2-D) | planar angles, required |
//! | [`Xyz`] | `(x, y, z)` — the bond in the query particle's frame (3-D) | quaternions, or the lab frame |
//!
//! `Pmft<C>` owns everything the four share, once: the box (the neighbor
//! table's own, [`Neighbors::simbox`]), the half-shell test, binning through
//! [`Axis`] (half-open bins), the reference density `ρ_ref`, the `−ln`
//! transform and the edges. Its `compute` takes one snapshot's neighbor table
//! and orientations; many snapshots go through
//! [`Batch`](crate::compute::Batch). Orientations are what the caller reads
//! from its frame — planar angles (radians) or `(w, x, y, z)` quaternions.

mod r12;
mod xy;
mod xyt;
mod xyz;

pub use r12::R12;
pub use xy::Xy;
pub use xyt::Xyt;
pub use xyz::Xyz;

use std::f64::consts::TAU;

use molrs::core::{BoxKind, Neighbors, SimBox};
use molrs::op::{F, Vec3};
use ndarray::{Array, Array1, ArrayD, Dimension, IxDyn};

use crate::compute::{Axis, Compute, ComputeError, is_half_shell, require_disp};

/// A coordinate system a [`Pmft`] bins pair bonds in.
///
/// It names how one particle's orientation is written, how many coordinates a
/// bond has, the bond's coordinates given the two particles' orientations, and
/// the measure of the whole coordinate space the reference density spreads
/// over.
pub trait PairCoordinate: std::fmt::Debug + Clone + Send + Sync + 'static {
    /// One particle's orientation: a planar angle (`F`, radians) or a unit
    /// quaternion (`Quat`).
    type Orientation: Copy + Send + Sync;

    /// One snapshot's orientations as the caller passes them: `ArrayView1`
    /// of `N` angles, or `ArrayView2` of `N × 4` quaternions.
    type Orientations<'a>: Copy + Send + Sync;

    /// The dimension of the binned grid (`Ix2`, `Ix3`).
    type Dim: Dimension;

    /// A particle's orientation when none are given — the lab frame — or
    /// `None` when the coordinates are undefined without orientations.
    const LAB_FRAME: Option<Self::Orientation>;

    /// Validate one snapshot's orientations into one value per particle.
    ///
    /// # Errors
    /// Whatever the representation's guard raises (a non-finite angle, a
    /// zero quaternion, a wrong shape).
    fn orientations(
        orientations: Self::Orientations<'_>,
        field: &'static str,
    ) -> Result<Vec<Self::Orientation>, ComputeError>;

    /// The binned axes in output order.
    fn axes(&self) -> &[Axis];

    /// Prepare the query frame once. Project a directed displacement and
    /// point orientation onto the binned axes (unused components are zero).
    fn projection(oi: Self::Orientation) -> impl Fn(Vec3, Self::Orientation) -> Vec3;

    /// The measure of the coordinate space a uniform pair density spreads
    /// over: the box area (2-D) or volume (3-D), times the range of every
    /// angle coordinate.
    ///
    /// # Errors
    /// [`ComputeError::OutOfRange`] for a box the coordinates do not support.
    fn ref_measure(&self, simbox: &SimBox) -> Result<F, ComputeError>;

    /// The measure of a bin with first-axis centre `center`: the product of the axis
    /// widths, times the Jacobian of curvilinear coordinates.
    fn bin_measure(&self, center: F) -> F {
        let _ = center;
        self.axes().iter().map(Axis::width).product()
    }
}

/// Potential of mean force and torque in the coordinate system `C`.
///
/// Configuration: the coordinate system and its axes (built by the
/// constructor of each instantiation, e.g. `Pmft::<Xy>::new(x_max, y_max,
/// n_x, n_y)`). Data: one snapshot's neighbor table — with the `disp` column
/// and the box it was searched in — and the particles' orientations.
///
/// Every pair of the table is binned at its coordinates seen from `i`; a
/// half-shell table also bins each pair seen from `j` (the reversed bond, the
/// two orientations swapped). The density of a bin is its count over its
/// measure; the reference density is the number of ordered pairs,
/// `N(N − 1)` for a self-query and `N_q · N_p` for a cross-query, over the
/// coordinate space's measure; the PMF is `−ln(ρ / ρ_ref)`, `+∞` for an
/// empty bin.
#[derive(Debug, Clone)]
pub struct Pmft<C> {
    coordinate: C,
}

impl<C: PairCoordinate> Pmft<C> {
    /// The coordinate system and its axes.
    pub fn coordinate(&self) -> &C {
        &self.coordinate
    }
}

/// The data a [`Pmft`] analyses.
pub struct PmftInput<'a, C: PairCoordinate> {
    /// One snapshot's neighbor table, with the `disp` column and its box.
    pub pairs: &'a Neighbors,
    /// One orientation per reference point. Also used for queries of equal size
    /// when no separate query orientations are supplied.
    /// `None` is the lab frame, for the coordinates that have one.
    pub orientations: Option<C::Orientations<'a>>,
    /// One orientation per query. For Xy and Xyz omit `orientations` when
    /// supplying this field. A self query takes one shared array.
    pub query_orientations: Option<C::Orientations<'a>>,
}

impl<C: PairCoordinate> Clone for PmftInput<'_, C> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<C: PairCoordinate> Copy for PmftInput<'_, C> {}

/// One snapshot's PMFT in the coordinate system `C`; every array is indexed
/// by bin, in the order of the coordinate's axes.
#[derive(Debug, Clone)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize),
    serde(bound(serialize = "C::Dim: serde::Serialize"))
)]
pub struct PmftResult<C: PairCoordinate> {
    /// Pair density per bin: count over bin measure.
    pub density: Array<F, C::Dim>,
    /// Pair count per bin.
    pub raw_counts: Array<u64, C::Dim>,
    /// `−ln(ρ / ρ_ref)` per bin; `+∞` where nothing was binned.
    pub pmf: Array<F, C::Dim>,
    /// Bin edges per axis (each `n_bins + 1` long).
    pub edges: Vec<Array1<F>>,
}

impl<C: PairCoordinate> Compute for Pmft<C> {
    type Input<'a> = PmftInput<'a, C>;
    type Output = PmftResult<C>;

    /// # Errors
    /// [`ComputeError::BadShape`] for a table without `disp` or without a
    /// box, or missing orientations the coordinates need;
    /// [`ComputeError::DimensionMismatch`] for orientations not one per
    /// particle; [`ComputeError::OutOfRange`] for an unsupported box or a pair
    /// index past the point counts; [`ComputeError::NonFinite`] for a
    /// non-finite coordinate; and the orientation guards' errors.
    fn compute(&self, input: PmftInput<'_, C>) -> Result<PmftResult<C>, ComputeError> {
        let pairs = input.pairs;
        let simbox = pairs.simbox().ok_or_else(|| ComputeError::BadShape {
            expected: "a neighbor table that records the box it was searched in".into(),
            got: "a table without a box (from_pairs without with_simbox)".into(),
        })?;
        let disp = require_disp(pairs)?;
        let symmetric = is_half_shell(pairs.mode());
        let (n_q, n_p) = (pairs.n_query_points(), pairs.n_points());
        if input.orientations.is_some()
            && input.query_orientations.is_some()
            && (symmetric || C::LAB_FRAME.is_some())
        {
            return Err(ComputeError::BadShape {
                expected: "one orientation array for self queries or query-only coordinates".into(),
                got: "both orientations and query_orientations".into(),
            });
        }
        if input.orientations.is_none() && C::LAB_FRAME.is_none() {
            return Err(ComputeError::BadShape {
                expected: "orientations for the reference points".into(),
                got: "None".into(),
            });
        }
        let points = input
            .orientations
            .map(|o| C::orientations(o, "orientations"))
            .transpose()?;
        let queries = input
            .query_orientations
            .map(|o| C::orientations(o, "query_orientations"))
            .transpose()?;
        let queries = queries.as_deref().or(points.as_deref());
        for (values, expected, what) in [
            (points.as_deref(), n_p, "orientations vs points"),
            (queries, n_q, "query_orientations vs query points"),
        ] {
            if let Some(values) = values
                && values.len() != expected
            {
                return Err(ComputeError::DimensionMismatch {
                    expected,
                    got: values.len(),
                    what,
                });
            }
        }
        // A half shell uses the same population in both directions.
        let points = if symmetric {
            queries
        } else {
            points.as_deref()
        };

        let axes = self.coordinate.axes();
        let shape: Vec<usize> = axes.iter().map(Axis::n_bins).collect();
        let mut counts = ArrayD::<u64>::zeros(IxDyn(&shape));
        let bins = counts.as_slice_mut().expect("new grid is contiguous");
        // Expose each fixed axis to the bond loop so the compiler can hoist
        // the scale and rounding margin used by Axis::index.
        #[inline(always)]
        fn push(axes: &[Axis], bins: &mut [u64], [x, y, z]: Vec3) -> Result<(), ComputeError> {
            let Some(i) = axes[0].index(x)? else {
                return Ok(());
            };
            let Some(j) = axes[1].index(y)? else {
                return Ok(());
            };
            let mut offset = i * axes[1].n_bins() + j;
            if let Some(axis) = axes.get(2) {
                let Some(k) = axis.index(z)? else {
                    return Ok(());
                };
                offset = offset * axis.n_bins() + k;
            }
            bins[offset] += 1;
            Ok(())
        }
        // Neighbor lists usually group rows by query. Cache just the last
        // projection so unsorted tables and isolated sites need no extra storage.
        let mut cached = None;
        for (k, ((&i, &j), row)) in pairs
            .query_point_indices()
            .iter()
            .zip(pairs.point_indices())
            .zip(disp.outer_iter())
            .enumerate()
        {
            let (i, j) = (i as usize, j as usize);
            if i >= n_q || j >= n_p {
                return Err(ComputeError::OutOfRange {
                    field: "pair index",
                    value: format!("({i}, {j}) of pair {k} past the table's point counts"),
                });
            }
            let d = [row[0], row[1], row[2]];
            let oi = queries
                .map(|q| q[i])
                .or(C::LAB_FRAME)
                .expect("validated query frame");
            let oj = points.map_or(oi, |p| p[j]);
            let project = match &cached {
                Some((query, project)) if *query == i => project,
                _ => &cached.insert((i, C::projection(oi))).1,
            };
            push(axes, bins, project(d, oj))?;
            if symmetric {
                push(axes, bins, C::projection(oj)([-d[0], -d[1], -d[2]], oi))?;
            }
        }

        let (n_q, n_p) = (n_q as F, n_p as F);
        let n_ordered_pairs = if symmetric {
            n_p * (n_p - 1.0)
        } else {
            n_q * n_p
        };
        let rho_ref = n_ordered_pairs / self.coordinate.ref_measure(simbox)?;

        let mut density = ArrayD::<F>::zeros(IxDyn(&shape));
        let mut pmf = ArrayD::<F>::from_elem(IxDyn(&shape), F::INFINITY);
        // The only varying Jacobian is radial. Each first-axis slice
        // therefore shares a measure, even for R12.
        for (((counts, mut density), mut pmf), center) in counts
            .outer_iter()
            .zip(density.outer_iter_mut())
            .zip(pmf.outer_iter_mut())
            .zip(axes[0].centers())
        {
            let measure = self.coordinate.bin_measure(center);
            for ((&count, rho), w) in counts.iter().zip(&mut density).zip(&mut pmf) {
                if count != 0 {
                    *rho = count as F / measure;
                    if rho_ref > 0.0 {
                        *w = -(*rho / rho_ref).ln();
                    }
                }
            }
        }

        Ok(PmftResult {
            density: fixed_dim(density)?,
            raw_counts: fixed_dim(counts)?,
            pmf: fixed_dim(pmf)?,
            edges: axes.iter().map(Axis::edges).collect(),
        })
    }
}

/// A dynamic-dimension grid as the coordinate's fixed dimension.
fn fixed_dim<T, D: Dimension>(grid: ArrayD<T>) -> Result<Array<T, D>, ComputeError> {
    let ndim = grid.ndim();
    grid.into_dimensionality::<D>()
        .map_err(|e| ComputeError::BadShape {
            expected: format!("a {}-D grid", D::NDIM.unwrap_or(ndim)),
            got: e.to_string(),
        })
}

/// The edge lengths of an orthorhombic box — the only shape the PMFT
/// reference measures are written for.
fn ortho_lengths(simbox: &SimBox) -> Result<[F; 3], ComputeError> {
    match simbox.kind() {
        BoxKind::Ortho { len, .. } => Ok([len[0], len[1], len[2]]),
        BoxKind::Triclinic => Err(ComputeError::OutOfRange {
            field: "Pmft simbox",
            value: "triclinic boxes are not supported".into(),
        }),
    }
}

/// An angle wrapped into `[0, 2π)` (radians), the range the angle axes span;
/// `2π` itself (a rounding of a tiny negative angle) is the angle 0.
fn wrap_angle(a: F) -> F {
    // Within one turn the signed remainder is already a.
    let w = if a.abs() < TAU {
        if a < 0.0 { a + TAU } else { a }
    } else {
        a.rem_euclid(TAU)
    };
    if w < TAU { w } else { 0.0 }
}

/// The `±max` axis of a Cartesian body-frame coordinate.
fn symmetric_axis(field: &'static str, max: F, n: usize) -> Result<Axis, ComputeError> {
    if !(max.is_finite() && max > 0.0) {
        return Err(ComputeError::OutOfRange {
            field,
            value: max.to_string(),
        });
    }
    Axis::new(-max, max, n)
}

/// A `[0, 2π)` angle axis.
fn angle_axis(n: usize) -> Result<Axis, ComputeError> {
    Axis::new(0.0, TAU, n)
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::compute::fixtures::neighbors_of;
    use crate::core::{Cell, NeighborQuery};
    use ndarray::array;

    #[test]
    fn directed_cross_frames_follow_each_endpoint() {
        use std::f64::consts::FRAC_PI_2;

        let cell = SimBox::new(Cell::Lengths([10.0; 3]), [0.0; 3], [false; 3]).unwrap();
        // Only the +x pair is in range. Move either endpoint independently,
        // including the case i == j. The query frame turns +x into -y.
        for (i, j) in [(0, 0), (1, 0), (0, 2)] {
            let mut p = array![[1., 0., 0.], [8., 8., 0.], [9., 8., 0.]];
            let mut q = array![[0., 0., 0.], [5., 5., 0.]];
            p.swap([0, 0], [j, 0]);
            p.swap([0, 1], [j, 1]);
            q.swap([0, 0], [i, 0]);
            q.swap([0, 1], [i, 1]);
            let pairs = NeighborQuery::new(&cell, p.view(), 1.5)
                .unwrap()
                .query(q.view());
            let mut a = array![0., 0.];
            let mut b = array![0., 0., 0.];
            a[i] = FRAC_PI_2;
            b[j] = FRAC_PI_2;
            let xy = Pmft::<Xy>::new(2., 2., 4, 4)
                .unwrap()
                .compute(PmftInput {
                    pairs: &pairs,
                    orientations: None,
                    query_orientations: Some(a.view()),
                })
                .unwrap();
            assert_eq!(xy.raw_counts.sum(), 1);
            assert_eq!(xy.raw_counts[[2, 1]], 1);
            assert!((xy.pmf[[2, 1]] + (100.0_f64 / 6.).ln()).abs() < 1e-12);
            assert_eq!(xy.pmf.iter().filter(|&&v| v == F::INFINITY).count(), 15);
            let mut quat = array![[1., 0., 0., 0.], [1., 0., 0., 0.]];
            quat[[i, 0]] = 0.;
            quat[[i, 2]] = 2.;
            let xyz = Pmft::<Xyz>::new(2., 2., 2., 4, 4, 4)
                .unwrap()
                .compute(PmftInput {
                    pairs: &pairs,
                    orientations: None,
                    query_orientations: Some(quat.view()),
                })
                .unwrap();
            assert_eq!(xyz.raw_counts.sum(), 1);
            assert_eq!(xyz.raw_counts[[1, 2, 2]], 1);
            // Forward angle 0, reverse ±π: b - ψ = 3π/2, b - φ = π/2, a - ψ = 3π/2.
            let xyt = Pmft::<Xyt>::new(2., 2., 4, 4, 4)
                .unwrap()
                .compute(PmftInput {
                    pairs: &pairs,
                    orientations: Some(b.view()),
                    query_orientations: Some(a.view()),
                })
                .unwrap();
            assert_eq!(xyt.raw_counts.sum(), 1);
            assert_eq!(xyt.raw_counts[[2, 1, 3]], 1);
            let r12 = Pmft::<R12>::new(2., 2, 4, 4)
                .unwrap()
                .compute(PmftInput {
                    pairs: &pairs,
                    orientations: Some(b.view()),
                    query_orientations: Some(a.view()),
                })
                .unwrap();
            assert_eq!(r12.raw_counts.sum(), 1);
            assert_eq!(r12.raw_counts[[1, 1, 3]], 1);
        }
    }

    #[test]
    fn coincident_cross_pair_and_endpoint_validation() {
        let cell = SimBox::new(Cell::Lengths([10.0; 3]), [0.0; 3], [false; 3]).unwrap();
        let p = array![[1., 1., 0.]];
        let q = array![[1., 1., 0.], [5., 5., 0.]];
        let pairs = NeighborQuery::new(&cell, p.view(), 1.5)
            .unwrap()
            .query(q.view());
        let a = array![0., 0.];
        let b = array![0.];
        let r12 = Pmft::<R12>::new(2., 2, 4, 4).unwrap();
        let input = PmftInput {
            pairs: &pairs,
            orientations: Some(b.view()),
            query_orientations: Some(a.view()),
        };
        let r = r12.compute(input).unwrap();
        assert_eq!(r.raw_counts.sum(), 1);
        assert_eq!(r.raw_counts[[0, 0, 2]], 1);
        assert!(
            r12.compute(PmftInput {
                query_orientations: None,
                ..input
            })
            .is_err()
        );
        assert!(
            r12.compute(PmftInput {
                orientations: None,
                ..input
            })
            .is_err()
        );
        assert!(
            r12.compute(PmftInput {
                orientations: Some(a.view()),
                ..input
            })
            .is_err()
        );
        assert!(matches!(
            r12.compute(PmftInput {
                orientations: Some(array![F::NAN].view()),
                ..input
            }),
            Err(ComputeError::NonFinite {
                where_: "orientations",
                index: 0
            })
        ));
        assert!(matches!(
            r12.compute(PmftInput {
                query_orientations: Some(array![F::NAN, 0.].view()),
                ..input
            }),
            Err(ComputeError::NonFinite {
                where_: "query_orientations",
                index: 0
            })
        ));
        let self_pairs = table(&[[0.; 3], [1., 0., 0.]], 10., 10., 1.5);
        assert!(
            r12.compute(PmftInput {
                pairs: &self_pairs,
                orientations: Some(a.view()),
                ..input
            })
            .is_err()
        );
        assert!(matches!(
            Pmft::<Xyz>::new(2., 2., 2., 4, 4, 4)
                .unwrap()
                .compute(PmftInput {
                    pairs: &pairs,
                    orientations: None,
                    query_orientations: Some(array![[1., 0., 0., 0.], [0., 0., 0., 0.]].view()),
                }),
            Err(ComputeError::OutOfRange {
                field: "query_orientations",
                ..
            })
        ));
    }

    /// A self-query table over `positions` in an open box of side `box_len`
    /// (`box_len × box_len × lz`).
    pub(crate) fn table(positions: &[[F; 3]], box_len: F, lz: F, cutoff: F) -> Neighbors {
        let simbox = SimBox::new(
            Cell::Lengths([box_len, box_len, lz]),
            [0.0, 0.0, 0.0],
            [false; 3],
        )
        .unwrap();
        neighbors_of(positions, &simbox, cutoff)
    }

    #[test]
    fn wrap_angle_stays_below_two_pi() {
        assert_eq!(wrap_angle(-1e-300), 0.0);
        assert!(
            (wrap_angle(-std::f64::consts::FRAC_PI_2) - 1.5 * std::f64::consts::PI).abs() < 1e-15
        );
        assert_eq!(wrap_angle(TAU), 0.0);
        assert_eq!(wrap_angle(-2.5 * TAU), TAU / 2.0);
    }

    /// A table nothing searched in a box carries none; the reference density
    /// needs one.
    #[test]
    fn a_table_without_a_box_is_bad_shape() {
        use molrs::core::{NeighborColumns, NeighborPair, QueryMode};
        let nl = Neighbors::from_pairs(
            [NeighborPair {
                i: 0,
                j: 1,
                dist_sq: 1.0,
                disp: [1.0, 0.0, 0.0],
            }],
            NeighborColumns::FULL,
            QueryMode::SelfQuery { n_points: 2 },
        );
        let err = Pmft::<Xy>::new(2.0, 2.0, 4, 4)
            .unwrap()
            .compute(PmftInput {
                pairs: &nl,
                query_orientations: None,
                orientations: None,
            })
            .unwrap_err();
        assert!(matches!(err, ComputeError::BadShape { .. }));
    }

    #[test]
    fn a_triclinic_box_is_out_of_range() {
        let simbox = SimBox::new(
            Cell::Matrix([[10.0, 1.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]]),
            [0.0, 0.0, 0.0],
            [false; 3],
        )
        .unwrap();
        let nl = neighbors_of(&[[1.0, 1.0, 1.0], [2.0, 1.0, 1.0]], &simbox, 1.5);
        let err = Pmft::<Xy>::new(2.0, 2.0, 4, 4)
            .unwrap()
            .compute(PmftInput {
                pairs: &nl,
                query_orientations: None,
                orientations: None,
            })
            .unwrap_err();
        assert!(matches!(err, ComputeError::OutOfRange { .. }));
    }
}
