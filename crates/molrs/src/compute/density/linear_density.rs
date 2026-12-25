//! Cartesian profiles following MDAnalysis.analysis.lineardensity.LinearDensity.
use crate::compute::{Accumulate, Compute, ComputeError, Partition, Stream};
use crate::core::SimBox;
use crate::op::F;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};

/// Time-averaged mass and signed charge per Cartesian slab.
///
/// All axes share edges spanning the longest side. Each axis normalizes
/// by the volume divided by its own whole number of requested bins.
///
/// ```
/// use molrs::compute::{LinearDensity, Stream};
/// let profile = LinearDensity::new(0.5)?;
/// let stream = profile.accumulator();
/// # Ok::<(), molrs::compute::ComputeError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LinearDensity {
    bin_size: F,
}

impl LinearDensity {
    /// Requested slab width in Å when omitted.
    pub const DEFAULT_BIN_SIZE: F = 0.25;

    /// Configure the requested width in Å.
    ///
    /// # Errors
    /// Rejects widths outside the positive finite range of the trajectory grid.
    pub fn new(bin_size: F) -> Result<Self, ComputeError> {
        if !(bin_size as f32 > 0.0 && (bin_size as f32).is_finite()) {
            return Err(ComputeError::OutOfRange {
                field: "bin_size",
                value: bin_size.to_string(),
            });
        }
        Ok(Self { bin_size })
    }
}

/// Selected atoms of one frame. The selection may vary between frames.
#[derive(Clone, Copy)]
pub struct LinearDensityFrame<'a> {
    /// Cartesian positions in Å, N × 3.
    pub positions: ArrayView2<'a, F>,
    /// Fixed periodic orthorhombic cell.
    pub simbox: &'a SimBox,
    /// Atomic masses in daltons.
    pub masses: ArrayView1<'a, F>,
    /// Signed atomic charges in elementary charges.
    pub charges: ArrayView1<'a, F>,
    /// Deposit each compound at its mass center, skipping unassigned atoms.
    /// Without a partition, wrap and deposit each atom independently.
    pub partition: Option<&'a (dyn Partition + Sync)>,
}

/// Linear profiles with rows x, y, z and columns in increasing slab order.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct LinearDensityResult {
    /// Shared bin boundaries relative to the cell origin (Å).
    pub bin_edges: Array1<F>,
    /// Normalization volume per axis (Å³).
    pub slice_volumes: Array1<F>,
    /// Mean mass density (g/cm³).
    pub mass_density: Array2<F>,
    /// Population standard deviation (g/cm³).
    pub mass_density_stddev: Array2<F>,
    /// Mean signed charge density (e mol/cm³).
    pub charge_density: Array2<F>,
    /// Population standard deviation (e mol/cm³).
    pub charge_density_stddev: Array2<F>,
    /// Number of accepted frames.
    pub n_frames: usize,
}

impl Compute for LinearDensity {
    type Input<'a> = &'a [LinearDensityFrame<'a>];
    type Output = LinearDensityResult;
    fn compute(&self, frames: Self::Input<'_>) -> Result<Self::Output, ComputeError> {
        self.accumulator().fold(frames.iter().copied())
    }
}

impl Stream for LinearDensity {
    type Accumulator = LinearDensityAccumulator;
    fn accumulator(&self) -> Self::Accumulator {
        LinearDensityAccumulator {
            width: self.bin_size as f32,
            grid: None,
        }
    }
}

/// Running per-slab first and second moments.
#[derive(Debug, Clone)]
pub struct LinearDensityAccumulator {
    width: f32,
    grid: Option<Grid>,
}

#[derive(Debug, Clone)]
struct Grid {
    simbox: SimBox,
    lengths: [f32; 3],
    grouped: bool,
    edges: Array1<F>,
    volumes: Array1<F>,
    scratch: Vec<[F; 2]>,
    block: Vec<[F; 2]>,
    members: Vec<(u64, usize)>,
    moments: Vec<[F; 4]>,
    n_frames: usize,
}

impl Grid {
    fn new(frame: LinearDensityFrame<'_>, width: f32) -> Result<Self, ComputeError> {
        let matrix = frame.simbox.matrix();
        let lengths: [f32; 3] = std::array::from_fn(|d| matrix[d][d] as f32);
        let volume = lengths.iter().product::<f32>();
        if frame.simbox.pbc() != [true; 3]
            || !matrix.iter().enumerate().all(|(d, row)| {
                row.iter()
                    .enumerate()
                    .all(|(i, &v)| if i == d { v > 0.0 } else { v == 0.0 })
            })
            || !volume.is_finite()
            || volume <= 0.0
        {
            return Err(ComputeError::OutOfRange {
                field: "periodic axis-aligned box",
                value: format!("{matrix:?}"),
            });
        }
        // NumPy float32 floor_divide removes the remainder before rounding
        // the quotient. An ordinary division can round up across an integer.
        let counts = lengths.map(|x| ((x - x % width) / width).round() as usize);
        let n = *counts.iter().max().unwrap();
        // Bound the scratch and output footprint and keep float32 edges distinct.
        if counts.contains(&0) || n > 1_000_000 {
            return Err(ComputeError::OutOfRange {
                field: "bins per axis (1..=1000000)",
                value: format!("{counts:?}"),
            });
        }
        let end = lengths.into_iter().fold(0.0, f32::max);
        let step = end / n as f32;
        let mut edges = Array1::from_iter((0..=n).map(|i| F::from(i as f32 * step)));
        edges[n] = F::from(end);
        Ok(Self {
            simbox: frame.simbox.clone(),
            lengths,
            grouped: frame.partition.is_some(),
            edges,
            volumes: Array1::from_iter(counts.map(|c| F::from(volume) / c as F)),
            scratch: vec![[0.; 2]; 3 * n],
            block: Vec::new(),
            members: Vec::new(),
            moments: vec![[0.; 4]; 3 * n],
            n_frames: 0,
        })
    }

    fn add(&mut self, frame: LinearDensityFrame<'_>) -> Result<(), ComputeError> {
        let n = self.edges.len() - 1;
        let end = self.edges[n];
        let scale = n as F / end;
        self.scratch.fill([0.; 2]);
        // Match numpy.histogram's independent weighted bincount blocks.
        const BLOCK: usize = 65536;
        let mut deposit = |i: usize, p: [F; 3], mass: F, charge: F| {
            if i == BLOCK {
                self.block.resize(3 * n, [0.; 2]);
            }
            if i >= BLOCK && i.is_multiple_of(BLOCK) {
                if i > BLOCK {
                    merge(&mut self.scratch, &self.block);
                }
                self.block.fill([0.; 2]);
            }
            let bins = if i < BLOCK {
                &mut self.scratch
            } else {
                &mut self.block
            };
            for (d, x) in p.into_iter().enumerate() {
                if !(0.0..=end).contains(&x) {
                    continue;
                }
                let mut j = ((x * scale) as usize).min(n - 1);
                if x < self.edges[j] {
                    j -= 1;
                } else if j + 1 < n && x >= self.edges[j + 1] {
                    j += 1;
                }
                let pair = &mut bins[d * n + j];
                pair[0] += mass;
                pair[1] += charge;
            }
        };
        let lengths = self.lengths;
        let origin = self.simbox.origin();
        let position = |i: usize| {
            std::array::from_fn::<_, 3, _>(|d| (frame.positions[[i, d]] - origin[d]) as f32)
        };
        let sites = if let Some(groups) = frame.partition {
            // Stable key order preserves member summation and compound order.
            // Anchor subtraction can move a center across an exact slab edge.
            let members = &mut self.members;
            members.clear();
            members
                .extend((0..groups.n_items()).filter_map(|i| groups.group_of(i).map(|k| (k, i))));
            members.sort_by_key(|&(k, _)| k);
            let mut count = 0;
            for group in members.chunk_by(|a, b| a.0 == b.0) {
                let mass = compound_sum(group, frame.masses);
                let charge = compound_sum(group, frame.charges);
                // MDAnalysis uses einsum for the numerator, in member order.
                let mut sum = [0.; 3];
                for &(_, i) in group {
                    for (d, x) in position(i).into_iter().enumerate() {
                        sum[d] += frame.masses[i] * F::from(x);
                    }
                }
                if mass == 0. || !mass.is_finite() {
                    return Err(ComputeError::OutOfRange {
                        field: "compound mass",
                        value: mass.to_string(),
                    });
                }
                let shift = std::array::from_fn::<_, 3, _>(|d| {
                    let center = (sum[d] / mass) as f32;
                    wrap(center, lengths[d]) - center
                });
                if shift != [0.; 3] {
                    sum = [0.; 3];
                    for &(_, i) in group {
                        for (d, x) in position(i).into_iter().enumerate() {
                            sum[d] += frame.masses[i] * F::from(x + shift[d]);
                        }
                    }
                }
                if !sum.iter().all(|x| x.is_finite()) {
                    return Err(ComputeError::NonFinite {
                        where_: "compound center",
                        index: count,
                    });
                }
                deposit(count, sum.map(|x| x / mass), mass, charge);
                count += 1;
            }
            count
        } else {
            for i in 0..frame.positions.nrows() {
                let p = position(i);
                deposit(
                    i,
                    std::array::from_fn(|d| F::from(wrap(p[d], lengths[d]))),
                    frame.masses[i],
                    frame.charges[i],
                );
            }
            frame.positions.nrows()
        };
        if sites > BLOCK {
            merge(&mut self.scratch, &self.block);
        }
        for (index, ([m, q], s)) in self.scratch.iter().zip(&self.moments).enumerate() {
            if !(s[2] + m * m).is_finite() || !(s[3] + q * q).is_finite() {
                return Err(ComputeError::NonFinite {
                    where_: "slab second moment",
                    index,
                });
            }
        }
        for (&[m, q], s) in self.scratch.iter().zip(&mut self.moments) {
            s[0] += m;
            s[1] += q;
            s[2] += m * m;
            s[3] += q * q;
        }
        self.n_frames += 1;
        Ok(())
    }
}

// Match NumPy's contiguous pairwise sum for MDAnalysis compound weights.
// The order affects both charge cancellation and the side of a slab edge
// on which the center lands. Gather through the partition without copying.
fn compound_sum(group: &[(u64, usize)], weights: ArrayView1<'_, F>) -> F {
    if group.len() > 128 {
        let (left, right) = group.split_at(group.len() / 2 / 8 * 8);
        return compound_sum(left, weights) + compound_sum(right, weights);
    }
    let (blocks, tail) = group.as_chunks::<8>();
    let mut lanes = [0.; 8];
    for block in blocks {
        for (lane, &(_, i)) in lanes.iter_mut().zip(block) {
            *lane += weights[i];
        }
    }
    let [a, b, c, d, e, f, g, h] = lanes;
    let mut sum = ((a + b) + (c + d)) + ((e + f) + (g + h));
    for &(_, i) in tail {
        sum += weights[i];
    }
    sum
}

fn merge(total: &mut [[F; 2]], block: &[[F; 2]]) {
    for (a, b) in total.iter_mut().zip(block) {
        a[0] += b[0];
        a[1] += b[1];
    }
}

// MDAnalysis stores positions and compound translations as float32.
fn wrap(mut x: f32, length: f32) -> f32 {
    if x < -length || x >= 2. * length {
        // MDAnalysis _ortho_pbc multiplies by the f64 reciprocal. Division
        // can choose a different image at an exact multiple of the side.
        let images = (F::from(x) * F::from(length).recip()).floor();
        // Beyond the exact integer range, a rounded image count can lose whole boxes.
        if images.abs() > 16_777_216. {
            x %= length;
        } else {
            x -= images as f32 * length;
            // Multi-box shifts only recheck the face originally crossed.
            // Preserve upper-face rounding for the slab histogram.
            if images < 0. {
                return if x < 0. { x + length } else { x };
            }
            return if x >= length { x - length } else { x };
        }
    }
    if x < 0. {
        x += length;
    }
    if x >= length {
        x -= length;
    }
    x
}

impl Accumulate for LinearDensityAccumulator {
    type Item<'a> = LinearDensityFrame<'a>;
    type Output = LinearDensityResult;
    fn push(&mut self, frame: Self::Item<'_>) -> Result<(), ComputeError> {
        let n = frame.positions.nrows();
        for (what, expected, got) in [
            ("position columns", 3, frame.positions.ncols()),
            ("masses", n, frame.masses.len()),
            ("charges", n, frame.charges.len()),
            ("partition", n, frame.partition.map_or(n, |p| p.n_items())),
        ] {
            if expected != got {
                return Err(ComputeError::DimensionMismatch {
                    what,
                    expected,
                    got,
                });
            }
        }
        let origin = frame.simbox.origin();
        for (i, row) in frame.positions.outer_iter().enumerate() {
            if !(0..3).all(|d| ((row[d] - origin[d]) as f32).is_finite()) {
                return Err(ComputeError::NonFinite {
                    where_: "positions",
                    index: i,
                });
            }
            if !frame.masses[i].is_finite() || frame.masses[i] < 0. {
                return Err(ComputeError::OutOfRange {
                    field: "mass",
                    value: frame.masses[i].to_string(),
                });
            }
            if !frame.charges[i].is_finite() {
                return Err(ComputeError::NonFinite {
                    where_: "charges",
                    index: i,
                });
            }
        }
        if let Some(grid) = &mut self.grid {
            if !grid.simbox.approx_eq(frame.simbox, 0.) || grid.grouped != frame.partition.is_some()
            {
                return Err(ComputeError::BadShape {
                    expected: "fixed box and grouping mode".into(),
                    got: "changed box or partition mode".into(),
                });
            }
            grid.add(frame)
        } else {
            let mut grid = Grid::new(frame, self.width)?;
            grid.add(frame)?;
            self.grid = Some(grid);
            Ok(())
        }
    }

    fn finish(&self) -> Result<Self::Output, ComputeError> {
        let grid = self.grid.as_ref().ok_or(ComputeError::EmptyInput)?;
        let n = grid.edges.len() - 1;
        let t = grid.n_frames as F;
        let profile = |k: usize| {
            Array2::from_shape_fn((3, n), |(d, j)| {
                let s = grid.moments[d * n + j];
                let mean = s[k % 2] / t;
                let value = if k < 2 {
                    mean
                } else {
                    (s[k] / t - mean * mean).max(0.).sqrt()
                };
                value / (6.02214129e23 * 1e-24 * grid.volumes[d])
            })
        };
        Ok(LinearDensityResult {
            bin_edges: grid.edges.clone(),
            slice_volumes: grid.volumes.clone(),
            mass_density: profile(0),
            charge_density: profile(1),
            mass_density_stddev: profile(2),
            charge_density_stddev: profile(3),
            n_frames: grid.n_frames,
        })
    }
}

crate::compute::spec::compute_spec! {
    LinearDensity as "LinearDensity", Frames;
    params |s| { bin_size: Float = LinearDensity::DEFAULT_BIN_SIZE => s.bin_size; }
    inputs {
        positions: Positions;
        simbox: SimBox;
        masses: Scalars;
        charges: Scalars;
        partition: Partition, optional;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::Cell;
    use ndarray::array;

    #[test]
    fn negative_images_near_the_upper_face() {
        let cell = SimBox::new(Cell::Lengths([9.3, 77., 77.]), [0.; 3], [true; 3]).unwrap();
        // In f32, -102.3 lies just below -11 box lengths. On the second
        // axis -7 * 77 times the f64 reciprocal rounds just below -7,
        // so the eight-box translation lands on the inclusive final edge.
        let positions = array![[-102.3, -7. * 77., -77.]];
        let masses = array![1.];
        let charges = array![-1.];
        let frame = LinearDensityFrame {
            positions: positions.view(),
            simbox: &cell,
            masses: masses.view(),
            charges: charges.view(),
            partition: None,
        };
        let r = LinearDensity::new(1.).unwrap().compute(&[frame]).unwrap();
        for (axis, bin) in [9, 76, 0].into_iter().enumerate() {
            let density = 1. / (6.02214129e23 * 1e-24 * r.slice_volumes[axis]);
            assert_eq!(r.mass_density[[axis, bin]], density);
            assert_eq!(r.charge_density[[axis, bin]], -density);
        }
    }

    #[test]
    fn shared_edges_and_signed_moments() {
        let cell = SimBox::new(Cell::Lengths([5., 7., 10.]), [1.; 3], [true; 3]).unwrap();
        let p = array![[1., 1., -19.], [5., 1., 21.]];
        let q = array![[1., 1., 1.], [1., 1., 1.]];
        let masses = array![1., 3.];
        let charges = array![2., -2.];
        let a = LinearDensityFrame {
            positions: p.view(),
            simbox: &cell,
            masses: masses.view(),
            charges: charges.view(),
            partition: None,
        };
        let b = LinearDensityFrame {
            positions: q.view(),
            ..a
        };
        let method = LinearDensity::new(3.).unwrap();
        let frames = [a, b];
        let r = method.compute(&frames).unwrap();
        let mut stream = method.accumulator();
        stream.push(a).unwrap();
        assert!(
            stream
                .finish()
                .unwrap()
                .mass_density_stddev
                .iter()
                .all(|&x| x == 0.)
        );
        stream.push(b).unwrap();
        assert_eq!(stream.finish().unwrap(), r);
        assert_eq!(r.slice_volumes, array![350., 175., 350. / 3.]);
        assert_eq!(r.bin_edges.len(), 4);
        let norm = 6.02214129e23 * 1e-24 * 350.;
        assert_eq!(r.mass_density.row(0), array![2.5 / norm, 1.5 / norm, 0.]);
        assert_eq!(r.mass_density_stddev[[0, 0]], 1.5 / norm);
        assert_eq!(r.charge_density[[0, 1]], -1. / norm);
        assert_eq!(r.charge_density_stddev[[0, 1]], 1. / norm);
        assert_eq!(r.charge_density_stddev[[2, 0]], 0.);
    }

    #[test]
    fn adjacent_edges_and_translated_compounds() {
        let cell = SimBox::new(Cell::Lengths([8.; 3]), [0.; 3], [true; 3]).unwrap();
        let p = array![
            [F::from(4f32.next_down()), 0., 0.],
            [4., 0., 0.],
            [F::from(4f32.next_up()), 0., 0.]
        ];
        let masses = array![1., 2., 3.];
        let charges = array![0., 1., -1.];
        let a = LinearDensityFrame {
            positions: p.view(),
            simbox: &cell,
            masses: masses.view(),
            charges: charges.view(),
            partition: None,
        };
        let method = LinearDensity::new(4.).unwrap();
        let r = method.compute(std::slice::from_ref(&a)).unwrap();
        let norm = 6.02214129e23 * 1e-24 * 256.;
        assert_eq!(r.mass_density.row(0), array![1. / norm, 5. / norm]);
        let p = array![[7., 0., 0.], [1., 0., 0.], [15., 0., 0.]];
        let labels = vec![10u64, 4, 10];
        // (7 + 3*15)/4 = 13 wraps to 5, while wrapping each member gives 7.
        let grouped = LinearDensityFrame {
            positions: p.view(),
            partition: Some(&labels),
            ..a
        };
        let r = LinearDensity::new(2.).unwrap().compute(&[grouped]).unwrap();
        assert_eq!(r.mass_density[[0, 2]], 8. / norm);
        assert_eq!(r.charge_density[[0, 2]], -2. / norm);
    }

    #[test]
    fn fractional_compound_weights_at_slab_edge() {
        let cell = SimBox::new(Cell::Lengths([4.; 3]), [0.; 3], [true; 3]).unwrap();
        let positions = Array2::ones((8, 3));
        let masses = Array1::from_elem(8, 0.1);
        let charges = array![0.1, 0.1, 0.1, 0.1, -0.1, -0.1, -0.1, -0.1];
        let labels = vec![0u64; 8];
        let frame = LinearDensityFrame {
            positions: positions.view(),
            simbox: &cell,
            masses: masses.view(),
            charges: charges.view(),
            partition: Some(&labels),
        };
        let r = LinearDensity::new(1.).unwrap().compute(&[frame]).unwrap();
        // Eight sequential additions of 0.1 fall one ulp below the pairwise
        // mass 0.8, so the computed center lies just below the edge at 1.
        let norm = 6.02214129e23 * 1e-24 * 16.;
        assert_eq!(r.mass_density.row(0), array![0.8 / norm, 0., 0., 0.]);
        assert!(r.charge_density.iter().all(|&q| q == 0.));
    }

    #[test]
    fn direct_mass_center_on_edge() {
        let cell = SimBox::new(Cell::Lengths([8.; 3]), [0.; 3], [true; 3]).unwrap();
        let p = array![[3., 0., 0.], [-10., 0., 0.]];
        let masses = array![3.1, 3.1 / 12.];
        let labels = vec![1u64, 1];
        // Direct sum gives 2 exactly. Subtracting the first atom before
        // weighting and adding it back rounds just below the edge.
        let frame = LinearDensityFrame {
            positions: p.view(),
            simbox: &cell,
            masses: masses.view(),
            charges: masses.view(),
            partition: Some(&labels),
        };
        let r = LinearDensity::new(2.).unwrap().compute(&[frame]).unwrap();
        assert!(r.mass_density[[0, 1]] > 0.);
    }

    #[test]
    fn rejection_preserves_stream() {
        let cell = SimBox::new(Cell::Lengths([8.; 3]), [0.; 3], [true; 3]).unwrap();
        let other = SimBox::new(Cell::Lengths([9.; 3]), [0.; 3], [true; 3]).unwrap();
        let p = array![[1., 2., 3.]];
        let weights = array![1.];
        let zero = array![0.];
        let bad = array![F::NAN];
        let labels = vec![7u64];
        let a = LinearDensityFrame {
            positions: p.view(),
            simbox: &cell,
            masses: weights.view(),
            charges: weights.view(),
            partition: Some(&labels),
        };
        assert!(LinearDensity::new(0.).is_err());
        for width in [9., 1e-15] {
            assert!(
                LinearDensity::new(width)
                    .unwrap()
                    .compute(std::slice::from_ref(&a))
                    .is_err()
            );
        }
        let mut stream = LinearDensity::new(2.).unwrap().accumulator();
        assert!(
            stream
                .push(LinearDensityFrame {
                    masses: zero.view(),
                    ..a
                })
                .is_err()
        );
        assert!(stream.finish().is_err());
        stream.push(a).unwrap();
        let before = stream.finish().unwrap();
        for invalid in [
            LinearDensityFrame {
                simbox: &other,
                ..a
            },
            LinearDensityFrame {
                partition: None,
                ..a
            },
            LinearDensityFrame {
                charges: bad.view(),
                ..a
            },
            LinearDensityFrame {
                masses: zero.view(),
                ..a
            },
        ] {
            assert!(stream.push(invalid).is_err());
            assert_eq!(stream.finish().unwrap(), before);
        }
    }
}
