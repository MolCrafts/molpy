//! Relax periodic contacts in rigid-body coordinates.

use crate::core::{BoxKind, Frame, MolRsError, NeighborList, keys};
use crate::op::vec3::{add, cross, dot, norm, scale, sub};
use crate::op::{F, Fnx3, Idx, Quat, Vec3, quat_mul, quat_norm, rotate_by_quat, to_vec3};
use indexmap::IndexMap;
use rand::{RngExt, SeedableRng, rngs::StdRng, seq::SliceRandom};
use std::array;

/// Seeded rigid packing in a fully periodic orthorhombic box.
///
/// Each distinct unsigned `atoms.mol_id` value defines one rigid body. Supply
/// whole, unwrapped molecules in Å. A shuffled lattice of centroids and uniform
/// random orientations seed a relaxation of quadratic contact penalties. Only
/// translations and proper rotations are allowed. The result is an initial
/// configuration and requires equilibration before sampling.
///
/// # Examples
///
/// Assign the returned coordinates to keep the other columns.
///
/// ```
/// use molrs::builder::RigidPacker;
/// use molrs::core::{Cell, Frame, SimBox};
/// use ndarray::array;
///
/// let mut frame = Frame::new();
/// frame.simbox = Some(SimBox::new(Cell::Lengths([9.; 3]), [0.; 3], [true; 3])?);
/// frame.set_coords(array![[0.,0.,0.], [1.,0.,0.], [0.,0.,0.]].view())?;
/// frame["atoms"].insert("mol_id", array![1u64,1,2].into_dyn(), None)?;
/// let xyz = RigidPacker::new(2., 137, 1000)?.pack(&frame)?;
/// frame.set_coords(xyz.view())?;
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Copy, Debug)]
pub struct RigidPacker {
    min_distance: F,
    seed: u64,
    max_steps: usize,
}

impl RigidPacker {
    /// Set the required separation (Å), random seed and relaxation budget.
    ///
    /// # Errors
    ///
    /// The separation must be finite and positive and the budget at least one.
    pub fn new(min_distance: F, seed: u64, max_steps: usize) -> Result<Self, MolRsError> {
        if !min_distance.is_finite() || min_distance <= 0. {
            return Err(MolRsError::validation(
                "min_distance must be finite and positive",
            ));
        }
        if max_steps == 0 {
            return Err(MolRsError::validation("max_steps must be positive"));
        }
        Ok(Self {
            min_distance,
            seed,
            max_steps,
        })
    }

    /// Return unwrapped N × 3 coordinates in input row order, with each
    /// centroid in the primary cell. The cutoff applies across periodic
    /// boundaries, including between a molecule and its replicas.
    ///
    /// # Errors
    ///
    /// Invalid coordinates, missing group identities, a cross-group bond,
    /// an unsuitable cell or any remaining overlap at the step limit.
    pub fn pack(&self, frame: &Frame) -> Result<Fnx3, MolRsError> {
        let cell = frame
            .simbox
            .as_ref()
            .filter(|bx| bx.pbc() == [true; 3] && matches!(bx.kind(), BoxKind::Ortho { .. }))
            .ok_or_else(|| {
                MolRsError::validation("packing requires a fully periodic orthorhombic box")
            })?;
        let origin = cell.origin();
        let lengths: Vec3 = array::from_fn(|d| cell.matrix()[d][d]);
        if lengths
            .iter()
            .any(|&l| !l.is_finite() || l < self.min_distance)
            || origin.iter().any(|x| !x.is_finite())
        {
            return Err(MolRsError::validation(
                "invalid box or a periodic length below min_distance",
            ));
        }
        let mut system = Assembly::seed(frame, origin, lengths, self.seed, self.min_distance)?;
        // A margin lets an isolated pair reach the target in finite time.
        // Always check against the user's exact lower bound.
        let target = self.min_distance * 1.002;
        let n_cells: F = lengths.iter().map(|l| (l / target).max(1.)).product();
        let mut pairs = if n_cells > 16. * system.groups.len() as F {
            NeighborList::aabb(target)
        } else {
            NeighborList::new(target)
        }
        .map_err(|err| MolRsError::validation(err.to_string()))?;
        let mut fire = Fire::default();
        let mut xyz = Fnx3::zeros((system.groups.len(), 3));
        for step in 0..=self.max_steps {
            system.positions(&mut xyz)?;
            if step == 0 {
                pairs.build(&xyz, cell);
            } else {
                pairs.update(&xyz);
            }
            let nearest = system.overlaps(&pairs, lengths, target);
            if nearest >= self.min_distance {
                return Ok(xyz);
            }
            if step == self.max_steps {
                return Err(MolRsError::validation(format!(
                    "packing did not converge after {step} steps: closest contact {nearest:.8} Å below {} Å",
                    self.min_distance
                )));
            }
            fire.advance(&mut system.bodies, origin, lengths, self.min_distance);
        }
        unreachable!("a final overlap check always returns")
    }
}

// Scaling angles by the body radius gives all six components length units
// and the corresponding torques units of force.
#[derive(Clone, Copy, Debug, Default)]
struct Motion {
    linear: Vec3,
    angular: Vec3,
}

impl Motion {
    fn dot(self, other: Self) -> F {
        dot(self.linear, other.linear) + dot(self.angular, other.angular)
    }

    fn combine(self, a: F, other: Self, b: F) -> Self {
        Self {
            linear: add(scale(self.linear, a), scale(other.linear, b)),
            angular: add(scale(self.angular, a), scale(other.angular, b)),
        }
    }
}

struct Body {
    center: Vec3,
    pose: Quat,
    radius: F,
    count: usize,
    force: Motion,
    velocity: Motion,
}

struct Assembly {
    groups: Vec<usize>,
    bodies: Vec<Body>,
    local: Vec<Vec3>,
    rotated: Vec<Vec3>,
}

impl Assembly {
    fn seed(
        frame: &Frame,
        origin: Vec3,
        lengths: Vec3,
        seed: u64,
        gap: F,
    ) -> Result<Self, MolRsError> {
        let xyz = frame.coords()?;
        if xyz.nrows() == 0 || xyz.nrows() > u32::MAX as usize || xyz.iter().any(|v| !v.is_finite())
        {
            return Err(MolRsError::validation(
                "packing needs a nonempty set of finite atom coordinates",
            ));
        }
        let atoms = &frame["atoms"];
        let mol = atoms
            .get(keys::MOL_ID)
            .and_then(|c| c.get::<Idx>())
            .filter(|a| a.ndim() == 1)
            .ok_or_else(|| {
                MolRsError::validation("packing requires a one-dimensional unsigned mol_id column")
            })?;
        for name in [keys::X, keys::Y, keys::Z, keys::MOL_ID] {
            if atoms.validity(name).is_some() {
                return Err(MolRsError::validation(format!(
                    "cannot pack null {name} rows"
                )));
            }
        }
        for key in [keys::IX, keys::IY, keys::IZ] {
            if let Some(column) = atoms.get(key)
                && (atoms.validity(key).is_some()
                    || column
                        .get::<i32>()
                        .is_none_or(|v| v.iter().any(|&i| i != 0)))
            {
                return Err(MolRsError::validation(
                    "unwrap molecules and clear image flags before packing",
                ));
            }
        }
        let mut index = IndexMap::<Idx, Vec<usize>>::new();
        let mut groups = Vec::with_capacity(xyz.nrows());
        for (i, &id) in mol.iter().enumerate() {
            let entry = index.entry(id);
            groups.push(entry.index());
            entry.or_default().push(i);
        }
        if let Some(bonds) = frame.get("bonds")
            && bonds.n_rows().unwrap_or(0) > 0
        {
            let endpoint = |k: &str| {
                bonds
                    .get(k)
                    .and_then(|col| col.get::<Idx>())
                    .filter(|col| col.ndim() == 1 && bonds.validity(k).is_none())
                    .ok_or_else(|| {
                        MolRsError::validation(format!("invalid bond endpoint column {k}"))
                    })
            };
            for (&i, &j) in endpoint(keys::ATOMI)?.iter().zip(endpoint(keys::ATOMJ)?) {
                if i >= groups.len() as Idx
                    || j >= groups.len() as Idx
                    || groups[i as usize] != groups[j as usize]
                {
                    return Err(MolRsError::validation("bond outside a single mol_id group"));
                }
            }
        }
        let mut rng = StdRng::seed_from_u64(seed);
        let centers = lattice(index.len(), origin, lengths, &mut rng);
        let mut local = vec![[0.; 3]; groups.len()];
        let mut bodies = Vec::with_capacity(index.len());
        for (rows, center) in index.values().zip(centers) {
            let centroid = scale(
                rows.iter()
                    .fold([0.; 3], |r, &i| add(r, to_vec3(xyz.row(i)))),
                1. / rows.len() as F,
            );
            let mut radius = gap * 0.5;
            for &i in rows {
                local[i] = sub(to_vec3(xyz.row(i)), centroid);
                radius = radius.max(norm(local[i]));
            }
            // Two circles with complementary squared radii give a uniform
            // unit quaternion and a Haar-distributed proper rotation.
            let u = rng.random::<F>();
            let mut circle = || (std::f64::consts::TAU * rng.random::<F>()).sin_cos();
            let (s, c) = circle();
            let (v, w) = circle();
            let (a, b) = (u.sqrt(), (1. - u).sqrt());
            bodies.push(Body {
                center,
                pose: [a * c, a * s, b * v, b * w],
                radius,
                count: rows.len(),
                force: Motion::default(),
                velocity: Motion::default(),
            });
        }
        Ok(Self {
            rotated: vec![[0.; 3]; groups.len()],
            groups,
            bodies,
            local,
        })
    }

    fn positions(&mut self, xyz: &mut Fnx3) -> Result<(), MolRsError> {
        for (i, &group) in self.groups.iter().enumerate() {
            let body = &self.bodies[group];
            self.rotated[i] = rotate_by_quat(body.pose, self.local[i]);
            let r = add(body.center, self.rotated[i]);
            for d in 0..3 {
                if !r[d].is_finite() {
                    return Err(MolRsError::validation("non-finite packing coordinates"));
                }
                xyz[[i, d]] = r[d];
            }
        }
        Ok(())
    }

    fn overlaps(&mut self, pairs: &NeighborList, lengths: Vec3, target: F) -> F {
        for body in &mut self.bodies {
            body.force = Motion::default();
        }
        let mut nearest = target;
        pairs.for_each_pair(|p| {
            let (i, j) = (p.i as usize, p.j as usize);
            let (a, b) = (self.groups[i], self.groups[j]);
            let mut delta = p.disp;
            if a == b {
                // Only the zero-image contact is internal. When it is
                // already the nearest image, the next one differs along
                // the axis with the smallest increase in squared distance.
                let raw = sub(self.rotated[j], self.rotated[i]);
                if (0..3).all(|d| raw[d].abs() <= lengths[d] * 0.5) {
                    let cost = |d: usize| lengths[d] * (lengths[d] - 2. * raw[d].abs());
                    let axis = (0..3)
                        .min_by(|&u, &v| cost(u).total_cmp(&cost(v)))
                        .expect("three axes");
                    delta = raw;
                    delta[axis] -= lengths[axis].copysign(raw[axis]);
                }
            }
            let r = norm(delta);
            if r >= target {
                return;
            }
            nearest = nearest.min(r);
            let f = if r == 0. {
                [target, 0., 0.]
            } else {
                scale(delta, (target - r) / r)
            };
            for (k, g, sign) in [(i, a, -1.), (j, b, 1.)] {
                let body = &mut self.bodies[g];
                let force = scale(f, sign / body.count as F);
                body.force.linear = add(body.force.linear, force);
                body.force.angular = add(
                    body.force.angular,
                    scale(cross(self.rotated[k], force), 1. / body.radius),
                );
            }
        });
        nearest
    }
}

// Subdivide the widest spacing, then draw without replacement. A small
// independent jitter breaks symmetry even for single-site bodies.
fn lattice(n: usize, origin: Vec3, lengths: Vec3, rng: &mut StdRng) -> Vec<Vec3> {
    let mut dims = [1usize; 3];
    while dims.iter().product::<usize>() < n {
        let width = |d: usize| lengths[d] / dims[d] as F;
        let axis = (0..3)
            .max_by(|&i, &j| width(i).total_cmp(&width(j)))
            .expect("three axes");
        dims[axis] += 1;
    }
    let mut sites: Vec<_> = (0..dims.iter().product()).collect();
    sites.shuffle(rng);
    sites
        .into_iter()
        .take(n)
        .map(|mut index| {
            array::from_fn(|d| {
                let i = index % dims[d];
                index /= dims[d];
                origin[d] + (i as F + rng.random_range(0.4..0.6)) * lengths[d] / dims[d] as F
            })
        })
        .collect()
}

// Fast inertial relaxation (FIRE). Reset the momentum after an uphill
// step and cap the displacement of every rigid body to a fraction of the gap.
struct Fire {
    dt: F,
    mix: F,
    downhill: usize,
}

impl Default for Fire {
    fn default() -> Self {
        Self {
            dt: 0.4,
            mix: 0.1,
            downhill: 0,
        }
    }
}

impl Fire {
    fn advance(&mut self, bodies: &mut [Body], origin: Vec3, lengths: Vec3, gap: F) {
        let (mut power, mut f2, mut v2) = (0., 0., 0.);
        for b in bodies.iter() {
            power += b.velocity.dot(b.force);
            f2 += b.force.dot(b.force);
            v2 += b.velocity.dot(b.velocity);
        }
        let (keep, align) = if power > 0. {
            self.downhill += 1;
            if self.downhill > 5 {
                self.dt = (self.dt * 1.1).min(1.2);
                self.mix *= 0.99;
            }
            (1. - self.mix, self.mix * (v2 / f2).sqrt())
        } else {
            if v2 > 0. {
                self.dt *= 0.5;
            }
            self.mix = 0.1;
            self.downhill = 0;
            (0., 0.)
        };
        for b in bodies {
            b.velocity = b.velocity.combine(keep, b.force, align + self.dt);
            let speed = norm(b.velocity.linear) + norm(b.velocity.angular);
            let step = if speed > 0. {
                self.dt.min(0.15 * gap / speed)
            } else {
                self.dt
            };
            let center = add(b.center, scale(b.velocity.linear, step));
            b.center =
                array::from_fn(|d| origin[d] + (center[d] - origin[d]).rem_euclid(lengths[d]));
            let omega = norm(b.velocity.angular);
            if omega > 0. {
                let (s, c) = (0.5 * step * omega / b.radius).sin_cos();
                let [x, y, z] = scale(b.velocity.angular, s / omega);
                let q = quat_mul([c, x, y, z], b.pose);
                let length = quat_norm(q);
                b.pose = q.map(|v| v / length);
            }
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{Cell, SimBox};
    use crate::op::det3;
    use ndarray::{Array1, array};

    fn sample(length: F, n: usize) -> Frame {
        let mut frame = Frame::new();
        // Four interleaved sites per chiral body, arbitrary molecule numbers.
        let sites = [[0., 0., 0.], [1.5, 0., 0.], [0., 1.4, 0.], [0., 0., 1.2]];
        let coords = Fnx3::from_shape_fn((4 * n, 3), |(i, d)| sites[i / n][d] + d as F);
        frame.set_coords(coords.view()).unwrap();
        frame["atoms"]
            .insert(
                "mol_id",
                Array1::from_shape_fn(4 * n, |i| ((i % n) * 13 + 25) as u64).into_dyn(),
                None,
            )
            .unwrap();
        frame.simbox = Some(
            SimBox::new(
                Cell::Lengths([length, length * 1.1, length]),
                [2., -4., 8.],
                [true; 3],
            )
            .unwrap(),
        );
        frame
    }

    #[test]
    fn interleaved_rigid_bodies_preserve_orientation_and_all_periodic_gaps() {
        let n = 64;
        let frame = sample(13., n);
        let old = frame.coords().unwrap();
        let packer = RigidPacker::new(2., 42, 1000).unwrap();
        let xyz = packer.pack(&frame).unwrap();
        assert_eq!(xyz, packer.pack(&frame).unwrap());
        assert_ne!(
            xyz,
            RigidPacker::new(2., 41, 1000)
                .unwrap()
                .pack(&frame)
                .unwrap()
        );
        assert_eq!(old, frame.coords().unwrap());
        let bx = frame.simbox.as_ref().unwrap();
        let mic = bx.mic();
        for i in 0..n {
            let p = |k: usize| to_vec3(xyz.row(i + n * k));
            let center: [F; 3] = std::array::from_fn(|a| (0..4).map(|k| p(k)[a]).sum::<F>() / 4.);
            for (a, x) in center.into_iter().enumerate() {
                assert!((bx.origin()[a]..bx.origin()[a] + bx.lengths()[a]).contains(&x));
            }
            let orientation = det3(&[sub(p(1), p(0)), sub(p(2), p(0)), sub(p(3), p(0))]);
            assert!((orientation - 1.5 * 1.4 * 1.2).abs() < 1e-12);
        }
        for i in 0..4 * n {
            for j in i + 1..4 * n {
                let delta = sub(to_vec3(xyz.row(i)), to_vec3(xyz.row(j)));
                if i % n == j % n {
                    let original = sub(to_vec3(old.row(i)), to_vec3(old.row(j)));
                    assert!((norm(delta) - norm(original)).abs() < 1e-12);
                } else {
                    assert!(norm(mic.apply(delta)) >= 2.);
                }
            }
        }
    }

    #[test]
    fn no_cross_group_bonds_or_stale_images() {
        use crate::core::Block;
        let packer = RigidPacker::new(1.0, 1, 10).unwrap();
        let mut f = sample(20., 2);
        let mut bonds = Block::new();
        bonds
            .insert("atomi", array![0u64].into_dyn(), None)
            .unwrap();
        bonds
            .insert("atomj", array![1u64].into_dyn(), None)
            .unwrap();
        f.insert("bonds", bonds);
        assert!(packer.pack(&f).unwrap_err().to_string().contains("bond"));
        f["bonds"]
            .insert("atomj", array![2u64].into_dyn(), None)
            .unwrap();
        assert!(packer.pack(&f).is_ok());
        f["atoms"]
            .insert("ix", array![0, 0, 1, 0, 0, 0, 0, 0].into_dyn(), None)
            .unwrap();
        assert!(packer.pack(&f).unwrap_err().to_string().contains("image"));
    }

    #[test]
    fn internal_contacts_exclude_only_the_zero_image() {
        // The two sites fit internally, but the periodic image of one is
        // always nearer than the required separation in this small cell.
        let mut f = Frame::new();
        f.set_coords(array![[0., 0., 0.], [1., 0., 0.]].view())
            .unwrap();
        f["atoms"]
            .insert("mol_id", array![7u64, 7].into_dyn(), None)
            .unwrap();
        f.simbox = Some(SimBox::new(Cell::Lengths([2.; 3]), [0.; 3], [true; 3]).unwrap());
        assert!(RigidPacker::new(1.9, 17, 10).unwrap().pack(&f).is_err());
        f.simbox = Some(SimBox::new(Cell::Lengths([10.; 3]), [0.; 3], [true; 3]).unwrap());
        assert!(RigidPacker::new(1.9, 17, 10).unwrap().pack(&f).is_ok());
    }

    #[test]
    fn refuses_unresolved_clashes_and_invalid_inputs() {
        for bad in [0., -1., F::NAN, F::INFINITY] {
            assert!(RigidPacker::new(bad, 1, 100).is_err());
        }
        assert!(RigidPacker::new(1., 1, 0).is_err());
        let p = RigidPacker::new(2., 1, 1).unwrap();
        assert!(
            p.pack(&sample(7., 64))
                .unwrap_err()
                .to_string()
                .contains("converge")
        );
        assert!(p.pack(&sample(1.5, 1)).is_err());
        assert!(p.pack(&sample(10., 0)).is_err());
        let mut frame = sample(10., 2);
        frame.simbox = None;
        assert!(p.pack(&frame).is_err());
        frame.simbox =
            Some(SimBox::new(Cell::Lengths([10.; 3]), [0.; 3], [true, true, false]).unwrap());
        assert!(p.pack(&frame).is_err());
        let mut frame = sample(10., 1);
        frame["atoms"].remove("mol_id");
        assert!(p.pack(&frame).is_err());
        let mut frame = sample(10., 1);
        frame["atoms"]
            .insert("x", array![0., 1., F::NAN, 0.].into_dyn(), None)
            .unwrap();
        assert!(p.pack(&frame).is_err());
    }
}
