//! Maxwell-Boltzmann velocities at an exact temperature, LAMMPS
//! `velocity all create T seed`. Not a hook — draw only.

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Zip};
use rand::SeedableRng;
use rand::rngs::StdRng;

use crate::compute::{CenterOfMass, CenterOfMassInput, Compute, InertiaTensor, InertiaTensorInput};
use crate::op::standard_normal;
use crate::op::vec3::{add, cross, dot, scale, sub};
use crate::op::{Idx, Vec3, eigh_sym_3x3, to_mat3, to_vec3};
use molrs::op::{F, Fnx3};

use super::error::MdError;
use molrs::core::UnitStyle;

/// Velocities at a temperature, in a LAMMPS units style, as
/// `velocity all create T seed` sets them.
///
/// Each component is drawn from a normal of standard deviation
/// `sqrt(boltz T / (m · mvv2e))` (velocities in the style's velocity unit for
/// masses in its mass unit), the centre-of-mass velocity is removed
/// (LAMMPS `mom yes`, the default; [`keep_com`](Self::keep_com) is
/// `mom no`), and the velocities are then scaled so the temperature is `T`
/// exactly, as `Velocity::create` rescales them. The temperature is LAMMPS
/// `compute temp`'s: `Σ m v² · mvv2e / (dof · boltz)` with `dof = 3N − 3`
/// (`extra_dof` = the dimension, removed whether or not the momentum is).
/// LAMMPS draws uniform components by default (`dist uniform`); the
/// distribution here is LAMMPS's `dist gaussian`.
///
/// ```ignore
/// let vel = MaxwellBoltzmann::new(300.0, molrs::core::UnitStyle::Real, 1)?
///     .velocities(pos.view(), mass.view())?;
/// ```
pub struct MaxwellBoltzmann {
    temperature: F,
    units: UnitStyle,
    seed: u64,
    remove_com: bool,
}

impl MaxwellBoltzmann {
    /// Draw at `temperature` (the style's temperature unit); the COM
    /// velocity is removed after the draw ([`keep_com`](Self::keep_com) opts
    /// out).
    ///
    /// # Errors
    ///
    /// [`MdError::Invalid`] for a temperature that is not strictly positive.
    pub fn new(temperature: F, units: UnitStyle, seed: u64) -> Result<Self, MdError> {
        if !temperature.is_finite() || temperature <= 0.0 {
            return Err(MdError::Invalid(
                "MaxwellBoltzmann temperature must be strictly positive".into(),
            ));
        }
        Ok(Self {
            temperature,
            units,
            seed,
            remove_com: true,
        })
    }

    /// Leave the centre-of-mass velocity in the draw (the default removes it).
    #[must_use]
    pub fn keep_com(mut self) -> Self {
        self.remove_com = false;
        self
    }

    /// The temperature drawn at.
    pub fn temperature(&self) -> F {
        self.temperature
    }

    /// RNG seed.
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Whether the centre-of-mass velocity is subtracted after the draw.
    pub fn remove_com(&self) -> bool {
        self.remove_com
    }

    /// The units style the velocities are drawn in.
    pub fn units(&self) -> UnitStyle {
        self.units
    }

    /// Draw `(N, 3)` velocities at exactly [`Self::temperature`].
    ///
    /// # Errors
    ///
    /// [`MdError::Invalid`] for positions that are not `(N, 3)`, masses of
    /// another length or not strictly positive, or fewer than two atoms
    /// (`3N − 3` degrees of freedom leave a single atom no temperature).
    pub fn velocities(
        &self,
        pos: ArrayView2<'_, F>,
        mass: ArrayView1<'_, F>,
    ) -> Result<Fnx3, MdError> {
        let vel = self.draw(pos, mass)?;
        self.rescale(vel, mass, 3 * pos.nrows() - 3)
    }

    /// Sample translations and rotations of rigid molecules at the requested
    /// temperature. Supply whole, unwrapped positions and one molecule label
    /// per atom. Labels may be sparse and atoms may be interleaved.
    ///
    /// A mass-weighted projection of the Gaussian draw preserves the net
    /// momentum and angular momentum of each molecule before rescaling.
    /// A point has three translational degrees of freedom, a linear body has
    /// two additional rotations and a nonlinear body has three. As for
    /// [`Self::velocities`], subtract three global degrees of freedom.
    ///
    /// # Errors
    ///
    /// [`MdError::Invalid`] for invalid positions or masses, mismatched
    /// labels, coincident atoms forming a body of zero inertia or a draw
    /// that cannot be rescaled.
    ///
    /// ```
    /// use molrs::core::UnitStyle;
    /// use molrs::md::MaxwellBoltzmann;
    /// use ndarray::{arr1, arr2};
    /// let pos = arr2(&[[-0.5, 0., 0.], [0.5, 0., 0.]]);
    /// let v = MaxwellBoltzmann::new(300., UnitStyle::Real, 7)?.rigid_velocities(
    ///     pos.view(), arr1(&[1., 1.]).view(), arr1(&[1, 1]).view(),
    /// )?;
    /// assert!((v[[0, 0]] - v[[1, 0]]).abs() < 1e-12);
    /// # Ok::<(), molrs::md::MdError>(())
    /// ```
    pub fn rigid_velocities(
        &self,
        pos: ArrayView2<'_, F>,
        mass: ArrayView1<'_, F>,
        mol_id: ArrayView1<'_, Idx>,
    ) -> Result<Fnx3, MdError> {
        if mol_id.len() != pos.nrows() {
            return Err(MdError::Invalid("expected one mol_id per atom".into()));
        }
        let mut vel = self.draw(pos, mass)?;
        let centers = |positions: ArrayView2<'_, F>| {
            CenterOfMass::new()
                .compute(CenterOfMassInput {
                    positions,
                    simbox: None,
                    partition: &mol_id,
                    masses: mass,
                })
                .map_err(|e| MdError::Invalid(format!("rigid centre: {e}")))
        };
        let coords = centers(pos)?;
        let translation = centers(vel.view())?;
        let inertia = InertiaTensor::new()
            .compute(InertiaTensorInput {
                positions: pos,
                simbox: None,
                partition: &mol_id,
                masses: mass,
            })
            .map_err(|e| MdError::Invalid(format!("rigid inertia: {e}")))?;
        let n_groups = coords.groups.len();
        let mut groups = Vec::with_capacity(pos.nrows());
        let mut sizes = vec![0; n_groups];
        let mut momentum = vec![[0.; 3]; n_groups];
        for (i, key) in mol_id.iter().enumerate() {
            let g = coords
                .groups
                .binary_search(key)
                .map_err(|_| MdError::Invalid("unassigned mol_id".into()))?;
            groups.push(g);
            sizes[g] += 1;
            let r = sub(to_vec3(pos.row(i)), to_vec3(coords.centers.row(g)));
            let v = sub(to_vec3(vel.row(i)), to_vec3(translation.centers.row(g)));
            momentum[g] = add(momentum[g], scale(cross(r, v), mass[i]));
        }
        let mut dof = 3 * n_groups - 3;
        let mut omega = vec![[0.; 3]; n_groups];
        for (g, tensor) in inertia.tensors.outer_iter().enumerate() {
            if sizes[g] == 1 {
                continue;
            }
            let (spin, rank) = angular_velocity(to_mat3(tensor), momentum[g])?;
            omega[g] = spin;
            dof += rank;
        }
        for (i, g) in groups.into_iter().enumerate() {
            let r = sub(to_vec3(pos.row(i)), to_vec3(coords.centers.row(g)));
            let v = add(to_vec3(translation.centers.row(g)), cross(omega[g], r));
            for (d, component) in v.into_iter().enumerate() {
                vel[[i, d]] = component;
            }
        }
        self.rescale(vel, mass, dof)
    }

    fn draw(&self, pos: ArrayView2<'_, F>, mass: ArrayView1<'_, F>) -> Result<Fnx3, MdError> {
        let n = pos.nrows();
        if pos.ncols() != 3 {
            return Err(MdError::Invalid(format!(
                "pos must have shape (N, 3), got {:?}",
                pos.shape()
            )));
        }
        if mass.len() != n {
            return Err(MdError::Invalid(format!(
                "atoms.mass length {} disagrees with n_atoms={n}",
                mass.len()
            )));
        }
        if mass.iter().any(|&m| !m.is_finite() || m <= 0.0) {
            return Err(MdError::Invalid("mass must be strictly positive".into()));
        }
        if n < 2 {
            return Err(MdError::Invalid(format!(
                "MaxwellBoltzmann needs at least two atoms: the temperature counts 3N - 3 \
                 degrees of freedom, none for {n}"
            )));
        }
        let c = self.units.constants();
        let mut rng = StdRng::seed_from_u64(self.seed);
        let mut vel = Array2::<F>::zeros((n, 3));
        Zip::from(vel.rows_mut()).and(mass).for_each(|mut row, &m| {
            let scale = (c.boltz * self.temperature / (m * c.mvv2e)).sqrt();
            for x in row.iter_mut() {
                *x = standard_normal(&mut rng) * scale;
            }
        });
        if self.remove_com {
            let com = Self::com_velocity(vel.view(), mass)?;
            Zip::from(vel.rows_mut()).for_each(|mut v| v -= &com);
        }
        Ok(vel)
    }

    fn rescale(&self, mut vel: Fnx3, mass: ArrayView1<'_, F>, dof: usize) -> Result<Fnx3, MdError> {
        let c = self.units.constants();
        let dof = dof as F;
        let mvv: F = Zip::from(vel.rows())
            .and(mass)
            .fold(0.0, |acc, v, &m| acc + m * v.dot(&v));
        let t = mvv * c.mvv2e / (dof * c.boltz);
        let factor = (self.temperature / t).sqrt();
        if !factor.is_finite() || factor <= 0.0 {
            return Err(MdError::Invalid(
                "MaxwellBoltzmann cannot rescale a zero or non-finite temperature".into(),
            ));
        }
        vel *= factor;
        Ok(vel)
    }

    /// The centre-of-mass velocity: [`CenterOfMass`] on the velocities, no
    /// box, every atom in one group.
    fn com_velocity(vel: ArrayView2<'_, F>, mass: ArrayView1<'_, F>) -> Result<Array1<F>, MdError> {
        let one_group: Vec<u8> = vec![0; vel.nrows()];
        let com = CenterOfMass::new()
            .compute(CenterOfMassInput {
                positions: vel,
                simbox: None,
                partition: &one_group,
                masses: mass,
            })
            .map_err(|e| MdError::Invalid(format!("centre-of-mass velocity: {e}")))?;
        Ok(com.centers.row(0).to_owned())
    }
}

// Solve Iω = L on the rotating subspace. Rotation about a linear
// molecule's own axis carries no kinetic energy and contributes no DOF.
fn angular_velocity(inertia: crate::op::Mat3, momentum: Vec3) -> Result<(Vec3, usize), MdError> {
    if !inertia.iter().flatten().all(|v| v.is_finite()) {
        return Err(MdError::Invalid("non-finite rigid inertia".into()));
    }
    let (moments, axes) = eigh_sym_3x3(&inertia);
    if moments[0] <= 0. {
        return Err(MdError::Invalid("coincident atoms in a rigid body".into()));
    }
    let mut omega = [0.; 3];
    let mut rank = 0;
    for (k, lambda) in moments.into_iter().enumerate() {
        if lambda > 64. * F::EPSILON * moments[0] {
            let u = [axes[0][k], axes[1][k], axes[2][k]];
            omega = add(omega, scale(u, dot(u, momentum) / lambda));
            rank += 1;
        }
    }
    Ok((omega, rank))
}

#[cfg(test)]
mod tests {
    use ndarray::{Array1, Array2};

    use super::*;

    const REAL: UnitStyle = UnitStyle::Real;

    /// LAMMPS `compute temp` of `vel`: `Σ m v² · mvv2e / ((3N − 3) boltz)`.
    fn temperature(vel: &Fnx3, mass: &Array1<F>, units: UnitStyle) -> F {
        let c = units.constants();
        let mvv: F = vel
            .rows()
            .into_iter()
            .zip(mass)
            .map(|(v, m)| m * v.dot(&v))
            .sum();
        mvv * c.mvv2e / ((3 * mass.len() - 3) as F * c.boltz)
    }

    #[test]
    fn rigid_draw_respects_constraints_masses_and_rotational_rank() {
        use ndarray::{arr1, arr2};
        // One nonlinear molecule, one linear molecule and a free atom.
        // Labels are non-contiguous and the rows are interleaved.
        let pos = arr2(&[
            [0., 0., 0.],
            [3., 5., 1.],
            [1., 0., 0.],
            [5., 7., 3.],
            [0., 1., 0.],
            [9., 1., 0.],
        ]);
        let mass = arr1(&[16., 2., 1., 3., 1., 4.]);
        let ids = arr1(&[87_u64, 21, 87, 21, 87, 9]);
        let mb = MaxwellBoltzmann::new(300., REAL, 7).unwrap();
        let v = mb
            .rigid_velocities(pos.view(), mass.view(), ids.view())
            .unwrap();
        assert_eq!(
            v,
            mb.rigid_velocities(pos.view(), mass.view(), ids.view())
                .unwrap()
        );
        for i in 0..mass.len() {
            for j in i + 1..mass.len() {
                if ids[i] == ids[j] {
                    let dx = &pos.row(i) - &pos.row(j);
                    let dv = &v.row(i) - &v.row(j);
                    assert!(dx.dot(&dv).abs() < 1e-13);
                }
            }
        }
        assert!(mass.dot(&v).iter().all(|x| x.abs() < 1e-13));
        // 6 + 5 + 3 - 3 = 11 independent velocity components.
        assert!((temperature(&v, &mass, REAL) * 15. / 11. - 300.).abs() < 1e-10);
        let shifted = &pos + 25.;
        let other = mb
            .rigid_velocities(shifted.view(), mass.view(), ids.view())
            .unwrap();
        assert!((&v - &other).iter().all(|d| d.abs() < 1e-13));
    }

    #[test]
    fn rigid_draw_rejects_missing_labels_coincident_bodies_and_nonfinite_coordinates() {
        let mut pos = Array2::zeros((2, 3));
        let mass = Array1::ones(2);
        let ids = Array1::from_elem(2, 7_u64);
        let mb = MaxwellBoltzmann::new(1., REAL, 7).unwrap();
        assert!(
            mb.rigid_velocities(pos.view(), mass.view(), ids.view())
                .is_err()
        );
        pos[[1, 0]] = 1.;
        let short = Array1::from_elem(1, 7_u64);
        assert!(
            mb.rigid_velocities(pos.view(), mass.view(), short.view())
                .is_err()
        );
        pos[[1, 0]] = F::NAN;
        assert!(
            mb.rigid_velocities(pos.view(), mass.view(), ids.view())
                .is_err()
        );
    }

    #[test]
    fn same_seed_is_reproducible() {
        let pos = Array2::zeros((8, 3));
        let mass = Array1::from_elem(8, 1.0);
        let draw = || {
            MaxwellBoltzmann::new(300.0, REAL, 7)
                .unwrap()
                .velocities(pos.view(), mass.view())
                .unwrap()
        };
        assert_eq!(draw(), draw());
    }

    #[test]
    fn remove_com_leaves_zero_com() {
        let pos = Array2::zeros((6, 3));
        let mass = Array1::from_elem(6, 2.0);
        let vel = MaxwellBoltzmann::new(200.0, REAL, 1)
            .unwrap()
            .velocities(pos.view(), mass.view())
            .unwrap();
        let com = MaxwellBoltzmann::com_velocity(vel.view(), mass.view()).unwrap();
        assert!(com.iter().all(|c| c.abs() < 1e-12));
    }

    #[test]
    fn keep_com_leaves_the_drawn_com() {
        let pos = Array2::zeros((6, 3));
        let mass = Array1::from_elem(6, 2.0);
        let mb = MaxwellBoltzmann::new(200.0, REAL, 1).unwrap().keep_com();
        assert!(!mb.remove_com());
        let vel = mb.velocities(pos.view(), mass.view()).unwrap();
        let com = MaxwellBoltzmann::com_velocity(vel.view(), mass.view()).unwrap();
        assert!(com.iter().any(|c| c.abs() > 1e-8));
    }

    #[test]
    fn rejects_a_nonpositive_temperature() {
        assert!(MaxwellBoltzmann::new(0.0, REAL, 0).is_err());
    }

    /// The draw is rescaled to the temperature exactly, in every style, with
    /// the COM removed or kept: LAMMPS `velocity create` at `mom yes` and
    /// `mom no`.
    #[test]
    fn the_temperature_is_exact_in_every_style() {
        let pos = Array2::zeros((5, 3));
        let mass = Array1::from(vec![1.0, 2.0, 3.0, 4.0, 5.0]);
        for units in UnitStyle::ALL {
            for keep in [false, true] {
                let mut mb = MaxwellBoltzmann::new(250.0, units, 4).unwrap();
                if keep {
                    mb = mb.keep_com();
                }
                let vel = mb.velocities(pos.view(), mass.view()).unwrap();
                let t = temperature(&vel, &mass, units);
                assert!((t / 250.0 - 1.0).abs() < 1e-14, "{units} keep={keep}: {t}");
            }
        }
    }

    #[test]
    fn a_single_atom_has_no_temperature_to_set() {
        let err = MaxwellBoltzmann::new(300.0, REAL, 1)
            .unwrap()
            .velocities(
                Array2::zeros((1, 3)).view(),
                Array1::from_elem(1, 1.0).view(),
            )
            .unwrap_err();
        assert!(err.to_string().contains("3N - 3"), "{err}");
    }

    /// Carbon at 300 K in `real`: σ = sqrt(R·300 K / (12 g/mol)) = 455.9 m/s
    /// = 4.559e-3 Å/fs per component. Over 3·20 000 draws the sample σ is
    /// within 1 %.
    #[test]
    fn the_spread_is_thermal_in_the_run_velocity_unit() {
        let n = 20_000;
        let pos = Array2::zeros((n, 3));
        let mass = Array1::from_elem(n, 12.0);
        let vel = MaxwellBoltzmann::new(300.0, REAL, 3)
            .unwrap()
            .keep_com()
            .velocities(pos.view(), mass.view())
            .unwrap();
        let sigma = (vel.iter().map(|v| v * v).sum::<F>() / (3 * n) as F).sqrt();
        let expected = (8.314_462_618 * 300.0 / 12e-3_f64).sqrt() * 1e-5;
        assert!(
            (sigma / expected - 1.0).abs() < 0.01,
            "{sigma} vs {expected}"
        );
    }

    #[test]
    fn mass_length_must_match() {
        let pos = Array2::zeros((4, 3));
        let mass = Array1::from_elem(3, 1.0);
        let err = MaxwellBoltzmann::new(100.0, REAL, 0)
            .unwrap()
            .velocities(pos.view(), mass.view())
            .unwrap_err();
        assert!(format!("{err}").contains("n_atoms"));
    }
}
