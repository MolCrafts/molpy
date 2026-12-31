//! A potential evaluated outside molrs, bound to the run: [`BoundPotential`].
//!
//! A neural potential on a GPU, an external program — something that turns
//! positions into energy and forces by itself. It is bound to the frame once,
//! and at each force evaluation the driver hands it the positions, the cell
//! when it changed, and whether its neighbour search must run again. It hands
//! back the energy, the forces, and a virial when it has one. It reads no
//! pair table the driver built and belongs to no force-field term. The
//! binding's face of it is the `molpy.ff.potential.Potential` protocol.
//!
//! The driver owns the rebuild decision. A potential that searches on its
//! own device builds at `cutoff + skin`, and the driver's [`VerletCadence`]
//! says when that list is stale, so the policy exists once.
//!
//! A potential declares the LAMMPS units style of the numbers it returns, and
//! it must be the run's: nothing is converted, so a potential in `metal`
//! cannot drive a run in `real`.

use molrs::core::{Frame, NeighborPolicy, SimBox, UnitStyle, VerletCadence, Virial};
use molrs::op::F;
use ndarray::ArrayView2;

use super::columns::{self, gather_pos};
use super::component::Component;
use super::error::MdError;
use super::phase::Phase;
use super::scratch::Scratch;

/// The error a potential raises; the driver carries it unchanged in
/// [`MdError::Potential`].
pub type PotentialError = Box<dyn std::error::Error + Send + Sync>;

/// What the driver tells a potential at one force evaluation.
#[derive(Clone, Copy, Debug)]
pub struct PotentialStep<'a> {
    /// The run's step index ([`MD::step`](super::MD::step)); the evaluation
    /// before the first step is step 0.
    pub step: u64,
    /// The neighbour list the potential built at `cutoff + skin` is stale:
    /// search again before evaluating. Always `true` at the first evaluation
    /// after a bind.
    pub rebuild: bool,
    /// The cell, when it differs from the one last passed — and at the first
    /// evaluation after a bind. `None` otherwise, and for a frame with no box.
    pub cell: Option<&'a SimBox>,
}

/// What a potential returns from one evaluation, in the run's units style
/// (which is its own [`units`](BoundPotential::units)).
#[derive(Clone, Copy, Debug)]
pub struct PotentialResult {
    /// Potential energy.
    pub energy: F,
    /// `W = Σ_pairs f ⊗ d` (symmetric), equivalently `−∂E/∂ε` at zero strain:
    /// positive under compression, in the potential's energy unit and in
    /// `[xx, yy, zz, xy, xz, yz]` order; `None` when the potential has none.
    /// ASE's stress is `−W/V` in `[xx, yy, zz, yz, xz, xy]` order, so
    /// `stress · V` is `−W` and must be negated and reordered.
    pub virial: Option<Virial>,
}

/// A force provider that turns positions into energy and forces by itself.
pub trait BoundPotential: Send {
    /// Timing and error name.
    fn name(&self) -> &str;

    /// The LAMMPS units style of the numbers it takes and returns. It must be
    /// the run's: [`MD::build`](super::MD::build) refuses any other, and
    /// converts nothing.
    fn units(&self) -> UnitStyle;

    /// The interaction cutoff of its own neighbour search, in the run's
    /// length unit; `None` for a potential that searches for no neighbours
    /// (and is then never told to rebuild after the first evaluation).
    fn cutoff(&self) -> Option<F>;

    /// Bind to the frame the run will step, before the first evaluation and
    /// again after any change to the run. `skin` is the margin to build the
    /// neighbour list at beyond [`cutoff`](Self::cutoff).
    fn bind(&mut self, frame: &Frame, skin: F) -> Result<(), PotentialError>;

    /// Evaluate at `positions` (flat `[x0, y0, z0, …]`, the run's length
    /// unit), writing every component of `forces` (same layout).
    fn compute(
        &mut self,
        step: &PotentialStep<'_>,
        positions: &[F],
        forces: &mut [F],
    ) -> Result<PotentialResult, PotentialError>;
}

/// A [`BoundPotential`] mounted on the `force` phase, with the rebuild cadence
/// the driver owns.
pub(crate) struct Mounted {
    potential: Box<dyn BoundPotential>,
    /// The skin asked for; `None` takes the run style's default
    /// ([`UnitConstants::skin`](molrs::core::UnitConstants)) at `build`.
    requested_skin: Option<F>,
    /// The skin of the current build.
    skin: F,
    name: String,
    /// Built at `build`; `None` for a potential with no cutoff.
    cadence: Option<VerletCadence>,
    /// The cell last passed to the potential.
    sent_cell: Option<SimBox>,
    /// No evaluation since the bind.
    fresh: bool,
    positions: Vec<F>,
    forces: Vec<F>,
}

impl Mounted {
    pub(crate) fn new(
        potential: Box<dyn BoundPotential>,
        skin: Option<F>,
    ) -> Result<Self, MdError> {
        if let Some(skin) = skin
            && !(skin >= 0.0 && skin.is_finite())
        {
            return Err(MdError::Invalid(format!(
                "skin must be a finite length >= 0, got {skin}"
            )));
        }
        let name = potential.name().to_owned();
        Ok(Self {
            potential,
            requested_skin: skin,
            skin: 0.0,
            name,
            cadence: None,
            sent_cell: None,
            fresh: true,
            positions: Vec::new(),
            forces: Vec::new(),
        })
    }

    fn failed(&self, step: u64, source: PotentialError) -> MdError {
        MdError::Potential {
            name: self.name.clone(),
            step,
            source,
        }
    }

    /// Whether the potential's list is stale at the gathered positions.
    fn rebuild_due(&mut self, simbox: Option<&SimBox>) -> Result<bool, MdError> {
        if self.fresh {
            return Ok(true);
        }
        let Some(cadence) = self.cadence.as_mut() else {
            return Ok(false);
        };
        let n = self.positions.len() / 3;
        let positions = ArrayView2::from_shape((n, 3), &self.positions)
            .expect("gathered positions are 3N long");
        let due = cadence.due(positions, simbox)?;
        if due {
            cadence.rebuilt(positions, simbox);
        }
        Ok(due)
    }
}

impl Component for Mounted {
    fn name(&self) -> &str {
        &self.name
    }

    fn default_bindings(&self) -> Vec<(Phase, i32)> {
        vec![(Phase::Force, 0)]
    }

    fn build(&mut self, frame: &mut Frame, units: UnitStyle, _dt: F) -> Result<(), MdError> {
        let declared = self.potential.units();
        if declared != units {
            return Err(MdError::UnitsMismatch {
                what: format!("potential {}", self.name),
                declared: declared.name().to_owned(),
                run: units,
            });
        }
        self.skin = self.requested_skin.unwrap_or(units.constants().skin);
        self.potential
            .bind(frame, self.skin)
            .map_err(|e| self.failed(0, e))?;
        gather_pos(frame, &mut self.positions)?;
        self.forces.resize(self.positions.len(), 0.0);
        let n = self.positions.len() / 3;
        let positions = ArrayView2::from_shape((n, 3), &self.positions)
            .expect("gathered positions are 3N long");
        self.cadence = self
            .potential
            .cutoff()
            .map(|cutoff| {
                let policy = NeighborPolicy {
                    skin: self.skin,
                    ..NeighborPolicy::default()
                };
                VerletCadence::new(policy, cutoff + self.skin, positions, frame.simbox.as_ref())
            })
            .transpose()?;
        self.sent_cell = None;
        self.fresh = true;
        Ok(())
    }

    fn launch(
        &mut self,
        phase: Phase,
        frame: &mut Frame,
        scratch: &mut Scratch,
    ) -> Result<(), MdError> {
        if phase != Phase::Force {
            return Ok(());
        }
        gather_pos(frame, &mut self.positions)?;
        if self.positions.len() != self.forces.len() {
            return Err(MdError::Invalid(format!(
                "potential {} was bound to {} atoms and the frame has {}",
                self.name,
                self.forces.len() / 3,
                self.positions.len() / 3
            )));
        }
        let simbox = frame.simbox.as_ref();
        let rebuild = self.rebuild_due(simbox)?;
        let cell_changed = self.fresh
            || match (simbox, self.sent_cell.as_ref()) {
                (Some(now), Some(sent)) => !now.approx_eq(sent, 0.0),
                (None, None) => false,
                _ => true,
            };
        if cell_changed {
            self.sent_cell = simbox.cloned();
        }
        let step = PotentialStep {
            step: scratch.step(),
            rebuild,
            cell: if cell_changed { simbox } else { None },
        };
        let result = self
            .potential
            .compute(&step, &self.positions, &mut self.forces)
            .map_err(|e| self.failed(scratch.step(), e))?;
        if !result.energy.is_finite() || self.forces.iter().any(|f| !f.is_finite()) {
            return Err(self.failed(
                scratch.step(),
                format!("non-finite energy ({}) or forces", result.energy).into(),
            ));
        }
        self.fresh = false;
        columns::add_force_terms(frame, &self.forces, result.energy, result.virial)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::md::{MD, VelocityVerlet};
    use molrs::core::keys;
    use molrs::core::{Block, Cell, MetaValue};
    use ndarray::Array1;
    use std::sync::{Arc, Mutex};

    /// What the harmonic test potential saw, per evaluation.
    #[derive(Default)]
    struct Seen {
        steps: Vec<u64>,
        rebuilds: Vec<bool>,
        cells: Vec<bool>,
        binds: usize,
    }

    /// `E = k (r − r0)²` between atoms 0 and 1, a virial, and a failure on
    /// request — a hand-written bound potential in units style `units`.
    struct Bond {
        k: F,
        r0: F,
        units: UnitStyle,
        cutoff: Option<F>,
        fail_at: Option<u64>,
        seen: Arc<Mutex<Seen>>,
    }

    impl Bond {
        fn new(units: UnitStyle) -> Self {
            Self {
                k: 100.0,
                r0: 1.0,
                units,
                cutoff: Some(3.0),
                fail_at: None,
                seen: Arc::default(),
            }
        }
    }

    impl BoundPotential for Bond {
        fn name(&self) -> &str {
            "bond"
        }
        fn units(&self) -> UnitStyle {
            self.units
        }
        fn cutoff(&self) -> Option<F> {
            self.cutoff
        }
        fn bind(&mut self, _frame: &Frame, _skin: F) -> Result<(), PotentialError> {
            self.seen.lock().unwrap().binds += 1;
            Ok(())
        }
        fn compute(
            &mut self,
            step: &PotentialStep<'_>,
            x: &[F],
            forces: &mut [F],
        ) -> Result<PotentialResult, PotentialError> {
            {
                let mut seen = self.seen.lock().unwrap();
                seen.steps.push(step.step);
                seen.rebuilds.push(step.rebuild);
                seen.cells.push(step.cell.is_some());
            }
            if self.fail_at == Some(step.step) {
                return Err("the model diverged".into());
            }
            let d = [x[3] - x[0], x[4] - x[1], x[5] - x[2]];
            let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            let g = 2.0 * self.k * (r - self.r0) / r;
            forces.fill(0.0);
            for a in 0..3 {
                forces[a] = g * d[a];
                forces[3 + a] = -g * d[a];
            }
            let mut w = Virial::ZERO;
            w.add_outer([-g * d[0], -g * d[1], -g * d[2]], d);
            Ok(PotentialResult {
                energy: self.k * (r - self.r0) * (r - self.r0),
                virial: Some(w),
            })
        }
    }

    fn two_atoms(x1: F) -> Frame {
        let mut atoms = Block::new();
        for (key, values) in [("x", [0.2, x1]), ("y", [1.0, 1.0]), ("z", [1.0, 1.0])] {
            atoms
                .insert(key, Array1::from(values.to_vec()).into_dyn(), None)
                .unwrap();
        }
        for key in ["vx", "vy", "vz"] {
            atoms
                .insert(key, Array1::<F>::zeros(2).into_dyn(), None)
                .unwrap();
        }
        atoms
            .insert("mass", Array1::from_elem(2, 12.0).into_dyn(), None)
            .unwrap();
        let mut frame = Frame::new();
        frame.insert("atoms", atoms);
        frame.simbox = Some(SimBox::new(Cell::Lengths([10.0; 3]), [0.0; 3], [true; 3]).unwrap());
        frame
    }

    fn md(potential: Bond) -> MD {
        let mut md = MD::new(UnitStyle::Real);
        md.set_timestep(0.5).unwrap();
        md.set_integrator(VelocityVerlet::default()).unwrap();
        md.set_bound_potential(potential, Some(0.5)).unwrap();
        md
    }

    fn fx(frame: &Frame) -> F {
        frame["atoms"].get("fx").unwrap().get::<F>().unwrap()[0]
    }

    /// The bond of `evaluator.rs`'s face test, 0.6 apart and compressed by
    /// 0.4: E = 100·0.16 = 16, atom 0 is pushed away along −x with
    /// f₀ = 2k(r − r0)·d/r = −80, and W_xx = f₁·d = 80·0.6 = 48.
    #[test]
    fn the_potential_prices_the_bond_by_hand() {
        let mut frame = two_atoms(0.8);
        let mut md = md(Bond::new(UnitStyle::Real));
        md.run(&mut frame, 0).unwrap();
        assert!((columns::meta_f64(&frame, keys::POTENTIAL_ENERGY) - 16.0).abs() < 1e-9);
        assert!((fx(&frame) + 80.0).abs() < 1e-9, "{}", fx(&frame));
        let Some(MetaValue::F64x6(w)) = frame.meta.get(columns::VIRIAL) else {
            panic!("a virial");
        };
        assert!((w[0] - 48.0).abs() < 1e-9, "{w:?}");
    }

    /// A potential in `metal` cannot drive a `real` run: nothing converts its
    /// eV into kcal/mol, and the refusal names both styles.
    #[test]
    fn a_potential_in_another_style_is_refused() {
        let calc = Bond::new(UnitStyle::Metal);
        let seen = Arc::clone(&calc.seen);
        let mut md = md(calc);
        let err = md.run(&mut two_atoms(0.8), 0).unwrap_err();
        assert!(
            matches!(
                &err,
                MdError::UnitsMismatch { declared, run: UnitStyle::Real, .. } if declared == "metal"
            ),
            "{err}"
        );
        let text = err.to_string();
        assert!(
            text.contains("'metal'") && text.contains("'real'"),
            "{text}"
        );
        assert_eq!(seen.lock().unwrap().binds, 0);
    }

    /// Without a skin the potential builds at the run style's default:
    /// LAMMPS `neighbor 2.0 bin` in `real`.
    #[test]
    fn the_default_skin_is_the_styles() {
        struct Skin(Arc<Mutex<Option<F>>>);
        impl BoundPotential for Skin {
            fn name(&self) -> &str {
                "skin"
            }
            fn units(&self) -> UnitStyle {
                UnitStyle::Real
            }
            fn cutoff(&self) -> Option<F> {
                Some(3.0)
            }
            fn bind(&mut self, _frame: &Frame, skin: F) -> Result<(), PotentialError> {
                *self.0.lock().unwrap() = Some(skin);
                Ok(())
            }
            fn compute(
                &mut self,
                _step: &PotentialStep<'_>,
                _x: &[F],
                forces: &mut [F],
            ) -> Result<PotentialResult, PotentialError> {
                forces.fill(0.0);
                Ok(PotentialResult {
                    energy: 0.0,
                    virial: None,
                })
            }
        }
        let skin = Arc::new(Mutex::new(None));
        let mut md = MD::new(UnitStyle::Real);
        md.set_integrator(VelocityVerlet::default()).unwrap();
        md.set_bound_potential(Skin(Arc::clone(&skin)), None)
            .unwrap();
        md.run(&mut two_atoms(1.2), 1).unwrap();
        assert_eq!(*skin.lock().unwrap(), Some(2.0));
    }

    /// A failure at step 3 stops the run there, with the step and the
    /// potential's own error.
    #[test]
    fn a_failure_stops_the_run_at_its_step() {
        let mut calc = Bond::new(UnitStyle::Real);
        calc.fail_at = Some(3);
        let seen = Arc::clone(&calc.seen);
        let mut md = md(calc);
        let err = md.run(&mut two_atoms(1.1), 10).unwrap_err();
        let MdError::Potential { step, source, .. } = &err else {
            panic!("{err}");
        };
        assert_eq!(*step, 3);
        assert_eq!(source.to_string(), "the model diverged");
        assert_eq!(seen.lock().unwrap().steps, [0, 1, 2, 3]);
    }

    /// The first evaluation rebuilds and sees the cell; a still pair does
    /// neither again. Two runs bind once.
    #[test]
    fn rebuild_and_cell_are_reported_once_until_they_change() {
        let calc = Bond::new(UnitStyle::Real);
        let seen = Arc::clone(&calc.seen);
        let mut md = md(calc);
        let mut frame = two_atoms(1.2);
        md.run(&mut frame, 2).unwrap();
        md.run(&mut frame, 1).unwrap();
        let seen = seen.lock().unwrap();
        assert_eq!(seen.binds, 1);
        assert_eq!(seen.rebuilds, [true, false, false, false]);
        assert_eq!(seen.cells, [true, false, false, false]);
    }

    /// A changed cell is passed once, at the evaluation after the change.
    #[test]
    fn a_changed_cell_is_passed_at_the_next_evaluation() {
        let calc = Bond::new(UnitStyle::Real);
        let seen = Arc::clone(&calc.seen);
        let mut md = md(calc);
        let mut frame = two_atoms(1.2);
        md.run(&mut frame, 1).unwrap();
        frame.simbox = Some(SimBox::new(Cell::Lengths([10.01; 3]), [0.0; 3], [true; 3]).unwrap());
        md.run(&mut frame, 2).unwrap();
        assert_eq!(seen.lock().unwrap().cells, [true, false, true, false]);
    }

    /// Under a barostat the rescaled cell reaches the potential at the next
    /// evaluation. Step 1's force precedes its own rescale (at `end_of_step`),
    /// so the cell is new at the setup evaluation and from step 2 on.
    #[test]
    fn a_barostat_cell_reaches_the_potential_each_step() {
        let calc = Bond::new(UnitStyle::Real);
        let seen = Arc::clone(&calc.seen);
        let mut md = md(calc);
        md.set_barostat(crate::md::BerendsenBarostat::new(1.0, 500.0, 2.2e4).unwrap())
            .unwrap();
        let mut frame = two_atoms(0.8);
        let before = frame.simbox.as_ref().unwrap().volume();
        md.run(&mut frame, 3).unwrap();
        assert!(frame.simbox.as_ref().unwrap().volume() > before);
        assert_eq!(seen.lock().unwrap().cells, [true, false, true, true]);
        assert!(columns::meta_f64(&frame, keys::PRESSURE) > 0.0);
    }

    /// A run has one evaluator: native kernels mounted afterwards replace the
    /// bound potential, which is then never called.
    #[test]
    fn set_evaluator_replaces_a_bound_potential() {
        struct Nothing;
        impl molrs::ff::potential::Potential for Nothing {
            fn evaluate(&self, _coords: &[F], _acc: &mut molrs::ff::potential::Accumulator<'_>) {}
        }
        let potential = Bond::new(UnitStyle::Real);
        let seen = Arc::clone(&potential.seen);
        let mut md = md(potential);
        md.set_evaluator(crate::md::FfEvaluator::plain(Nothing))
            .unwrap();
        md.run(&mut two_atoms(1.2), 2).unwrap();
        assert!(seen.lock().unwrap().steps.is_empty());
    }
}
