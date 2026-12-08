//! What a [`Simulation`] accepts, refuses and converts.

use crate::core::{PresetDim, UnitPreset};

use super::{
    Barostat, Constraints, Dynamics, ForceTolerance, Minimize, Minimizer, Simulation, Stage,
    Thermostat, Velocities,
};

fn relax() -> Minimize {
    Minimize::new(
        "relax",
        Minimizer::ConjugateGradient,
        ForceTolerance::MaxAtom(1.0),
        1000,
    )
}

fn langevin() -> Thermostat {
    Thermostat::Langevin {
        temperature: 300.0,
        friction: 0.001,
        seed: 7,
    }
}

fn refusal(stages: Vec<Stage>) -> String {
    Simulation::new("real", stages).unwrap_err()
}

#[test]
fn stages_keep_their_order_and_are_found_by_name() {
    let simulation = Simulation::new(
        "real",
        vec![relax().into(), Dynamics::new("run", 10, 1.0).into()],
    )
    .unwrap();

    let names: Vec<&str> = simulation.stages().iter().map(Stage::name).collect();
    assert_eq!(names, ["relax", "run"]);
    assert_eq!(simulation.units(), "real");
    assert!(matches!(simulation.stage("run"), Some(Stage::Dynamics(_))));
    assert!(simulation.stage("absent").is_none());
}

#[test]
fn units_that_are_no_preset_are_refused() {
    let err = Simulation::new("kelvins", vec![relax().into()]).unwrap_err();
    assert!(err.contains("\"kelvins\""), "{err}");
    assert!(err.contains("real"), "{err}");
}

#[test]
fn a_simulation_without_a_stage_is_refused() {
    assert!(refusal(vec![]).contains("at least one stage"));
}

#[test]
fn a_repeated_stage_name_is_refused() {
    let err = refusal(vec![relax().into(), relax().into()]);
    assert!(err.contains("`relax` is used twice"), "{err}");
}

#[test]
fn a_stage_name_that_is_no_file_stem_is_refused() {
    for name in ["", "a b", "a/b", "nvt.1"] {
        let err = refusal(vec![Dynamics::new(name, 10, 1.0).into()]);
        assert!(err.contains("stage name"), "{name:?}: {err}");
    }
}

#[test]
fn a_dynamics_stage_refuses_a_timestep_and_a_step_count_outside_their_domain() {
    for timestep in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let err = refusal(vec![Dynamics::new("run", 10, timestep).into()]);
        assert!(err.contains("stage `run`: timestep must be > 0"), "{err}");
    }
    let err = refusal(vec![Dynamics::new("run", 0, 1.0).into()]);
    assert!(err.contains("stage `run`: n_steps must be >= 1"), "{err}");
}

#[test]
fn a_minimisation_refuses_a_tolerance_and_a_budget_outside_their_domain() {
    let mut stage = relax();
    stage.tolerance = ForceTolerance::Rms(0.0);
    assert!(refusal(vec![stage.into()]).contains("tolerance must be > 0"));

    let mut stage = relax();
    stage.energy_tolerance = Some(-1e-4);
    assert!(refusal(vec![stage.into()]).contains("energy_tolerance must be > 0"));

    let mut stage = relax();
    stage.max_iterations = 0;
    assert!(refusal(vec![stage.into()]).contains("max_iterations must be >= 1"));

    let mut stage = relax();
    stage.max_evaluations = Some(0);
    assert!(refusal(vec![stage.into()]).contains("max_evaluations must be >= 1"));
}

#[test]
fn a_thermostat_value_outside_its_domain_names_the_stage_and_the_algorithm() {
    let with = |thermostat| {
        let mut stage = Dynamics::new("run", 10, 1.0);
        stage.thermostat = Some(thermostat);
        refusal(vec![stage.into()])
    };

    let err = with(Thermostat::Langevin {
        temperature: 300.0,
        friction: 0.0,
        seed: 1,
    });
    assert_eq!(err, "stage `run`: langevin: friction must be > 0, got 0");

    let err = with(Thermostat::NoseHoover {
        temperature: 0.0,
        tau: 100.0,
        chain_length: 3,
    });
    assert_eq!(
        err,
        "stage `run`: nose-hoover: temperature must be > 0, got 0"
    );

    let err = with(Thermostat::NoseHoover {
        temperature: 300.0,
        tau: 100.0,
        chain_length: 0,
    });
    assert_eq!(
        err,
        "stage `run`: nose-hoover: chain_length must be >= 1, got 0"
    );

    let err = with(Thermostat::VRescale {
        temperature: 300.0,
        tau: -1.0,
        seed: 1,
    });
    assert_eq!(err, "stage `run`: v-rescale: tau must be > 0, got -1");
}

#[test]
fn a_langevin_bath_at_zero_temperature_is_pure_friction_and_accepted() {
    let mut stage = Dynamics::new("damp", 10, 1.0);
    stage.thermostat = Some(Thermostat::Langevin {
        temperature: 0.0,
        friction: 0.01,
        seed: 1,
    });
    assert!(Simulation::new("real", vec![stage.into()]).is_ok());
}

#[test]
fn a_barostat_value_outside_its_domain_is_refused() {
    let with = |barostat| {
        let mut stage = Dynamics::new("run", 10, 1.0);
        stage.thermostat = Some(langevin());
        stage.barostat = Some(barostat);
        refusal(vec![stage.into()])
    };

    let err = with(Barostat::Berendsen {
        pressure: 1.0,
        tau: 1000.0,
        bulk_modulus: 0.0,
    });
    assert_eq!(
        err,
        "stage `run`: berendsen: bulk_modulus must be > 0, got 0"
    );

    let err = with(Barostat::Mtk {
        pressure: f64::NAN,
        tau: 1000.0,
    });
    assert_eq!(err, "stage `run`: mtk: pressure must be finite, got NaN");

    let err = with(Barostat::MonteCarlo {
        pressure: 1.0,
        frequency: 0,
        seed: 1,
    });
    assert_eq!(
        err,
        "stage `run`: monte-carlo: frequency must be >= 1, got 0"
    );
}

#[test]
fn a_monte_carlo_barostat_needs_the_thermostat_whose_temperature_accepts_its_moves() {
    let mut stage = Dynamics::new("npt", 10, 1.0);
    stage.barostat = Some(Barostat::MonteCarlo {
        pressure: 1.0,
        frequency: 25,
        seed: 1,
    });
    let err = refusal(vec![stage.clone().into()]);
    assert_eq!(
        err,
        "stage `npt`: a monte-carlo barostat accepts its moves at the thermostat's temperature, \
         and the stage has no thermostat"
    );

    stage.thermostat = Some(langevin());
    assert!(Simulation::new("real", vec![stage.into()]).is_ok());
}

#[test]
fn a_stochastic_cell_rescaling_barostat_needs_the_thermostat_whose_temperature_draws_its_noise() {
    let mut stage = Dynamics::new("npt", 10, 1.0);
    stage.barostat = Some(Barostat::CRescale {
        pressure: 1.0,
        tau: 1000.0,
        bulk_modulus: 20_000.0,
    });
    let err = refusal(vec![stage.clone().into()]);
    assert_eq!(
        err,
        "stage `npt`: a c-rescale barostat draws its noise at the thermostat's temperature, and \
         the stage has no thermostat"
    );

    stage.thermostat = Some(langevin());
    assert!(Simulation::new("real", vec![stage.into()]).is_ok());
}

#[test]
fn a_berendsen_barostat_needs_no_thermostat() {
    let mut stage = Dynamics::new("nph", 10, 1.0);
    stage.barostat = Some(Barostat::Berendsen {
        pressure: 1.0,
        tau: 1000.0,
        bulk_modulus: 20_000.0,
    });
    assert!(Simulation::new("real", vec![stage.into()]).is_ok());
}

#[test]
fn output_cadences_and_initial_velocities_are_checked() {
    let mut stage = Dynamics::new("run", 10, 1.0);
    stage.trajectory_every = Some(0);
    assert!(refusal(vec![stage.into()]).contains("trajectory_every must be >= 1"));

    let mut stage = Dynamics::new("run", 10, 1.0);
    stage.thermo_every = Some(0);
    assert!(refusal(vec![stage.into()]).contains("thermo_every must be >= 1"));

    let mut stage = Dynamics::new("run", 10, 1.0);
    stage.velocities = Some(Velocities {
        temperature: -1.0,
        seed: 1,
    });
    assert!(refusal(vec![stage.into()]).contains("velocities.temperature must be >= 0"));
}

#[test]
fn names_round_trip_through_parse() {
    for minimizer in Minimizer::ALL {
        assert_eq!(Minimizer::parse(minimizer.name()), Ok(minimizer));
    }
    for constraints in Constraints::ALL {
        assert_eq!(Constraints::parse(constraints.name()), Ok(constraints));
    }
    assert!(Minimizer::parse("fire").unwrap_err().contains("\"fire\""));
    assert!(
        Constraints::parse("HBonds")
            .unwrap_err()
            .contains("h-bonds")
    );
}

/// 1000 fs is 1 ps, 1 kcal/mol is 4.184 kJ/mol, 1 atm is 1.01325 bar and
/// 1 kcal/(mol·Å) is 41.84 kJ/(mol·nm); kelvin is kelvin.
#[test]
fn real_units_convert_to_the_openmm_preset_by_dimension() {
    let simulation = Simulation::new("real", vec![relax().into()]).unwrap();
    let openmm = UnitPreset::openmm();
    let factor = |dim| simulation.factor_to(&openmm, dim).unwrap();

    assert_eq!(factor(PresetDim::Time), 0.001);
    assert_eq!(factor(PresetDim::Temperature), 1.0);
    assert_eq!(factor(PresetDim::Energy), 4.184);
    assert!((factor(PresetDim::Pressure) - 1.01325).abs() < 1e-12);
    assert!((factor(PresetDim::Force) - 41.84).abs() < 1e-12);
    assert_eq!(factor(PresetDim::Length), 0.1);
}

#[test]
fn the_same_preset_converts_by_exactly_one() {
    for units in ["real", "metal", "lj", "openmm"] {
        let simulation = Simulation::new(units, vec![relax().into()]).unwrap();
        let same = UnitPreset::builtin(units).unwrap();
        for dim in PresetDim::ALL {
            assert_eq!(simulation.factor_to(&same, dim), Ok(1.0), "{units} {dim:?}");
        }
    }
}

#[test]
fn reduced_units_convert_to_no_other_system_in_either_direction() {
    let reduced = Simulation::new("lj", vec![relax().into()]).unwrap();
    let err = reduced
        .factor_to(&UnitPreset::real(), PresetDim::Time)
        .unwrap_err();
    assert!(
        err.contains("`lj` units cannot be written in `real` units"),
        "{err}"
    );

    let physical = Simulation::new("real", vec![relax().into()]).unwrap();
    let err = physical
        .factor_to(&UnitPreset::lj(), PresetDim::Time)
        .unwrap_err();
    assert!(
        err.contains("`real` units cannot be written in `lj` units"),
        "{err}"
    );
}
