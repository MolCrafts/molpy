use super::*;
use crate::core::{Cell, SimBox};
use crate::io::simulation_codec::fixtures::{error, forcefield, refusal, text, water};
use crate::simulation::Velocities;

fn writer() -> LammpsInputWriter {
    LammpsInputWriter::new("system.data", "system.in.settings")
}

fn simulation(units: &str, stages: Vec<Stage>) -> Simulation {
    Simulation::new(units, stages).unwrap()
}

/// The script of `stages` (real units) for the periodic water under
/// `lj/cut` + `coul/long/pme` at 10 Å.
fn script(stages: Vec<Stage>) -> String {
    let sim = simulation("real", stages);
    let ff = forcefield(Some("coul/long/pme"), 10.0);
    text(|out| writer().write(out, &sim, &ff, &water(true)))
}

/// The lines of the one stage block of a one-stage script.
fn stage_block(stage: impl Into<Stage>) -> Vec<String> {
    let script = script(vec![stage.into()]);
    let start = script.find("\n\n# stage").expect("a stage block") + 2;
    let end = script
        .rfind("\n\nwrite_data")
        .expect("the final write_data");
    script[start..end].lines().map(str::to_owned).collect()
}

fn refused(stage: impl Into<Stage>) -> (String, String, String, String) {
    let sim = simulation("real", vec![stage.into()]);
    let ff = forcefield(Some("coul/long/pme"), 10.0);
    refusal(|out| writer().write(out, &sim, &ff, &water(true)))
}

fn langevin(seed: u64) -> Thermostat {
    Thermostat::Langevin {
        temperature: 300.0,
        friction: 0.01,
        seed,
    }
}

fn nose_hoover() -> Thermostat {
    Thermostat::NoseHoover {
        temperature: 300.0,
        tau: 100.0,
        chain_length: 3,
    }
}

#[test]
fn a_three_stage_simulation_is_written_as_one_script() {
    let mut em = Minimize::new(
        "em",
        Minimizer::ConjugateGradient,
        ForceTolerance::Rms(0.5),
        500,
    );
    em.energy_tolerance = Some(1e-6);
    let mut nvt = Dynamics::new("nvt", 1000, 1.0);
    nvt.thermostat = Some(langevin(42));
    nvt.velocities = Some(Velocities {
        temperature: 300.0,
        seed: 7,
    });
    nvt.trajectory_every = Some(100);
    nvt.thermo_every = Some(10);
    let mut npt = Dynamics::new("npt", 2000, 2.0);
    npt.thermostat = Some(nose_hoover());
    npt.barostat = Some(Barostat::Mtk {
        pressure: 1.0,
        tau: 1000.0,
    });
    npt.thermo_every = Some(100);

    // ftol: an RMS of 0.5 over 3 atoms' 9 components is a 2-norm of
    // 0.5·√9 = 1.5; damp = 1/γ = 1/(0.01 fs⁻¹) = 100 fs.
    let expected = "\
# LAMMPS input written by molrs: stages em, nvt, npt
units real
atom_style full
boundary p p p
read_data system.data
include system.in.settings
kspace_style pppm 1.0e-4
neighbor 2 bin
neigh_modify every 1 delay 0 check yes
thermo_style custom step time temp pe ke etotal press vol density

# stage em: minimisation (conjugate-gradient)
min_style cg
min_modify norm two
thermo 0
minimize 0.000001 1.5 500 2147483647

# stage nvt: dynamics
velocity all create 300 7 dist gaussian
fix integrate all nve
fix thermostat all langevin 300 300 100 42
timestep 1
thermo 10
dump trajectory all custom 100 nvt.lammpstrj id type x y z
run 1000
undump trajectory
unfix thermostat
unfix integrate

# stage npt: dynamics
fix integrate all npt temp 300 300 100 tchain 3 iso 1 1 1000
timestep 2
thermo 100
run 2000
unfix integrate

write_data final.data nocoeff
";
    assert_eq!(script(vec![em.into(), nvt.into(), npt.into()]), expected);
}

#[test]
fn steepest_descent_on_the_largest_atomic_force_is_min_style_sd_with_norm_max() {
    let mut stage = Minimize::new(
        "em",
        Minimizer::SteepestDescent,
        ForceTolerance::MaxAtom(2.5),
        100,
    );
    stage.max_evaluations = Some(400);
    assert_eq!(
        stage_block(stage),
        [
            "# stage em: minimisation (steepest-descent)",
            "min_style sd",
            "min_modify norm max",
            "thermo 0",
            "minimize 0 2.5 100 400",
        ]
    );
}

#[test]
fn a_norm_tolerance_is_the_ftol_as_stated() {
    let stage = Minimize::new(
        "em",
        Minimizer::ConjugateGradient,
        ForceTolerance::Norm(4.0),
        10,
    );
    assert_eq!(stage_block(stage)[4], "minimize 0 4 10 2147483647");
}

#[test]
fn lbfgs_is_refused_by_name() {
    let stage = Minimize::new("em", Minimizer::Lbfgs, ForceTolerance::Norm(1.0), 10);
    let (engine, category, style, _) = refused(stage);
    assert_eq!(
        (engine.as_str(), category.as_str(), style.as_str()),
        ("LAMMPS", "minimizer", "lbfgs")
    );
}

#[test]
fn dynamics_without_a_thermostat_is_fix_nve() {
    assert_eq!(
        stage_block(Dynamics::new("nve", 10, 0.5)),
        [
            "# stage nve: dynamics",
            "fix integrate all nve",
            "timestep 0.5",
            "thermo 0",
            "run 10",
            "unfix integrate",
        ]
    );
}

#[test]
fn a_nose_hoover_thermostat_is_fix_nvt_with_its_chain() {
    let mut stage = Dynamics::new("nvt", 10, 1.0);
    stage.thermostat = Some(nose_hoover());
    assert_eq!(
        stage_block(stage)[1],
        "fix integrate all nvt temp 300 300 100 tchain 3"
    );
}

#[test]
fn a_v_rescale_thermostat_is_fix_temp_csvr_beside_fix_nve() {
    let mut stage = Dynamics::new("nvt", 10, 1.0);
    stage.thermostat = Some(Thermostat::VRescale {
        temperature: 310.0,
        tau: 50.0,
        seed: 9,
    });
    let block = stage_block(stage);
    assert_eq!(
        block[1..3],
        [
            "fix integrate all nve",
            "fix thermostat all temp/csvr 310 310 50 9"
        ]
    );
    assert_eq!(
        block[block.len() - 2..],
        ["unfix thermostat", "unfix integrate"]
    );
}

#[test]
fn a_berendsen_barostat_is_fix_press_berendsen_beside_the_thermostat() {
    let mut stage = Dynamics::new("npt", 10, 1.0);
    stage.thermostat = Some(langevin(5));
    stage.barostat = Some(Barostat::Berendsen {
        pressure: 1.0,
        tau: 1000.0,
        bulk_modulus: 20_000.0,
    });
    let block = stage_block(stage);
    assert_eq!(
        block[1..4],
        [
            "fix integrate all nve",
            "fix thermostat all langevin 300 300 100 5",
            "fix barostat all press/berendsen iso 1 1 1000 modulus 20000",
        ]
    );
    assert_eq!(
        block[block.len() - 3..],
        ["unfix barostat", "unfix thermostat", "unfix integrate"]
    );
}

#[test]
fn an_mtk_barostat_without_nose_hoover_is_fix_nph_beside_the_thermostat() {
    let mut stage = Dynamics::new("nph", 10, 1.0);
    stage.barostat = Some(Barostat::Mtk {
        pressure: 1.0,
        tau: 1000.0,
    });
    assert_eq!(
        stage_block(stage.clone())[1],
        "fix integrate all nph iso 1 1 1000"
    );

    stage.thermostat = Some(langevin(5));
    assert_eq!(
        stage_block(stage)[1..3],
        [
            "fix integrate all nph iso 1 1 1000",
            "fix thermostat all langevin 300 300 100 5",
        ]
    );
}

#[test]
fn barostats_lammps_has_no_fix_for_are_refused_by_name() {
    let barostats = [
        Barostat::CRescale {
            pressure: 1.0,
            tau: 1000.0,
            bulk_modulus: 20_000.0,
        },
        Barostat::MonteCarlo {
            pressure: 1.0,
            frequency: 25,
            seed: 3,
        },
    ];
    for barostat in barostats {
        let mut stage = Dynamics::new("npt", 10, 1.0);
        stage.thermostat = Some(langevin(5));
        stage.barostat = Some(barostat);
        let (engine, category, style, _) = refused(stage);
        assert_eq!(
            (engine.as_str(), category.as_str(), style.as_str()),
            ("LAMMPS", "barostat", barostat.name())
        );
    }
}

#[test]
fn constraints_are_refused_by_name() {
    let mut stage = Dynamics::new("nvt", 10, 1.0);
    stage.constraints = Constraints::HBonds;
    let (engine, category, style, _) = refused(stage);
    assert_eq!(
        (engine.as_str(), category.as_str(), style.as_str()),
        ("LAMMPS", "constraints", "h-bonds")
    );
}

#[test]
fn a_frame_without_a_box_is_shrink_wrapped_and_searched_over_all_pairs() {
    let sim = simulation("real", vec![Dynamics::new("nve", 10, 1.0).into()]);
    let ff = forcefield(Some("coul/cut"), 10.0);
    let script = text(|out| writer().write(out, &sim, &ff, &water(false)));
    assert!(script.contains("\nboundary s s s\n"), "{script}");
    assert!(script.contains("\nneighbor 2 nsq\n"), "{script}");
    assert!(!script.contains("kspace_style"), "{script}");
}

#[test]
fn a_frame_without_a_box_refuses_a_barostat_and_a_long_range_solver() {
    let mut stage = Dynamics::new("nph", 10, 1.0);
    stage.barostat = Some(Barostat::Mtk {
        pressure: 1.0,
        tau: 1000.0,
    });
    let sim = simulation("real", vec![stage.into()]);
    let cut = forcefield(Some("coul/cut"), 10.0);
    let (_, category, style, _) = refusal(|out| writer().write(out, &sim, &cut, &water(false)));
    assert_eq!((category.as_str(), style.as_str()), ("barostat", "mtk"));

    let sim = simulation("real", vec![Dynamics::new("nve", 10, 1.0).into()]);
    let long = forcefield(Some("coul/long/pme"), 10.0);
    let (_, category, _, _) = refusal(|out| writer().write(out, &sim, &long, &water(false)));
    assert_eq!(category, "kspace");
}

#[test]
fn a_partially_periodic_box_is_refused() {
    let mut frame = water(true);
    frame.simbox =
        Some(SimBox::new(Cell::Lengths([30.0; 3]), [0.0; 3], [true, true, false]).unwrap());
    let sim = simulation("real", vec![Dynamics::new("nve", 10, 1.0).into()]);
    let ff = forcefield(Some("coul/cut"), 10.0);
    let (_, category, style, _) = refusal(|out| writer().write(out, &sim, &ff, &frame));
    assert_eq!(
        (category.as_str(), style.as_str()),
        ("box", "partially periodic")
    );
}

#[test]
fn a_named_kspace_solver_is_written_and_refused_without_long_range_coulomb() {
    let sim = simulation("real", vec![Dynamics::new("nve", 10, 1.0).into()]);
    let ewald = writer().with_kspace_style("ewald 1.0e-5");
    let long = forcefield(Some("coul/long/pme"), 10.0);
    let script = text(|out| ewald.write(out, &sim, &long, &water(true)));
    assert!(script.contains("\nkspace_style ewald 1.0e-5\n"), "{script}");

    let cut = forcefield(Some("coul/cut"), 10.0);
    let err = error(|out| ewald.write(out, &sim, &cut, &water(true)));
    assert!(err.contains("is not long-range"), "{err}");
}

#[test]
fn values_are_converted_from_the_simulation_units_into_the_scripts() {
    // metal: ps, bar → real: fs, atm.
    let mut stage = Dynamics::new("npt", 10, 0.002);
    stage.thermostat = Some(Thermostat::Langevin {
        temperature: 300.0,
        friction: 10.0,
        seed: 5,
    });
    stage.barostat = Some(Barostat::Berendsen {
        pressure: 1.01325,
        tau: 1.0,
        bulk_modulus: 1.01325,
    });
    let sim = simulation("metal", vec![stage.into()]);
    let ff = forcefield(Some("coul/long/pme"), 10.0);
    let script = text(|out| writer().write(out, &sim, &ff, &water(true)));
    let line = |prefix: &str| {
        script
            .lines()
            .find(|l| l.starts_with(prefix))
            .unwrap_or_else(|| panic!("no `{prefix}` line in\n{script}"))
            .to_owned()
    };
    let numbers = |l: String| -> Vec<F> {
        l.split_whitespace()
            .filter_map(|w| w.parse().ok())
            .collect()
    };
    assert!((numbers(line("timestep"))[0] - 2.0).abs() < 1e-12);
    // damp = 1/(10 ps⁻¹) = 0.1 ps = 100 fs.
    let langevin = numbers(line("fix thermostat"));
    assert!((langevin[2] - 100.0).abs() < 1e-9, "{langevin:?}");
    // 1.01325 bar = 1 atm; tau 1 ps = 1000 fs.
    let barostat = numbers(line("fix barostat"));
    for (got, want) in barostat.iter().zip([1.0, 1.0, 1000.0, 1.0]) {
        assert!((got - want).abs() < 1e-9, "{barostat:?}");
    }
}

#[test]
fn a_metal_script_writes_its_own_units_and_skin() {
    let sim = simulation("real", vec![Dynamics::new("nve", 10, 1.0).into()]);
    let ff = forcefield(Some("coul/long/pme"), 10.0);
    let metal = writer().with_units("metal");
    let script = text(|out| metal.write(out, &sim, &ff, &water(true)));
    assert!(script.contains("\nunits metal\n"), "{script}");
    assert!(script.contains("\nneighbor 2 bin\n"), "{script}");
    assert!(script.contains("\ntimestep 0.001\n"), "{script}");
}

#[test]
fn a_reduced_unit_script_refuses_a_simulation_in_physical_units() {
    let sim = simulation("real", vec![Dynamics::new("nve", 10, 1.0).into()]);
    let ff = forcefield(Some("coul/long/pme"), 10.0);
    let lj = writer().with_units("lj");
    let err = error(|out| lj.write(out, &sim, &ff, &water(true)));
    assert!(err.contains("lj"), "{err}");
}

#[test]
fn seeds_outside_what_lammps_reads_are_refused() {
    // fix langevin seeds RanMars with seed + rank, capped at 900000000.
    let mut stage = Dynamics::new("nvt", 10, 1.0);
    stage.thermostat = Some(langevin(900_000_001));
    let sim = simulation("real", vec![stage.into()]);
    let ff = forcefield(Some("coul/long/pme"), 10.0);
    let err = error(|out| writer().write(out, &sim, &ff, &water(true)));
    assert!(
        err.contains("seed 900000001") && err.contains("900000000"),
        "{err}"
    );
    assert!(err.starts_with("stage `nvt`: "), "{err}");

    let mut stage = Dynamics::new("nve", 10, 1.0);
    stage.velocities = Some(Velocities {
        temperature: 300.0,
        seed: 0,
    });
    let sim = simulation("real", vec![stage.into()]);
    let err = error(|out| writer().write(out, &sim, &ff, &water(true)));
    assert!(err.contains("velocities.seed 0"), "{err}");
}

#[test]
fn counts_beyond_a_32_bit_int_are_refused() {
    let sim = simulation(
        "real",
        vec![Dynamics::new("long", LAMMPS_INT_MAX + 1, 1.0).into()],
    );
    let ff = forcefield(Some("coul/long/pme"), 10.0);
    let err = error(|out| writer().write(out, &sim, &ff, &water(true)));
    assert!(err.contains("n_steps 2147483648"), "{err}");
}

#[test]
fn a_frame_without_atoms_is_refused() {
    let sim = simulation("real", vec![Dynamics::new("nve", 10, 1.0).into()]);
    let ff = forcefield(Some("coul/long/pme"), 10.0);
    let err = error(|out| writer().write(out, &sim, &ff, &Frame::new()));
    assert!(err.contains("no atoms"), "{err}");
}
