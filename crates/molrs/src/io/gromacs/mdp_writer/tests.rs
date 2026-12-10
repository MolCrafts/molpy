use super::*;
use crate::ff::ir::Params;
use crate::io::simulation_codec::fixtures::{
    error, forcefield, refusal, text, water, water_with_charges,
};
use crate::simulation::Velocities;

/// `key = value` lines as the writer pads them.
fn mdp(lines: &[(&str, &str)]) -> String {
    lines
        .iter()
        .map(|(k, v)| {
            if k.starts_with(';') {
                format!("{k}\n")
            } else {
                format!("{k:<24} = {v}\n")
            }
        })
        .collect()
}

/// `lj/cut` + `coul/long/pme` at 10 Å (1 nm), written for the periodic water.
const PME_1NM: [(&str, &str); 8] = [
    ("cutoff-scheme", "Verlet"),
    ("pbc", "xyz"),
    ("coulombtype", "PME"),
    ("coulomb-modifier", "None"),
    ("rcoulomb", "1"),
    ("vdwtype", "Cut-off"),
    ("vdw-modifier", "None"),
    ("rvdw", "1"),
];

fn simulation(units: &str, stages: Vec<Stage>) -> Simulation {
    Simulation::new(units, stages).unwrap()
}

/// The `.mdp` of stage `name` (simulation units `openmm`) for the
/// periodic water under `lj/cut` + `coul/long/pme` at 10 Å.
fn stage_mdp(stages: Vec<Stage>, name: &str) -> String {
    let sim = simulation("openmm", stages);
    let ff = forcefield(Some("coul/long/pme"), 10.0);
    text(|out| GromacsMdpWriter::new().write(out, &sim, name, &ff, &water(true)))
}

/// The `key = value` pairs of the one stage's `.mdp`, without the
/// comment and the nonbonded block.
fn stage_lines(stage: impl Into<Stage>) -> Vec<(String, String)> {
    let stage = stage.into();
    let name = stage.name().to_owned();
    let text = stage_mdp(vec![stage], &name);
    text.lines()
        .filter(|l| !l.starts_with(';'))
        .map(|l| {
            let (k, v) = l.split_once(" = ").expect("key = value");
            (k.trim_end().to_owned(), v.to_owned())
        })
        .take_while(|(k, _)| k != "cutoff-scheme")
        .collect()
}

fn value(lines: &[(String, String)], key: &str) -> Option<String> {
    lines.iter().find(|(k, _)| k == key).map(|(_, v)| v.clone())
}

fn refused(units: &str, stage: impl Into<Stage>) -> (String, String, String) {
    let stage = stage.into();
    let name = stage.name().to_owned();
    let sim = simulation(units, vec![stage]);
    let ff = forcefield(Some("coul/long/pme"), 10.0);
    let (engine, category, style, _) =
        refusal(|out| GromacsMdpWriter::new().write(out, &sim, &name, &ff, &water(true)));
    (engine, category, style)
}

fn refused_by(ff: &ForceField, frame: &Frame) -> (String, String) {
    let sim = simulation("openmm", vec![Dynamics::new("md", 10, 0.002).into()]);
    let (engine, category, style, _) =
        refusal(|out| GromacsMdpWriter::new().write(out, &sim, "md", ff, frame));
    assert_eq!(engine, "GROMACS");
    (category, style)
}

fn nonbonded_of(ff: &ForceField, frame: &Frame) -> String {
    let sim = simulation("openmm", vec![Dynamics::new("md", 10, 0.002).into()]);
    let text = text(|out| GromacsMdpWriter::new().write(out, &sim, "md", ff, frame));
    let start = text.find("cutoff-scheme").expect("the nonbonded block");
    text[start..].to_owned()
}

fn three_stages() -> Vec<Stage> {
    let em = Minimize::new(
        "em",
        Minimizer::SteepestDescent,
        ForceTolerance::MaxAtom(1000.0),
        5000,
    );
    let mut nvt = Dynamics::new("nvt", 50_000, 0.002);
    nvt.thermostat = Some(Thermostat::VRescale {
        temperature: 300.0,
        tau: 0.1,
        seed: 11,
    });
    nvt.constraints = Constraints::HBonds;
    nvt.velocities = Some(Velocities {
        temperature: 300.0,
        seed: 7,
    });
    nvt.trajectory_every = Some(500);
    nvt.thermo_every = Some(100);
    let mut npt = Dynamics::new("npt", 100_000, 0.002);
    npt.thermostat = Some(Thermostat::NoseHoover {
        temperature: 300.0,
        tau: 0.5,
        chain_length: 1,
    });
    npt.barostat = Some(Barostat::CRescale {
        pressure: 1.0,
        tau: 2.0,
        bulk_modulus: 20_000.0,
    });
    npt.constraints = Constraints::HBonds;
    npt.thermo_every = Some(100);
    vec![em.into(), nvt.into(), npt.into()]
}

#[test]
fn a_minimisation_stage_is_written_as_its_mdp() {
    let expected = "\
; GROMACS run parameters written by molrs: stage em (minimisation)
integrator               = steep
emtol                    = 1000
nsteps                   = 5000
cutoff-scheme            = Verlet
pbc                      = xyz
coulombtype              = PME
coulomb-modifier         = None
rcoulomb                 = 1
vdwtype                  = Cut-off
vdw-modifier             = None
rvdw                     = 1
";
    assert_eq!(stage_mdp(three_stages(), "em"), expected);
}

#[test]
fn a_dynamics_stage_after_a_minimisation_generates_velocities_and_starts_fresh() {
    let mut expected = vec![
        (
            "; GROMACS run parameters written by molrs: stage nvt (dynamics)",
            "",
        ),
        ("integrator", "md"),
        ("dt", "0.002"),
        ("nsteps", "50000"),
        ("tcoupl", "v-rescale"),
        ("tc-grps", "System"),
        ("tau-t", "0.1"),
        ("ref-t", "300"),
        ("ld-seed", "11"),
        ("pcoupl", "no"),
        ("constraints", "h-bonds"),
        ("constraint-algorithm", "lincs"),
        ("continuation", "no"),
        ("gen-vel", "yes"),
        ("gen-temp", "300"),
        ("gen-seed", "7"),
        ("nstxout-compressed", "500"),
        ("nstcalcenergy", "100"),
        ("nstenergy", "100"),
        ("nstlog", "100"),
    ];
    expected.extend(PME_1NM);
    assert_eq!(stage_mdp(three_stages(), "nvt"), mdp(&expected));
}

#[test]
fn a_dynamics_stage_after_dynamics_under_the_same_constraints_continues() {
    // The Nosé–Hoover tau-t is the period 2π·0.5 ps; compressibility 1/B.
    let mut expected = vec![
        (
            "; GROMACS run parameters written by molrs: stage npt (dynamics)",
            "",
        ),
        ("integrator", "md"),
        ("dt", "0.002"),
        ("nsteps", "100000"),
        ("tcoupl", "nose-hoover"),
        ("nh-chain-length", "1"),
        ("tc-grps", "System"),
        ("tau-t", "3.141592653589793"),
        ("ref-t", "300"),
        ("pcoupl", "C-rescale"),
        ("pcoupltype", "isotropic"),
        ("tau-p", "2"),
        ("ref-p", "1"),
        ("compressibility", "0.00005"),
        ("constraints", "h-bonds"),
        ("constraint-algorithm", "lincs"),
        ("continuation", "yes"),
        ("gen-vel", "no"),
        ("nstxout-compressed", "0"),
        ("nstcalcenergy", "100"),
        ("nstenergy", "100"),
        ("nstlog", "100"),
    ];
    expected.extend(PME_1NM);
    assert_eq!(stage_mdp(three_stages(), "npt"), mdp(&expected));
}

#[test]
fn a_change_of_constraints_restarts_from_an_unconstrained_state() {
    let mut stages = three_stages();
    if let Stage::Dynamics(npt) = &mut stages[2] {
        npt.constraints = Constraints::AllBonds;
    }
    let text = stage_mdp(stages, "npt");
    assert!(
        text.contains("\nconstraints              = all-bonds\n"),
        "{text}"
    );
    assert!(text.contains("\ncontinuation             = no\n"), "{text}");
}

#[test]
fn conjugate_gradient_is_integrator_cg() {
    let stage = Minimize::new(
        "em",
        Minimizer::ConjugateGradient,
        ForceTolerance::MaxAtom(10.0),
        100,
    );
    assert_eq!(
        value(&stage_lines(stage), "integrator").as_deref(),
        Some("cg")
    );
}

#[test]
fn what_a_gromacs_minimiser_cannot_state_is_refused_by_name() {
    let lbfgs = Minimize::new("em", Minimizer::Lbfgs, ForceTolerance::MaxAtom(10.0), 100);
    assert_eq!(
        refused("openmm", lbfgs),
        ("GROMACS".into(), "minimizer".into(), "lbfgs".into())
    );
    for tolerance in [ForceTolerance::Rms(1.0), ForceTolerance::Norm(1.0)] {
        let stage = Minimize::new("em", Minimizer::SteepestDescent, tolerance, 100);
        assert_eq!(
            refused("openmm", stage),
            (
                "GROMACS".into(),
                "force tolerance".into(),
                tolerance.name().into()
            )
        );
    }
    let mut stage = Minimize::new(
        "em",
        Minimizer::SteepestDescent,
        ForceTolerance::MaxAtom(10.0),
        100,
    );
    stage.energy_tolerance = Some(1e-6);
    assert_eq!(refused("openmm", stage.clone()).1, "energy tolerance");
    stage.energy_tolerance = None;
    stage.max_evaluations = Some(10);
    assert_eq!(refused("openmm", stage).1, "evaluation budget");
}

#[test]
fn dynamics_without_a_thermostat_is_md_without_coupling() {
    let lines = stage_lines(Dynamics::new("nve", 10, 0.001));
    assert_eq!(value(&lines, "integrator").as_deref(), Some("md"));
    assert_eq!(value(&lines, "tcoupl").as_deref(), Some("no"));
    assert_eq!(value(&lines, "pcoupl").as_deref(), Some("no"));
    assert_eq!(value(&lines, "constraints").as_deref(), Some("none"));
    assert_eq!(value(&lines, "constraint-algorithm"), None);
    assert_eq!(value(&lines, "nstenergy").as_deref(), Some("0"));
    assert_eq!(value(&lines, "nstcalcenergy"), None);
}

#[test]
fn a_langevin_thermostat_is_the_stochastic_dynamics_integrator() {
    let mut stage = Dynamics::new("nvt", 10, 0.002);
    stage.thermostat = Some(Thermostat::Langevin {
        temperature: 310.0,
        friction: 2.0,
        seed: 4,
    });
    let lines = stage_lines(stage);
    assert_eq!(value(&lines, "integrator").as_deref(), Some("sd"));
    assert_eq!(value(&lines, "tcoupl"), None);
    assert_eq!(value(&lines, "tc-grps").as_deref(), Some("System"));
    // tau-t = 1/γ.
    assert_eq!(value(&lines, "tau-t").as_deref(), Some("0.5"));
    assert_eq!(value(&lines, "ref-t").as_deref(), Some("310"));
    assert_eq!(value(&lines, "ld-seed").as_deref(), Some("4"));
}

#[test]
fn a_nose_hoover_chain_or_a_period_grompp_refuses_is_refused() {
    let mut stage = Dynamics::new("nvt", 10, 0.002);
    stage.thermostat = Some(Thermostat::NoseHoover {
        temperature: 300.0,
        tau: 0.5,
        chain_length: 3,
    });
    assert_eq!(refused("openmm", stage.clone()).2, "nose-hoover");

    // 2π·0.006 ps = 0.0377 ps < 20 steps of 0.002 ps.
    stage.thermostat = Some(Thermostat::NoseHoover {
        temperature: 300.0,
        tau: 0.006,
        chain_length: 1,
    });
    assert_eq!(refused("openmm", stage.clone()).1, "thermostat");
    // 2π·0.0064 ps = 0.0402 ps is enough.
    stage.thermostat = Some(Thermostat::NoseHoover {
        temperature: 300.0,
        tau: 0.0064,
        chain_length: 1,
    });
    assert!(value(&stage_lines(stage), "tau-t").is_some());
}

#[test]
fn a_v_rescale_tau_whose_buffer_drift_grompp_warns_about_is_refused() {
    // grompp's bound at 300 K: 0.5·τ·0.005 / (2·k·300) > 0.002 above
    // τ ≈ 3.99 ps.
    let at = |tau: F| {
        let mut stage = Dynamics::new("nvt", 10, 0.002);
        stage.thermostat = Some(Thermostat::VRescale {
            temperature: 300.0,
            tau,
            seed: 1,
        });
        stage
    };
    assert_eq!(
        value(&stage_lines(at(3.9)), "tau-t").as_deref(),
        Some("3.9")
    );
    assert_eq!(
        refused("openmm", at(4.1)),
        ("GROMACS".into(), "thermostat".into(), "v-rescale".into())
    );
}

#[test]
fn barostats_grompp_cannot_run_are_refused_by_name() {
    let barostats = [
        Barostat::Berendsen {
            pressure: 1.0,
            tau: 2.0,
            bulk_modulus: 20_000.0,
        },
        Barostat::MonteCarlo {
            pressure: 1.0,
            frequency: 25,
            seed: 1,
        },
        Barostat::Mtk {
            pressure: 1.0,
            tau: 2.0,
        },
    ];
    for barostat in barostats {
        let mut stage = Dynamics::new("npt", 10, 0.002);
        stage.thermostat = Some(Thermostat::VRescale {
            temperature: 300.0,
            tau: 0.1,
            seed: 1,
        });
        stage.barostat = Some(barostat);
        assert_eq!(
            refused("openmm", stage),
            ("GROMACS".into(), "barostat".into(), barostat.name().into())
        );
    }
}

#[test]
fn a_c_rescale_tau_shorter_than_25_steps_is_refused() {
    let mut stage = Dynamics::new("npt", 10, 0.002);
    stage.thermostat = Some(Thermostat::VRescale {
        temperature: 300.0,
        tau: 0.1,
        seed: 1,
    });
    stage.barostat = Some(Barostat::CRescale {
        pressure: 1.0,
        tau: 0.04,
        bulk_modulus: 20_000.0,
    });
    assert_eq!(
        refused("openmm", stage),
        ("GROMACS".into(), "barostat".into(), "c-rescale".into())
    );
}

#[test]
fn values_are_converted_into_gromacs_units() {
    // real: fs, kcal/mol/Å, atm → ps, kJ/mol/nm, bar.
    let em = Minimize::new(
        "em",
        Minimizer::SteepestDescent,
        ForceTolerance::MaxAtom(1.0),
        10,
    );
    let emtol: F = value(&stage_lines_in("real", em), "emtol")
        .unwrap()
        .parse()
        .unwrap();
    assert!((emtol - 41.84).abs() < 1e-9, "{emtol}");

    let mut npt = Dynamics::new("npt", 10, 2.0);
    npt.thermostat = Some(Thermostat::Langevin {
        temperature: 300.0,
        friction: 0.001,
        seed: 1,
    });
    npt.barostat = Some(Barostat::CRescale {
        pressure: 1.0,
        tau: 1000.0,
        bulk_modulus: 1.0,
    });
    let lines = stage_lines_in("real", npt);
    let num = |key| -> F { value(&lines, key).unwrap().parse().unwrap() };
    assert!((num("dt") - 0.002).abs() < 1e-15);
    assert!((num("tau-t") - 1.0).abs() < 1e-12, "1/(0.001 fs⁻¹) = 1 ps");
    assert!((num("tau-p") - 1.0).abs() < 1e-12);
    assert!((num("ref-p") - 1.01325).abs() < 1e-9);
    assert!((num("compressibility") - 1.0 / 1.01325).abs() < 1e-9);
}

fn stage_lines_in(units: &str, stage: impl Into<Stage>) -> Vec<(String, String)> {
    let stage = stage.into();
    let name = stage.name().to_owned();
    let sim = simulation(units, vec![stage]);
    let ff = forcefield(Some("coul/long/pme"), 10.0);
    text(|out| GromacsMdpWriter::new().write(out, &sim, &name, &ff, &water(true)))
        .lines()
        .filter_map(|l| l.split_once(" = "))
        .map(|(k, v)| (k.trim_end().to_owned(), v.to_owned()))
        .collect()
}

#[test]
fn an_unknown_stage_and_a_frame_without_a_box_are_refused() {
    let sim = simulation("openmm", vec![Dynamics::new("md", 10, 0.002).into()]);
    let ff = forcefield(Some("coul/long/pme"), 10.0);
    let err = error(|out| GromacsMdpWriter::new().write(out, &sim, "prod", &ff, &water(true)));
    assert!(err.contains("no stage named `prod`"), "{err}");

    assert_eq!(
        refused_by(&ff, &water(false)),
        ("box".into(), "free".into())
    );
}

#[test]
fn the_coulomb_method_follows_the_force_fields_coulomb_style() {
    let cut = nonbonded_of(&forcefield(Some("coul/cut"), 10.0), &water(true));
    assert!(
        cut.contains("\ncoulombtype              = Cut-off\n"),
        "{cut}"
    );

    // No Coulomb style and no charges: nothing to price.
    let neutral = water_with_charges(true, [0.0; 3]);
    let none = nonbonded_of(&forcefield(None, 10.0), &neutral);
    assert!(
        none.contains("\ncoulombtype              = Cut-off\n"),
        "{none}"
    );

    assert_eq!(
        refused_by(&forcefield(None, 10.0), &water(true)),
        ("coulomb".into(), "unstated".into())
    );
    assert_eq!(
        refused_by(&forcefield(Some("coul/long/pme"), 10.0), &neutral),
        ("coulomb".into(), "long-range".into())
    );
}

#[test]
fn cutoffs_must_be_stated_finite_and_one_except_a_longer_pme_one() {
    let mut ff = ForceField::new("t");
    ff.set_units("real");
    ff.def_style("pair", "lj/cut", Params::new()).unwrap();
    ff.def_style("pair", "coul/cut", Params::new()).unwrap();
    assert_eq!(
        refused_by(&ff, &water(true)),
        ("cutoff".into(), "unstated".into())
    );

    assert_eq!(
        refused_by(&forcefield(Some("coul/cut"), F::INFINITY), &water(true)),
        ("cutoff".into(), "infinite".into())
    );

    let unequal = |coulomb: &str| {
        let mut ff = ForceField::new("t");
        ff.set_units("real");
        ff.def_style("pair", "lj/cut", Params::from_iter([("cutoff", 10.0)]))
            .unwrap();
        ff.def_style("pair", coulomb, Params::from_iter([("cutoff", 12.0)]))
            .unwrap();
        ff
    };
    assert_eq!(
        refused_by(&unequal("coul/cut"), &water(true)),
        ("cutoff".into(), "unequal".into())
    );
    let pme = nonbonded_of(&unequal("coul/long/pme"), &water(true));
    assert!(pme.contains("\nrcoulomb                 = 1.2"), "{pme}");
    assert!(pme.contains("\nrvdw                     = 1\n"), "{pme}");
}

#[test]
fn a_shifted_dispersion_is_the_potential_shift_modifier() {
    let mut ff = ForceField::new("t");
    ff.set_units("real");
    ff.def_style(
        "pair",
        "lj/cut",
        Params::from_iter([("cutoff", 10.0), ("shift", 1.0)]),
    )
    .unwrap();
    ff.def_style(
        "pair",
        "coul/long/pme",
        Params::from_iter([("cutoff", 10.0)]),
    )
    .unwrap();
    let text = nonbonded_of(&ff, &water(true));
    assert!(
        text.contains("\nvdw-modifier             = Potential-shift\n"),
        "{text}"
    );
}

#[test]
fn a_charmm_switched_pair_style_is_refused() {
    let mut ff = ForceField::new("t");
    ff.set_units("real");
    ff.def_style(
        "pair",
        "lj/charmm",
        Params::from_iter([("inner", 8.0), ("cutoff", 10.0)]),
    )
    .unwrap();
    assert_eq!(
        refused_by(&ff, &water(true)),
        ("pair".into(), "lj/charmm".into())
    );
}
