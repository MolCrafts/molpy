use super::*;
use crate::ff::ir::Params;
use crate::io::simulation_codec::fixtures::{error, forcefield, refusal, text, water};
use crate::simulation::{ForceTolerance, Velocities};

fn writer() -> OpenmmScriptWriter {
    OpenmmScriptWriter::new("system.pdb", "forcefield.xml")
}

fn simulation(units: &str, stages: Vec<Stage>) -> Simulation {
    Simulation::new(units, stages).unwrap()
}

/// The script of `stages` (units `openmm`) for the periodic water under
/// `lj/cut` + `coul/long/pme` at 10 Å.
fn script(stages: Vec<Stage>) -> String {
    let sim = simulation("openmm", stages);
    let ff = forcefield(Some("coul/long/pme"), 10.0);
    text(|out| writer().write(out, &sim, &ff, &water(true)))
}

fn script_for(ff: &ForceField, frame: &Frame) -> String {
    let sim = simulation("openmm", vec![Dynamics::new("md", 10, 0.002).into()]);
    text(|out| writer().write(out, &sim, ff, frame))
}

fn refused(units: &str, stage: impl Into<Stage>) -> (String, String, String) {
    let sim = simulation(units, vec![stage.into()]);
    let ff = forcefield(Some("coul/long/pme"), 10.0);
    let (engine, category, style, _) = refusal(|out| writer().write(out, &sim, &ff, &water(true)));
    (engine, category, style)
}

fn refused_by(ff: &ForceField, frame: &Frame) -> (String, String) {
    let sim = simulation("openmm", vec![Dynamics::new("md", 10, 0.002).into()]);
    let (engine, category, style, _) = refusal(|out| writer().write(out, &sim, ff, frame));
    assert_eq!(engine, "OpenMM");
    (category, style)
}

/// The number before `unit` in the script's first line starting with
/// `prefix`.
fn number_before(script: &str, prefix: &str, unit: &str) -> F {
    let line = script
        .lines()
        .find(|l| l.starts_with(prefix))
        .unwrap_or_else(|| panic!("no `{prefix}` line in\n{script}"));
    let end = line
        .find(unit)
        .unwrap_or_else(|| panic!("no `{unit}` in {line}"));
    let start = line[..end]
        .rfind(|c: char| !(c.is_ascii_digit() || matches!(c, '.' | 'e' | '-')))
        .map_or(0, |i| i + 1);
    line[start..end].parse().unwrap()
}

#[test]
fn a_three_stage_simulation_is_written_as_one_script() {
    let em = Minimize::new("em", Minimizer::Lbfgs, ForceTolerance::Norm(3.0), 1000);
    let mut nvt = Dynamics::new("nvt", 5000, 0.002);
    nvt.thermostat = Some(Thermostat::Langevin {
        temperature: 300.0,
        friction: 1.0,
        seed: 42,
    });
    nvt.constraints = Constraints::HBonds;
    nvt.velocities = Some(Velocities {
        temperature: 300.0,
        seed: 7,
    });
    nvt.trajectory_every = Some(500);
    nvt.thermo_every = Some(100);
    let mut npt = Dynamics::new("npt", 10_000, 0.002);
    npt.thermostat = Some(Thermostat::NoseHoover {
        temperature: 300.0,
        tau: 0.5,
        chain_length: 3,
    });
    npt.barostat = Some(Barostat::MonteCarlo {
        pressure: 1.0,
        frequency: 25,
        seed: 9,
    });
    npt.constraints = Constraints::HBonds;
    npt.thermo_every = Some(100);

    // OpenMM stops when |F| <= tolerance·√N: a 2-norm of 3 over 3 atoms
    // is a tolerance of 3/√3. Nosé–Hoover: collision frequency 1/τ = 2.
    let tolerance = 3.0 / (3.0 as F).sqrt();
    let pme = "system = forcefield.createSystem(pdb.topology, nonbondedMethod=app.PME, \
               nonbondedCutoff=1*unit.nanometers, constraints=app.HBonds, rigidWater=False)";
    let carry = "\
simulation.context.setPeriodicBoxVectors(*state.getPeriodicBoxVectors())
simulation.context.setPositions(state.getPositions())
simulation.context.setVelocities(state.getVelocities())
simulation.context.applyConstraints(integrator.getConstraintTolerance())
simulation.context.applyVelocityConstraints(integrator.getConstraintTolerance())";
    let reporter = |stage: &str| {
        format!(
            "simulation.reporters.append(app.StateDataReporter(\"{stage}.csv\", 100, \
             step=True, time=True, potentialEnergy=True, kineticEnergy=True, \
             totalEnergy=True, temperature=True, volume=True, density=True))"
        )
    };
    let expected = format!(
        "\
\"\"\"OpenMM simulation written by molrs: stages em, nvt, npt.\"\"\"
import openmm
from openmm import unit
from openmm import app

pdb = app.PDBFile(\"system.pdb\")
forcefield = app.ForceField(\"forcefield.xml\")

# stage em: minimisation (lbfgs)
system = forcefield.createSystem(pdb.topology, nonbondedMethod=app.PME, nonbondedCutoff=1*unit.nanometers, constraints=None, rigidWater=False)
integrator = openmm.VerletIntegrator(0.001*unit.picoseconds)
simulation = app.Simulation(pdb.topology, system, integrator)
simulation.context.setPositions(pdb.positions)
simulation.minimizeEnergy(tolerance={tolerance}*unit.kilojoules_per_mole/unit.nanometer, maxIterations=1000)
state = simulation.context.getState(getPositions=True, getVelocities=True)

# stage nvt: dynamics
{pme}
integrator = openmm.LangevinMiddleIntegrator(300*unit.kelvin, 1/unit.picosecond, 0.002*unit.picoseconds)
integrator.setRandomNumberSeed(42)
simulation = app.Simulation(pdb.topology, system, integrator)
{carry}
simulation.context.setVelocitiesToTemperature(300*unit.kelvin, 7)
simulation.reporters.append(app.DCDReporter(\"nvt.dcd\", 500))
{nvt_reporter}
simulation.step(5000)
state = simulation.context.getState(getPositions=True, getVelocities=True)

# stage npt: dynamics
{pme}
barostat = openmm.MonteCarloBarostat(1*unit.bar, 300*unit.kelvin, 25)
barostat.setRandomNumberSeed(9)
system.addForce(barostat)
integrator = openmm.NoseHooverIntegrator(300*unit.kelvin, 2/unit.picosecond, 0.002*unit.picoseconds, 3)
simulation = app.Simulation(pdb.topology, system, integrator)
{carry}
{npt_reporter}
simulation.step(10000)
state = simulation.context.getState(getPositions=True, getVelocities=True)

# the final structure
topology = pdb.topology
topology.setPeriodicBoxVectors(state.getPeriodicBoxVectors())
with open(\"final.pdb\", \"w\", encoding=\"utf-8\") as handle:
    app.PDBFile.writeFile(topology, state.getPositions(), handle)
",
        nvt_reporter = reporter("nvt"),
        npt_reporter = reporter("npt"),
    );
    assert_eq!(script(vec![em.into(), nvt.into(), npt.into()]), expected);
}

#[test]
fn an_rms_tolerance_is_written_as_the_norm_openmm_tests() {
    // rms·√(3N)/√N = rms·√3.
    let stage = Minimize::new("em", Minimizer::Lbfgs, ForceTolerance::Rms(10.0), 100);
    let tolerance = number_before(
        &script(vec![stage.into()]),
        "simulation.minimizeEnergy",
        "*unit",
    );
    assert!(
        (tolerance - 10.0 * (3.0 as F).sqrt()).abs() < 1e-12,
        "{tolerance}"
    );
}

#[test]
fn what_openmms_minimiser_cannot_state_is_refused_by_name() {
    for minimizer in [Minimizer::SteepestDescent, Minimizer::ConjugateGradient] {
        let stage = Minimize::new("em", minimizer, ForceTolerance::Norm(1.0), 10);
        assert_eq!(
            refused("openmm", stage),
            ("OpenMM".into(), "minimizer".into(), minimizer.name().into())
        );
    }
    let stage = Minimize::new("em", Minimizer::Lbfgs, ForceTolerance::MaxAtom(1.0), 10);
    assert_eq!(refused("openmm", stage).1, "force tolerance");
    let mut stage = Minimize::new("em", Minimizer::Lbfgs, ForceTolerance::Norm(1.0), 10);
    stage.energy_tolerance = Some(1e-6);
    assert_eq!(refused("openmm", stage.clone()).1, "energy tolerance");
    stage.energy_tolerance = None;
    stage.max_evaluations = Some(10);
    assert_eq!(refused("openmm", stage).1, "evaluation budget");
}

#[test]
fn dynamics_without_a_thermostat_is_verlet_without_constraint_projection() {
    let script = script(vec![Dynamics::new("nve", 10, 0.001).into()]);
    assert!(
        script.contains("\nintegrator = openmm.VerletIntegrator(0.001*unit.picoseconds)\n"),
        "{script}"
    );
    assert!(script.contains("constraints=None"), "{script}");
    assert!(!script.contains("applyConstraints"), "{script}");
    assert!(
        script.contains("\nsimulation.context.setPositions(pdb.positions)\n"),
        "{script}"
    );
}

#[test]
fn thermostats_and_barostats_openmm_lacks_are_refused_by_name() {
    let mut stage = Dynamics::new("nvt", 10, 0.002);
    stage.thermostat = Some(Thermostat::VRescale {
        temperature: 300.0,
        tau: 0.1,
        seed: 1,
    });
    assert_eq!(
        refused("openmm", stage),
        ("OpenMM".into(), "thermostat".into(), "v-rescale".into())
    );
    let barostats = [
        Barostat::Berendsen {
            pressure: 1.0,
            tau: 1.0,
            bulk_modulus: 20_000.0,
        },
        Barostat::CRescale {
            pressure: 1.0,
            tau: 1.0,
            bulk_modulus: 20_000.0,
        },
        Barostat::Mtk {
            pressure: 1.0,
            tau: 1.0,
        },
    ];
    for barostat in barostats {
        let mut stage = Dynamics::new("npt", 10, 0.002);
        stage.thermostat = Some(Thermostat::Langevin {
            temperature: 300.0,
            friction: 1.0,
            seed: 1,
        });
        stage.barostat = Some(barostat);
        assert_eq!(
            refused("openmm", stage),
            ("OpenMM".into(), "barostat".into(), barostat.name().into())
        );
    }
}

#[test]
fn a_seed_openmm_reads_as_choose_one_is_refused() {
    let mut stage = Dynamics::new("nvt", 10, 0.002);
    stage.thermostat = Some(Thermostat::Langevin {
        temperature: 300.0,
        friction: 1.0,
        seed: 0,
    });
    let sim = simulation("openmm", vec![stage.into()]);
    let ff = forcefield(Some("coul/long/pme"), 10.0);
    let err = error(|out| writer().write(out, &sim, &ff, &water(true)));
    assert!(err.starts_with("stage `nvt`: seed 0"), "{err}");
}

#[test]
fn values_are_converted_into_openmm_units() {
    // real: fs, atm → ps, bar.
    let mut stage = Dynamics::new("npt", 10, 2.0);
    stage.thermostat = Some(Thermostat::NoseHoover {
        temperature: 300.0,
        tau: 100.0,
        chain_length: 1,
    });
    stage.barostat = Some(Barostat::MonteCarlo {
        pressure: 1.0,
        frequency: 25,
        seed: 1,
    });
    let sim = simulation("real", vec![stage.into()]);
    let ff = forcefield(Some("coul/long/pme"), 10.0);
    let script = text(|out| writer().write(out, &sim, &ff, &water(true)));
    // 1/(100 fs) = 10 ps⁻¹; 2 fs = 0.002 ps; 1 atm = 1.01325 bar.
    let integrator = "integrator = openmm.NoseHooverIntegrator(";
    assert!((number_before(&script, integrator, "/unit.picosecond") - 10.0).abs() < 1e-9);
    assert!((number_before(&script, integrator, "*unit.picoseconds") - 0.002).abs() < 1e-15);
    let barostat = "barostat = openmm.MonteCarloBarostat(";
    assert!((number_before(&script, barostat, "*unit.bar") - 1.01325).abs() < 1e-9);

    let mut stage = Dynamics::new("nvt", 10, 2.0);
    stage.thermostat = Some(Thermostat::Langevin {
        temperature: 300.0,
        friction: 0.001,
        seed: 1,
    });
    let sim = simulation("real", vec![stage.into()]);
    let script = text(|out| writer().write(out, &sim, &ff, &water(true)));
    let friction = number_before(&script, "integrator = openmm.Langevin", "/unit.picosecond");
    assert!(
        (friction - 1.0).abs() < 1e-9,
        "0.001 fs⁻¹ = 1 ps⁻¹, got {friction}"
    );
}

#[test]
fn a_cut_off_coulomb_is_a_reaction_field_of_dielectric_one() {
    let script = script_for(&forcefield(Some("coul/cut"), 10.0), &water(true));
    assert!(
        script.contains("nonbondedMethod=app.CutoffPeriodic, nonbondedCutoff=1*unit.nanometers,"),
        "{script}"
    );
    assert!(
        script.contains(
            "for force in system.getForces():\n    if isinstance(force, openmm.NonbondedForce):\n        force.setReactionFieldDielectric(1.0)\n"
        ),
        "{script}"
    );
}

#[test]
fn a_frame_without_a_box_is_simulated_without_periodic_images() {
    let script = script_for(&forcefield(Some("coul/cut"), 10.0), &water(false));
    assert!(
        script.contains("nonbondedMethod=app.CutoffNonPeriodic,"),
        "{script}"
    );
    assert!(!script.contains("PeriodicBoxVectors"), "{script}");

    let script = script_for(&forcefield(Some("coul/cut"), F::INFINITY), &water(false));
    assert!(
        script.contains("nonbondedMethod=app.NoCutoff, constraints=None,"),
        "{script}"
    );
    assert!(!script.contains("setReactionFieldDielectric"), "{script}");
}

#[test]
fn nonbonded_settings_openmm_cannot_state_are_refused() {
    assert_eq!(
        refused_by(&forcefield(Some("coul/long/pme"), 10.0), &water(false)),
        ("coulomb".into(), "long-range".into())
    );
    assert_eq!(
        refused_by(&forcefield(Some("coul/cut"), F::INFINITY), &water(true)),
        ("cutoff".into(), "infinite".into())
    );

    let mut unstated = ForceField::new("t");
    unstated.set_units("real");
    unstated.def_style("pair", "lj/cut", Params::new()).unwrap();
    assert_eq!(
        refused_by(&unstated, &water(true)),
        ("cutoff".into(), "unstated".into())
    );

    let mut unequal = forcefield(None, 10.0);
    unequal
        .def_style(
            "pair",
            "coul/long/pme",
            Params::from_iter([("cutoff", 12.0)]),
        )
        .unwrap();
    assert_eq!(
        refused_by(&unequal, &water(true)),
        ("cutoff".into(), "unequal".into())
    );

    let mut charmm = ForceField::new("t");
    charmm.set_units("real");
    charmm
        .def_style(
            "pair",
            "lj/charmm",
            Params::from_iter([("inner", 8.0), ("cutoff", 10.0)]),
        )
        .unwrap();
    assert_eq!(
        refused_by(&charmm, &water(true)),
        ("pair".into(), "lj/charmm".into())
    );
}

#[test]
fn a_monte_carlo_barostat_needs_a_periodic_box() {
    let mut stage = Dynamics::new("npt", 10, 0.002);
    stage.thermostat = Some(Thermostat::Langevin {
        temperature: 300.0,
        friction: 1.0,
        seed: 1,
    });
    stage.barostat = Some(Barostat::MonteCarlo {
        pressure: 1.0,
        frequency: 25,
        seed: 1,
    });
    let sim = simulation("openmm", vec![stage.into()]);
    let ff = forcefield(Some("coul/cut"), 10.0);
    let (_, category, style, _) = refusal(|out| writer().write(out, &sim, &ff, &water(false)));
    assert_eq!(
        (category.as_str(), style.as_str()),
        ("barostat", "monte-carlo")
    );
}

#[test]
fn a_named_platform_and_file_names_are_written_as_python_strings() {
    let sim = simulation("openmm", vec![Dynamics::new("md", 10, 0.002).into()]);
    let ff = forcefield(Some("coul/long/pme"), 10.0);
    let writer = OpenmmScriptWriter::new("my \"box\".pdb", "ff\\x.xml")
        .with_platform("CUDA")
        .with_final_pdb("out.pdb");
    let script = text(|out| writer.write(out, &sim, &ff, &water(true)));
    assert!(
        script.contains("\npdb = app.PDBFile(\"my \\\"box\\\".pdb\")\n"),
        "{script}"
    );
    assert!(
        script.contains("\nforcefield = app.ForceField(\"ff\\\\x.xml\")\n"),
        "{script}"
    );
    assert!(
        script.contains("\nplatform = openmm.Platform.getPlatformByName(\"CUDA\")\n"),
        "{script}"
    );
    assert!(
        script.contains(
            "\nsimulation = app.Simulation(pdb.topology, system, integrator, platform)\n"
        ),
        "{script}"
    );
    assert!(script.contains("with open(\"out.pdb\", \"w\""), "{script}");
}
