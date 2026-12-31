//! Tests of the LAMMPS log reader.

use super::*;

#[test]
fn a_log_is_recognised_by_its_run_and_not_by_its_banner() {
    assert!(is_lammps_log(sample_full_log()));
    // A run that died in setup printed the banner but never a run.
    assert!(!is_lammps_log(
        "LAMMPS (1 Jan 2026)\nERROR: Unknown command\n"
    ));
    assert!(!is_lammps_log(""));
    // The reader agrees: what the sniffer refuses has no run.
    let banner_only = "LAMMPS (1 Jan 2026)\nTotal wall time: 0:00:00\n";
    assert!(!is_lammps_log(banner_only));
    assert!(
        read_lammps_log(banner_only.as_bytes(), "default")
            .unwrap()
            .runs
            .is_empty()
    );
}

fn sample_full_log() -> &'static str {
    r#"LAMMPS (1 Jan 2026)
using 1 OpenMP thread(s) per MPI task
Per MPI rank memory allocation (min/avg/max) = 4.5 | 4.75 | 5.0 Mbytes
Step Temp PotEng E_pair
0 300.0 -1000.0 -900.0
10 305.0 -1010.0 -910.0
Loop time of 0.2 on 2 procs for 10 steps with 100 atoms
Performance: 432.0 ns/day, 0.056 hours/ns, 50.0 timesteps/s, 5.0 katom-step/s
98.5% CPU use with 2 MPI tasks x 1 OpenMP threads

MPI task timing breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Pair    | 0.010 | 0.011 | 0.012 | 0.0 | 55.0
Neigh   | 0.002 | 0.003 | 0.004 | 0.0 | 15.0

Thread timings breakdown:
Section |  min time  |  avg time  |  max time  |%varavg| %total
---------------------------------------------------------------
Pair    | 0.005 | 0.006 | 0.007 | 0.0 | 30.0

Nlocal:    50 ave 55 max 45 min
Histogram: 1 0 0 0 0 0 0 0 0 1
Nghost:    10 ave 12 max 8 min
Histogram: 0 1 0 0 0 0 0 0 1 0
Neighs:    150 ave 160 max 140 min
Histogram: 0 0 1 0 0 0 0 1 0 0
Total # of neighbors = 300
Ave neighs/atom = 3.0
Ave special neighs/atom = 2.0
Neighbor list builds = 1
Dangerous builds = 0
WARNING: test warning
Total wall time: 0:00:01
"#
}

#[test]
fn parses_nested_run_structure() {
    let log = read_lammps_log(sample_full_log().as_bytes(), "default").unwrap();
    assert_eq!(log.version.as_deref(), Some("LAMMPS (1 Jan 2026)"));
    assert_eq!(log.total_wall_time.as_deref(), Some("0:00:01"));
    assert_eq!(log.runs.len(), 1);

    let run = &log.runs[0];
    assert_eq!(run.memory.as_ref().unwrap().average, 4.75);
    assert_eq!(
        run.thermo.as_ref().unwrap().columns,
        vec!["Step", "Temp", "PotEng", "E_pair"]
    );
    assert_eq!(run.thermo.as_ref().unwrap().rows[0][0], 0.0);
    assert_eq!(run.thermo.as_ref().unwrap().rows[1][0], 10.0);
    assert_eq!(run.loop_time.as_ref().unwrap().procs, 2);
    assert_eq!(run.loop_time.as_ref().unwrap().steps, Some(10));
    assert_eq!(run.loop_time.as_ref().unwrap().atoms, Some(100));
    assert_eq!(
        run.performance
            .as_ref()
            .unwrap()
            .atom_steps_units
            .as_deref(),
        Some("katom-step/s")
    );
    assert_eq!(run.cpu_use.as_ref().unwrap().mpi_tasks, 2);
    assert_eq!(run.cpu_use.as_ref().unwrap().omp_threads, Some(1));
    assert_eq!(
        run.mpi_task_timing.as_ref().unwrap().rows[0].section,
        "Pair"
    );
    assert_eq!(
        run.thread_timing.as_ref().unwrap().rows[0].percent_total,
        30.0
    );
    assert_eq!(run.load_balance[0].name, "Nlocal");
    assert_eq!(
        run.load_balance[0].histogram,
        vec![1, 0, 0, 0, 0, 0, 0, 0, 0, 1]
    );
    assert_eq!(
        run.neighbor_statistics.as_ref().unwrap().total_neighbors,
        Some(300)
    );
    assert_eq!(
        run.neighbor_statistics.as_ref().unwrap().dangerous_builds,
        Some(0)
    );
    assert_eq!(run.warnings[0].message, "test warning");
    assert!(run.raw_text.contains("Step Temp PotEng E_pair"));
}

fn minimize_log(stats: &str) -> String {
    format!(
        "\
LAMMPS (1 Jan 2026)
Per MPI rank memory allocation (min/avg/max) = 1 | 1 | 1 Mbytes
Step Temp PotEng
0 0.0 500.0
7 0.0 -12.5
Loop time of 0.1 on 1 procs for 7 steps with 4 atoms

{stats}
MPI task timing breakdown:
Total wall time: 0:00:01
"
    )
}

const STATS: &str = "\
Minimization stats:
  Stopping criterion = energy tolerance
  Energy initial, next-to-last, final = 
      500.25   -12.5   -12.75
  Force two-norm initial, final = 1.5e+03 0.25
  Force max component initial, final = 800 0.125
  Final line search alpha, max atom move = 0.5 0.0625
  Iterations, force evaluations = 7 15
";

#[test]
fn minimization_stats_are_read_from_a_minimize_run() {
    let log = read_lammps_log(minimize_log(STATS).as_bytes(), "default").unwrap();
    let stats = log.runs[0].minimization.as_ref().unwrap();
    assert_eq!(stats.stopping_criterion, "energy tolerance");
    assert_eq!(stats.energy, [500.25, -12.5, -12.75]);
    assert_eq!(stats.force_two_norm, [1500.0, 0.25]);
    assert_eq!(stats.force_max_component, [800.0, 0.125]);
    assert_eq!(stats.line_search_alpha, 0.5);
    assert_eq!(stats.max_atom_move, 0.0625);
    assert_eq!((stats.iterations, stats.force_evaluations), (7, 15));
    assert_eq!(stats.raw_lines.len(), 8);
    assert!(
        log.runs[0]
            .unparsed_log
            .iter()
            .all(|line| !line.contains("Stopping criterion")),
        "a parsed block is not also unparsed"
    );
}

#[test]
fn a_dynamics_run_has_no_minimization() {
    let log = read_lammps_log(sample_full_log().as_bytes(), "default").unwrap();
    assert!(log.runs[0].minimization.is_none());
}

#[test]
fn an_incomplete_minimization_block_stays_unparsed() {
    let broken = STATS.replace("  Iterations, force evaluations = 7 15\n", "");
    let log = read_lammps_log(minimize_log(&broken).as_bytes(), "default").unwrap();
    assert!(log.runs[0].minimization.is_none());
    assert!(
        log.runs[0]
            .unparsed_log
            .iter()
            .any(|line| line.contains("Stopping criterion = energy tolerance"))
    );
}

#[test]
fn parses_two_stages() {
    let text = "\
LAMMPS (1 Jan 2026)
...
Per MPI rank memory allocation (min/avg/max) = 1 | 1 | 1 Mbytes
Step Temp PotEng
0 300.0 -1000.0
10 305.0 -1010.0
Loop time of 0.1 on 1 procs
...
Per MPI rank memory allocation (min/avg/max) = 1 | 1 | 1 Mbytes
Step Temp PotEng
20 310.0 -1020.0
30 315.0 -1030.0
Loop time of 0.1 on 1 procs
";
    let log = read_lammps_log(text.as_bytes(), "default").unwrap();
    assert_eq!(log.runs.len(), 2);
    assert_eq!(log.runs[0].thermo.as_ref().unwrap().rows[0][0], 0.0);
    assert_eq!(log.runs[1].thermo.as_ref().unwrap().rows[0][0], 20.0);
}

#[test]
fn handles_no_thermo_block() {
    let text = "LAMMPS (1 Jan 2026)\n# nothing happened\n";
    let log = read_lammps_log(text.as_bytes(), "default").unwrap();
    assert!(log.runs.is_empty());
    assert!(log.version.as_ref().unwrap().starts_with("LAMMPS"));
}

#[test]
fn matchers_cover_optional_tails() {
    assert!(match_loop_time("Loop time of 0.1 on 1 procs").is_some());
    assert_eq!(
        match_loop_time("Loop time of 0.2 on 2 procs for 10 steps with 100 atoms")
            .unwrap()
            .2,
        Some(10)
    );
    let perf = match_performance(
        "Performance: 432.0 ns/day, 0.056 hours/ns, 50.0 timesteps/s, 5.0 katom-step/s",
    )
    .unwrap();
    assert_eq!(perf.4.as_deref(), Some("katom-step/s"));
    let perf2 = match_performance("Performance: 0.071 ns/day, 336.080 hours/ns, 1.653 timesteps/s")
        .unwrap();
    assert!(perf2.3.is_none());
}

/// A log written with `log ... append` carries one `Total wall time:` per
/// LAMMPS invocation. Clamping every run to the first of them put the end
/// index before the start for runs belonging to a later invocation, and
/// `lines[start..end]` panicked with
/// `slice index starts at N but ends at M`.
#[test]
fn appended_restart_log_keeps_runs_of_every_invocation() {
    let text = "\
LAMMPS (30 Mar 2026)
Per MPI rank memory allocation (min/avg/max) = 1 | 1 | 1 Mbytes
   Step          Temp
         0   400
      1000   398
Loop time of 1.0 on 1 procs for 1000 steps with 10 atoms
Total wall time: 0:00:01
Per MPI rank memory allocation (min/avg/max) = 1 | 1 | 1 Mbytes
   Step          Temp
      1000   398
      2000   396
Loop time of 1.0 on 1 procs for 1000 steps with 10 atoms
Total wall time: 0:00:02
";
    let log = read_lammps_log(text.as_bytes(), "default").unwrap();
    assert_eq!(log.runs.len(), 2, "both invocations' runs survive");
    for run in &log.runs {
        let thermo = run.thermo.as_ref().expect("thermo");
        assert_eq!(thermo.n_rows(), 2);
    }
    // The second run's rows come from the second invocation, not the first.
    assert_eq!(log.runs[1].thermo.as_ref().unwrap().rows[0][0], 1000.0);
}

#[test]
fn run_ranges_never_invert_when_wall_time_precedes_a_run() {
    let lines = vec![
        "Per MPI rank memory allocation (min/avg/max) = 1 | 1 | 1 Mbytes",
        "Total wall time: 0:00:01",
        "Per MPI rank memory allocation (min/avg/max) = 1 | 1 | 1 Mbytes",
    ];
    for (start, end) in find_run_ranges(&lines) {
        assert!(start <= end, "range {start}..{end} inverted");
    }
}

/// A one-run log whose thermo table is `table` (header and rows, with
/// whatever LAMMPS printed between them).
fn one_run(table: &str) -> String {
    format!(
        "LAMMPS (1 Jan 2026)\n\
         Per MPI rank memory allocation (min/avg/max) = 4.5 | 4.75 | 5.0 Mbytes\n\
         {table}\
         Loop time of 0.2 on 1 procs for 20 steps with 100 atoms\n\
         Total wall time: 0:00:01\n"
    )
}

fn thermo_of(text: &str, style: &str) -> LammpsThermo {
    read_lammps_log(text.as_bytes(), style).unwrap().runs[0]
        .thermo
        .clone()
        .expect("a thermo table")
}

/// A warning and a constraint fix's statistics between rows end nothing:
/// every row is read, and the lines between stay the run's (its warnings,
/// its setup log).
#[test]
fn rows_after_a_warning_or_constraint_stats_are_read() {
    let text = one_run(
        "Step Temp PotEng TotEng\n\
         0 300 -10 -5\n\
         WARNING: Bond/angle/dihedral extent > half of periodic box length (src/domain.cpp:936)\n\
         10 301 -11 -6\n\
         SHAKE stats (type/ave/delta) on step 20\n\
         \x20 4 1.111 1.44264e-05\n\
         \x20 31 104.519 0.00396029\n\
         RATTLE stats (type/ave/delta/count) on step 20\n\
         Bond:  4   1.111     1.4e-05        12\n\
         Angle: 31  104.52    0.0039          6\n\
         20 302 -12 -7\n",
    );
    let log = read_lammps_log(text.as_bytes(), "default").unwrap();
    let run = &log.runs[0];
    let thermo = run.thermo.as_ref().unwrap();
    assert_eq!(thermo.columns, ["Step", "Temp", "PotEng", "TotEng"]);
    assert_eq!(
        thermo.rows,
        [
            [0.0, 300.0, -10.0, -5.0],
            [10.0, 301.0, -11.0, -6.0],
            [20.0, 302.0, -12.0, -7.0]
        ]
    );
    assert_eq!(run.warnings.len(), 1);
    // Lines before `Loop time` that are no part of a table are the run's
    // setup log.
    assert!(
        run.setup_log
            .iter()
            .any(|line| line.starts_with("SHAKE stats"))
    );
    assert!(
        run.setup_log
            .iter()
            .any(|line| line.trim() == "4 1.111 1.44264e-05")
    );
}

/// A bare constraint-stats row has a three-column table's shape: which one
/// it is cannot be told, so the log is refused rather than misread.
#[test]
fn a_bare_stats_row_in_a_three_column_table_is_refused() {
    let text = one_run(
        "Step Temp Press\n\
         0 300 1\n\
         SHAKE stats (type/ave/delta) on step 10\n\
         \x20 4 1.111 1.44264e-05\n\
         10 301 2\n",
    );
    let err = read_lammps_log(text.as_bytes(), "default").unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
    assert!(
        err.to_string()
            .starts_with("run 0: the constraint-stats row `4 1.111 1.44264e-05`")
    );
}

/// `thermo_style multi` is a block per step; it reads into one table, its
/// columns the step, the CPU time and the quantities in printed order.
#[test]
fn a_multi_style_table_is_one_row_per_block() {
    let text = one_run(
        "---------------- Step        0 ----- CPU =      0.0000 (sec) ----------------\n\
         TotEng   =     -5237.4580 KinEng   =      1134.9186 Temp     =       282.1005 \n\
         PotEng   =     -6372.3766 Press    =      -837.0112 \n\
         SHAKE stats (type/ave/delta) on step 10\n\
         \x20 4 1.111 1.44264e-05\n\
         ---------------- Step       10 ----- CPU =      1.0190 (sec) ----------------\n\
         TotEng   =     -5247.5537 KinEng   =      1132.4000 Temp     =       281.4745 \n\
         PotEng   =     -6379.9537 Press    =     -1331.7946 \n",
    );
    let thermo = thermo_of(&text, "multi");
    assert_eq!(
        thermo.columns,
        ["Step", "CPU", "TotEng", "KinEng", "Temp", "PotEng", "Press"]
    );
    assert_eq!(
        thermo.rows,
        [
            [
                0.0, 0.0, -5237.4580, 1134.9186, 282.1005, -6372.3766, -837.0112
            ],
            [
                10.0, 1.0190, -5247.5537, 1132.4000, 281.4745, -6379.9537, -1331.7946
            ]
        ]
    );
    assert_eq!(thermo.raw_lines.len(), 6);
    // The same log read as columns has no table.
    let log = read_lammps_log(text.as_bytes(), "default").unwrap();
    assert!(log.runs[0].thermo.is_none());
}

/// A run still going has no `Loop time` line; its whole rows are read, a row
/// LAMMPS is in the middle of writing is not.
#[test]
fn an_open_run_has_the_rows_written_whole() {
    let memory = "Per MPI rank memory allocation (min/avg/max) = 1 | 1 | 1 Mbytes\n";
    let rows = |text: &str| {
        let log = read_lammps_log(text.as_bytes(), "default").unwrap();
        assert!(log.runs[0].loop_time.is_none());
        log.runs[0].thermo.as_ref().map(|t| t.rows.clone())
    };
    let cut = format!("{memory}Step Density TotEng\n0 0.8 -3.0\n10 0.9 -4");
    assert_eq!(rows(&cut), Some(vec![vec![0.0, 0.8, -3.0]]));
    assert_eq!(
        rows(&format!("{cut}.25\n")),
        Some(vec![vec![0.0, 0.8, -3.0], vec![10.0, 0.9, -4.25]])
    );
    // Cut in the header, and in the memory line itself.
    assert_eq!(rows(&format!("{memory}Step Den")), None);
    assert_eq!(rows(memory.trim_end()), None);
}

/// The last block of an open `multi` run is read when it is as long as the
/// first; a lone one, which nothing shows to be whole, is not.
#[test]
fn an_open_multi_run_has_the_blocks_written_whole() {
    let memory = "Per MPI rank memory allocation (min/avg/max) = 1 | 1 | 1 Mbytes\n";
    let block = |step: u32| {
        format!(
            "------------ Step {step} ----- CPU = 0.5 (sec) -------------\n\
             TotEng = -3.5 KinEng = 1.5 Temp = 300.0\nPotEng = -5.0 E_bond = 0.0 E_angle = 0.25\n"
        )
    };
    let steps = |text: String| {
        let log = read_lammps_log(text.as_bytes(), "multi").unwrap();
        log.runs[0]
            .thermo
            .as_ref()
            .map_or(vec![], |t| t.rows.iter().map(|row| row[0]).collect())
    };
    let (first, second) = (block(0), block(10));
    assert_eq!(steps(format!("{memory}{first}{second}")), [0.0, 10.0]);
    let line = second.rfind("PotEng").unwrap();
    for at in [line, second.len() - 1] {
        assert_eq!(steps(format!("{memory}{first}{}", &second[..at])), [0.0]);
    }
    assert_eq!(steps(format!("{memory}{first}")), [0.0; 0]);
}

#[test]
fn a_multi_block_naming_other_quantities_is_refused() {
    let text = one_run(
        "---------------- Step        0 ----- CPU =      0.0000 (sec) ----------------\n\
         TotEng   =     -5237.4580 Temp     =       282.1005 \n\
         ---------------- Step       10 ----- CPU =      1.0190 (sec) ----------------\n\
         TotEng   =     -5247.5537 Press    =      -837.0112 \n",
    );
    let err = read_lammps_log(text.as_bytes(), "multi").unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
    assert!(err.to_string().contains("step 10 prints"), "{err}");
}

/// A style the reader cannot read is refused, not answered with no table.
#[test]
fn an_unknown_thermo_style_is_refused() {
    let err = read_lammps_log(sample_full_log().as_bytes(), "yaml").unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
    assert!(err.to_string().contains("thermo style `yaml`"), "{err}");
}

fn echoed(units: &str, table: &str) -> String {
    one_run(table).replacen(
        "LAMMPS (1 Jan 2026)\n",
        &format!("LAMMPS (1 Jan 2026)\nunits {units}\n"),
        1,
    )
}

fn float_column(block: &crate::core::Block, key: &str) -> Vec<f64> {
    block
        .get(key)
        .and_then(|c| c.get::<f64>())
        .unwrap_or_else(|| panic!("no float column {key}"))
        .iter()
        .copied()
        .collect()
}

/// The last `units` command echoed before a run is the run's; a trailing
/// comment is no part of it, and a log that echoes none says so.
#[test]
fn a_run_takes_the_last_units_command_echoed_before_it() {
    let table = "Step Temp\n0 300\n";
    let text = one_run(table).replacen(
        "LAMMPS (1 Jan 2026)\n",
        "LAMMPS (1 Jan 2026)\nunits metal\nunits    real   # kcal/mol, fs\n",
        1,
    );
    let log = read_lammps_log(text.as_bytes(), "default").unwrap();
    assert_eq!(log.runs[0].units.as_deref(), Some("real"));
    let silent = read_lammps_log(one_run(table).as_bytes(), "default").unwrap();
    assert_eq!(silent.runs[0].units, None);
}

/// Each quantity LAMMPS names is read under its thermo key and converted;
/// every other column keeps LAMMPS's name and number. `real` to `openmm`:
/// fs → ps is 1e-3, kcal/mol → kJ/mol 4.184, atm → bar 1.01325,
/// Å³ → nm³ 1e-3; K is K.
#[test]
fn the_thermo_block_names_each_quantity_and_converts_it() {
    let text = echoed(
        "real",
        "Step Time Temp PotEng E_pair Press Volume\n\
         0 0 300 -100 -90 1 27000\n\
         10 20 310 -110 -95 2 27100\n",
    );
    let run = &read_lammps_log(text.as_bytes(), "default").unwrap().runs[0];
    let block = run.thermo_block(None, "openmm").unwrap().unwrap();
    assert_eq!(
        block.keys().collect::<Vec<_>>(),
        [
            "step",
            "time",
            "temperature",
            "potential_energy",
            "pressure",
            "volume",
            "E_pair"
        ]
    );
    let steps: Vec<i64> = block
        .get("step")
        .and_then(|c| c.get::<i64>())
        .unwrap()
        .iter()
        .copied()
        .collect();
    assert_eq!(steps, [0, 10]);
    let close = |got: Vec<f64>, want: [f64; 2]| {
        for (g, w) in got.iter().zip(want) {
            assert!(
                (g - w).abs() <= 1e-9 * w.abs().max(1.0),
                "{got:?} vs {want:?}"
            );
        }
    };
    close(float_column(&block, "time"), [0.0, 0.02]);
    close(float_column(&block, "temperature"), [300.0, 310.0]);
    close(float_column(&block, "potential_energy"), [-418.4, -460.24]);
    close(float_column(&block, "pressure"), [1.01325, 2.0265]);
    close(float_column(&block, "volume"), [27.0, 27.1]);
    assert_eq!(float_column(&block, "E_pair"), [-90.0, -95.0]);
    // In its own units nothing changes, and a `multi` table reads the same
    // way, its CPU column LAMMPS's.
    let same = run.thermo_block(Some("real"), "real").unwrap().unwrap();
    assert_eq!(float_column(&same, "potential_energy"), [-100.0, -110.0]);
    let multi = echoed(
        "metal",
        "---------------- Step        0 ----- CPU =      0.5000 (sec) ----------------\n\
         TotEng   =        -1.0000 Temp     =       300.0000 \n",
    );
    let run = &read_lammps_log(multi.as_bytes(), "multi").unwrap().runs[0];
    let block = run.thermo_block(None, "metal").unwrap().unwrap();
    assert_eq!(
        block.keys().collect::<Vec<_>>(),
        ["step", "temperature", "total_energy", "CPU"]
    );
    assert_eq!(float_column(&block, "CPU"), [0.5]);
}

#[test]
fn the_thermo_block_is_read_only_in_the_units_it_was_printed_in() {
    use std::io::ErrorKind::InvalidInput;
    let table = "Step PotEng\n0 -1\n";
    let refusal = |text: &str, deck: Option<&str>, units: &str| {
        let run = &read_lammps_log(text.as_bytes(), "default").unwrap().runs[0];
        let err = run.thermo_block(deck, units).unwrap_err();
        assert_eq!(err.kind(), InvalidInput, "{err}");
        err.to_string()
    };
    let silent = one_run(table);
    assert!(refusal(&silent, None, "real").contains("echoes no `units` command"));
    assert!(refusal(&echoed("real", table), Some("metal"), "real").contains("echoes `units real`"));
    assert!(refusal(&silent, Some("openmm"), "real").contains("`openmm` is no LAMMPS unit style"));
    assert!(refusal(&silent, Some("real"), "furlongs").contains("`furlongs` is no unit preset"));
    assert!(refusal(&echoed("lj", table), None, "real").contains("reduced lj units"));
    // A stated deck stands in for the missing echo.
    let run = &read_lammps_log(silent.as_bytes(), "default").unwrap().runs[0];
    assert!(run.thermo_block(Some("real"), "real").unwrap().is_some());
}

#[test]
fn a_run_that_printed_no_table_has_no_thermo_block() {
    let text = echoed("real", "");
    let run = &read_lammps_log(text.as_bytes(), "default").unwrap().runs[0];
    assert!(run.thermo.is_none());
    assert!(run.thermo_block(None, "real").unwrap().is_none());
}
