//! LAMMPS log file parser.

use serde::Serialize;

use crate::io::Source;

mod matcher;
mod thermo;

use matcher::*;
use thermo::{ThermoStyle, parse_thermo};

// ---------------------------------------------------------------------------
// Public types
// ---------------------------------------------------------------------------

/// Header text before the first parsed LAMMPS run block.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct LammpsLogHeader {
    pub lines: Vec<String>,
}

impl LammpsLogHeader {
    /// Header lines joined by newlines.
    pub fn raw_text(&self) -> String {
        self.lines.join("\n")
    }
}

/// ``Per MPI rank memory allocation`` line.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LammpsMemoryUsage {
    pub minimum: f64,
    pub average: f64,
    pub maximum: f64,
    pub units: String,
    pub raw_line: String,
}

/// LAMMPS thermo table with dynamic columns.
///
/// Rows are plain `Vec<f64>` (column-major names in [`Self::columns`]) so the
/// result serializes cleanly to JSON / Python without a structured-array dtype.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LammpsThermo {
    pub columns: Vec<String>,
    pub rows: Vec<Vec<f64>>,
    pub raw_lines: Vec<String>,
}

impl LammpsThermo {
    /// Number of thermo rows.
    pub fn n_rows(&self) -> usize {
        self.rows.len()
    }
}

/// ``Loop time`` summary line.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LammpsLoopTime {
    pub seconds: f64,
    pub procs: i64,
    pub steps: Option<i64>,
    pub atoms: Option<i64>,
    pub raw_line: String,
}

/// The ``Minimization stats:`` block a ``minimize`` prints after its loop time.
///
/// Every number is as LAMMPS printed it, in the run's units.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LammpsMinimization {
    /// Why the minimizer stopped (``energy tolerance``, ``max iterations``, …).
    pub stopping_criterion: String,
    /// Energy at the first, the next-to-last and the last iteration.
    pub energy: [f64; 3],
    /// Two-norm of the global force vector, first and last.
    pub force_two_norm: [f64; 2],
    /// Largest force component on any atom, first and last.
    pub force_max_component: [f64; 2],
    /// Step length of the last line search.
    pub line_search_alpha: f64,
    /// Largest atom displacement of the last line search.
    pub max_atom_move: f64,
    /// Minimizer iterations.
    pub iterations: i64,
    /// Force evaluations.
    pub force_evaluations: i64,
    /// The block as printed, header first.
    pub raw_lines: Vec<String>,
}

/// LAMMPS ``Performance`` summary line.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LammpsPerformance {
    pub ns_per_day: f64,
    pub hours_per_ns: f64,
    pub timesteps_per_second: f64,
    pub atom_steps_per_second: Option<f64>,
    pub atom_steps_units: Option<String>,
    pub raw_line: String,
}

/// ``% CPU use`` summary line.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LammpsCpuUse {
    pub percent: f64,
    #[serde(rename = "MPI_tasks")]
    pub mpi_tasks: i64,
    #[serde(rename = "OMP_threads")]
    pub omp_threads: Option<i64>,
    pub raw_line: String,
}

/// One row from a LAMMPS timing breakdown table.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LammpsTimingRow {
    pub section: String,
    pub min_time: f64,
    pub avg_time: f64,
    pub max_time: f64,
    pub percent_varavg: f64,
    pub percent_total: f64,
    pub raw_line: String,
}

/// ``MPI task timing breakdown`` or thread timing table.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LammpsTimingBreakdown {
    pub title: String,
    pub rows: Vec<LammpsTimingRow>,
    pub raw_lines: Vec<String>,
}

/// LAMMPS load-balance statistic plus optional histogram.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LammpsLoadBalance {
    pub name: String,
    pub average: f64,
    pub maximum: f64,
    pub minimum: f64,
    pub histogram: Vec<i64>,
    pub raw_lines: Vec<String>,
}

/// Neighbor-list statistics emitted after a run.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LammpsNeighborStatistics {
    pub total_neighbors: Option<i64>,
    pub ave_neighs_per_atom: Option<f64>,
    pub ave_special_neighs_per_atom: Option<f64>,
    pub neighbor_list_builds: Option<i64>,
    pub dangerous_builds: Option<i64>,
    pub raw_lines: Vec<String>,
}

/// A warning line from the LAMMPS log.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LammpsWarning {
    pub message: String,
    pub raw_line: String,
    pub line_number: Option<usize>,
    pub run_index: Option<usize>,
}

/// One LAMMPS run output block.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LammpsRun {
    pub index: usize,
    pub setup_log: Vec<String>,
    pub memory: Option<LammpsMemoryUsage>,
    pub thermo: Option<LammpsThermo>,
    pub loop_time: Option<LammpsLoopTime>,
    /// The ``Minimization stats:`` block; `None` for a ``run`` (dynamics).
    pub minimization: Option<LammpsMinimization>,
    pub performance: Option<LammpsPerformance>,
    #[serde(rename = "CPU_use")]
    pub cpu_use: Option<LammpsCpuUse>,
    #[serde(rename = "MPI_task_timing")]
    pub mpi_task_timing: Option<LammpsTimingBreakdown>,
    pub thread_timing: Option<LammpsTimingBreakdown>,
    pub load_balance: Vec<LammpsLoadBalance>,
    pub neighbor_statistics: Option<LammpsNeighborStatistics>,
    pub warnings: Vec<LammpsWarning>,
    pub unparsed_log: Vec<String>,
    pub raw_text: String,
    /// The LAMMPS unit style of the run: the last `units` command the log
    /// echoes before it, `None` when it echoes none (`echo none`, or a log
    /// opened after the command). [`thermo_block`](Self::thermo_block) reads
    /// the table in it.
    pub units: Option<String>,
}

/// Parsed LAMMPS log with one structured entry per run.
///
/// The parser follows the standard LAMMPS run output documented in
/// `Run_output.html`: thermo tables, loop timing, performance summaries,
/// CPU/MPI timing, load-balance statistics, neighbor statistics, and warnings.
/// Unrecognized lines are preserved so callers can still inspect information
/// that does not yet have a structured representation.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LammpsLog {
    pub path: String,
    pub version: Option<String>,
    pub header: LammpsLogHeader,
    pub runs: Vec<LammpsRun>,
    pub total_wall_time: Option<String>,
    pub warnings: Vec<LammpsWarning>,
    pub raw_text: String,
    pub style: String,
}

// ---------------------------------------------------------------------------
// Public entry points
// ---------------------------------------------------------------------------

/// Read a LAMMPS log.
///
/// `style` is the thermo style the runs printed: `"default"` (a column per
/// quantity under a header line, LAMMPS's `one` and `custom`) or `"multi"`
/// (a block of `Name = value` triples per step, read into the same table:
/// `Step`, `CPU`, then the quantities). Warnings and constraint statistics
/// LAMMPS prints between the rows are no rows; the table goes on after them.
///
/// A run without a `Loop time` line (it is still going, or was killed) has
/// the rows LAMMPS wrote whole: a last line without its newline, or a last
/// `multi` block shorter than the run's first (or the only one, which nothing
/// shows to be whole), is left out.
///
/// The result's [`path`](LammpsLog::path) is the file read, and empty for
/// bytes.
///
/// # Errors
///
/// Returns [`std::io::Error`] if the file cannot be read; `InvalidInput`
/// for a style the reader cannot read; `InvalidData` for a log that is not
/// UTF-8 text, or a thermo table that cannot be read without guessing (a
/// `multi` block naming other quantities than the run's first).
pub fn read_lammps_log<'a>(src: impl Into<Source<'a>>, style: &str) -> std::io::Result<LammpsLog> {
    let src = src.into();
    let name = src
        .path()
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_default();
    let thermo_style = ThermoStyle::parse(style)?;
    parse_log(&src.text()?, &name, style, thermo_style)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
}

/// Parse a LAMMPS log's text; `source_name` is recorded as the result's
/// [`path`](LammpsLog::path) and never opened.
fn parse_log(
    text: &str,
    source_name: &str,
    style: &str,
    thermo_style: ThermoStyle,
) -> Result<LammpsLog, String> {
    let lines: Vec<&str> = text.lines().collect();
    let run_ranges = find_run_ranges(&lines);
    let mut header_end = run_ranges.first().map(|(s, _)| *s).unwrap_or(lines.len());
    let total_wall_time = parse_total_wall_time(&lines);
    if total_wall_time.is_some() && run_ranges.is_empty() {
        let wall_idx = total_wall_time_index(&lines);
        if wall_idx >= 0 {
            header_end = header_end.min(wall_idx as usize);
        }
    }

    let version = first_line(text);
    let header = LammpsLogHeader {
        lines: lines[..header_end]
            .iter()
            .map(|s| (*s).to_string())
            .collect(),
    };
    let runs = run_ranges
        .iter()
        .enumerate()
        .map(|(index, &(start, end))| {
            let units = lines[..start]
                .iter()
                .rev()
                .find_map(|line| match_units(line))
                .map(str::to_owned);
            let cut = end == lines.len() && !text.ends_with('\n');
            parse_run(index, &lines[start..end], start, thermo_style, units, cut)
                .map_err(|e| format!("run {index}: {e}"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let warnings = collect_warnings(&lines, 0, None);

    Ok(LammpsLog {
        path: source_name.to_string(),
        version,
        header,
        runs,
        total_wall_time,
        warnings,
        raw_text: text.to_string(),
        style: style.to_string(),
    })
}

/// Whether `text` holds a LAMMPS run: a `Per MPI rank memory allocation
/// (min/avg/max) = …` line, the line [`read_lammps_log`] opens each run
/// at.
///
/// The banner alone is not enough — a log whose run died during setup has
/// no run to read — so this asks for what the reader keys on. Cheap enough to
/// run on a file's first bytes before deciding to read the whole thing.
pub fn is_lammps_log(text: &str) -> bool {
    text.lines().any(|line| match_memory(line.trim()).is_some())
}

// ---------------------------------------------------------------------------
// Parsing
// ---------------------------------------------------------------------------

fn find_run_ranges(lines: &[&str]) -> Vec<(usize, usize)> {
    let starts: Vec<usize> = lines
        .iter()
        .enumerate()
        .filter_map(|(idx, line)| {
            if match_memory(line.trim()).is_some() {
                Some(idx)
            } else {
                None
            }
        })
        .collect();
    // A log written with `log ... append` holds one `Total wall time:` per
    // LAMMPS invocation, not one per file. Clamping every run to the *first*
    // of them put the end before the start for any run belonging to a later
    // invocation, and `lines[start..end]` then panicked. Each run ends at the
    // first wall-time line that follows it.
    let wall_idxs = total_wall_time_indices(lines);
    let mut ranges = Vec::with_capacity(starts.len());
    for (i, &start) in starts.iter().enumerate() {
        let next_start = starts.get(i + 1).copied().unwrap_or(lines.len());
        let wall_index = wall_idxs.partition_point(|&wall| wall <= start);
        let end = match wall_idxs.get(wall_index) {
            Some(&wall) => next_start.min(wall),
            None => next_start,
        };
        ranges.push((start, end.max(start)));
    }
    ranges
}

/// `cut`: the run's last line has no newline, so LAMMPS may still be writing
/// it.
fn parse_run(
    index: usize,
    lines: &[&str],
    line_offset: usize,
    style: ThermoStyle,
    units: Option<String>,
    cut: bool,
) -> Result<LammpsRun, String> {
    let mut consumed = vec![false; lines.len()];

    let memory = parse_memory(lines, &mut consumed);
    let loop_idx = first_index(lines, |line| match_loop_time(line.trim()).is_some());
    // A run that is still going, or was killed, has no loop summary: its
    // table ends with the last whole line.
    let open = loop_idx < 0;
    let thermo_end = if open {
        lines.len() - usize::from(cut)
    } else {
        loop_idx as usize
    };
    let thermo = parse_thermo(&lines[..thermo_end], &mut consumed, style, open)?;
    let loop_time = parse_loop_time(lines, &mut consumed);
    let minimization = parse_minimization(lines, &mut consumed);
    let performance = parse_performance(lines, &mut consumed);
    let cpu_use = parse_cpu_use(lines, &mut consumed);
    let mpi_task_timing = parse_timing_breakdown(lines, &mut consumed, "MPI task timing breakdown");
    let mut thread_timing =
        parse_timing_breakdown(lines, &mut consumed, "Thread timings breakdown");
    if thread_timing.is_none() {
        thread_timing = parse_timing_breakdown(lines, &mut consumed, "Thread timing");
    }

    let load_balance = parse_load_balance(lines, &mut consumed);
    let neighbor_statistics = parse_neighbor_statistics(lines, &mut consumed);
    let warnings = collect_warnings(lines, line_offset, Some(index));
    for (idx, line) in lines.iter().enumerate() {
        if match_warning(line.trim()).is_some() {
            consumed[idx] = true;
        }
    }

    let setup_end = if loop_idx >= 0 { loop_idx as usize } else { 0 };
    let setup_log: Vec<String> = lines[..setup_end]
        .iter()
        .enumerate()
        .filter(|(idx, line)| !consumed[*idx] && !line.trim().is_empty())
        .map(|(_, line)| (*line).to_string())
        .collect();
    let setup_set: std::collections::HashSet<&str> = setup_log.iter().map(String::as_str).collect();
    let unparsed_log: Vec<String> = lines
        .iter()
        .enumerate()
        .filter(|(idx, line)| {
            !consumed[*idx] && !line.trim().is_empty() && !setup_set.contains(*line)
        })
        .map(|(_, line)| (*line).to_string())
        .collect();

    Ok(LammpsRun {
        index,
        setup_log,
        memory,
        thermo,
        loop_time,
        minimization,
        performance,
        cpu_use,
        mpi_task_timing,
        thread_timing,
        load_balance,
        neighbor_statistics,
        warnings,
        unparsed_log,
        raw_text: lines.join("\n"),
        units,
    })
}

fn parse_memory(lines: &[&str], consumed: &mut [bool]) -> Option<LammpsMemoryUsage> {
    for (idx, line) in lines.iter().enumerate() {
        if let Some(mem) = match_memory(line.trim()) {
            consumed[idx] = true;
            return Some(LammpsMemoryUsage {
                minimum: mem.0,
                average: mem.1,
                maximum: mem.2,
                units: mem.3,
                raw_line: (*line).to_string(),
            });
        }
    }
    None
}

fn parse_loop_time(lines: &[&str], consumed: &mut [bool]) -> Option<LammpsLoopTime> {
    for (idx, line) in lines.iter().enumerate() {
        if let Some(lt) = match_loop_time(line.trim()) {
            consumed[idx] = true;
            return Some(LammpsLoopTime {
                seconds: lt.0,
                procs: lt.1,
                steps: lt.2,
                atoms: lt.3,
                raw_line: (*line).to_string(),
            });
        }
    }
    None
}

/// Header of the block [`parse_minimization`] reads.
const MINIMIZATION_HEADER: &str = "Minimization stats:";

/// The ``Minimization stats:`` block: the header, then ``key = values`` lines
/// up to the first blank line; the energies sit on the line after their key.
/// `None` without the block, or when any of its lines is missing or does not
/// read as numbers — those lines then stay in `unparsed_log`.
fn parse_minimization(lines: &[&str], consumed: &mut [bool]) -> Option<LammpsMinimization> {
    let start = lines.iter().position(|l| l.trim() == MINIMIZATION_HEADER)?;
    let end = lines[start + 1..]
        .iter()
        .position(|l| l.trim().is_empty())
        .map_or(lines.len(), |offset| start + 1 + offset);
    let block = &lines[start..end];
    let value = |key: &str| -> Option<&str> {
        block.iter().enumerate().find_map(|(row, line)| {
            let (k, v) = line.trim().split_once('=')?;
            if k.trim() != key {
                return None;
            }
            let v = v.trim();
            // A key printed with nothing after `=` has its values on the next line.
            if v.is_empty() {
                block.get(row + 1).map(|next| next.trim())
            } else {
                Some(v)
            }
        })
    };
    let floats = |key: &str| -> Option<Vec<f64>> {
        value(key)?
            .split_whitespace()
            .map(|t| t.parse::<f64>().ok())
            .collect()
    };
    let ints = |key: &str| -> Option<Vec<i64>> {
        value(key)?
            .split_whitespace()
            .map(|t| t.parse::<i64>().ok())
            .collect()
    };
    let energy: [f64; 3] = floats("Energy initial, next-to-last, final")?
        .try_into()
        .ok()?;
    let force_two_norm: [f64; 2] = floats("Force two-norm initial, final")?.try_into().ok()?;
    let force_max_component: [f64; 2] = floats("Force max component initial, final")?
        .try_into()
        .ok()?;
    let [line_search_alpha, max_atom_move]: [f64; 2] =
        floats("Final line search alpha, max atom move")?
            .try_into()
            .ok()?;
    let [iterations, force_evaluations]: [i64; 2] =
        ints("Iterations, force evaluations")?.try_into().ok()?;
    let stopping_criterion = value("Stopping criterion")?.to_string();
    consumed[start..end].iter_mut().for_each(|c| *c = true);
    Some(LammpsMinimization {
        stopping_criterion,
        energy,
        force_two_norm,
        force_max_component,
        line_search_alpha,
        max_atom_move,
        iterations,
        force_evaluations,
        raw_lines: block.iter().map(|l| (*l).to_string()).collect(),
    })
}

fn parse_performance(lines: &[&str], consumed: &mut [bool]) -> Option<LammpsPerformance> {
    for (idx, line) in lines.iter().enumerate() {
        if let Some(perf) = match_performance(line.trim()) {
            consumed[idx] = true;
            return Some(LammpsPerformance {
                ns_per_day: perf.0,
                hours_per_ns: perf.1,
                timesteps_per_second: perf.2,
                atom_steps_per_second: perf.3,
                atom_steps_units: perf.4,
                raw_line: (*line).to_string(),
            });
        }
    }
    None
}

fn parse_cpu_use(lines: &[&str], consumed: &mut [bool]) -> Option<LammpsCpuUse> {
    for (idx, line) in lines.iter().enumerate() {
        if let Some(cpu) = match_cpu_use(line.trim()) {
            consumed[idx] = true;
            return Some(LammpsCpuUse {
                percent: cpu.0,
                mpi_tasks: cpu.1,
                omp_threads: cpu.2,
                raw_line: (*line).to_string(),
            });
        }
    }
    None
}

fn parse_timing_breakdown(
    lines: &[&str],
    consumed: &mut [bool],
    title_prefix: &str,
) -> Option<LammpsTimingBreakdown> {
    let start = first_index(lines, |line| line.trim().starts_with(title_prefix));
    if start < 0 {
        return None;
    }
    let start = start as usize;

    let mut raw_indices = vec![start];
    let mut rows = Vec::new();
    for (idx, line) in lines.iter().enumerate().skip(start + 1) {
        let stripped = line.trim();
        if stripped.is_empty() {
            break;
        }
        if let Some(row) = parse_timing_row(line) {
            rows.push(row);
            raw_indices.push(idx);
            continue;
        }
        if line.contains('|')
            || stripped.chars().all(|c| c == '-')
            || stripped.starts_with("Section")
        {
            raw_indices.push(idx);
            continue;
        }
        if !rows.is_empty() {
            break;
        }
    }

    if rows.is_empty() {
        return None;
    }
    for &idx in &raw_indices {
        consumed[idx] = true;
    }
    let title = lines[start].trim().trim_end_matches(':').to_string();
    Some(LammpsTimingBreakdown {
        title,
        rows,
        raw_lines: raw_indices.iter().map(|&i| lines[i].to_string()).collect(),
    })
}

fn parse_timing_row(line: &str) -> Option<LammpsTimingRow> {
    if !line.contains('|') {
        return None;
    }
    let parts: Vec<&str> = line.split('|').map(str::trim).collect();
    if parts.len() != 6 || !parts[1..].iter().all(|p| is_float(p)) {
        return None;
    }
    Some(LammpsTimingRow {
        section: parts[0].to_string(),
        min_time: parts[1].parse().ok()?,
        avg_time: parts[2].parse().ok()?,
        max_time: parts[3].parse().ok()?,
        percent_varavg: parts[4].parse().ok()?,
        percent_total: parts[5].parse().ok()?,
        raw_line: line.to_string(),
    })
}

fn parse_load_balance(lines: &[&str], consumed: &mut [bool]) -> Vec<LammpsLoadBalance> {
    let mut entries = Vec::new();
    let mut idx = 0;
    while idx < lines.len() {
        let Some((name, average, maximum, minimum)) = match_load_balance(lines[idx].trim()) else {
            idx += 1;
            continue;
        };

        let mut raw_indices = vec![idx];
        let mut histogram = Vec::new();
        let next_idx = idx + 1;
        if next_idx < lines.len() && lines[next_idx].trim().starts_with("Histogram:") {
            histogram = lines[next_idx]
                .split_whitespace()
                .skip(1)
                .filter_map(|v| v.parse::<i64>().ok())
                .collect();
            raw_indices.push(next_idx);
        }
        for &i in &raw_indices {
            consumed[i] = true;
        }
        entries.push(LammpsLoadBalance {
            name,
            average,
            maximum,
            minimum,
            histogram,
            raw_lines: raw_indices.iter().map(|&i| lines[i].to_string()).collect(),
        });
        idx = raw_indices[raw_indices.len() - 1] + 1;
    }
    entries
}

fn parse_neighbor_statistics(
    lines: &[&str],
    consumed: &mut [bool],
) -> Option<LammpsNeighborStatistics> {
    let mut total_neighbors = None;
    let mut ave_neighs_per_atom = None;
    let mut ave_special_neighs_per_atom = None;
    let mut neighbor_list_builds = None;
    let mut dangerous_builds = None;
    let mut raw_indices = Vec::new();

    for (idx, line) in lines.iter().enumerate() {
        if !line.contains('=') {
            continue;
        }
        let mut parts = line.splitn(2, '=');
        let key = parts.next()?.trim();
        let raw_value = parts.next()?.trim();
        match key {
            "Total # of neighbors" => {
                total_neighbors = parse_int_from_float_str(raw_value);
                raw_indices.push(idx);
            }
            "Ave neighs/atom" => {
                ave_neighs_per_atom = raw_value.parse().ok();
                raw_indices.push(idx);
            }
            "Ave special neighs/atom" => {
                ave_special_neighs_per_atom = raw_value.parse().ok();
                raw_indices.push(idx);
            }
            "Neighbor list builds" => {
                neighbor_list_builds = parse_int_from_float_str(raw_value);
                raw_indices.push(idx);
            }
            "Dangerous builds" => {
                dangerous_builds = parse_int_from_float_str(raw_value);
                raw_indices.push(idx);
            }
            _ => {}
        }
    }

    if raw_indices.is_empty() {
        return None;
    }
    for &idx in &raw_indices {
        consumed[idx] = true;
    }
    Some(LammpsNeighborStatistics {
        total_neighbors,
        ave_neighs_per_atom,
        ave_special_neighs_per_atom,
        neighbor_list_builds,
        dangerous_builds,
        raw_lines: raw_indices.iter().map(|&i| lines[i].to_string()).collect(),
    })
}

fn collect_warnings(
    lines: &[&str],
    line_offset: usize,
    run_index: Option<usize>,
) -> Vec<LammpsWarning> {
    let mut warnings = Vec::new();
    for (idx, line) in lines.iter().enumerate() {
        if let Some(message) = match_warning(line.trim()) {
            warnings.push(LammpsWarning {
                message,
                raw_line: (*line).to_string(),
                line_number: Some(line_offset + idx + 1),
                run_index,
            });
        }
    }
    warnings
}

fn parse_total_wall_time(lines: &[&str]) -> Option<String> {
    let idx = total_wall_time_index(lines);
    if idx < 0 {
        return None;
    }
    let line = lines[idx as usize];
    if let Some((_, rest)) = line.split_once(':') {
        Some(rest.trim().to_string())
    } else {
        Some(line.to_string())
    }
}

fn total_wall_time_index(lines: &[&str]) -> i64 {
    first_index(lines, |line| line.trim().starts_with("Total wall time:"))
}

/// Every `Total wall time:` line, ascending — one per LAMMPS invocation, so an
/// appended restart log has more than one.
fn total_wall_time_indices(lines: &[&str]) -> Vec<usize> {
    lines
        .iter()
        .enumerate()
        .filter(|(_, line)| line.trim().starts_with("Total wall time:"))
        .map(|(idx, _)| idx)
        .collect()
}

#[cfg(test)]
mod tests;
