//! The line matchers and small parsers of the LAMMPS log reader (no regex
//! dependency).

// ---------------------------------------------------------------------------
// Line matchers (no regex dependency)
// ---------------------------------------------------------------------------

/// Memory: `Per MPI rank memory allocation (min/avg/max) = A | B | C units`
pub(super) fn match_memory(line: &str) -> Option<(f64, f64, f64, String)> {
    const PREFIX: &str = "Per MPI rank memory allocation (min/avg/max) = ";
    let rest = line.strip_prefix(PREFIX)?;
    let mut parts = rest.split('|');
    let minimum = parts.next()?.trim().parse().ok()?;
    let average = parts.next()?.trim().parse().ok()?;
    let tail = parts.next()?.trim();
    let mut tokens = tail.split_whitespace();
    let maximum = tokens.next()?.parse().ok()?;
    let units = tokens.next()?.to_string();
    if parts.next().is_some() {
        return None;
    }
    Some((minimum, average, maximum, units))
}

/// Loop: `Loop time of S on P procs` optional ` for N steps with A atoms`
pub(super) fn match_loop_time(line: &str) -> Option<(f64, i64, Option<i64>, Option<i64>)> {
    const PREFIX: &str = "Loop time of ";
    let rest = line.strip_prefix(PREFIX)?;
    let (seconds_s, rest) = rest.split_once(" on ")?;
    let seconds = seconds_s.trim().parse().ok()?;
    let (procs_s, rest) = rest.split_once(" procs")?;
    let procs = procs_s.trim().parse().ok()?;
    let rest = rest.trim();
    if rest.is_empty() {
        return Some((seconds, procs, None, None));
    }
    // " for N steps with A atoms"
    let rest = rest.strip_prefix("for ")?.trim();
    let (steps_s, rest) = rest.split_once(" steps with ")?;
    let steps = steps_s.trim().parse().ok()?;
    let atoms_s = rest.strip_suffix(" atoms")?.trim();
    let atoms = atoms_s.parse().ok()?;
    Some((seconds, procs, Some(steps), Some(atoms)))
}

/// Performance: `Performance: A ns/day, B hours/ns, C timesteps/s` optional `, D units`
pub(super) type PerformanceMatch = (f64, f64, f64, Option<f64>, Option<String>);
pub(super) fn match_performance(line: &str) -> Option<PerformanceMatch> {
    const PREFIX: &str = "Performance:";
    let rest = line.strip_prefix(PREFIX)?.trim();
    let (ns_s, rest) = rest.split_once(" ns/day,")?;
    let ns_per_day = ns_s.trim().parse().ok()?;
    let (hours_s, rest) = rest.split_once(" hours/ns,")?;
    let hours_per_ns = hours_s.trim().parse().ok()?;
    let rest = rest.trim();
    // either "C timesteps/s" or "C timesteps/s, D units"
    let (tps_s, atom_part) = if let Some((a, b)) = rest.split_once(" timesteps/s,") {
        (a, Some(b.trim()))
    } else {
        let a = rest.strip_suffix(" timesteps/s")?;
        (a, None)
    };
    let timesteps_per_second = tps_s.trim().parse().ok()?;
    let (atom_steps, atom_units) = match atom_part {
        Some(tail) => {
            let mut tokens = tail.split_whitespace();
            let val = tokens.next()?.parse().ok()?;
            let units = tokens.next()?.to_string();
            (Some(val), Some(units))
        }
        None => (None, None),
    };
    Some((
        ns_per_day,
        hours_per_ns,
        timesteps_per_second,
        atom_steps,
        atom_units,
    ))
}

/// CPU: `P% CPU use with N MPI tasks` optional ` x T OpenMP threads`
pub(super) fn match_cpu_use(line: &str) -> Option<(f64, i64, Option<i64>)> {
    let (percent_s, rest) = line.split_once("% CPU use with ")?;
    let percent = percent_s.trim().parse().ok()?;
    let (tasks_s, rest) = rest.split_once(" MPI tasks")?;
    let mpi_tasks = tasks_s.trim().parse().ok()?;
    let rest = rest.trim();
    if rest.is_empty() {
        return Some((percent, mpi_tasks, None));
    }
    let rest = rest.strip_prefix('x')?.trim();
    let threads_s = rest.strip_suffix(" OpenMP threads")?.trim();
    let omp = threads_s.parse().ok()?;
    Some((percent, mpi_tasks, Some(omp)))
}

/// Load balance: `Name: A ave B max C min`
pub(super) fn match_load_balance(line: &str) -> Option<(String, f64, f64, f64)> {
    let (name, rest) = line.split_once(':')?;
    let name = name.trim();
    if !matches!(name, "Nlocal" | "Nghost" | "Neighs") {
        return None;
    }
    let rest = rest.trim();
    let (ave_s, rest) = rest.split_once(" ave ")?;
    let average = ave_s.trim().parse().ok()?;
    let (max_s, rest) = rest.split_once(" max ")?;
    let maximum = max_s.trim().parse().ok()?;
    let min_s = rest.strip_suffix(" min")?.trim();
    let minimum = min_s.parse().ok()?;
    Some((name.to_string(), average, maximum, minimum))
}

/// An echoed `units real` command (a trailing `# comment` allowed) as its
/// style.
pub(super) fn match_units(line: &str) -> Option<&str> {
    let code = line.split('#').next().unwrap_or("");
    match code.split_whitespace().collect::<Vec<_>>().as_slice() {
        ["units", style] => Some(style),
        _ => None,
    }
}

pub(super) fn match_warning(line: &str) -> Option<String> {
    line.strip_prefix("WARNING:")
        .map(|m| m.trim_start().to_string())
}

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

pub(super) fn first_index(lines: &[&str], predicate: impl Fn(&str) -> bool) -> i64 {
    for (idx, line) in lines.iter().enumerate() {
        if predicate(line) {
            return idx as i64;
        }
    }
    -1
}

pub(super) fn first_line(text: &str) -> Option<String> {
    text.lines().next().map(str::to_string)
}

pub(super) fn is_float(value: &str) -> bool {
    value.parse::<f64>().is_ok()
}

pub(super) fn parse_int_from_float_str(value: &str) -> Option<i64> {
    // Python does converter(float(raw_value)) for int fields.
    value.parse::<f64>().ok().map(|v| v as i64)
}
