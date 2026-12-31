//! DSSP (Kabsch & Sander, Biopolymers 1983), as Mol\* computes it with its
//! old definition and ordering.

use super::{Backbone, SecondaryStructure, dist, segments};
use crate::op::F;

/// Electrostatic factor of the H-bond energy, kcal/mol·Å.
const Q: F = -27.888;
/// An H-bond needs an energy below this (kcal/mol).
const HBOND_CUTOFF: F = -0.5;
/// Energies are clamped to at least this (kcal/mol).
const HBOND_MIN: F = -9.9;
/// Residues whose CAs are farther apart than this (Å) are not H-bonded.
const CA_MAX_DIST: F = 9.0;

const H: u32 = 0x1;
const B: u32 = 0x2;
const E: u32 = 0x4;
const G: u32 = 0x8;
const I: u32 = 0x10;
const T: u32 = 0x40;
/// Start / body of a 3-, 4- and 5-turn.
const TURN_START: [u32; 3] = [0x400, 0x800, 0x1000];
const TURN_BODY: [u32; 3] = [0x80, 0x100, 0x200];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Parallel,
    Anti,
}

#[derive(Debug, Clone, Copy)]
struct Bridge {
    p1: usize,
    p2: usize,
    kind: Kind,
}

#[derive(Debug, Clone, Copy)]
struct Ladder {
    next: Option<usize>,
    first_start: usize,
    first_end: usize,
    second_start: usize,
    second_end: usize,
    kind: Kind,
}

/// DSSP secondary structure per residue, or `None` when the backbone is too
/// incomplete: fewer than five residues, or fewer than half with all of N,
/// CA, C and O. `chain[k]` labels residue `k`'s chain; a segment shorter
/// than four residues is coil.
///
/// The amide H is placed 1 Å from N opposite the previous residue's
/// carbonyl (C → O). A segment's labels take the priority
/// H > E > B > G > I > T.
///
/// # Panics
///
/// When `chain` and `residues` differ in length.
pub fn dssp(residues: &[Backbone], chain: &[usize]) -> Option<Vec<SecondaryStructure>> {
    assert_eq!(residues.len(), chain.len(), "one chain label per residue");
    let complete = residues
        .iter()
        .filter(|r| r.n.is_some() && r.ca.is_some() && r.c.is_some() && r.o.is_some())
        .count();
    if residues.len() < 5 || 2 * complete < residues.len() {
        return None;
    }
    let mut out = vec![SecondaryStructure::Coil; residues.len()];
    for (start, end) in segments(chain) {
        if end - start < 4 {
            continue;
        }
        let segment = &residues[start..end];
        let labels = labels_from_hbonds(&hbonds(segment));
        out[start..end].copy_from_slice(&labels);
    }
    Some(out)
}

/// Directed backbone H-bonds of one segment: `adj[i]` lists every `j` whose
/// NH donates to the CO of `i`.
pub(super) fn hbonds(residues: &[Backbone]) -> Vec<Vec<usize>> {
    let n = residues.len();
    let mut adj = vec![Vec::new(); n];
    for (i, acceptor) in residues.iter().enumerate() {
        let (Some(o), Some(c), Some(ca)) = (acceptor.o, acceptor.c, acceptor.ca) else {
            continue;
        };
        for j in 1..n {
            if j.abs_diff(i) <= 1 {
                continue;
            }
            let (donor, previous) = (residues[j], residues[j - 1]);
            let (Some(ca_j), Some(nj)) = (donor.ca, donor.n) else {
                continue;
            };
            if dist(ca, ca_j) > CA_MAX_DIST {
                continue;
            }
            let (Some(o_prev), Some(c_prev)) = (previous.o, previous.c) else {
                continue;
            };
            let co: [F; 3] = std::array::from_fn(|k| c_prev[k] - o_prev[k]);
            let len = dist(c_prev, o_prev);
            let len = if len == 0.0 { 1.0 } else { len };
            let h: [F; 3] = std::array::from_fn(|k| nj[k] + co[k] / len);
            let energy = (Q / dist(o, h) - Q / dist(c, h) + Q / dist(c, nj) - Q / dist(o, nj))
                .max(HBOND_MIN);
            if energy <= HBOND_CUTOFF {
                adj[i].push(j);
            }
        }
    }
    adj
}

/// Labels of one segment from its H-bonds (see [`hbonds`]).
pub(super) fn labels_from_hbonds(adj: &[Vec<usize>]) -> Vec<SecondaryStructure> {
    let len = adj.len();
    let bonded = |from: usize, to: usize| from < len && to < len && adj[from].contains(&to);
    let mut flags = vec![0_u32; len];

    // n-turns.
    for t in 0..3 {
        let n = t + 3;
        for i in 0..len.saturating_sub(n) {
            if !bonded(i, i + n) {
                continue;
            }
            flags[i] |= TURN_START[t] | TURN_BODY[t];
            for k in 1..n {
                flags[i + k] |= TURN_BODY[t] | T;
            }
        }
    }

    // Helices: 4 first, then 3 and 5, which yield to those already placed.
    let helix = [G, H, I];
    for n in [4, 3, 5] {
        let (start, body) = (TURN_START[n - 3], TURN_BODY[n - 3]);
        for i in 1..len.saturating_sub(n) {
            let (here, next) = (flags[i], flags[i + 1]);
            if n == 3 && (here | next) & H != 0 {
                continue;
            }
            if n == 5 && (here | next) & (H | G) != 0 {
                continue;
            }
            let turn = |f: u32| f & start != 0 && f & body != 0;
            if turn(here) && turn(flags[i - 1]) {
                for k in 0..n {
                    flags[i + k] |= helix[n - 3];
                }
            }
        }
    }

    let mut bridges = Vec::new();
    let mut bridge = |flags: &mut [u32], i: usize, j: usize, kind: Kind| {
        flags[i] |= B;
        flags[j] |= B;
        bridges.push(Bridge {
            p1: i.min(j),
            p2: i.max(j),
            kind,
        });
    };
    for (k, partners) in adj.iter().enumerate() {
        for &l in partners {
            if k > l {
                continue;
            }
            // Parallel: Hbond(i − 1, j) and Hbond(j, i + 1), i = k + 1, j = l.
            let (i, j) = (k + 1, l);
            if i != j && bonded(j, i + 1) {
                bridge(&mut flags, i, j, Kind::Parallel);
            }
            // Parallel: Hbond(j − 1, i) and Hbond(i, j + 1), i = k, j = l − 1.
            if let Some(j) = l.checked_sub(1) {
                let i = k;
                if i != j && j >= 1 && bonded(j - 1, i) && bonded(i, j + 1) {
                    bridge(&mut flags, i, j, Kind::Parallel);
                }
            }
            // Antiparallel: Hbond(i, j) and Hbond(j, i), i = k, j = l.
            if k != l && bonded(l, k) {
                bridge(&mut flags, k, l, Kind::Anti);
            }
            // Antiparallel: Hbond(i − 1, j + 1) and Hbond(j − 1, i + 1),
            // i = k + 1, j = l − 1.
            if let Some(j) = l.checked_sub(1) {
                let i = k + 1;
                if i != j && j >= 1 && bonded(j - 1, i + 1) {
                    bridge(&mut flags, i, j, Kind::Anti);
                }
            }
        }
    }
    bridges.sort_by_key(|b| b.p1);

    let ladders = ladders(&bridges);
    assign_sheets(&mut flags, &ladders);

    flags
        .iter()
        .map(|&f| {
            if f & H != 0 {
                SecondaryStructure::Helix
            } else if f & E != 0 {
                SecondaryStructure::Strand
            } else if f & B != 0 {
                SecondaryStructure::Bridge
            } else if f & G != 0 {
                SecondaryStructure::Helix310
            } else if f & I != 0 {
                SecondaryStructure::HelixPi
            } else if f & T != 0 {
                SecondaryStructure::Turn
            } else {
                SecondaryStructure::Coil
            }
        })
        .collect()
}

/// Bridges (sorted by `p1`) joined into ladders, and ladders linked across
/// bulges.
fn ladders(bridges: &[Bridge]) -> Vec<Ladder> {
    let mut ladders: Vec<Ladder> = Vec::new();
    for b in bridges {
        let mut found = false;
        for ladder in &mut ladders {
            if b.kind != ladder.kind || b.p1 != ladder.first_end + 1 {
                continue;
            }
            if b.kind == Kind::Parallel && b.p2 == ladder.second_end + 1 {
                found = true;
                ladder.first_end += 1;
                ladder.second_end += 1;
            } else if b.kind == Kind::Anti && b.p2 + 1 == ladder.second_start {
                found = true;
                ladder.first_end += 1;
                ladder.second_start -= 1;
            }
        }
        if !found {
            ladders.push(Ladder {
                next: None,
                first_start: b.p1,
                first_end: b.p1,
                second_start: b.p2,
                second_end: b.p2,
                kind: b.kind,
            });
        }
    }

    for a in 0..ladders.len() {
        for b in a..ladders.len() {
            let (l1, l2) = (ladders[a], ladders[b]);
            if l1.kind != l2.kind || l2.next.is_some() {
                continue;
            }
            let gap1 = l2.first_start as i64 - l1.first_end as i64;
            if gap1 >= 6 || l1.first_start >= l2.first_start {
                continue;
            }
            let gap2 = match l1.kind {
                Kind::Parallel => l2.second_start as i64 - l1.second_end as i64,
                Kind::Anti => l1.second_start as i64 - l2.second_end as i64,
            };
            if gap2 > 0 && ((gap2 < 6 && gap1 < 3) || gap2 < 3) {
                ladders[a].next = Some(b);
            }
        }
    }
    ladders
}

fn assign_sheets(flags: &mut [u32], ladders: &[Ladder]) {
    let len = flags.len() as i64;
    let helical = |f: u32| f & (G | H | I) != 0;
    let mark = |flags: &mut [u32], at: i64, flag: u32| {
        if (0..len).contains(&at) {
            flags[at as usize] |= flag;
        }
    };
    for ladder in ladders {
        for l in ladder.first_start..=ladder.first_end {
            let l2 = ladder.second_start as i64 - (ladder.first_start as i64 - l as i64);
            if ladder.first_start != ladder.first_end {
                flags[l] |= E;
                mark(flags, l2, E);
            } else {
                if !helical(flags[l]) && flags[l] & E != 0 {
                    flags[l] |= B;
                }
                if (0..len).contains(&l2) {
                    let f = flags[l2 as usize];
                    if !helical(f) && f & E != 0 {
                        flags[l2 as usize] |= B;
                    }
                }
            }
        }
        let Some(next) = ladder.next else {
            continue;
        };
        let con = ladders[next];
        for f in &mut flags[ladder.first_start..=con.first_end] {
            *f |= E;
        }
        let (from, to) = match ladder.kind {
            Kind::Parallel => (ladder.second_start, con.second_end),
            Kind::Anti => (con.second_end, ladder.second_start),
        };
        for l in from..=to {
            mark(flags, l as i64, E);
        }
    }
}
