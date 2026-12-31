//! Cycles that occur in at least one minimum cycle basis.

use super::{CycleBasis, Topology};
use std::collections::HashMap;

/// A relevant cycle is isometric. From its least vertex, both arms are
/// shortest paths. They meet at the opposite vertex (even cycle) or at
/// the opposite edge (odd cycle). Walk both arms backwards together so
/// that a shared internal vertex eliminates the pair immediately.
fn arms(
    root: usize,
    predecessors: &[Vec<usize>],
    first: usize,
    second: usize,
    middle: Option<usize>,
    out: &mut Vec<Vec<usize>>,
) {
    let mut pending = vec![(first, second, 0)];
    let mut left = Vec::new();
    let mut right = Vec::new();
    while let Some((a, b, level)) = pending.pop() {
        left.truncate(level);
        right.truncate(level);
        left.push(a);
        right.push(b);
        if predecessors[a] == [root] {
            out.push(
                std::iter::once(root)
                    .chain(left.iter().rev().copied())
                    .chain(middle)
                    .chain(right.iter().copied())
                    .collect(),
            );
            continue;
        }
        for &i in &predecessors[a] {
            for &j in &predecessors[b] {
                if i != j {
                    pending.push((i, j, level + 1));
                }
            }
        }
    }
}

fn candidates(topo: &Topology) -> Vec<Vec<usize>> {
    let mut cycles = Vec::new();
    let adjacency: Vec<_> = (0..topo.n_atoms()).map(|i| topo.neighbors(i)).collect();
    for root in 0..adjacency.len() {
        if adjacency[root].iter().filter(|&&i| i > root).count() < 2 {
            continue;
        }
        let distances = topo.distances(root);
        let predecessors: Vec<Vec<_>> = adjacency
            .iter()
            .enumerate()
            .map(|(i, row)| {
                if i <= root || distances[i] <= 0 {
                    return Vec::new();
                }
                row.iter()
                    .copied()
                    .filter(|&j| j >= root && distances[j] + 1 == distances[i])
                    .collect()
            })
            .collect();
        for (i, parents) in predecessors.iter().enumerate().skip(root + 1) {
            if parents.is_empty() {
                continue;
            }
            for (k, &a) in parents.iter().enumerate() {
                for &b in &parents[k + 1..] {
                    arms(root, &predecessors, a, b, Some(i), &mut cycles);
                }
            }
            for &j in &adjacency[i] {
                if j > i && distances[j] == distances[i] {
                    arms(root, &predecessors, i, j, None, &mut cycles);
                }
            }
        }
    }
    cycles.sort_by_key(Vec::len);
    cycles
}

/// A cycle belongs to a minimum basis iff it cannot be expressed as
/// the symmetric difference of strictly shorter cycles. Reduce each
/// length class before admitting any of its members to the basis.
pub(super) fn relevant(topo: &Topology) -> Vec<Vec<usize>> {
    let rank = topo.n_bonds() + topo.n_components() - topo.n_atoms();
    if rank == 0 {
        return Vec::new();
    }
    let edges: HashMap<_, _> = topo
        .bonds()
        .into_iter()
        .enumerate()
        .flat_map(|(e, [a, b])| [((a, b), e), ((b, a), e)])
        .collect();
    let mut basis = CycleBasis::over_edges(topo.n_bonds());
    let mut result = Vec::new();
    for group in candidates(topo).chunk_by(|a, b| a.len() == b.len()) {
        let mut independent = Vec::new();
        for cycle in group {
            let mut support: Vec<_> = cycle
                .iter()
                .zip(cycle.iter().cycle().skip(1))
                .map(|(&i, &j)| edges[&(i, j)])
                .collect();
            support.sort_unstable();
            let residual = basis.reduce(support);
            if !residual.is_empty() {
                independent.push(residual);
                result.push(cycle.clone());
            }
        }
        for residual in independent {
            basis.admit(residual);
        }
        if basis.vectors.len() == rank {
            break;
        }
    }
    debug_assert_eq!(basis.vectors.len(), rank);
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rings(n: usize, edges: &[[usize; 2]]) -> Vec<usize> {
        let mut graph = Topology::with_atoms(n);
        graph.add_bonds(edges);
        relevant(&graph).iter().map(Vec::len).collect()
    }

    #[test]
    fn mirrored_bridges_contribute_all_alternatives_but_a_chord_excludes_the_perimeter() {
        let theta = [
            [0, 1],
            [1, 2],
            [2, 3],
            [0, 4],
            [4, 5],
            [5, 3],
            [0, 6],
            [6, 7],
            [7, 3],
        ];
        assert_eq!(rings(8, &theta), [6, 6, 6]);
        let fused = [[0, 1], [1, 2], [2, 0], [1, 3], [3, 2]];
        assert_eq!(rings(4, &fused), [3, 3]);
        let cube = [
            [0, 1],
            [1, 2],
            [2, 3],
            [3, 0],
            [4, 5],
            [5, 6],
            [6, 7],
            [7, 4],
            [0, 4],
            [1, 5],
            [2, 6],
            [3, 7],
        ];
        assert_eq!(rings(8, &cube), [4; 6]);
        let k5: Vec<[usize; 2]> = (0..5)
            .flat_map(|i| (i + 1..5).map(move |j| [i, j]))
            .collect();
        assert_eq!(rings(5, &k5), [3; 10]);
    }

    #[test]
    fn odd_and_even_cycles_across_disconnected_components() {
        let edges = [
            [0, 1],
            [1, 2],
            [2, 3],
            [3, 4],
            [4, 0],
            [4, 5],
            [6, 7],
            [7, 8],
            [8, 9],
            [9, 6],
        ];
        assert_eq!(rings(11, &edges), [4, 5]);
        assert!(rings(4, &[[0, 1], [1, 2], [2, 3]]).is_empty());
    }
}
