use crate::compute::{Compute, ComputeError};
use crate::core::Topology;
use crate::op::F;
use ndarray::ArrayView1;
use std::collections::HashMap;

/// Determine the root and placement order of a single bonded molecule.
#[derive(Clone, Copy, Debug, Default)]
pub struct BatOrder;

/// Topology in molecular index order. All indices are zero-based input rows.
pub struct BatOrderInput<'a> {
    /// Distinct undirected bonds.
    pub bonds: &'a [[usize; 2]],
    /// One finite mass per atom. Higher row wins a root mass tie.
    pub masses: ArrayView1<'a, F>,
    /// Terminal atom to anchor, defaulting to the heaviest terminal.
    pub initial_atom: Option<usize>,
}

/// Immutable order shared by forward and inverse BAT transforms.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct BatOrderResult {
    root: [usize; 3],
    placements: Vec<[usize; 4]>,
    primary: Vec<usize>,
}

impl BatOrderResult {
    /// Anchor, its neighbor and the third root atom.
    pub fn root(&self) -> [usize; 3] {
        self.root
    }
    /// Each new atom followed by its bond, angle and torsion references.
    pub fn placements(&self) -> &[[usize; 4]] {
        &self.placements
    }
    /// First placement sharing each unordered central bond.
    pub fn primary(&self) -> &[usize] {
        &self.primary
    }
}

impl Compute for BatOrder {
    type Input<'a> = BatOrderInput<'a>;
    type Output = BatOrderResult;

    fn compute(&self, input: BatOrderInput<'_>) -> Result<Self::Output, ComputeError> {
        let BatOrderInput {
            bonds,
            masses,
            initial_atom,
        } = input;
        let n = masses.len();
        if n < 3 {
            return Err(ComputeError::BadShape {
                expected: "at least three atoms".into(),
                got: n.to_string(),
            });
        }
        crate::compute::time_series::guards::require_finite(masses, "masses")?;
        for &[i, j] in bonds {
            if i >= n || j >= n || i == j {
                return Err(ComputeError::OutOfRange {
                    field: "bond",
                    value: format!("{i}, {j}"),
                });
            }
        }
        let mut graph = Topology::with_atoms(n);
        graph.add_bonds(bonds);
        if graph.n_bonds() != bonds.len() || graph.n_components() != 1 {
            return Err(ComputeError::BadShape {
                expected: "one connected molecule with unique bonds".into(),
                got: format!(
                    "{} components, {} distinct bonds of {}",
                    graph.n_components(),
                    graph.n_bonds(),
                    bonds.len()
                ),
            });
        }
        let rank =
            |&i: &usize, &j: &usize| masses[i].partial_cmp(&masses[j]).unwrap().then(i.cmp(&j));
        let adj: Vec<_> = (0..n)
            .map(|i| {
                let mut neighbors = graph.neighbors(i);
                neighbors.sort_unstable_by(rank);
                neighbors
            })
            .collect();
        let first = (0..n)
            .filter(|&i| adj[i].len() == 1 && initial_atom.is_none_or(|a| a == i))
            .max_by(rank)
            .ok_or_else(|| ComputeError::BadShape {
                expected: "terminal initial atom".into(),
                got: format!("{initial_atom:?}"),
            })?;
        let second = adj[first][0];
        let &third = adj[second]
            .iter()
            .rev()
            .find(|&&i| i != first && (n == 3 || adj[i].len() > 1))
            .ok_or_else(|| ComputeError::BadShape {
                expected: "nonterminal third root".into(),
                got: format!("only terminals around atom {second}"),
            })?;
        let root = [first, second, third];
        let mut selected = root.to_vec();
        let mut seen = vec![false; n];
        for i in root {
            seen[i] = true;
        }
        let mut placements = Vec::with_capacity(n - 3);
        let mut primary = Vec::with_capacity(n - 3);
        let mut central = HashMap::new();
        // As in _find_torsions, a pass visits newly selected atoms immediately.
        while selected.len() < n {
            let before = selected.len();
            let mut cursor = 0;
            while cursor < selected.len() {
                let b = selected[cursor];
                cursor += 1;
                for &a in &adj[b] {
                    if seen[a] {
                        continue;
                    }
                    // Commit to the first eligible c even if it has no fourth atom.
                    let Some(&c) = adj[b].iter().find(|&&i| seen[i] && adj[i].len() > 1) else {
                        continue;
                    };
                    let Some(&d) = adj[c].iter().find(|&&i| seen[i] && i != b) else {
                        continue;
                    };
                    primary.push(
                        *central
                            .entry((b.min(c), b.max(c)))
                            .or_insert(placements.len()),
                    );
                    placements.push([a, b, c, d]);
                    selected.push(a);
                    seen[a] = true;
                }
            }
            if before == selected.len() {
                return Err(ComputeError::BadShape {
                    expected: "complete BAT placement order".into(),
                    got: format!("{before} of {n} atoms"),
                });
            }
        }
        Ok(BatOrderResult {
            root,
            placements,
            primary,
        })
    }
}

crate::compute::spec::compute_spec! {
    BatOrder as "BatOrder";
    params |_s| {}
    inputs { bonds: IndexPairs; masses: Scalars; initial_atom: Index, optional; }
}
