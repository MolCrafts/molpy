//! A bond graph keyed by stable atom and bond ids.

use std::collections::HashMap;

use crate::op::Idx;

/// Atoms and bonds by id: adding or removing one renumbers nothing.
///
/// [`Topology`](crate::core::Topology) indexes atoms densely and renumbers
/// on removal, which suits a finished molecule; an editor that keeps ids
/// stable while atoms come and go needs this sparse graph instead. A bond's
/// atoms are created on demand; removing an atom removes its bonds.
/// Incident bonds are listed in the order they were added.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct IdGraph {
    incident: HashMap<Idx, Vec<Idx>>,
    ends: HashMap<Idx, [Idx; 2]>,
}

impl IdGraph {
    /// An empty graph.
    pub fn new() -> Self {
        Self::default()
    }

    /// Add atom `id` (no-op when present).
    pub fn add_atom(&mut self, id: Idx) {
        self.incident.entry(id).or_default();
    }

    /// Add bond `id` between atoms `a` and `b`, creating them when absent. A
    /// bond already holding `id` is replaced.
    pub fn add_bond(&mut self, id: Idx, a: Idx, b: Idx) {
        self.remove_bond(id);
        self.ends.insert(id, [a, b]);
        self.incident.entry(a).or_default().push(id);
        if b != a {
            self.incident.entry(b).or_default().push(id);
        }
    }

    /// Remove atom `id` and its bonds; returns the bonds removed.
    pub fn remove_atom(&mut self, id: Idx) -> Vec<Idx> {
        let bonds = self.incident.get(&id).cloned().unwrap_or_default();
        for &bond in &bonds {
            self.remove_bond(bond);
        }
        self.incident.remove(&id);
        bonds
    }

    /// Remove bond `id` (no-op when absent).
    pub fn remove_bond(&mut self, id: Idx) {
        let Some(ends) = self.ends.remove(&id) else {
            return;
        };
        for atom in ends {
            if let Some(list) = self.incident.get_mut(&atom) {
                list.retain(|&b| b != id);
            }
        }
    }

    /// Whether atom `id` is in the graph.
    pub fn contains_atom(&self, id: Idx) -> bool {
        self.incident.contains_key(&id)
    }

    /// The atoms bonded to atom `id`, one per bond.
    pub fn neighbors(&self, id: Idx) -> Vec<Idx> {
        self.incident(id)
            .iter()
            .filter_map(|bond| self.ends.get(bond))
            .map(|&[a, b]| if a == id { b } else { a })
            .collect()
    }

    /// The bonds of atom `id`, in the order they were added.
    pub fn incident(&self, id: Idx) -> &[Idx] {
        self.incident.get(&id).map_or(&[], Vec::as_slice)
    }

    /// The atoms of bond `id`.
    pub fn endpoints(&self, id: Idx) -> Option<[Idx; 2]> {
        self.ends.get(&id).copied()
    }

    /// Number of bonds of atom `id`.
    pub fn degree(&self, id: Idx) -> usize {
        self.incident(id).len()
    }

    /// Number of atoms.
    pub fn n_atoms(&self) -> usize {
        self.incident.len()
    }

    /// Number of bonds.
    pub fn n_bonds(&self) -> usize {
        self.ends.len()
    }

    /// Remove every atom and bond.
    pub fn clear(&mut self) {
        self.incident.clear();
        self.ends.clear();
    }
}
