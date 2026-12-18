//! Exact molecular correspondences in atom-table order.

use super::valence::{atomic_number, n_implicit_hydrogens};
use crate::core::graph_hash::feasible;
use crate::core::stereo::{
    TetrahedralSite, permuted_label, priority_substituent, tetrahedral_reference,
};
use crate::core::{Atomistic, MolRsError, NeighborKinds, NodeId, keys};
use std::collections::HashMap;

#[derive(Debug, PartialEq, Eq, Hash)]
struct AtomLabel {
    element: u8,
    isotope: i32,
    charge: i32,
    implicit_h: Option<u32>,
    aromatic: bool,
    degree: usize,
    colour: usize,
}

pub(super) struct Molecule {
    labels: Vec<AtomLabel>,
    edges: Vec<HashMap<usize, u32>>,
    tetra: HashMap<usize, (bool, [usize; 4])>,
    alkene: HashMap<(usize, usize), (bool, usize, usize)>,
}

impl Molecule {
    pub(super) fn new(mol: &Atomistic, stereo: bool) -> Option<Self> {
        let table = mol.atom_table();
        let mut labels = Vec::new();
        let mut tetra = HashMap::new();
        let mut edges = vec![HashMap::new(); mol.n_atoms()];
        let mut alkene = HashMap::new();
        let colours = super::symmetry_classes::colours(mol, true);
        let row = |id| table.row(id).expect("a live atom");
        for (i, (id, a)) in mol.atoms().enumerate() {
            labels.push(AtomLabel {
                element: atomic_number(&a),
                isotope: a.get_int(keys::ISOTOPE).unwrap_or(0),
                charge: a.formal_charge(),
                implicit_h: n_implicit_hydrogens(mol, id),
                aromatic: a.get(keys::IS_AROMATIC) == Some(&crate::core::PropValue::Bool(true)),
                degree: mol.neighbors(id, NeighborKinds::BONDS).count(),
                colour: colours[i],
            });
            if stereo && let Some(s @ ("CW" | "CCW")) = a.get_str(keys::STEREO) {
                let order = tetrahedral_reference(mol, id)?.map(|site| match site {
                    TetrahedralSite::Atom(x) => row(x),
                    // The atom labels already distinguish the hydrogen count.
                    TetrahedralSite::Hydrogen | TetrahedralSite::LonePair => usize::MAX,
                });
                tetra.insert(i, (s == "CW", order));
            }
        }
        let priority = |end: NodeId, partner: NodeId| {
            let subs: Vec<_> = mol
                .neighbors(end, NeighborKinds::BONDS)
                .map(|(id, _)| id)
                .filter(|&id| id != partner)
                .collect();
            priority_substituent(mol, &subs).map(row)
        };
        for (id, bond) in mol.bonds() {
            let (u, v) = (bond.nodes[0], bond.nodes[1]);
            let (i, j) = (row(u), row(v));
            let label = mol.bond_type(id).expect("a live bond").code();
            if edges[i].insert(j, label).is_some() || edges[j].insert(i, label).is_some() {
                return None;
            }
            if stereo && let Some(s @ ("E" | "Z")) = bond.props.get_str(keys::STEREO) {
                let (a, b) = (priority(u, v)?, priority(v, u)?);
                alkene.insert((i, j), (s == "E", a, b));
                alkene.insert((j, i), (s == "E", b, a));
            }
        }
        Some(Self {
            labels,
            edges,
            tetra,
            alkene,
        })
    }

    // Atomic labels include refined colours, with isotope and charge but no maps.
    // Equal terminal branches can be swapped locally in an unlabelled star.
    // For larger branches require a witness fixing the centre.
    pub(super) fn interchangeable(&self, c: usize, i: usize, j: usize) -> bool {
        if self.labels[i] != self.labels[j] || self.edges[c].get(&i) != self.edges[c].get(&j) {
            return false;
        }
        if self.labels[i].degree == 1 && !self.tetra.contains_key(&c) && self.alkene.is_empty() {
            return true;
        }
        !search(self, self, 1, &[(c, c), (i, j), (j, i)]).is_empty()
    }

    // Reject a partial assignment as soon as a complete stereo reference is
    // available. Otherwise unrelated methyl groups can cause factorial work.
    fn compatible_stereo(&self, other: &Self, map: &[usize]) -> bool {
        for (&i, &(cw, order)) in &self.tetra {
            if map[i] == usize::MAX {
                continue;
            }
            let Some(&(clockwise, target)) = other.tetra.get(&map[i]) else {
                return false;
            };
            if order
                .iter()
                .any(|&j| j != usize::MAX && map[j] == usize::MAX)
            {
                continue;
            }
            let mapped = order.map(|j| if j == usize::MAX { j } else { map[j] });
            let mut permutation = [0; 4];
            for (index, site) in target.iter().enumerate() {
                let Some(k) = mapped.iter().position(|s| s == site) else {
                    return false;
                };
                permutation[index] = k;
            }
            if (permuted_label(cw, &permutation) == "CW") != clockwise {
                return false;
            }
        }
        for (&(i, j), &(e, a, b)) in &self.alkene {
            if [i, j, a, b].iter().any(|&k| map[k] == usize::MAX) {
                continue;
            }
            let Some(&(trans, c, d)) = other.alkene.get(&(map[i], map[j])) else {
                return false;
            };
            if e ^ (map[a] != c) ^ (map[b] != d) != trans {
                return false;
            }
        }
        true
    }
}

/// Whole-molecule isomorphisms from `query` to `target`, bounded by
/// `max_matches`. Each vector gives the target row at every query row.
/// Atoms match by element, isotope, charge, implicit hydrogen count,
/// aromaticity and connectivity. Bonds match by class so that aromatic
/// resonance does not break a match. Maps and positions are ignored.
/// With `stereo`, stated tetrahedral and E/Z references are transported
/// through each permutation before comparison. Explicit and implicit
/// hydrogen graphs must first be put in the same representation.
///
/// The empty result means no match, or a limit of zero. Mappings are
/// deterministic and include symmetry-related alternatives up to the cap.
pub fn perceive_atom_mappings(
    query: &Atomistic,
    target: &Atomistic,
    stereo: bool,
    max_matches: usize,
) -> Vec<Vec<usize>> {
    mappings(query, target, stereo, max_matches, &[])
}

/// Exact atom orbits under molecular graph automorphisms.
///
/// Every value is the first atom-table row in its orbit. Atom maps and
/// positions are ignored. Set `stereo` to preserve tetrahedral and E/Z
/// references, including their change of orientation under a permutation.
/// Unlike colour refinement, each equivalence has a whole-graph witness.
/// Only the first witness is needed, even for a molecule with many
/// independent groups of equivalent explicit hydrogens.
///
/// # Examples
///
/// ```
/// use molrs::io::smiles::SmilesIr;
/// use molrs::perceive::perceive_atom_orbits;
/// let mol = SmilesIr::parse("F[C@H](Cl)[C@H](Cl)F").unwrap().to_atomistic().unwrap();
/// assert_eq!(perceive_atom_orbits(&mol, false).unwrap(), [0, 1, 2, 1, 2, 0]);
/// assert_eq!(perceive_atom_orbits(&mol, true).unwrap(), [0, 1, 2, 3, 4, 5]);
/// ```
///
/// # Errors
/// Returns [`MolRsError::Validation`] for parallel bonds or an invalid
/// stereo reference that prevents construction of a molecular graph.
pub fn perceive_atom_orbits(mol: &Atomistic, stereo: bool) -> Result<Vec<usize>, MolRsError> {
    let graph = Molecule::new(mol, stereo)
        .ok_or_else(|| MolRsError::validation("invalid molecular graph or stereo reference"))?;
    let mut representatives: HashMap<&AtomLabel, Vec<usize>> = HashMap::new();
    let mut orbits = Vec::with_capacity(mol.n_atoms());
    for (i, label) in graph.labels.iter().enumerate() {
        let candidates = representatives.entry(label).or_default();
        if let Some(&first) = candidates
            .iter()
            .find(|&&j| !search(&graph, &graph, 1, &[(i, j)]).is_empty())
        {
            orbits.push(first);
        } else {
            candidates.push(i);
            orbits.push(i);
        }
    }
    Ok(orbits)
}

/// The two branches must be interchangeable by a stereo-preserving
/// automorphism that fixes the centre. Atom maps are external identities.
#[cfg(feature = "smiles")]
pub(crate) fn interchangeable(mol: &Atomistic, centre: NodeId, a: NodeId, b: NodeId) -> bool {
    let rows = mol.atom_table();
    let [c, i, j] = [centre, a, b].map(|id| rows.row(id).expect("a live atom"));
    Molecule::new(mol, true).is_some_and(|graph| graph.interchangeable(c, i, j))
}

fn mappings(
    query: &Atomistic,
    target: &Atomistic,
    stereo: bool,
    max_matches: usize,
    fixed: &[(usize, usize)],
) -> Vec<Vec<usize>> {
    let n = query.n_atoms();
    if max_matches == 0 || n != target.n_atoms() || query.n_bonds() != target.n_bonds() {
        return Vec::new();
    }
    let (Some(q), Some(t)) = (Molecule::new(query, stereo), Molecule::new(target, stereo)) else {
        return Vec::new();
    };
    search(&q, &t, max_matches, fixed)
}

fn search(
    q: &Molecule,
    t: &Molecule,
    max_matches: usize,
    fixed: &[(usize, usize)],
) -> Vec<Vec<usize>> {
    let n = q.labels.len();
    if q.tetra.len() != t.tetra.len() || q.alkene.len() != t.alkene.len() {
        return Vec::new();
    }
    if n == 0 {
        return vec![Vec::new()];
    }
    let mut bins = HashMap::<&AtomLabel, Vec<usize>>::new();
    for (j, label) in t.labels.iter().enumerate() {
        bins.entry(label).or_default().push(j);
    }
    let Some(choices) = q
        .labels
        .iter()
        .map(|label| bins.get(label))
        .collect::<Option<Vec<_>>>()
    else {
        return Vec::new();
    };
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&i| (choices[i].len(), std::cmp::Reverse(q.labels[i].degree), i));
    // Place the constraints before free sites to avoid enumerating unrelated
    // permutations of explicit hydrogens when a swap is impossible.
    if !fixed.is_empty() {
        order.sort_by_key(|i| !fixed.iter().any(|(k, _)| i == k));
    }
    let mut map = vec![usize::MAX; n];
    let mut reverse = vec![usize::MAX; n];
    let mut cursor = vec![0; n];
    let mut result = Vec::new();
    let mut level = 0;
    loop {
        let i = order[level];
        let mut advanced = false;
        while let Some(&j) = choices[i].get(cursor[level]) {
            cursor[level] += 1;
            if fixed.iter().any(|&(k, to)| i == k && j != to) {
                continue;
            }
            if reverse[j] != usize::MAX || !feasible(i, j, &q.edges, &t.edges, &map, &reverse) {
                continue;
            }
            map[i] = j;
            reverse[j] = i;
            if !q.compatible_stereo(t, &map) {
                map[i] = usize::MAX;
                reverse[j] = usize::MAX;
                continue;
            }
            if level + 1 == n {
                result.push(map.clone());
                if result.len() == max_matches {
                    return result;
                }
                map[i] = usize::MAX;
                reverse[j] = usize::MAX;
            } else {
                level += 1;
                advanced = true;
                break;
            }
        }
        if advanced {
            continue;
        }
        cursor[level] = 0;
        if level == 0 {
            break;
        }
        level -= 1;
        let previous = order[level];
        reverse[map[previous]] = usize::MAX;
        map[previous] = usize::MAX;
    }
    result
}

#[cfg(all(test, feature = "smiles"))]
mod tests {
    use super::*;
    use crate::io::smiles::SmilesIr;
    fn matches(a: &str, b: &str, stereo: bool, limit: usize) -> Vec<Vec<usize>> {
        let parse = |s: &str| SmilesIr::parse(s).unwrap().to_atomistic().unwrap();
        perceive_atom_mappings(&parse(a), &parse(b), stereo, limit)
    }
    #[test]
    fn atom_orbits_split_stereochemically_distinct_ends() {
        let parse = |s: &str| SmilesIr::parse(s).unwrap().to_atomistic().unwrap();
        for (text, topological) in [
            ("F[C@H](Cl)[C@H](Cl)F", vec![0, 1, 2, 1, 2, 0]),
            (r"F/C=C/C=C\F", vec![0, 1, 2, 2, 1, 0]),
            ("N#C[C@]12C[C@H](CN1)C2", vec![0, 1, 2, 3, 4, 5, 6, 3]),
        ] {
            let m = parse(text);
            assert_eq!(perceive_atom_orbits(&m, false).unwrap(), topological);
            let unique: Vec<_> = (0..m.n_atoms()).collect();
            assert_eq!(perceive_atom_orbits(&m, true).unwrap(), unique);
        }
        let symmetric = parse("F[C@H](Cl)[C@@H](Cl)F");
        assert_eq!(
            perceive_atom_orbits(&symmetric, true).unwrap(),
            [0, 1, 2, 1, 2, 0]
        );
        let equivalent = parse("[H:1][O:2][H:3]");
        assert_eq!(perceive_atom_orbits(&equivalent, true).unwrap(), [0, 1, 0]);
        assert_eq!(
            perceive_atom_orbits(&parse("[2H]O[H]"), true).unwrap(),
            [0, 1, 2]
        );
    }

    #[test]
    fn orbits_agree_with_exhaustive_small_molecule_mappings() {
        for text in [
            "CC(C)(C)C",
            "C1CC1",
            "CCO",
            "F/C=C/F",
            "F[C@H](Cl)[C@H](Cl)F",
        ] {
            let m = SmilesIr::parse(text).unwrap().to_atomistic().unwrap();
            for stereo in [false, true] {
                let maps = perceive_atom_mappings(&m, &m, stereo, 128);
                assert!(maps.len() < 128);
                let orbit: Vec<_> = (0..m.n_atoms())
                    .map(|i| maps.iter().map(|p| p[i]).min().unwrap())
                    .collect();
                assert_eq!(perceive_atom_orbits(&m, stereo).unwrap(), orbit);
            }
        }
    }

    #[test]
    fn identities_permutations_and_match_limit() {
        assert_eq!(
            matches("[H:2][O:1][H:3]", "[H]O[H]", true, 5),
            [vec![0, 1, 2], vec![2, 1, 0]]
        );
        assert_eq!(matches("[H]O[H]", "[H]O[H]", true, 1), [vec![0, 1, 2]]);
        assert!(matches("CC", "CC", false, 0).is_empty());
        assert!(matches("[2H]O[H]", "[H]O[H]", false, 2).is_empty());
        assert!(matches("CCO", "COC", false, 2).is_empty());
        assert!(matches("C=C", "CC", false, 2).is_empty());
        assert_eq!(matches("C[NH3+]", "[NH3+]C", true, 1), [vec![1, 0]]);
    }
    #[test]
    fn stereo_is_transported_not_compared_as_text() {
        assert_eq!(
            matches("F[C@](Br)(Cl)I", "F[C@@](Cl)(Br)I", true, 5),
            [vec![0, 1, 3, 2, 4]]
        );
        assert!(matches("F[C@](Br)(Cl)I", "F[C@](Cl)(Br)I", true, 5).is_empty());
        assert_eq!(
            matches("F[C@](Br)(Cl)I", "F[C@](Cl)(Br)I", false, 5).len(),
            1
        );
        assert!(matches("F/C=C/F", "F/C=C\\F", true, 5).is_empty());
        assert_eq!(matches("F/C=C/F", "F/C=C/F", true, 5).len(), 2);
    }
}
