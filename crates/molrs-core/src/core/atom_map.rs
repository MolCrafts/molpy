//! Dense atom identities for an ordered molecular template.
use super::{Atomistic, Element, MolRsError, keys};
use crate::op::Vec3;

/// A bijection from one-based molecular atom maps to zero-based input rows.
///
/// Each atom must have a distinct integer label in `1..=n_atoms`. The map
/// belongs to a particular input row order. It is independent of node
/// handles, element identity, the order of bonds and coordinates.
///
/// # Examples
///
/// ```
/// use molrs::core::AtomMap;
/// let mapping = AtomMap::new(&[2,3,1]).unwrap();
/// assert_eq!(mapping.rows(), &[2,0,1]);
/// let pos = [[1.,0.,0.],[1.3,0.9,0.],[0.,0.,0.]];
/// let ordered = mapping.coordinates(&[8,1,1],&pos,&[1,8,1]).unwrap();
/// assert_eq!(ordered, [pos[2],pos[0],pos[1]]);
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AtomMap {
    rows: Vec<usize>,
}

impl AtomMap {
    /// Label the current rows consecutively, starting at one.
    ///
    /// # Errors
    /// The number of atoms must be positive and fit an integer map label.
    pub fn identity(n_atoms: usize) -> Result<Self, MolRsError> {
        if n_atoms == 0 || n_atoms > i32::MAX as usize {
            return Err(MolRsError::validation("invalid number of atom rows"));
        }
        Ok(Self {
            rows: (0..n_atoms).collect(),
        })
    }

    /// Read the map number of every input atom, in that input's row order.
    ///
    /// # Errors
    /// Returns a validation error for an empty, incomplete or repeated map.
    pub fn new(labels: &[i32]) -> Result<Self, MolRsError> {
        if labels.is_empty() {
            return Err(MolRsError::validation("empty atom map"));
        }
        let n = labels.len();
        let mut rows = vec![usize::MAX; n];
        for (i, &label) in labels.iter().enumerate() {
            if label <= 0 || label as usize > n {
                return Err(MolRsError::validation(format!(
                    "atom map {label} at row {i} is outside 1..={n}"
                )));
            }
            let row = &mut rows[label as usize - 1];
            if *row != usize::MAX {
                return Err(MolRsError::validation(format!(
                    "duplicate atom map index {label} at rows {row} and {i}"
                )));
            }
            *row = i;
        }
        Ok(Self { rows })
    }

    /// Read the zero-based input row for each label, starting at map 1.
    ///
    /// # Errors
    /// Returns a validation error unless the rows are a nonempty permutation.
    pub fn from_rows(rows: &[i32]) -> Result<Self, MolRsError> {
        let n = rows.len();
        if n == 0 || n > i32::MAX as usize {
            return Err(MolRsError::validation("invalid number of atom rows"));
        }
        let mut seen = vec![false; n];
        let mut order = Vec::with_capacity(n);
        for &i in rows {
            if i < 0 || i as usize >= n || std::mem::replace(&mut seen[i as usize], true) {
                return Err(MolRsError::validation(format!(
                    "invalid or repeated atom row {i}"
                )));
            }
            order.push(i as usize);
        }
        Ok(Self { rows: order })
    }

    /// The one-based map number at every input row.
    pub fn labels(&self) -> Vec<i32> {
        let mut result = vec![0; self.rows.len()];
        for (i, &row) in self.rows.iter().enumerate() {
            result[row] = (i + 1) as i32;
        }
        result
    }

    /// Read the integer `atom_map` property of every atom.
    ///
    /// # Errors
    /// Returns a validation error for missing, non-integer or invalid maps.
    pub fn from_molecule(mol: &Atomistic) -> Result<Self, MolRsError> {
        let labels = mol
            .atoms()
            .enumerate()
            .map(|(i, (_, a))| {
                a.get_int(keys::ATOM_MAP).ok_or_else(|| {
                    MolRsError::validation(format!("missing integer atom map at row {i}"))
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        Self::new(&labels)
    }

    /// The zero-based input row corresponding to each map, in ascending map order.
    pub fn rows(&self) -> &[usize] {
        &self.rows
    }

    /// Replace atom map labels in the input row order without permuting atoms.
    ///
    /// # Errors
    /// The map length must match the molecule before any labels are written.
    /// The atom map column must accept integer labels.
    ///
    /// ```
    /// use molrs::{core::{Atomistic, AtomMap, Element, keys}, props};
    /// let mut mol = Atomistic::new();
    /// mol.add_atom(props! {keys::ATOMIC_NUMBER => Element::O}).unwrap();
    /// let map = AtomMap::identity(mol.n_atoms()).unwrap();
    /// map.assign(&mut mol).unwrap();
    /// assert_eq!(AtomMap::from_molecule(&mol).unwrap().labels(), [1]);
    /// ```
    pub fn assign(&self, mol: &mut Atomistic) -> Result<(), MolRsError> {
        if mol.n_atoms() != self.rows.len() {
            return Err(MolRsError::validation(
                "atom map and molecule have different lengths",
            ));
        }
        let ids: Vec<_> = mol.atom_ids().collect();
        for (i, &row) in self.rows.iter().enumerate() {
            mol.set_atom(ids[row], keys::ATOM_MAP, (i + 1) as i32)?;
        }
        Ok(())
    }

    /// Copy a graph in ascending map order. Preserves graph relations and
    /// rebases stereochemical references. The input is unchanged.
    ///
    /// # Errors
    /// Returns an error for an atom count mismatch or an invalid subgraph.
    pub fn reorder(&self, mol: &Atomistic) -> Result<Atomistic, MolRsError> {
        if mol.n_atoms() != self.rows.len() {
            return Err(MolRsError::validation(
                "atom map and molecule have different lengths",
            ));
        }
        let ids: Vec<_> = mol.atom_ids().collect();
        let mapped: Vec<_> = self.rows.iter().map(|&i| ids[i]).collect();
        let (graph, _) = mol.induced_subgraph(&mapped)?;
        Ok(graph)
    }

    /// Order an input geometry by map. `atomic_numbers` and `positions`
    /// describe the same input rows. `expected` lists the template atomic
    /// numbers, starting at map 1.
    ///
    /// # Errors
    /// Returns a validation error for wrong lengths, unknown or mismatched
    /// elements, or nonfinite coordinates.
    pub fn coordinates(
        &self,
        atomic_numbers: &[i32],
        positions: &[Vec3],
        expected: &[i32],
    ) -> Result<Vec<Vec3>, MolRsError> {
        let n = self.rows.len();
        if [atomic_numbers.len(), positions.len(), expected.len()] != [n; 3] {
            return Err(MolRsError::validation(format!(
                "expected {n} atom maps, elements and coordinate rows"
            )));
        }
        self.rows
            .iter()
            .enumerate()
            .map(|(index, &i)| {
                let z = atomic_numbers[i];
                let label = index + 1;
                if z != expected[index]
                    || u8::try_from(z).ok().and_then(Element::by_number).is_none()
                {
                    return Err(MolRsError::validation(format!(
                        "invalid or mismatched element {z} at atom map {label}, expected {}",
                        expected[index]
                    )));
                }
                if !positions[i].iter().all(|x| x.is_finite()) {
                    return Err(MolRsError::validation(format!(
                        "nonfinite coordinates at atom map {label}"
                    )));
                }
                Ok(positions[i])
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::props;

    #[test]
    fn accepts_only_complete_bijections() {
        assert!(AtomMap::identity(0).is_err());
        assert!(AtomMap::identity(i32::MAX as usize + 1).is_err());
        for labels in [&[][..], &[0], &[-1], &[2], &[1, 1], &[2, 3], &[1, i32::MAX]] {
            assert!(AtomMap::new(labels).is_err());
        }
        let mut mol = Atomistic::new();
        let id = mol
            .add_atom(props! {keys::ATOMIC_NUMBER => Element::H})
            .unwrap();
        assert!(AtomMap::from_molecule(&mol).is_err());
        assert!(mol.set_atom(id, keys::ATOM_MAP, 1.).is_err());
        assert!(AtomMap::from_molecule(&mol).is_err());
    }

    #[test]
    fn separate_map_labels_input_rows_and_live_handles() {
        let mut mol = Atomistic::new();
        let spare = mol
            .add_atom(props! {keys::ATOMIC_NUMBER => Element::H})
            .unwrap();
        let o = mol
            .add_atom(props! {keys::ATOMIC_NUMBER => Element::O, keys::ATOM_MAP => 2_i32})
            .unwrap();
        let a = mol
            .add_atom(props! {keys::ATOMIC_NUMBER => Element::H, keys::ATOM_MAP => 3_i32})
            .unwrap();
        let b = mol
            .add_atom(props! {keys::ATOMIC_NUMBER => Element::H, keys::ATOM_MAP => 1_i32})
            .unwrap();
        mol.del_atom(spare).unwrap();
        mol.add_bond(o, a, props! {}).unwrap();
        mol.add_bond(o, b, props! {}).unwrap();
        let map = AtomMap::from_molecule(&mol).unwrap();
        let identity = AtomMap::identity(3).unwrap();
        identity.assign(&mut mol).unwrap();
        assert_eq!(AtomMap::from_molecule(&mol).unwrap().labels(), [1, 2, 3]);
        assert!(AtomMap::identity(2).unwrap().assign(&mut mol).is_err());
        assert_eq!(AtomMap::from_molecule(&mol).unwrap(), identity);
        mol.clear_atom_property(keys::ATOM_MAP).unwrap();
        assert!(AtomMap::from_molecule(&mol).is_err());
        assert!(mol.clear_atom_property(keys::ATOMIC_NUMBER).is_err());
        map.assign(&mut mol).unwrap();
        assert_eq!(AtomMap::from_molecule(&mol).unwrap(), map);
        let ordered = map.reorder(&mol).unwrap();
        let labels = ordered
            .atoms()
            .map(|(_, a)| a.get_int(keys::ATOM_MAP).unwrap())
            .collect::<Vec<_>>();
        assert_eq!(labels, [1, 2, 3]);
        assert_eq!(
            ordered
                .neighbors(
                    ordered.atom_ids().nth(1).unwrap(),
                    crate::core::NeighborKinds::BONDS
                )
                .count(),
            2
        );
        assert!(map.reorder(&Atomistic::new()).is_err());
    }

    #[test]
    fn positions_must_be_finite_and_match_template_elements() {
        let map = AtomMap::new(&[3, 1, 2]).unwrap();
        assert_eq!(map.rows(), [1, 2, 0]);
        assert_eq!(map.labels(), [3, 1, 2]);
        assert_eq!(map, AtomMap::from_rows(&[1, 2, 0]).unwrap());
        assert!(AtomMap::from_rows(&[1, 1, 0]).is_err());
        assert!(AtomMap::from_rows(&[-1]).is_err());
        assert!(AtomMap::from_rows(&[]).is_err());
        let mut points = [[2., 3., 4.], [0., 0., 0.], [1., 0., 0.]];
        let z = [8, 1, 6];
        let expected = [1, 6, 8];
        assert_eq!(
            map.coordinates(&z, &points, &expected).unwrap(),
            [points[1], points[2], points[0]]
        );
        assert!(map.coordinates(&z, &points[..2], &expected).is_err());
        assert!(map.coordinates(&z, &points, &z).is_err());
        assert!(map.coordinates(&[0, 1, 6], &points, &[1, 6, 0]).is_err());
        points[0][2] = f64::INFINITY;
        assert!(map.coordinates(&z, &points, &expected).is_err());
    }
}
