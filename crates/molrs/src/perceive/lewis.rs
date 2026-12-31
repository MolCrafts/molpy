//! Closed-shell Lewis structures from explicit molecular connectivity.

use super::{perceive_bond_orders, valence::atomic_number};
use crate::core::{Atomistic, BondNumber, MolRsError, keys};

/// Infer localized bonds and formal charges for one fully drawn organic
/// molecule, including every hydrogen. The graph must be connected.
///
/// The connectivity-based penalty search supplies bond orders. Where it
/// draws two terminal double bonds on a trivalent second-row centre,
/// enforce the octet by placing a single bond on the more distant terminal
/// chalcogen. Ties, including molecules without coordinates, use atom order.
/// This resolves nitro groups and carboxylates. Valence then fixes the
/// charge of each main-group site. The sum must equal `charge`.
///
/// This selects one Lewis form. It does not model radicals, transition
/// metals or alternative protonation states. The molecule keeps its atom
/// and bond order. Existing chemical assignments are replaced on success.
/// Use [`super::assign_aromaticity`] afterwards to classify aromatic rings.
///
/// # Errors
///
/// Returns an error without changing the molecule for unsupported
/// valences, unresolved bonds, partial coordinates or inconsistent charge.
pub fn assign_lewis_structure(mol: &mut Atomistic, charge: i32) -> Result<(), MolRsError> {
    let err = MolRsError::validation;
    if mol.n_atoms() == 0 || mol.topology().n_components() != 1 {
        return Err(err("a Lewis assignment requires one connected molecule"));
    }
    let mut out = mol.clone();
    let atoms: Vec<_> = mol.atom_ids().collect();
    let bonds: Vec<_> = mol.bond_ids().collect();
    let z: Vec<_> = mol.atoms().map(|(_, a)| atomic_number(&a)).collect();
    let xyz = if mol.atoms().any(|(_, a)| {
        [keys::X, keys::Y, keys::Z]
            .iter()
            .any(|k| a.get(k).is_some())
    }) {
        let coords = mol.coords()?;
        if !coords.iter().all(|v| v.is_finite()) {
            return Err(err("non-finite coordinates in Lewis assignment"));
        }
        Some(coords)
    } else {
        None
    };
    for (_, a) in mol.atoms() {
        if a.get_int(keys::H_COUNT).unwrap_or(0) != 0 || a.get_int("sdf_radical").unwrap_or(0) != 0
        {
            return Err(err("expected drawn hydrogens and no radicals"));
        }
    }
    let mut orders = perceive_bond_orders(mol)
        .into_iter()
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| err("connectivity has no supported bond-order assignment"))?;
    let top = mol.topology();
    let mut adj = vec![Vec::new(); atoms.len()];
    let mut totals = vec![0_i32; atoms.len()];
    for (b, [i, j]) in top.bonds().into_iter().enumerate() {
        for (a, other) in [(i, j), (j, i)] {
            adj[a].push((other, b));
            totals[a] += i32::from(orders[b]);
        }
    }
    for (i, neighbors) in adj.iter().enumerate() {
        if !matches!(z[i], 6 | 7) || neighbors.len() != 3 || totals[i] != 5 {
            continue;
        }
        let terminals: Vec<_> = neighbors
            .iter()
            .copied()
            .filter(|&(j, b)| matches!(z[j], 8 | 16) && adj[j].len() == 1 && orders[b] == 2)
            .collect();
        if terminals.len() != 2 {
            return Err(err("overfilled second-row centre"));
        }
        let distance = |j| {
            xyz.as_ref().map_or(0.0, |x| {
                (0..3).map(|k| (x[[i, k]] - x[[j, k]]).powi(2)).sum::<f64>()
            })
        };
        let &(j, b) = terminals
            .iter()
            .max_by(|&&(a, _), &&(b, _)| distance(a).total_cmp(&distance(b)).then(a.cmp(&b)))
            .expect("two terminal sites");
        orders[b] = 1;
        totals[i] -= 1;
        totals[j] -= 1;
    }
    let mut net = 0_i64;
    for (i, &id) in atoms.iter().enumerate() {
        let q: i32 = match (z[i], totals[i]) {
            (1 | 9 | 17 | 35 | 53, 1)
            | (5 | 7 | 15, 3)
            | (6 | 14, 4)
            | (8 | 16, 2)
            | (15, 5)
            | (16, 4 | 6) => 0,
            (5, 4) | (7, 2) | (8 | 16, 1) | (9 | 17 | 35 | 53, 0) => -1,
            (7 | 15, 4) | (8 | 16, 3) => 1,
            // A terminal carbon triple bonded to N or O is the negative
            // end of an isocyanide or carbon monoxide.
            (6, 3) if adj[i].len() == 1 && matches!(z[adj[i][0].0], 7 | 8) => -1,
            _ => return Err(err("unsupported closed-shell valence")),
        };
        net += i64::from(q);
        out.set_atom(id, keys::FORMAL_CHARGE, q)?;
        out.set_atom(id, keys::IS_AROMATIC, false)?;
    }
    if net != i64::from(charge) {
        return Err(err("formal charges disagree with the requested charge"));
    }
    for (id, n) in bonds.into_iter().zip(orders) {
        let number = BondNumber::from_code(u32::from(n));
        out.set_bond_class(id, number.implied_type(), number)?;
    }
    *mol = out;
    Ok(())
}

#[cfg(all(test, feature = "smiles"))]
mod tests {
    use super::*;
    use crate::core::Props;
    use crate::io::smiles::SmilesIr;
    use crate::perceive::add_hydrogens;

    fn connectivity(s: &str) -> Atomistic {
        let m = add_hydrogens(&SmilesIr::parse(s).unwrap().to_atomistic().unwrap()).unwrap();
        let mut g = Atomistic::new();
        let ids: Vec<_> = m
            .atoms()
            .map(|(_, a)| {
                g.add_atom(crate::props! {
                    keys::ATOMIC_NUMBER=>atomic_number(&a)
                })
                .unwrap()
            })
            .collect();
        for [i, j] in m.topology().bonds() {
            g.add_bond(ids[i], ids[j], Props::new()).unwrap();
        }
        g
    }

    #[test]
    fn nitro_obeys_the_octet_and_localizes_the_shorter_bond() {
        let mut m = connectivity("C[N+](=O)[O-]");
        let mut xyz = ndarray::Array2::zeros((m.n_atoms(), 3));
        xyz[[2, 0]] = 1.26;
        xyz[[3, 1]] = 1.21;
        m.set_coords(xyz.view()).unwrap();
        assign_lewis_structure(&mut m, 0).unwrap();
        let atoms: Vec<_> = m.atom_ids().collect();
        assert_eq!(m.get_atom(atoms[1]).unwrap().formal_charge(), 1);
        assert_eq!(m.get_atom(atoms[2]).unwrap().formal_charge(), -1);
        assert_eq!(m.get_atom(atoms[3]).unwrap().formal_charge(), 0);
        for (j, n) in [(2, 1), (3, 2)] {
            let b = m.bond_between(atoms[1], atoms[j]).unwrap();
            assert_eq!(m.bond_number(b).unwrap().count(), n);
        }
    }

    #[test]
    fn charged_and_neutral_structures_balance() {
        for (s, charge) in [
            ("CCO", 0),
            ("C#N", 0),
            ("CS(=O)(=O)O", 0),
            ("[NH4+]", 1),
            ("CC(=O)[O-]", -1),
            ("CN=[N+]=[N-]", 0),
            ("[NH3+]CC(=O)[O-]", 0),
        ] {
            let mut m = connectivity(s);
            assign_lewis_structure(&mut m, charge).unwrap_or_else(|e| panic!("{s}: {e}"));
            assert_eq!(
                m.atoms().map(|(_, a)| a.formal_charge()).sum::<i32>(),
                charge
            );
            assert!(
                super::super::perceive_valence_deficits(&m)
                    .iter()
                    .all(|n| *n == Some(0))
            );
        }
    }

    #[test]
    fn inconsistent_charge_is_transactional() {
        let mut m = connectivity("CCO");
        let before: Vec<_> = m.bond_ids().map(|b| m.bond_number(b).unwrap()).collect();
        assert!(assign_lewis_structure(&mut m, 1).is_err());
        assert_eq!(
            m.bond_ids()
                .map(|b| m.bond_number(b).unwrap())
                .collect::<Vec<_>>(),
            before
        );
        assert!(m.atoms().all(|(_, a)| a.get(keys::FORMAL_CHARGE).is_none()));
    }
}
