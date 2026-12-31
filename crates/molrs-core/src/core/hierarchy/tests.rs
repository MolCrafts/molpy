use ndarray::Array1;

use super::*;
use crate::op::Idx;

fn strings(values: &[&str]) -> Vec<String> {
    values.iter().map(|s| s.to_string()).collect()
}

/// Two chains; residue A/7 has an insertion code variant A/7B and its atoms
/// are not contiguous (row 4 returns to A/7 after A/8).
fn protein() -> Block {
    let mut atoms = Block::new();
    atoms
        .insert(
            "chain",
            Array1::from_vec(strings(&["A", "A", "A", "A", "A", "B", "B"])).into_dyn(),
            None,
        )
        .unwrap();
    atoms
        .insert(
            "res_id",
            Array1::from_vec(vec![7_u64, 7, 7, 8, 7, 1, 1]).into_dyn(),
            None,
        )
        .unwrap();
    atoms
        .insert(
            "icode",
            Array1::from_vec(strings(&["", "", "B", "", "", "", ""])).into_dyn(),
            None,
        )
        .unwrap();
    atoms
        .insert(
            "res_name",
            Array1::from_vec(strings(&["GLY", "GLY", "SER", "ALA", "GLY", "HOH", "HOH"]))
                .into_dyn(),
            None,
        )
        .unwrap();
    atoms
        .insert(
            "mol_id",
            Array1::from_vec(vec![1_u64, 1, 1, 1, 1, 2, 2]).into_dyn(),
            None,
        )
        .unwrap();
    atoms
}

#[test]
fn residues_are_chain_res_id_and_insertion_code() {
    let h = Hierarchy::from_atoms(&protein());
    let summary: Vec<(usize, Idx, &str, &str, &[usize])> = h
        .residues()
        .iter()
        .map(|r| {
            (
                r.chain,
                r.res_id,
                r.icode.as_str(),
                r.name.as_str(),
                r.atoms.as_slice(),
            )
        })
        .collect();
    assert_eq!(
        summary,
        [
            (0, 7, "", "GLY", &[0, 1, 4][..]),
            (0, 7, "B", "SER", &[2][..]),
            (0, 8, "", "ALA", &[3][..]),
            (1, 1, "", "HOH", &[5, 6][..]),
        ]
    );
    assert_eq!(h.chains().len(), 2);
    assert_eq!(
        (h.chains()[0].id.as_str(), &h.chains()[0].residues[..]),
        ("A", &[0, 1, 2][..])
    );
    assert_eq!(
        (h.chains()[1].id.as_str(), &h.chains()[1].residues[..]),
        ("B", &[3][..])
    );
    let residue_of: Vec<Option<usize>> = (0..7).map(|i| h.residue_of(i)).collect();
    assert_eq!(
        residue_of,
        [
            Some(0),
            Some(0),
            Some(1),
            Some(2),
            Some(0),
            Some(3),
            Some(3)
        ]
    );
}

#[test]
fn molecules_are_mol_id_groups() {
    let h = Hierarchy::from_atoms(&protein());
    let molecules: Vec<(Idx, &[usize])> = h
        .molecules()
        .iter()
        .map(|m| (m.mol_id, m.atoms.as_slice()))
        .collect();
    assert_eq!(molecules, [(1, &[0, 1, 2, 3, 4][..]), (2, &[5, 6][..])]);
    assert_eq!(h.molecule_of(6), Some(1));
    assert_eq!(h.molecule_of(7), None);
}

#[test]
fn without_a_chain_column_every_residue_is_in_one_unnamed_chain() {
    let mut atoms = Block::new();
    atoms
        .insert(
            "res_id",
            Array1::from_vec(vec![3_u64, 3, 4]).into_dyn(),
            None,
        )
        .unwrap();
    let h = Hierarchy::from_atoms(&atoms);
    assert_eq!(h.chains().len(), 1);
    assert_eq!(
        (h.chains()[0].id.as_str(), &h.chains()[0].residues[..]),
        ("", &[0, 1][..])
    );
    assert_eq!(h.residues()[0].name, "");
    assert!(h.molecules().is_empty());
}

#[test]
fn a_null_res_id_belongs_to_no_residue() {
    let mut atoms = Block::new();
    atoms
        .insert(
            "res_id",
            Array1::from_vec(vec![1_u64, 1, 2]).into_dyn(),
            None,
        )
        .unwrap();
    atoms
        .set_validity("res_id", vec![true, false, true])
        .unwrap();
    let h = Hierarchy::from_atoms(&atoms);
    assert_eq!(h.residues().len(), 2);
    assert_eq!(h.residues()[0].atoms, [0]);
    assert_eq!(h.residue_of(1), None);
}

#[test]
fn without_res_id_there_are_no_residues_or_chains() {
    let mut atoms = Block::new();
    atoms
        .insert(
            "chain",
            Array1::from_vec(strings(&["A", "B"])).into_dyn(),
            None,
        )
        .unwrap();
    let h = Hierarchy::from_atoms(&atoms);
    assert_eq!(h.n_atoms(), 2);
    assert!(h.residues().is_empty() && h.chains().is_empty());
    assert_eq!(Hierarchy::from_frame(&Frame::new()).n_atoms(), 0);
}
