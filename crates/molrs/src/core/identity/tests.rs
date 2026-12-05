use ndarray::Array1;

use super::*;
use crate::core::{Cell, Column, Frame, SimBox};
use crate::op::F;

fn uints(values: &[Idx]) -> Column {
    Array1::from_vec(values.to_vec()).into_dyn().into()
}

fn floats(values: &[F]) -> Column {
    Array1::from_vec(values.to_vec()).into_dyn().into()
}

fn block(columns: &[(&str, Column)]) -> Block {
    let mut b = Block::new();
    for (key, column) in columns {
        b.insert(*key, column.clone(), None).unwrap();
    }
    b
}

fn numbers(frame: &Frame, name: &str, key: &str) -> Vec<F> {
    frame
        .get(name)
        .unwrap()
        .get(key)
        .unwrap()
        .to_numbers()
        .unwrap()
}

/// Atoms with ids 10, 20, 30, 40 at x = 0, 1, 2, 3, bonded 0–1, 1–2, 2–3.
fn chain() -> Frame {
    let mut frame = Frame::new();
    frame.insert(
        "atoms",
        block(&[
            ("id", uints(&[10, 20, 30, 40])),
            ("x", floats(&[0.0, 1.0, 2.0, 3.0])),
        ]),
    );
    frame.insert(
        "bonds",
        block(&[("atomi", uints(&[0, 1, 2])), ("atomj", uints(&[1, 2, 3]))]),
    );
    frame
}

fn same(a: &Frame, b: &Frame) {
    for name in ["atoms", "bonds"] {
        let (x, y) = (a.get(name), b.get(name));
        assert_eq!(x.is_some(), y.is_some(), "{name} presence");
        let (Some(x), Some(y)) = (x, y) else { continue };
        let mut keys: Vec<&str> = x.keys().collect();
        let mut other: Vec<&str> = y.keys().collect();
        keys.sort_unstable();
        other.sort_unstable();
        assert_eq!(keys, other, "{name} columns");
        for key in keys {
            assert_eq!(
                x.get(key).unwrap().to_numbers(),
                y.get(key).unwrap().to_numbers(),
                "{name}.{key}"
            );
        }
    }
}

#[test]
fn alignment_moves_rows_onto_the_reference_ids() {
    let reference = block(&[("id", uints(&[3, 1, 2]))]);
    let moving = block(&[
        ("id", uints(&[1, 2, 3])),
        ("x", floats(&[10.0, 20.0, 30.0])),
    ]);
    let align = Alignment::between(&reference, &moving).unwrap();
    // Reference row 0 holds id 3, moving row 2; row 1 id 1 → 0; row 2 id 2 → 1.
    assert_eq!(align.source_rows(), Some(&[2, 0, 1][..]));
    let aligned = align.apply(&moving).unwrap();
    assert_eq!(
        aligned.get("x").unwrap().to_numbers().unwrap(),
        vec![30.0, 10.0, 20.0]
    );
}

#[test]
fn alignment_without_moving_ids_follows_ascending_reference_ids() {
    // The moving rows are in increasing-id order: 1, 2, 3.
    let reference = block(&[("id", uints(&[3, 1, 2]))]);
    let moving = block(&[("x", floats(&[10.0, 20.0, 30.0]))]);
    let align = Alignment::between(&reference, &moving).unwrap();
    assert_eq!(align.source_rows(), Some(&[2, 0, 1][..]));
}

#[test]
fn alignment_is_the_identity_without_reference_ids_or_when_orders_agree() {
    let plain = block(&[("x", floats(&[1.0, 2.0]))]);
    assert!(Alignment::between(&plain, &plain).unwrap().is_identity());
    let ordered = block(&[("id", uints(&[5, 9]))]);
    assert!(
        Alignment::between(&ordered, &ordered)
            .unwrap()
            .is_identity()
    );
}

#[test]
fn alignment_refuses_mismatched_counts_duplicates_and_strangers() {
    let two = block(&[("id", uints(&[1, 2]))]);
    let three = block(&[("id", uints(&[1, 2, 3]))]);
    assert!(Alignment::between(&two, &three).is_err());
    let duplicate = block(&[("id", uints(&[1, 1]))]);
    assert!(Alignment::between(&duplicate, &two).is_err());
    let stranger = block(&[("id", uints(&[1, 7]))]);
    assert!(Alignment::between(&two, &stranger).is_err());
    let repeated = block(&[("id", uints(&[1, 1]))]);
    assert!(Alignment::between(&two, &repeated).is_err());
}

#[test]
fn id_graph_keeps_ids_through_removal() {
    let mut graph = IdGraph::new();
    graph.add_bond(100, 1, 2);
    graph.add_bond(101, 2, 3);
    graph.add_bond(102, 3, 1);
    graph.add_atom(9);
    assert_eq!((graph.n_atoms(), graph.n_bonds()), (4, 3));
    assert_eq!(graph.neighbors(2), vec![1, 3]);
    assert_eq!(graph.incident(3), &[101, 102]);

    assert_eq!(graph.remove_atom(2), vec![100, 101]);
    assert_eq!((graph.n_atoms(), graph.n_bonds()), (3, 1));
    // Nothing is renumbered: atom 3 and bond 102 keep their ids.
    assert_eq!(graph.endpoints(102), Some([3, 1]));
    assert_eq!(graph.neighbors(1), vec![3]);
    assert_eq!(graph.degree(9), 0);
    assert!(!graph.contains_atom(2));

    graph.remove_bond(102);
    graph.remove_bond(555);
    assert_eq!(graph.n_bonds(), 0);
    assert_eq!(graph.degree(1), 0);
}

#[test]
fn removing_an_atom_takes_its_bonds_and_renumbers_the_rest() {
    let frame = chain();
    let edit = Changeset::new(vec![Edit::Remove {
        block: "atoms".into(),
        ids: vec![20],
    }]);
    let (edited, undo) = edit.apply(&frame).unwrap();
    assert_eq!(numbers(&edited, "atoms", "id"), vec![10.0, 30.0, 40.0]);
    assert_eq!(numbers(&edited, "atoms", "x"), vec![0.0, 2.0, 3.0]);
    // Bonds 0–1 and 1–2 touched atom 20; 2–3 survives as 1–2.
    assert_eq!(numbers(&edited, "bonds", "atomi"), vec![1.0]);
    assert_eq!(numbers(&edited, "bonds", "atomj"), vec![2.0]);

    let (restored, redo) = undo.apply(&edited).unwrap();
    same(&restored, &frame);
    let (again, _) = redo.apply(&restored).unwrap();
    same(&again, &edited);
}

#[test]
fn inserting_an_atom_mid_block_shifts_the_bonds() {
    let frame = chain();
    let edit = Changeset::new(vec![Edit::Insert {
        block: "atoms".into(),
        rows: Box::new(block(&[("id", uints(&[15])), ("x", floats(&[0.5]))])),
        at: Some(vec![1]),
    }]);
    let (edited, undo) = edit.apply(&frame).unwrap();
    assert_eq!(
        numbers(&edited, "atoms", "id"),
        vec![10.0, 15.0, 20.0, 30.0, 40.0]
    );
    assert_eq!(numbers(&edited, "bonds", "atomi"), vec![0.0, 2.0, 3.0]);
    assert_eq!(numbers(&edited, "bonds", "atomj"), vec![2.0, 3.0, 4.0]);
    let (restored, _) = undo.apply(&edited).unwrap();
    same(&restored, &frame);
}

#[test]
fn setting_a_column_writes_by_id_and_undoes_exactly() {
    let frame = chain();
    let edit = Changeset::new(vec![Edit::Set {
        block: "atoms".into(),
        ids: vec![30, 10],
        column: "x".into(),
        values: floats(&[7.0, 8.0]),
    }]);
    let (edited, undo) = edit.apply(&frame).unwrap();
    assert_eq!(numbers(&edited, "atoms", "x"), vec![8.0, 1.0, 7.0, 3.0]);
    let (restored, _) = undo.apply(&edited).unwrap();
    same(&restored, &frame);
}

#[test]
fn edits_compose_and_undo_in_reverse() {
    // Add atom 50 bonded to 40, then delete atom 10: the undo must put 10
    // and its bond back before removing 50's bond and 50.
    let frame = chain();
    let edit = Changeset::new(vec![
        Edit::Insert {
            block: "atoms".into(),
            rows: Box::new(block(&[("id", uints(&[50])), ("x", floats(&[4.0]))])),
            at: None,
        },
        Edit::Insert {
            block: "bonds".into(),
            rows: Box::new(block(&[("atomi", uints(&[3])), ("atomj", uints(&[4]))])),
            at: None,
        },
        Edit::Remove {
            block: "atoms".into(),
            ids: vec![10],
        },
    ]);
    let (edited, undo) = edit.apply(&frame).unwrap();
    assert_eq!(
        numbers(&edited, "atoms", "id"),
        vec![20.0, 30.0, 40.0, 50.0]
    );
    // 1–2, 2–3, 3–4 remain of 0–1, 1–2, 2–3, 3–4 after atom row 0 leaves.
    assert_eq!(numbers(&edited, "bonds", "atomi"), vec![0.0, 1.0, 2.0]);
    assert_eq!(numbers(&edited, "bonds", "atomj"), vec![1.0, 2.0, 3.0]);
    let (restored, redo) = undo.apply(&edited).unwrap();
    same(&restored, &frame);
    let (again, _) = redo.apply(&frame).unwrap();
    same(&again, &edited);
}

#[test]
fn removing_bond_rows_by_position_is_undone() {
    let frame = chain();
    let edit = Changeset::new(vec![Edit::RemoveRows {
        block: "bonds".into(),
        rows: vec![0, 2],
    }]);
    let (edited, undo) = edit.apply(&frame).unwrap();
    assert_eq!(numbers(&edited, "bonds", "atomi"), vec![1.0]);
    assert_eq!(numbers(&edited, "atoms", "id").len(), 4);
    let (restored, _) = undo.apply(&edited).unwrap();
    same(&restored, &frame);
}

#[test]
fn bad_edits_are_refused() {
    let frame = chain();
    let refused = |edit: Edit| Changeset::new(vec![edit]).apply(&frame).is_err();
    assert!(refused(Edit::Remove {
        block: "atoms".into(),
        ids: vec![99]
    }));
    assert!(refused(Edit::Remove {
        block: "atoms".into(),
        ids: vec![10, 10]
    }));
    assert!(refused(Edit::Remove {
        block: "angles".into(),
        ids: vec![10]
    }));
    // Bonds have no id column to name rows by.
    assert!(refused(Edit::Remove {
        block: "bonds".into(),
        ids: vec![0]
    }));
    assert!(refused(Edit::Insert {
        block: "atoms".into(),
        rows: Box::new(block(&[("id", uints(&[20])), ("x", floats(&[9.0]))])),
        at: None,
    }));
    assert!(refused(Edit::Insert {
        block: "atoms".into(),
        rows: Box::new(block(&[("x", floats(&[9.0]))])),
        at: None,
    }));
    assert!(refused(Edit::Insert {
        block: "atoms".into(),
        rows: Box::new(block(&[
            ("id", uints(&[60, 61])),
            ("x", floats(&[9.0, 9.5]))
        ])),
        at: Some(vec![3, 1]),
    }));
    assert!(refused(Edit::Set {
        block: "atoms".into(),
        ids: vec![10, 20],
        column: "x".into(),
        values: floats(&[1.0]),
    }));
    assert!(refused(Edit::Set {
        block: "atoms".into(),
        ids: vec![10],
        column: "charge".into(),
        values: floats(&[1.0]),
    }));
    assert!(refused(Edit::RemoveRows {
        block: "bonds".into(),
        rows: vec![2, 0]
    }));
    assert!(refused(Edit::RemoveRows {
        block: "bonds".into(),
        rows: vec![3]
    }));
}

fn with_species(numbers: &[Idx], x: &[F]) -> Frame {
    let mut frame = Frame::new();
    frame.insert(
        "atoms",
        block(&[("atomic_number", uints(numbers)), ("x", floats(x))]),
    );
    frame
}

#[test]
fn frame_change_moves_positions_when_only_coordinates_differ() {
    let a = with_species(&[6, 8], &[0.0, 1.0]);
    let b = with_species(&[6, 8], &[0.5, 1.5]);
    let change = FrameChange::between(&a, &b);
    assert_eq!(
        (change.kind, change.stage),
        (ChangeKind::Positions, ChangeStage::Unchanged)
    );
}

#[test]
fn frame_change_rebuilds_on_count_species_or_cell() {
    let a = with_species(&[6, 8], &[0.0, 1.0]);
    let more = with_species(&[6, 8, 1], &[0.0, 1.0, 2.0]);
    let change = FrameChange::between(&a, &more);
    assert_eq!(
        (change.kind, change.stage),
        (ChangeKind::Full, ChangeStage::Atoms)
    );
    assert_eq!(change.reason, "atom count changed: 2 -> 3");

    let swapped = with_species(&[8, 6], &[0.0, 1.0]);
    let change = FrameChange::between(&a, &swapped);
    assert_eq!(
        (change.kind, change.stage),
        (ChangeKind::Full, ChangeStage::Species)
    );

    let mut boxed = a.clone();
    boxed.simbox = Some(SimBox::new(Cell::Lengths([5.0; 3]), [0.0; 3], [true; 3]).unwrap());
    let change = FrameChange::between(&a, &boxed);
    assert_eq!(
        (change.kind, change.stage),
        (ChangeKind::Full, ChangeStage::Cell)
    );
    let mut bigger = a.clone();
    bigger.simbox = Some(SimBox::new(Cell::Lengths([6.0; 3]), [0.0; 3], [true; 3]).unwrap());
    let change = FrameChange::between(&boxed, &bigger);
    assert_eq!(change.reason, "box matrix changed");

    assert_eq!(FrameChange::between_cells(&boxed, &boxed), None);
    assert_eq!(FrameChange::between_cells(&a, &a), None);
    let cell = FrameChange::between_cells(&boxed, &bigger).unwrap();
    assert_eq!(
        (cell.kind, cell.stage),
        (ChangeKind::Full, ChangeStage::Cell)
    );

    let mut missing = Frame::new();
    missing.insert("bonds", Block::new());
    let change = FrameChange::between(&a, &missing);
    assert_eq!(
        (change.kind, change.stage),
        (ChangeKind::Full, ChangeStage::Atoms)
    );
}

#[test]
fn frame_change_tells_rewired_bonds_from_new_ones() {
    let frame = chain();
    let mut rewired = frame.clone();
    rewired.insert(
        "bonds",
        block(&[("atomi", uints(&[0, 1, 0])), ("atomj", uints(&[1, 2, 3]))]),
    );
    let change = FrameChange::between(&frame, &rewired);
    assert_eq!(
        (change.kind, change.stage),
        (ChangeKind::Bonds, ChangeStage::Bonds)
    );

    let mut fewer = frame.clone();
    fewer.insert(
        "bonds",
        block(&[("atomi", uints(&[0])), ("atomj", uints(&[1]))]),
    );
    let change = FrameChange::between(&frame, &fewer);
    assert_eq!(
        (change.kind, change.reason.as_str()),
        (ChangeKind::Full, "bond count changed: 3 -> 1")
    );

    let mut none = frame.clone();
    none.insert("bonds", Block::new());
    let change = FrameChange::between(&frame, &none);
    assert_eq!(
        (change.kind, change.stage),
        (ChangeKind::Full, ChangeStage::Bonds)
    );

    let mut typed = frame.clone();
    typed.insert(
        "bonds",
        block(&[
            ("atomi", uints(&[0, 1, 2])),
            ("atomj", uints(&[1, 2, 3])),
            ("bond_type", uints(&[1, 2, 1])),
        ]),
    );
    let change = FrameChange::between(&frame, &typed);
    assert_eq!(change.kind, ChangeKind::Bonds);
    assert_eq!(
        FrameChange::between(&typed, &typed).kind,
        ChangeKind::Positions
    );
}

#[test]
fn frame_change_reads_species_from_element_symbols_too() {
    let symbols = |s: &[&str]| -> Column {
        Array1::from_vec(s.iter().map(|v| v.to_string()).collect::<Vec<_>>())
            .into_dyn()
            .into()
    };
    let mut a = Frame::new();
    a.insert("atoms", block(&[("element", symbols(&["C", "O"]))]));
    let mut b = Frame::new();
    b.insert("atoms", block(&[("element", symbols(&["C", "N"]))]));
    assert_eq!(FrameChange::between(&a, &b).stage, ChangeStage::Species);
    assert_eq!(FrameChange::between(&a, &a).kind, ChangeKind::Positions);
}
