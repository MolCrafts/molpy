use ndarray::Array1;

use super::*;
use crate::core::{Cell, Column, Frame, MolRsError, SimBox};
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

/// Carbons at `x` on the x axis (y = z = 0).
fn carbons_at(x: &[F]) -> Frame {
    let n = x.len();
    let mut frame = Frame::new();
    frame.insert(
        "atoms",
        block(&[
            ("atomic_number", uints(&vec![6; n])),
            ("x", floats(x)),
            ("y", floats(&vec![0.0; n])),
            ("z", floats(&vec![0.0; n])),
        ]),
    );
    frame
}

#[test]
fn occupancy_rebuilds_molpack_growth_both_ways() {
    // Four atoms parked at the origin, then two of them placed.
    let before = carbons_at(&[1.4, 2.8, 0.0, 0.0, 0.0, 0.0]);
    let after = carbons_at(&[1.4, 2.8, 4.2, 5.6, 0.0, 0.0]);
    assert_eq!(
        FrameChange::between(&before, &after).kind,
        ChangeKind::Positions
    );
    let forward = FrameChange::between(&before, &after).with_occupancy(&before, &after);
    assert_eq!(
        forward,
        FrameChange {
            kind: ChangeKind::Full,
            stage: ChangeStage::Atoms,
            reason: "occupancy changed: 2 -> 4".into(),
        }
    );
    let reverse = FrameChange::between(&after, &before).with_occupancy(&after, &before);
    assert_eq!(reverse.reason, "occupancy changed: 4 -> 2");

    // One atom at the origin is real: 3 -> 3 occupied, positions only.
    let one = carbons_at(&[1.4, 2.8, 0.0]);
    let moved = carbons_at(&[1.5, 2.9, 0.0]);
    let change = FrameChange::between(&one, &moved).with_occupancy(&one, &moved);
    assert_eq!(change.kind, ChangeKind::Positions);
    // Two parked -> one parked: 1 -> 3 occupied.
    let two = carbons_at(&[1.4, 0.0, 0.0]);
    let change = FrameChange::between(&two, &one).with_occupancy(&two, &one);
    assert_eq!(change.reason, "occupancy changed: 1 -> 3");
}

#[test]
fn occupancy_keeps_a_full_verdict_rewires_to_full_and_needs_coordinates() {
    let before = carbons_at(&[1.4, 0.0, 0.0]);
    let after = carbons_at(&[1.4, 2.8, 4.2]);
    // An earlier full verdict stands with its own reason.
    let more = carbons_at(&[1.4, 0.0, 0.0, 0.0]);
    let change = FrameChange::between(&before, &more).with_occupancy(&before, &more);
    assert_eq!(change.reason, "atom count changed: 3 -> 4");
    // Rewired bonds plus growth: a full rebuild.
    let bonded = |frame: &Frame, j: Idx| {
        let mut frame = frame.clone();
        frame.insert(
            "bonds",
            block(&[("atomi", uints(&[0])), ("atomj", uints(&[j]))]),
        );
        frame
    };
    let (a, b) = (bonded(&before, 1), bonded(&after, 2));
    assert_eq!(FrameChange::between(&a, &b).kind, ChangeKind::Bonds);
    let change = FrameChange::between(&a, &b).with_occupancy(&a, &b);
    assert_eq!(
        (change.kind, change.stage, change.reason.as_str()),
        (
            ChangeKind::Full,
            ChangeStage::Atoms,
            "occupancy changed: 1 -> 3"
        )
    );
    // Without x/y/z on either side there is nothing to count.
    let flat = with_species(&[6, 6, 6], &[1.4, 0.0, 0.0]);
    let change = FrameChange::between(&flat, &after).with_occupancy(&flat, &after);
    assert_eq!(change.kind, ChangeKind::Positions);
}

#[test]
fn revisions_decide_the_blocks_after_the_box_and_the_counts() {
    let a = carbons_at(&[0.0, 1.0, 2.0]);
    // Species differ on purpose: the revisions vouch for every block but
    // `atoms`, so the species are never compared.
    let mut b = carbons_at(&[0.5, 1.5, 2.5]);
    b.get_mut("atoms")
        .unwrap()
        .insert("atomic_number", uints(&[8, 1, 1]), None)
        .unwrap();
    let quiet = FrameChange::between_revisions(
        &a,
        &b,
        &[("atoms", 4), ("bonds", 1)],
        &[("bonds", 1), ("atoms", 5)],
    );
    assert_eq!(
        quiet,
        FrameChange {
            kind: ChangeKind::Positions,
            stage: ChangeStage::Unchanged,
            reason: "store index: topology blocks unchanged; only atoms updated".into(),
        }
    );

    let full = |prev: &[(&str, u64)], next: &[(&str, u64)]| {
        let change = FrameChange::between_revisions(&a, &b, prev, next);
        assert_eq!(change.kind, ChangeKind::Full);
        (change.stage, change.reason)
    };
    assert_eq!(
        full(&[("atoms", 4), ("bonds", 1)], &[("atoms", 5), ("bonds", 2)]),
        (
            ChangeStage::Revisions,
            "store index: bonds block updated (1 -> 2)".into()
        )
    );
    assert_eq!(
        full(&[("atoms", 0)], &[("atoms", 1), ("angles", 0)]),
        (
            ChangeStage::Revisions,
            "store index: block set changed".into()
        )
    );
    assert_eq!(
        full(
            &[("atoms", 0), ("angles", 0)],
            &[("atoms", 1), ("bonds", 0)]
        ),
        (
            ChangeStage::Revisions,
            "store index: bonds block appeared".into()
        )
    );
}

#[test]
fn revisions_still_check_the_box_the_atoms_and_the_occupancy() {
    let revisions: &[(&str, u64)] = &[("atoms", 0)];
    let a = carbons_at(&[1.4, 0.0, 0.0]);
    let decide = |prev: &Frame, next: &Frame| {
        let change = FrameChange::between_revisions(prev, next, revisions, revisions);
        (change.kind, change.stage, change.reason)
    };

    let mut boxed = a.clone();
    boxed.simbox = Some(SimBox::new(Cell::Lengths([5.0; 3]), [0.0; 3], [true; 3]).unwrap());
    assert_eq!(
        decide(&a, &boxed),
        (
            ChangeKind::Full,
            ChangeStage::Cell,
            "box presence changed".into()
        )
    );
    assert_eq!(
        decide(&a, &Frame::new()),
        (
            ChangeKind::Full,
            ChangeStage::Atoms,
            "an atoms block is missing".into()
        )
    );
    assert_eq!(
        decide(&a, &carbons_at(&[1.4, 2.8])),
        (
            ChangeKind::Full,
            ChangeStage::Atoms,
            "atom count changed: 3 -> 2".into()
        )
    );
    // The occupancy is not a block revision: molpack growth keeps the
    // count, so a quiet index still rebuilds it.
    let grown = carbons_at(&[1.4, 2.8, 4.2]);
    let change =
        FrameChange::between_revisions(&a, &grown, revisions, revisions).with_occupancy(&a, &grown);
    assert_eq!(
        (change.kind, change.stage, change.reason.as_str()),
        (
            ChangeKind::Full,
            ChangeStage::Atoms,
            "occupancy changed: 1 -> 3"
        )
    );
}

fn column_numbers(block: &Block, key: &str) -> Vec<F> {
    block.get(key).unwrap().to_numbers().unwrap()
}

fn ints(values: &[crate::op::I]) -> Column {
    Array1::from_vec(values.to_vec()).into_dyn().into()
}

fn strings(values: &[&str]) -> Column {
    Array1::from_iter(values.iter().map(|s| s.to_string()))
        .into_dyn()
        .into()
}

#[test]
fn with_trajectory_puts_each_coordinate_on_the_topology_row_of_its_id() {
    // A LAMMPS data file keeps file order (ids 3, 1, 2); the DCD frame is in
    // id order 1, 2, 3.
    let topology = block(&[
        ("id", uints(&[3, 1, 2])),
        ("element", strings(&["C", "O", "H"])),
    ]);
    let trajectory = block(&[
        ("id", uints(&[1, 2, 3])),
        ("x", floats(&[0.0, 0.1, 0.2])),
        ("y", floats(&[0.0, 0.2, 0.4])),
        ("z", floats(&[0.0, 0.3, 0.6])),
    ]);
    let out = with_trajectory(&topology, &trajectory).unwrap();
    assert_eq!(column_numbers(&out, "id"), [3.0, 1.0, 2.0]);
    assert_eq!(column_numbers(&out, "x"), [0.2, 0.0, 0.1]);
    assert_eq!(column_numbers(&out, "y"), [0.4, 0.0, 0.2]);
    assert_eq!(column_numbers(&out, "z"), [0.6, 0.0, 0.3]);
    let element = out.get("element").and_then(|c| c.get::<String>()).unwrap();
    assert_eq!(element.iter().collect::<Vec<_>>(), ["C", "O", "H"]);
    assert_eq!(
        out.keys().collect::<Vec<_>>(),
        ["id", "element", "x", "y", "z"]
    );
}

#[test]
fn with_trajectory_takes_per_frame_columns_from_the_trajectory_only() {
    let topology = block(&[
        ("id", uints(&[1, 2])),
        ("element", strings(&["C", "O"])),
        ("x", floats(&[-1.0, -1.0])),
        ("ix", ints(&[0, 0])),
        ("mass", floats(&[12.0, 16.0])),
    ]);
    let trajectory = block(&[
        ("id", uints(&[2, 1])),
        ("element", strings(&["X", "X"])),
        ("x", floats(&[2.0, 1.0])),
        ("xu", floats(&[12.0, 11.0])),
        ("vx", floats(&[0.2, 0.1])),
        ("fx", floats(&[-0.2, -0.1])),
        ("ix", ints(&[1, -1])),
        ("charge", floats(&[-0.5, 0.5])),
    ]);
    let out = with_trajectory(&topology, &trajectory).unwrap();
    // Per frame: from the aligned trajectory, image flags included.
    assert_eq!(column_numbers(&out, "x"), [1.0, 2.0]);
    assert_eq!(column_numbers(&out, "xu"), [11.0, 12.0]);
    assert_eq!(column_numbers(&out, "vx"), [0.1, 0.2]);
    assert_eq!(column_numbers(&out, "fx"), [-0.1, -0.2]);
    assert_eq!(column_numbers(&out, "ix"), [-1.0, 1.0]);
    // Everything else: the topology's where it has it, else the trajectory's.
    let element = out.get("element").and_then(|c| c.get::<String>()).unwrap();
    assert_eq!(element.iter().collect::<Vec<_>>(), ["C", "O"]);
    assert_eq!(column_numbers(&out, "id"), [1.0, 2.0]);
    assert_eq!(column_numbers(&out, "mass"), [12.0, 16.0]);
    assert_eq!(column_numbers(&out, "charge"), [0.5, -0.5]);
}

#[test]
fn with_trajectory_aligns_an_id_less_trajectory_in_increasing_id_order() {
    let topology = block(&[("id", uints(&[201, 203, 202, 204]))]);
    let trajectory = block(&[("x", floats(&[10.0, 20.0, 30.0, 40.0]))]);
    let out = with_trajectory(&topology, &trajectory).unwrap();
    assert_eq!(column_numbers(&out, "x"), [10.0, 30.0, 20.0, 40.0]);

    // Neither side has ids: rows correspond as they are.
    let bare = block(&[("element", strings(&["C", "N", "O", "H"]))]);
    let out = with_trajectory(&bare, &trajectory).unwrap();
    assert_eq!(column_numbers(&out, "x"), [10.0, 20.0, 30.0, 40.0]);
}

#[test]
fn with_trajectory_refuses_what_the_alignment_refuses() {
    let coords = |ids: &[Idx]| block(&[("id", uints(ids)), ("x", floats(&vec![0.0; ids.len()]))]);
    let cases = [
        (coords(&[1, 1, 2]), coords(&[1, 2, 3]), "duplicate id"),
        (
            coords(&[1, 2, 3]),
            coords(&[1, 2, 9]),
            "missing from the reference",
        ),
        (coords(&[1, 2, 3]), coords(&[1, 2, 2]), "not a permutation"),
        (
            coords(&[1, 2, 3]),
            coords(&[1, 2]),
            "cannot align 2 rows onto 3",
        ),
    ];
    for (topology, trajectory, message) in cases {
        let err = with_trajectory(&topology, &trajectory).unwrap_err();
        assert!(matches!(err, MolRsError::Validation { .. }), "{err}");
        assert!(err.to_string().contains(message), "{message}: {err}");
    }
}

#[test]
fn per_frame_keys_are_the_coordinate_velocity_force_and_image_groups() {
    for key in keys::COORDS
        .into_iter()
        .chain(keys::VELOCITIES)
        .chain(keys::FORCES)
        .chain(keys::IMAGES)
        .chain(["xu", "yu", "zu"])
    {
        assert!(PER_FRAME_KEYS.contains(&key), "{key}");
    }
    assert_eq!(PER_FRAME_KEYS.len(), 15);
}
