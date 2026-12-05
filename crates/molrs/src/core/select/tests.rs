use std::collections::HashMap;

use ndarray::Array1;
use serde_json::Value as Json;

use super::*;
use crate::core::{Block, Cell, SimBox};
use crate::op::Idx;

/// The goldens every binding checks (`cases.json`).
const CASES: &str = include_str!("cases.json");

/// Columns the fixture stores unsigned; every other number is a float.
const UINT_COLUMNS: &[&str] = &["res_id", "mol_id", "atomi", "atomj"];

fn block(columns: &serde_json::Map<String, Json>) -> Block {
    let mut block = Block::new();
    for (name, values) in columns {
        let values = values.as_array().expect("a column is a list");
        if values[0].is_string() {
            let text: Vec<String> = values
                .iter()
                .map(|v| v.as_str().unwrap().to_string())
                .collect();
            block
                .insert(name, Array1::from_vec(text).into_dyn(), None)
                .unwrap();
        } else if UINT_COLUMNS.contains(&name.as_str()) {
            let ids: Vec<Idx> = values.iter().map(|v| v.as_u64().unwrap()).collect();
            block
                .insert(name, Array1::from_vec(ids).into_dyn(), None)
                .unwrap();
        } else {
            let nums: Vec<F> = values.iter().map(|v| v.as_f64().unwrap()).collect();
            block
                .insert(name, Array1::from_vec(nums).into_dyn(), None)
                .unwrap();
        }
    }
    block
}

fn fixture() -> (Json, Frame) {
    let cases: Json = serde_json::from_str(CASES).unwrap();
    let mut frame = Frame::new();
    frame.insert("atoms", block(cases["atoms"].as_object().unwrap()));
    frame.insert("bonds", block(cases["bonds"].as_object().unwrap()));
    (cases, frame)
}

fn indices(mask: &[bool]) -> Vec<u64> {
    (0..mask.len())
        .filter(|&i| mask[i])
        .map(|i| i as u64)
        .collect()
}

#[test]
fn every_golden_selection_picks_its_rows() {
    let (cases, frame) = fixture();
    for case in cases["selections"].as_array().unwrap() {
        let text = case["expression"].as_str().unwrap();
        let want: Vec<u64> = case["indices"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap())
            .collect();
        let mask = Selection::parse(text)
            .and_then(|s| s.mask(&frame, &HashMap::new()))
            .unwrap_or_else(|e| panic!("{text}: {e}"));
        assert_eq!(indices(&mask), want, "{text}");
    }
}

#[test]
fn every_golden_formula_yields_its_values() {
    let (cases, frame) = fixture();
    for case in cases["formulas"].as_array().unwrap() {
        let text = case["expression"].as_str().unwrap();
        let got = Formula::parse(text).unwrap().values(&frame).unwrap();
        let want: Vec<F> = case["values"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        assert_eq!(got.len(), want.len(), "{text}");
        for (g, w) in got.iter().zip(&want) {
            assert!((g - w).abs() < 1e-12, "{text}: {got:?}");
        }
    }
}

#[test]
fn every_golden_error_points_at_its_span() {
    let (cases, frame) = fixture();
    for case in cases["errors"].as_array().unwrap() {
        let text = case["expression"].as_str().unwrap();
        let span: Vec<usize> = case["span"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .collect();
        let err = Selection::parse(text)
            .and_then(|s| s.mask(&frame, &HashMap::new()))
            .expect_err(text);
        assert_eq!(err.span, span[0]..span[1], "{text}: {err}");
    }
}

#[test]
fn named_masks_are_supplied_by_the_caller() {
    let (_, frame) = fixture();
    let pocket = vec![false, false, false, false, true, false, false, true];
    let named = HashMap::from([("pocket".to_string(), pocket)]);
    let mask = Selection::parse("$pocket and element O")
        .unwrap()
        .mask(&frame, &named)
        .unwrap();
    assert_eq!(indices(&mask), [7]);
    let short = HashMap::from([("pocket".to_string(), vec![true])]);
    assert!(
        Selection::parse("$pocket")
            .unwrap()
            .mask(&frame, &short)
            .is_err()
    );
}

#[test]
fn null_cells_never_match() {
    let mut atoms = Block::new();
    let names: Vec<String> = ["CA", "CA"].map(String::from).to_vec();
    atoms
        .insert(
            "name",
            Array1::from_vec(names).into_dyn(),
            Some(vec![true, false]),
        )
        .unwrap();
    atoms
        .insert(
            "q",
            Array1::from_vec(vec![1.0, 1.0]).into_dyn(),
            Some(vec![false, true]),
        )
        .unwrap();
    let mut frame = Frame::new();
    frame.insert("atoms", atoms);
    let mask = |text: &str| {
        Selection::parse(text)
            .unwrap()
            .mask(&frame, &HashMap::new())
            .unwrap()
    };
    assert_eq!(mask("name CA"), [true, false]);
    assert_eq!(mask("name != \"XX\""), [true, false]);
    assert_eq!(mask("q == 1"), [false, true]);
    assert_eq!(mask("q != 2"), [false, true]);
}

#[test]
fn within_uses_the_minimum_image_in_a_periodic_box() {
    let mut atoms = Block::new();
    atoms
        .insert("x", Array1::from_vec(vec![0.5, 9.5, 5.0]).into_dyn(), None)
        .unwrap();
    atoms
        .insert("y", Array1::from_vec(vec![0.0; 3]).into_dyn(), None)
        .unwrap();
    atoms
        .insert("z", Array1::from_vec(vec![0.0; 3]).into_dyn(), None)
        .unwrap();
    let mut frame = Frame::new();
    frame.insert("atoms", atoms);
    let near_first = Selection::parse("within 1.5 of index 0").unwrap();
    assert_eq!(
        near_first.mask(&frame, &HashMap::new()).unwrap(),
        [true, false, false]
    );
    frame.simbox = Some(SimBox::new(Cell::Lengths([10.0; 3]), [0.0; 3], [true; 3]).unwrap());
    assert_eq!(
        near_first.mask(&frame, &HashMap::new()).unwrap(),
        [true, true, false]
    );
}

#[test]
fn a_frame_without_atoms_selects_nothing() {
    let frame = Frame::new();
    assert!(
        Selection::parse("name CA")
            .unwrap()
            .mask(&frame, &HashMap::new())
            .unwrap()
            .is_empty()
    );
    assert!(
        Formula::parse("x")
            .unwrap()
            .values(&frame)
            .unwrap()
            .is_empty()
    );
}

#[test]
fn a_boolean_column_is_a_condition_and_text_is_no_formula() {
    let mut atoms = Block::new();
    atoms
        .insert(
            "is_aromatic",
            Array1::from_vec(vec![true, false]).into_dyn(),
            None,
        )
        .unwrap();
    atoms
        .insert(
            "name",
            Array1::from_vec(vec!["A".to_string(), "B".into()]).into_dyn(),
            None,
        )
        .unwrap();
    let mut frame = Frame::new();
    frame.insert("atoms", atoms);
    let flag = Selection::parse("is_aromatic").unwrap();
    assert_eq!(flag.mask(&frame, &HashMap::new()).unwrap(), [true, false]);
    assert_eq!(
        Selection::parse("is_aromatic 0")
            .unwrap()
            .mask(&frame, &HashMap::new())
            .unwrap(),
        [false, true]
    );
    assert!(
        Selection::parse("name")
            .unwrap()
            .mask(&frame, &HashMap::new())
            .is_err()
    );
    assert!(Formula::parse("name").unwrap().values(&frame).is_err());
}
