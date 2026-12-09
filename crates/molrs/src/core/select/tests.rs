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
fn within_without_a_box_matches_every_pairwise_distance() {
    // A small reference cluster among points scattered far beyond it, some
    // just inside and just outside the radius: the result must equal the
    // all-pairs answer.
    let mut seed = 0x9e37_79b9_u32;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        F::from(seed) / F::from(u32::MAX)
    };
    let n = 2000;
    let (mut x, mut y, mut z) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..n {
        let (span, offset) = if i < 5 { (2.0, 9.0) } else { (40.0, -10.0) };
        x.push(offset + next() * span);
        y.push(offset + next() * span);
        z.push(offset + next() * span);
    }
    let radius: F = 3.5;
    let expected: Vec<bool> = (0..n)
        .map(|i| {
            (0..5).any(|j| {
                let d2 = (x[i] - x[j]).powi(2) + (y[i] - y[j]).powi(2) + (z[i] - z[j]).powi(2);
                d2 <= radius * radius
            })
        })
        .collect();
    assert!(expected.iter().filter(|&&b| b).count() > 5);
    let mut atoms = Block::new();
    for (key, values) in [("x", x), ("y", y), ("z", z)] {
        atoms
            .insert(key, Array1::from_vec(values).into_dyn(), None)
            .unwrap();
    }
    let mut frame = Frame::new();
    frame.insert("atoms", atoms);
    let near = Selection::parse("within 3.5 of index 0:4").unwrap();
    assert_eq!(near.mask(&frame, &HashMap::new()).unwrap(), expected);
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
