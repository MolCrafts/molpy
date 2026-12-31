use ndarray::{Array1, Array2, array};

use super::*;
use crate::core::{Block, Cell};

fn pairs(bonds: &PerceivedBonds) -> Vec<(usize, usize)> {
    bonds
        .i
        .iter()
        .copied()
        .zip(bonds.j.iter().copied())
        .collect()
}

#[test]
fn a_distance_rule_bonds_pairs_within_its_cutoff() {
    let positions = array![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.5, 0.0, 0.0]];
    let bonds = BondPerception::new(BondRule::Distance { cutoff: 1.6 })
        .perceive(positions.view(), None, None)
        .unwrap();
    assert_eq!(pairs(&bonds), [(0, 1), (1, 2)]);
    assert_eq!(bonds.image, None);
}

#[test]
fn atoms_closer_than_the_minimum_distance_are_not_bonded() {
    let positions = array![[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [1.2, 0.0, 0.0]];
    let bonds = BondPerception::new(BondRule::Distance { cutoff: 1.5 })
        .perceive(positions.view(), None, None)
        .unwrap();
    assert_eq!(pairs(&bonds), [(0, 2), (1, 2)]);
}

#[test]
fn a_covalent_rule_scales_the_summed_radii() {
    // C–C at 1.54 Å is within 1.2 × (0.76 + 0.76) = 1.82 Å; at 2.0 Å it is not.
    let r = F::from(Element::C.covalent_radius());
    assert!((1.54..2.0).contains(&(2.4 * r)));
    let positions = array![[0.0, 0.0, 0.0], [1.54, 0.0, 0.0], [3.54, 0.0, 0.0]];
    let species = [Element::C; 3];
    let bonds = BondPerception::new(BondRule::Covalent { tolerance: 1.2 })
        .perceive(positions.view(), Some(&species), None)
        .unwrap();
    assert_eq!(pairs(&bonds), [(0, 1)]);
}

#[test]
fn a_pair_window_bonds_only_its_species_within_its_range() {
    // Ti at the origin; O at 1.95 Å (in the window), O at 2.5 Å (past it);
    // a second Ti at 1.95 Å from the first O has no Ti–Ti window.
    let positions = array![
        [0.0, 0.0, 0.0],
        [1.95, 0.0, 0.0],
        [0.0, 2.5, 0.0],
        [3.9, 0.0, 0.0]
    ];
    let species = [Element::Ti, Element::O, Element::O, Element::Ti];
    let rule = BondRule::Pairs(vec![PairWindow {
        a: Element::O,
        b: Element::Ti,
        min: 1.8,
        max: 2.1,
    }]);
    let bonds = BondPerception::new(rule)
        .perceive(positions.view(), Some(&species), None)
        .unwrap();
    assert_eq!(pairs(&bonds), [(0, 1), (1, 3)]);
}

#[test]
fn a_periodic_box_bonds_through_the_minimum_image() {
    let positions = array![[0.5, 5.0, 5.0], [9.5, 5.0, 5.0]];
    let bx = SimBox::new(Cell::Lengths([10.0; 3]), [0.0; 3], [true; 3]).unwrap();
    let rule = BondPerception::new(BondRule::Distance { cutoff: 1.5 });
    let bonds = rule.perceive(positions.view(), None, Some(&bx)).unwrap();
    assert_eq!(pairs(&bonds), [(0, 1)]);
    assert_eq!(bonds.image, None);
    assert!(
        rule.perceive(positions.view(), None, None)
            .unwrap()
            .i
            .is_empty()
    );
}

#[test]
fn a_cell_too_thin_for_the_minimum_image_bonds_through_each_image() {
    // Cubic SrTiO3-like cell, a = 3.9 Å: the O on the bottom face is 1.95 Å
    // from the Ti both below and, through the image one cell up, above.
    let positions = array![[1.95, 1.95, 1.95], [1.95, 1.95, 0.0]];
    let species = [Element::Ti, Element::O];
    let bx = SimBox::new(Cell::Lengths([3.9; 3]), [0.0; 3], [true; 3]).unwrap();
    let rule = BondRule::Pairs(vec![PairWindow {
        a: Element::Ti,
        b: Element::O,
        min: 0.0,
        max: 2.0,
    }]);
    let bonds = BondPerception::new(rule)
        .perceive(positions.view(), Some(&species), Some(&bx))
        .unwrap();
    assert_eq!(pairs(&bonds), [(0, 1), (0, 1)]);
    assert_eq!(bonds.image, Some(vec![[0, 0, 0], [0, 0, 1]]));
}

#[test]
fn species_rules_refuse_missing_or_mismatched_species() {
    let positions = Array2::<F>::zeros((2, 3));
    let rule = BondPerception::new(BondRule::Covalent { tolerance: 1.2 });
    assert!(rule.perceive(positions.view(), None, None).is_err());
    assert!(
        rule.perceive(positions.view(), Some(&[Element::C]), None)
            .unwrap_err()
            .to_string()
            .contains("1 species for 2 atoms")
    );
    let bad = BondPerception::new(BondRule::Distance { cutoff: -1.0 });
    assert!(bad.perceive(positions.view(), None, None).is_err());
}

#[test]
fn a_frame_supplies_positions_species_and_box() {
    let mut atoms = Block::new();
    for (key, values) in [
        ("x", [0.0, 0.96, -0.24]),
        ("y", [0.0, 0.0, 0.93]),
        ("z", [0.0; 3]),
    ] {
        atoms
            .insert(key, Array1::from_vec(values.to_vec()).into_dyn(), None)
            .unwrap();
    }
    let mut frame = Frame::new();
    frame.insert("atoms", atoms.clone());
    let covalent = BondPerception::new(BondRule::Covalent { tolerance: 1.2 });
    assert!(
        covalent
            .perceive_frame(&frame)
            .unwrap_err()
            .to_string()
            .contains("atomic_number")
    );
    atoms
        .insert(
            "atomic_number",
            Array1::from_vec(vec![8_u64, 1, 1]).into_dyn(),
            None,
        )
        .unwrap();
    frame.insert("atoms", atoms);
    assert_eq!(
        pairs(&covalent.perceive_frame(&frame).unwrap()),
        [(0, 1), (0, 2)]
    );
}
