use super::*;
use crate::compute::Compute;
use crate::core::{Cell, SimBox};
use ndarray::{Array2, Array3, array};
use std::f64::consts::{FRAC_PI_2, PI};

const BONDS: [[usize; 2]; 5] = [[0, 1], [1, 2], [1, 3], [2, 4], [2, 5]];
fn branched() -> BatOrderResult {
    BatOrder
        .compute(BatOrderInput {
            bonds: &BONDS,
            masses: array![16., 12., 12., 1., 1., 1.].view(),
            initial_atom: None,
        })
        .unwrap()
}

#[test]
fn growing_pass_and_reversed_central_bond() {
    let order = branched();
    assert_eq!(order.root(), [0, 1, 2]);
    assert_eq!(
        order.placements(),
        &[[4, 2, 1, 0], [5, 2, 1, 0], [3, 1, 2, 4]]
    );
    assert_eq!(order.primary(), &[0, 0, 0]);
    let tied = BatOrder
        .compute(BatOrderInput {
            bonds: &BONDS,
            masses: ndarray::ArrayView1::from(&[1.; 6]),
            initial_atom: None,
        })
        .unwrap();
    assert_eq!(tied.root(), [5, 2, 1]);
}

#[test]
fn signed_torsions_and_edits() {
    let order = &branched();
    let positions = array![[
        [0., 0., 0.],
        [0., 0., 1.],
        [1., 0., 1.],
        [0., 1., 1.],
        [1., 1., 1.],
        [1., -1., 1.]
    ]];
    let mut rows = Bat
        .compute(BatInput {
            order,
            positions: positions.view(),
            boxes: None,
        })
        .unwrap()
        .coordinates;
    let decode = |rows: &Array2<f64>| {
        BatCartesian
            .compute(BatCartesianInput {
                order,
                coordinates: rows.view(),
            })
            .unwrap()
            .positions
    };
    assert_eq!(
        rows.row(0).to_vec(),
        [
            0., 0., 0., 0., 0., 0., 1., 1., FRAC_PI_2, 1., 1., 1., FRAC_PI_2, FRAC_PI_2, FRAC_PI_2,
            FRAC_PI_2, -PI, -FRAC_PI_2
        ]
    );
    assert!((decode(&rows) - &positions).iter().all(|x| x.abs() < 1e-12));
    rows[[0, 16]] += FRAC_PI_2;
    let single = decode(&rows);
    assert!((single[[0, 5, 2]] - 0.).abs() < 1e-12);
    for i in [3, 4] {
        assert!((single[[0, i, 1]] - 1.).abs() < 1e-12);
    }
    rows[[0, 16]] -= FRAC_PI_2;
    rows[[0, 15]] += FRAC_PI_2;
    let rotated = decode(&rows);
    assert!((rotated[[0, 4, 2]] - 2.).abs() < 1e-12);
    assert!(rotated[[0, 5, 2]].abs() < 1e-12);
    assert!((rotated[[0, 3, 1]] - 1.).abs() < 1e-12);
}

#[test]
fn terminal_edit_must_define_a_plane() {
    let order = &branched();
    let floor = f64::EPSILON.sqrt();
    let decode = |length, angle| {
        let mut rows = Array2::ones((1, 18));
        rows[[0, 11]] = length;
        rows[[0, 14]] = angle;
        BatCartesian.compute(BatCartesianInput {
            order,
            coordinates: rows.view(),
        })
    };
    assert!(decode(0.5 * floor, FRAC_PI_2).is_err());
    assert!(decode(1., 0.5 * floor).is_err());
    let xyz = decode(2. * floor, FRAC_PI_2).unwrap().positions;
    Bat.compute(BatInput {
        order,
        positions: xyz.view(),
        boxes: None,
    })
    .unwrap();
}

#[test]
fn root_translation_rounds_once() {
    let order = BatOrder
        .compute(BatOrderInput {
            bonds: &BONDS[..2],
            masses: array![16., 12., 1.].view(),
            initial_atom: None,
        })
        .unwrap();
    // At 2^53 the spacing is 2. Both bonds contribute 2.75 along z.
    let z = 2_f64.powi(53);
    let rows = array![[0., 0., z, 0., 0., 0., 2.75, 5.5, 2. * PI / 3.]];
    let result = BatCartesian
        .compute(BatCartesianInput {
            order: &order,
            coordinates: rows.view(),
        })
        .unwrap();
    assert_eq!(result.positions[[0, 2, 2]] - z, 6.);
}

#[test]
fn translated_triatomic_root_across_a_face() {
    let order = &BatOrder
        .compute(BatOrderInput {
            bonds: &BONDS[..2],
            masses: array![16., 12., 1.].view(),
            initial_atom: None,
        })
        .unwrap();
    let cell = SimBox::new(Cell::Lengths([8.; 3]), [0.; 3], [true; 3]).unwrap();
    let positions = array![
        [[7., 1., 1.], [0., 1., 1.], [0., 2., 1.]],
        [[1., 2., 3.], [2., 2., 3.], [2., 3., 3.]]
    ];
    let rows = Bat
        .compute(BatInput {
            order,
            positions: positions.view(),
            boxes: Some(&[cell.clone(), cell]),
        })
        .unwrap()
        .coordinates;
    assert_eq!(
        rows.row(0).to_vec(),
        [7., 1., 1., 0., FRAC_PI_2, FRAC_PI_2, 1., 1., FRAC_PI_2]
    );
    for i in 3..9 {
        assert_eq!(rows[[0, i]], rows[[1, i]]);
    }
    let xyz = BatCartesian
        .compute(BatCartesianInput {
            order,
            coordinates: rows.view(),
        })
        .unwrap()
        .positions;
    let mut whole = positions;
    for i in [1, 2] {
        whole[[0, i, 0]] += 8.;
    }
    assert!((xyz - whole).iter().all(|x| x.abs() < 1e-12));
}

#[test]
fn malformed_topology() {
    let masses = array![1., 2., 3., 4.];
    for bonds in [
        &[[0, 1], [1, 2], [2, 4]][..],
        &[[0, 1], [1, 2], [2, 3], [3, 2]],
        &[[0, 1], [2, 3]],
        &[[0, 1], [1, 2], [2, 3], [3, 0]],
        &[[0, 1], [0, 2], [0, 3]],
        &[[0, 0], [0, 1], [1, 2], [2, 3]],
    ] {
        assert!(
            BatOrder
                .compute(BatOrderInput {
                    bonds,
                    masses: masses.view(),
                    initial_atom: None
                })
                .is_err()
        );
    }
    let chain = [[0, 1], [1, 2], [2, 3]];
    for initial_atom in [Some(2), Some(4)] {
        assert!(
            BatOrder
                .compute(BatOrderInput {
                    bonds: &chain,
                    masses: masses.view(),
                    initial_atom
                })
                .is_err()
        );
    }
    assert!(
        BatOrder
            .compute(BatOrderInput {
                bonds: &chain,
                masses: array![1., 2., 3., f64::NAN].view(),
                initial_atom: None
            })
            .is_err()
    );
}

#[test]
fn invalid_geometry() {
    let order = &branched();
    for positions in [
        Array3::zeros((1, 6, 3)),
        Array3::zeros((1, 5, 3)),
        Array3::from_shape_fn((1, 6, 3), |(_, i, _)| i as f64),
    ] {
        assert!(
            Bat.compute(BatInput {
                order,
                positions: positions.view(),
                boxes: None
            })
            .is_err()
        );
    }
    for (width, index, value) in [(17, 0, 1.), (18, 6, 0.), (18, 13, PI), (18, 17, f64::NAN)] {
        let mut rows = Array2::ones((1, width));
        rows[[0, index]] = value;
        assert!(
            BatCartesian
                .compute(BatCartesianInput {
                    order,
                    coordinates: rows.view()
                })
                .is_err()
        );
    }
}
