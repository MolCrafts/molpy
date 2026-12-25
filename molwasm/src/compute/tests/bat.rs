use super::*;

#[wasm_bindgen_test]
fn bat_periodic_edit_and_refusals() {
    let topology = |i: u32| {
        object(vec![
            ("bonds", naturals(&[0, 1, 1, 2, 2, 3])),
            ("masses", reals(&[1., 12., 12., 1.])),
            ("initial_atom", i.into()),
        ])
    };
    assert!(BatOrder::new().compute(&topology(1)).is_err());
    let order = ok(BatOrder::new().compute(&topology(0)));
    assert_eq!(order.inner.root(), [0, 1, 2]);
    let result = ok(Bat::new().compute(&object(vec![
        ("order", order.duplicate().into()),
        (
            "positions",
            shaped(
                vec![7., 0., 0., 0., 0., 0., 0., 1., 0., 0., 1., 1.],
                &[1, 4, 3],
            ),
        ),
        ("boxes", list(vec![js_box(8.)])),
    ])));
    let mut row = result.inner.coordinates.iter().copied().collect::<Vec<_>>();
    assert_eq!(row[6], 1.);
    row[11] = 0.;
    let decode = |values: Vec<F>| {
        let n = values.len();
        BatCartesian::new().compute(&object(vec![
            ("order", order.duplicate().into()),
            ("coordinates", shaped(values, &[1, n])),
        ]))
    };
    assert!(decode(vec![1.; 11]).is_err());
    let xyz = ok(decode(row));
    assert!((xyz.inner.positions[[0, 3, 0]] - 7.).abs() < 1e-12);
    assert!(xyz.inner.positions[[0, 3, 2]].abs() < 1e-12);
}
