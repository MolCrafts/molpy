//! What the registry tests share with the record tests of `io`: a small molecule and a
//! custom category, the Urey-Bradley spring, registered natively and as an expression.

use std::sync::Arc;

use crate::ff::compile::PotentialCompiler;
use crate::ff::forcefield::{DefError, ForceField};
use crate::ff::ir::{
    CategorySpec, Coordinate, EndpointOrder, ParamDimension, ParamSpec, Params, StyleSpec,
};
use crate::ff::potential::fixtures::OneShot;
use crate::ff::potential::form_kernel::{CompoundForm, ParamColumns};
use crate::ff::style_registry::{Kernel, Registry};
use molrs::core::{Block, Frame};
use molrs::op::{F, Idx};
use ndarray::Array1;

pub const COORDS: [F; 12] = [
    0.0, 0.0, 0.0, 1.52, 0.1, 0.05, 2.1, 1.45, -0.1, 3.55, 1.6, 0.6,
];

/// Four atoms of type `A`, non-planar; one term of `category` over the
/// first `arity` of them, typed `t`; and a `pairs` list of the three pairs
/// that are not neighbours in the chain.
pub fn chain(category: &str, arity: usize) -> Frame {
    let mut atoms = Block::new();
    let xyz = [
        [0.0, 0.0, 0.0],
        [1.52, 0.1, 0.05],
        [2.1, 1.45, -0.1],
        [3.55, 1.6, 0.6],
    ];
    for (a, key) in ["x", "y", "z"].iter().enumerate() {
        let v: Vec<F> = xyz.iter().map(|p| p[a]).collect();
        atoms
            .insert(*key, Array1::from_vec(v).into_dyn(), None)
            .unwrap();
    }
    atoms
        .insert(
            "type",
            Array1::from_vec(vec!["A".to_string(); 4]).into_dyn(),
            None,
        )
        .unwrap();
    atoms
        .insert(
            "charge",
            Array1::from_vec(vec![0.4, -0.3, 0.2, -0.25]).into_dyn(),
            None,
        )
        .unwrap();
    let mut frame = Frame::new();
    frame.insert("atoms", atoms);
    if category != "pair" {
        let mut block = Block::new();
        for (key, atom) in ["atomi", "atomj", "atomk", "atoml"]
            .into_iter()
            .zip(0..arity)
        {
            block
                .insert(key, Array1::from_vec(vec![atom as Idx]).into_dyn(), None)
                .unwrap();
        }
        block
            .insert(
                "type",
                Array1::from_vec(vec!["t".to_string()]).into_dyn(),
                None,
            )
            .unwrap();
        frame.insert(format!("{category}s"), block);
    }
    frame.insert(
        "pairs",
        crate::ff::potential::pair::fixtures::pricing_only(4, &[(0, 2), (0, 3), (1, 3)], &[]),
    );
    frame
}

/// The Urey–Bradley 1-3 spring of LAMMPS `angle charmm` as an N-body form:
/// `k_ub (r₁₃ − r_ub)²`.
struct UreyBradley;

impl CompoundForm for UreyBradley {
    fn eval(
        &self,
        x: &[[F; 3]],
        arity: usize,
        p: &ParamColumns<'_>,
        e: &mut [F],
        grad: &mut [[F; 3]],
    ) {
        let (k, r0) = (p.get("k_ub").unwrap(), p.get("r_ub").unwrap());
        for t in 0..e.len() {
            let (a, c) = (x[t * arity], x[t * arity + 2]);
            let d = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
            let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            let dr = r - r0[t];
            e[t] = k[t] * dr * dr;
            let g = d.map(|di| 2.0 * k[t] * dr * di / r);
            grad[t * arity] = g.map(|gi| -gi);
            grad[t * arity + 1] = [0.0; 3];
            grad[t * arity + 2] = g;
        }
    }

    fn inputs(&self) -> Vec<String> {
        vec!["k_ub".into(), "r_ub".into()]
    }
}

pub const UB_EXPRESSION: &str = "k_ub*(distance(p1,p3)-r_ub)^2";

/// `urey_bradley`: arity 3, compound, block `urey_bradleys`.
pub fn urey_bradley_category() -> CategorySpec {
    CategorySpec::custom(
        "urey_bradley",
        3,
        Coordinate::Compound,
        EndpointOrder::Reversible,
    )
}

pub fn ub_params() -> Vec<ParamSpec> {
    vec![
        ParamSpec::new("k_ub", "E/L^2".parse().unwrap()),
        ParamSpec::new("r_ub", ParamDimension::LENGTH),
    ]
}

/// A builtin registry with `urey_bradley` and two styles of it: `harmonic`
/// (the native form) and `expr` (priced by its expression alone).
pub fn ub_registry() -> Registry {
    let mut r = Registry::builtin();
    r.register_category(urey_bradley_category()).unwrap();
    r.register_style(
        StyleSpec::new("urey_bradley", "harmonic").params(ub_params()),
        Some(Kernel::Compound(Arc::new(UreyBradley))),
    )
    .unwrap();
    r.register_style(
        StyleSpec::new("urey_bradley", "expr")
            .params(ub_params())
            .expression(UB_EXPRESSION),
        None,
    )
    .unwrap();
    r
}

/// The two type rows every case prices: `(name, k_ub, r_ub)`.
pub const UB_TYPES: [(&str, F, F); 2] = [("t", 20.0, 2.45), ("u", 11.0, 2.2)];

/// [`chain`]'s four atoms with two terms of `category` (3 atoms each,
/// typed `t` and `u`) in its block `<category>s`.
pub fn two_terms(category: &str) -> Frame {
    let mut frame = chain(category, 3);
    let mut block = Block::new();
    for (key, atoms) in [
        ("atomi", [0 as Idx, 1]),
        ("atomj", [1, 2]),
        ("atomk", [2, 3]),
    ] {
        block
            .insert(key, Array1::from_vec(atoms.to_vec()).into_dyn(), None)
            .unwrap();
    }
    block
        .insert(
            "type",
            Array1::from_vec(vec!["t".to_string(), "u".to_string()]).into_dyn(),
            None,
        )
        .unwrap();
    frame.insert(format!("{category}s"), block);
    frame
}

/// The reference: LAMMPS `angle charmm` with K = 0, a pure 1-3 spring.
pub fn charmm_reference() -> (F, Vec<F>) {
    let mut ff = ForceField::new("ref");
    ff.set_units("real");
    let style = ff.def_style("angle", "charmm", Params::new()).unwrap();
    for (name, k_ub, r_ub) in UB_TYPES {
        style
            .def_type(
                name,
                &["A", "A", "A"],
                Params::from_iter([
                    ("k", 0.0),
                    ("theta0", 109.5),
                    ("k_ub", k_ub),
                    ("r_ub", r_ub),
                ]),
            )
            .unwrap();
    }
    PotentialCompiler::new(&ff)
        .compile(&two_terms("angle"))
        .unwrap()
        .energy_forces_at(&COORDS)
}

/// `ff` (empty) with one `urey_bradley` style `style` (style params
/// `params`) over [`UB_TYPES`], defined through `def`.
pub fn ub_ff(
    mut ff: ForceField,
    style: &str,
    params: Params,
    def: impl FnOnce(&mut ForceField, Params) -> Result<&mut crate::ff::forcefield::Style, DefError>,
) -> ForceField {
    ff.set_units("real");
    let s = def(&mut ff, params).unwrap();
    assert_eq!(s.category(), "urey_bradley");
    assert_eq!(s.name(), style);
    for (name, k_ub, r_ub) in UB_TYPES {
        s.def_type(
            name,
            &["A", "A", "A"],
            Params::from_iter([("k_ub", k_ub), ("r_ub", r_ub)]),
        )
        .unwrap();
    }
    ff
}

pub fn assert_same_energy_forces(label: &str, got: (F, Vec<F>), want: &(F, Vec<F>)) {
    let scale = want.0.abs().max(1.0);
    assert!(
        (got.0 - want.0).abs() <= 1e-12 * scale,
        "{label}: energy {} vs {}",
        got.0,
        want.0
    );
    let fmax = want.1.iter().fold(1.0_f64, |m, f| m.max(f.abs()));
    for (i, (a, b)) in got.1.iter().zip(&want.1).enumerate() {
        assert!(
            (a - b).abs() <= 1e-12 * fmax,
            "{label}: force[{i}] {a} vs {b}"
        );
    }
}
