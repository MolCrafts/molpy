//! Force fields through a record section and back: every built-in style, and custom ones,
//! also read by a fresh process that has nothing registered.

use std::sync::Arc;

use crate::ff::compile::PotentialCompiler;
use crate::ff::forcefield::ForceField;
use crate::ff::ir::fixtures::*;
use crate::ff::ir::{ParamDimension, ParamKind, ParamSpec, Params, StyleSpec};
use crate::ff::potential::fixtures::OneShot;
use crate::ff::potential::form_kernel::{ParamColumns, ScalarForm};
use crate::ff::style_registry::{BuiltinKernels, Kernel, Registry};
use crate::io::mrec::ForceFieldSection;
use molrs::core::Frame;
use molrs::op::F;

/// Every registered style, with a type, goes through a record section and
/// back unchanged.
#[test]
fn every_registered_style_persists_through_a_record() {
    let registry = BuiltinKernels::builtin();
    for (category, style) in registry.styles() {
        let mut ff = ForceField::new("persist");
        ff.set_units("real");
        ff.def_style("atom", "full", Params::new())
            .unwrap()
            .def_type(
                "a",
                &[],
                Params::from_iter([("mass", 1.0), ("charge", 0.1)]),
            )
            .unwrap();
        let arity = match category {
            "bond" => 2,
            "angle" => 3,
            "dihedral" | "improper" => 4,
            "cmap" => 5,
            _ => 1,
        };
        let ends: Vec<&str> = vec!["a"; arity];
        let mut params = Params::from_iter([("k", 1.5), ("x0", 0.25)]);
        if category == "cmap" {
            params = Params::new();
            params.set(
                crate::ff::ir::CMAP_GRID,
                ndarray::Array2::from_shape_fn((4, 4), |(i, j)| (i * 4 + j) as f64).into_dyn(),
            );
        }
        ff.def_style(category, style, Params::from_iter([("cutoff", 9.0)]))
            .unwrap()
            .def_type("t", &ends, params)
            .unwrap();
        let back = ForceFieldSection::from_forcefield(&ff)
            .unwrap_or_else(|e| panic!("{category} {style}: {e}"))
            .to_forcefield()
            .unwrap_or_else(|e| panic!("{category} {style}: {e}"));
        let s = back.get_style(category, style).expect(style);
        assert_eq!(
            s.params().get("cutoff").and_then(|v| v.as_num()),
            Some(9.0),
            "{category} {style}"
        );
        let (_, mut got_ends, got) = s.type_rows().into_iter().next().expect("a type");
        if category == "pair" {
            // A self row is one type's, however its endpoints are spelled.
            got_ends.dedup();
        }
        assert_eq!(got_ends, ends, "{category} {style}");
        let want = &ff.get_style(category, style).unwrap().type_rows()[0].2;
        assert_eq!(got, *want, "{category} {style}");
    }
}

/// A custom category round-trips through the record's section (its arity
/// from the endpoint columns) and prices identically afterwards.
#[test]
fn a_custom_category_round_trips_through_its_section() {
    let r = ub_registry();
    let seed = ForceField::new("ub").with_registry(Arc::new(r.clone()));
    let ff = ub_ff(seed, "harmonic", Params::new(), |ff, p| {
        ff.def_style("urey_bradley", "harmonic", p)
    });
    let section = ForceFieldSection::from_forcefield(&ff).unwrap();
    let table = section.table("urey_bradley", "harmonic").unwrap();
    assert!(table.contains_key("ktom") && !table.contains_key("ltom"));
    let back = section.to_forcefield().unwrap();
    assert_eq!(back.styles().len(), 1);
    assert_eq!(back.styles()[0].category(), "urey_bradley");
    assert_eq!(back.styles()[0].arity(), 3);
    assert_eq!(back.styles()[0].type_rows(), ff.styles()[0].type_rows());
    assert_eq!(
        ForceFieldSection::from_forcefield(&back).unwrap().document,
        section.document
    );
    let frame = two_terms("urey_bradley");
    let price = |ff: &ForceField| {
        PotentialCompiler::new(&ff.clone().with_registry(Arc::new(r.clone())))
            .compile(&frame)
            .unwrap()
            .energy_forces_at(&COORDS)
    };
    let (e0, f0) = price(&ff);
    let (e1, f1) = price(&back);
    assert_eq!(e0.to_bits(), e1.to_bits());
    assert_eq!(f0, f1);
}

/// A category nothing declares is kept from a record with the arity of its
/// endpoint columns; with rows and no expression, compiling it is refused
/// naming the style, and with an `expression` it is priced by it alone.
#[test]
fn an_unregistered_category_round_trips_and_is_priced_only_by_an_expression() {
    let bare = ub_ff(ForceField::new("ub"), "spring", Params::new(), |ff, p| {
        ff.def_style_with_arity("urey_bradley", 3, "spring", p)
    });
    let back = ForceFieldSection::from_forcefield(&bare)
        .unwrap()
        .to_forcefield()
        .unwrap();
    assert_eq!(back.styles()[0].arity(), 3);
    assert_eq!(back.styles()[0].type_rows(), bare.styles()[0].type_rows());
    let compiler = PotentialCompiler::new(&back);
    let err = compiler.compile(&two_terms("urey_bradley")).unwrap_err();
    assert!(
        err.to_string()
            .contains("no kernel for urey_bradley `spring`"),
        "{err}"
    );
    let err = compiler
        .compile_typed(&two_terms("urey_bradley"))
        .unwrap_err();
    assert!(err.to_string().contains("urey_bradley `spring`"), "{err}");
    // Without its block there is nothing to price, and nothing refused.
    assert!(
        compiler
            .compile(&chain("bond", 2))
            .unwrap()
            .members()
            .is_empty()
    );

    let mut style = Params::new();
    style.set("expression", UB_EXPRESSION);
    let priced = ub_ff(ForceField::new("ub"), "spring", style, |ff, p| {
        ff.def_style_with_arity("urey_bradley", 3, "spring", p)
    });
    let section = ForceFieldSection::from_forcefield(&priced).unwrap();
    assert_eq!(
        section.document["styles"][0]["expression"],
        serde_json::json!(UB_EXPRESSION)
    );
    let back = section.to_forcefield().unwrap();
    let got = PotentialCompiler::new(&back)
        .compile(&two_terms("urey_bradley"))
        .unwrap()
        .energy_forces_at(&COORDS);
    assert_same_energy_forces("unregistered expression", got, &charmm_reference());
}

/// LAMMPS `bond_style fene` (with its WCA term), as an expression.
const FENE: &str = "-0.5*k*r0^2*log(1-(r/r0)^2) + step(2^(1/6)*sigma-r)*(4*epsilon*((sigma/r)^12-(sigma/r)^6)+epsilon)";

fn fene_spec() -> StyleSpec {
    StyleSpec::new("bond", "fene")
        .params(vec![
            ParamSpec::new("k", "E/L^2".parse().unwrap()),
            ParamSpec::new("r0", ParamDimension::LENGTH),
            ParamSpec::new("epsilon", ParamDimension::ENERGY),
            ParamSpec::new("sigma", ParamDimension::LENGTH),
        ])
        .expression(FENE)
}

/// A tabulated torsion `E(φ)`: `table` holds `N` energies on the grid
/// `φᵢ = −π + 2πi/N`, interpolated linearly and periodically (a Tier-2
/// form reading an array parameter).
struct TableLinear;

impl TableLinear {
    fn at(table: &[F], phi: F) -> (F, F) {
        let n = table.len();
        let h = 2.0 * std::f64::consts::PI / n as F;
        let s = (phi + std::f64::consts::PI) / h;
        let i = s.floor();
        let w = s - i;
        let i = (i as usize) % n;
        let j = (i + 1) % n;
        (
            table[i] * (1.0 - w) + table[j] * w,
            (table[j] - table[i]) / h,
        )
    }
}

impl ScalarForm for TableLinear {
    fn eval(&self, phi: &[F], p: &ParamColumns<'_>, e: &mut [F], de: &mut [F]) {
        let table = p.array("table").unwrap();
        for t in 0..phi.len() {
            let row: Vec<F> = table
                .index_axis(ndarray::Axis(0), t)
                .iter()
                .copied()
                .collect();
            (e[t], de[t]) = Self::at(&row, phi[t]);
        }
    }
}

fn table_spec() -> StyleSpec {
    StyleSpec::new("dihedral", "table/linear").params(vec![
        ParamSpec::new("table", ParamDimension::ENERGY).kind(ParamKind::Array { rank: 1 }),
    ])
}

/// The table of type `t`: twelve energies, none of them round.
fn torsion_table() -> ndarray::ArrayD<F> {
    ndarray::ArrayD::from_shape_fn(vec![12], |ix| {
        let i = ix[0] as F;
        1.25 + (0.7 * i).sin() / 3.0 - 0.01 * i * i
    })
}

/// A registry extended the way a third party would: `bond fene` by its
/// expression, `urey_bradley` with an expression style and a native-only
/// one, and the native-only `dihedral table/linear` with an array param.
fn persist_registry() -> Registry {
    let mut r = ub_registry();
    r.register_style(fene_spec(), None).unwrap();
    r.register_style(table_spec(), Some(Kernel::Scalar(Arc::new(TableLinear))))
        .unwrap();
    r
}

/// The four records of the round trip, each a force field of one custom
/// style defined against `r` with **no** expression of its own; the table
/// record also holds a category nothing ever registers.
fn persist_cases(r: &Registry) -> Vec<(&'static str, ForceField, Frame)> {
    let registry = Arc::new(r.clone());
    let mut fene = ForceField::new("fene").with_registry(registry.clone());
    fene.set_units("real");
    fene.def_style("bond", "fene", Params::new())
        .unwrap()
        .def_type(
            "t",
            &["A", "A"],
            Params::from_iter([("k", 30.0), ("r0", 2.25), ("epsilon", 1.1), ("sigma", 1.4)]),
        )
        .unwrap();
    let mut table = ForceField::new("table").with_registry(registry.clone());
    table.set_units("real");
    let mut row = Params::new();
    row.set("table", torsion_table());
    table
        .def_style("dihedral", "table/linear", Params::new())
        .unwrap()
        .def_type("t", &["A", "A", "A", "A"], row)
        .unwrap();
    table
        .def_style_with_arity("bespoke", 2, "x", Params::from_iter([("w", 0.5)]))
        .unwrap()
        .def_type("q", &["A", "B"], Params::from_iter([("k", 1.5)]))
        .unwrap();
    vec![
        ("fene", fene, chain("bond", 2)),
        (
            "ub_expr",
            ub_ff(
                ForceField::new("ub").with_registry(registry.clone()),
                "expr",
                Params::new(),
                |ff, p| ff.def_style("urey_bradley", "expr", p),
            ),
            two_terms("urey_bradley"),
        ),
        (
            "ub_native",
            ub_ff(
                ForceField::new("ub").with_registry(registry.clone()),
                "harmonic",
                Params::new(),
                |ff, p| ff.def_style("urey_bradley", "harmonic", p),
            ),
            two_terms("urey_bradley"),
        ),
        ("table", table, chain("dihedral", 4)),
    ]
}

fn bits(e: F, f: &[F]) -> Vec<u64> {
    std::iter::once(e)
        .chain(f.iter().copied())
        .map(F::to_bits)
        .collect()
}

/// D16: a registered custom style with no expression of its own is written
/// with the registry's; a built-in style, and a native-only custom one, with
/// none; an instance's own expression byte for byte.
#[test]
fn a_section_writes_a_custom_styles_registry_expression() {
    let r = persist_registry();
    let expression = |ff: &ForceField| {
        ForceFieldSection::from_forcefield(&ff.clone().with_registry(Arc::new(r.clone())))
            .unwrap()
            .document["styles"][0]
            .get("expression")
            .cloned()
    };
    let cases = persist_cases(&r);
    assert_eq!(expression(&cases[0].1), Some(serde_json::json!(FENE)));
    assert_eq!(
        expression(&cases[1].1),
        Some(serde_json::json!(UB_EXPRESSION))
    );
    assert_eq!(expression(&cases[2].1), None, "native only");
    assert_eq!(expression(&cases[3].1), None, "native only");
    // The process-wide registry does not hold them: nothing to write.
    let mut global = cases[0].1.clone();
    global.registry = crate::ff::style_registry::RegistryRef::Global;
    assert!(
        ForceFieldSection::from_forcefield(&global)
            .unwrap()
            .document["styles"][0]
            .get("expression")
            .is_none()
    );

    // A built-in writes none, though the registry knows its expression.
    let mut harmonic = ForceField::new("h");
    harmonic.set_units("real");
    harmonic
        .def_style("bond", "harmonic", Params::new())
        .unwrap();
    assert!(r.style("bond", "harmonic").unwrap().0.expression.is_some());
    assert_eq!(expression(&harmonic), None);

    // An instance's own expression wins, byte for byte (spacing kept).
    let own = "-0.5*k*r0^2*log(1 - (r/r0)^2)   + step(2^(1/6)*sigma-r)*(4*epsilon*((sigma/r)^12-(sigma/r)^6)+epsilon)";
    let mut params = Params::new();
    params.set("expression", own);
    let mut ff = ForceField::new("own").with_registry(Arc::new(r.clone()));
    ff.set_units("real");
    ff.def_style("bond", "fene", params).unwrap();
    let section = ForceFieldSection::from_forcefield(&ff).unwrap();
    assert_eq!(
        section.document["styles"][0]["expression"],
        serde_json::json!(own)
    );
    let back = section.to_forcefield().unwrap();
    assert_eq!(
        back.styles()[0]
            .params()
            .get("expression")
            .and_then(|v| v.as_text()),
        Some(own)
    );
}

/// The env var naming the directory a parent test hands a fresh process.
#[cfg(feature = "filesystem")]
const FRESH_DIR: &str = "MOLRS_IR_PERSIST_DIR";

/// Custom styles persist in `.mrec`: a fresh process with nothing
/// registered reads every record back, prices the expression styles bit for
/// bit as the registering process did, keeps the native-only styles and the
/// array table, and refuses to price those by name (protocol §7, P-Rust
/// `mrec_round_trip`).
#[cfg(feature = "filesystem")]
#[test]
fn custom_styles_persist_to_a_fresh_process() {
    let r = persist_registry();
    let dir = tempfile::tempdir().unwrap();
    let mut expected = serde_json::Map::new();
    for (name, ff, frame) in persist_cases(&r) {
        let section = ForceFieldSection::from_forcefield(&ff).unwrap();
        let mut record = molrs::io::mrec::MolRec::new();
        record.forcefield = Some(section);
        molrs::io::write_mrec(&dir.path().join(format!("{name}.mrec")), &record).unwrap();
        let (e, f) = PotentialCompiler::new(&ff)
            .compile(&frame)
            .unwrap()
            .energy_forces_at(&COORDS);
        assert!(e.abs() > 1e-3, "{name}: a non-trivial energy {e}");
        expected.insert(name.into(), serde_json::json!(bits(e, &f)));
    }
    std::fs::write(
        dir.path().join("expected.json"),
        serde_json::Value::Object(expected).to_string(),
    )
    .unwrap();

    let test = "io::forcefield_checks::records::fresh_process_reads_custom_styles";
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args([test, "--exact", "--nocapture", "--test-threads=1"])
        .env(FRESH_DIR, dir.path())
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success() && stdout.contains("1 passed"),
        "the fresh process failed:\n{stdout}\n{stderr}"
    );
}

/// The fresh-process half of [`custom_styles_persist_to_a_fresh_process`]:
/// a no-op unless that test runs it, alone, in a process of its own.
#[cfg(feature = "filesystem")]
#[test]
fn fresh_process_reads_custom_styles() {
    let Some(dir) = std::env::var_os(FRESH_DIR) else {
        return;
    };
    let dir = std::path::PathBuf::from(dir);
    let expected: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("expected.json")).unwrap()).unwrap();
    // Nothing is registered here: the process-wide registry is the builtin one.
    assert!(crate::ff::style_registry::GlobalRegistry.with(
        |g| g.category("urey_bradley").is_none()
            && g.style("bond", "fene").is_none()
            && g.style("dihedral", "table/linear").is_none()
    ));
    let read = |name: &str| {
        let section = molrs::io::mrec::MrecFile::open(&dir.join(format!("{name}.mrec")))
            .unwrap()
            .forcefield()
            .unwrap()
            .unwrap();
        section.to_forcefield().unwrap()
    };
    let want = |name: &str| -> Vec<u64> { serde_json::from_value(expected[name].clone()).unwrap() };

    // Priced by the expression the record carries, bit for bit.
    for (name, frame) in [
        ("fene", chain("bond", 2)),
        ("ub_expr", two_terms("urey_bradley")),
    ] {
        let ff = read(name);
        let (e, f) = PotentialCompiler::new(&ff)
            .compile(&frame)
            .unwrap_or_else(|err| panic!("{name}: {err}"))
            .energy_forces_at(&COORDS);
        assert_eq!(bits(e, &f), want(name), "{name}");
    }
    let fene = read("fene");
    assert_eq!(
        fene.styles()[0]
            .params()
            .get("expression")
            .and_then(|v| v.as_text()),
        Some(FENE)
    );

    // Native-only: read whole, refused to price by name.
    let ub = read("ub_native");
    assert_eq!(ub.styles()[0].arity(), 3);
    assert_eq!(ub.styles()[0].type_rows().len(), 2);
    let err = PotentialCompiler::new(&ub)
        .compile(&two_terms("urey_bradley"))
        .unwrap_err();
    assert!(
        err.to_string().contains("no kernel for urey_bradley `harmonic`: register it (molpy.ff.style_registry.GlobalRegistry().register_style) or give it an expression"),
        "{err}"
    );
    let table = read("table");
    let rows = table.styles()[0].type_rows();
    assert_eq!(
        rows[0].2.get("table").and_then(|v| v.as_array()),
        Some(&torsion_table()),
        "bit for bit"
    );
    let err = PotentialCompiler::new(&table)
        .compile(&chain("dihedral", 4))
        .unwrap_err();
    assert!(
        err.to_string()
            .contains("no kernel for dihedral `table/linear`"),
        "{err}"
    );
    // The category nothing registers is kept, rows and style params.
    let bespoke = table.get_style("bespoke", "x").unwrap();
    assert_eq!(
        (
            bespoke.arity(),
            bespoke.params().get("w").and_then(|v| v.as_num())
        ),
        (2, Some(0.5))
    );
    assert_eq!(table.get_types("bespoke")[0].endpoints.len(), 2);
}

/// The array form against a hand interpolation, and the same energy after
/// the trip through a section with its kernel registered (D9).
#[test]
fn an_array_param_style_prices_its_table_and_round_trips() {
    let r = persist_registry();
    let (_, ff, frame) = persist_cases(&r).pop().unwrap();
    let price = |ff: &ForceField| {
        PotentialCompiler::new(&ff.clone().with_registry(Arc::new(r.clone())))
            .compile(&frame)
            .unwrap()
            .energy_forces_at(&COORDS)
    };
    let (e, f) = price(&ff);
    let phi = crate::ff::potential::flat_coords::compute_dihedral(&COORDS, 0, 1, 2, 3);
    let table: Vec<F> = torsion_table().iter().copied().collect();
    let (hand, _) = TableLinear::at(&table, phi);
    assert!((e - hand).abs() <= 1e-12 * hand.abs(), "{e} vs {hand}");
    let back = ForceFieldSection::from_forcefield(&ff)
        .unwrap()
        .to_forcefield()
        .unwrap();
    assert_eq!(bits(e, &f), {
        let (e, f) = price(&back);
        bits(e, &f)
    });
}
