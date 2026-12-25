//! The FFI seam of the compute bindings: name parity with the core registry,
//! defaults parity of every class built from its required arguments, and one
//! construct-and-compute round trip per family (handles in, handles out).
//!
//! The science is the core's and is tested there.

use std::collections::BTreeSet;

use js_sys::{Array, Float64Array, Object, Reflect, Uint32Array};
use molrs::compute::{ParamDefault, ParamValue};
use molrs::core::{Cell, SimBox};
use molrs::op::F;
use ndarray::Array2;
use wasm_bindgen::JsCast;
use wasm_bindgen::convert::TryFromJsValue;
use wasm_bindgen::prelude::*;
use wasm_bindgen_test::*;

use super::handle::Bound;
use super::*;
use crate::core::frame::Frame;
use crate::core::{Box as JsBox, NDArray, NeighborList, Neighbors};

// --------------------------------------------------------------------- data

fn object(fields: Vec<(&str, JsValue)>) -> JsValue {
    let object = Object::new();
    for (key, value) in fields {
        Reflect::set(&object, &JsValue::from_str(key), &value).unwrap();
    }
    object.into()
}

fn reals(values: &[F]) -> JsValue {
    Float64Array::from(values).into()
}

fn naturals(values: &[u32]) -> JsValue {
    Uint32Array::from(values).into()
}

fn shaped(data: Vec<F>, dim: &[usize]) -> JsValue {
    NDArray::from_vec(data, dim.into()).into()
}

fn list(values: Vec<JsValue>) -> JsValue {
    values.into_iter().collect::<Array>().into()
}

fn cube_box(len: F, periodic: bool) -> SimBox {
    SimBox::new(Cell::Lengths([len; 3]), [0.0; 3], [periodic; 3]).unwrap()
}

fn js_box(len: F) -> JsValue {
    JsBox {
        inner: cube_box(len, true),
    }
    .into()
}

fn frame(positions: &[[F; 3]], len: F, periodic: bool) -> Frame {
    let coords = Array2::from_shape_fn((positions.len(), 3), |(i, k)| positions[i][k]);
    let mut rs = molrs::core::Frame::new();
    rs.set_coords(coords.view()).unwrap();
    rs.simbox = Some(cube_box(len, periodic));
    Frame::from_rs(rs).unwrap()
}

/// The half-shell table of `positions` within `cutoff`, all columns kept.
fn neighbors(positions: &[[F; 3]], len: F, cutoff: F) -> Neighbors {
    let mut list = NeighborList::new(cutoff).unwrap();
    list.build(&frame(positions, len, true)).unwrap();
    list.neighbors(None).unwrap()
}

/// A simple cubic lattice of `n³` sites, spacing 1.
fn lattice(n: usize) -> Vec<[F; 3]> {
    let mut sites = Vec::new();
    for i in 0..n {
        for j in 0..n {
            for k in 0..n {
                sites.push([i as F + 0.5, j as F + 0.5, k as F + 0.5]);
            }
        }
    }
    sites
}

fn ok<T>(result: Result<T, JsError>) -> T {
    result.unwrap_or_else(|err| {
        let message = JsValue::from(err)
            .dyn_into::<js_sys::Error>()
            .map(|e| String::from(e.message()))
            .unwrap_or_default();
        panic!("binding call failed: {message}")
    })
}

fn message<T>(result: Result<T, JsError>) -> String {
    match result {
        Ok(_) => panic!("expected an error"),
        Err(err) => String::from(
            JsValue::from(err)
                .dyn_into::<js_sys::Error>()
                .unwrap()
                .message(),
        ),
    }
}

fn get(value: &JsValue, key: &str) -> JsValue {
    Reflect::get(value, &JsValue::from_str(key)).unwrap()
}

// ------------------------------------------------------------ name parity

/// `(class name, core spec)` of every bound compute class. The class name is
/// the struct's identifier, which is its JS name (no class here renames
/// itself).
macro_rules! bound {
    ($($class:ident),+ $(,)?) => {
        vec![$((stringify!($class), <$class as Bound>::spec())),+]
    };
}

fn bound_specs() -> Vec<(&'static str, molrs::compute::ComputeSpec)> {
    let specs = bound![
        Correlator,
        ElapsedMsd,
        Msd,
        PersistenceLength,
        Vacf,
        BinaryTransport,
        Rmsd,
        RouseModes,
        OriginMoments,
        BatOrder,
        Bat,
        BatCartesian,
        ProteinTorsions,
        TorsionStates,
        StateTransitions,
        CoordinationEnvironment,
        SiteExchange,
        DisplacementShells,
        OnsagerCorrelation,
        DipoleAcf,
        CurrentAcf,
        Ttcf,
        ReorientationAcf,
        RotationalAutocorrelation,
        Survival,
        ContactSurvival,
        EnergyDrift,
        Rmsf,
        Derivative,
        Unwrap,
        Spectrum,
        CumulativeTrapezoid,
        DebyeFit,
        LinearFit,
        Plateau,
        KineticEnergy,
        DipoleMoment,
        StaticDielectric,
        EinsteinHelfandSpectrum,
        GreenKuboSpectrum,
        DipoleRateCrossSpectrum,
        DipoleAutocorrelationSpectrum,
        KramersKronig,
        ConductivitySumRule,
        RouteAgreement,
        PolarizabilityParts,
        RamanSpectrum,
        Rdf,
        SiteRdf,
        CorrelationFunction,
        MassDensity,
        LinearDensity,
        LocalDensity,
        GaussianDensity,
        SphereVoxelization,
        LabDensity,
        SpatialDistribution,
        DistributionFunction,
        CombinedDistribution,
        StaticStructureFactorDebye,
        StaticStructureFactorDirect,
        DiffractionPattern,
        PairPresence,
        VanHove,
        HBonds,
        HelixGeometry,
        Steinhardt,
        Hexatic,
        SolidLiquid,
        ContinuousCoordination,
        Nematic,
        Cubatic,
        BondOrientationalOrder,
        LocalDescriptors,
        LocalBondProjection,
        EnvironmentMatch,
        AngularSeparationGlobal,
        AngularSeparationNeighbor,
        PmftR12,
        PmftXy,
        PmftXyt,
        PmftXyz,
        Cluster,
        Percolation,
        RingPiercing,
        CloseContacts,
        ResidueContacts,
        CenterOfMass,
        GyrationTensor,
        InertiaTensor,
        Pca,
        Kmeans,
        FreeVolume,
        Sasa,
        PoreSizeDistribution,
    ];
    #[cfg(feature = "voronoi")]
    let specs = [
        specs,
        bound![
            RadicalVoronoi,
            VoronoiIntegration,
            VoronoiDomainAnalysis,
            VoronoiVoidAnalysis,
            FiniteFieldPolarizability,
        ],
    ]
    .concat();
    specs
}

#[wasm_bindgen_test]
fn every_core_compute_is_bound_under_its_name() {
    let bound = bound_specs();
    for (class, spec) in &bound {
        assert_eq!(
            *class, spec.name,
            "class {class} binds the spec {}",
            spec.name
        );
    }
    let bound: BTreeSet<&str> = bound.iter().map(|(class, _)| *class).collect();
    let core: BTreeSet<&str> = molrs::compute::ComputeSpec::all()
        .iter()
        .map(|spec| spec.name)
        .collect();
    assert_eq!(bound, core);
}

#[wasm_bindgen_test]
fn compute_spec_all_serialises_the_registry() {
    let all = Array::from(&ok(ComputeSpec::all()));
    assert_eq!(
        all.length() as usize,
        molrs::compute::ComputeSpec::all().len()
    );
    let msd = ok(ComputeSpec::find("Msd"));
    assert_eq!(get(&msd, "name").as_string().unwrap(), "Msd");
    let inputs = Array::from(&get(&msd, "inputs"));
    let names: Vec<String> = inputs
        .iter()
        .map(|input| get(&input, "name").as_string().unwrap())
        .collect();
    assert_eq!(names, ["a", "dt", "simbox"]);
    assert!(ok(ComputeSpec::find("NoSuchCompute")).is_undefined());
    assert_eq!(
        get(&ok(Msd::spec()), "name").as_string().unwrap(),
        "Msd",
        "a class's static spec() is its registry entry"
    );
}

// --------------------------------------------------------- defaults parity

/// `class`, built from its required arguments `given` alone, holds exactly
/// the defaults its spec declares, in spec order.
fn holds_spec_defaults<B: Bound>(class: B, given: &[(&str, ParamValue)]) {
    let spec = B::spec();
    let value_of = |name: &str| {
        given
            .iter()
            .find(|(param, _)| *param == name)
            .map(|(_, value)| value.clone())
            .unwrap_or_else(|| panic!("{}: test gives no `{name}`", spec.name))
    };
    let expected: Vec<(&str, ParamValue)> = spec
        .params
        .iter()
        .filter(|param| !param.is_required())
        .map(|param| {
            let value = match &param.default {
                ParamDefault::Value(value) => value.clone(),
                ParamDefault::SameAs(other) => value_of(other),
                ParamDefault::Scaled { of, factor } => match value_of(of) {
                    ParamValue::Float(v) => ParamValue::Float(v * factor),
                    other => panic!("{}: `{of}` is {other:?}", spec.name),
                },
                ParamDefault::Required | ParamDefault::RequiredIn(_) => unreachable!(),
            };
            (param.name, value)
        })
        .collect();
    assert_eq!(class.tunables(), expected, "{}", spec.name);
}

#[wasm_bindgen_test]
fn every_class_built_from_required_arguments_holds_the_core_defaults() {
    use ParamValue::Float;
    holds_spec_defaults(
        ok(Correlator::new(
            "product", 4, None, None, None, None, None, None, None,
        )),
        &[],
    );
    holds_spec_defaults(ok(Msd::new(4, None, None, None)), &[]);
    holds_spec_defaults(Rmsf::new(), &[]);
    holds_spec_defaults(PersistenceLength::new(), &[]);
    holds_spec_defaults(ok(Vacf::new(4, None, None, None)), &[]);
    holds_spec_defaults(ok(OnsagerCorrelation::new(4, None)), &[]);
    holds_spec_defaults(ok(DipoleAcf::new(4, None, None, None)), &[]);
    holds_spec_defaults(ok(CurrentAcf::new(4, None, None, None)), &[]);
    holds_spec_defaults(Ttcf::new(4), &[]);
    holds_spec_defaults(ok(ReorientationAcf::new(2, 4, None, None)), &[]);
    holds_spec_defaults(ok(RotationalAutocorrelation::new(2, 4, None)), &[]);
    holds_spec_defaults(ok(Survival::new("continuous", 4, None, None)), &[]);
    holds_spec_defaults(ok(Derivative::new("central")), &[]);
    holds_spec_defaults(Unwrap::new(), &[]);
    holds_spec_defaults(ok(Spectrum::new("hann", 2)), &[]);

    holds_spec_defaults(ok(CumulativeTrapezoid::new(None)), &[]);
    holds_spec_defaults(BatOrder::new(), &[]);
    holds_spec_defaults(Bat::new(), &[]);
    holds_spec_defaults(BatCartesian::new(), &[]);
    holds_spec_defaults(DebyeFit::new(), &[]);
    holds_spec_defaults(ok(LinearFit::new(0.1, 0.9)), &[]);
    holds_spec_defaults(ok(Plateau::new(0.1, 0.9)), &[]);

    holds_spec_defaults(ok(KineticEnergy::new("real", None, None)), &[]);
    holds_spec_defaults(DipoleMoment::new(), &[]);
    holds_spec_defaults(ok(StaticDielectric::new("real", None)), &[]);

    holds_spec_defaults(
        ok(EinsteinHelfandSpectrum::new("real", None, None, None)),
        &[],
    );
    holds_spec_defaults(ok(GreenKuboSpectrum::new("real", None, None, None)), &[]);
    holds_spec_defaults(
        ok(DipoleRateCrossSpectrum::new("real", None, None, None)),
        &[],
    );
    holds_spec_defaults(
        ok(DipoleAutocorrelationSpectrum::new(
            "real", None, None, None, None, None,
        )),
        &[],
    );
    holds_spec_defaults(ok(KramersKronig::new(None, None)), &[]);
    holds_spec_defaults(ok(ConductivitySumRule::new("real", None)), &[]);
    holds_spec_defaults(ok(RouteAgreement::new(None, None)), &[]);
    holds_spec_defaults(PolarizabilityParts::new(), &[]);
    holds_spec_defaults(ok(RamanSpectrum::new(None, None, None, None)), &[]);

    holds_spec_defaults(ok(SiteRdf::new(10, 3.0, 0.0)), &[]);
    holds_spec_defaults(ok(Rdf::new(10, 3.0, 0.0, None)), &[]);
    holds_spec_defaults(ok(CorrelationFunction::new(10, 3.0, 0.0)), &[]);
    holds_spec_defaults(ok(LinearDensity::new(None)), &[]);
    holds_spec_defaults(ok(LocalDensity::new(3.0, None)), &[]);
    holds_spec_defaults(
        ok(GaussianDensity::new(vec![4, 4, 4], 0.5, None, None)),
        &[("sigma", Float(0.5))],
    );
    holds_spec_defaults(ok(SphereVoxelization::new(vec![4, 4, 4], 1.0)), &[]);
    let grid = ok(RegularGrid::new(
        vec![0.0; 3],
        vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        vec![4, 4, 4],
        vec![1, 1, 1],
    ));
    holds_spec_defaults(ok(SpatialDistribution::new(&grid, None)), &[]);
    assert!(LabDensity::new(&grid).is_err());
    let open = RegularGrid {
        inner: molrs::compute::RegularGrid::centered([2.0; 3], [2; 3]).unwrap(),
    };
    holds_spec_defaults(ok(LabDensity::new(&open)), &[]);
    let axis = ok(Axis::new(0.0, 4.0, 8));
    holds_spec_defaults(ok(DistributionFunction::new("distance", &axis)), &[]);
    holds_spec_defaults(
        ok(DistributionFunction::over_natural_range("angle", 18)),
        &[],
    );
    let axes = list(vec![
        axis.duplicate().into(),
        ok(Axis::new(0.0, 3.0, 6)).into(),
    ]);
    holds_spec_defaults(
        ok(CombinedDistribution::new(
            vec!["distance".into(), "angle".into()],
            axes.unchecked_into(),
            None,
        )),
        &[],
    );
    holds_spec_defaults(
        ok(StaticStructureFactorDebye::new(vec![1.0, 2.0], None)),
        &[],
    );
    holds_spec_defaults(
        ok(StaticStructureFactorDirect::new(vec![1.0, 0.0, 0.0])),
        &[],
    );
    holds_spec_defaults(ok(StaticStructureFactorDirect::isotropic(4.0, 8)), &[]);
    holds_spec_defaults(
        ok(DiffractionPattern::new(16, 0.5, None, None)),
        &[("sigma", Float(0.5))],
    );

    holds_spec_defaults(
        ok(PairPresence::new(1.5, false, None)),
        &[("r0", Float(1.5))],
    );
    holds_spec_defaults(ok(VanHove::new(&axis, vec![1, 2], None, None, None)), &[]);
    holds_spec_defaults(ok(HBonds::new(None, None, None, None)), &[]);
    holds_spec_defaults(ok(HelixGeometry::new(None)), &[]);

    holds_spec_defaults(ok(Steinhardt::new(vec![6], None, None, None)), &[]);
    holds_spec_defaults(ok(Hexatic::new(6)), &[]);
    holds_spec_defaults(ok(SolidLiquid::new(None, None, None)), &[]);
    holds_spec_defaults(ok(ContinuousCoordination::new(None, None, None)), &[]);
    holds_spec_defaults(Rmsd::new(), &[]);
    holds_spec_defaults(Nematic::new(), &[]);
    holds_spec_defaults(ok(Cubatic::new(None, None, None, None, None, None)), &[]);

    holds_spec_defaults(ok(BondOrientationalOrder::new(8, 16)), &[]);
    holds_spec_defaults(ok(LocalDescriptors::new(4, None, None)), &[]);
    holds_spec_defaults(LocalBondProjection::new(), &[]);
    holds_spec_defaults(ok(EnvironmentMatch::new(0.3, None, None)), &[]);
    holds_spec_defaults(ok(AngularSeparationGlobal::new(None)), &[]);
    holds_spec_defaults(ok(AngularSeparationNeighbor::new(None)), &[]);

    holds_spec_defaults(ok(PmftR12::new(3.0, 4, 4, 4)), &[]);
    holds_spec_defaults(ok(PmftXy::new(3.0, 3.0, 4, 4)), &[]);
    holds_spec_defaults(ok(PmftXyt::new(3.0, 3.0, 4, 4, 4)), &[]);
    holds_spec_defaults(ok(PmftXyz::new(3.0, 3.0, 3.0, 4, 4, 4)), &[]);

    holds_spec_defaults(ok(Cluster::new(None)), &[]);
    holds_spec_defaults(Percolation::new(), &[]);
    holds_spec_defaults(ok(RingPiercing::new(1.0)), &[]);
    holds_spec_defaults(CloseContacts::new(2), &[]);
    holds_spec_defaults(ok(ResidueContacts::new(None, None, None)), &[]);
    holds_spec_defaults(CenterOfMass::new(), &[]);
    holds_spec_defaults(GyrationTensor::new(), &[]);
    holds_spec_defaults(InertiaTensor::new(), &[]);
    holds_spec_defaults(ok(Pca::new(2, None)), &[]);
    holds_spec_defaults(ok(Kmeans::new(2, None, None)), &[]);
    holds_spec_defaults(ok(FreeVolume::new(0.0, None, None)), &[]);
    holds_spec_defaults(ok(Sasa::new(None, None)), &[]);
    holds_spec_defaults(ok(PoreSizeDistribution::new(0.5, None)), &[]);

    #[cfg(feature = "voronoi")]
    {
        holds_spec_defaults(RadicalVoronoi::new(), &[]);
        holds_spec_defaults(ok(VoronoiIntegration::new("angstrom")), &[]);
        holds_spec_defaults(VoronoiDomainAnalysis::new(), &[]);
        holds_spec_defaults(VoronoiVoidAnalysis::new(), &[]);
        holds_spec_defaults(ok(FiniteFieldPolarizability::new(0.001)), &[]);
    }
}

/// A given optional reaches its setter; the rest keep the core's value.
#[wasm_bindgen_test]
fn a_given_option_is_applied_and_only_it() {
    let msd = ok(Msd::new(4, None, Some("per_item".into()), None));
    let tunables = Bound::tunables(&msd);
    assert_eq!(tunables[1], ("reduction", ParamValue::Name("per_item")));
    assert_eq!(
        tunables[0],
        (
            "origins",
            ParamValue::from(molrs::compute::Origins::default())
        )
    );
    let kk = ok(KramersKronig::new(Some(0.5), None));
    let fresh = Bound::tunables(&ok(KramersKronig::new(None, None)));
    assert_eq!(
        Bound::tunables(&kk)[0],
        ("relative_tolerance", ParamValue::Float(0.5))
    );
    assert_eq!(Bound::tunables(&kk)[1], fresh[1]);
    let ke = ok(KineticEnergy::new("real", Some(1.0), Some(0.5)));
    assert_eq!(
        Bound::tunables(&ke),
        [
            ("mvv2e", ParamValue::Float(1.0)),
            ("boltzmann", ParamValue::Float(0.5))
        ]
    );
}

// ------------------------------------------------------- per-family seams

#[wasm_bindgen_test]
fn elapsed_msd_groups_physical_lags() {
    let frame = |time: F| {
        object(vec![
            ("a", shaped(vec![time, 0., 0., 0., 0., 0.], &[2, 3])),
            ("time", JsValue::from(time)),
        ])
    };
    let msd = ElapsedMsd::new();
    let frames = list(vec![frame(0.), frame(1.), frame(3.), frame(4.)]);
    let result = ok(msd.compute(&frames));
    assert_eq!(result.inner.lag_times.to_vec(), [0., 1., 2., 3., 4.]);
    assert_eq!(result.inner.counts.to_vec(), [4, 2, 1, 2, 1]);
    assert_eq!(result.inner.mean.to_vec(), [0., 0.5, 2., 4.5, 8.]);
    assert_eq!(
        result.inner.per_item.column(0).to_vec(),
        [0., 1., 4., 9., 16.]
    );
    assert_eq!(result.inner.per_item.column(1).to_vec(), [0.; 5]);
    assert!(msd.compute(&list(vec![frame(1.), frame(1.)])).is_err());
}

#[wasm_bindgen_test]
fn time_series_curve_feeds_a_fit_through_its_handle() {
    // Item 0 steps +1 along x every frame, item 1 stays put.
    let frames = list(
        (0..3)
            .map(|t| {
                object(vec![
                    ("a", shaped(vec![t as F, 0.0, 0.0, 5.0, 5.0, 5.0], &[2, 3])),
                    ("dt", JsValue::from(0.5)),
                ])
            })
            .collect(),
    );
    let msd = ok(Msd::new(2, None, None, None));
    let curve = ok(msd.compute(&frames));
    assert_eq!(curve.inner.lag_times.to_vec(), [0.0, 0.5, 1.0]);
    assert_eq!(curve.inner.values.column(0).to_vec(), [0.0, 0.5, 2.0]);

    let curve_js = JsValue::from(curve);
    let fit = ok(ok(LinearFit::new(0.0, 1.0)).compute(&object(vec![
        ("correlation", curve_js.clone()),
        ("channel", JsValue::from(0)),
    ])));
    assert!(fit.inner.slope > 0.0);
    // The handle was borrowed, not consumed.
    assert!(TimeCorrelation::try_from_js_value(curve_js).is_ok());

    let json = ok(fit.to_json());
    assert!(get(&json, "slope").as_f64().unwrap() > 0.0);

    let derivative = ok(ok(Derivative::new("central")).compute(&object(vec![
        ("series", shaped(vec![0.0, 1.0, 2.0, 3.0], &[4, 1])),
        ("dt", JsValue::from(1.0)),
    ])));
    // One channel in, one channel out (the stencil sets the row count).
    assert_eq!(derivative.shape()[1], 1);
}

/// `Ttcf` reads `T × trajectories` matrices; `observable` is optional and
/// pairs with the flux of its own trajectory at frame zero.
#[wasm_bindgen_test]
fn ttcf_reads_an_optional_observable() {
    let flux = || shaped(vec![2.0, -2.0, 3.0, 1.0, 1.0, 3.0], &[3, 2]);
    let dt = || JsValue::from(0.5);
    let ttcf = Ttcf::new(2);

    let auto = ok(ttcf.compute(&object(vec![("flux", flux()), ("dt", dt())])));
    assert_eq!(auto.inner.lag_times.to_vec(), [0.0, 0.5, 1.0]);
    assert_eq!(auto.inner.values.column(0).to_vec(), [4.0, 2.0, -2.0]);

    let observable = shaped(vec![1.0, -1.0, 0.0, 4.0, 5.0, 2.0], &[3, 2]);
    let cross = ok(ttcf.compute(&object(vec![
        ("flux", flux()),
        ("observable", observable),
        ("dt", dt()),
    ])));
    assert_eq!(cross.inner.values.column(0).to_vec(), [2.0, -4.0, 3.0]);

    // An observable on another grid is the core's refusal.
    let short = shaped(vec![1.0, 0.0, 5.0], &[3, 1]);
    let err = message(ttcf.compute(&object(vec![
        ("flux", flux()),
        ("observable", short),
        ("dt", dt()),
    ])));
    assert!(err.contains("shape"), "{err}");
}

/// `Vacf` folds one `{ a, dt }` record per frame through the core
/// accumulator; `a` is that frame's flat velocities.
#[wasm_bindgen_test]
fn vacf_folds_one_velocity_record_per_frame() {
    let frames = list(
        (0..4)
            .map(|t| {
                let v = if t % 2 == 0 { 1.0 } else { -1.0 };
                object(vec![("a", reals(&[v, 0.5])), ("dt", JsValue::from(1.0))])
            })
            .collect(),
    );
    let vacf = ok(Vacf::new(2, None, None, Some("keep".into())));
    let curve = ok(vacf.compute(&frames));
    assert_eq!(curve.inner.lag_times.to_vec(), [0.0, 1.0, 2.0]);
    let c = curve.inner.values.column(0).to_vec();
    for (got, want) in c.iter().zip([0.625, -0.375, 0.625]) {
        assert!((got - want).abs() < 1e-12, "{c:?}");
    }
    // A frame that changes `dt` is the accumulator's refusal.
    let ragged = list(vec![
        object(vec![("a", reals(&[1.0])), ("dt", JsValue::from(1.0))]),
        object(vec![("a", reals(&[1.0])), ("dt", JsValue::from(2.0))]),
    ]);
    assert!(message(vacf.compute(&ragged)).contains("dt"));
}

#[wasm_bindgen_test]
fn rmsf_fits_frames_and_preserves_empty_residues() {
    let first = object(vec![
        ("positions", reals(&[0., 0., 0.])),
        ("reference", reals(&[3., 0., 0.])),
    ]);
    let next = object(vec![("positions", reals(&[2., 0., 0.]))]);
    let rmsf = Rmsf::new();
    let out = ok(rmsf.compute(&list(vec![first.clone(), next.clone()])));
    assert_eq!(out.inner.rmsf[0], 0.);
    assert!(message(rmsf.compute(&list(vec![next, first]))).contains("reference"));
    let mapping = |index| {
        object(vec![
            ("residue_indices", naturals(&[index])),
            ("masses", reals(&[1.])),
            ("n_residues", JsValue::from(2)),
        ])
    };
    assert_eq!(ok(out.residues(&mapping(1))), [-1., 0.]);
    assert!(message(out.residues(&mapping(2))).contains("residue_indices"));
}

/// `EnergyDrift` folds one `{ time, energy }` record per sample: E = −100 +
/// 0.002 t over four samples of four atoms drifts 5e-4 per atom per unit time.
#[wasm_bindgen_test]
fn energy_drift_folds_one_record_per_sample() {
    let samples = list(
        (0..4)
            .map(|t| {
                let time = f64::from(t);
                object(vec![
                    ("time", JsValue::from(time)),
                    ("energy", JsValue::from(-100.0 + 0.002 * time)),
                ])
            })
            .collect(),
    );
    let out = ok(ok(EnergyDrift::new(4)).compute(&samples));
    assert!(
        (out.inner.drift / 5e-4 - 1.0).abs() < 1e-10,
        "{}",
        out.inner.drift
    );
    assert_eq!(out.inner.n_samples, 4);
    // Time that does not advance is the accumulator's refusal.
    let stuck = list(vec![
        object(vec![
            ("time", JsValue::from(1.0)),
            ("energy", JsValue::from(0.0)),
        ]),
        object(vec![
            ("time", JsValue::from(1.0)),
            ("energy", JsValue::from(0.0)),
        ]),
    ]);
    assert!(message(ok(EnergyDrift::new(1)).compute(&stuck)).contains("time"));
}

#[wasm_bindgen_test]
fn dielectric_and_spectroscopy_take_partitions_and_flat_rows() {
    let moments = ok(DipoleMoment::new().compute(&object(vec![
        (
            "positions",
            shaped(vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0], &[1, 2, 3]),
        ),
        ("charges", reals(&[1.0, -1.0])),
        ("partition", naturals(&[0, 0])),
    ])));
    assert_eq!(moments.inner.moments.dim(), (1, 1, 3));
    assert_eq!(moments.inner.moments[[0, 0, 0]], -1.0);

    let energy = ok(
        ok(KineticEnergy::new("real", None, None)).compute(&object(vec![
            ("masses", reals(&[1.0, 1.0])),
            ("velocities", reals(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0])),
        ])),
    );
    assert!(energy.inner.energy > 0.0);
    assert!(ok(energy.temperature(6)) > 0.0);

    let alpha: Vec<F> = (0..24).map(|i| i as F).collect();
    let parts = ok(PolarizabilityParts::new().compute(&object(vec![("alpha", reals(&alpha))])));
    assert_eq!(parts.inner.isotropic.nrows(), 4);
}

#[wasm_bindgen_test]
fn site_rdf_keeps_directed_sites() {
    let sites = [[0., 0., 0.], [1.25, 0., 0.]];
    let search = crate::core::NeighborQuery::new(&frame(&sites, 8., true), 2.).unwrap();
    let tables = list(
        [0., 4.]
            .map(|x| {
                let pairs = search.query(&frame(&[[x, 0., 0.]], 8., true)).unwrap();
                object(vec![("pairs", pairs.into())])
            })
            .into(),
    );
    let rdf = ok(SiteRdf::new(4, 2., 0.));
    let result = ok(rdf.compute(&tables));
    assert_eq!(result.inner.n_r.dim(), (1, 2, 4));
    assert_eq!(result.inner.n_r[[0, 0, 0]], 1.);
    assert_eq!(result.inner.cdf[[0, 1, 2]], 0.5);
    assert!(!get(&ok(result.to_json()), "cdf").is_undefined());
    let half = list(vec![object(vec![(
        "pairs",
        neighbors(&sites, 8., 2.).into(),
    )])]);
    assert!(message(rdf.compute(&half)).contains("NeighborQuery.query"));
}

#[wasm_bindgen_test]
fn structure_and_distributions_fold_their_frames() {
    let sites = lattice(3);
    let tables: Vec<JsValue> = (0..2)
        .map(|_| object(vec![("pairs", neighbors(&sites, 3.0, 1.4).into())]))
        .collect();
    let rdf = ok(ok(Rdf::new(10, 1.4, 0.0, None)).compute(&list(tables)));
    assert_eq!(rdf.inner.n_frames, 2);
    assert_eq!(rdf.inner.rdf.len(), 10);

    let df = ok(DistributionFunction::new(
        "distance",
        &ok(Axis::new(0.0, 2.0, 4)),
    ));
    let result = ok(df.compute(&list(vec![object(vec![
        ("positions", reals(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0])),
        ("tuples", naturals(&[0, 1])),
    ])])));
    assert_eq!(result.inner.n_raw_samples, 1);

    let a_frame = |data: Vec<(&str, JsValue)>| list(vec![object(data)]);
    let err = message(ok(Rdf::new(10, 1.4, 0.0, None)).compute(&a_frame(vec![])));
    assert!(err.contains("pairs"), "{err}");
}

#[wasm_bindgen_test]
fn presence_round_trips_into_survival_through_to_json() {
    let near = [[1.0, 1.0, 1.0], [1.5, 1.0, 1.0]];
    let frames: Vec<JsValue> = (0..3).map(|_| neighbors(&near, 10.0, 2.0).into()).collect();
    let presence =
        ok(ok(PairPresence::new(1.0, false, None))
            .compute(&object(vec![("frames", list(frames))])))
        .expect("the pair is present");
    let values = get(&ok(presence.to_json()), "values");
    let tcf = ok(
        ok(Survival::new("continuous", 2, None, None)).compute(&object(vec![
            ("presence", values.clone()),
            ("dt", JsValue::from(1.0)),
        ])),
    );
    assert_eq!(tcf.inner.values.column(0).to_vec(), [1.0, 1.0, 1.0]);

    // The previous conventions: options by name, their data as fields.
    let per_reference = ok(Survival::new(
        "continuous",
        2,
        Some("per_reference".into()),
        Some("inner".into()),
    ));
    let tcf = ok(per_reference.compute(&object(vec![
        ("presence", values.clone()),
        ("inner", values.clone()),
        ("dt", JsValue::from(1.0)),
        ("n_reference", JsValue::from(1)),
    ])));
    assert_eq!(tcf.inner.values.column(0).to_vec(), [1.0, 1.0, 1.0]);
    let missing = message(per_reference.compute(&object(vec![
        ("presence", values),
        ("dt", JsValue::from(1.0)),
    ])));
    assert!(missing.contains("inner"), "{missing}");
}

#[wasm_bindgen_test]
fn local_descriptor_frames() {
    let sites = [[0.; 3], [1., 0., 0.], [1.5, 0., 0.]];
    let data = object(vec![
        ("neighbors", neighbors(&sites, 10., 2.).into()),
        (
            "orientations",
            reals(&[1., 0., 0., 1., 1., 0., 0., 1., 1., 0., 0., 1.]),
        ),
    ]);
    let calc = ok(LocalDescriptors::new(
        1,
        Some("particle_local".into()),
        Some(1),
    ));
    let r = ok(calc.compute(&data));
    let amplitude = (3. / (8. * std::f64::consts::PI)).sqrt();
    assert!((r.inner.descriptor(0, 1, 1).unwrap().im - amplitude).abs() < 1e-12);
    assert_eq!(
        r.inner
            .features()
            .column(0)
            .iter()
            .filter(|&&x| x == 0.)
            .count(),
        1
    );
    let local = ok(LocalDescriptors::new(1, Some("neighborhood".into()), None));
    assert!(local.compute(&data).is_err());
    let input = object(vec![("neighbors", neighbors(&sites, 10., 2.).into())]);
    assert!(calc.compute(&input).is_err());
    assert!(
        (ok(local.compute(&input))
            .inner
            .descriptor(0, 1, 1)
            .unwrap()
            .re
            + amplitude)
            .abs()
            < 1e-12
    );
}

#[wasm_bindgen_test]
fn local_bond_projection_preserves_scale_and_undefined_directions() {
    let sites = [[0.0; 3], [2.0, 0.0, 0.0], [6.0; 3], [6.0; 3]];
    let data = object(vec![
        ("neighbors", neighbors(&sites, 12.0, 2.1).into()),
        ("proj_vectors", reals(&[3.0, 0.0, 0.0, 0.0, 2.0, 0.0])),
        (
            "orientations",
            reals(&[
                1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
            ]),
        ),
    ]);
    let result = ok(ok(LocalBondProjection::new().compute(&data)).to_json());
    let fields = super::wire::Fields::new(&result, "LocalBondProjectionResult").unwrap();
    let raw = fields.matrix("projections", None).unwrap();
    let normed = fields.matrix("normed_projections", None).unwrap();
    assert_eq!(raw, ndarray::array![[-6.0, 0.0], [0.0, 0.0]]);
    assert_eq!(normed.dim(), (2, 2));
    assert_eq!(normed.row(0).to_vec(), [-3.0, 0.0]);
    assert!(normed.row(1).iter().all(|v| v.is_nan()));
}

#[wasm_bindgen_test]
fn cubatic_frame_order() {
    let calc = ok(Cubatic::new(None, None, None, None, None, None));
    let frames = reals(&[1., 0., 0., 0., 0.5, 0.5, 0.5, 0.5]);
    let result = ok(calc.compute(&object(vec![("orientations", frames)])));
    let json = ok(result.to_json());
    assert!((get(&json, "order").as_f64().unwrap() - 1.).abs() < 1e-12);
    assert_eq!(Array::from(&get(&json, "particle_order")).length(), 2);
    for key in ["global_tensor", "cubatic_tensor"] {
        assert_eq!(Array::from(&get(&get(&json, key), "data")).length(), 81);
    }
    assert!(
        calc.compute(&object(vec![("directors", reals(&[0., 0., 1.]))]))
            .is_err()
    );
    assert!(
        calc.compute(&object(vec![
            ("orientations", reals(&[1., 0., 0., 0.])),
            ("directors", reals(&[0., 0., 1.])),
        ]))
        .is_err()
    );
}

#[wasm_bindgen_test]
fn bond_order_uses_pair_weights() {
    let sites = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let data = object(vec![
        ("neighbors", neighbors(&sites, 8.0, 1.1).into()),
        ("weights", reals(&[1.0, 3.0])),
    ]);
    // Orthogonal bonds have opposite sixth phases and P4(0) = 3/8.
    let psi = ok(ok(Hexatic::new(6)).compute(&data));
    assert!((psi.inner.psi[0].norm() - 0.5).abs() < 1e-12);
    let q = ok(ok(Steinhardt::new(vec![4], None, None, None)).compute(&data));
    assert!((q.inner.ql()[[0, 0]] - 0.875).abs() < 1e-12);
}

#[wasm_bindgen_test]
fn directed_bond_order_serializes_undefined_particles() {
    let sites = frame(&[[1., 1., 1.], [2., 1., 1.], [6., 6., 6.]], 8., false);
    let query = crate::core::NeighborQuery::new(&sites, 1.1).unwrap();
    let pairs = query.query(&sites).unwrap();
    let data = object(vec![("neighbors", pairs.into())]);
    let hexatic = ok(ok(Hexatic::new(6)).compute(&data));
    let psi = get(&ok(hexatic.to_json()), "psi");
    assert_eq!(get(&get(&psi, "0"), "re").as_f64(), Some(1.));
    for component in ["re", "im"] {
        assert!(get(&get(&psi, "2"), component).as_f64().unwrap().is_nan());
    }
    let order = ok(ok(Steinhardt::new(vec![4], None, Some(true), Some(true))).compute(&data));
    let features = get(&get(&ok(order.to_json()), "features"), "data");
    for index in ["4", "5"] {
        assert!(get(&features, index).as_f64().unwrap().is_nan());
    }
}

#[wasm_bindgen_test]
fn order_tables_flow_from_steinhardt_to_solid_liquid() {
    let sites = lattice(3);
    let table = neighbors(&sites, 3.0, 1.1);
    let table_js = JsValue::from(table);
    let q = ok(ok(Steinhardt::new(vec![6], None, None, None))
        .compute(&object(vec![("neighbors", table_js.clone())])));
    let qlm = q.qlm(6).expect("order 6 was computed");
    assert!(q.qlm(4).is_none());
    let solid = ok(ok(SolidLiquid::new(None, None, None)).compute(&object(vec![
        ("qlm", qlm.into()),
        ("neighbors", table_js.clone()),
    ])));
    assert_eq!(solid.inner.is_solid.len(), sites.len());
    // The neighbour table was borrowed twice and is still the caller's.
    assert_eq!(
        Neighbors::try_from_js_value(table_js).unwrap().n_pairs(),
        81
    );
}

#[wasm_bindgen_test]
fn environment_vector_threshold() {
    let sites = [[1., 1., 1.], [2., 1., 1.], [5., 1., 1.], [5., 2.125, 1.]];
    let input = object(vec![("neighbors", neighbors(&sites, 10., 1.25).into())]);
    for (threshold, register, count) in [(0.2, false, 4), (0.125, true, 2), (0.2, true, 1)] {
        let matcher = ok(EnvironmentMatch::new(threshold, Some(register), Some(1)));
        assert_eq!(ok(matcher.compute(&input)).inner.n_clusters, count);
    }
}

#[wasm_bindgen_test]
fn truncated_pca_serializes_full_variance() {
    let features = shaped(vec![2., 0., -2., 0., 0., 1., 0., -1.], &[4, 2]);
    let fit = ok(ok(Pca::new(1, Some(false))).compute(&object(vec![("features", features)])));
    let total = get(&ok(fit.to_json()), "total_variance").as_f64().unwrap();
    assert!((total - 10. / 3.).abs() < 1e-12);
}

#[wasm_bindgen_test]
fn cartesian_pca_projects_new_rows() {
    let features = shaped(vec![1.0, 7.0, 5.0, 7.0], &[2, 2]);
    let fit = ok(ok(Pca::new(1, Some(false))).compute(&object(vec![("features", features)])));
    let result = ok(fit.to_json());
    for (key, expected) in [
        ("axes", vec![1.0, 0.0]),
        ("variance", vec![8.0]),
        ("mean", vec![3.0, 7.0]),
        ("scale", vec![1.0, 1.0]),
    ] {
        assert_eq!(
            Float64Array::new(&get(&get(&result, key), "data")).to_vec(),
            expected
        );
    }
    let row = shaped(vec![8.0, 9.0], &[1, 2]);
    let scores = ok(fit.transform(&object(vec![("features", row)])));
    assert_eq!(Float64Array::new(&get(&scores, "data")).to_vec(), [5.0]);
    let bad = shaped(vec![8.0], &[1, 1]);
    assert!(message(fit.transform(&object(vec![("features", bad)]))).contains("n_cols"));
}

#[wasm_bindgen_test]
fn groups_take_any_partition_and_feature_matrix() {
    let sites = [
        [1.0, 1.0, 1.0],
        [1.5, 1.0, 1.0],
        [8.0, 8.0, 8.0],
        [8.5, 8.0, 8.0],
    ];
    let clusters = ok(ok(Cluster::new(None)).compute(&object(vec![(
        "pairs",
        neighbors(&sites, 20.0, 1.0).into(),
    )])));
    assert_eq!(clusters.inner.n_clusters, 2);

    let flat: Vec<F> = sites.iter().flatten().copied().collect();
    let com = ok(CenterOfMass::new().compute(&object(vec![
        ("positions", reals(&flat)),
        ("partition", clusters.into()),
        ("masses", reals(&[1.0; 4])),
    ])));
    assert_eq!(com.inner.centers.nrows(), 2);

    let features = shaped(vec![0.0, 0.0, 0.1, 0.0, 5.0, 5.0, 5.1, 5.0], &[4, 2]);
    let pca = ok(ok(Pca::new(1, None)).compute(&object(vec![("features", features)])));
    let kmeans =
        ok(ok(Kmeans::new(2, None, None)).compute(&object(vec![("features", pca.into())])));
    let labels = &kmeans.inner.labels;
    assert_eq!(labels[0], labels[1]);
    assert_ne!(labels[0], labels[2]);
    let gyration = ok(GyrationTensor::new().compute(&object(vec![
        ("positions", reals(&flat)),
        ("simbox", js_box(20.0)),
        ("partition", kmeans.into()),
        ("weights", reals(&[1.0; 4])),
    ])));
    assert_eq!(gyration.radius_of_gyration().len(), 2);
}

#[wasm_bindgen_test]
fn scattering_respects_the_box_and_requires_particles() {
    let debye = ok(StaticStructureFactorDebye::new(vec![0.0, 1.0], Some(0.0)));
    let pair = reals(&[-3.5, 0.0, 0.0, 3.5, 0.0, 0.0]);
    let raw = ok(debye.compute(&object(vec![("positions", pair.clone())])));
    assert_eq!(raw.inner.sk[0], 2.0);
    assert!((raw.inner.sk[1] - (1.0 + 7.0_f64.sin() / 7.0)).abs() < 1e-10);
    let free = JsBox {
        inner: cube_box(8.0, false),
    };
    let open = object(vec![("positions", pair.clone()), ("simbox", free.into())]);
    assert_eq!(ok(debye.compute(&open)).inner.sk, raw.inner.sk);
    let periodic = object(vec![("positions", pair.clone()), ("simbox", js_box(8.0))]);
    let wrapped = ok(debye.compute(&periodic));
    assert!((wrapped.inner.sk[1] - (1.0 + 1.0_f64.sin())).abs() < 1e-10);
    let iso = ok(StaticStructureFactorDirect::isotropic(0.5, 1));
    assert_eq!(ok(iso.compute(&periodic)).inner.sk[0], 2.0);
    let malformed = object(vec![("positions", pair), ("simbox", reals(&[8.0]))]);
    assert!(debye.compute(&malformed).is_err());
    let empty = object(vec![("positions", reals(&[])), ("simbox", js_box(8.0))]);
    assert!(debye.compute(&empty).is_err());
    assert!(iso.compute(&empty).is_err());
    let explicit = ok(StaticStructureFactorDirect::new(vec![0.0; 3]));
    assert!(explicit.compute(&empty).is_err());
}

#[wasm_bindgen_test]
fn environment_and_pmft_read_neighbour_handles() {
    let sites = lattice(3);
    let descriptors = ok(
        ok(LocalDescriptors::new(2, None, None)).compute(&object(vec![(
            "neighbors",
            neighbors(&sites, 3.0, 1.1).into(),
        )])),
    );
    assert_eq!(descriptors.inner.l_max, 2);

    let plane = [[1.0, 1.0, 0.0], [1.5, 1.0, 0.0], [1.0, 1.5, 0.0]];
    let pmft = ok(ok(PmftXy::new(1.0, 1.0, 4, 4)).compute(&object(vec![
        ("pairs", neighbors(&plane, 10.0, 1.0).into()),
        ("orientations", reals(&[0.0, 0.0, 0.0])),
    ])));
    assert_eq!(pmft.inner.density.dim(), (4, 4));
}

#[wasm_bindgen_test]
fn pmft_cross_orientations() {
    let points = frame(&[[1., 0., 0.], [5., 5., 0.]], 10., true);
    let query = frame(&[[0.; 3]], 10., true);
    let search = crate::core::NeighborQuery::new(&points, 1.5).unwrap();
    let pairs = search.query(&query).unwrap();
    let angles = reals(&[std::f64::consts::FRAC_PI_2]);
    let data = object(vec![
        ("pairs", pairs.into()),
        ("query_orientations", angles),
    ]);
    let xy = ok(ok(PmftXy::new(2., 2., 4, 4)).compute(&data));
    assert_eq!(xy.inner.raw_counts[[2, 1]], 1);
    assert!(message(ok(PmftXyt::new(2., 2., 4, 4, 4)).compute(&data)).contains("orientations"));
    assert!(message(ok(PmftR12::new(2., 2, 4, 4)).compute(&data)).contains("orientations"));
    let data = object(vec![
        ("pairs", search.query(&query).unwrap().into()),
        ("query_orientations", shaped(vec![0., 0., 0., 1.], &[1, 4])),
    ]);
    let xyz = ok(ok(PmftXyz::new(2., 2., 2., 4, 4, 4)).compute(&data));
    assert_eq!(xyz.inner.raw_counts[[1, 2, 2]], 1);
    let data = object(vec![
        ("pairs", search.query(&query).unwrap().into()),
        ("orientations", reals(&[0., 1.])),
        ("query_orientations", reals(&[std::f64::consts::FRAC_PI_2])),
    ]);
    let xyt = ok(ok(PmftXyt::new(2., 2., 4, 4, 4)).compute(&data));
    assert_eq!(xyt.inner.raw_counts[[2, 1, 2]], 1);
    let r12 = ok(ok(PmftR12::new(2., 2, 4, 4)).compute(&data));
    assert_eq!(r12.inner.raw_counts[[1, 0, 3]], 1);
}

#[cfg(feature = "voronoi")]
#[wasm_bindgen_test]
fn coordination_counts_periodic_images() {
    let cells = ok(RadicalVoronoi::new().compute(&object(vec![
        ("positions", reals(&[-0.5, 0., 0., 0.5, 0., 0.])),
        ("simbox", js_box(4.0)),
        ("radii", reals(&[0.; 2])),
    ])));
    let calc = ok(ContinuousCoordination::new(None, None, None));
    let result = ok(calc.compute(&object(vec![("cells", cells.into())])));
    assert_eq!(result.inner.coord.dim(), (2, 3));
    assert!((result.inner.coord[[0, 0]] - 72. / 13.).abs() < 1e-12);
}

#[wasm_bindgen_test]
fn coordination_imported_faces() {
    let square = object(vec![
        ("volumes", reals(&[16.])),
        ("offsets", naturals(&[0, 4])),
        ("neighbors", naturals(&[0; 4])),
        ("weights", reals(&[4.; 4])),
        ("distances", reals(&[4.; 4])),
        ("dimension", JsValue::from(2)),
    ]);
    let cells = ok(VoronoiCells::from_faces(&square));
    assert_eq!(cells.inner.faces[0][0].pyramid_volume, 4.);
    let input = object(vec![("cells", cells.into())]);
    for log in [true, false] {
        for exp in [true, false] {
            let calc = ok(ContinuousCoordination::new(
                Some(vec![-1., 0.5, -1.]),
                Some(log),
                Some(exp),
            ));
            let result = ok(calc.compute(&input));
            assert_eq!(
                result.inner.coord.dim(),
                (1, 3 + usize::from(log) + usize::from(exp))
            );
            assert!(result.inner.coord.iter().all(|v| (v - 4.).abs() < 1e-12));
        }
    }
    let none = ok(ContinuousCoordination::new(
        Some(vec![]),
        Some(false),
        Some(false),
    ));
    assert_eq!(ok(none.compute(&input)).inner.coord.dim(), (1, 0));
    Reflect::set(&square, &"dimension".into(), &1.into()).unwrap();
    assert!(message(VoronoiCells::from_faces(&square)).contains("dimension"));
}

#[cfg(feature = "voronoi")]
#[wasm_bindgen_test]
fn voronoi_cells_feed_the_void_analysis() {
    let sites: Vec<F> = lattice(2).into_iter().flatten().collect();
    let cells = ok(RadicalVoronoi::new().compute(&object(vec![
        ("positions", reals(&sites)),
        ("simbox", js_box(2.0)),
        ("radii", reals(&[0.5; 8])),
    ])));
    let json = ok(cells.to_json());
    let vertices: Vec<Vec<[F; 3]>> =
        serde_wasm_bindgen::from_value(get(&json, "vertices")).unwrap();
    assert_eq!(vertices[0].len(), 8);
    assert!(vertices[0].contains(&[0.0; 3]));
    assert!(vertices[0].contains(&[1.0; 3]));
    let faces = Array::from(&Array::from(&get(&json, "faces")).get(0));
    assert_eq!(faces.length(), 6);
    let vectors: Vec<[F; 3]> = faces
        .iter()
        .filter(|face| get(face, "neighbor").as_f64() == Some(1.0))
        .map(|face| serde_wasm_bindgen::from_value(get(&face, "vector")).unwrap())
        .collect();
    assert_eq!(vectors.len(), 2);
    assert!(vectors.contains(&[0.0, 0.0, -1.0]));
    assert!(vectors.contains(&[0.0, 0.0, 1.0]));
    let total: F = cells.inner.volumes.iter().sum();
    assert!((total - 8.0).abs() < 1e-9, "cells tile the box: {total}");
    let voids = ok(VoronoiVoidAnalysis::new().compute(&object(vec![
        ("cells", cells.into()),
        (
            "is_void",
            list((0..8).map(|i| JsValue::from(i == 0)).collect()),
        ),
        ("box_volume", JsValue::from(8.0)),
    ])));
    assert!((voids.inner.void_fraction - 0.125).abs() < 1e-9);
}

// ------------------------------------------------------------------ errors

#[wasm_bindgen_test]
fn errors_are_the_core_compute_error() {
    // A missing field names the field.
    let err = message(
        ok(Msd::new(2, None, None, None)).compute(&list(vec![object(vec![(
            "a",
            shaped(vec![0.0; 6], &[2, 3]),
        )])])),
    );
    assert!(err.contains("Msd input `dt`"), "{err}");
    // An unknown choice lists the canonical names, from the core parser.
    let err = message(Survival::new("forever", 2, None, None));
    assert!(err.contains("continuous, intermittent"), "{err}");
    // A kernel's order is required where the core needs one and refused elsewhere.
    let err = message(Correlator::new(
        "legendre", 2, None, None, None, None, None, None, None,
    ));
    assert!(err.contains("required"), "{err}");
    let err = message(Correlator::new(
        "product",
        2,
        Some(2),
        None,
        None,
        None,
        None,
        None,
        None,
    ));
    assert!(err.contains("only legendre"), "{err}");
    let err = message(Correlator::new(
        "cosine", 2, None, None, None, None, None, None, None,
    ));
    assert!(err.contains("unknown LagKernelKind"), "{err}");
    // A zero origin stride is the core's refusal.
    let err = message(Msd::new(2, None, None, Some(0)));
    assert!(err.contains("stride"), "{err}");
    // A given constant reaches its core setter, which validates it.
    let err = message(KineticEnergy::new("real", Some(1.0), Some(0.0)));
    assert!(err.contains("boltzmann"), "{err}");
    // A core refusal is passed through unchanged.
    let err = message(LinearFit::new(0.9, 0.1));
    assert!(err.contains("out of range"), "{err}");
    // A handle of the wrong class is refused, not reinterpreted.
    let err = message(ok(LinearFit::new(0.0, 1.0)).compute(&object(vec![
        ("correlation", js_box(1.0)),
        ("channel", JsValue::from(0)),
    ])));
    assert!(err.contains("TimeCorrelation"), "{err}");
}

#[wasm_bindgen_test]
fn sasa_keeps_unselected_blockers() {
    for count in [
        1.5,
        f64::NAN,
        f64::INFINITY,
        js_sys::Number::MAX_SAFE_INTEGER,
    ] {
        assert!(Sasa::new(None, Some(count)).is_err());
    }
    let calc = ok(Sasa::new(Some(0.0), Some(1.0)));
    let input = object(vec![
        ("positions", shaped(vec![0., 0., 0., 1., 0., 0.], &[2, 3])),
        ("radii", reals(&[1., 1.])),
        ("residues", naturals(&[1, 0])),
        ("selection", list(vec![true.into(), false.into()])),
    ]);
    let result = ok(ok(calc.compute(&input)).to_json());
    let areas = get(&result, "areas");
    assert_eq!(get(&areas, "0").as_f64(), Some(-1.0));
    assert_eq!(get(&areas, "1").as_f64(), Some(0.0));
    for key in ["selection", "residues"] {
        let original = get(&input, key);
        Reflect::set(&input, &key.into(), &true.into()).unwrap();
        assert!(calc.compute(&input).is_err());
        // A second read of either optional property throws.
        let getter = Closure::once_into_js(move || original);
        let descriptor = object(vec![("get", getter)]);
        let target: &Object = input.unchecked_ref();
        Object::define_property(target, &key.into(), descriptor.unchecked_ref());
    }
    assert!(calc.compute(&input).is_ok());
}

#[wasm_bindgen_test]
fn protein_torsions() {
    let torsions = ok(ProteinTorsions::new("phi"));
    let data = object(vec![
        (
            "atom_names",
            list(vec!["C".into(), "N".into(), "CA".into(), "C".into()]),
        ),
        ("atom_residues", naturals(&[0, 1, 1, 1])),
        ("residue_names", list(vec!["ALA".into(), "GLY".into()])),
        ("residue_chains", naturals(&[0, 0])),
        (
            "positions",
            shaped(
                vec![0., 1., 0., 0., 0., 0., 1., 0., 0., 1., 0., 1.],
                &[1, 4, 3],
            ),
        ),
        ("boxes", list(vec![js_box(10.)])),
    ]);
    let result = ok(torsions.compute(&data));
    assert_eq!(result.inner.residues, [1]);
    assert_eq!(result.inner.angles[[0, 0]], std::f64::consts::FRAC_PI_2);
    Reflect::set(&data, &"atom_names".into(), &list(vec![1.into()])).unwrap();
    assert!(torsions.compute(&data).is_err());
}

#[wasm_bindgen_test]
fn lab_density_counts_empty_frames_and_serializes_exact_visits() {
    let grid = ok(RegularGrid::new(
        vec![0.0; 3],
        vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        vec![1; 3],
        vec![0; 3],
    ));
    let lab = ok(LabDensity::new(&grid));
    let frame = |values: &[F]| object(vec![("positions", reals(values))]);
    let mut result = ok(lab.compute(&list(vec![frame(&[1.0; 3]), frame(&[])])));
    assert_eq!(result.inner.n_frames, 2);
    assert_eq!(result.inner.density[[0, 0, 0]], 0.5);
    let counts = get(&ok(result.to_json()), "counts");
    assert_eq!(get(&get(&counts, "data"), "0").as_f64(), Some(1.0));
    std::rc::Rc::make_mut(&mut result.inner).counts[[0, 0, 0]] = 1 << 53;
    assert!(result.to_json().is_err());
    assert!(lab.compute(&list(vec![frame(&[F::NAN; 3])])).is_err());
}

#[wasm_bindgen_test]
fn hbond_topology_sites() {
    let q = [-0.4, 0.2, 0.0];
    let h = ok(HBonds::guess_hydrogens(
        &[16., 2., 1.],
        &q,
        Some(vec![0, 1, 1]),
        Some(1.5),
        Some(2.5),
        Some(0.1),
    ));
    assert_eq!(h, [1, 2]);
    assert_eq!(
        ok(HBonds::guess_acceptors(&q, Some(vec![0, 1, 0]), Some(-0.3))),
        [0, 2]
    );
    let mut graph = crate::core::Topology::new(3);
    assert!(HBonds::donor_hydrogen_pairs(&graph, &h).is_err());
    graph.add_bonds(&[0, 1, 0, 2]).unwrap();
    assert_eq!(ok(HBonds::donor_hydrogen_pairs(&graph, &h)), [0, 1, 0, 2]);
}

#[wasm_bindgen_test]
fn helix_geometry_splits_gaps_and_uses_reference() {
    let points = (0..10)
        .flat_map(|i| {
            let [x, y] = [[1., 0.], [0., 1.], [-1., 0.], [0., -1.]][i % 4];
            [x, y, i as F]
        })
        .collect();
    let data = object(vec![
        ("positions", shaped(points, &[1, 10, 3])),
        (
            "residue_indices",
            naturals(&[0, 1, 2, 3, 4, 5, 6, 7, 8, 11]),
        ),
    ]);
    let helix = ok(HelixGeometry::new(Some(vec![0., 0., -2.])));
    let result = ok(helix.compute(&data));
    assert_eq!(result.inner.local_axes.dim(), (1, 6, 3));
    assert_eq!(result.inner.global_tilts[[0, 0]], 0.);
    assert!(HelixGeometry::new(Some(vec![0.; 3])).is_err());
    Reflect::set(&data, &"residue_indices".into(), &naturals(&[0; 10])).unwrap();
    assert!(helix.compute(&data).is_err());
}

#[wasm_bindgen_test]
fn rmsd_weighted_groups_share_the_fit() {
    let compute = |weights: &[F]| {
        let reference = vec![0., 0., 0., 1., 0., 0., 0., 1., 0., 2., 0., 0.];
        let mut mobile = reference.clone();
        mobile[9] += 2.;
        Rmsd::new().compute(&object(vec![
            ("positions", shaped(mobile, &[1, 4, 3])),
            ("reference", shaped(reference, &[4, 3])),
            ("fit", naturals(&[0, 1, 2])),
            ("groups", list(vec![naturals(&[0, 3]), naturals(&[3])])),
            ("weights", reals(&[1., 2., 1.])),
            ("group_weights", reals(weights)),
        ]))
    };
    let result = ok(compute(&[3., 1., 2.]));
    assert_eq!(result.inner.fitted[0], 0.);
    assert_eq!(result.inner.groups.row(0).to_vec(), [1., 2.]);
    assert!(message(compute(&[1.])).contains("group_weights"));
}

mod bat;

#[wasm_bindgen_test]
fn linear_density_uses_compound_weights() {
    let method = ok(LinearDensity::new(Some(2.0)));
    let frames = |labels: &[u32], masses: &[F], periodic| {
        let simbox = JsBox {
            inner: cube_box(8., periodic),
        };
        list(vec![object(vec![
            ("positions", reals(&[1., 0., 0., 5., 0., 0.])),
            ("charges", reals(&[1., -2.])),
            ("masses", reals(masses)),
            ("simbox", simbox.into()),
            ("partition", naturals(labels)),
        ])])
    };
    let result = ok(method.compute(&frames(&[4, 4], &[1., 3.], true)));
    assert_eq!(result.inner.mass_density.dim(), (3, 4));
    assert!(result.inner.charge_density[[0, 2]] < 0.);
    assert!(result.to_json().is_ok());
    assert!(method.compute(&frames(&[4], &[1., 3.], true)).is_err());
    assert!(method.compute(&frames(&[4, 4], &[0., 0.], true)).is_err());
    assert!(method.compute(&frames(&[4, 4], &[1., 3.], false)).is_err());
}

#[wasm_bindgen_test]
fn residue_contacts_preserve_topology_and_pair_order() {
    let mut atoms = molrs::core::Block::new();
    atoms
        .insert("res_id", ndarray::array![1_u64, 1, 2, 3].into_dyn(), None)
        .unwrap();
    atoms
        .insert(
            "name",
            ndarray::Array1::from_vec(["CA", "CB", "ca", "O"].map(String::from).to_vec())
                .into_dyn(),
            None,
        )
        .unwrap();
    let mut frame = molrs::core::Frame::new();
    frame.insert("atoms", atoms);
    let topology: JsValue = Frame::from_rs(frame).unwrap().into();
    let data = object(vec![
        ("topology", topology.clone()),
        (
            "positions",
            shaped(
                vec![0., 0., 0., 8., 0., 0., 9., 0., 0., 3., 0., 0.],
                &[1, 4, 3],
            ),
        ),
        ("boxes", list(vec![js_box(10.)])),
        ("residue_pairs", naturals(&[1, 0, 2, 0])),
    ]);
    let soft = ok(ResidueContacts::new(Some("closest".into()), None, Some(2.)));
    let out = ok(soft.compute(&data));
    assert!((out.inner.distances[[0, 0]] - 2. / (2. + 2_f64.ln())).abs() < 1e-12);
    let ca = ok(ResidueContacts::new(Some("ca".into()), None, None));
    let out = ok(ca.compute(&data));
    assert_eq!(out.inner.retained, [true, false]);
    assert_eq!(out.inner.residue_pairs, ndarray::array![[1, 0]]);
    assert!(ResidueContacts::new(None, None, Some(-1.)).is_err());
    assert!(
        Frame::try_from_js_value(topology)
            .unwrap()
            .has("atoms")
            .unwrap()
    );
}
