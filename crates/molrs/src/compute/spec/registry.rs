//! [`ComputeSpec::all`] — the one list of every public compute type.

use std::sync::LazyLock;

use crate::compute::ElapsedMsd;
use crate::compute::HelixGeometry;
use crate::compute::LinearDensity;
use crate::compute::PersistenceLength;
use crate::compute::ProteinTorsions;
use crate::compute::Rmsd;
use crate::compute::Rmsf;
use crate::compute::SiteRdf;
use crate::compute::{
    AngularSeparationGlobal, AngularSeparationNeighbor, BinaryTransport, BondOrientationalOrder,
    CenterOfMass, CloseContacts, Cluster, CombinedDistribution, ComputeSpec, ConductivitySumRule,
    ContactSurvival, ContinuousCoordination, CoordinationEnvironment, CorrelationFunction,
    Correlator, Cubatic, CumulativeTrapezoid, CurrentAcf, DebyeFit, Derivative, Described,
    DiffractionPattern, DipoleAcf, DipoleAutocorrelationSpectrum, DipoleMoment,
    DipoleRateCrossSpectrum, DisplacementShells, DistributionFunction, EinsteinHelfandSpectrum,
    EnergyDrift, EnvironmentMatch, FreeVolume, GaussianDensity, GreenKuboSpectrum, GyrationTensor,
    HBonds, Hexatic, InertiaTensor, InternalCoordinate, KineticEnergy, Kmeans, KramersKronig,
    LabDensity, LinearFit, LocalBondProjection, LocalDensity, LocalDescriptors, MassDensity, Msd,
    Nematic, OnsagerCorrelation, OriginMoments, PairPresence, Pca, Percolation, Plateau, Pmft,
    PolarizabilityParts, PoreSizeDistribution, R12, RamanSpectrum, Rdf, ReorientationAcf,
    RingPiercing, RotationalAutocorrelation, RouseModes, RouteAgreement, SiteExchange, SolidLiquid,
    SpatialDistribution, Spectrum, SphereVoxelization, StateTransitions, StaticDielectric,
    StaticStructureFactorDebye, StaticStructureFactorDirect, Steinhardt, Survival, TorsionStates,
    Ttcf, Unwrap, Vacf, VanHove, Xy, Xyt, Xyz,
};
use crate::compute::{Bat, BatCartesian, BatOrder};

static ALL: LazyLock<Vec<ComputeSpec>> = LazyLock::new(|| {
    [
        // time series: the estimator, its surfaces, the series operations
        Correlator::spec(),
        Msd::spec(),
        ElapsedMsd::spec(),
        PersistenceLength::spec(),
        Vacf::spec(),
        BinaryTransport::spec(),
        Rmsd::spec(),
        RouseModes::spec(),
        OriginMoments::spec(),
        BatOrder::spec(),
        Bat::spec(),
        BatCartesian::spec(),
        ProteinTorsions::spec(),
        TorsionStates::spec(),
        StateTransitions::spec(),
        CoordinationEnvironment::spec(),
        SiteExchange::spec(),
        DisplacementShells::spec(),
        OnsagerCorrelation::spec(),
        DipoleAcf::spec(),
        CurrentAcf::spec(),
        Ttcf::spec(),
        ReorientationAcf::spec(),
        RotationalAutocorrelation::spec(),
        Survival::spec(),
        ContactSurvival::spec(),
        EnergyDrift::spec(),
        Rmsf::spec(),
        Derivative::spec(),
        Unwrap::spec(),
        Spectrum::spec(),
        // fits
        CumulativeTrapezoid::spec(),
        DebyeFit::spec(),
        LinearFit::spec(),
        Plateau::spec(),
        // dielectric, spectroscopy and their checks
        KineticEnergy::spec(),
        DipoleMoment::spec(),
        StaticDielectric::spec(),
        EinsteinHelfandSpectrum::spec(),
        GreenKuboSpectrum::spec(),
        DipoleRateCrossSpectrum::spec(),
        DipoleAutocorrelationSpectrum::spec(),
        KramersKronig::spec(),
        ConductivitySumRule::spec(),
        RouteAgreement::spec(),
        PolarizabilityParts::spec(),
        RamanSpectrum::spec(),
        // binned and gridded structure
        Rdf::spec(),
        SiteRdf::spec(),
        CorrelationFunction::spec(),
        MassDensity::spec(),
        LinearDensity::spec(),
        LocalDensity::spec(),
        GaussianDensity::spec(),
        SphereVoxelization::spec(),
        LabDensity::spec(),
        SpatialDistribution::spec(),
        DistributionFunction::<InternalCoordinate>::spec(),
        CombinedDistribution::<2>::spec(),
        StaticStructureFactorDebye::spec(),
        StaticStructureFactorDirect::spec(),
        DiffractionPattern::spec(),
        // dynamics
        PairPresence::spec(),
        VanHove::spec(),
        HBonds::spec(),
        HelixGeometry::spec(),
        // order and environment
        Steinhardt::spec(),
        Hexatic::spec(),
        SolidLiquid::spec(),
        ContinuousCoordination::spec(),
        Nematic::spec(),
        Cubatic::spec(),
        BondOrientationalOrder::spec(),
        LocalDescriptors::spec(),
        LocalBondProjection::spec(),
        EnvironmentMatch::spec(),
        AngularSeparationGlobal::spec(),
        AngularSeparationNeighbor::spec(),
        Pmft::<R12>::spec(),
        Pmft::<Xy>::spec(),
        Pmft::<Xyt>::spec(),
        Pmft::<Xyz>::spec(),
        // groups and features
        Cluster::spec(),
        Percolation::spec(),
        RingPiercing::spec(),
        CloseContacts::spec(),
        crate::compute::ResidueContacts::spec(),
        CenterOfMass::spec(),
        GyrationTensor::spec(),
        InertiaTensor::spec(),
        Pca::spec(),
        Kmeans::spec(),
        FreeVolume::spec(),
        crate::compute::Sasa::spec(),
        PoreSizeDistribution::spec(),
    ]
    .into_iter()
    .chain(voronoi_specs())
    .collect()
});

#[cfg(feature = "voronoi")]
fn voronoi_specs() -> Vec<ComputeSpec> {
    use crate::compute::{
        FiniteFieldPolarizability, RadicalVoronoi, VoronoiDomainAnalysis, VoronoiIntegration,
        VoronoiVoidAnalysis,
    };
    vec![
        RadicalVoronoi::spec(),
        VoronoiIntegration::spec(),
        VoronoiDomainAnalysis::spec(),
        VoronoiVoidAnalysis::spec(),
        FiniteFieldPolarizability::spec(),
    ]
}

#[cfg(not(feature = "voronoi"))]
fn voronoi_specs() -> Vec<ComputeSpec> {
    Vec::new()
}

impl ComputeSpec {
    /// The descriptor of every public compute type compiled into this build,
    /// one per name (each `Pmft<C>` instantiation is its own entry).
    pub fn all() -> &'static [ComputeSpec] {
        &ALL
    }

    /// The descriptor named `name`.
    pub fn find(name: &str) -> Option<&'static ComputeSpec> {
        ALL.iter().find(|spec| spec.name == name)
    }
}

#[cfg(test)]
mod tests;
