# Compute

Trajectory and structure analyses, reached as `mp.compute.<Name>`.

Numerical kernels live in the native core, and there is no second science
implementation in Python. Every class on `mp.compute` is the native core
type of the same name, beside the two structural protocols `Compute` and
`Stream`; there is no wrapper and no free function.

## A compute is configured once and fed data by keyword

Every analysis is a class with one method. The constructor takes the
configuration that defines the measurement — bins, cutoffs, `max_lag`, a
window, a tolerance — and nothing else. `compute(...)` takes the data, always
by keyword: arrays, the sample interval `dt`, neighbour tables, a partition,
or the result of another compute. The streams `PersistenceLength`, `Msd`, `ElapsedMsd`,
[`Rmsf`](../compute/rmsf.md), `Vacf`, `ContactSurvival`, `EnergyDrift`, `Rdf`
and `SiteRdf` have no `compute`. `x.accumulator()` hands out an accumulator that
takes one frame per `push(...)`, and `finish()` reads the result. Every
optional setting defaults to `None`,
which means "the core default"; `X.spec()` lists a class's parameters with
their defaults and `x.tunables()` reads an instance's.

For [irregular sampling](../compute/msd.md#irregular-sampling), use
`ElapsedMsd().accumulator()` and `push(a, time=t, simbox=None)` with continuous
`(N, D)` positions and strictly increasing finite times. After at least one
frame, `finish()` returns an `ElapsedMsdResult` with sorted `lag_times`,
integer origin `counts` and `mean` of shape `(K,)`, and `per_item` of shape
`(K, N)`. Each exact time difference has its own row. Zero lag counts all
frames. You can keep pushing after reading the result.

`ResidueContacts` reads topology metadata from a `Frame`. Pulling coordinates out of
a frame is your step, through the Frame/Block API (`frame.coords`,
`frame["atoms"]["q"]`, `frame.box`), and stacking frames into a `(T, N, 3)`
array is one `numpy.stack`. Cutoff-based analyses take neighbour tables built
with the core `mp.core.NeighborList` (`nl.build(frame.coords, frame.box)`,
then `nl.neighbors()`); a built `NeighborList` can also be handed over as is,
and the kernel streams its pairs without materialising a table.

For [weighted bond order](../compute/order.md#giving-bonds-different-weights),
`Steinhardt.compute` and `Hexatic.compute` take `neighbors=` and optional
`weights=`, a one-dimensional `float64` array aligned with the rows of the
`Neighbors` table. A half-shell row contributes to both endpoints. A directed
row contributes only to the query particle, and both indices must use the
same particle numbering. Weights default to one. Particles without usable
outgoing bonds have NaN order parameters.

## A raw curve, then a fit, then your prefactor

Every time correlation runs on one engine, `Correlator`. The chemistry-named
classes are configurations of it with the defining settings fixed: `Msd`,
`Vacf`, `OnsagerCorrelation`, `DipoleAcf`, `CurrentAcf`, `ReorientationAcf`,
`RotationalAutocorrelation` and `Survival`. Each returns a `TimeCorrelation`:
`lag_times` and `values[lag, channel]`, nothing derived. A correlation with no
named class — a VCD or ROA cross term, a rate cross-correlation — is a
`Correlator` built directly.

A fit is a compute whose input is that curve: `LinearFit`, `Plateau`,
`DebyeFit` and `CumulativeTrapezoid` take `correlation=` and `channel=`. The SI
prefactor is the last step, in your script:

| Layer | Role | Examples |
|-------|------|----------|
| Series | build the time series a correlation needs | your own arrays, `DipoleMoment`, `Derivative`, `Unwrap`, `PolarizabilityParts` |
| Raw curve | the correlation, as a `TimeCorrelation` | `Msd`, `Vacf`, `OnsagerCorrelation`, `DipoleAcf`, `CurrentAcf`, `ReorientationAcf`, `Survival`, `Correlator` |
| Fit or transform | slope, plateau, running integral, spectrum | `LinearFit`, `Plateau`, `DebyeFit`, `CumulativeTrapezoid`, `Spectrum`, the ε(ω) routes |
| Scale | MD → SI prefactor in your script | $1/(2d)$ for self-diffusion from an MSD slope, $1/(6 V k_B T)$ for Einstein conductivity, $1/(3 V k_B T)$ for Green–Kubo conductivity |

There is no all-in-one recipe class that would bury the fit window and the
unit conversion in a library default. The [MSD](../compute/msd.md),
[PMSD](../compute/pmsd.md), [JACF](../compute/jacf.md) and
[Dielectric](../compute/dielectric.md) pages show each composition.

!!! warning "Time unit"
    The composed routes work in **femtoseconds**: pass `dt` in fs, and the
    S/m prefactor on the [PMSD](../compute/pmsd.md) page
    ($3.0988\times10^{9}$) assumes a slope in
    $e^2\,\text{Å}^2\,\text{fs}^{-1}$. A `dt` in picoseconds makes the lag
    axis 1000× too short and the conductivity 1000× too large.

!!! note "Analysis units (LAMMPS *real*)"
    Length **Å**, charge **e**, **time fs**, volume Å³, temperature K.
    Vibrational spectra report cm⁻¹. The GROMACS readers convert nm to Å,
    so their frames need no rescaling. Displacement correlations need
    **unwrapped** coordinates; given each frame's box
    (`push(positions, dt=..., simbox=box)`), `Msd` refuses a wrapped
    trajectory, and `Unwrap` produces the continuous one.

## Family index

Like freud's [API modules](https://freud.readthedocs.io/en/stable/), each
analysis family has its own page under [Compute](../compute/index.md).

| Family | Exports on `molpy.compute` | Guide |
|--------|-----------------|-------|
| neighbour search | `mp.core.NeighborList`, `mp.core.Neighbors` (core, not on `molpy.compute`) | [NeighborList](../compute/neighborlist.md) |
| rdf | `Rdf`, `SiteRdf`, `CorrelationFunction` | [RDF](../compute/rdf.md) |
| density | `LinearDensity`, `LocalDensity`, `GaussianDensity`, `LabDensity`, `SphereVoxelization` | [Density](../compute/density.md) |
| diffraction | `StaticStructureFactorDebye`, `StaticStructureFactorDirect`, `DiffractionPattern` | [Diffraction](../compute/diffraction.md) |
| porosity | `FreeVolume`, `PoreSizeDistribution`, `Sasa` | [Porosity](../compute/porosity.md) |
| pmft | `PmftXy`, `PmftXyt`, `PmftXyz`, `PmftR12` | [PMFT](../compute/pmft.md) and [query_orientations](../compute/pmft.md#different-query-and-point-populations) |
| distribution | `DistributionFunction`, `CombinedDistribution`, `Axis` | [Distribution](../compute/distribution.md) |
| internal coordinates | `BatOrder`, `Bat`, `BatCartesian` | [Bond-angle-torsion coordinates](../compute/distribution.md#reversible-bond-angle-torsion-coordinates) |
| protein torsions | `ProteinTorsions`, `ProteinTorsionsResult` | [Protein torsions](../compute/protein-torsions.md) |
| spatial | `SpatialDistribution`, `RegularGrid` | [Spatial](../compute/spatial.md) |
| order | `Steinhardt`, `Hexatic`, `SolidLiquid`, `ContinuousCoordination`, `Nematic`, `Cubatic` | [Order](../compute/order.md) |
| environment | `BondOrientationalOrder`, [`LocalDescriptors`](../compute/environment.md#bond-descriptors), `EnvironmentMatch`, `AngularSeparationNeighbor`, `AngularSeparationGlobal`, `LocalBondProjection` | [Environment](../compute/environment.md) |
| shape | `CenterOfMass`, `GyrationTensor`, `InertiaTensor`, `KineticEnergy` | [Shape](../compute/shape.md) |
| cluster | `Cluster` | [Cluster](../compute/cluster.md) |
| residue distances | `ResidueContacts` → `ResidueContactsResult` (minimum or soft minimum in Å for each frame and retained pair) | [Residue contacts](../compute/persist.md#residue-contact-distances) |
| built-structure checks | `Percolation`, `RingPiercing`, `CloseContacts` (on bonded, periodic snapshots: does the network span the cell, does a bond thread a ring, which unbonded atoms overlap) | — |
| decomposition | `Pca(n_components, *, standardize=None)` standardizes by default. Pass `False` for Cartesian covariance axes. `PcaResult.total_variance` includes discarded components. `PcaResult.transform(features=...)` reuses the fit. `Kmeans` clusters feature rows. | [Decomposition](../compute/decomposition.md) |
| hbond | `HBonds` (including `guess_hydrogens`, `guess_acceptors`, `donor_hydrogen_pairs`) | [HBond](../compute/hbond.md) |
| helix | `HelixGeometry` | [Helix geometry](../compute/helix.md) |
| voronoi | `RadicalVoronoi`, `VoronoiCells.vertices`, `VoronoiFace.vector`, `VoronoiIntegration`, `VoronoiDomainAnalysis`, `VoronoiVoidAnalysis`, `MolecularMoments`, `FiniteFieldPolarizability` | [Voronoi](../compute/voronoi.md) |
| rmsd | `Rmsd` | [RMSD](../compute/rmsd.md) |
| backbone correlation | `PersistenceLength` | [Polymer persistence length](../compute/shape.md#polymer-persistence-length) |
| msd | `Msd`, `Unwrap` → `LinearFit` | [MSD](../compute/msd.md) |
| rmsf | `Rmsf` → `RmsfResult.residues` | [RMSF](../compute/rmsf.md) |
| vacf | `Vacf` → `CumulativeTrapezoid` → `Plateau` | [VACF](../compute/vacf.md) |
| pmsd | `DipoleMoment` → `Msd` → `LinearFit` | [PMSD](../compute/pmsd.md) |
| jacf | `CurrentAcf` → `CumulativeTrapezoid` | [JACF](../compute/jacf.md) |
| driven conductivity | `Ttcf` → `CumulativeTrapezoid` | [Switch-on TTCF](../compute/jacf.md#conductivity-after-switching-on-a-field-ttcf) |
| onsager | `OnsagerCorrelation` | [Onsager](../compute/onsager.md) |
| persist | `PairPresence` → `Survival` | [Persist](../compute/persist.md) |
| van hove | `VanHove` | [Van Hove](../compute/van_hove.md) |
| reorientation | `ReorientationAcf`, `RotationalAutocorrelation` | [Reorientation](../compute/reorientation.md) |
| dielectric | `DipoleMoment`, `StaticDielectric`, `DipoleAcf`, the four ε(ω) routes, `DebyeFit`, `KramersKronig`, `RouteAgreement`, `ConductivitySumRule` | [Dielectric](../compute/dielectric.md) |
| spectra | `Spectrum`, `Correlator`, `Derivative`, `PolarizabilityParts`, `RamanSpectrum` | [Spectra](../compute/spectra.md) |

---

## Shared types

### The `Compute` and `Stream` contracts

`Compute` is not a base class to inherit from. It is a runtime-checkable
`typing.Protocol` defined in `mp.compute`, mirroring the core's
`Compute` trait: any class that defines a `compute(...)`
method taking its data as keyword arguments satisfies it, with no subclassing
and no registration. `Stream` is the same for the core `Stream` trait: one
method, `accumulator()`, as on `Msd`, `Vacf` and `Rdf`. Writing a compute is
covered in [Adding a Compute Operation](../developer/extending-compute.md).
`ComputeSpec.all()` describes every native compute type: its parameters
(`ParamSpec`) and input fields (`InputSpec`).

::: molpy.compute.Compute

::: molpy.compute.Stream
