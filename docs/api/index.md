# API Reference

Reference for molpy's public API, generated from the docstrings with typed signatures. Start from the tables below: find your task, get the symbol and its package.

## Public surface: one path per name

Write `import molpy as mp`. **The root holds the subsystem modules, the core
data classes a user handles directly (promoted from `mp.core`), and the
version metadata (`__version__`, `release_date` and the `version` module), nothing else** — so there is
`mp.Frame` and `mp.Atomistic`, but no `mp.read_pdb` or `mp.Lbfgs`: those are
`mp.io.read_pdb` and `mp.optimize.Lbfgs`. Each name has one public module (a
promoted class is also `mp.core`'s, as the same object), and the modules
behind molpy's own additions are implementation modules, outside every
`__all__` (no module name starts with `_`). The native classes are the
Rust core's, compiled into `molpy._core` and published in the subsystem
module they belong to (`mp.core`, `mp.io`, `mp.ff`, …).

| Layer | What it means | Names |
|-------|---------------|-------|
| **Promoted core data classes** | The data classes a user handles directly, on the root as the `mp.core` objects (`mp.Frame is mp.core.Frame`). No function, algorithm or unit preset is promoted. | `Frame`, `Block`, `Trajectory`, `Box`, `MolGraph`, `Atomistic`, `CoarseGrain`, `Atom`, `Bond`, `Angle`, `Dihedral`, `Improper`, `Bead`, `CgBond`, `Port`, `VirtualSite`, `DrudeParticle`, `MasslessSite`, `Element`, `Topology` |
| **Subsystems of the core** | One molpy module per subsystem of the Rust core. Behaviour and docs come from the native core. | `mp.core` — the core data model in one module: the classes above plus `FrameMeta`, `MetaValue`, `keys`, `schema`, `NodeRef`, `Refs`, regions (`Cuboid`, `Sphere`, `HalfSpace`, `Region`, …), the selection language's `Formula` and `SelectError`, `NeighborList`, `VerletSkin`, `UnitRegistry`, `UnitPreset`, `Quantity`, … · `mp.perceive` (`assign_rings`, `perceive_rings`, `add_hydrogens`, `assign_aromaticity`, …, `RingSet`, `SmartsPattern`, `Reaction`, `SubgraphMatcher`, …) · `mp.optimize` (`Lbfgs`, `OptimizationReport`) · `mp.conformer` (`Conformer`, …) · `mp.depict` (`Depictor`) · `mp.io` (every `read_*` / `write_*`, with the per-format submodules `mp.io.smiles`, `mp.io.cgsmiles`, `mp.io.lammps`, `mp.io.mrec`, the force-field formats' `mp.io.openmm_xml`, `mp.io.gromacs`, `mp.io.amber`, `mp.io.xml`, and the multi-frame readers' `mp.io.pdb`, `mp.io.xyz`, `mp.io.gro`, `mp.io.dcd`, `mp.io.trr`, `mp.io.xtc`, `mp.io.cif`, `mp.io.mol2`, `mp.io.sdf`, `mp.io.cube`) · `mp.ff` (`forcefield`, `potential`, `compile`, `typifier`, `charge`, `ir`, `style_registry`, `clpol_scaling`) · `mp.compute` · `mp.md` · `mp.op` · `mp.builder` · `mp.stream` |
| **molpy's additions** | Defined in molpy, placed in the subsystem whose types they act on. | `mp.core`: the selectors (`Selection`, `AtomIndexSelector`, `MaskPredicate`) and `TrajectorySplitter` with its strategies · `mp.io.lammps`: `LammpsLogMetricReader` · `mp.io.mlp_jsonl`: `MlpJsonlMetricReader` · `mp.io.mrec`: `MrecMetricReader` · `mp.ff.typifier`: the AmberTools typifiers · `mp.ff.charge`: `Am1BccModel` · `mp.builder`: the AmberTools polymer builder, `PackingTemplate` |
| **molpy's own subpackages** | Python only, no Rust counterpart. | `mp.engine` (with `Script`), `mp.tool`, `mp.config`, `mp.resources` |

## Index of Operations and Symbols

| Operation | Primary symbols | Package |
|-----------|----------------|---------|
| Construct a molecule from atoms and bonds | `Atomistic`, `add_atom`, `add_bond` | [Core](core.md) |
| Store tabular molecular data | `Block`, `Frame` | [Core](core.md) |
| Define a periodic simulation cell | `Box` | [Core](core.md) |
| Represent a time-ordered frame sequence | `Trajectory` | [Core](core.md) |
| Perceive angles/dihedrals in place; bond-graph distances; molecule ids of a frame | `generate_topology`, `topo_distances`, `Topology.from_frame` | [Core](core.md) |
| Define and query force field parameters | `mp.ff.forcefield.ForceField`, `Style`, `ForceFieldType` | [Core](core.md) |
| Parse SMILES / SMARTS | `mp.io.smiles.read_smiles`, `mp.io.smiles.SmilesIr`, `mp.perceive.SmartsPattern` | [Notation](notation.md) |
| Perceive hydrogens / aromaticity / rings | `mp.perceive.add_hydrogens`, `assign_aromaticity`, `perceive_rings`, `RingSet` | [Core](core.md) |
| Apply a reaction SMARTS to a graph (bond formation / removal) | `Reaction` | [Notation](notation.md) |
| Generate `fix bond/react` pre/post topology templates | `mp.io.lammps.BondReactTemplate`, `write_lammps_bond_react_system` | [IO](io.md) |
| Assemble units along a site graph (chains, rings, stars, combs, backmapping) | `mp.builder.Assembler`, `GrowthPlacer`, `SitePlacer`, `AxisOrienter`, `mp.io.cgsmiles.CgSmilesIr` | [Builder](builder.md) |
| Pack molecules into a simulation box | `molpack.GencanPack`, `Target`, `mp.core` regions as restraints | [Pack](pack.md) |
| Generate 3D conformers from a molecular graph | `Conformer` | [Conformer](conformer.md) |
| Lay a molecular graph out in 2D for drawing | `Depictor` | [Depict](depict.md) |
| Assign force field types (OPLS-AA, MMFF94, GAFF / GAFF2; AM1-BCC charges with `mp.ff.charge.Am1BccModel`, sqm via AmberTools) | `mp.ff.typifier.OplsAaTypifier`, `Mmff94Typifier`, `AtdTypifier`, `GaffTypifier`, `Gaff2Typifier`, `AntechamberTypifier`, `TleapTypifier` | [Typifier](typifier.md) |
| Evaluate bond, angle, and pair potentials | `mp.ff.PotentialCompiler`, `ExplicitTerms`, `mp.ff.potential.Potentials` | [Potential](potential.md) |
| Register a force-field style or category from Python | `mp.ff.style_registry.GlobalRegistry`: `register_style`, `register_category` | [Potential](potential.md) |
| Read and write molecular files (PDB, LAMMPS, GRO, …) | `mp.io.read_pdb`, `mp.io.write_lammps_data`, `mp.io.openmm_xml.OpenmmXmlReader` | [I/O](io.md) |
| Store a frame, trajectory or force field as a `*.mrec` record | `mp.io.write_mrec`, `mp.io.mrec.MrecReader`, `mp.io.mrec.MrecFile` | [I/O](io.md) |
| Catch an external program's failure, inspect its environment | `mp.tool.ToolError`, `mp.tool.EnvironmentSpec` | [Tool](tool.md) |
| Sample polydisperse polymer systems | `System`, `StochasticObject`, `ChainSize`, `mp.io.bigsmiles.read_bigsmiles` | [Builder](builder.md) |
| Compute mean-squared displacement, correlations, RDF, clustering | `Msd`, `OnsagerCorrelation`, `Rdf` | [Compute](compute.md) |
| Locate bundled data files and built-in force fields | `get_path`, `list_files`, `exists` | [Resources](resources.md) |
| Describe a minimisation or MD protocol once for every engine | `mp.simulation.Simulation`, `Minimize`, `Dynamics` | [Simulation](simulation.md) |
| Generate or run LAMMPS, GROMACS, or OpenMM inputs | `generate_inputs` / `simulate` on `LammpsEngine`, `GromacsEngine`, `OpenmmEngine` | [Engine](engine.md) |
| Set an engine's or AmberTools program's executable, environment, launcher, time limit | `mp.config.load_config`, `tool_settings`, `molpy.toml` | [Config](config.md) |

## Package Responsibilities

| Package | Responsibility |
|---------|---------------|
| [Core](core.md) | Foundational data structures: `Atomistic`, `Frame`, `Block`, `Box`, `Trajectory`, `NodeRef`/`RelationRef`, regions, `UnitRegistry` / `UnitPreset`, and `mp.ff.forcefield.ForceField` |
| [Notation](notation.md) | SMILES / CGsmiles text (`mp.io.smiles.read_smiles`, `mp.io.smiles.SmilesIr`, `mp.io.cgsmiles.CgSmilesIr`), SMARTS patterns (`mp.perceive.SmartsPattern`) |
| [Builder](builder.md) | System construction: site-graph assembly and placers, polydisperse planning, nanostructures, crystals, virtual sites |
| [Pack](pack.md) | Spatial packing via molpack (`molcrafts-molpack`) |
| [Conformer](conformer.md) | 3D conformer generation from molecular graphs |
| [Depict](depict.md) | 2D drawing coordinates for molecular graphs |
| [Typifier](typifier.md) | Force-field typing: OPLS-AA, MMFF94 and GAFF / GAFF2 (native), and the AmberTools pipelines |
| [Potential](potential.md) | `mp.ff.potential` kernels, `mp.ff.PotentialCompiler`, `mp.ff.style_registry` style registration |
| [I/O](io.md) | `mp.io`: every file reader and writer — structure, trajectory and force-field files, SMILES, `*.mrec` records, LAMMPS logs — and molpy's metric readers |
| [Tool](tool.md) | The one core every external program shares: settings, environment, executable, `ToolError` |
| [Simulation](simulation.md) | The engine-independent simulation protocol: stages, thermostats, barostats, minimisers |
| [Engine](engine.md) | Simulation engines (LAMMPS, GROMACS, OpenMM, CP2K): `generate_inputs` / `simulate` of a `Simulation`, `run`, `Script` |
| [Config](config.md) | Layered configuration (molcfg) the engines and AmberTools programs read: executables, environments, launchers, time limits |
| [Optimization](optimize.md) | Native L-BFGS minimizer (`mp.optimize.Lbfgs`, `mp.optimize.OptimizationReport`) |
| [Compute](compute.md) | Trajectory analysis: MSD, Onsager, transport, dielectric, RDF, clustering, … |
| [Resources](resources.md) | Locators for bundled data files and built-in force fields |
