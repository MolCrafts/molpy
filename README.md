# molpy

[![CI](https://img.shields.io/github/actions/workflow/status/MolCrafts/molpy/test.yml?label=CI)](https://github.com/MolCrafts/molpy/actions)
[![PyPI](https://img.shields.io/pypi/v/molcrafts-molpy?label=PyPI)](https://pypi.org/project/molcrafts-molpy/)
[![crates.io](https://img.shields.io/crates/v/molcrafts-molrs?label=crates.io)](https://crates.io/crates/molcrafts-molrs)
[![License](https://img.shields.io/badge/license-BSD--3--Clause-blue)](LICENSE)

## Vision

A molecule should keep its chemical identity as it moves from a sketch to a
simulation and on to analysis. molpy aims to make that whole journey
programmable, so a researcher can trace a feature in a trajectory back to the
atoms, bonds and parameters that produced it.

## Example

Prepare paracetamol from a SMILES string, generate a three-dimensional
conformer and assign OPLS-AA atom types. The last line writes the geometry
to a GRO file.

```python
from pathlib import Path

import molpy as mp

mol = mp.io.smiles.read_smiles("CC(=O)Nc1ccc(O)cc1").to_atomistic()
mol, _ = mp.conformer.Conformer(seed=42).generate(mol)

typifier = mp.ff.typifier.OplsAaTypifier()
frame = typifier.typify(mol).to_frame()
ff = typifier.forcefield()

mp.io.write_gro(Path("paracetamol.gro"), frame)
```

The Rust core has the same shape, one path per item under `molrs::<subsystem>`
(this needs the `smiles` feature):

```rust
use molrs::io::smiles::SmilesIr;

let mol = SmilesIr::parse("CC(=O)Nc1ccc(O)cc1")?.to_atomistic()?;
```

## From a molecule to a simulation

molpy shares one molecular model across structure building, chemical
perception, force-field assignment and analysis. In the example, the conformer
generator adds coordinates to the molecular graph. The typifier uses that
graph to assign force-field types. The GRO file carries the structure, while
the force-field parameters remain available separately in `ff`.

The Python, WebAssembly, C and C++ interfaces use the same Rust core,
[molrs](crates/molrs). A prepared system can go directly to
[Atomiverse](https://github.com/MolCrafts/Atomiverse) for simulation. molpy
can then analyse the resulting trajectory.

molpy is under active development and has not reached 1.0. Public interfaces
may change between minor releases.

## Installing molpy

Released builds are published for each language:

| Interface | Package | Install |
| --- | --- | --- |
| Python ≥ 3.12 | PyPI `molcrafts-molpy` | `pip install molcrafts-molpy` |
| Rust ≥ 1.91 | crates.io `molcrafts-molrs` | `cargo add molcrafts-molrs` |
| JavaScript | npm `@molcrafts/molwasm` | `npm install @molcrafts/molwasm` |
| C | `molc-*.tar.gz` on the [releases page](https://github.com/MolCrafts/molpy/releases) | `#include "molc.h"` |
| C++ | built from `molcxx/` | CXX bridge |

The Python wheel contains the compiled core as `molpy._core`; no separate
backend package is needed, and it also installs under Pyodide with `micropip`.
AmberTools is optional and is required only for the workflows that call it.

In Rust, `core`, `perceive`, `op`, `depict` and `optimize` are always compiled
and every other subsystem is opt-in. `full` enables all of them except `stream`;
reading `.mrec` files from a path needs `filesystem`.

```toml
molrs = { package = "molcrafts-molrs", version = "0.20", features = ["io", "smiles"] }
```

See the [installation guide](https://docs.molcrafts.org/molpy/getting-started/installation/)
for optional extras and nightly builds.

## Building from source

The Rust toolchain is pinned by `rust-toolchain.toml`. The repository's checks
are run by [`molci`](https://github.com/MolCrafts/molcrafts-ci), at the revision
recorded in `.github/partners.env`.

```bash
git clone https://github.com/MolCrafts/molpy.git
cd molpy
uv tool install "molcrafts-ci @ git+https://github.com/MolCrafts/molcrafts-ci@$(sed -n 's/^CI_REF=//p' .github/partners.env)"
molci doctor --install-hooks
uv --directory molpy sync --extra dev
molci verify --full
```

Each binding is its own Cargo workspace, built with
`cargo build --manifest-path <dir>/Cargo.toml`; all of them share
`<repo>/target`. The core uses the `cargo mrs-*` aliases defined in
`.cargo/config.toml`. The
[development setup](https://docs.molcrafts.org/molpy/developer/development-setup/)
page describes the full procedure.

## Documentation

- [The manual](https://docs.molcrafts.org/molpy/) covers installation, the data
  model, and each subsystem in turn.
- [Tutorials](https://docs.molcrafts.org/molpy/tutorials/) and
  [user guides](https://docs.molcrafts.org/molpy/user-guide/) work through
  building, typing, packing and exporting complete systems.
- [Analysis reference](https://docs.molcrafts.org/molpy/compute/) gives the
  definition, parameters and validation of every analysis.
- [Python API](https://docs.molcrafts.org/molpy/api/) and
  [Rust API](https://docs.rs/molcrafts-molrs) are generated from the source.
- [The Rust core](https://docs.molcrafts.org/molpy/molrs/) and the
  [developer guide](https://docs.molcrafts.org/molpy/developer/) describe the
  architecture and how to add formats, force fields and analyses.
- [Issue tracker](https://github.com/MolCrafts/molpy/issues) for bug reports
  and feature requests.

## Directory organization

- [`crates/molrs`](crates/molrs): The core library, crate `molcrafts-molrs`
- [`crates/molrs-ffi`](crates/molrs-ffi): Handles and capsules shared by the
  bindings; the only ABI layer
- [`molpy`](molpy): Python package `molcrafts-molpy`, imported as `molpy`
- [`molwasm`](molwasm): WebAssembly binding, npm package `@molcrafts/molwasm`
- [`molc`](molc): C API, header `molc.h`, symbols prefixed `molc_`
- [`molcxx`](molcxx): C++ bridge with zero-copy `FrameView`
- [`docs`](docs): Sources of the manual
- [`scripts`](scripts): Scripts that generate data and figures for the manual

Every binding takes its version from `[workspace.package].version` in the root
`Cargo.toml`. Molecular packing is provided separately by
[molpack](https://github.com/MolCrafts/molpack), which depends on `molrs`.

## Contributing

Contributions are welcome. [CONTRIBUTING.md](CONTRIBUTING.md) links to the
development setup, coding style, testing conventions and pull-request workflow.
Security issues should be reported as described in [SECURITY.md](SECURITY.md).

## License

molpy is distributed under the [BSD 3-Clause License](LICENSE).

## Capabilities

- Structure construction
  - Molecules from SMILES
  - Polymers from CGsmiles and BigSMILES site graphs, joined through reactive
    ports
  - Polydisperse chain ensembles and crosslinked networks
  - Graphene sheets; zigzag, armchair and chiral carbon nanotubes
  - Bulk crystals from CIF and space-group symmetry
  - Self-avoiding-walk placement
  - Coarse-graining and backmapping
- Chemical perception
  - Rings (SSSR) and aromaticity
  - Bond orders and Kekulé structures
  - Hybridization, valence and stereochemistry
  - Hydrogen addition
  - Symmetry classes
  - SMARTS substructure matching
- Force fields
  - Typing: OPLS-AA, CL&P, GAFF and GAFF2, MMFF94, UFF
  - Charges: Gasteiger, AM1-BCC, ABCG2
  - Polarization and virtual sites: Drude CL&Pol, TIP4P
  - Pair styles: Lennard-Jones, Buckingham, Morse, class 2, CHARMM,
    Tang–Toennies, Thole
  - Bonded terms: bond, angle, dihedral, improper, CMAP
  - Electrostatics: particle-mesh Ewald
- Geometry and dynamics
  - 3D conformer generation and 2D depiction
  - Energy minimisation: L-BFGS
  - Molecular dynamics: velocity Verlet, Langevin thermostat, barostat
- File formats
  - Structures: PDB, GRO, MOL2, SDF, XYZ and extended XYZ, CIF, XSF, VASP
    POSCAR
  - Topologies and force fields: LAMMPS data and molecule files, AMBER
    prmtop and inpcrd, GROMACS topologies, OpenMM XML
  - Volumetric data: Gaussian cube, VASP CHGCAR
  - Trajectories: LAMMPS dump, DCD, XTC, TRR
  - Records: MolRec (`.mrec`)
- Simulation engines
  - Input decks: LAMMPS, GROMACS, OpenMM, CP2K
  - Local execution of the engine
  - AmberTools through `molpy.tool`: antechamber, sqm, tleap, prepgen
- Trajectory analysis
  - Structure: radial distribution functions, density profiles, hydrogen
    bonds, clustering, order parameters, Voronoi tessellation, PMFT, porosity
  - Dynamics: mean-squared displacement, velocity and current
    autocorrelation, van Hove functions, Onsager coefficients, reorientation
  - Response: dielectric response, diffraction, vibrational spectra

Lengths are in ångströms throughout. Analysis and force kernels are
multi-threaded with Rayon.
