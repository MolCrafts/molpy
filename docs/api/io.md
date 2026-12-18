# I/O

`mp.io` is every file reader and writer. Single-frame formats have `read_<format>(source)`
and `write_<format>(sink, frame)` functions. Pass a `pathlib.Path` for a file,
`bytes` or `mp.io.Text(text)` for in-memory input, and a `bytearray` for
in-memory output. A bare string cannot identify whether it is a path or file
contents. Multi-frame readers and writers live in their format modules, for
example `mp.io.lammps.LammpsDumpReader(path)` and
`mp.io.lammps.LammpsDumpWriter(path)`.

| Data | API |
|------|-----|
| Structure files | `read_pdb` / `write_pdb`, `read_mol2` / `write_mol2`, `read_gro` / `write_gro`, `read_xyz` / `write_xyz`, `read_lammps_data` / `write_lammps_data`, `read_cif` / `write_cif`, `read_cube` / `write_cube`, `read_xsf` / `write_xsf`, `read_poscar` / `write_poscar`, plus SDF, CHGCAR, STL and AMBER (`read_inpcrd`, `read_prmtop`, `read_ac`, `read_prep` / `write_prep`) readers |
| Force fields | `mp.io.lammps.LammpsForcefieldReader` / `LammpsForcefieldWriter`; `mp.io.gromacs.GromacsTopForcefieldReader` / `GromacsTopForcefieldWriter`; corresponding classes in `amber`, `openmm_xml` and `xml` |
| Trajectories | `<Format>Reader` / `<Format>Writer` in `pdb`, `gro`, `xyz`, `lammps`, `dcd`, `trr`, `xtc`, `cif` and `mol2`; `SdfReader` and `CubeReader` in `sdf` and `cube` |
| Engine inputs | `mp.io.lammps.LammpsInputWriter`, `mp.io.gromacs.GromacsMdpWriter`, `mp.io.openmm_script.OpenmmScriptWriter`: a [`molpy.simulation.Simulation`](simulation.md) in one engine's spelling; what an engine cannot run exactly is refused as `molpy.ff.ir.NoEngineFormError` before anything is written |
| SMILES and CGsmiles | `mp.io.smiles.read_smiles(text)`, `mp.io.cgsmiles.read_cgsmiles(text)` |
| Scientific records | `mp.io.write_mrec(sink, frame=..., trajectory=..., forcefield=...)`, `mp.io.mrec.MrecFile(path)`, `mp.io.mrec.MrecReader(path)` |
| Wire frames | `mp.io.read_wire_frame` / `mp.io.write_wire_frame` |
| Thermo output | `LammpsRun.thermo_block(units)`, `mp.io.read_openmm_state_data(source, units)`, `mp.io.read_edr(source).thermo_block(units)`: a `Block`, a row per output step, each quantity under its `mp.core.keys` name (`step`, `temperature`, `potential_energy`, …) in the unit preset `units`, the engine's other columns under its own names |
| Logs and metrics | `mp.io.read_lammps_log`; molpy's `lammps.LammpsLogMetricReader`, `mrec.MrecMetricReader` and `mlp_jsonl.MlpJsonlMetricReader` |

The format-specific force-field classes use `read(source)` and
`write(sink, forcefield)`. GROMACS and AMBER readers also expose
`read_system(source)` for a force field and its typed frame. LAMMPS data
coefficients are read with `LammpsForcefieldReader().read_data_coeffs(frame, cutoff=10, special_lj=(0, 0, 0.5), special_coul=(0, 0, 1/1.2), tail=False)`.

For a record, `MrecFile.sections()` lists its sections and `frame()`,
`system()`, `meta()` and `forcefield()` read them. `MrecReader` accesses its
trajectory by index or iteration.

### Metric readers (molpy's)

molpy publishes three readers in the `molcrafts.metric_readers` entry-point
group, for any molcrafts viewer to find by format. Each turns a parsed file
into plottable series records; none parses a format itself.

| Class | Format | Entry point |
|-------|--------|-------------|
| `lammps.LammpsLogMetricReader` | `log.lammps` thermo tables | `lammps_log` |
| `mlp_jsonl.MlpJsonlMetricReader` | `*.mlp.jsonl` metric records (tailable) | `mlp_jsonl` |
| `mrec.MrecMetricReader` | the `step` / `time` series of a `*.mrec` trajectory (store directory or packed `*.mrec.zip`) | `mrec` |

Every reader enforces a viewer's request the same way:

- `since` is a raw index: the number of records of the reader's unfiltered,
  unstrided stream to skip (LAMMPS: row-major over thermo rows and columns;
  mrec: every `step` record, then every `time` record; mlp_jsonl: line order).
- `stride` keeps every *n*-th sample of each series after `since` and the
  `metric_type` / `keys` filters; `limit` caps the records yielded.
- A record's `s` is the simulation step where the source records one (the
  LAMMPS `Step` column, the mrec `step` column), else the sample's ordinal in
  its source; mlp_jsonl records keep the `s` their writer gave them.
- `MlpJsonlMetricReader` skips only a torn last line (no trailing newline, not
  yet parseable); any other malformed line raises `ValueError` with its line
  number.

## Example

```python
from pathlib import Path
import molpy as mp

# a PDB file to read: one embedded water
water, _ = mp.conformer.Conformer(add_hydrogens=True, seed=42).generate(
    mp.io.smiles.read_smiles("O").to_atomistic()
)
water_frame = water.to_frame()
mp.Element.fill_symbols(water_frame)  # PDB writes element symbols, not atomic numbers
mp.io.write_pdb(Path("molecule.pdb"), water_frame)

frame = mp.io.read_pdb(Path("molecule.pdb"))
mp.io.write_pdb(Path("copy.pdb"), frame)

record = Path("snapshot.mrec")
mp.io.write_mrec(record, frame=frame)
restored = mp.io.mrec.MrecFile(record).frame()
```

## Full API

### LAMMPS data files

::: molpy.io.read_lammps_data

::: molpy.io.write_lammps_data

An external coefficient table may already assign numeric types. In that
case supply a `type_id` column and pass `type_labels` in ID order, starting
at one. MolPy preserves those IDs. A block with a string `type` column
uses its sorted label inventory, including any declared extra types.

```python
import molpy as mp

sites = dict(type_id=[2, 1], mass=[1.008, 15.999],
             x=[0., 1.], y=[1., 1.], z=[0., 0.])
sample = mp.Frame(blocks={"atoms": sites})
buf = bytearray()
mp.io.write_lammps_data(buf, sample, atom_style="atomic", type_labels={"atoms": ["O", "H"]})
loaded = mp.io.read_lammps_data(bytes(buf))
assert list(loaded["atoms"]["type"]) == ["H", "O"]
```

### Custom per-atom sections

Some LAMMPS fixes read an extra array through the `read_data ... fix`
command. Declare its section name and the ordered float columns stored
in the atoms block. MolPy checks the atom IDs, aligns the rows with
`Atoms`, and rejects missing, repeated or nonfinite entries. The values
keep their original units. Choose custom column names distinct from the
standard atom properties.

```python
import molpy as mp

atoms = dict(id=[7, 2], type_id=[1, 1], mass=[12., 12.],
             x=[0., 1.], y=[1., 1.], z=[0., 0.], probe_k=[0.5, 0.25])
state = mp.Frame(blocks={"atoms": atoms})
state.box = mp.Box.ortho([5.] * 3)
sections = {"Strengths": ["probe_k"]}
payload = bytearray()
mp.io.write_lammps_data(payload, state, atom_style="atomic", atom_sections=sections)
loaded = mp.io.read_lammps_data(bytes(payload), atom_sections=sections)
assert list(loaded["atoms"]["probe_k"]) == [0.5, 0.25]
```

### Changing only the charges in a LAMMPS data file

A full data file can contain application-specific sections, comments and
image flags. When only the charges change, `LammpsChargeEditor` copies
the other bytes as it reads each line. The keys are positive atom IDs.
The file must declare `Atoms # full` or `Atoms # amoeba` and use numeric
types. A separate `Charges` section would override the new values and
causes the edit to fail.

```python
import molpy as mp

source = b"ions\n2 atoms\n\nAtoms # full\n\n7 1 1 0 0 0 0\n3 2 2 0 4 0 0\n"
edit = mp.io.lammps.LammpsChargeEditor({3: -1.0, 7: 1.0})
result = b"".join(edit.rewrite(line) for line in source.splitlines(keepends=True))
original = edit.finish()
assert list(original["atoms"]["charge"]) == [0.0, 0.0]
assert result.endswith(b"7 1 1 1 0 0 0\n3 2 2 -1 4 0 0\n")
```

For large inputs, iterate over a binary file and write to a temporary
destination. Publish that file only after `finish()` checks the counts,
atom IDs and bond references. Its return value contains the original atom
and bond rows so the caller can also check the intended molecular mapping.

::: molpy.io.lammps.LammpsChargeEditor

### Setting one LAMMPS atom

For a script that assigns individual coordinates or charges after `read_data`,
`LammpsAtomSet` targets an explicit positive atom ID. Each command is a single
line with no terminator. Supply finite values in the active LAMMPS units.

```python
import molpy as mp

site = mp.io.lammps.LammpsAtomSet(17)
assert site.charge(-0.5) == "set atom 17 charge -0.5"
assert site.position([1.0, 2.0, 3.5]) == "set atom 17 x 1 y 2 z 3.5"
```

::: molpy.io.lammps.LammpsAtomSet

### Explicit-distance LAMMPS pair tables

Use `LammpsPairTable` for one potential on a uniform or nonuniform radial
grid. Each column is a one-dimensional float64 array in the active LAMMPS
units. Supply radial forces $-dU/dr$ and, optionally, endpoint derivatives
$dF/dr$ in `fprime`. Distances must be positive and strictly increasing.

```python
import numpy as np
import molpy as mp

io = mp.io.lammps
r = np.array([0.5, 1.0, 1.25, 2.0])
curve = io.LammpsPairTable("AA", r, r**2, -2*r, fprime=(-2., -2.))
assert len(curve.inconsistent) == 0
source = b"# UNITS: real\n" + str(curve).encode()
tables = io.LammpsPairTables.read(source)
assert tables.names == ["AA"]
assert tables["AA"].fprime == (-2., -2.)
tables.replace(io.LammpsPairTable("AA", r, 2*r**2, -4*r, fprime=(-4., -4.)))
output = bytearray()
tables.write(output)
```

`inconsistent` reports zero-based interior indices where the radial force
falls outside the two neighboring negative energy secants. This can happen
near an extremum even for exact derivatives. The check leaves the data intact.

`str(curve)` includes a leading blank line and one-based row numbers.
`LammpsPairTables` reads one or more sections with `N` and optional `FPRIME`.
It rejects `R`, `RSQ` and `BITMAP`, which change the meaning of the grid.
`header` and `section(name)` return the original bytes, including the
section separator. Replacing a named curve leaves the other sections intact.

::: molpy.io.lammps.LammpsPairTable

::: molpy.io.lammps.LammpsPairTables

### LAMMPS dump precision

The dump writer normally rounds float columns to six decimal places.
For a displacement scan or a trajectory used to recompute forces, select
lossless output before writing the first frame. This setting affects each
subsequent snapshot on that writer. It preserves the values supplied by
the caller, including small displacements.

```python
import molpy as mp

sample = mp.Frame(blocks={"atoms": dict(id=[1], x=[1.000000003], y=[0.], z=[0.])})
sample.box = mp.Box.ortho([4.0] * 3)
trajectory = bytearray()
with mp.io.lammps.LammpsDumpWriter(trajectory) as writer:
    writer.set_lossless(True)
    writer.write(sample)
restored = mp.io.read_lammps_dump(bytes(trajectory))
assert restored["atoms"]["x"][0] == sample["atoms"]["x"][0]
```

::: molpy.io.lammps.LammpsDumpWriter

### LAMMPS input decks

Given a typed frame and its force field, write the data, coefficients,
initialization and simulation commands together. Each returned path names a
file in the output directory. LAMMPS reads the input script from that directory.

The deck and `.mrec` writers, and `mp.ff.PotentialCompiler`, accept the
shared `molpy.protocols.FrameLike` and `ForceFieldLike` interfaces. Native
frames and force fields implement them directly. Python owners can return
their existing objects from `__molpy_frame__()` and `__molpy_forcefield__()`.
Writers read the current coordinates and type parameters from those objects.

A typed argon pair illustrates the two output modes. A directory receives the
files on disk. Passing `None` returns the same files as bytes, so a caller
can check the deck before saving it. With `inline=True`, initialization
and coefficients are part of the input script. With `fixed_boundary=True`,
the writer uses the frame's box and periodicity and checks the coordinates
along its fixed axes.

```python
from pathlib import Path
import molpy as mp

ff = mp.ff.forcefield.ForceField("argon", units="real")
ff.set_special_bonds([0.0, 0.0, 1.0], [0.0, 0.0, 1.0])
argon = ff.def_style("atom", "full").def_type("Ar", mass=39.948)
pair = ff.def_style("pair", "lj/cut", {"cutoff": 10.0, "mixing": "arithmetic"})
pair.def_type("Ar", argon, sigma=3.4, epsilon=0.238)
frame = mp.Frame(blocks={"atoms": {
    "type": ["Ar", "Ar"], "x": [0.0, 3.8], "y": [0.0, 0.0], "z": [0.0, 0.0],
}})
frame.box = mp.Box.ortho([30.0] * 3, origin=[-15.0] * 3, pbc=[False] * 3)
options = dict(frame=frame, forcefield=ff, body="run 0", inline=True, fixed_boundary=True)
deck = mp.io.write_lammps_inputs(None, **options)
files = mp.io.write_lammps_inputs(Path("run"), **options)
assert set(deck) == {"input", "data"}
assert deck == {key: path.read_bytes() for key, path in files.items()}
```

For the AMOEBA data style, `mp.core.keys.TINKER_TYPE` identifies the per-atom
Tinker type. The reader associates each type with the explicit LAMMPS atom
ID, including when the `Tinker Types` section is in a different order from
`Atoms`. The writer requires one positive Tinker type per site.

An expression-defined radial dispersion with static scalar type parameters and
a finite cutoff can run through LAMMPS's LEPTON package, either alone or with
`coul/cut`. The settings include an analytic expression for each used type pair,
including explicit cross values and the registered mixing rules. The deck
applies the force field's LJ and electrostatic special-neighbor weights to
their respective forces. With T atom types the file contains T(T+1)/2 radial
coefficients.

A force field that declares `polarization thole` (Thole-damped induced
dipoles on the `atoms` columns `charge`, `polarizability`, `thole` and
`mol_id`) beside `pair lj/cut` and a Coulomb style is written for LAMMPS's
AMOEBA package: the returned paths then also hold `prm` and `key`, the two
Tinker files `pair amoeba` reads. The
[force-field IR guide](../developer/forcefield-ir.md#polarization) states the
energy that deck is.

::: molpy.io.write_lammps_inputs

### Electrostatic sites in Tinker parameter files

Use `TinkerPrm` to write the electrostatic sections of a LAMMPS AMOEBA
or HIPPO parameter file. Each class has one type. Supply the atom mass in
daltons, polarizability in Å³, and a dimensionless Thole width for AMOEBA.
A HIPPO site takes `thole=None` and a penetration pair in e and Å⁻¹. A
van der Waals pair contains a radius in Å and a well depth in kcal/mol.
Every optional section must cover all sites. Declare active terms, scaling
and dielectric explicitly in the force-field settings and the engine input.

A `TinkerMultipole` holds signed reference types and a symmetric local tensor.
Supply the charge in e, the dipole in e·Å and the Buckingham quadrupole in
e·Å². MolPy converts to atomic units in the five-line record. A bisector may
repeat a negative type when two reference atoms have the same type.

```python
import molpy as mp

io = mp.io.lammps
oxygen = io.TinkerMultipole(1, [-2, -2], -0.8, [0., 0., 0.1])
hydrogen = io.TinkerMultipole(2, [1, 2], 0.4)
prm = io.TinkerPrm("WATER", {"dielectric": "1.0", "polarization": "MUTUAL"})
prm.add_site(oxygen, 8, 15.999, 2, description="O center",
             polarizability=0.8, thole=0.39, group=[2], vdw=(1.0, 0.0))
prm.add_site(hydrogen, 1, 1.008, 1, description="H end",
             polarizability=0.4, thole=0.39, group=[1], vdw=(1.0, 0.0))
buf = bytearray()
prm.write(buf)
moments = io.TinkerMultipoles.read(bytes(buf))
assert moments[1].axes == [-2, -2]
moments.truncate(0)
moments.write(buf)
```

The editor accepts one five-line record per type. It preserves other PRM
sections, inline comments and line endings. A tagged `multipole-…` keyword
requires an engine that implements that local frame.

::: molpy.io.lammps.TinkerMultipole

::: molpy.io.lammps.TinkerMultipoles

::: molpy.io.lammps.TinkerPrm

### LAMMPS `fix bond/react`

::: molpy.io.lammps.BondReactTemplate

::: molpy.io.write_lammps_bond_react_system

### Engine inputs

::: molpy.io.lammps.LammpsInputWriter

::: molpy.io.gromacs.GromacsMdpWriter

::: molpy.io.openmm_script.OpenmmScriptWriter

### Thermo output

::: molpy.io.read_openmm_state_data

::: molpy.io.read_edr

::: molpy.io.gromacs.Edr

### mrec (scientific records)

`mp.io.write_mrec(sink, frame=..., system=..., trajectory=..., forcefield=...)`
writes a record. `mp.io.mrec.MrecFile(path)` reads its `sections()`, `meta()`,
`frame()`, `system()` and `forcefield()`. `mp.io.mrec.MrecReader(path)` reads
trajectory frames lazily.

### Metric readers

::: molpy.io.lammps.LammpsLogMetricReader

::: molpy.io.mlp_jsonl.MlpJsonlMetricReader

::: molpy.io.mrec.MrecMetricReader

## Plain XYZ records

Some datasets put their own key-value pairs in an XYZ title. In plain
mode the title is available verbatim under `comment`. Each atom row must
have one label and three finite coordinates. Unpack a single frame when
a file must contain exactly one geometry.

```python
import molpy as mp

with mp.io.xyz.XyzReader(b"1\nsample=04\nHe 1.2 0.3 4.5\n") as records:
    records.set_plain(True)
    (sample,) = records
assert sample.meta["comment"] == "sample=04"
```
