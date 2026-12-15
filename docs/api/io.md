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
