[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/molcrafts/molpy/blob/master/docs/user-guide/06_typifier.ipynb)

# Force Field Typification

Typification is the bridge between chemistry and parameters: SMARTS patterns from the force field decide which type every atom, bond, angle, and dihedral gets.

!!! note "Prerequisites"
    Nothing beyond MolPy itself: the 3D coordinates come from the native `mp.conformer.Conformer`, and the OPLS-AA rules and parameters ship with the native core.

## The problem typification solves

A molecular structure has atoms and bonds, but a simulation needs *types* — identifiers that map each atom, bond, angle, and dihedral to specific force field parameters. The same carbon atom might be `opls_135` (aliphatic CH₃) or `opls_145` (aromatic ring carbon) depending on its chemical environment. Getting this assignment wrong silently produces wrong physics.

**A Typifier examines the chemical environment of each atom via SMARTS pattern matching and assigns the corresponding force field type.**

MolPy's `OplsAaTypifier` handles the full assignment in one call: atom types first, then pair parameters, then bond/angle/dihedral/improper types derived from the atom type assignments.

## What typification looks like end to end

The workflow is always the same: build the structure, load a force field, create a typifier, call `typify`.


```python
import molpy as mp
from molpy.ff.typifier import OplsAaTypifier

# 1. Build the structure
mol = mp.io.smiles.read_smiles("CCO").to_atomistic()
mol, _ = mp.conformer.Conformer(add_hydrogens=True, seed=42).generate(mol)
mol.generate_topology(gen_angle=True, gen_dihedral=True, clear_existing=True)  # in place

print(f"atoms: {len(mol.atoms)}, bonds: {len(mol.bonds)}")
print(f"angles: {len(mol.angles)}, dihedrals: {len(mol.dihedrals)}")
```

```text
atoms: 9, bonds: 8
angles: 13, dihedrals: 12
```


The OPLS-AA parameters live in the native core, so there is no force-field file to load: `OplsAaTypifier` carries the whole OPLS-AA library (`typifier.source_forcefield()`). `typify` assigns the types, and `typifier.forcefield()` then returns exactly the parameters of the types it assigned — the force field of this system, ready to export or compile.


```python
# 2. Typify; the typifier owns the OPLS-AA library
typifier = OplsAaTypifier()

typed_mol = typifier.typify(mol)
ff = typifier.forcefield()  # the parameters of the assigned types
```

`typify` returns a typed **copy** and leaves `mol` untouched — atoms in the returned object carry a `type` key and their charge, and its bonds, angles, dihedrals and impropers carry their types.


```python
# 3. Inspect results
for atom in typed_mol.atoms:
 element = mp.Element.by_number(atom.get("atomic_number")).symbol
 atype = atom.get("type", "untyped")
 charge = atom.get("charge") or 0.0
 print(f" {element:2s} -> {atype:15s} q={charge:+.4f}")
```

```text
 C  -> opls_135        q=-0.1800
 C  -> opls_157        q=+0.1450
 O  -> opls_154        q=-0.6830
 H  -> opls_140        q=+0.0600
 H  -> opls_140        q=+0.0600
 H  -> opls_140        q=+0.0600
 H  -> opls_140        q=+0.0600
 H  -> opls_140        q=+0.0600
 H  -> opls_155        q=+0.4180
```


## How atom typing works

The typifier matches the SMARTS patterns of its force-field library (the embedded OPLS-AA table, or the XML file passed as `OplsAaTypifier(source=...)`). Each pattern defines one atom type — for example, `[CX4;H3]` matches an sp3 carbon with three hydrogens (a methyl carbon). The typifier walks through all atoms, matches each one against the pattern library, and assigns the best-matching type.

When multiple patterns match, priority and override rules in the force field resolve the conflict. This layered matching handles complex cases like aromatic vs. aliphatic nitrogen without manual intervention.

When no pattern matches, MolPy does not perform implicit parameter estimation for unmatched environments. Instead, unmatched cases are explicitly reported, allowing users to inspect and extend the rule set as needed. This design separates parameter assignment from parameter development, ensuring that force field definitions remain transparent and reproducible.

With atom types in place, the typifier has everything it needs to derive bonded types mechanically — a process described in the next section.

## How bonded typing works

Once atom types are assigned, bonded interactions follow mechanically. A bond between atom types `CT` and `OH` maps to bond type `CT-OH`. The same logic extends to angles (three-type sequences) and dihedrals (four-type sequences). Wildcard types (`*`) in the force field act as fallbacks when no specific match exists. Partial charges come with the atom types of the force field (OPLS-AA here), from a native charge model (`mp.ff.charge.GasteigerModel`, `mp.ff.charge.BccModel`, `mp.ff.charge.MullikenModel`), or from AmberTools (see [AmberTools Integration](13_ambertools_integration.md)).

An improper keeps a flat centre flat. `OplsAaTypifier` gives one to each atom with three neighbours for which the force field has a row; the numbers are GROMACS's `improper_*` macros:

| Centre | k (kcal/mol) in k[1 + cos(2φ − 180°)] |
|---|---|
| Carbonyl C of an ester, acid, amide, ketone, aldehyde, carboxylate; guanidinium C; nitro N | 10.5 |
| Alkene C | 15 |
| Aromatic ring C | 1.1 |
| N of an amide, guanidinium or pyrrole | 1 |

The centre is the third atom, and a carbonyl O is the fourth. OPLS-AA has no improper for an amine N, so it gets none: that is not a missing term, and `missing` says nothing about it. CL&P adds its own rows for the imidazolium ring.

## Terms the force field lacks

A row of the force field, exact or wildcard, answers the term it covers. `missing` says what `OplsAaTypifier`, `GaffTypifier` and `Gaff2Typifier` do with a bond, angle or dihedral that no row covers, and the GAFF typifiers with an improper:

| `missing=` | What happens |
|---|---|
| `"error"` (default) | `ValueError` naming every missing term at once |
| `"skip"` | The term gets no `type`; you supply its parameters. `OplsAaTypifier` also leaves an atom no rule matches untyped |
| `Parmchk()` | GAFF only: the term is estimated as AmberTools' parmchk2 does, without running it. `Parmchk(max_penalty=50.0)` refuses an estimate that scores higher. Like parmchk2, it takes a similar row before some wildcard rows, and marks that as an estimate |
| `Analogy({"missing": "borrowed"})` | The term takes the parameters of the row you name, by type name. `Analogy.clp()` is the list for CL&P |

A combination that cannot work fails when the typifier is built: `OplsAaTypifier(missing=Parmchk())`, because parmchk2's table knows GAFF atom types only, or an `Analogy` that names a row the force field does not have.

No estimate is silent. The type of an estimated term carries `estimated`, `estimate_method` (how), `estimate_analog` (the row it came from) and, from `Parmchk`, `estimate_penalty`; an `Analogy` is not scored, so its terms have no penalty. The keys price nothing, and the LAMMPS, GROMACS and OpenMM writers pass over them.

`missing` covers bonded terms, not charges.

## Every atom, bond, angle, and dihedral carries its assigned type

After typification, you can iterate over bonds, angles, and dihedrals to see their assigned types.


```python
# Bond types
for bond in typed_mol.bonds[:3]:
 i_sym = mp.Element.by_number(bond.itom.get("atomic_number")).symbol
 j_sym = mp.Element.by_number(bond.jtom.get("atomic_number")).symbol
 btype = bond.get("type", "untyped")
 print(f" {i_sym}-{j_sym} -> {btype}")

# Angle types
for angle in typed_mol.angles[:3]:
 names = [a.get("type", "?") for a in angle.endpoints]
 atype = angle.get("type", "untyped")
 print(f" {'-'.join(names)} -> {atype}")
```

```text
 C-C -> CT-CT
 C-O -> CT-OH
 C-H -> CT-HC
 opls_157-opls_135-opls_140 -> CT-CT-HC
 opls_157-opls_135-opls_140 -> CT-CT-HC
 opls_157-opls_135-opls_140 -> CT-CT-HC
```


## A typed structure is ready for simulation export

A typed structure is ready for simulation export. Convert to a `Frame`, attach a box, and write to LAMMPS or GROMACS format.


```python
from pathlib import Path

frame = typed_mol.to_frame()
frame.box = mp.Box(mp.core.Cell.lengths([30.0] * 3))

# LAMMPS molecular styles need a molecule ID per atom: one per bonded component
frame["atoms"]["mol_id"] = mp.Topology.from_frame(frame).connected_components() + 1

outdir = Path("06_output")
outdir.mkdir(exist_ok=True)

mp.io.write_lammps_data(outdir / "ethanol.data", frame)
mp.io.lammps.LammpsForcefieldWriter(frame).write(outdir / "ethanol.ff", ff)

print(f"exported to {outdir}")
```

```text
exported to 06_output
```


The structure and the coefficients are two files and two calls. `mp.io.lammps.LammpsForcefieldWriter(frame)` looks up every type label the frame uses and writes only those coefficients. The pair styles carry the 12 Å cutoff the OPLS-AA typifier declares; `ff.get_style("pair", "lj/cut").set(cutoff=10.0)` would write another. The data writer refuses a bonded frame without `mol_id`: which atoms form a molecule is your decision, and the bond graph's connected components are the usual answer.

## Typing an assembled polymer

`mp.builder.Assembler` joins units along a site graph (see [Assembly](02_assembly.md)) and assigns no types. The chain it returns is an ordinary `mp.Atomistic`, so it is typed like any other structure: one `typify` call on the finished molecule. Here the chain is a methyl-capped poly(ethylene oxide) hexamer whose caps close both ends, so no port is left open.


```python
units = {"CAPA": "C[>]", "EO": "[<]OCC[>]", "CAPB": "[<]OC"}
conformer = mp.conformer.Conformer(seed=42)
library = {
    name: conformer.generate(
        mp.io.smiles.read_smiles_fragment(body).to_template()
    )[0]
    for name, body in units.items()
}

sites = mp.io.cgsmiles.read_cgsmiles("{[#CAPA][#EO]|6[#CAPB]}").to_coarsegrain()
chain = mp.builder.Assembler(library, mp.builder.GrowthPlacer()).assemble(sites)

typed_chain = OplsAaTypifier().typify(chain)
print(f"atoms: {typed_chain.n_atoms}, open ports: {typed_chain.n_ports}")
print("atom types:", sorted({atom.get("type") for atom in typed_chain.atoms}))
```

```text
atoms: 51, open ports: 0
atom types: ['opls_180', 'opls_181', 'opls_182', 'opls_185']
```


## GAFF and GAFF2 are typed natively

GAFF needs no external program either. `AtdTypifier` stamps antechamber's atom types (its `ATOMTYPE_*.DEF` rules), then `GaffTypifier` (`gaff.dat`) or `Gaff2Typifier` (`gaff2.dat`) assigns the bonds, angles, dihedrals and impropers. Use one generation for every molecule of a system, since the two share type names, and give `AtdTypifier` the matching `parameter_set`. Many molecules need a term the table lacks; `missing=Parmchk()` estimates it as parmchk2 would. GAFF defines no charges, so a charge model sets them between the two steps — Gasteiger here.


```python
from molpy.ff.charge import GasteigerModel
from molpy.ff.typifier import AtdTypifier, Gaff2Typifier, Parmchk

labelled = AtdTypifier(parameter_set="gaff2").typify(mol)  # GAFF2 atom types
charges = GasteigerModel().assign(labelled)
for atom, charge in zip(labelled.atoms, charges):
    atom["charge"] = float(charge)

gaff = Gaff2Typifier(missing=Parmchk())
gaff_mol = gaff.typify(labelled)  # bonded terms from gaff2.dat
gaff_ff = gaff.forcefield()  # the parameters of the assigned types
print([atom["type"] for atom in gaff_mol.atoms])
print(sorted({bond["type"] for bond in gaff_mol.bonds}))
```

```text
['c3', 'c3', 'oh', 'hc', 'hc', 'hc', 'h1', 'h1', 'ho']
['c3-c3', 'c3-h1', 'c3-hc', 'c3-oh', 'ho-oh']
```


AM1-BCC charges need one external program, AmberTools' sqm, for the quantum-chemistry step. `mp.ff.charge.Am1BccModel` runs it (through antechamber `-c mul`, the sqm input antechamber's own `-c bcc` writes) and corrects its AM1 charges with the native `mp.ff.charge.BccModel`, which reproduces antechamber `-c bcc` for the same sqm run. It takes the place of Gasteiger above; types and bonded terms stay native:

```python
# docs: skip — needs AmberTools (sqm)
from molpy.ff.charge import Am1BccModel

charges = Am1BccModel(parameter_set="bcc").assign(labelled)  # sqm, then BccModel
for atom, charge in zip(labelled.atoms, charges):
    atom["charge"] = float(charge)
gaff_mol = Gaff2Typifier(missing=Parmchk()).typify(labelled)
```

With `missing=Parmchk()` the native route assigns the types and parameter values antechamber, parmchk2 and tleap do, and its force field merges with one read from tleap's prmtop, so a small molecule mixed with an `AmberPolymerBuilder` chain is typed this way too — see [AmberTools Integration](13_ambertools_integration.md). The AmberTools typifiers remain for what only that pipeline does: `TleapTypifier` loads parameters of your own on top of the leaprc, and `AntechamberTypifier` runs an antechamber charge method other than AM1-BCC / ABCG2. Both take a required `parameter_set` (`"gaff"` or `"gaff2"`).

## Ionic liquids and salts: CL&P

`OplsAaTypifier.clp()` lays the CL&P force field of Canongia Lopes and Pádua over OPLS-AA. CL&P parametrizes ions only, so an ion, or the ionic group of a polymer, gets CL&P types and everything else keeps its OPLS-AA types:

```python
import molpy as mp

clp = mp.ff.typifier.OplsAaTypifier.clp()
tfsi = mp.io.smiles.read_smiles("FC(F)(F)S(=O)(=O)[N-]S(=O)(=O)C(F)(F)F").to_atomistic()
typed = clp.typify(tfsi)
print([atom["type"] for atom in typed.atoms])
print(round(sum(atom["charge"] for atom in typed.atoms), 6))
```

```text
['F1', 'CBT', 'F1', 'F1', 'SBT', 'OBT', 'OBT', 'NBT', 'SBT', 'OBT', 'OBT', 'CBT', 'F1', 'F1', 'F1']
-1.0
```

| Covered | Ions |
|---|---|
| Cations | Li⁺, Na⁺, 1,3-dialkylimidazolium, tetraalkylammonium and pyrrolidinium, trialkylammonium, ethylammonium |
| Anions | TFSI, BETI and FSI, triflate, alkylsulfonate, alkylsulfate, dicyanamide, tetrafluoroborate |

An alkyl arm of an ammonium may end in an ester (`…C(=O)OCC[N+]`), and a sulfonylimide may hang on an alkyl chain, so a zwitterionic polymer can be typed too. CL&P does not publish the bonded terms of these two junctions, nor the ester–amine torsion of the neutral amine, so such a molecule is refused until `Analogy.clp()` lends them the closest published rows. List what was borrowed before you trust a barrier:

```python
Analogy = mp.ff.typifier.Analogy
clp = mp.ff.typifier.OplsAaTypifier.clp(missing=Analogy.clp())
zwitterion = mp.io.smiles.read_smiles(
    "C[N+](C)(C)CCCS(=O)(=O)[N-]S(=O)(=O)C(F)(F)F"
).to_atomistic()
typed = clp.typify(mp.perceive.add_hydrogens(zwitterion))
for bond in typed.bonds:
    if bond.get("estimated"):
        print(bond["type"], "from", bond["estimate_analog"])
```

```text
CT-SB_clp from CT-SO_clp
```

Names are this library's: CL&P's classes end in `_clp`, except `CT` and `HC`, which are OPLS-AA's.

The charges of the two junctions are not published either. Those of the sulfonyl CH₂ (carbon −0.13 e, hydrogens 0) and the ester OCH₂ (carbon +0.32 e, hydrogens +0.03 e) are derived by the rules CL&P uses for its other side chains, so the molecule's charge stays an integer. They are part of the CL&P atom table, whatever `missing` is.

An ion outside the tables is an error that names the untyped atoms: hexafluorophosphate, cholinium, a benzyl or branched arm on the nitrogen, a perfluoroalkyl chain longer than ethyl.

The charges are CL&P's full integer charges. Scaling them, a common choice for transport properties, is left to you.

## When standard force fields are not enough

Standard OPLS-AA covers common organic functional groups, and CL&P the ions above. Other specialized molecules — metal complexes, reactive intermediates, other ions — often need custom force field parameters. In those cases:

1. Use a specialized OPLS-style force field XML that includes the required SMARTS patterns and types (`OplsAaTypifier(source=Path("custom.xml"))`; a plain `str` is refused)
2. Or drop to the [Force Field](../tutorials/04_force_field.md) layer and define types manually

The typifier itself is agnostic to the force field content. It only needs SMARTS patterns and type definitions in the XML. If those are present, it will match them. GAFF / GAFF2 has its own native typifiers, shown above.

See also: [Force Field](../tutorials/04_force_field.md), [Assembly](02_assembly.md).
