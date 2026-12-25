# Typifier

Graph typification and force-field parameter assignment.

## The contract

A typifier is `Atomistic -> Atomistic`: it takes a molecular graph and returns a
typed copy whose atoms and links carry force-field types and parameters. Every
typifier runs the same flow — copy, assign, write the annotations back and define
the types — so `typify()` is written once, on the base class, and `assign()` is
the single step a typifier implements.

```text
class Typifier:
    def typify(self, mol) -> Atomistic                # final: copy, assign, write back
    def assign(self, graph) -> TypeAssignment         # the only thing that differs
    def source_forcefield(self) -> ForceField         # optional: what the output declares
    def forcefield(self) -> ForceField                # the union of every type typify assigned
```

`typify` is final — a subclass that defines it raises `TypeError` at class
creation — and it is the only writer of `forcefield()`.

**Typifiers are named after the force field or the tool that decides the types.**

## Quick reference

| Symbol | Summary | Preferred for |
|--------|---------|---------------|
| `Typifier` | The contract: implement `assign` (and optionally `source_forcefield`) | Writing your own |
| `TypeAssignment` | What `assign` returns: node and link annotations, styles, pair rows | Writing your own |
| `OplsAaTypifier` | Full OPLS-AA typing pipeline (native) | OPLS-AA all-atom force fields |
| `OplsAaTypifier.clp()` | The same pipeline with CL&P's ions over OPLS-AA; `missing=Analogy.clp()` lends published rows to the terms CL&P lacks | Ionic liquids, Li and Na salts, polymers with ionic groups |
| `UffTypifier` | Native UFF typing for main-group molecules | Geometry relaxation with UFF |
| `Mmff94Typifier` / `Mmff94sTypifier` | Full MMFF94 / MMFF94s typing pipeline (native) | MMFF all-atom force fields |
| `ElementTypifier` | `type` labels from element symbols; defines no force field | Writers that need labels on an untyped molecule |
| `SmartsTypifier` | First matching SMARTS rule for each atom | Assigning custom atom types without parameters |
| `AtdTypifier` | `AtdTypifier(parameter_set="gaff2")`: antechamber's atom-type tables (`gaff`, `gaff2`, `amber`, `bcc`, …) evaluated natively — atom types only, no charges or parameters | GAFF / GAFF2 or BCC atom types without running antechamber |
| `JoungCheathamTypifier` | Monovalent ion parameters for TIP3P, SPC/E or TIP4P-Ew | Explicit alkali-metal and halide ions |
| `GaffTypifier` / `Gaff2Typifier` | GAFF (`gaff.dat`) / GAFF2 (`gaff2.dat`) bonded terms and parameters, natively, for atoms `AtdTypifier` already typed: exact and wildcard rows, and what `missing` says for the rest | GAFF / GAFF2 parameters without AmberTools |
| `Parmchk` | `Parmchk(max_penalty=None)`: a value of `missing`; estimates the terms GAFF lacks as parmchk2 does | GAFF / GAFF2 on molecules the table does not cover |
| `Analogy` | `Analogy({"missing": "borrowed"})`: a value of `missing`; a missing term takes the parameters of the row you name | Terms whose closest published row you chose yourself |
| `AntechamberTypifier` | `AntechamberTypifier(parameter_set="gaff2")`: antechamber → parmchk2 → tleap for one complete molecule; needs AmberTools | An antechamber charge method other than AM1-BCC / ABCG2 |
| `TleapTypifier` | `TleapTypifier(parameter_set="gaff2")`: tleap alone over a finished graph that already carries AMBER types and charges (a graph with ports is refused); needs AmberTools | Extra frcmod parameters on top of the leaprc |

Every name is on `mp.ff.typifier`: the native typifiers and the two
AmberTools typifiers. GAFF / GAFF2 is typed natively by `AtdTypifier` then
`GaffTypifier` or `Gaff2Typifier`; that is the default route, and with
`missing=Parmchk()` it assigns the types and parameter values antechamber,
parmchk2 and tleap do. Its AM1-BCC charges come from
`mp.ff.charge.Am1BccModel`: sqm's AM1 charges (through antechamber `-c mul`),
corrected by the native `BccModel` exactly as antechamber `-c bcc` corrects
them. A native GAFF force field merges with one read from tleap's prmtop, an
`AmberPolymerBuilder` chain's included, so a small molecule mixed with a
chain is typed natively too. The AmberTools typifiers read tleap's prmtop
back; they are for what only that pipeline does: parameters of your own on
top of the leaprc (`TleapTypifier`) and antechamber's other charge methods
(`AntechamberTypifier`). The engine writers pass over the `estimated`
provenance on an estimated term, so a natively typed
molecule exports as is. `AtdTypifier` and the AmberTools typifiers take a
required `parameter_set` (`"gaff"` or `"gaff2"`); it must be the generation of
the GAFF class. The AmberTools typifiers shell out through [`mp.tool`](tool.md); see
[Optional external tools](../getting-started/external-tools.md#ambertools-gaff-parameters).
A GAFF polymer is not typed by joining typed monomers (each join folds the
leaving group's charge onto its anchor): build it with
`mp.builder.AmberPolymerBuilder`, which cuts one antechamber-typed
oligomer with prepgen and joins the residues with tleap — see
[Builder](builder.md) and the
[AmberTools guide](../user-guide/13_ambertools_integration.md).

## Terms the force field lacks

`OplsAaTypifier`, `GaffTypifier` and `Gaff2Typifier` take `missing`, for a
bonded term that no exact or wildcard row covers:

| `missing` | Behaviour | Accepted by |
|---|---|---|
| `"error"` (default) | `ValueError` that names every missing term | all |
| `"skip"` | The term gets no `type` | all |
| `Parmchk(max_penalty=None)` | parmchk2's estimate; refused above `max_penalty`, accepted when equal to it | GAFF, GAFF2 |
| `Analogy(borrow)` | The parameters of the named row; nothing is searched or scored | all |

`OplsAaTypifier` types an improper at each trigonal centre OPLS-AA (or CL&P)
has a row for, and none elsewhere: a centre without a row, such as an amine N,
is not a missing term.

A value the typifier cannot serve raises when the typifier is built. An atom
without a type is an error under every value except `"skip"` on
`OplsAaTypifier`, which leaves it untyped.

An estimated term's type carries these keys; a term taken from a row, exact or
wildcard, carries none of them.

| Key | Value |
|---|---|
| `estimated` | `1` |
| `estimate_method` | How the numbers were found |
| `estimate_analog` | The row they came from; empty for an empirical or default value |
| `estimate_penalty` | parmchk2's penalty; absent for an `Analogy` |

`Parmchk()` reproduces antechamber, parmchk2 and tleap in sequence. parmchk2
sometimes prefers a similar row to the wildcard row that covers a term (the
ester improper `c3-o-c-os` takes `c3-o-c-oh`), so a few terms that
`missing="error"` takes from a wildcard row are estimates under `Parmchk()`.

## Ordered SMARTS atom types

Use `SmartsTypifier` to label atoms when the parameter table is fitted
separately. Each pair contains a type label and a SMARTS pattern. The
first atom in the query is the site to label. The rest specifies its
environment. Put specific rules before general ones, since the first
matching rule wins. A carbonyl carbon in acetaldehyde matches both
carbon rules below and receives the more specific label.

```python
import molpy as mp

typer = mp.ff.typifier.SmartsTypifier([
    ("C.O", "[#6]=[#8]"),
    ("C", "[#6]"),
    ("O", "[#8]"),
])
aldehyde = mp.io.smiles.read_smiles("CC=O").to_atomistic()
typed = typer.typify(aldehyde)
assert [a["type"] for a in typed.atoms] == ["C", "C.O", "O"]
```

The same typifier can process many molecules. Each call matches all rules
against the input graph and returns a typed copy with unchanged charges
and links. An uncovered atom raises `ValueError` with its zero-based row
and atomic number. The rule list must be nonempty. Labels must be nonempty
and free of whitespace, control characters and `@`. Rules that refer to a
previous assignment through `%LABEL` have no context here and are rejected.

## UFF on an isolated molecule

The UFF Lennard-Jones style truncates a pair at twice its equilibrium
distance by default. A minimization step that crosses this cutoff can see
an energy jump. For a finite molecule, set `cutoff_factor` to zero before
compilation to retain every eligible pair at all distances. A positive
factor sets the cutoff as a multiple of the pair equilibrium distance.
The 1–2 and 1–3 exclusions are independent of this setting.

```python
import molpy as mp

graph = mp.io.smiles.read_smiles("CCCC").to_atomistic()
graph = mp.perceive.add_hydrogens(graph)
typer = mp.ff.typifier.UffTypifier()
typed = typer.typify(graph)
field = typer.forcefield()
field.get_style("pair", "uff_lj").set(cutoff_factor=0.0)
potential = mp.ff.PotentialCompiler(field).compile(typed.to_frame())
```

## Free ions in water

The Joung–Cheatham radii and well depths depend on the solvent model.
Choose `tip3p`, `spce` or `tip4pew` to match the water in the simulation.
Type free ions separately from solvent and solute molecules. Each ion
needs its formal charge. The typifier stamps the corresponding unit
partial charge, mass and type. Its force field contains the assigned
Lennard-Jones parameters in Å and kcal/mol. Use Ewald electrostatics
or an equivalent solver for periodic simulations.

```python
import molpy as mp

salt = mp.io.smiles.read_smiles("[Na+].[Cl-]").to_atomistic()
ions = mp.ff.typifier.JoungCheathamTypifier(water_model="tip3p")
typed_salt = ions.typify(salt)
assert [a["charge"] for a in typed_salt.atoms] == [1.0, -1.0]
assert len(ions.forcefield().get_types("pair")) == 2
```

## Canonical example

```python
import molpy as mp
from molpy.ff.typifier import OplsAaTypifier

mol, _ = mp.conformer.Conformer(add_hydrogens=True, seed=42).generate(
    mp.io.smiles.read_smiles("CCO").to_atomistic()
)

typifier = OplsAaTypifier()
typed_mol = typifier.typify(mol)  # returns a new Atomistic
ff = typifier.forcefield()  # the parameters of the types just assigned
frame = typed_mol.to_frame()
```

## Key behavior

- `typify()` returns a **new** graph — the original is not modified
- `forcefield()` is the union of what every `typify` call assigned, as an
  independent copy; a definition that contradicts one already held raises
- A term left without parameters (`missing="skip"`) has no `type`; it is never
  stamped with `None`
- SMARTS matching is native; MolPy carries no matcher of its own

## Writing a typifier

Implement `assign` and stop. It returns a `TypeAssignment`: one annotation mapping per
node, positional against `graph.atoms`, and per relation class one mapping per
row, positional against that relation's rows (`graph.bonds`, `graph.angles`, …). A type annotation is
`(style, name, endpoints, params)`: it stamps `name` and every param, and
defines the type `name` on `endpoints` (atom-type names, empty for an atom
type). The name is never parsed — the endpoints are required. `styles` declares
each style used; `pairs` adds `(style, name, endpoints, params)` pair rows.

```python
class Tip3pTypifier(mp.ff.typifier.Typifier):
    """TIP3P water: OW / HW atoms and one OW-HW bond type."""

    SITES = {8: ("OW", 15.999, -0.834), 1: ("HW", 1.008, 0.417)}  # by atomic number

    def source_forcefield(self):
        return mp.ff.forcefield.ForceField("tip3p", units="real")  # the output declares real units

    def assign(self, graph):
        nodes = []
        for atom in graph.atoms:
            name, mass, charge = self.SITES[atom["atomic_number"]]
            nodes.append({"type": ("full", name, (), {"mass": mass}), "charge": charge})
        bonds = [
            {"type": ("harmonic", "OW-HW", ["OW", "HW"], {"k": 450.0, "r0": 0.9572})}
            for _ in graph.bonds
        ]
        return mp.ff.typifier.TypeAssignment(
            nodes,
            {mp.Bond: bonds},
            # a pair style states its cutoff: the typifier declares its convention
            styles=[("atom", "full", {}), ("bond", "harmonic", {}), ("pair", "lj/cut", {"cutoff": 10.0})],
            pairs=[
                ("lj/cut", "OW", ["OW"], {"epsilon": 0.1521, "sigma": 3.1507}),
                ("lj/cut", "HW", ["HW"], {"epsilon": 0.0, "sigma": 0.0}),
            ],
        )


tip3p = Tip3pTypifier()
water = tip3p.typify(mp.io.smiles.read_smiles("[H]O[H]").to_atomistic())
assert [bond["type"] for bond in water.bonds] == ["OW-HW", "OW-HW"]
assert tip3p.forcefield().get_style("bond", "harmonic").get_type_by_name("OW-HW").params["k"] == 450.0
```

## Electrostatic potentials and constrained charges

An `mp.ff.charge.EspGrid` holds Cartesian sites and probe points in Å.
Its `charge_design` matrix has entry k/r at each probe and site, in the
units set by the positive Coulomb factor k. A site dipole μ adds
k μ·R/r³, where R points from the site to the probe. A probe on a site
has no finite potential and is rejected.

```python
import molpy as mp
import numpy as np

xyz = np.array([[0., 0., 0.], [1., 0., 0.], [-1., 0., 0.]])
probes = np.array([[0., 2., 0.], [3., 0., 0.], [-3., 0., 0.]])
grid = mp.ff.charge.EspGrid(probes, xyz, coulomb=1.)
q = np.array([-0.8, 0.4, 0.4])
v = grid.potential(q)
np.testing.assert_allclose(grid.charge_design @ q, v)
fitted = grid.fit_charges(v, [0, 1, 1], 0.)
np.testing.assert_allclose(fitted, q, atol=1.e-12)
```

For fixed site directions, `grid.dipole_quadratic(target, directions)`
returns the same three quadratic terms as `grid.charge_quadratic(target)`.
For amplitudes a, the dipole at site i is `a[i] * directions[i]` in e Å.
The directions may include a known length factor. Supply the reference
potential minus the current field to fit an additive correction.

Each distinct zero-based class gets one charge. The sum over sites
equals the requested total charge. The solver minimizes the mean squared
potential error divided by k² plus the restraint in Å⁻² times the mean
squared change across classes. Each class prior is the mean of the
supplied site priors, defaulting to zero. A pivoted QR factorization
acts in the subspace of changes that conserve total charge. An
unrestrained underdetermined fit returns the minimum Euclidean norm in
class charges. The relative rank threshold `rcond` defaults to 10⁻¹².

For repeated evaluation with different trial charges, `charge_quadratic`
compresses the probe matrix A and target v into G = AᵀA/P, b = Aᵀv/P and
c = vᵀv/P, where P is the number of probes. For direct fitting, use
`fit_charges` to avoid squaring the condition number.

```python
gram, rhs, constant = grid.charge_quadratic(v)
trial = q * 0.75
loss = trial @ gram @ trial - 2 * trial @ rhs + constant
np.testing.assert_allclose(loss, np.mean((grid.potential(trial) - v) ** 2))
```

### Slater shells and local moments

Each row of a shell table gives a zero-based site, an electron population
and an inverse width b in Å⁻¹. Rows must be grouped in ascending site
order. A shell with N electrons screens a core charge by
N[1 − (1 + br/2) exp(−br)] at distance r. The physical dipoles and
Buckingham quadrupoles are in e Å and e Å². A quadrupole Θ adds
k R·Θ·R/r⁵ to the potential. Pass `electron_density=True` only for
moments of positive electron number density, whose charge sign is reversed.

```python
rows = np.array([[0., 2., 8.], [0., 6.8, 2.], [1., 0.6, 2.], [2., 0.6, 2.]])
shells = mp.ff.charge.SlaterShells.from_rows(3, rows)
core = np.array([8., 1., 1.])
np.testing.assert_allclose(shells.charges(core), q)
total, discrepancy = shells.charge_balance(core, q)
assert abs(total) < 1.e-12 and discrepancy < 1.e-12
moments = mp.ff.charge.AtomicMultipoles(
    np.zeros((3, 3)), np.zeros((3, 3, 3)), electron_density=True
)
target = grid.density_potential(core, shells, moments)
projected = grid.fit_charges(target, [0, 1, 1], 0., prior=q, restraint=1.e-3)
assert abs(projected.sum()) < 1.e-12 and projected[1] == projected[2]
```

Pass `None` for the shells to evaluate point multipoles directly from
net charges. For a density table that stores those same net charges
alongside its shells, `core_charges` restores the unscreened source by
adding each site's electron populations. Here the site dipoles and
quadrupoles vanish, so the point limit agrees with the charge potential.

```python
np.testing.assert_allclose(shells.core_charges(q), core)
np.testing.assert_allclose(grid.density_potential(q, None, moments), grid.potential(q))
```

The two checks in `charge_balance` serve different purposes. Comparing
the supplied total to the formal charge tests molecular neutrality or the
chosen ion state. The maximum absolute site discrepancy detects local
population errors that cancel in the total. Both quantities use e and
leave the charge labels unchanged.

When the occupied columns are ordered from the inner shells outwards,
`valence` subtracts the inner electrons from each core and keeps the
outer shell. This preserves each net charge. Replacing the inner
electron density by a point changes the potential near a nucleus.
An optional inverse-width grid uses nearest-even rounding. For an
export that retains the entire density, `valence_first` reverses the
occupied columns per site. It trims trailing padding and rejects gaps.

```python
effective, outer = shells.valence(core, step=0.25)
np.testing.assert_allclose(effective, [6., 1., 1.])
np.testing.assert_allclose(outer.charges(effective), q)
populations, widths = shells.valence_first()
np.testing.assert_allclose(populations, [[6.8, 2.], [0.6, 0.], [0.6, 0.]])
np.testing.assert_allclose(widths[:, 0], outer.inverse_widths[:, 0])
```

For a site-resolved decomposition, `site_potential_field` returns the
potential and electric field from every site at each probe. The field is
the negative gradient with respect to the probe. Both quantities include
the grid's Coulomb factor. Each spherical shell contributes to the field
through the electron population enclosed within the probe radius.
Omit `shells` for point charges and `moments` for spherical sites.

```python
v_site, field_site = grid.site_potential_field(core, shells=shells, moments=moments)
np.testing.assert_allclose(v_site.sum(axis=1), target)
assert field_site.shape == (len(probes), len(xyz), 3)
v_point, field_point = grid.site_potential_field(q)
np.testing.assert_allclose(v_point.sum(axis=1), v)
```

The molecular dipole and Buckingham quadrupole depend on a common origin.
For a site i displaced by d from the origin, its dipole contribution is
qᵢ d + μᵢ. Its quadrupole includes the traceless part of
3/2 (qᵢ d dᵀ + d μᵢᵀ + μᵢ dᵀ) in addition to its site quadrupole.
Supply all local moments in the same Cartesian axes. The residuals report
the largest absolute trace and transpose difference across sites.

```python
assert moments.quadrupole_residuals() == (0., 0.)
mu, theta = mp.ff.charge.molecular_moments(
    xyz, q, moments.dipoles, moments.quadrupoles, origin=xyz[0]
)
np.testing.assert_allclose(mu, [0., 0., 0.])
np.testing.assert_allclose(theta, np.diag([0.8, -0.4, -0.4]))
```

Use `molecular_dipoles` when only the first moment is needed. The same
charge vector can accompany multiple conformations. Conversely, several
sets of charges can share one geometry. Positions, charges, physical
dipoles and origins each accept a leading frame axis. The atom count
must agree exactly. The example translates an ion together with its
origin, so the two dipoles agree.

```python
position = np.array([[1., 0., 0.], [0., 2., 0.]])
origins = np.array([[0., 0., 0.], [1., 2., 3.]])
frames = position + origins[:, None, :]
charges = np.array([2., -1.])
dip = mp.ff.charge.molecular_dipoles(frames, charges, origin=origins)
np.testing.assert_allclose(dip, [[2., -2., 0.], [2., -2., 0.]])
```

## Local axes for permanent multipoles

`mp.ff.charge.MultipoleFrames` assigns reference atoms once per topology.
Give each atom an element number and a nonnegative integer rank. Neighbors
are grouped by element number and rank in descending order. A tie makes
the references equivalent. Their order follows the input bonds and cannot
select a signed x component. A terminal atom can borrow references from
its neighbor. Mark linear and planar centers with boolean arrays when the
chemical environment requires those constraints.

```python
import molpy as mp
import numpy as np

top = mp.Topology(3)
top.add_bonds([(0, 1), (0, 2)])
frames = mp.ff.charge.MultipoleFrames.from_topology(top, [8, 1, 1], [2, 1, 1])
x = np.array([[0., 0., 0.], [0.76, 0., 0.59], [-0.76, 0., 0.59]])
axes, masks = frames.basis(np.stack([x, x + 3.]))
assert axes.shape == (2, 3, 3, 3)
np.testing.assert_allclose(axes[0, 0], np.eye(3), atol=1.e-12)
assert masks[0, 0].tolist() == [False, True, True, True, False]
restored = mp.ff.charge.MultipoleFrames(frames.recipes)
np.testing.assert_allclose(restored.basis(x)[0], axes[0], atol=1.e-12)
```

Each `int64` recipe has a kind and three zero-based atom rows. Unused
slots contain the site row. The rules use unit directions from the site.

| Kind | Reference directions |
|---|---|
| `NONE` (0) | No local axis |
| `ZX` (1) | First direction gives z and second gives signed x after projection |
| `AXIAL` (2) | First direction gives z |
| `BISECT` (3) | Sum gives z and difference gives unsigned x |
| `PAIR` (4) | First gives z and the difference of the last two gives unsigned x |
| `THREE` (5) | Sum of three equivalent directions gives z |
| `NORMAL` (6) | Unsigned normal to the plane of three unit endpoints |
| `LINE` (7) | Difference of two opposing directions gives unsigned z |

The three **rows** of each matrix are x, y and z in laboratory coordinates.
A row is zero when the corresponding direction is unavailable. A defining
combination of unit directions with length at most `1e-6` is treated as
degenerate. Masks are ordered as x dipole, z dipole, axial quadrupole,
biaxial quadrupole and xz quadrupole. Missing axes suppress the affected
components. An unsigned z, for instance, allows the axial quadrupole alone.

For a single geometry, the same basis can rotate five local coefficients
into physical Cartesian moments and project measured moments back onto
the allowed components. The three quadrupole coefficients multiply
zzᵀ − I/3, xxᵀ − yyᵀ and xzᵀ + zxᵀ, respectively. Any masked component
is zero after projection.

```python
a, m = frames.basis(x)
coeff = np.ones((3, 5))
moments = mp.ff.charge.AtomicMultipoles.from_local(coeff, a, m)
np.testing.assert_allclose(moments.local_components(a, m), coeff * m, atol=1e-12)
```

## Related

- [Guide: Force Field Typification](../user-guide/06_typifier.md)
- [Guide: AmberTools Integration](../user-guide/13_ambertools_integration.md)
- [Concepts: Force Field](../tutorials/04_force_field.md)
- [Extending Typifiers](../developer/extending-typifiers.md)

---

## Full API

### Typifiers

::: molpy.ff.typifier
