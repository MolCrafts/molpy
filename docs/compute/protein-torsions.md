# Protein torsions

A backbone angle can span two residues. The φ angle of residue *i* starts
at the carbonyl carbon of its predecessor. The ψ and ω angles of *i* end
in the next residue. Each chain boundary therefore removes some angles.
Use global residue rows in topology order, keeping residues with insertion
codes distinct. A gap in author numbering has no effect. Assign distinct
chain ordinals even when two chains share a label.

```python
import molpy as mp
import numpy as np

positions = np.array([[[0., 1., 0.], [0., 0., 0.], [1., 0., 0.], [1., 0., 1.]]])
phi = mp.compute.ProteinTorsions("phi").compute(
    atom_names=["C", "N", "CA", "C"],
    atom_residues=[0, 1, 1, 1],
    residue_names=["ALA", "GLY"],
    residue_chains=[0, 0],
    positions=positions,
)
print(phi.residues, phi.quartets, phi.angles)
```

Here the single column belongs to residue 1 and measures π/2 radians.
Each row of `quartets` lists four zero-based atom indices. The matching
`residues` entry identifies the owner. Each row of `angles` is a frame.
For wrapped coordinates pass `boxes` with one `mp.Box` per frame. Each
bond uses its own minimum image. Undefined planes raise `ValueError`.

Choose `phi`, `psi`, `omega`, or `chi1` through `chi5` independently.
A missing atom omits just the affected matches. Exact atom names determine
side-chain matches, with the last occurrence of a duplicate name winning.
When several templates match, each contributes a column in template order.
For example, χ1 accepts CG, CG1, SG, OG and OG1 after N, CA and CB.

For a Janin plot choose `janin`. This checks protein residue names and
excludes ALA, CYS variants starting with CYS, GLY, PRO, SER, THR and VAL.
Each remaining residue must have exactly one N, CA, CB, one of CG or CG1,
and one of CD, CD1, OD1, ND1 or SD. Each residue appears twice, once for
each angle. Convert the signed radians to a positive degree scale for plotting.

```python
pair = mp.compute.ProteinTorsions("janin").compute(
    atom_names=["N", "CA", "CB", "CG", "CD"],
    atom_residues=[0] * 5,
    residue_names=["LEU"],
    residue_chains=[0],
    positions=np.concatenate([positions, [[[1., 1., 1.]]]], axis=1),
)
chi1, chi2 = (np.degrees(pair.angles) % 360).reshape(1, -1, 2)[0].T
print(chi1, chi2)
```
