# Conformer

`mp.conformer.Conformer` embeds a molecular graph in three dimensions.
Its native ETKDGv3 algorithm uses distance bounds, experimental torsions and
geometric refinement. When the input specifies tetrahedral or double-bond
stereochemistry, the embedder checks the refined coordinates before accepting
a candidate. Failure to find a consistent embedding raises an error.

The returned coordinates are a starting geometry. For energy minimization,
type the result with a force field such as MMFF94s or UFF, compile its
potential and apply `mp.optimize.Lbfgs` separately. Check the stereochemistry
again before replacing the starting coordinates.

## Quick reference

| Symbol | Summary | Preferred for |
|--------|---------|---------------|
| `Conformer` | Generate 3D coordinates for a graph | Turning a parsed graph into a 3D structure |
| `ConformerReport` | Per-run summary of the generation pipeline | Inspecting which stages ran / succeeded |
| `ConformerStageReport` | Single-stage record within a report | Debugging a specific embedding stage |

## Checking stereochemistry

```python
import numpy as np
import molpy as mp

graph = mp.io.smiles.read_smiles("N[C@@H](C)C(=O)O").to_atomistic()
sample, report = mp.conformer.Conformer(seed=140).generate(graph)
mp.perceive.validate_stereo(sample)
frames = np.stack([sample.coords, sample.coords + [2., 0., 0.]])
mp.perceive.validate_stereo(sample, frames)
```

The optional positions array uses atom-table order, with shape `(N, 3)` for
a single structure or `(frames, N, 3)` for a batch. The check leaves the graph
and its coordinates unchanged. A contradiction or a degenerate reference
raises `ValueError` with zero-based row and frame indices. Unspecified sites
impose no constraint. For a tetrahedral centre with one implicit hydrogen,
the centre supplies the missing reference point.

On a graph with coordinates, `mp.perceive.add_hydrogens` keeps existing rows
and places new hydrogens according to the local bonding geometry. For
example, a terminal alkyne continues along the bond axis.

```python
nitrile = mp.io.smiles.read_smiles("C#N").to_atomistic()
nitrile.coords = np.array([[0., 0., 0.], [1.16, 0., 0.]])
full = mp.perceive.add_hydrogens(nitrile)
np.testing.assert_array_equal(full.coords[:2], nitrile.coords)
assert full.coords[2, 0] < 0
np.testing.assert_allclose(full.coords[2, 1:], 0., atol=1e-12)
```

For a graph without stated stereo, `mp.perceive.assign_stereo` writes
descriptors from its geometry. An atom map alone cannot distinguish two
equivalent hydrogens. Isotope labels can distinguish them.

## Related

- [Builder](builder.md) — `Assembler` consumes 3D units; embed a CGsmiles
 fragment with `Conformer` (this module) and its ports are kept. It is the only embedder MolPy ships.

---

## Full API

::: molpy.conformer.Conformer

::: molpy.conformer.ConformerReport

::: molpy.conformer.ConformerStageReport

::: molpy.perceive.validate_stereo
