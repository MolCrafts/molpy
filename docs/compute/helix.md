# Helix geometry

A helix can bend without changing the rise of every turn. To distinguish
these changes, `mp.compute.HelixGeometry` measures successive four-residue
windows and fits a single axis to the local origins in each frame. Supply
one alpha carbon per residue in sequence order, with whole, unwrapped
coordinates in Å of shape `(frames, residues, 3)`.

This quarter-turn helix advances 2 Å along positive z per residue. Its
local axes follow the cross products of consecutive bond bisectors, while
the global axis points back toward the first origin. The tilt from the
default positive z reference is therefore 180°.

```python
import molpy as mp
import numpy as np

i = np.arange(10)
circle = np.array([[1, 0], [0, 1], [-1, 0], [0, -1]])
p = np.column_stack((circle[i % 4], 2 * i)).astype(float)
result = mp.compute.HelixGeometry().compute(positions=p[None])
np.testing.assert_array_equal(result.local_heights, 2)
np.testing.assert_array_equal(result.global_tilts, [[180]])
```

With no indices the selection is one segment. Passing strictly increasing
topology residue indices splits it wherever a difference exceeds one.
Pass independent chains with adjacent indices separately. Duplicate indices
are refused even where MDAnalysis HELANAL would warn. Like the trajectory
analysis, this compute skips segments shorter than nine residues, including
ones the standalone MDAnalysis function can process. At least one segment
must remain. Both range tables contain half-open offsets into the selection.

```python
selection = np.concatenate([p[:9], p[:8], p])
helix = mp.compute.HelixGeometry(ref_axis=[0, 0, -2])
r = helix.compute(positions=selection[None], residue_indices=np.r_[0:9, 10:18, 20:30])
np.testing.assert_array_equal(r.segments, [[0, 9], [17, 27]])
np.testing.assert_array_equal(r.skipped, [[9, 17]])
np.testing.assert_array_equal(r.global_tilts, [[0, 0]])
second_origins = r.local_origins[:, 9 - 2:]
assert second_origins.shape == (1, 8, 3)
```

For T frames and S retained segments of lengths N, local arrays concatenate
segments along dimension one. Each segment contributes the indicated number
of entries, without padding or windows crossing gaps.

| Field | Shape | Meaning |
| --- | --- | --- |
| `local_origins` | T × Σ(N−2) × 3 | Interior positions displaced inward along the bisectors, Å |
| `local_axes` | T × Σ(N−3) × 3 | Unit cross products in sequence order, or zero |
| `local_twists` | T × Σ(N−3) | Angle between successive bisectors, degrees |
| `local_heights` | T × Σ(N−3) | Absolute projection of the middle bond onto the local axis, Å |
| `local_bends` | T × Σ(N−6) | Angle between axes three windows apart, degrees |
| `global_axes` | T × S × 3 | Leading principal direction of the origins, oriented toward the first |
| `global_tilts` | T × S | Angle from the finite nonzero reference, 0–180° |

Each bisector is the preceding bond vector minus the following one. For
adjacent bisectors with magnitude product q and angle cosine c, the inward
displacement is √q / (2(1−c)), or √q / 2 when c equals one. The last two
origins share the final radius. Parallel bisectors give a zero axis and
zero rise. A bend between two zero axes is 0°, and between one zero and
one unit axis it is 90°. Nonfinite coordinates, zero bisectors, an ambiguous
leading direction or an unresolved sign raise `ValueError`.
