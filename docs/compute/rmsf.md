# Root mean square fluctuation

RMSF measures the spread of each atom's positions about its own time mean.
For an atom with coordinates \(y_t\) in \(T\) frames, its squared fluctuation
is \(v = \sum_t \lVert y_t - \bar y\rVert^2 / T\).
The result is \(\sqrt v\), in Å for molpy frame coordinates. A single frame
gives zero. The accumulator stores running moments, so its memory use depends
only on the number of selected atoms.

## Prealigned frames

Supply float64 arrays with one row per atom in the same order each time.
Without a reference, every displacement counts, including translation.
Make molecules whole and handle periodic images before pushing frames.

```python
import molpy as mp
import numpy as np

acc = mp.compute.Rmsf().accumulator()
start = np.zeros((3, 3))
end = np.array([[2., 0., 0.], [0., 6., 0.], [0., 0., 0.]])
acc.push(positions=start)
acc.push(positions=end)
out = acc.finish()
assert out.n_frames == 2
np.testing.assert_array_equal(out.rmsf, [1, 3, 0])
```

## Residue fluctuations

For each residue, average the atomic **variances** with weights proportional
to mass, then take the square root. Supply the selected atoms' zero-based
residue indices and masses in row order. The full topology size preserves
empty slots. A residue with no positive selected mass gets the unitless
sentinel −1.

```python
by_residue = out.residues(
    residue_indices=[2, 2, 0], masses=np.array([5., 3., 1.]), n_residues=4
)
np.testing.assert_array_equal(by_residue, [0, -1, 2, -1])
```

## Fitting to a reference

To remove rigid motion, pass a reference on the first push. The stream
copies it and fits every frame, including the first, by least squares with
equal atom weights and a proper rotation. The time mean of the fitted
positions remains the centre of each fluctuation. Choose a noncollinear
selection to determine the rotation. Gather corresponding rows from each
source even when the source sizes and atom orders differ.

```python
target = np.array([[1., 0., 0.], [0., 2., 0.], [0., 0., 0.], [3., 4., 5.]])
reference = target[[1, 2, 0]]
rows = [2, 0, 1]
fit = mp.compute.Rmsf().accumulator()
fit.push(positions=target[rows], reference=reference[[1, 2, 0]])
fit.push(positions=target[rows] + 4)
np.testing.assert_allclose(fit.finish().rmsf, 0, atol=1e-12)
```
