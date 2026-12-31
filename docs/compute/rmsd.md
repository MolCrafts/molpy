# RMSD after a common fit

A domain can move relative to a stable core while keeping its internal
shape. Fitting the domain separately would remove that motion. Use
`mp.compute.Rmsd` to fit the core once per frame and measure any number of
groups in the resulting reference frame.

Here the first three atoms define the fit. The last two atoms move together
by 2 Å in the second frame, on top of a translation of the whole structure.

```python
import molpy as mp
import numpy as np

reference = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.],
                      [2., 0., 0.], [3., 0., 0.]])
positions = np.stack([reference, reference + 5])
positions[1, 3:, 0] += 2
result = mp.compute.Rmsd().compute(
    positions=positions,
    reference=reference,
    fit=[0, 1, 2],
    groups=[[3, 4], [0, 3], [4]],
    weights=np.array([1., 2., 1.]),
    group_weights=np.array([1., 1., 3., 1., 1.]),
)
np.testing.assert_allclose(result.fitted, [0, 0], atol=1e-12)
np.testing.assert_allclose(result.groups, [[0, 0, 0], [2, 1, 2]], atol=1e-12)
```

Row $i$ in each mobile frame must correspond to row $i$ in the reference.
Supply whole, consistently imaged coordinates. The calculation uses no
minimum images and leaves the arrays unchanged. For a single configuration
use `positions=mobile[None, :, :]` to keep the frame axis.

For each frame the Horn quaternion fit finds the proper rotation $R$ and
translation $t$ that minimize the weighted root mean square deviation on
the fitting selection. For any ordered selection $S$ the deviation is

$$
D(S) = \sqrt{\frac{\sum_{i\in S} w_i \lVert R x_i + t - y_i \rVert^2}
                       {\sum_{i\in S} w_i}},
$$

where $x_i$ is mobile and $y_i$ is the reference. A fit with an undetermined
rotation, such as one based on collinear atoms, raises `ValueError`.
The same $R,t$ apply to every group without further centering.

`weights` follows fitting order. Concatenate `group_weights` in group order,
giving each occurrence of an atom its own weight. Either array defaults
independently to unit weights. Weights must be finite and nonnegative with
a positive finite sum for each selection. Selections must be nonempty.

For input shape `(T, N, 3)` and reference shape `(N, 3)`, `fitted` has shape
`(T,)` and `groups` has shape `(T, G)`. Rows preserve frame order and columns
preserve group order. Both arrays use the input length unit, Å for molpy frames.
