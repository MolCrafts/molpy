# Pack

## Periodic rigid molecules

Use `mp.builder.RigidPacker` for whole molecules with one common minimum
atom separation. The input frame fixes the box, identities, bonds and atom
order. All rows with the same unsigned `mol_id` move together, even if those
rows are interleaved. Supply unwrapped molecules and an orthorhombic box
periodic on all three axes. Give each copy its own group number.

```python
import numpy as np
import molpy as mp

water = mp.Frame()
water.coords = np.array([[0.0, 0.0, 0.0], [0.957, 0.0, 0.0], [-0.239, 0.927, 0.0]])
water["atoms"]["element"] = np.array(["O", "H", "H"])
water["bonds"] = {
    "atomi": np.array([0, 0], dtype=np.uint64),
    "atomj": np.array([1, 2], dtype=np.uint64),
}
box = water.replicate(64)
box.box = mp.Box.cube(16.0)
box["atoms"]["mol_id"] = np.repeat(np.arange(1, 65, dtype=np.uint64), 3)
box.coords = mp.builder.RigidPacker(2.0, seed=137).pack(box)
```

The packer seeds a shuffled lattice with randomly oriented molecules and
relaxes short contacts by moving rigid bodies. It returns a new coordinate
array in Å. Each centroid is in the primary cell, and atoms on opposite
sides of a face stay together. The minimum distance also applies to periodic
images. If the initial geometry is invalid or any contact remains below the
threshold after `max_steps` (default 2,000), the call raises `ValueError`.
These are starting coordinates. Equilibrate the system before measuring
liquid properties.

## Surface points

Use `SurfaceGrid` to place points on spheres around the atoms of an isolated
molecule. At scale `s`, each point lies at distance `s * radius` from its atom.
The grid removes points inside another atom's smallest shell. The optional
dimensionless `tolerance` reduces that burial threshold. Points on the
threshold remain. Output rows follow shell, atom and direction order.

```python
import molpy as mp
import numpy as np

centers = np.array([[0., 0., 0.], [1.5, 0., 0.]])
directions = np.array([[1., 0., 0.], [-1., 0., 0.]])
grid = mp.builder.SurfaceGrid(directions)
points = grid.points(centers, [1., 1.], [1.], tolerance=1.e-9)
np.testing.assert_allclose(points, [[-1., 0., 0.], [2.5, 0., 0.]])

dense = mp.builder.SurfaceGrid.fibonacci(48, phase=0.3)
shells = dense.points(centers, [1.2, 1.5], [1.4, 1.7, 2.0])
assert shells.shape[1] == 3
subset = dense.points(centers, [1.2, 1.5], [1.4], count=16)
assert subset.shape == (16, 3)
```

For a Fibonacci grid, `count` specifies the number of equal-area latitude
bands and `phase` rotates the grid about z in radians. Save `grid.directions`
when you need to replay the exact same floating-point inputs.
Passing `count=K` to `points` samples the exposed surface after burial.
With M exposed points, row i reads index floor(i M / K). The selection
repeats rows when K exceeds M. To give each shell the same sample count,
call `points` separately for each scale.

For a surface that excludes the interior of every sphere at the *current*
scale, call `shell` once for each set of scaled radii. Here `margin` is an
absolute distance in Å. A point at exactly the reduced radius stays visible.

```python
import molpy as mp
import numpy as np

x = np.array([[0., 0., 0.], [3.25, 0., 0.]])
radii = np.array([1., 1.])
grid = mp.builder.SurfaceGrid(np.array([[1., 0., 0.], [-1., 0., 0.]]))
layers = [grid.shell(x, s * radii, margin=1e-9) for s in (1., 2.)]
assert [len(layer) for layer in layers] == [4, 2]
```

## Centering and radial frames

`center_points` accepts coordinates of shape `(N, 3)` or `(frames, N, 3)`.
It returns new coordinates and the subtracted centroid of each frame. Supply
one nonnegative weight per atom for mass weighting. Unwrap a periodic
molecule before centering it.

`radial_frames` uses the supplied origin. The farthest atom defines z and
the farthest projection perpendicular to z defines x. Lengths within
`atol + rtol * maximum` tie. All tied anchors are included in atom order,
with both signs of y for each anchor. A molecule with no transverse extent
above `atol` uses the Cartesian axis least aligned with z. For row
coordinates, multiply by a frame on the right to obtain local coordinates.

```python
import molpy as mp
import numpy as np

x = np.array([[-1., 0., 0.], [1., 0., 0.]])
batch = np.stack([x, x + 2.])
centered, origins = mp.op.center_points(batch)
np.testing.assert_array_equal(origins, [[0., 0., 0.], [2., 2., 2.]])
frames = mp.op.radial_frames(centered[0])
assert frames.shape == (4, 3, 3)
local = centered[0] @ frames[0]
np.testing.assert_allclose(local @ frames[0].T, x)
```

Use `force_resultants` on unwrapped coordinates to check the total force
and torque of each structure. The input positions give the lever arms.
Center each frame first to measure torque about its geometric center.

```python
forces = np.array([[0., -2., 0.], [0., 2., 0.]])
net, torque = mp.op.force_resultants(centered[0], forces)
np.testing.assert_allclose(net, [0., 0., 0.])
np.testing.assert_allclose(torque, [0., 0., 4.])
```

## Bond directions in a batch

For Cartesian displacements with shape `(..., 3)`, use
`mp.op.vector_lengths` when zero length is meaningful.
`mp.op.normalize_vectors` returns unit vectors and the original lengths.
Every length must exceed `min_length` in the input unit, which defaults
to 1e-6. Both functions accept strided float64 arrays and keep all
leading dimensions in order, including empty batches. Use
`box.pairwise_delta` to apply periodic images before computing directions.

```python
import molpy as mp
import numpy as np

bonds = np.array([[[0.0, 3.0, 4.0], [0.0, -2.0, 0.0]]])
unit, length = mp.op.normalize_vectors(bonds)
np.testing.assert_allclose(unit * length[..., None], bonds)
np.testing.assert_allclose(mp.op.vector_lengths(bonds), [[5.0, 2.0]])
```

The cross product of two displacements gives the oriented normal of
their plane. `mp.op.cross_products` broadcasts the leading dimensions,
so a single direction can be paired with an entire array of vectors.

```python
normal = mp.op.cross_products(np.array([1., 0., 0.]), np.eye(3))
np.testing.assert_allclose(normal, [[0., 0., 0.], [0., 0., 1.], [0., -1., 0.]])
```

### Local bond frames

For a pair of outward bonds, `mp.op.bond_frames` returns a local coordinate
system with x, y, z as rows. The first bond defines z. With
`bisector=True`, z bisects the two unit directions. In both cases the
second bond projects onto positive x. The bond length threshold uses the
input unit. The threshold for the bisector sum and transverse projection
is dimensionless. Degenerate pairs raise `ValueError`.

```python
pair = np.array([[-1., 0., 1.], [2., 0., 2.]])
frame = mp.op.bond_frames(pair, bisector=True)
np.testing.assert_allclose(frame, np.eye(3), atol=1e-14)
```

### Pyramidal centers

For three outward bonds at each center, pass an array of shape
`(..., 3, 3)` to `mp.op.pyramidal_projection`. The rows are the bonds.
The routine normalizes each row and returns the unit normal to the triangle
of bond endpoints and its signed height above the center. With
`paired=True`, the plane contains the first bond and the difference
between the last two unit directions. The height is then the normal
component of the mean of that pair. Swapping the last two bonds reverses
both signs. A planar site has zero height. A collapsed plane raises
`ValueError`.

```python
import molpy as mp
import numpy as np

bonds = np.array([[2., 0., 0.], [0., 3., 4.], [0., -6., 8.]])
normal, height = mp.op.pyramidal_projection(bonds, paired=True)
np.testing.assert_allclose(normal * height, [0., 0., 0.8])
```

For a continuous measure that vanishes when the triangle collapses,
use `mp.op.pyramidal_geometry`. It returns the cross product
$(a-b)\times(c-b)$ and the mean of the three unit directions $a,b,c$.
The length of the cross product is twice the triangle's area. With
`paired=True` the two outputs are $a\times(b-c)$ and $(b+c)/2$.

```python
area, mean = mp.op.pyramidal_geometry(bonds[[0, 1, 1]])
np.testing.assert_array_equal(area, np.zeros(3))
np.testing.assert_allclose(mean, [1/3, 0.4, 1.6/3])
```

## First contact along a ray

For a pair of rigid molecules, a scan starts with a probe far from the
target. Each approach direction points outwards. The probe first rotates
about the origin and then moves inwards along that ray. At first contact,
at least one interatomic distance equals `scale` times the corresponding sum
of radii. No other pair has a smaller distance ratio. The batch operation
`approach` requires a contact for every ray and raises `ValueError` on a miss.

The selected site can be shielded by another target atom. To measure that
effect, compare the minimum distance ratio at the site to the global
contact scale. Here the second target atom blocks the approach from
positive x. The site at the origin is accessible from negative x.

```python
import molpy as mp
import numpy as np

target = np.array([[0., 0., 0.], [2., 0., 0.]])
probe = np.zeros((1, 3))
scan = mp.builder.ContactScan(target, [0.5, 0.5], probe, [0.5])
rays = np.array([[1., 0., 0.], [-1., 0., 0.]])
rotations = np.stack([np.eye(3), mp.op.quat_to_matrix([1., 0., 0., 0.])])
poses = scan.approach(rays, rotations, scale=1., site=0)
np.testing.assert_allclose(poses.ratios, [3., 1.])
best = poses.order(atol=1e-12)[0]
moved = mp.op.transform_points(probe, rotations[best], poses.translations[best])
np.testing.assert_allclose(moved, [[-1., 0., 0.]])
```

All coordinates and radii are in Å. Rotations act on column vectors.
The row order of the output matches the input rays. To rank tied contacts
reproducibly, `order` begins each group at the smallest remaining ratio
and includes every ratio within the absolute tolerance of that minimum.
Within each group, the input row breaks the tie. This rule keeps a chain
of nearly equal values from masking a larger difference.

For a single approach with a fixed orientation, `first_contact` accepts
an optional offset in Å. It returns the full translation of the probe.
A ray that misses returns `None`. A zero direction, non-finite input or
a contact that cannot be resolved numerically raises `ValueError`.

```python
import molpy as mp
import numpy as np

origin = np.zeros((1, 3))
scan = mp.builder.ContactScan(origin, [2.], origin, [3.])
hit = scan.first_contact([1, 0, 0], scale=1., offset=[0, 4, 0])
np.testing.assert_allclose(hit, [3., 4., 0.])
assert scan.first_contact([1, 0, 0], scale=1., offset=[0, 6, 0]) is None
```

## Spatial restraints

Apply region restraints or per-atom radii with
**[molpack](https://docs.molcrafts.org/molpack/)** (`molcrafts-molpack`).

Install separately:

```bash
pip install molcrafts-molpack
```

The optional examples below use the separately installed package. See the
[molpack Python guide](https://docs.molcrafts.org/molpack/python/).

## Quick reference

| Symbol | Package | Preferred for |
|--------|---------|---------------|
| `RigidPacker` | `mp.builder` | Whole molecules, a uniform distance threshold and a periodic orthorhombic box |
| `GencanPack` | `molpack` | Rigid-body packing of several species |
| `Target` | `molpack` | One species + count + restraints |
| `Cuboid` / `Sphere` / `HalfSpace` | `mp.core` | Restraints: box, droplet, slab; combine with `&`, `\|`, `~` |
| `State` | `molpack` | `run` result: `.frame`, `.converged`, `.fdist`, … |
| `PackingTemplate` | `molpy.builder` | A built molecule's `.frame` plus the `.hydrogens` indices into it, for per-atom settings such as `Target(...).with_atom_radius(...)` |

## Canonical example

```python
# docs: skip — optional molcrafts-molpack; not a molpy runtime/doc dep
import molpy as mp
from molpack import GencanPack, Target

water = mp.Atomistic(name="water")
o = water.add_atom(atomic_number=8, x=0.0, y=0.0, z=0.0)
water.add_bond(o, water.add_atom(atomic_number=1, x=0.957, y=0.0, z=0.0))
water.add_bond(o, water.add_atom(atomic_number=1, x=-0.239, y=0.927, z=0.0))

ion = mp.Atomistic(name="sodium")
ion.add_atom(atomic_number=11, x=0.0, y=0.0, z=0.0, charge=1.0)

box = mp.core.Cuboid([0.0, 0.0, 0.0], [30.0, 30.0, 30.0])
targets = [
 Target(water.to_frame(), count=100).with_name("water").with_restraint(box),
 Target(ion.to_frame(), count=10).with_name("na").with_restraint(box),
]
packed = GencanPack().with_seed(42).run(targets, max_loops=200).frame
```

A built polymer goes in through `mp.builder.PackingTemplate`, so the atom
indices a `Target` takes are read off the same frame it packs. molpack already
treats element-`H` atoms as hydrogens, so the indices are only for per-atom
settings such as a smaller radius:

```python
# docs: skip — optional molcrafts-molpack; not a molpy runtime/doc dep
template = mp.builder.PackingTemplate(chain)  # chain: an assembled mp.Atomistic
target = (
    Target(template.frame, count=10)
    .with_restraint(box)
    .with_atom_radius(template.hydrogens, 0.2)
)
```

## Reflecting a selected group

For a mirror configuration, choose a point in the plane and a vector
perpendicular to it. `mp.op.reflect_points` reflects the supplied rows and
leaves the source array unchanged. A reflection preserves pair distances
within the group and reverses handedness. To invert two sites around a
fixed centre, pass just those two rows and assign the result to a copy.

```python
import molpy as mp
import numpy as np

xyz = np.array([[0., 0., 1.], [1., 0., 1.5], [-1., 0., 1.5]])
image = xyz.copy()
image[1:] = mp.op.reflect_points(xyz[1:], [0., 0., 1.], xyz[0])
np.testing.assert_array_equal(image[:, 2], [1., 0.5, 0.5])
np.testing.assert_array_equal(xyz[:, 2], [1., 1.5, 1.5])
```

## Related

- [Guide: Packing Systems](../user-guide/09_packing.md)
- [Guide: Assembly](../user-guide/02_assembly.md)
- [Guide: Polydisperse Systems](../user-guide/05_polydisperse_systems.md)
- [molpack documentation](https://docs.molcrafts.org/molpack/)
