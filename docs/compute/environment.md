# Environment

[Order](order.md) compresses an atom's neighbourhood into a single number,
$q_\ell$. That is what you want for classifying thousands of atoms, but
compression loses information: two quite different arrangements can share a
$q_6$.

`BondOrientationalOrder` keeps the whole thing. It histograms the **direction** of every bond
onto a sphere — polar angle $\theta$, azimuth $\phi$ — so you see the angular
signature of the local environment directly, rather than a scalar summary of it.

## What the diagram shows

Each neighbour of each atom contributes one point on the unit sphere: the
direction from the central atom to that neighbour. Accumulate over all atoms and
you get a map. Tetrahedral coordination shows four lobes; octahedral shows six;
a close-packed crystal shows the twelve directions of its first shell; a liquid
shows a smear.

The distinction is not subtle. Run it on a perfect FCC crystal of 256 atoms with
a first-shell cutoff:

<figure id="fig-bond-order" class="molcrafts-figure" markdown>
<div class="molcrafts-figure__body molcrafts-figure__body--chart">

```molplot preset="molplot" theme="auto" aspect="16:10"
data: {$file: series/environment/fcc_bond_order.json}
mark: {type: circle, filled: true, opacity: 0.85}
encoding:
  x:
    field: phi
    type: quantitative
    title: "φ (deg)"
    scale: {domain: [-180, 180]}
  y:
    field: theta
    type: quantitative
    title: "θ (deg)"
    scale: {domain: [0, 180]}
  size:
    field: n
    type: quantitative
    title: "bonds"
```

</div>

**Figure 1.** Bond-direction map of a perfect FCC lattice. All 3072 bonds
(256 atoms × 12 neighbours) fall into **28** of the 2592 $(\theta,\phi)$ cells.
The occupied cells are the crystallographic directions of the first shell.
</figure>

That is the whole point of the diagram. A crystal has a discrete set of bond
directions, and the map is almost entirely empty. The same calculation on liquid
argon at its first-shell cutoff fills **2442** of the 2592 cells: every direction
occurs, and the map carries no angular information beyond the trivial
$\sin\theta$ weighting of the spherical grid.

Two consequences worth stating plainly. First, this compute is most useful on
ordered or partially ordered systems — crystals, adsorbed layers, coordination
complexes — and least useful on isotropic liquids, where it tells you nothing
$g(r)$ did not. Second, the map is in the **lab frame**. For molecules that
tumble, bond directions are smeared by the molecule's own rotation, and you need
a body-fixed frame to see anything; that is [Spatial](spatial.md) and
[PMFT](pmft.md).

## Computing it

```python
import numpy as np
import molpy as mp

a = 5.26
basis = np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])
xyz = np.array(
    [(np.array([i, j, k]) + b) * a
     for i in range(4) for j in range(4) for k in range(4) for b in basis]
)
crystal = mp.Frame()
crystal["atoms"] = {"x": xyz[:, 0], "y": xyz[:, 1], "z": xyz[:, 2]}
crystal.box = mp.Box(mp.core.Cell.lengths([4 * a] * 3))
```

The diagram is built from one thing, the neighbour table. Positions and box
are read from the frame and indexed by a `NeighborList`; the grid resolution is
configuration and goes into the constructor:

```python
nl = mp.core.NeighborList(4.5)
nl.build(crystal.coords, crystal.box)
nlist = nl.neighbors()
diagram = mp.compute.BondOrientationalOrder(n_theta=36, n_phi=72).compute(neighbors=nlist)

counts = diagram.raw_counts
print(counts.shape, diagram.theta_edges.shape)       # -> (36, 72) (37,)
print(int(counts.sum()), int((counts > 0).sum()))    # -> 3072 28
```

`raw_counts` records the number of bond directions in each cell. Rows span
polar angles $\theta \in [0, \pi]$ and columns span azimuths
$\phi \in [-\pi, \pi]$. The edges are in radians. Integrating
$\sin\theta\,d\theta\,d\phi$ over a cell gives its solid angle in steradians,

$$
\Omega_{ij} = (\phi_{j+1} - \phi_j)(\cos\theta_i - \cos\theta_{i+1}).
$$

`bond_order` is the count divided by $\Omega_{ij}$, in bonds per steradian.
Integrating this density recovers the total number of directions.

```python
area = np.outer(-np.diff(np.cos(diagram.theta_edges)), np.diff(diagram.phi_edges))
np.testing.assert_allclose((diagram.bond_order * area).sum(), counts.sum(), rtol=1e-12)
```

3072 is 256 × 12: each bond is counted once **from each end**, so the total is
twice the pair count from the [neighbour list](neighborlist.md). Do not confuse
it with `n_pairs`.

Convert edges to centres the usual way when plotting:

```python
theta = 0.5 * (diagram.theta_edges[:-1] + diagram.theta_edges[1:])
print(round(float(np.degrees(theta[0])), 1))         # -> 2.5
```

## Environments can be matched atom by atom

The diagram pools every atom into one map. Sometimes the question is the
opposite one: which atoms share the *same* environment? `EnvironmentMatch`
pairs the bonds of two nonempty environments one to one. Every pair of
vectors must differ by **strictly less** than `threshold` in Å. In the lab
frame two opposite bonds of equal length therefore differ by twice their
length. The sorted lengths in `fingerprints` alone cannot establish a match.
In this FCC crystal every site has the same set of bond vectors.

```python
matched = mp.compute.EnvironmentMatch(threshold=0.1).compute(neighbors=nlist)
assert matched.n_clusters == 1 and len(matched.cluster_idx) == 256
```

With `registration=True`, each candidate assignment gets a least-squares
rotation about the central atom. Reflections and translations are excluded.
A single bond at or beyond the threshold rules out that assignment even
when the RMSD is small. This tests the fitted rotation for each assignment,
without searching for a rotation that minimises the largest error. Unlike
freud's greedy pairing and sampled registration, the search considers every
assignment that survives the geometric bounds. Its worst-case cost grows
factorially, so registration refuses more than eight neighbours by default
(`max_neighbors_for_registration`).

Matches link atoms into connected components. Two atoms can therefore share
a label through a third even when they do not match directly. An atom with
no bonds forms its own class.

The result labels every atom with its environment class, and it is a
partition: it can be passed wherever a compute takes a `partition`, for
instance to `CenterOfMass` to locate each class (see [Shape](shape.md)).
`LocalDescriptors(l_max)` is the continuous counterpart — the spherical
harmonics of every bond up to `l_max` as a feature matrix, ready for
[Decomposition](decomposition.md).

## Bond descriptors

A bond direction depends on the observer. The default `mode="global"` uses
the lab axes. To compare bonds around rotating particles, use
`mode="particle_local"` and pass one nonzero scalar-first quaternion
`(w, x, y, z)` per query to `compute`. Its inverse rotates each bond into
the query frame. Only this mode accepts `orientations`.

`mode="neighborhood"` uses the principal axes of the selected bonds about
the query, ordered by increasing moment of inertia. Each bond contributes
$|r|^2 I - rr^T$ without centering or weighting. Axis signs follow the
shifted QR convention used by freud. Single-precision shift and stopping
decisions determine the signs. The axes are then refined against the original
double-precision tensor. Repeated moments leave the corresponding axes
physically ambiguous.

Supply directed rows with displacements. A half-shell table contributes
only its stored directions. The first `max_num_neighbors` rows for each
query determine both the axes and the descriptors, in input order regardless
of distance. Zero means unlimited. Omitted rows keep their original positions
and contain zeros. A selected coincident bond uses the south pole, so its
constant harmonic is still $1/\sqrt{4\pi}$.

The result’s `features` array is a read-only view that keeps the descriptor
matrix alive. Use `result.features.copy()` for an editable array.

```python
bonds = mp.core.Neighbors(False, 2, 1, [0, 0], [0, 1],
                          disp=[[3., 0., 0.], [0., 1., 0.]])
calc = mp.compute.LocalDescriptors(2, mode="particle_local", max_num_neighbors=1)
result = calc.compute(neighbors=bonds, orientations=np.array([[1., 0., 0., 1.]]))
print(result.descriptor(0, 1, 1), result.features.shape)
```

Each row interleaves real and imaginary parts of normalized complex
harmonics with the Condon–Shortley phase. For degree $l$ the orders run
from $-l$ to $+l$, with the real part at column $2(l^2+l+m)$.

## When it goes wrong

**The map is uniformly filled and you expected lobes.**
Three candidates, in order of likelihood: the system really is isotropic; the
cutoff reaches past the first shell and mixes several coordination environments;
or the molecules tumble and you need a body-fixed frame.

**Bands of intensity near $\theta = 0$ and $\theta = \pi$.**
Cells near the poles subtend less solid angle. Even an isotropic sample
therefore gives fewer counts per cell near the poles than at the equator.
Use `bond_order` to compare densities across rows. It already accounts for
each cell's solid angle.

**Everything lands in a few cells and the system is not a crystal.**
Check that the cutoff is not so small that only one or two neighbours are found
per atom.

**The diagram changes when you rotate the box.**
Expected, and it is the limitation of the lab frame. A crystal rotated is the
same crystal but a different map. Use $q_\ell$ from [Order](order.md) when you
need rotational invariance.

## Check yourself

- Run it on a simple cubic lattice: you should get six occupied cells, on the
  $\pm x$, $\pm y$, $\pm z$ axes.
- Run it on random points and confirm the map is featureless once the
  $\sin\theta$ weight is accounted for.
- Compare `counts.sum()` with `2 * nlist.n_pairs`. They must agree.

## Signed bond projections

To measure how far a bond extends along a chosen axis, use
`mp.compute.LocalBondProjection`. Each row of the neighbour table contributes
one row to each result, in the same order. A half-shell table contributes only
its stored direction. For a displacement $d$ and reference vector $a$,
`projections` gives $a \cdot d$ and `normed_projections` gives
$(a \cdot d)/\lVert d\rVert$. Both retain the scale of $a$, so choose unit
vectors when you want direction cosines. A coincident pair has zero displacement
and no direction, giving zero in the first array and NaN in the second.

By default the axes are in the lab frame. To attach them to the system points,
supply one quaternion $(w,x,y,z)$ per point. For a bond from query $i$ to
point $j$, the calculation first rotates the displacement into the frame of
$j$. Here the second point's half turn about $z$ makes a lab displacement of
two along $x$ point along negative $x$ in that frame.

```python
pairs = mp.core.Neighbors(
    False, 2, 1, [0], [1], disp=[[2.0, 0.0, 0.0]]
)
result = mp.compute.LocalBondProjection().compute(
    neighbors=pairs,
    proj_vectors=np.array([[3.0, 0.0, 0.0]]),
    orientations=np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]]),
)
assert result.projections[0, 0] == -6.0
assert result.normed_projections[0, 0] == -3.0
```

## References

- P. J. Steinhardt, D. R. Nelson, M. Ronchetti, *Phys. Rev. B* **28**, 784
  (1983) — bond-orientational order, of which this is the uncompressed form.
- V. Ramasubramani et al., *Comput. Phys. Commun.* **254**, 107275 (2020) — the
  freud `environment` module.

## See also

- [Order](order.md) — the rotationally invariant summary of this map
- [PMFT](pmft.md) · [Spatial](spatial.md) — body-fixed alternatives
- [NeighborList](neighborlist.md) · [API reference](../api/compute.md)
