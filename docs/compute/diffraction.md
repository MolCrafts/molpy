# Diffraction

An X-ray or neutron experiment never sees atomic positions. It shines a beam at
a sample and records how much radiation scatters into each angle. The quantity
that comes out is the **static structure factor** $S(k)$, and if you want to
compare a simulation against an experiment, this is the language you have to
speak.

$S(k)$ carries the same information as [$g(r)$](rdf.md). It is that information
expressed in reciprocal space, where lengths become inverse lengths and "atoms
3.7 Å apart" becomes "a density wave with wavenumber $k$".

## Where the formula comes from

Two atoms separated by $\mathbf{r}_{ij}$ scatter waves that arrive at the
detector with a phase difference $\mathbf{k}\cdot\mathbf{r}_{ij}$. A liquid or
powder has no preferred orientation, so every orientation of $\mathbf{r}_{ij}$
occurs with equal probability. Averaging $e^{i\mathbf{k}\cdot\mathbf{r}}$ over
all directions of $\mathbf{r}$ gives $\sin(kr)/(kr)$, and summing over all pairs
gives the **Debye scattering equation**:

$$
S(k) = \frac{1}{N}\left\langle \sum_{i}\sum_{j}
\frac{\sin(k r_{ij})}{k r_{ij}} \right\rangle .
$$

MolPy evaluates this directly from coordinates — no histogram and no Fourier
transform of $g(r)$.

Choose the distance convention to match the sample. With positions alone,
`StaticStructureFactorDebye` uses raw Cartesian distances. This describes an
isolated cluster, where surface atoms have fewer neighbours than bulk atoms.
The 500-atom argon example below uses this convention, so its finite surface
affects the peak heights. Pass `simbox` to use the minimum image along each
periodic axis. Both modes include all pairs without a cutoff.

Each self pair contributes one, as do coincident particles and every pair at
$k=0$, even with `sinc_tolerance=0`. The normalized sum at zero is therefore
$N^2/N=N$. Both structure factor estimators raise `ValueError` for an empty
population because division by $N$ would be undefined.

For a homogeneous bulk fluid at nonzero $k$, the connection to $g(r)$ is

$$
S(k) = 1 + 4\pi\rho\int_{0}^{\infty} r^{2}\,[g(r)-1]\,
\frac{\sin(kr)}{kr}\,\mathrm{d}r .
$$

Note what is being transformed: $g(r) - 1$, the *deviation* from randomness. A
structureless fluid has $g = 1$ everywhere, the integral vanishes, and
$S(k) = 1$ at every nonzero $k$. Structure in real space is what puts features in
reciprocal space.

## Reading a real curve

<figure id="fig-sk-argon" class="molcrafts-figure" markdown>
<div class="molcrafts-figure__body molcrafts-figure__body--chart">

```molplot preset="molplot" theme="auto" aspect="16:10"
data: {$file: series/diffraction/argon_sk.json}
mark: {type: line, strokeWidth: 2.4, interpolate: monotone}
encoding:
  x:
    field: k
    type: quantitative
    title: "k (Å⁻¹)"
  y:
    field: S
    type: quantitative
    title: "S(k)"
    scale: {domain: [0, 2.4]}
```

</div>

**Figure 1.** $S(k)$ of liquid argon from the Debye equation, averaged
over 50 configurations of the 500-atom reference run (seed 0, 88.3 K). The main peak sits at 1.98 Å⁻¹ and
the oscillations damp out by about 6 Å⁻¹.
</figure>

The **main peak at $k = 1.98$ Å⁻¹** is the dominant density wave of the liquid —
the reciprocal-space fingerprint of the first coordination shell. Its position is
the number a diffraction experiment reports; neutron diffraction on liquid argon
at 85 K puts it close to 2.0 Å⁻¹. Its height here, 2.09, falls short of the
experimental ≈ 2.7 for the finite-size reason given above; do not read that as
the force field failing.

The **damped oscillations** past the main peak are the second and third shells.
They die out around 6 Å⁻¹, and beyond that $S(k) \to 1$: at short enough
wavelengths the liquid looks structureless.

Two cautions come with this figure, and both catch people.

**Do not convert the peak with $2\pi/k$.** That gives $2\pi/1.98 = 3.18$ Å,
while the actual first-neighbour distance from [$g(r)$](rdf.md) is 3.68 Å. The
$2\pi/k$ rule works for Bragg planes in a crystal, not for the main peak of a
liquid, because that peak is a broad superposition of many pair distances rather
than one repeat spacing. To go from $S(k)$ to distances, transform the whole
curve; do not read one point off it.

**The figure starts at 1 Å⁻¹ on purpose.** The Debye sum above includes the
$i = j$ terms, each contributing 1, so as $k \to 0$ every term approaches 1 and
$S(k) \to N$. That runaway is bookkeeping, not the thermodynamic limit
$S(0) = \rho k_B T \chi_T$. Reading compressibility off small-$k$ values from
this estimator is wrong, and in a finite box $k < 2\pi/L$ has no meaning anyway
(0.22 Å⁻¹ for the 28.9 Å argon box).

## Computing it

A crystal is the honest way to test the machinery, because you can predict the
answer. FCC reflections appear at $k = 2\pi\sqrt{h^2+k^2+l^2}/a$ with $h,k,l$
all even or all odd.

```python
import numpy as np
import molpy as mp

a = 5.26  # argon FCC lattice constant, Å
basis = np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])
xyz = np.array(
    [(np.array([i, j, k]) + b) * a
     for i in range(4) for j in range(4) for k in range(4) for b in basis]
)
frame = mp.Frame()
frame["atoms"] = {"x": xyz[:, 0], "y": xyz[:, 1], "z": xyz[:, 2]}
frame.box = mp.Box(mp.core.Cell.lengths([4 * a] * 3))
```

Where to evaluate $S(k)$ is configuration, so the $k$ grid goes to the
constructor. Here we use the positions alone to study a finite crystal.
The result carries `k_values`, `sk` and `n_particles`.

```python
k = np.linspace(1.0, 4.5, 140)
debye = mp.compute.StaticStructureFactorDebye(k)
sf = debye.compute(positions=frame.coords)

print(sf.n_particles)                              # -> 256
print(round(float(sf.k_values[np.argmax(sf.sk)]), 2))   # -> 2.06
```

The strongest peak lands at 2.06 Å⁻¹; the (111) reflection is predicted at
$2\pi\sqrt{3}/5.26 = 2.07$ Å⁻¹. Peaks for (200), (220), and (311) follow at
2.39, 3.38, and 3.96 Å⁻¹.

They are broad rather than sharp because the crystal is only four unit cells
across. Peak width in a diffraction pattern is set by the size of the ordered
domain — the same physics behind the Scherrer equation used to size
nanocrystals. Enlarge the lattice and the peaks narrow.

`S(k)` is an ensemble average like $g(r)$, and a trajectory is a loop: the one
configured instrument applied to each frame's positions, the curves averaged
afterwards:

```python
frames = [frame, frame]                   # in practice, your trajectory
s_mean = np.mean([debye.compute(positions=f.coords).sk for f in frames], axis=0)
print(s_mean.shape)                       # -> (140,)
```

**Cost.** Every $k$ point sums over every pair: $\mathcal{O}(N^2 n_k)$ per
frame. Doubling the atom count quadruples the work, and a 1000-point $k$ grid
costs ten times a 100-point one. Choose the coarsest grid that resolves your
peaks.

### Distances across a periodic boundary

Two atoms at $x=\pm3.5$ Å are 7 Å apart in isolation. In an 8 Å periodic
cube their nearest images are 1 Å apart. The two curves agree at zero and
differ at $k=1$ Å⁻¹.

```python
pair = np.array([[-3.5, 0., 0.], [3.5, 0., 0.]])
box = mp.Box.cube(8.0)
probe = mp.compute.StaticStructureFactorDebye([0., 1.], sinc_tolerance=0.)
print(probe.compute(positions=pair).sk)
print(probe.compute(positions=pair, simbox=box).sk)
```

### Sampling the reciprocal lattice

`StaticStructureFactorDirect` sums the Fourier amplitudes directly. It evaluates
$S(\mathbf k)=|\sum_j e^{i\mathbf k\cdot\mathbf r_j}|^2/N$ at each requested
vector. Explicit `k_vecs` need no box. For a Bragg reflection with all atoms
in phase, the intensity is $N$.

```python
g111 = 2 * np.pi / a * np.array([1.0, 1.0, 1.0])
bragg = mp.compute.StaticStructureFactorDirect(k_vecs=[g111]).compute(
    positions=frame.coords
)
print(bragg.sk, np.round(bragg.k_magnitudes, 2))   # -> [256.] [2.07]
```

The Debye peak at the same $k$ is much lower, because it averages
$|\rho_{\mathbf k}|^2$ over every direction of $\mathbf k$ — most of which miss
the lattice. Use the Debye form to compare with a powder or liquid experiment,
and the direct form when the periodicity of the box is part of the question.

In isotropic mode an orthorhombic box sets the grid spacing $2\pi/L_d$
along each axis $d$. Molpy averages intensities over all signed integer
triples in each shell and reports the bin centres. Shells include their
lower edge and the last also includes `k_max`. Empty shells return zero.
The origin contributes $N$ exactly once, so the first bin equals $N$ only
when the other vectors in it also scatter in phase or the origin is alone.
For example, this bin contains the origin and six axial neighbours.

```python
shell = mp.compute.StaticStructureFactorDirect(k_max=1., n_bins=1)
print(shell.compute(positions=pair, simbox=box).sk)
```

For comparison, freud 3.6.1 samples nonnegative indices and excludes the
upper edge. To compare the same vectors, pass its `k_points` as explicit
`k_vecs` and average over its bin edges.

For a picture rather than a curve, `DiffractionPattern(n_grid, sigma)` projects
the snapshot along one axis (`axis=2` by default), smears it onto an
`n_grid`×`n_grid` image and returns that `image` beside its centred 2-D power
spectrum `diffraction` — the pattern a beam along that axis would record.

## When it goes wrong

**$S(k)$ shoots up at small $k$.**
Expected, not a bug — the self terms, as above. Start your grid near
$2\pi/L$ at the very lowest, and do not interpret the rise.

**The first point equals the number of atoms.**
Your grid includes $k = 0$, where every $\sin(kr)/(kr)$ is 1 and the Debye sum
returns $N$. That value is a count, not a measurement; start above zero.

**$S(k)$ does not approach 1 at large $k$.**
Either far too few frames, or the coordinates are not what you think — check for
a mangled box or duplicated atoms.

**The peak position disagrees with experiment but $g(r)$ looks fine.**
Check units. molpy's readers convert GROMACS nm to Å, but coordinates you
assemble yourself may still be in nm; a $k$ grid in Å⁻¹ against coordinates in
nm gives a peak off by a factor of 10.

**The calculation takes forever.**
$\mathcal{O}(N^2 n_k)$. Reduce the $k$ grid first, then the number of frames,
then the system size.

## Check yourself

- Scatter points at random in a box and compute $S(k)$. You should get 1 at
  every $k$ except the small-$k$ self-term rise — the reciprocal-space statement
  of "no structure".
- Compare the main peak position of argon (1.98 Å⁻¹) with $2\pi/r_1$ using the
  first $g(r)$ peak (3.68 Å). They disagree, and now you know why.
- Double the FCC lattice to $8^3$ cells and watch the Bragg peaks narrow while
  their positions stay put.

## References

- P. Debye, *Ann. Phys.* **351**, 809 (1915) — the scattering equation.
- J. L. Yarnell, M. J. Katz, R. G. Wenzel, S. H. Koenig, *Phys. Rev. A* **7**,
  2130 (1973) — neutron diffraction from liquid argon at 85 K.
- J.-P. Hansen, I. R. McDonald, *Theory of Simple Liquids*, 4th ed. (2013) —
  chapter 4 for $S(k)$, its $k\to 0$ limit, and the link to $g(r)$.

## See also

- [RDF](rdf.md) — the real-space partner of this page
- [NeighborList](neighborlist.md) · [Density](density.md)
- [API reference](../api/compute.md)
