//! Spherical Slater shells and Cartesian moments of an atomic density.

use crate::core::MolRsError;
use crate::op::vec3::dot;
use crate::op::{F, Mat3, Vec3};
use ndarray::{Array2, Array3, ArrayD, ArrayView2, ArrayView3, ArrayViewD, Axis};

// Fixed reduction order for charge labels. Sum a block in eight lanes,
// combine adjacent lanes in a balanced tree, then add the tail in order.
// Larger tables split on an eight-site boundary. This keeps charge
// audits reproducible for strided arrays and across vector widths.
fn charge_sum(values: &[F]) -> F {
    if values.len() > 128 {
        let (a, b) = values.split_at(8 * (values.len() / 16));
        return charge_sum(a) + charge_sum(b);
    }
    let (groups, tail) = values.as_chunks::<8>();
    let mut lanes = [0.; 8];
    for block in groups {
        for (total, &q) in lanes.iter_mut().zip(block) {
            *total += q;
        }
    }
    let [a, b, c, d, e, f, g, h] = lanes;
    let sum = ((a + b) + (c + d)) + ((e + f) + (g + h));
    tail.iter().fold(sum, |acc, &q| acc + q)
}

/// Per-site electron populations and inverse widths of spherical Slater shells.
///
/// A shell with population N and inverse width b has density
/// N b³ exp(−br)/(8π). Positions use Å and populations use electron counts.
///
/// ```
/// use molrs::ff::charge::SlaterShells;
/// use ndarray::array;
/// let rows = array![[0., 1.75, 6.], [0., 5.5, 2.], [1., 0.75, 1.]];
/// let shells = SlaterShells::from_rows(2, rows.view(), Some(3))?;
/// assert_eq!(shells.counts(), &[2, 1]);
/// assert_eq!(shells.charges(&[8., 1.])?, [0.75, 0.25]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone)]
pub struct SlaterShells {
    populations: Array2<F>,
    inverse_widths: Array2<F>,
    counts: Vec<usize>,
}

impl SlaterShells {
    /// Interpret each column of two matching dense matrices as a shell.
    ///
    /// # Errors
    ///
    /// Empty, mismatched or non-finite arrays, a negative population or
    /// non-positive inverse width.
    pub fn new(populations: Array2<F>, inverse_widths: Array2<F>) -> Result<Self, MolRsError> {
        if populations.is_empty()
            || populations.dim() != inverse_widths.dim()
            || populations.iter().any(|&x| !x.is_finite() || x < 0.)
            || inverse_widths.iter().any(|&x| !x.is_finite() || x <= 0.)
        {
            return Err(MolRsError::validation(
                "expected matching nonnegative populations and positive inverse widths",
            ));
        }
        let counts = vec![populations.ncols(); populations.nrows()];
        Ok(Self {
            populations,
            inverse_widths,
            counts,
        })
    }

    /// Pack sorted (zero-based site, population, inverse width) rows.
    /// Within-site order is preserved. Omit slots to use the longest row.
    /// Padding carries zero electrons and a unit inverse width.
    ///
    /// # Errors
    ///
    /// Invalid shell values, fractional, missing or out-of-order indices,
    /// insufficient slots or an unrepresentable allocation.
    pub fn from_rows(
        n_sites: usize,
        rows: ArrayView2<'_, F>,
        slots: Option<usize>,
    ) -> Result<Self, MolRsError> {
        if rows.ncols() != 3 || n_sites == 0 || n_sites > rows.nrows() {
            return Err(MolRsError::validation(
                "expected at least one three-column shell row per site",
            ));
        }
        let mut counts = vec![0; n_sites];
        let mut prev = 0;
        for row in rows.rows() {
            let j = row[0] as usize;
            if row[0] != j as F || j >= n_sites || j < prev {
                return Err(MolRsError::validation(
                    "expected sorted zero-based shell site indices",
                ));
            }
            counts[j] += 1;
            prev = j;
        }
        let needed = counts.iter().copied().max().unwrap_or(0);
        let width = slots.unwrap_or(needed);
        if counts.contains(&0) || width < needed {
            return Err(MolRsError::validation(
                "missing site or insufficient shell slots",
            ));
        }
        let len = n_sites
            .checked_mul(width)
            .ok_or_else(|| MolRsError::validation("shell matrix size overflow"))?;
        let allocate = |value| {
            let mut v = Vec::new();
            v.try_reserve_exact(len)
                .map_err(|_| MolRsError::validation("shell matrix too large"))?;
            v.resize(len, value);
            Array2::from_shape_vec((n_sites, width), v)
                .map_err(|_| MolRsError::validation("invalid shell matrix shape"))
        };
        let mut pop = allocate(0.)?;
        let mut inv = allocate(1.)?;
        let mut source = rows.rows().into_iter();
        for (i, &n) in counts.iter().enumerate() {
            for (j, row) in source.by_ref().take(n).enumerate() {
                pop[[i, j]] = row[1];
                inv[[i, j]] = row[2];
            }
        }
        let mut shells = Self::new(pop, inv)?;
        shells.counts = counts;
        Ok(shells)
    }

    /// Number of supplied shells for each site, excluding added padding.
    pub fn counts(&self) -> &[usize] {
        &self.counts
    }
    /// Dense population matrix, in electrons.
    pub fn populations(&self) -> &Array2<F> {
        &self.populations
    }
    /// Dense inverse widths, in reciprocal Å.
    pub fn inverse_widths(&self) -> &Array2<F> {
        &self.inverse_widths
    }

    fn occupied(&self) -> Result<Vec<usize>, MolRsError> {
        self.populations
            .rows()
            .into_iter()
            .enumerate()
            .map(|(i, row)| {
                let n = row.iter().take_while(|&&x| x > 0.).count();
                if n == 0 || row.iter().skip(n).any(|&x| x != 0.) {
                    return Err(MolRsError::validation(format!(
                        "expected a nonempty contiguous prefix of occupied shells at site {i}"
                    )));
                }
                Ok(n)
            })
            .collect()
    }

    /// Export populations and inverse widths with the outer shell first.
    ///
    /// The input must run from the innermost shell to the valence shell.
    /// Zero-population slots at the end are padding. Each output has as many
    /// columns as the longest occupied row. Short rows are padded with zero
    /// electrons and their innermost inverse width.
    ///
    /// # Errors
    /// A site with no occupied shell or a gap between occupied shells.
    ///
    /// ```
    /// use molrs::ff::charge::SlaterShells;
    /// use ndarray::array;
    /// let rows = array![[0., 2., 8.], [0., 6.5, 2.], [1., 0.5, 3.]];
    /// let shells = SlaterShells::from_rows(2, rows.view(), Some(4))?;
    /// let (pop, width) = shells.valence_first()?;
    /// assert_eq!(pop, array![[6.5, 2.], [0.5, 0.]]);
    /// assert_eq!(width, array![[2., 8.], [3., 3.]]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn valence_first(&self) -> Result<(Array2<F>, Array2<F>), MolRsError> {
        let sizes = self.occupied()?;
        let shape = (sizes.len(), sizes.iter().copied().max().unwrap_or(0));
        let populations = Array2::from_shape_fn(shape, |(i, j)| {
            if j < sizes[i] {
                self.populations[[i, sizes[i] - 1 - j]]
            } else {
                0.
            }
        });
        let widths = Array2::from_shape_fn(shape, |(i, j)| {
            self.inverse_widths[[i, (sizes[i] - 1).saturating_sub(j)]]
        });
        Ok((populations, widths))
    }

    /// Collapse inner shells into positive effective cores and keep the
    /// outermost occupied shell at every site, conserving each net charge.
    ///
    /// Input columns run from the inside out and may have trailing zeros.
    /// If provided, `step` in reciprocal Å rounds each retained inverse
    /// width to the nearest multiple, with ties going to the even multiple.
    /// No nuclear or electronic charge is rounded.
    ///
    /// # Errors
    /// Missing or discontinuous occupied shells, the wrong core count,
    /// nonpositive or nonfinite effective cores, grid step or rounded widths.
    ///
    /// ```
    /// use molrs::ff::charge::SlaterShells;
    /// use ndarray::array;
    /// let density = SlaterShells::new(array![[2., 6.5]], array![[8., 2.75]])?;
    /// let (core, outer) = density.valence(&[8.], Some(0.5))?;
    /// assert_eq!(core, [6.]);
    /// assert_eq!(outer.inverse_widths()[[0, 0]], 3.);
    /// assert_eq!(outer.charges(&core)?, [-0.5]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn valence(&self, core: &[F], step: Option<F>) -> Result<(Vec<F>, Self), MolRsError> {
        if core.len() != self.counts.len() {
            return Err(MolRsError::validation(
                "expected one core charge per shell site",
            ));
        }
        if step.is_some_and(|s| !s.is_finite() || s <= 0.) {
            return Err(MolRsError::validation(
                "expected a finite positive grid step",
            ));
        }
        let mut effective = Vec::with_capacity(core.len());
        let mut populations = Array2::zeros((core.len(), 1));
        let mut widths = Array2::zeros((core.len(), 1));
        let mut inner = Vec::new();
        for (i, n) in self.occupied()?.into_iter().enumerate() {
            let last = n - 1;
            inner.clear();
            inner.extend((0..last).rev().map(|j| self.populations[[i, j]]));
            let q = core[i] - charge_sum(&inner);
            if !q.is_finite() || q <= 0. {
                return Err(MolRsError::validation(format!(
                    "invalid effective core at site {i}"
                )));
            }
            effective.push(q);
            populations[[i, 0]] = self.populations[[i, last]];
            let width = self.inverse_widths[[i, last]];
            widths[[i, 0]] = step.map_or(width, |s| (width / s).round_ties_even() * s);
        }
        Ok((effective, Self::new(populations, widths)?))
    }

    /// Subtract the integrated shell populations from the core charges.
    ///
    /// # Errors
    ///
    /// Wrong core count or non-finite result.
    pub fn charges(&self, core: &[F]) -> Result<Vec<F>, MolRsError> {
        self.shift_charges(core, -1.)
    }

    /// Recover each unscreened core charge from the net site charge.
    ///
    /// Add the integrated shell populations in e. The core may include
    /// other contributions already folded into a point charge.
    ///
    /// # Errors
    /// Wrong site count or nonfinite result.
    ///
    /// ```
    /// use molrs::ff::charge::SlaterShells;
    /// use ndarray::array;
    /// let shells = SlaterShells::new(array![[2., 5.5]], array![[20., 2.]])?;
    /// assert_eq!(shells.core_charges(&[0.5])?, [8.]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn core_charges(&self, charges: &[F]) -> Result<Vec<F>, MolRsError> {
        self.shift_charges(charges, 1.)
    }

    fn shift_charges(&self, charges: &[F], sign: F) -> Result<Vec<F>, MolRsError> {
        if charges.len() != self.counts.len() {
            return Err(MolRsError::validation("expected one charge per shell site"));
        }
        charges
            .iter()
            .zip(self.populations.rows())
            .map(|(&z, row)| {
                let q = z + sign * row.sum();
                if q.is_finite() {
                    Ok(q)
                } else {
                    Err(MolRsError::validation("non-finite site charge"))
                }
            })
            .collect()
    }

    /// Compare supplied net site charges with integrated electron populations.
    ///
    /// Returns the sum of the supplied charges and the largest absolute
    /// site discrepancy from [`Self::charges`], both in elementary charges.
    /// No normalization or tolerance is applied.
    ///
    /// # Errors
    /// An incompatible site count, nonfinite values or unrepresentable totals.
    ///
    /// ```
    /// use molrs::ff::charge::SlaterShells;
    /// use ndarray::array;
    /// let shells = SlaterShells::new(array![[1.25], [0.75]], array![[1.], [2.]])?;
    /// let (total, error) = shells.charge_balance(&[1., 1.], &[-0.125, 0.125])?;
    /// assert_eq!((total, error), (0., 0.125));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn charge_balance(&self, core: &[F], charges: &[F]) -> Result<(F, F), MolRsError> {
        if charges.len() != self.counts.len() || charges.iter().any(|q| !q.is_finite()) {
            return Err(MolRsError::validation(
                "expected one finite charge per shell site",
            ));
        }
        let total = charge_sum(charges);
        let max_error = self
            .charges(core)?
            .iter()
            .zip(charges)
            .map(|(observed, reference)| (observed - reference).abs())
            .fold(0., F::max);
        if !total.is_finite() || !max_error.is_finite() {
            return Err(MolRsError::validation("nonfinite charge balance"));
        }
        Ok((total, max_error))
    }

    // Unit-charge numerator 1 − (1 + t/2) exp(−t), t=b*r.
    // exp_m1 avoids cancellation near a shell center.
    pub(super) fn screened_core(&self, site: usize, r: F, core: F) -> F {
        let mut total = 0.;
        for s in 0..self.counts[site] {
            let t = r * self.inverse_widths[[site, s]];
            let f = if t.is_infinite() {
                1.
            } else {
                -(-t).exp_m1() - 0.5 * t * (-t).exp()
            };
            total += self.populations[[site, s]] * f;
        }
        core - total
    }

    // Gauss's law uses the enclosed population, not the potential's
    // screening factor. The cumulative radial probability is P(3, b*r).
    pub(super) fn enclosed_charge(&self, site: usize, r: F, core: F) -> F {
        let mut charge = core;
        for s in 0..self.counts[site] {
            let t = r * self.inverse_widths[[site, s]];
            let fraction = if t < 1. {
                // Positive series avoids losing the leading t³/6 near zero.
                let mut term = 1.;
                let mut sum = 1.;
                let mut k = 4.;
                while term > F::EPSILON * sum {
                    term *= t / k;
                    sum += term;
                    k += 1.;
                }
                (-t).exp() * t.powi(3) * sum / 6.
            } else if t > 50. {
                // The missing tail is below half an ulp. Also covers b*r = ∞.
                1.
            } else {
                1. - (1. + t + 0.5 * t * t) * (-t).exp()
            };
            charge -= self.populations[[site, s]] * fraction;
        }
        charge
    }
}

/// Physical dipoles (e Å) and Buckingham quadrupoles (e Å²) in Cartesian axes.
/// A supplied electron-number density carries the opposite charge sign.
///
/// ```
/// use molrs::ff::charge::AtomicMultipoles;
/// use ndarray::array;
/// let mu = array![[1., 0., 0.]];
/// let theta = ndarray::Array3::zeros((1, 3, 3));
/// let moments = AtomicMultipoles::new(mu, theta, true)?;
/// assert_eq!(moments.dipoles()[[0, 0]], -1.);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone)]
pub struct AtomicMultipoles {
    dipoles: Array2<F>,
    quadrupoles: Array3<F>,
}

fn site_axes(axes: &ArrayView3<'_, F>, i: usize) -> Mat3 {
    std::array::from_fn(|k| std::array::from_fn(|a| axes[[i, k, a]]))
}

// Degenerate recipes can have just a z axis, or no active axis. Check
// orthonormality only where the mask says that the axis contributes.
fn validate_components(
    n: usize,
    axes: &ArrayView3<'_, F>,
    masks: &ArrayView2<'_, bool>,
) -> Result<(), MolRsError> {
    if n == 0
        || axes.dim() != (n, 3, 3)
        || masks.dim() != (n, 5)
        || axes.iter().any(|x| !x.is_finite())
    {
        return Err(MolRsError::validation(
            "expected finite axes (N, 3, 3) and masks (N, 5)",
        ));
    }
    for i in 0..n {
        let basis = site_axes(axes, i);
        let used = [
            masks[[i, 0]] || masks[[i, 3]] || masks[[i, 4]],
            masks[[i, 3]],
            masks[[i, 1]] || masks[[i, 2]] || masks[[i, 4]],
        ];
        for (j, &v) in basis.iter().enumerate() {
            if used[j]
                && ((dot(v, v) - 1.).abs() > 1e-6
                    || (0..j).any(|k| used[k] && dot(v, basis[k]).abs() > 1e-6))
            {
                return Err(MolRsError::validation("expected orthonormal active axes"));
            }
        }
    }
    Ok(())
}

impl AtomicMultipoles {
    /// Project the dipole and Buckingham tensor along a unit direction.
    pub(super) fn projections(&self, site: usize, e: Vec3) -> (F, F) {
        let mut dip = 0.;
        let mut quad = 0.;
        for a in 0..3 {
            dip += e[a] * self.dipoles[[site, a]];
            for b in 0..3 {
                quad += e[a] * self.quadrupoles[[site, a, b]] * e[b];
            }
        }
        (dip, quad)
    }

    /// Attach physical signs, negating both inputs for electron-number density.
    /// The supplied quadrupole convention is preserved without rescaling.
    ///
    /// # Errors
    ///
    /// Empty, non-finite or incompatible (N, 3) and (N, 3, 3) arrays.
    pub fn new(
        mut dipoles: Array2<F>,
        mut quadrupoles: Array3<F>,
        electron_density: bool,
    ) -> Result<Self, MolRsError> {
        if dipoles.is_empty()
            || dipoles.ncols() != 3
            || quadrupoles.dim() != (dipoles.nrows(), 3, 3)
            || dipoles
                .iter()
                .chain(quadrupoles.iter())
                .any(|v| !v.is_finite())
        {
            return Err(MolRsError::validation(
                "expected finite site dipoles (N, 3) and quadrupoles (N, 3, 3)",
            ));
        }
        if electron_density {
            dipoles.mapv_inplace(|v| -v);
            quadrupoles.mapv_inplace(|v| -v);
        }
        Ok(Self {
            dipoles,
            quadrupoles,
        })
    }
    /// Interpret one row of five local coefficients per site in the axes
    /// returned by [`super::MultipoleFrames::basis`]. The columns are μx, μz,
    /// axial, biaxial and xz. Forbidden components have zero weight.
    ///
    /// # Errors
    ///
    /// Wrong array shapes, missing or non-orthonormal required axes, or
    /// non-finite coefficients or moments.
    pub fn from_local(
        coefficients: ArrayView2<'_, F>,
        axes: ArrayView3<'_, F>,
        masks: ArrayView2<'_, bool>,
    ) -> Result<Self, MolRsError> {
        let n = coefficients.nrows();
        validate_components(n, &axes, &masks)?;
        if coefficients.ncols() != 5 || coefficients.iter().any(|x| !x.is_finite()) {
            return Err(MolRsError::validation(
                "expected finite (N, 5) coefficients",
            ));
        }
        let mut mu = Array2::zeros((n, 3));
        let mut theta = Array3::zeros((n, 3, 3));
        for i in 0..n {
            let [mx, mz, axial, biaxial, xz] = std::array::from_fn(|k| {
                if masks[[i, k]] {
                    coefficients[[i, k]]
                } else {
                    0.
                }
            });
            let [x, y, z] = site_axes(&axes, i);
            for a in 0..3 {
                mu[[i, a]] = mx * x[a] + mz * z[a];
                for b in 0..3 {
                    let trace = if a == b { 1. / 3. } else { 0. };
                    theta[[i, a, b]] = axial * (z[a] * z[b] - trace)
                        + biaxial * (x[a] * x[b] - y[a] * y[b])
                        + xz * (x[a] * z[b] + z[a] * x[b]);
                }
            }
        }
        Self::new(mu, theta, false)
    }

    /// Project physical moments into the allowed local components.
    ///
    /// Coefficients are ordered as in [`Self::from_local`]. A dipole normal
    /// to the xz plane and the xy and yz terms lie outside this subspace.
    /// For a symmetric traceless tensor the axial component is 3 Θzz / 2.
    ///
    /// # Errors
    ///
    /// Wrong array shapes, missing or non-orthonormal required axes, or
    /// non-finite results.
    pub fn local_components(
        &self,
        axes: ArrayView3<'_, F>,
        masks: ArrayView2<'_, bool>,
    ) -> Result<Array2<F>, MolRsError> {
        let n = self.dipoles.nrows();
        validate_components(n, &axes, &masks)?;
        let mut coefficients = Array2::zeros((n, 5));
        for i in 0..n {
            let [x, y, z] = site_axes(&axes, i);
            let mu = std::array::from_fn(|k| self.dipoles[[i, k]]);
            let project = |u: Vec3, v: Vec3| -> F {
                u.iter()
                    .enumerate()
                    .map(|(a, ua)| {
                        let row = std::array::from_fn(|b| self.quadrupoles[[i, a, b]]);
                        ua * dot(row, v)
                    })
                    .sum()
            };
            let values = [
                dot(mu, x),
                dot(mu, z),
                1.5 * project(z, z),
                0.5 * (project(x, x) - project(y, y)),
                project(x, z),
            ];
            for (k, v) in values.into_iter().enumerate() {
                if masks[[i, k]] {
                    if !v.is_finite() {
                        return Err(MolRsError::validation("non-finite multipole projection"));
                    }
                    coefficients[[i, k]] = v;
                }
            }
        }
        Ok(coefficients)
    }

    /// Physical dipoles in the input coordinate system.
    pub fn dipoles(&self) -> &Array2<F> {
        &self.dipoles
    }
    /// Physical quadrupoles in the input coordinate system.
    pub fn quadrupoles(&self) -> &Array3<F> {
        &self.quadrupoles
    }

    /// Maximum absolute trace and antisymmetric difference |Θᵢⱼ − Θⱼᵢ|
    /// across all supplied quadrupoles, without symmetrizing the input.
    pub fn quadrupole_residuals(&self) -> (F, F) {
        let mut trace: F = 0.;
        let mut asymmetry: F = 0.;
        for theta in self.quadrupoles.outer_iter() {
            trace = trace.max((theta[[0, 0]] + theta[[1, 1]] + theta[[2, 2]]).abs());
            for (i, j) in [(0, 1), (1, 2), (2, 0)] {
                asymmetry = asymmetry.max((theta[[i, j]] - theta[[j, i]]).abs());
            }
        }
        (trace, asymmetry)
    }
}

/// Sum the molecular dipole over atoms for one or more conformations.
///
/// Per-frame shapes are (N, 3) for positions and optional physical site
/// dipoles, (N,) for charges and (3,) for the optional Cartesian origin.
/// Each may have a leading frame dimension. An unbatched argument or a
/// single frame is shared across frames. Only the frame axis broadcasts.
/// The result has shape (3,) for entirely unbatched inputs and (frames, 3)
/// otherwise. Coordinates and dipoles must use a common unit of length.
///
/// # Errors
/// Empty or incompatible dimensions, invalid values or a nonfinite sum.
///
/// ```
/// use molrs::ff::charge::molecular_dipoles;
/// use ndarray::array;
/// let x = array![[0., 0., 0.], [2., 0., 0.]];
/// let q = array![[1., -1.], [-0.5, 0.5]];
/// let mu = molecular_dipoles(x.view().into_dyn(), q.view().into_dyn(), None, None)?;
/// assert_eq!(mu, array![[-2., 0., 0.], [1., 0., 0.]].into_dyn());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn molecular_dipoles(
    positions: ArrayViewD<'_, F>,
    charges: ArrayViewD<'_, F>,
    dipoles: Option<ArrayViewD<'_, F>>,
    origin: Option<ArrayViewD<'_, F>>,
) -> Result<ArrayD<F>, MolRsError> {
    let invalid = || {
        MolRsError::validation(
            "expected nonempty positions and dipoles (N, 3), charges (N,) and origin (3,) with compatible optional frame axes",
        )
    };
    let n = match positions.shape() {
        &[n, 3] | &[_, n, 3] if n > 0 => n,
        _ => return Err(invalid()),
    };
    let mut frames = None;
    let mut check = |shape: &[usize], item: &[usize]| {
        if shape == item {
            return Ok(());
        }
        match shape {
            &[count, ref tail @ ..] if count > 0 && tail == item => {
                frames = Some(count.max(frames.unwrap_or(1)));
                Ok(())
            }
            _ => Err(invalid()),
        }
    };
    check(positions.shape(), &[n, 3])?;
    check(charges.shape(), &[n])?;
    if let Some(mu) = &dipoles {
        check(mu.shape(), &[n, 3])?;
    }
    if let Some(o) = &origin {
        check(o.shape(), &[3])?;
    }
    let rows = frames.unwrap_or(1);
    let xyz = positions.broadcast((rows, n, 3)).ok_or_else(invalid)?;
    let q = charges.broadcast((rows, n)).ok_or_else(invalid)?;
    let mu = dipoles
        .as_ref()
        .map(|d| d.broadcast((rows, n, 3)).ok_or_else(invalid))
        .transpose()?;
    let o = origin
        .as_ref()
        .map(|a| a.broadcast((rows, 3)).ok_or_else(invalid))
        .transpose()?;
    let mut result = Array2::zeros((rows, 3));
    for ((frame, a), total) in result.indexed_iter_mut() {
        let center = o.as_ref().map_or(0., |v| v[[frame, a]]);
        *total = (0..n)
            .map(|i| {
                let site = mu.as_ref().map_or(0., |v| v[[frame, i, a]]);
                q[[frame, i]] * (xyz[[frame, i, a]] - center) + site
            })
            .sum::<F>();
        if !total.is_finite() {
            return Err(MolRsError::validation("non-finite molecular dipole"));
        }
    }
    Ok(if frames.is_none() {
        result.index_axis_move(Axis(0), 0).into_dyn()
    } else {
        result.into_dyn()
    })
}

/// Combine physical site charges, dipoles and Buckingham quadrupoles
/// about a common Cartesian origin. All axes must already be in the same
/// frame. A site at displacement d contributes q d + μ to the dipole.
/// The quadrupole adds the local tensor to the traceless part of
/// 3/2 (q d dᵀ + d μᵀ + μ dᵀ).
///
/// # Errors
///
/// Empty, incompatible or non-finite inputs, or unrepresentable moments.
///
/// ```
/// use molrs::ff::charge::molecular_moments;
/// let (mu, theta) = molecular_moments(&[[1., 0., 0.]], &[2.], None, None, [0.; 3])?;
/// assert_eq!(mu, [2., 0., 0.]);
/// assert_eq!(theta[1][1], -1.);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn molecular_moments(
    positions: &[Vec3],
    charges: &[F],
    dipoles: Option<ArrayView2<'_, F>>,
    quadrupoles: Option<ArrayView3<'_, F>>,
    origin: Vec3,
) -> Result<(Vec3, Mat3), MolRsError> {
    let n = positions.len();
    if n == 0
        || charges.len() != n
        || dipoles.as_ref().is_some_and(|mu| mu.dim() != (n, 3))
        || quadrupoles
            .as_ref()
            .is_some_and(|theta| theta.dim() != (n, 3, 3))
    {
        return Err(MolRsError::validation(
            "expected positions (N, 3), charges (N,), optional dipoles (N, 3) and quadrupoles (N, 3, 3)",
        ));
    }
    let mut total = [0.; 3];
    let mut second = [[0.; 3]; 3];
    let mut tensor = [[0.; 3]; 3];
    for (i, (&site, &q)) in positions.iter().zip(charges).enumerate() {
        let d = crate::op::vec3::sub(site, origin);
        let mu: Vec3 = std::array::from_fn(|a| dipoles.as_ref().map_or(0., |m| m[[i, a]]));
        for a in 0..3 {
            total[a] += q * d[a] + mu[a];
            for b in 0..3 {
                if a <= b {
                    second[a][b] += q * d[a] * d[b] + (d[a] * mu[b] + mu[a] * d[b]);
                }
                if let Some(theta) = &quadrupoles {
                    tensor[a][b] += theta[[i, a, b]];
                }
            }
        }
    }
    let trace = second[0][0] + second[1][1] + second[2][2];
    for (a, row) in tensor.iter_mut().enumerate() {
        for (b, value) in row.iter_mut().enumerate() {
            *value += 1.5 * second[a.min(b)][a.max(b)] - if a == b { 0.5 * trace } else { 0. };
        }
    }
    if total
        .iter()
        .chain(tensor.iter().flatten())
        .any(|v| !v.is_finite())
    {
        return Err(MolRsError::validation("non-finite molecular moments"));
    }
    Ok((total, tensor))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn core_charges_include_all_electrons_and_reject_overflow() {
        let shells =
            SlaterShells::new(array![[2., 5.5], [0.75, 0.]], array![[20., 2.], [1., 1.]]).unwrap();
        assert_eq!(shells.core_charges(&[0.5, -0.25]).unwrap(), [8., 0.5]);
        assert!(shells.core_charges(&[1.]).is_err());
        let huge = SlaterShells::new(array![[F::MAX]], array![[1.]]).unwrap();
        assert!(huge.core_charges(&[F::MAX]).is_err());
    }

    #[test]
    fn molecular_dipoles_broadcast_only_frames_and_translate_charged_systems() {
        let x = array![[1., 0., 0.], [0., 1., 0.]].into_dyn();
        let q = array![[1., -1.], [2., -1.]].into_dyn();
        let mu = array![[0., 0., 1.], [0., 0., 0.5]].into_dyn();
        let origin = array![[3., 2., 1.], [3., 2., 1.]].into_dyn();
        let d =
            molecular_dipoles(x.view(), q.view(), Some(mu.view()), Some(origin.view())).unwrap();
        assert_eq!(d, array![[1., -1., 1.5], [-1., -3., 0.5]].into_dyn());
        let one = array![1., -1.].into_dyn();
        let d = molecular_dipoles(x.view(), one.view(), None, None).unwrap();
        assert_eq!(d, array![1., -1., 0.].into_dyn());
        for bad in [
            array![1.].into_dyn(),
            array![F::NAN, 1.].into_dyn(),
            Array2::zeros((3, 2)).into_dyn(),
        ] {
            assert!(molecular_dipoles(x.view(), bad.view(), None, Some(origin.view())).is_err());
        }
    }

    #[test]
    fn valence_reduces_the_core_and_conserves_site_charges() {
        let shells = SlaterShells::new(
            array![[2., 8., 5.25, 0.], [0.75, 0., 0., 0.]],
            array![[30., 9., 2.75, 99.], [3.25, 1., 1., 1.]],
        )
        .unwrap();
        let (p, k) = shells.valence_first().unwrap();
        assert_eq!(p, array![[5.25, 8., 2.], [0.75, 0., 0.]]);
        assert_eq!(k, array![[2.75, 9., 30.], [3.25, 3.25, 3.25]]);
        let z = [15., 1.];
        let (core, s) = shells.valence(&z, Some(0.5)).unwrap();
        assert_eq!(core, [5., 1.]);
        assert_eq!(s.counts(), [1, 1]);
        assert_eq!(s.inverse_widths(), &array![[3.], [3.]]);
        assert_eq!(s.charges(&core).unwrap(), shells.charges(&z).unwrap());
        assert_eq!(
            shells.valence(&z, None).unwrap().1.inverse_widths(),
            &array![[2.75], [3.25]]
        );
        assert!(shells.valence(&[10., 1.], None).is_err());
        assert!(shells.valence(&[15.], None).is_err());
        for step in [0., -1., F::NAN, F::INFINITY, 8., F::from_bits(1)] {
            assert!(shells.valence(&z, Some(step)).is_err());
        }
    }

    #[test]
    fn valence_requires_an_occupied_prefix() {
        for p in [
            array![[0., 0., 0.]],
            array![[1., 0., 2.]],
            array![[0., 1., 0.]],
        ] {
            let s = SlaterShells::new(p, Array2::ones((1, 3))).unwrap();
            assert!(s.valence_first().is_err());
            assert!(s.valence(&[6.], None).is_err());
        }
    }

    #[test]
    fn charge_balance_accounts_for_every_site_and_refuses_overflow() {
        for n in [1, 7, 8, 9, 127, 128, 129, 513] {
            let shells = SlaterShells::new(Array2::ones((n, 1)), Array2::ones((n, 1))).unwrap();
            let q = vec![0.125; n];
            let core = vec![1.; n];
            assert_eq!(
                shells.charge_balance(&core, &q).unwrap(),
                (n as F / 8., 0.125)
            );
            assert!(shells.charge_balance(&core, &q[1..]).is_err());
            assert!(shells.charge_balance(&core[1..], &q).is_err());
        }
        let shell = SlaterShells::new(Array2::ones((2, 1)), Array2::ones((2, 1))).unwrap();
        assert!(shell.charge_balance(&[1., 1.], &[F::MAX; 2]).is_err());
        assert!(shell.charge_balance(&[F::MAX, 1.], &[-F::MAX, 1.]).is_err());
    }

    #[test]
    fn local_moments_rotate_and_project_to_the_allowed_subspace() {
        // Local x, y, z point along lab y, z, x.
        let axes = array![[[0., 1., 0.], [0., 0., 1.], [1., 0., 0.]]];
        let mask = array![[true, true, true, true, true]];
        let values = array![[2., -3., 3., 0.5, 0.25]];
        let m = AtomicMultipoles::from_local(values.view(), axes.view(), mask.view()).unwrap();
        assert_eq!(m.dipoles(), &array![[-3., 2., 0.]]);
        assert_eq!(
            m.quadrupoles(),
            &array![[[2., 0.25, 0.], [0.25, -0.5, 0.], [0., 0., -1.5]]]
        );
        assert_eq!(
            m.local_components(axes.view(), mask.view()).unwrap(),
            values
        );
        let off = array![[false, false, false, false, false]];
        let empty = Array3::zeros((1, 3, 3));
        assert_eq!(
            m.local_components(empty.view(), off.view()).unwrap(),
            Array2::<F>::zeros((1, 5))
        );
        assert!(m.local_components(empty.view(), mask.view()).is_err());
        let parallel = array![[[0., 1., 0.], [0., 1., 0.], [1., 0., 0.]]];
        assert!(m.local_components(parallel.view(), mask.view()).is_err());
    }

    #[test]
    fn translate_charge_and_dipole_to_buckingham_convention() {
        let mu = array![[1., 2., 0.]];
        let theta = ndarray::Array3::zeros((1, 3, 3));
        let x = [[2., -1., 0.]];
        let (m, t) = molecular_moments(
            &x,
            &[-1.],
            Some(mu.view()),
            Some(theta.view()),
            [1., -1., 0.],
        )
        .unwrap();
        assert_eq!(m, [0., 2., 0.]);
        assert_eq!(t, [[1., 3., 0.], [3., -0.5, 0.], [0., 0., -0.5]]);
        let moments = AtomicMultipoles::new(mu, theta, false).unwrap();
        assert_eq!(moments.quadrupole_residuals(), (0., 0.));
        assert!(molecular_moments(&x, &[1.], None, None, [F::NAN; 3]).is_err());
        assert!(molecular_moments(&x, &[], None, None, [0.; 3]).is_err());
    }

    #[test]
    fn signed_moments_and_shell_populations() {
        let m = AtomicMultipoles::new(
            array![[0., 2., 3.]],
            Array3::from_elem((1, 3, 3), -1.),
            true,
        )
        .unwrap();
        assert_eq!(m.dipoles()[[0, 1]], -2.);
        assert_eq!(m.quadrupoles()[[0, 1, 2]], 1.);
        let rows = array![[0., 0., 2.], [0., 1.5, 4.], [1., 1.25, 1.]];
        let shells = SlaterShells::from_rows(2, rows.view(), None).unwrap();
        assert_eq!(shells.counts(), [2, 1]);
        assert_eq!(shells.charges(&[2., 1.]).unwrap(), [0.5, -0.25]);
        assert_eq!(shells.inverse_widths()[[1, 1]], 1.);
        assert!((shells.screened_core(0, 1e-20, 0.) / 1e-20 + 3.).abs() < 1e-14);
        assert_eq!(shells.screened_core(1, F::MAX, 1.), -0.25);
    }

    #[test]
    fn invalid_shells_and_moments_fail_before_use() {
        for j in [-0.5, 0., 1.5, 2., F::NAN, F::INFINITY] {
            let rows = array![[0., 1., 2.], [j, 1., 2.]];
            assert!(SlaterShells::from_rows(2, rows.view(), None).is_err());
        }
        let rows = array![[0., 1., 2.], [1., 1., 2.], [1., 0., 1.]];
        assert!(SlaterShells::from_rows(2, rows.view(), Some(1)).is_err());
        assert!(SlaterShells::from_rows(2, rows.view(), Some(usize::MAX)).is_err());
        assert!(SlaterShells::new(array![[-1.]], array![[1.]]).is_err());
        assert!(SlaterShells::new(array![[1.]], array![[0.]]).is_err());
        assert!(
            AtomicMultipoles::new(array![[1., 2., 3.]], Array3::zeros((1, 2, 3)), false).is_err()
        );
    }
}
