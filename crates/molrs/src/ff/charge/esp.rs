//! Charge-constrained least squares on electrostatic probes.

use super::{AtomicMultipoles, SlaterShells};
use crate::core::MolRsError;
use crate::op::vec3::{dot, norm, sub};
use crate::op::{F, Vec3};
use ndarray::{Array1, Array2, Array3, ArrayView1};

fn inner(a: &[F], b: &[F]) -> F {
    a.iter().zip(b).map(|(u, v)| u * v).sum()
}

// Evaluate the unit Householder normal for a nonzero vector. Scaling
// first avoids squaring a large component or losing a tiny column.
fn reflector(x: &[F]) -> Vec<F> {
    let scale = x.iter().map(|v| v.abs()).fold(0., F::max);
    let mut u: Vec<_> = x.iter().map(|v| v / scale).collect();
    u[0] += inner(&u, &u).sqrt().copysign(u[0]);
    let s = inner(&u, &u).sqrt();
    for v in &mut u {
        *v /= s;
    }
    u
}

fn reflect(u: &[F], x: &mut [F]) {
    let d = 2. * inner(u, x);
    for (v, &w) in x.iter_mut().zip(u) {
        *v -= d * w;
    }
}

// Pivoted Householder QR on columns. The unknowns are the class
// charges in an orthonormal basis of the charge-neutral subspace.
// Orthogonal transformations keep both the residual and solution norms.
fn least_squares(mut cols: Vec<Vec<F>>, mut rhs: Vec<F>, cutoff: F) -> Vec<F> {
    let n = cols.len();
    let mut order: Vec<_> = (0..n).collect();
    let mut rank = 0;
    for k in 0..n.min(rhs.len()) {
        let mut best = k;
        let mut largest = 0.;
        for (j, col) in cols.iter().enumerate().skip(k) {
            let s = inner(&col[k..], &col[k..]);
            if s > largest {
                largest = s;
                best = j;
            }
        }
        if largest.sqrt() <= cutoff {
            break;
        }
        order.swap(k, best);
        cols.swap(k, best);
        let u = reflector(&cols[k][k..]);
        for col in &mut cols[k..] {
            reflect(&u, &mut col[k..]);
        }
        cols[k][k + 1..].fill(0.);
        reflect(&u, &mut rhs[k..]);
        rank += 1;
    }
    let mut x = vec![0.; n];
    if rank == n {
        for i in (0..n).rev() {
            let rest: F = cols[i + 1..]
                .iter()
                .zip(&x[i + 1..])
                .map(|(column, c)| column[i] * c)
                .sum();
            x[i] = (rhs[i] - rest) / cols[i][i];
        }
    } else {
        // Complete orthogonal decomposition. QR of the transpose of
        // the independent rows R gives R = [U^T 0] Z^T. Setting the
        // free coordinates of Z^T x to zero gives the minimum norm.
        let mut rows: Vec<Vec<F>> = (0..rank)
            .map(|i| cols.iter().map(|c| c[i]).collect())
            .collect();
        let mut normals = Vec::with_capacity(rank);
        for i in 0..rank {
            let u = reflector(&rows[i][i..]);
            for row in &mut rows[i..] {
                reflect(&u, &mut row[i..]);
            }
            x[i] = (rhs[i] - inner(&rows[i][..i], &x[..i])) / rows[i][i];
            normals.push(u);
        }
        for (i, u) in normals.iter().enumerate().rev() {
            reflect(u, &mut x[i..]);
        }
    }
    let mut result = vec![0.; n];
    for (j, v) in order.into_iter().zip(x) {
        result[j] = v;
    }
    result
}

fn quadratic(design: &Array2<F>, target: &[F]) -> Result<(Array2<F>, Array1<F>, F), MolRsError> {
    if target.len() != design.nrows() || target.iter().any(|x| !x.is_finite()) {
        return Err(MolRsError::validation(
            "expected one finite target per probe",
        ));
    }
    let v = ArrayView1::from(target);
    let n = target.len() as F;
    let gram = design.t().dot(design) / n;
    let rhs = design.t().dot(&v) / n;
    let constant = v.dot(&v) / n;
    if !constant.is_finite() || gram.iter().chain(rhs.iter()).any(|x| !x.is_finite()) {
        return Err(MolRsError::validation("non-finite potential quadratic"));
    }
    Ok((gram, rhs, constant))
}

/// Point-charge and dipole electrostatic potentials in free space.
/// Coordinates and probe points use Å. The Coulomb factor sets the
/// potential unit, e.g. 1 for charge per Å.
///
/// ```
/// use molrs::ff::charge::EspGrid;
/// let probes = [[2.,0.,0.], [0.,1.,0.]];
/// let sites = [[0.,0.,0.], [1.,0.,0.]];
/// let grid = EspGrid::new(&probes, &sites, 1.)?;
/// let v = grid.potential(&[-0.4, 0.4], None)?;
/// assert!((v[0]-0.2).abs() < 1e-14);
/// let q = grid.fit_charges(&v, &[0, 1], 0., None, 0., 1e-12)?;
/// assert!((q[0]+0.4).abs() < 1e-14);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone)]
pub struct EspGrid {
    probes: Vec<Vec3>,
    sites: Vec<Vec3>,
    coulomb: F,
    design: Array2<F>,
}

impl EspGrid {
    /// Precompute the probe-by-site matrix of Coulomb coefficients.
    ///
    /// # Errors
    ///
    /// Empty or non-finite inputs, a non-positive scale, a probe on a
    /// site, or a distance or Coulomb coefficient outside the finite range.
    pub fn new(probes: &[Vec3], sites: &[Vec3], coulomb: F) -> Result<Self, MolRsError> {
        if probes.is_empty() || sites.is_empty() || !coulomb.is_finite() || coulomb <= 0. {
            return Err(MolRsError::validation(
                "expected probes, sites and a positive Coulomb factor",
            ));
        }
        let mut design = Array2::zeros((probes.len(), sites.len()));
        for (row, &p) in probes.iter().enumerate() {
            for (col, &x) in sites.iter().enumerate() {
                let d = norm(sub(p, x));
                let factor = coulomb / d;
                if !d.is_finite() || !factor.is_finite() || factor <= 0. {
                    return Err(MolRsError::validation(
                        "expected finite distances and distinct probe and site positions",
                    ));
                }
                design[[row, col]] = factor;
            }
        }
        Ok(Self {
            probes: probes.to_vec(),
            sites: sites.to_vec(),
            coulomb,
            design,
        })
    }

    /// Charge design matrix with probe rows and atomic columns.
    pub fn charge_design(&self) -> &Array2<F> {
        &self.design
    }

    /// Compress the mean squared error of site charges against a probe target.
    ///
    /// The returned Gram matrix G, right-hand side b and constant c give the
    /// objective qᵀGq − 2bᵀq + c in squared potential units. The normalization
    /// is by probe count only. For the charge fit itself, use
    /// [`Self::fit_charges`] to avoid squaring the condition number.
    ///
    /// # Errors
    ///
    /// Missing or non-finite targets, or overflow in the quadratic terms.
    pub fn charge_quadratic(&self, target: &[F]) -> Result<(Array2<F>, Array1<F>, F), MolRsError> {
        quadratic(&self.design, target)
    }

    /// Compress the mean squared residual for a signed amplitude along
    /// each supplied dipole direction. Directions carry their original
    /// scale. A zero vector disables that site's contribution.
    ///
    /// For amplitudes a, the site moments are μᵢ = aᵢ dᵢ. To fit a correction
    /// to an existing field, pass the reference minus the current potential.
    /// The returned G, b and c give aᵀGa − 2bᵀa + c.
    ///
    /// # Errors
    ///
    /// Missing or non-finite targets or directions, or a non-finite result.
    pub fn dipole_quadratic(
        &self,
        target: &[F],
        directions: &[Vec3],
    ) -> Result<(Array2<F>, Array1<F>, F), MolRsError> {
        if directions.len() != self.sites.len()
            || directions.iter().flatten().any(|v| !v.is_finite())
        {
            return Err(MolRsError::validation(
                "expected one finite dipole direction per site",
            ));
        }
        let design = Array2::from_shape_fn(self.design.dim(), |(p, i)| {
            let r = sub(self.probes[p], self.sites[i]);
            self.design[[p, i]] * (dot(r, directions[i]) / dot(r, r))
        });
        quadratic(&design, target)
    }

    /// Potential at the probes due to site charges and optional dipoles.
    /// A dipole at x contributes k μ·(p − x)/|p − x|³ at p.
    ///
    /// # Errors
    ///
    /// Incorrect number of site charges or dipoles or non-finite result.
    pub fn potential(&self, charges: &[F], dipoles: Option<&[Vec3]>) -> Result<Vec<F>, MolRsError> {
        if charges.len() != self.sites.len()
            || dipoles.is_some_and(|mu| mu.len() != self.sites.len())
        {
            return Err(MolRsError::validation(
                "expected one charge and, if given, one dipole per site",
            ));
        }
        let mut result = Vec::with_capacity(self.probes.len());
        for (p, row) in self.probes.iter().zip(self.design.rows()) {
            let mut value: F = row.iter().zip(charges).map(|(a, q)| a * q).sum();
            if let Some(mu) = dipoles {
                for ((&site, &moment), &factor) in self.sites.iter().zip(mu).zip(row) {
                    let r = sub(*p, site);
                    value += factor * (dot(r, moment) / dot(r, r));
                }
            }
            if !value.is_finite() {
                return Err(MolRsError::validation("non-finite potential"));
            }
            result.push(value);
        }
        Ok(result)
    }

    /// Potential and electric field at each probe due to each site.
    ///
    /// The two arrays have shapes (probes, sites) and (probes, sites, 3).
    /// Both include the grid's Coulomb factor. The field is the negative
    /// gradient with respect to the probe position. With no shells, `core`
    /// contains the point charges. With shells, the spherical contribution
    /// to the field uses the charge enclosed within the probe radius.
    /// Cartesian multipoles use the same normalization as [`Self::density_potential`].
    ///
    /// # Errors
    ///
    /// Site counts disagree, or a core charge, potential or field is nonfinite.
    ///
    /// ```
    /// use molrs::ff::charge::EspGrid;
    /// let grid = EspGrid::new(&[[2., 0., 0.]], &[[0.; 3]], 1.)?;
    /// let (potential, field) = grid.site_potential_field(&[2.], None, None)?;
    /// assert_eq!(potential[[0, 0]], 1.);
    /// assert_eq!(field[[0, 0, 0]], 0.5);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn site_potential_field(
        &self,
        core: &[F],
        shells: Option<&SlaterShells>,
        moments: Option<&AtomicMultipoles>,
    ) -> Result<(Array2<F>, Array3<F>), MolRsError> {
        let (p, n) = self.design.dim();
        if core.len() != n
            || core.iter().any(|q| !q.is_finite())
            || shells.is_some_and(|s| s.counts().len() != n)
            || moments.is_some_and(|m| m.dipoles().nrows() != n)
        {
            return Err(MolRsError::validation(
                "expected one finite charge and matching optional shells and moments per site",
            ));
        }
        let mut potential = Array2::zeros((p, n));
        let mut field = Array3::zeros((p, n, 3));
        for (j, &point) in self.probes.iter().enumerate() {
            for (i, &charge) in core.iter().enumerate() {
                let r = sub(point, self.sites[i]);
                let d = norm(r);
                let e = r.map(|v| v / d);
                let factor = self.design[[j, i]];
                let mut value = shells.map_or(charge, |s| s.screened_core(i, d, charge));
                let enclosed = shells.map_or(charge, |s| s.enclosed_charge(i, d, charge));
                let mut electric = e.map(|v| v * enclosed);
                if let Some(m) = moments {
                    let (dip, quad) = m.projections(i, e);
                    value += (dip + quad / d) / d;
                    let theta = m.quadrupoles();
                    for a in 0..3 {
                        // d(eᵀΘe)/de = (Θ + Θᵀ)e, including off-diagonal terms.
                        let mut derivative = 0.;
                        for b in 0..3 {
                            derivative += (theta[[i, a, b]] + theta[[i, b, a]]) * e[b];
                        }
                        let dipole = 3. * dip * e[a] - m.dipoles()[[i, a]];
                        let quadrupole = 5. * quad * e[a] - derivative;
                        electric[a] += (dipole + quadrupole / d) / d;
                    }
                }
                potential[[j, i]] = factor * value;
                for a in 0..3 {
                    field[[j, i, a]] = factor * electric[a] / d;
                }
            }
        }
        if potential.iter().chain(field.iter()).any(|v| !v.is_finite()) {
            return Err(MolRsError::validation("nonfinite site potential or field"));
        }
        Ok((potential, field))
    }

    /// Free-space potential of Slater electron shells and point multipoles.
    ///
    /// For each site and probe displacement R of length r, the dipole
    /// contributes k μ·R/r³ and the Buckingham quadrupole k R·Θ·R/r⁵.
    /// The radial part is the point core potential minus the potential of
    /// the integrated exponential shells. Without shells, `core` holds the
    /// net site charges. There is no cutoff or periodicity.
    ///
    /// # Errors
    ///
    /// Site counts disagree or a core charge or potential is non-finite.
    pub fn density_potential(
        &self,
        core: &[F],
        shells: Option<&SlaterShells>,
        moments: &AtomicMultipoles,
    ) -> Result<Vec<F>, MolRsError> {
        let n = self.sites.len();
        if core.len() != n
            || shells.is_some_and(|s| s.counts().len() != n)
            || moments.dipoles().nrows() != n
            || core.iter().any(|z| !z.is_finite())
        {
            return Err(MolRsError::validation(
                "expected one finite core charge, optional shell row and multipole per site",
            ));
        }
        let mut result = Vec::with_capacity(self.probes.len());
        for (&p, row) in self.probes.iter().zip(self.design.rows()) {
            let mut total = 0.;
            for (i, &factor) in row.iter().enumerate() {
                let r = sub(p, self.sites[i]);
                let d = norm(r);
                let e = r.map(|v| v / d);
                let (dip, quad) = moments.projections(i, e);
                let charge = shells.map_or(core[i], |s| s.screened_core(i, d, core[i]));
                total += factor * (charge + (dip + quad / d) / d);
            }
            if !total.is_finite() {
                return Err(MolRsError::validation("non-finite density potential"));
            }
            result.push(total);
        }
        Ok(result)
    }

    /// Fit one charge per equivalence class at a fixed total charge.
    ///
    /// Minimize mean squared potential error divided by k², plus
    /// `restraint` times the mean squared deviation of the class charges
    /// from the per-class averages of `prior` (zero if omitted). The
    /// output is in site order. Class IDs run from zero without gaps.
    ///
    /// Pivoted QR works in a charge-neutral subspace. Pivots at most
    /// `rcond` times the largest original column norm are discarded.
    /// For an unrestrained deficient fit, return the solution of least
    /// Euclidean norm in class charges.
    ///
    /// # Errors
    ///
    /// Invalid classes, mismatched input lengths, non-finite data or
    /// solution, negative restraint or relative cutoff outside [0, 1).
    pub fn fit_charges(
        &self,
        target: &[F],
        classes: &[usize],
        total_charge: F,
        prior: Option<&[F]>,
        restraint: F,
        rcond: F,
    ) -> Result<Vec<F>, MolRsError> {
        let n = self.sites.len();
        let p = self.probes.len();
        if target.len() != p
            || target.iter().any(|v| !v.is_finite())
            || prior.is_some_and(|q| q.len() != n || q.iter().any(|v| !v.is_finite()))
            || !total_charge.is_finite()
            || !restraint.is_finite()
            || restraint < 0.
            || !(0.0..1.).contains(&rcond)
        {
            return Err(MolRsError::validation(
                "invalid fit targets, charge, prior, restraint or cutoff",
            ));
        }
        if classes.len() != n || classes.iter().any(|&i| i >= n) {
            return Err(MolRsError::validation(
                "expected one class in 0..n for each atom",
            ));
        }
        let m = classes.iter().copied().max().unwrap_or(0) + 1;
        let mut counts = vec![0.; m];
        for &j in classes {
            counts[j] += 1.;
        }
        if counts.contains(&0.) {
            return Err(MolRsError::validation(
                "expected dense classes starting at zero",
            ));
        }
        if m == 1 {
            return Ok(vec![total_charge / n as F; n]);
        }
        // Start from the orthogonal projection of the prior onto the
        // constraint plane. With zero restraint, use the closest point
        // to the origin to define a minimum-norm solution.
        let mut center = vec![0.; m];
        if let Some(charges) = prior.filter(|_| restraint > 0.) {
            for (&j, &q) in classes.iter().zip(charges) {
                center[j] += q / counts[j];
            }
        }
        let correction = (total_charge - inner(&counts, &center)) / inner(&counts, &counts);
        for (q, w) in center.iter_mut().zip(&counts) {
            *q += correction * w;
        }
        let normal = reflector(&counts);
        let penalty = (restraint * (p as F / m as F)).sqrt();
        let rows = p + if restraint > 0. { m - 1 } else { 0 };
        let mut cols = vec![vec![0.; rows]; m - 1];
        let mut rhs = vec![0.; rows];
        let mut row = vec![0.; m];
        let mut squares = vec![0.; m];
        for (i, coeff) in self.design.rows().into_iter().enumerate() {
            row.fill(0.);
            for (&j, &a) in classes.iter().zip(coeff) {
                row[j] += a / self.coulomb;
            }
            for (d, x) in squares.iter_mut().zip(&row) {
                *d += x * x;
            }
            rhs[i] = target[i] / self.coulomb - inner(&row, &center);
            reflect(&normal, &mut row);
            for (col, &value) in cols.iter_mut().zip(&row[1..]) {
                col[i] = value;
            }
        }
        if restraint > 0. {
            for (j, col) in cols.iter_mut().enumerate() {
                col[p + j] = penalty;
            }
        }
        let scale = squares.into_iter().fold(0., F::max).sqrt().max(penalty);
        if !scale.is_finite() || scale == 0. || rhs.iter().any(|v| !v.is_finite()) {
            return Err(MolRsError::validation("unrepresentable electrostatic fit"));
        }
        let mut update = vec![0.];
        update.extend(least_squares(cols, rhs, scale * rcond));
        reflect(&normal, &mut update);
        for (q, step) in center.iter_mut().zip(update) {
            *q += step;
        }
        // Put round-off in the constrained direction back on the plane.
        let err = (total_charge - inner(&counts, &center)) / inner(&counts, &counts);
        for (q, w) in center.iter_mut().zip(&counts) {
            *q += err * w;
            if !q.is_finite() {
                return Err(MolRsError::validation("non-finite fitted charge"));
            }
        }
        Ok(classes.iter().map(|&j| center[j]).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quadratic_matches_mean_squared_error_for_unequal_probes() {
        let sites = [[0., 0., 0.], [1., 0., 0.]];
        let probes = [[2., 0., 0.], [-1., 0., 0.]];
        let grid = EspGrid::new(&probes, &sites, 2.).unwrap();
        let (g, b, c) = grid.charge_quadratic(&[2., -1.]).unwrap();
        assert_eq!(g, ndarray::array![[2.5, 2.], [2., 2.5]]);
        assert_eq!(b, ndarray::array![0., 1.5]);
        assert_eq!(c, 2.5);
        assert!(grid.charge_quadratic(&[1.]).is_err());
        assert!(grid.charge_quadratic(&[1., F::INFINITY]).is_err());
        assert!(grid.charge_quadratic(&[F::MAX, 0.]).is_err());
    }

    #[test]
    fn dipole_quadratic_scales_each_site_and_retains_sign() {
        let grid = EspGrid::new(
            &[[2., 0., 0.], [-1., 0., 0.]],
            &[[0., 0., 0.], [1., 0., 0.]],
            2.,
        )
        .unwrap();
        // The columns are [1, -4] and [-2, 0.5].
        let axes = [[2., 0., 0.], [-1., 0., 0.]];
        let (g, b, c) = grid.dipole_quadratic(&[2., -1.], &axes).unwrap();
        assert_eq!(g, ndarray::array![[8.5, -2.], [-2., 2.125]]);
        assert_eq!(b, ndarray::array![3., -2.25]);
        assert_eq!(c, 2.5);
        assert!(grid.dipole_quadratic(&[1.], &axes).is_err());
        assert!(grid.dipole_quadratic(&[1., 2.], &axes[..1]).is_err());
        assert!(grid.dipole_quadratic(&[1., 2.], &[[F::NAN; 3]; 2]).is_err());
    }

    #[test]
    fn field_is_the_negative_probe_gradient_with_screening_and_all_moments() {
        use ndarray::array;
        let sites = [[1., 0., 0.], [-0.25, 1., 0.]];
        let charges = [2.1, 1.2];
        let shells =
            SlaterShells::new(array![[1., 1.], [0.7, 0.1]], array![[2., 3.], [0.2, 1.]]).unwrap();
        let moments = AtomicMultipoles::new(
            array![[0.1, 0.2, -0.3], [0., -0.2, 0.4]],
            array![
                [[0.1, 0.3, 0.], [0.3, -0.2, 0.], [0., 0., 0.1]],
                [[0., 0., 0.7], [0., 0., -0.2], [0.3, 0.1, 0.]]
            ],
            false,
        )
        .unwrap();
        let probe = [1.7, 0.4, 0.8];
        let grid = |p| EspGrid::new(&[p], &sites, 1.9).unwrap();
        let value = |p| {
            grid(p)
                .density_potential(&charges, Some(&shells), &moments)
                .unwrap()[0]
        };
        let (v, field) = grid(probe)
            .site_potential_field(&charges, Some(&shells), Some(&moments))
            .unwrap();
        assert!((value(probe) - v.sum()).abs() < 1e-14);
        for a in 0..3 {
            let mut lo = probe;
            let mut hi = probe;
            lo[a] -= 1e-5;
            hi[a] += 1e-5;
            let gradient = (value(hi) - value(lo)) / 2e-5;
            assert!((gradient + field[[0, 0, a]] + field[[0, 1, a]]).abs() < 1e-9);
        }
    }

    #[test]
    fn slater_field_at_small_and_large_radii() {
        use ndarray::array;
        let shells = SlaterShells::new(array![[1.]], array![[1.]]).unwrap();
        let grid = EspGrid::new(&[[1e-9, 0., 0.], [100., 0., 0.]], &[[0.; 3]], 1.).unwrap();
        let (_, field) = grid
            .site_potential_field(&[0.], Some(&shells), None)
            .unwrap();
        assert!((field[[0, 0, 0]] + 1e-9 / 6.).abs() < 1e-18);
        assert!((field[[1, 0, 0]] + 1e-4).abs() < 1e-18);
        assert!(grid.site_potential_field(&[F::MAX], None, None).is_err());
    }

    #[test]
    fn shell_penetration_and_off_diagonal_quadrupoles() {
        use ndarray::array;
        let shells = SlaterShells::new(array![[2.]], array![[0.5]]).unwrap();
        let m = AtomicMultipoles::new(
            array![[1., 0., 0.]],
            array![[[0., 1., 0.], [1., 0., 0.], [0., 0., 0.]]],
            false,
        )
        .unwrap();
        let grid = EspGrid::new(&[[2., 0., 0.], [3., 4., 0.]], &[[0.; 3]], 2.).unwrap();
        let point = grid.density_potential(&[2.], None, &m).unwrap();
        assert!((point[0] - 2.5).abs() < 1e-14);
        assert!((point[1] - 2. * (2. / 5. + 3. / 125. + 24. / 3125.)).abs() < 1e-14);
        let v = grid.density_potential(&[2.], Some(&shells), &m).unwrap();
        assert!((v[0] - (3. / std::f64::consts::E + 0.5)).abs() < 1e-14);
        assert!((v[1] - 2. * (4.5 * (-2.5f64).exp() / 5. + 3. / 125. + 24. / 3125.)).abs() < 1e-14);
        assert!(grid.density_potential(&[0.; 2], Some(&shells), &m).is_err());
    }

    #[test]
    fn field_sign_units_and_class_means() {
        let grid = EspGrid::new(&[[2., 0., 0.]], &[[0., 0., 0.], [1., 0., 0.]], 2.).unwrap();
        let v = grid
            .potential(&[1., 0.], Some(&[[0., 0., 0.], [-2., 0., 0.]]))
            .unwrap();
        assert_eq!(v, [-3.]);
        let q = grid
            .fit_charges(&[1.], &[0, 1], 0., None, 0.25, 1e-12)
            .unwrap();
        assert!((q[0] + 0.5).abs() < 1e-14);
        assert!((q[1] - 0.5).abs() < 1e-14);
        let q = grid
            .fit_charges(&[1.], &[0, 1], 0., Some(&[0.5, -0.5]), 0.25, 1e-12)
            .unwrap();
        assert!((q[1] - 0.25).abs() < 1e-14);
        let tied = grid
            .fit_charges(&[1.], &[0, 0], -2., None, 0., 1e-12)
            .unwrap();
        assert_eq!(tied, [-1., -1.]);
    }

    #[test]
    fn deficient_constrained_fit_returns_minimum_norm_charges() {
        let grid = EspGrid::new(
            &[[3., 0., 0.]],
            &[[0., 0., 0.], [2., 0., 0.], [0., 0., 0.]],
            1.,
        )
        .unwrap();
        for classes in [[0, 1, 0], [2, 1, 0], [0, 2, 1]] {
            let q = grid
                .fit_charges(&[0.6], &classes, 1., None, 0., 1e-12)
                .unwrap();
            assert!((q[0] - 0.3).abs() < 1e-14);
            assert!((q[2] - 0.3).abs() < 1e-14);
            assert!((q[1] - 0.4).abs() < 1e-14);
        }
        let grid = EspGrid::new(
            &[[1., 0., 0.]],
            &[[0., 0., 0.], [2., 0., 0.], [0., 0., 0.]],
            1.,
        )
        .unwrap();
        let q = grid
            .fit_charges(&[2.], &[0, 1, 1], 1., None, 0., 1e-12)
            .unwrap();
        for (a, b) in q.into_iter().zip([0.2, 0.4, 0.4]) {
            assert!((a - b).abs() < 1e-14);
        }
    }

    #[test]
    fn fit_respects_units_and_multiple_unequal_classes() {
        let x = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., -1.]];
        let p = [[0., 0., 3.], [3., 0., 0.], [0., -2., 0.], [-4., 2., 1.]];
        for k in [1., 332.0637132991921] {
            let grid = EspGrid::new(&p, &x, k).unwrap();
            let source = [0.25, 0.5, 0.5, -0.25];
            let v = grid.potential(&source, None).unwrap();
            let q = grid
                .fit_charges(&v, &[1, 2, 2, 0], 1., None, 0., 1e-12)
                .unwrap();
            assert_eq!(q[1], q[2]);
            for (a, b) in q.into_iter().zip(source) {
                assert!((a - b).abs() < 1e-13);
            }
        }
    }

    #[test]
    fn non_finite_or_inconsistent_inputs_are_errors() {
        let p = [[1., 0., 0.]];
        let x = [[0.; 3]; 2];
        assert!(EspGrid::new(&[], &x, 1.).is_err());
        assert!(EspGrid::new(&p, &[], 1.).is_err());
        assert!(EspGrid::new(&p, &x, 0.).is_err());
        assert!(EspGrid::new(&p, &p, 1.).is_err());
        assert!(EspGrid::new(&p, &[[F::NAN; 3]], 1.).is_err());
        let grid = EspGrid::new(&p, &x, 1.).unwrap();
        assert!(grid.potential(&[0.], None).is_err());
        assert!(grid.potential(&[F::INFINITY, 0.], None).is_err());
        assert!(grid.potential(&[0., 0.], Some(&p)).is_err());
        for groups in [[0, usize::MAX], [1, 1]] {
            assert!(
                grid.fit_charges(&[1.], &groups, 0., None, 0., 1e-12)
                    .is_err()
            );
        }
        for bad in [F::NAN, F::INFINITY, -1.] {
            assert!(
                grid.fit_charges(&[1.], &[0, 1], 0., None, bad, 1e-12)
                    .is_err()
            );
            assert!(grid.fit_charges(&[1.], &[0, 1], 0., None, 0., bad).is_err());
        }
    }
}
