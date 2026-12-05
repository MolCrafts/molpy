//! The three solvent-family envelopes as scalar fields over one toolkit.
//!
//! | Mode                  | Field                                    | Isovalue |
//! |-----------------------|------------------------------------------|----------|
//! | [`SolventMode::Vdw`]  | `maxᵢ (rᵢ − |p − xᵢ|)`                   | 0        |
//! | [`SolventMode::Sas`]  | the same with `rᵢ → rᵢ + r_probe`        | 0        |
//! | [`SolventMode::Ses`]  | `dist(p, P) − r_probe`, `P = {f_sas ≤ 0}` | 0        |
//!
//! SES is the Connolly (solvent-excluded) surface: probe centres may sit
//! only in `P`, so the excluded solid is everything further than one probe
//! radius from `P`. Crevices too narrow for the probe are therefore filled —
//! the whole difference between SES and SAS — at the cost of one
//! [`distance_transform`](super::distance_transform) on top of the SAS field.
//!
//! Every field is positive inside, so marching cubes meshes it at
//! [`SolventField::isovalue`] (0). Without a cell the field lives on the
//! atoms' bounding box ([`VoxelGrid::around`]); on a periodic orthorhombic
//! cell it lives on the cell ([`VoxelGrid::on_cell`]), the surface of a bulk
//! material continues through the faces, and SES measures to the nearest
//! periodic image of the accessible region.
//!
//! # Example
//!
//! ```
//! use molrs::core::Element;
//! use molrs::surface::{RadiusSet, SolventMode, SolventSurface};
//! use ndarray::array;
//!
//! let positions = array![[0.0, 0.0, 0.0], [1.2, 0.0, 0.0]];
//! let surface = SolventSurface {
//!     mode: SolventMode::Ses,
//!     spacing: 0.5,
//!     probe_radius: 1.4,
//!     radius_scale: 1.0,
//!     radius_set: RadiusSet::Tkatchenko,
//! };
//! // `None` marks a species the caller could not identify: that atom takes
//! // the fallback radius.
//! let species = [Some(Element::C), Some(Element::O)];
//! let field = surface.compute(positions.view(), Some(&species), None)?;
//! assert_eq!(field.values.len(), field.grid.voxel_count());
//! assert_eq!(field.isovalue, 0.0);
//! # Ok::<(), molrs::core::MolRsError>(())
//! ```

use super::VoxelGrid;
use super::ball_field::ball_field;
use super::distance_transform::distance_transform;
use super::radii::{FALLBACK_RADIUS, RadiusSet};
use crate::core::{Element, MolRsError, SimBox};
use crate::op::{F, Fnx3View};

/// Voxels of headroom past the largest kernel reach.
const PAD_VOXELS: F = 3.0;

/// Relative size below which an off-diagonal cell entry counts as zero.
const ORTHO_TOLERANCE: F = 1e-9;

/// Which envelope a [`SolventSurface`] builds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SolventMode {
    /// The van der Waals envelope: the union of the atomic spheres.
    Vdw,
    /// The solvent-accessible surface: spheres grown by the probe radius,
    /// the surface a probe centre traces.
    Sas,
    /// The solvent-excluded (Connolly) surface: what a rolling probe cannot
    /// reach, crevices narrower than the probe filled.
    Ses,
}

/// Parameters of a solvent-family surface; [`compute`](Self::compute) turns
/// positions into its field.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SolventSurface {
    /// Which envelope.
    pub mode: SolventMode,
    /// Target voxel spacing (Å); raised when the grid would pass
    /// [`MAX_VOXELS`](super::MAX_VOXELS).
    pub spacing: F,
    /// Solvent probe radius (Å); ignored by [`SolventMode::Vdw`]. A probe no
    /// wider than the spacing — zero included — cannot be resolved, and SAS
    /// or SES then builds the vdW envelope instead (see
    /// [`SolventField::mode`]).
    pub probe_radius: F,
    /// Multiplier on the tabulated radii (1 = unscaled).
    pub radius_scale: F,
    /// The radius table.
    pub radius_set: RadiusSet,
}

/// A solvent surface's scalar field, ready for marching cubes.
#[derive(Debug, Clone, PartialEq)]
pub struct SolventField {
    /// The grid the field lives on; periodic when built on a cell.
    pub grid: VoxelGrid,
    /// Field value per voxel, positive inside, indexed by
    /// [`VoxelGrid::index`].
    pub values: Vec<F>,
    /// The level to mesh at: always 0, the envelopes being defined by their
    /// radii rather than by a threshold.
    pub isovalue: F,
    /// The envelope actually built: the requested one, or
    /// [`SolventMode::Vdw`] when the probe was too small to resolve.
    pub mode: SolventMode,
    /// For SES, the solvent-accessible field (positive inside `r + probe`),
    /// whose `≤ 0` region is where a probe *centre* can sit — the region
    /// pore connectivity is decided on, since a probe passes where its
    /// centre can. `None` for the other modes.
    pub centres: Option<Vec<F>>,
    /// Whether any atom took [`FALLBACK_RADIUS`]: no species were given at
    /// all, or an atom's species was unknown (`None`).
    pub used_fallback_radius: bool,
    /// Species the radius table lacks, sized from
    /// [`RadiusSet::Tkatchenko`] instead, each once in order of appearance.
    pub missing_radii: Vec<Element>,
}

impl SolventSurface {
    /// The field of atoms at `positions` with optional `species`, on `cell`
    /// when given — which must be periodic on every axis and orthorhombic —
    /// or else on the atoms' padded bounding box.
    ///
    /// `species` holds one entry per atom; a `None` entry is an atom of
    /// unknown species, which takes [`FALLBACK_RADIUS`] (times
    /// `radius_scale`), as does every atom when `species` itself is `None`.
    /// Either way [`SolventField::used_fallback_radius`] is set.
    ///
    /// # Errors
    ///
    /// [`MolRsError::Validation`] when `species` does not hold one entry per
    /// position, a position is not finite, `spacing` or `radius_scale` is
    /// not positive and finite, SAS or SES gets a probe radius that is not
    /// positive and finite, or `cell` is not periodic on every axis, is
    /// triclinic, or has a non-positive edge.
    pub fn compute(
        &self,
        positions: Fnx3View<'_>,
        species: Option<&[Option<Element>]>,
        cell: Option<&SimBox>,
    ) -> Result<SolventField, MolRsError> {
        self.validate(positions, species)?;
        let spacing = self.spacing.max(1e-3);
        let probe = if self.mode == SolventMode::Vdw {
            0.0
        } else {
            self.probe_radius
        };
        // A probe the grid cannot resolve is no probe: SES would put its
        // whole exterior on the isosurface, so draw the vdW envelope.
        let mode = if probe <= spacing {
            SolventMode::Vdw
        } else {
            self.mode
        };

        let mut missing_radii = Vec::new();
        let mut used_fallback_radius = species.is_none();
        let radii: Vec<F> = match species {
            Some(species) => species
                .iter()
                .map(|&e| match e {
                    Some(e) => {
                        if self.radius_set.tabulated(e).is_none() && !missing_radii.contains(&e) {
                            missing_radii.push(e);
                        }
                        self.radius_set.radius(e) * self.radius_scale
                    }
                    None => {
                        used_fallback_radius = true;
                        FALLBACK_RADIUS * self.radius_scale
                    }
                })
                .collect(),
            None => vec![FALLBACK_RADIUS * self.radius_scale; positions.nrows()],
        };
        let max_radius = radii.iter().copied().fold(0.0, F::max);

        let grid = match cell {
            Some(cell) => {
                let (origin, lengths) = ortho_cell(cell)?;
                VoxelGrid::on_cell(origin, lengths, spacing)?
            }
            None => VoxelGrid::around(
                positions,
                padding(mode, max_radius, probe, spacing),
                spacing,
            ),
        };

        let (values, centres) = match mode {
            SolventMode::Ses => {
                let (values, centres) = excluded_field(&grid, positions, &radii, probe)?;
                (values, Some(centres))
            }
            SolventMode::Sas => (ball_field(&grid, positions, &offset(&radii, probe)), None),
            SolventMode::Vdw => (ball_field(&grid, positions, &radii), None),
        };
        Ok(SolventField {
            grid,
            values,
            isovalue: 0.0,
            mode,
            centres,
            used_fallback_radius,
            missing_radii,
        })
    }

    fn validate(
        &self,
        positions: Fnx3View<'_>,
        species: Option<&[Option<Element>]>,
    ) -> Result<(), MolRsError> {
        if let Some(species) = species
            && species.len() != positions.nrows()
        {
            return Err(MolRsError::validation(format!(
                "solvent surface: {} species for {} positions",
                species.len(),
                positions.nrows()
            )));
        }
        if !positions.iter().all(|x| x.is_finite()) {
            return Err(MolRsError::validation(
                "solvent surface: positions must be finite",
            ));
        }
        let positive = |x: F| x.is_finite() && x > 0.0;
        if !positive(self.spacing) {
            return Err(MolRsError::validation(format!(
                "solvent surface: spacing must be positive, got {}",
                self.spacing
            )));
        }
        if !positive(self.radius_scale) {
            return Err(MolRsError::validation(format!(
                "solvent surface: radius scale must be positive, got {}",
                self.radius_scale
            )));
        }
        let probe = self.probe_radius;
        if self.mode != SolventMode::Vdw && !(probe.is_finite() && probe >= 0.0) {
            return Err(MolRsError::validation(format!(
                "solvent surface: probe radius must be a non-negative length, got {}",
                self.probe_radius
            )));
        }
        Ok(())
    }
}

/// Origin and edge lengths of a cell periodic on every axis whose matrix is
/// diagonal; anything else is refused, not approximated, since the ball
/// kernel and the distance transform both assume axis-aligned voxels.
fn ortho_cell(cell: &SimBox) -> Result<([F; 3], [F; 3]), MolRsError> {
    if !cell.pbc().iter().all(|&p| p) {
        return Err(MolRsError::validation(
            "solvent surface: the cell is not periodic on every axis",
        ));
    }
    let h = cell.matrix();
    let scale = h[0][0].abs().max(h[1][1].abs()).max(h[2][2].abs());
    let tilted = (0..3)
        .flat_map(|r| (0..3).map(move |c| (r, c)))
        .any(|(r, c)| r != c && h[r][c].abs() > ORTHO_TOLERANCE * scale);
    if tilted {
        return Err(MolRsError::validation(
            "solvent surface: the cell is triclinic",
        ));
    }
    Ok((cell.origin(), [h[0][0], h[1][1], h[2][2]]))
}

/// Padding that puts the grid border outside every kernel and, for SES,
/// leaves one probe radius of exterior so the border is genuinely in `P`.
fn padding(mode: SolventMode, max_radius: F, probe: F, spacing: F) -> F {
    let solvent = if mode == SolventMode::Vdw { 0.0 } else { probe };
    let exterior = if mode == SolventMode::Ses { probe } else { 0.0 };
    max_radius + solvent + exterior + PAD_VOXELS * spacing
}

fn offset(radii: &[F], by: F) -> Vec<F> {
    radii.iter().map(|r| r + by).collect()
}

/// `dist(p, P) − r_probe`, `P` the probe-centre-accessible region, and the
/// accessible field `P` was read from.
fn excluded_field(
    grid: &VoxelGrid,
    positions: Fnx3View<'_>,
    radii: &[F],
    probe: F,
) -> Result<(Vec<F>, Vec<F>), MolRsError> {
    let accessible = ball_field(grid, positions, &offset(radii, probe));
    // A probe centre may sit wherever it overlaps no atom.
    let seeds: Vec<bool> = accessible.iter().map(|&v| v <= 0.0).collect();
    let distances = distance_transform(grid.shape(), grid.steps(), &seeds, grid.periodic())?;
    // The transform measures to seed voxel centres, but the true boundary
    // of `P` lies inside the first seed voxel, half a spacing nearer on
    // average; uncorrected, every SES comes out half a voxel too fat.
    let [hx, hy, hz] = grid.steps();
    let bias = 0.5 * (hx + hy + hz) / 3.0;
    let values = distances.iter().map(|d| d - bias - probe).collect();
    Ok((values, accessible))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::Cell;
    use ndarray::{Array2, array};

    fn surface(mode: SolventMode, spacing: F, probe_radius: F) -> SolventSurface {
        SolventSurface {
            mode,
            spacing,
            probe_radius,
            radius_scale: 1.0,
            radius_set: RadiusSet::Tkatchenko,
        }
    }

    fn dist(a: [F; 3], b: [F; 3]) -> F {
        (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<F>().sqrt()
    }

    /// Every voxel of `field` within `r + margin` of `centre` holds
    /// `r − |p − centre|`; the rest hold the floor `−margin`.
    fn assert_lone_ball(field: &SolventField, centre: [F; 3], r: F) {
        let margin = 2.0 * field.grid.spacing();
        let [nx, ny, nz] = field.grid.shape();
        for i in 0..nx {
            for j in 0..ny {
                for k in 0..nz {
                    let d = dist(field.grid.position(i, j, k), centre);
                    let v = field.values[field.grid.index(i, j, k)];
                    let expected = if d <= r + margin { r - d } else { -margin };
                    assert!(
                        (v - expected).abs() < 1e-9,
                        "({i},{j},{k}): {v} vs {expected}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_lone_atom_vdw_field_crosses_zero_at_its_radius() {
        // No species: radius 1.7 Å. Pad 1.7 + 3·0.5 = 3.2 Å, so the box is
        // 6.4 Å wide: ⌈6.4 / 0.5⌉ + 1 = 14 voxels from −3.2 Å.
        let positions = array![[0.0, 0.0, 0.0]];
        let field = surface(SolventMode::Vdw, 0.5, 1.4)
            .compute(positions.view(), None, None)
            .unwrap();
        assert_eq!(field.grid.shape(), [14; 3]);
        assert!((field.grid.origin()[0] + 3.2).abs() < 1e-12);
        assert!(field.used_fallback_radius && field.centres.is_none());
        assert_eq!((field.mode, field.isovalue), (SolventMode::Vdw, 0.0));
        assert_lone_ball(&field, [0.0; 3], 1.7);
        // Voxel (9, 6, 6) sits at (1.3, −0.2, −0.2), 1.33 Å out: inside.
        // Voxel (10, 6, 6) at (1.8, −0.2, −0.2), 1.82 Å out: outside.
        assert!(field.values[field.grid.index(9, 6, 6)] > 0.0);
        assert!(field.values[field.grid.index(10, 6, 6)] < 0.0);
    }

    #[test]
    fn the_sas_radius_is_the_vdw_radius_plus_the_probe() {
        // Oxygen, Bondi 1.52 Å, probe 1.4: a single ball of 2.92 Å.
        let positions = array![[1.0, 2.0, 3.0]];
        let field = SolventSurface {
            radius_set: RadiusSet::Bondi,
            ..surface(SolventMode::Sas, 0.5, 1.4)
        }
        .compute(positions.view(), Some(&[Some(Element::O)]), None)
        .unwrap();
        assert_eq!(field.mode, SolventMode::Sas);
        assert!(!field.used_fallback_radius && field.missing_radii.is_empty());
        assert_lone_ball(&field, [1.0, 2.0, 3.0], 1.52 + 1.4);
    }

    #[test]
    fn the_radius_scale_multiplies_the_table() {
        // Carbon, Tkatchenko 1.91 Å, halved: 0.955 Å.
        let positions = array![[0.0, 0.0, 0.0]];
        let field = SolventSurface {
            radius_scale: 0.5,
            ..surface(SolventMode::Vdw, 0.25, 0.0)
        }
        .compute(positions.view(), Some(&[Some(Element::C)]), None)
        .unwrap();
        assert_lone_ball(&field, [0.0; 3], 0.955);
    }

    #[test]
    fn a_missing_bondi_radius_is_reported_once_and_taken_from_tkatchenko() {
        // Two Fe (no Bondi entry; Tkatchenko 2.436 Å) far apart, one C.
        let positions = array![[0.0, 0.0, 0.0], [20.0, 0.0, 0.0], [10.0, 0.0, 0.0]];
        let species = [Some(Element::Fe), Some(Element::Fe), Some(Element::C)];
        let field = SolventSurface {
            radius_set: RadiusSet::Bondi,
            ..surface(SolventMode::Vdw, 0.5, 1.4)
        }
        .compute(positions.view(), Some(&species), None)
        .unwrap();
        assert_eq!(field.missing_radii, [Element::Fe]);
        // The box starts 2.436 + 1.5 Å below the first Fe, so voxel 0 is
        // 3.936 Å out along x and the Fe centre lies between voxels 7 and 8.
        assert!((field.grid.origin()[0] + 3.936).abs() < 1e-12);
    }

    #[test]
    fn an_unknown_species_takes_the_scaled_fallback_beside_a_known_one() {
        // C (Tkatchenko 1.91 Å) at the origin and an unknown atom (fallback
        // 1.7 Å) 10 Å along x, radii halved: 0.955 and 0.85 Å. Pad
        // 0.955 + 3·0.5 = 2.455 Å, so voxel 5 sits at 0.045 Å on every axis
        // and voxel 25 at x = 10.045: each nearest voxel is 0.045·√3 Å from
        // its atom and far outside the other.
        let positions = array![[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]];
        let field = SolventSurface {
            radius_scale: 0.5,
            ..surface(SolventMode::Vdw, 0.5, 1.4)
        }
        .compute(positions.view(), Some(&[Some(Element::C), None]), None)
        .unwrap();
        assert!(field.used_fallback_radius && field.missing_radii.is_empty());
        assert!((field.grid.origin()[0] + 2.455).abs() < 1e-12);
        let off = 0.045 * 3.0_f64.sqrt();
        let carbon = field.values[field.grid.index(5, 5, 5)];
        let unknown = field.values[field.grid.index(25, 5, 5)];
        assert!((carbon - (0.955 - off)).abs() < 1e-12, "{carbon}");
        assert!((unknown - (0.85 - off)).abs() < 1e-12, "{unknown}");
    }

    #[test]
    fn a_probe_no_wider_than_a_voxel_falls_back_to_vdw() {
        let positions = array![[0.0, 0.0, 0.0]];
        let field = surface(SolventMode::Ses, 0.5, 0.5)
            .compute(positions.view(), None, None)
            .unwrap();
        assert_eq!(field.mode, SolventMode::Vdw);
        assert!(field.centres.is_none());
        assert_lone_ball(&field, [0.0; 3], 1.7);
        // No probe at all is the same envelope.
        let none = surface(SolventMode::Sas, 0.5, 0.0)
            .compute(positions.view(), None, None)
            .unwrap();
        assert_eq!(none.mode, SolventMode::Vdw);
        assert_lone_ball(&none, [0.0; 3], 1.7);
    }

    #[test]
    fn ses_fills_the_crevice_between_two_close_atoms() {
        // Two 1.7 Å atoms at x = ±2 with a 1.4 Å probe. Their midpoint is
        // 2 Å from each, outside the vdW union (1.7 − 2 = −0.3). A probe
        // centre must keep 3.1 Å from both, so on the mid-plane it sits at
        // least √(3.1² − 2²) = 2.369 Å from the axis: the midpoint is
        // 2.369 − 1.4 ≈ 0.97 Å deep inside the excluded volume.
        //
        // Pad 1.7 + 2·1.4 + 3·0.25 = 5.25 Å, so x starts at −7.25 and y at
        // −5.25: voxel (29, 21, 21) is the midpoint, (29, 39, 21) is
        // (0, 4.5, 0), 4.92 Å from each atom and so a probe-centre voxel.
        let positions = array![[-2.0, 0.0, 0.0], [2.0, 0.0, 0.0]];
        let ses = surface(SolventMode::Ses, 0.25, 1.4)
            .compute(positions.view(), None, None)
            .unwrap();
        let mid = ses.grid.index(29, 21, 21);
        assert_eq!(ses.grid.position(29, 21, 21), [0.0; 3]);
        // The nearest probe-centre voxel: on the mid-plane (one voxel off it
        // costs 1.75² + ρ² ≥ 3.1², ρ² ≥ 6.55) at the least ρ² = (a² + b²)/16
        // ≥ 5.61, i.e. a² + b² = 90 (a = 9, b = 3: y = 2.25, z = 0.75).
        // Less the half-voxel bias 0.125 and the probe.
        let depth = ses.values[mid];
        assert!(
            (depth - (5.625_f64.sqrt() - 0.125 - 1.4)).abs() < 1e-12,
            "{depth}"
        );
        // At a probe-centre voxel the field is −(bias + probe).
        let out = ses.grid.index(29, 39, 21);
        assert_eq!(ses.grid.position(29, 39, 21), [0.0, 4.5, 0.0]);
        assert_eq!(ses.values[out], 0.0 - 0.125 - 1.4);
        // The centres field is the SAS field: 3.1 − 2 at the midpoint.
        let centres = ses.centres.as_ref().unwrap();
        assert!((centres[mid] - 1.1).abs() < 1e-12);
        assert!(centres[mid] - 1.4 < 0.0);
    }

    #[test]
    fn ses_matches_vdw_where_the_probe_touches_one_atom() {
        // Out along +x the probe rolls on the right atom alone, so the SES
        // crosses zero at its vdW radius, x = 3.7: voxel x = 3.5 is inside,
        // x = 4.0 outside (to within the half-voxel discretisation).
        let positions = array![[-2.0, 0.0, 0.0], [2.0, 0.0, 0.0]];
        let ses = surface(SolventMode::Ses, 0.25, 1.4)
            .compute(positions.view(), None, None)
            .unwrap();
        // x = −7.25 + 0.25·i: 3.5 is i = 43, 4.0 is i = 45.
        assert!(ses.values[ses.grid.index(43, 21, 21)] > 0.0);
        assert!(ses.values[ses.grid.index(45, 21, 21)] < 0.0);
    }

    #[test]
    fn a_periodic_cell_folds_an_atom_across_the_faces() {
        // A 10 Å cube at 0.5 Å: 20 voxels per axis. An atom on the x = 0
        // face reaches voxel 19 (x = 9.5) through its image at x = 10:
        // 1.7 − 0.5 = 1.2, the same as voxel 1 on its own side.
        let cube = SimBox::new(Cell::Lengths([10.0; 3]), [0.0; 3], [true; 3]).unwrap();
        let positions = array![[0.0, 5.0, 5.0]];
        let field = surface(SolventMode::Vdw, 0.5, 1.4)
            .compute(positions.view(), None, Some(&cube))
            .unwrap();
        assert!(field.grid.periodic());
        assert_eq!(field.grid.shape(), [20; 3]);
        assert!((field.values[field.grid.index(19, 10, 10)] - 1.2).abs() < 1e-12);
        assert!((field.values[field.grid.index(1, 10, 10)] - 1.2).abs() < 1e-12);
        // Voxel 10 is 5 Å from both the atom and its image: the floor.
        assert_eq!(field.values[field.grid.index(10, 10, 10)], -1.0);
    }

    #[test]
    fn periodic_ses_measures_to_the_accessible_image() {
        // A 10 Å cube at 0.5 Å, one 1.7 Å atom at the centre, probe 1.4.
        // Probe centres lie past 3.1 Å; voxel (10, 10, 0) is 5 Å from the
        // atom on the z = 0 face — accessible, field −(0.25 + 1.4).
        let cube = SimBox::new(Cell::Lengths([10.0; 3]), [0.0; 3], [true; 3]).unwrap();
        let positions = array![[5.0, 5.0, 5.0]];
        let field = surface(SolventMode::Ses, 0.5, 1.4)
            .compute(positions.view(), None, Some(&cube))
            .unwrap();
        assert_eq!(field.values[field.grid.index(10, 10, 0)], 0.0 - 0.25 - 1.4);
        // The atom centre is 3.1 Å from the nearest probe centre: inside.
        assert!(field.values[field.grid.index(10, 10, 10)] > 1.0);
    }

    #[test]
    fn bad_input_is_refused() {
        let positions = array![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
        let vdw = surface(SolventMode::Vdw, 0.5, 1.4);
        let run =
            |s: SolventSurface, species: Option<&[Option<Element>]>, cell: Option<&SimBox>| {
                s.compute(positions.view(), species, cell)
            };
        assert!(run(vdw, Some(&[Some(Element::C)]), None).is_err());
        assert!(run(surface(SolventMode::Vdw, 0.0, 1.4), None, None).is_err());
        assert!(run(surface(SolventMode::Vdw, F::NAN, 1.4), None, None).is_err());
        assert!(
            run(
                SolventSurface {
                    radius_scale: -1.0,
                    ..vdw
                },
                None,
                None
            )
            .is_err()
        );
        assert!(run(surface(SolventMode::Ses, 0.5, -1.4), None, None).is_err());
        assert!(run(surface(SolventMode::Sas, 0.5, F::NAN), None, None).is_err());
        // vdW ignores the probe.
        assert!(run(surface(SolventMode::Vdw, 0.5, 0.0), None, None).is_ok());

        let mut bad = positions.clone();
        bad[[1, 2]] = F::INFINITY;
        assert!(vdw.compute(bad.view(), None, None).is_err());

        let tilted = SimBox::new(
            Cell::LengthsTilts {
                lengths: [10.0; 3],
                tilts: [2.0, 0.0, 0.0],
            },
            [0.0; 3],
            [true; 3],
        )
        .unwrap();
        let slab = SimBox::new(Cell::Lengths([10.0; 3]), [0.0; 3], [true, true, false]).unwrap();
        assert!(run(vdw, None, Some(&tilted)).is_err());
        assert!(run(vdw, None, Some(&slab)).is_err());
        let none: Array2<F> = Array2::zeros((0, 3));
        assert!(vdw.compute(none.view(), Some(&[]), None).is_ok());
    }
}
