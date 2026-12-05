//! Partners across a drawing boundary — VESTA's boundary mode 2, "search
//! additional atoms if A1 is included in the boundary".
//!
//! A cluster cut from a crystal by a drawing boundary holds only the atoms
//! inside it, so a cation near the boundary loses the ligands across it and
//! its coordination polyhedron is cut. [`boundary_partners`] finds, for
//! every centre atom of the cluster, the lattice images of its partners
//! that the cluster lacks.

use std::collections::HashSet;

use crate::core::{Cell, Element, MolRsError, SimBox, image_pairs};
use crate::op::{F, Fnx3View};

use super::PairWindow;

/// Two positions closer than this (Å) are one site.
const SAME_SITE: F = 1e-3;

/// A candidate copy's order: centre, window, partner, image.
type CopyKey = (usize, usize, usize, [i32; 3]);

/// Partner copies a cluster lacks: copy `k` is atom row `source[k]` moved
/// to `position[k]` by a lattice vector.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct BoundaryPartners {
    /// The atom each copy is an image of.
    pub source: Vec<usize>,
    /// Where each copy sits (Å).
    pub position: Vec<[F; 3]>,
}

/// The images of partner atoms that the cluster `positions` lacks, for every
/// centre atom in it.
///
/// Window `w` is directed: an atom of species `w.a` (the centre, VESTA's A1)
/// gains each lattice image of an atom of species `w.b` (A2) at a distance
/// in `[w.min, w.max]` from it. Images are taken in `simbox`'s cell on every
/// axis, whatever its periodicity — the cluster is finite, its lattice is
/// not. A copy is left out when an atom of the cluster, or a copy already
/// listed, sits within 10⁻³ Å of it. Copies are ordered by centre, window,
/// partner and image, so the result does not depend on the search's order.
///
/// # Errors
///
/// [`MolRsError::Validation`] when `species` has the wrong length or the
/// cell cannot be searched (a window longer than the search allows).
pub fn boundary_partners(
    simbox: &SimBox,
    positions: Fnx3View<'_>,
    species: &[Element],
    windows: &[PairWindow],
) -> Result<BoundaryPartners, MolRsError> {
    let n = positions.nrows();
    if species.len() != n {
        return Err(MolRsError::validation(format!(
            "{} species for {n} atoms",
            species.len()
        )));
    }
    let cutoff = windows.iter().map(|w| w.max).fold(0.0, F::max);
    if n == 0 || cutoff <= 0.0 {
        return Ok(BoundaryPartners::default());
    }
    let lattice = SimBox::new(Cell::Matrix(simbox.matrix()), simbox.origin(), [true; 3])
        .map_err(|e| MolRsError::validation(e.to_string()))?;
    let pairs = image_pairs(&lattice, positions, cutoff)
        .map_err(|e| MolRsError::validation(e.to_string()))?;

    let row = |i: usize| -> [F; 3] { std::array::from_fn(|k| positions[[i, k]]) };
    let window_of = |centre: usize, partner: usize, d: F| {
        windows.iter().position(|w| {
            w.a == species[centre] && w.b == species[partner] && d >= w.min && d <= w.max
        })
    };
    let mut found: Vec<(CopyKey, [F; 3])> = Vec::new();
    for p in pairs
        .iter()
        .filter(|p| p.image != [0; 3] && p.distance >= SAME_SITE)
    {
        let (ri, rj) = (row(p.i), row(p.j));
        let toward_j: [F; 3] = std::array::from_fn(|k| ri[k] + p.disp[k]);
        let toward_i: [F; 3] = std::array::from_fn(|k| rj[k] - p.disp[k]);
        if let Some(w) = window_of(p.i, p.j, p.distance) {
            found.push(((p.i, w, p.j, p.image), toward_j));
        }
        if let Some(w) = window_of(p.j, p.i, p.distance) {
            found.push(((p.j, w, p.i, p.image.map(|s| -s)), toward_i));
        }
    }
    found.sort_by_key(|a| a.0);

    let mut sites = Sites::default();
    for i in 0..n {
        sites.add(row(i));
    }
    let mut partners = BoundaryPartners::default();
    for ((_, _, partner, _), position) in found {
        if sites.add(position) {
            partners.source.push(partner);
            partners.position.push(position);
        }
    }
    Ok(partners)
}

/// Positions holding an atom, hashed on a [`SAME_SITE`] grid.
#[derive(Default)]
struct Sites(HashSet<[i64; 3]>);

impl Sites {
    /// Record `p`; false when a site within [`SAME_SITE`] is already held.
    fn add(&mut self, p: [F; 3]) -> bool {
        let cell = p.map(|v| (v / SAME_SITE).round() as i64);
        // A site within SAME_SITE may round into a neighbouring grid cell.
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if self.0.contains(&[cell[0] + dx, cell[1] + dy, cell[2] + dz]) {
                        return false;
                    }
                }
            }
        }
        self.0.insert(cell);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    /// A 4 Å cubic cell, free on every axis (a drawing-boundary cluster).
    fn cluster_box() -> SimBox {
        SimBox::new(Cell::Lengths([4.0; 3]), [0.0; 3], [false; 3]).unwrap()
    }

    fn window(a: Element, b: Element) -> PairWindow {
        PairWindow {
            a,
            b,
            min: 0.0,
            max: 2.2,
        }
    }

    fn rounded(partners: &BoundaryPartners) -> Vec<(usize, [i64; 3])> {
        partners
            .source
            .iter()
            .zip(&partners.position)
            .map(|(&s, p)| (s, p.map(|v| (v * 100.0).round() as i64)))
            .collect()
    }

    #[test]
    fn a_centre_gains_the_partner_image_across_the_boundary() {
        // Ti mid-cell; O 1.9 Å below it, and its image one cell up 2.1 Å
        // above — outside the cluster.
        let positions = array![[2.0, 2.0, 2.0], [2.0, 2.0, 0.1]];
        let species = [Element::Ti, Element::O];
        let partners = boundary_partners(
            &cluster_box(),
            positions.view(),
            &species,
            &[window(Element::Ti, Element::O)],
        )
        .unwrap();
        assert_eq!(rounded(&partners), [(1, [200, 200, 410])]);
    }

    #[test]
    fn a_window_is_directed_from_centre_to_partner() {
        // With O as the centre, the O gains the Ti image 2.1 Å below it.
        let positions = array![[2.0, 2.0, 2.0], [2.0, 2.0, 0.1]];
        let species = [Element::Ti, Element::O];
        let partners = boundary_partners(
            &cluster_box(),
            positions.view(),
            &species,
            &[window(Element::O, Element::Ti)],
        )
        .unwrap();
        assert_eq!(rounded(&partners), [(0, [200, 200, -200])]);
    }

    #[test]
    fn a_partner_the_cluster_already_holds_is_not_copied() {
        let positions = array![[2.0, 2.0, 2.0], [2.0, 2.0, 0.1], [2.0, 2.0, 4.1]];
        let species = [Element::Ti, Element::O, Element::O];
        let partners = boundary_partners(
            &cluster_box(),
            positions.view(),
            &species,
            &[window(Element::Ti, Element::O)],
        )
        .unwrap();
        assert!(partners.source.is_empty());
    }

    #[test]
    fn species_must_match_the_atoms() {
        let positions = array![[0.0, 0.0, 0.0]];
        assert!(
            boundary_partners(&cluster_box(), positions.view(), &[], &[])
                .unwrap_err()
                .to_string()
                .contains("0 species for 1 atoms")
        );
    }
}
