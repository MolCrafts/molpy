//! Partners across a drawing boundary — VESTA's boundary mode 2, "search
//! additional atoms if A1 is included in the boundary".
//!
//! A cluster cut from a crystal by a drawing boundary holds only the atoms
//! inside it, so a cation near the boundary loses the ligands across it and
//! its coordination polyhedron is cut. [`boundary_partners`] finds, for
//! every centre atom of the cluster, the lattice images of its partners
//! that the cluster lacks.

use std::collections::HashSet;

use ndarray::Array1;

use crate::core::{Cell, Element, Frame, MolRsError, SimBox, image_pairs};
use crate::op::{F, Fnx3View};

use super::PairWindow;
use super::frame::{coordinates, species_of};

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
        windows
            .iter()
            .position(|w| w.reaches(species[centre], species[partner], d))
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

/// `frame` with the [`boundary_partners`] of its atoms appended as atom
/// rows: copy `k` repeats every column of its source row, moved to its
/// position. Every other block, the metadata and the box are kept; a frame
/// without a box, or without any copy to add, comes back unchanged.
///
/// Species come from `atomic_number`, or the `element` symbols without it;
/// an atom of unknown species (atomic number 0, or a symbol that is no
/// element) takes no part. Positions are `x`/`y`/`z`, or `xu`/`yu`/`zu` without them, and the
/// copies' positions go into the same keys.
///
/// # Errors
///
/// [`MolRsError::Validation`] when the frame has no atoms, no coordinates
/// or neither an `atomic_number` nor an `element` column, a number is no
/// element, or as
/// [`boundary_partners`].
pub fn with_boundary_partners(frame: &Frame, windows: &[PairWindow]) -> Result<Frame, MolRsError> {
    let Some(simbox) = frame.simbox.as_ref() else {
        return Ok(frame.clone());
    };
    let atoms = frame
        .get("atoms")
        .ok_or_else(|| MolRsError::validation("the frame has no atoms block"))?;
    let (positions, names) = coordinates(atoms)?;
    let species = species_of(atoms, None)?;
    let kept: Vec<usize> = (0..species.len())
        .filter(|&i| species[i].is_some())
        .collect();
    let subset = positions.select(ndarray::Axis(0), &kept);
    let kept_species: Vec<Element> = kept.iter().filter_map(|&i| species[i]).collect();
    let partners = boundary_partners(simbox, subset.view(), &kept_species, windows)?;
    if partners.source.is_empty() {
        return Ok(frame.clone());
    }

    let n = positions.nrows();
    let rows: Vec<usize> = (0..n)
        .chain(partners.source.iter().map(|&k| kept[k]))
        .collect();
    let invalid = |e: crate::core::BlockError| MolRsError::validation(e.to_string());
    let mut grown = atoms.select_rows(&rows).map_err(invalid)?;
    for (axis, key) in names.iter().enumerate() {
        let column: Array1<F> = positions
            .column(axis)
            .iter()
            .copied()
            .chain(partners.position.iter().map(|p| p[axis]))
            .collect();
        grown
            .insert(*key, column.into_dyn(), None)
            .map_err(invalid)?;
    }
    let mut out = frame.clone();
    out.insert("atoms", grown);
    Ok(out)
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

    #[test]
    fn a_frame_gains_its_partner_copies_as_rows() {
        use crate::core::{Block, Frame, keys};
        use crate::op::Idx;
        use ndarray::Array1;

        // Ti, the O below it, and an unknown atom (0) that takes no part.
        let mut atoms = Block::new();
        for (key, values) in [
            ("x", vec![2.0, 2.0, 0.5]),
            ("y", vec![2.0, 2.0, 0.5]),
            ("z", vec![2.0, 0.1, 0.5]),
            ("charge", vec![2.0, -1.0, 0.0]),
        ] {
            atoms
                .insert(key, Array1::<F>::from_vec(values).into_dyn(), None)
                .unwrap();
        }
        let numbers: Array1<Idx> = Array1::from_vec(vec![22, 8, 0]);
        atoms
            .insert(keys::ATOMIC_NUMBER, numbers.into_dyn(), None)
            .unwrap();
        let mut frame = Frame::new();
        frame.insert("atoms", atoms);
        frame.insert("bonds", Block::new());
        let windows = [window(Element::Ti, Element::O)];
        // Without a box there is no lattice to copy through.
        let free = with_boundary_partners(&frame, &windows).unwrap();
        assert_eq!(free.get("atoms").unwrap().n_rows(), Some(3));

        frame.simbox = Some(cluster_box());
        let out = with_boundary_partners(&frame, &windows).unwrap();
        let atoms = out.get("atoms").unwrap();
        let column = |key: &str| atoms.get(key).unwrap().to_numbers().unwrap();
        // The O's copy is row 3: its columns are the O's, moved one cell up.
        assert_eq!(column("z"), [2.0, 0.1, 0.5, 4.1]);
        assert_eq!(column("x"), [2.0, 2.0, 0.5, 2.0]);
        assert_eq!(column("charge"), [2.0, -1.0, 0.0, -1.0]);
        assert_eq!(column(keys::ATOMIC_NUMBER), [22.0, 8.0, 0.0, 8.0]);
        assert!(out.get("bonds").is_some());
        assert!(out.simbox.is_some());
    }
}
