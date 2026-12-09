//! Ghost atoms: the periodic copies of a point set that lie within a reach of
//! the cell faces, each with its owner and integer shift.
//!
//! Periodicity is the [`SimBox`](crate::core::SimBox)'s: the neighbour search
//! ([`NeighborList`](crate::core::NeighborList)) holds `N` points and the
//! lattice re-enters only through the box's minimum-image displacement. A
//! ghost set is for the analyses that need the copies themselves — a radical
//! Voronoi tessellation of a periodic cell is one — and is built once by
//! [`GhostSet::borders`]. A crystal viewer's boundary atoms — a cell's
//! atoms with their copies on its faces, edges and corners — are
//! [`cell_with_boundary`]; a supercell, the cell repeated along its lattice
//! vectors with bonds across the boundary joined between copies, is
//! [`replicate_cell`].

mod boundary;
mod ghosts;
mod image_pairs;
mod images;
mod replicate;

pub use boundary::cell_with_boundary;
pub use ghosts::GhostSet;
pub use image_pairs::{ImagePair, image_pairs, needs_images};
pub use images::{GhostError, ImageRange};
pub use replicate::replicate_cell;

use ndarray::Array2;

use crate::core::frame::local_reference_targets;
use crate::core::{Block, Frame, SimBox};
use crate::op::{F, Idx};

/// The periodic cell a frame holds: its defined cell, its `atoms` block and
/// their positions — what every operation on a cell's content
/// ([`cell_with_boundary`], [`replicate_cell`],
/// [`SpaceGroup::expand_frame`](crate::core::SpaceGroup::expand_frame))
/// starts from.
///
/// # Errors
///
/// A frame without a defined cell, without an `atoms` block, or whose atoms
/// have no float `x` / `y` / `z`.
pub(crate) fn cell_atoms(frame: &Frame) -> Result<(&SimBox, &Block, Array2<F>), String> {
    let simbox = frame
        .simbox
        .as_ref()
        .filter(|b| b.is_cell_defined())
        .ok_or("the frame has no cell")?;
    let atoms = frame.get("atoms").ok_or("the frame has no 'atoms' block")?;
    let xyz = atoms.coords().map_err(|e| e.to_string())?;
    Ok((simbox, atoms, xyz))
}

/// The columns of block `name` that index `atoms` rows (a bond's `atomi`,
/// `atomj`), its anchor first.
pub(crate) fn atom_columns(name: &str, block: &Block) -> Vec<String> {
    local_reference_targets(name, block)
        .into_iter()
        .filter(|(_, target)| target == "atoms")
        .map(|(column, _)| column)
        .collect()
}

/// The atom rows column `column` of block `name` indexes.
///
/// # Errors
///
/// A column that is no UInt column.
pub(crate) fn atom_rows(name: &str, block: &Block, column: &str) -> Result<Vec<usize>, String> {
    let values = block
        .get(column)
        .and_then(|c| c.get::<Idx>())
        .ok_or_else(|| format!("'{name}.{column}' is no UInt column"))?;
    Ok(values.iter().map(|&v| v as usize).collect())
}

/// Per row, the lattice vector (in cells) the minimum image removes from
/// `x[end] − x[anchor]`: zero when the stored pair is already the nearest
/// image, non-zero for a pair joined across the cell boundary.
pub(crate) fn lattice_shifts(
    simbox: &SimBox,
    x: &Array2<F>,
    anchors: &[usize],
    ends: &[usize],
) -> Vec<[i64; 3]> {
    let from = x.select(ndarray::Axis(0), anchors);
    let to = x.select(ndarray::Axis(0), ends);
    let raw = simbox.delta(from.view(), to.view(), false);
    let nearest = simbox.delta(from.view(), to.view(), true);
    // `to_frac` measures from the origin; a displacement is measured from 0.
    let origin = ndarray::Array1::from(simbox.origin().to_vec());
    let lattice = &(&raw - &nearest) + &origin;
    simbox
        .to_frac(lattice.view())
        .rows()
        .into_iter()
        .map(|f| std::array::from_fn(|k| f[k].round() as i64))
        .collect()
}
