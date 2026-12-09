//! A trajectory frame's per-frame columns laid over a topology by `id`.

use super::Alignment;
use crate::core::keys::{COORDS, FORCES, IMAGES, VELOCITIES};
use crate::core::{Block, MolRsError};

/// The atom columns a trajectory frame carries anew each step: the wrapped
/// coordinates, the unwrapped `xu` / `yu` / `zu`, velocities, forces and the
/// image flags (a wrapped coordinate's flags change whenever it does).
///
/// [`with_trajectory`] takes these from the trajectory and every other column
/// from the topology.
pub const PER_FRAME_KEYS: [&str; 15] = [
    COORDS[0],
    COORDS[1],
    COORDS[2],
    "xu",
    "yu",
    "zu",
    VELOCITIES[0],
    VELOCITIES[1],
    VELOCITIES[2],
    FORCES[0],
    FORCES[1],
    FORCES[2],
    IMAGES[0],
    IMAGES[1],
    IMAGES[2],
];

/// The `topology` atoms with one trajectory frame's per-frame columns on
/// them.
///
/// `trajectory`'s rows are first put in `topology`'s row order by `id`
/// ([`Alignment::between`]`(topology, trajectory)`: the identity when the
/// topology has no ids, increasing-id order when only the trajectory lacks
/// them). The result then holds:
///
/// - every [`PER_FRAME_KEYS`] column from the aligned trajectory;
/// - every other column from the topology (its `id`, species, charges, …);
/// - a column only one side has from that side.
///
/// Columns follow the topology's order, a per-frame column replacing the
/// topology's in place, then the trajectory's remaining columns. Each column
/// keeps its own validity, precision and target ([`Block::overlay`]); the
/// structural shape is the topology's. Neither input is modified.
///
/// # Errors
///
/// [`MolRsError::Validation`] when the blocks differ in row count, an id
/// repeats in the topology, a trajectory id is missing from the topology, or
/// the ids do not map one-to-one.
///
/// # Examples
///
/// ```
/// use molrs::core::{Block, with_trajectory};
/// use molrs::op::F;
/// use ndarray::Array1;
///
/// let mut topology = Block::new();
/// topology.insert("id", Array1::from_vec(vec![3_u64, 1, 2]).into_dyn(), None).unwrap();
/// let mut frame = Block::new();
/// frame.insert("id", Array1::from_vec(vec![1_u64, 2, 3]).into_dyn(), None).unwrap();
/// frame.insert("x", Array1::from_vec(vec![0.0 as F, 0.1, 0.2]).into_dyn(), None).unwrap();
///
/// let atoms = with_trajectory(&topology, &frame).unwrap();
/// // Topology row 0 is id 3, whose coordinate is the frame's row 2.
/// let x = atoms.get("x").and_then(|c| c.get::<F>()).unwrap();
/// assert_eq!(x.iter().copied().collect::<Vec<F>>(), [0.2, 0.0, 0.1]);
/// ```
pub fn with_trajectory(topology: &Block, trajectory: &Block) -> Result<Block, MolRsError> {
    let aligned = Alignment::between(topology, trajectory)?.apply(trajectory)?;
    let carried: Vec<&str> = aligned
        .keys()
        .filter(|key| PER_FRAME_KEYS.contains(key) || !topology.contains_key(key))
        .collect();
    let mut top = aligned.select_columns(&carried)?;
    // The topology's shape is the result's; the trajectory's says nothing
    // about the topology's rows.
    top.set_shape(&[])?;
    Ok(topology.overlay(&top)?)
}
