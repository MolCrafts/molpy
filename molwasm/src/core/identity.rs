//! Stable identity — the WASM face of `molrs::core`'s `IdGraph`,
//! `Alignment`, `Changeset` and `FrameChange`.
//!
//! Ids cross as `u32` (JS numbers); rows as `u32` row indices.
//!
//! # Example (JavaScript)
//!
//! ```js
//! const graph = new IdGraph();
//! graph.addBonds(Uint32Array.of(100, 101), Uint32Array.of(1, 2), Uint32Array.of(2, 3));
//! graph.removeAtom(2); // Uint32Array [100, 101]; atom 3 keeps its id
//!
//! const align = Alignment.between(topologyAtoms, trajectoryAtoms);
//! const atoms = align.apply(trajectoryAtoms); // rows in topology order
//!
//! const edit = new Changeset();
//! edit.remove("atoms", Uint32Array.of(20));
//! const applied = edit.apply(frame);
//! const restored = applied.undo().apply(applied.frame()).frame();
//!
//! frameChange(previous, next).kind; // "positions" | "bonds" | "full"
//! frameChange(previous, next, true); // also rebuilds on packer growth
//! unplacedAtoms(atoms); // Uint8Array, 1 where a packer has not placed the atom
//! frameChangeByRevision(previous, next, ["atoms", "bonds"], Float64Array.of(4, 1),
//!                       ["atoms", "bonds"], Float64Array.of(5, 1), true);
//! ```

use molrs::core::{Block as RsBlock, ChangeKind, ChangeStage, Edit, Frame as RsFrame, keys};
use molrs::op::Idx;
use wasm_bindgen::prelude::*;

use super::block::Block;
use super::frame::Frame;

fn err(e: impl std::fmt::Display) -> JsValue {
    JsValue::from_str(&e.to_string())
}

fn ids(values: &[u32]) -> Vec<Idx> {
    values.iter().map(|&v| Idx::from(v)).collect()
}

fn narrow(values: &[Idx]) -> Vec<u32> {
    values.iter().map(|&v| v as u32).collect()
}

/// Atoms and bonds by id: adding or removing one renumbers nothing.
#[wasm_bindgen]
#[derive(Debug, Clone, Default)]
pub struct IdGraph {
    inner: molrs::core::IdGraph,
}

#[wasm_bindgen]
impl IdGraph {
    /// An empty graph.
    #[wasm_bindgen(constructor)]
    pub fn new() -> IdGraph {
        IdGraph::default()
    }

    /// Add atom `id` (no-op when present).
    #[wasm_bindgen(js_name = addAtom)]
    pub fn add_atom(&mut self, id: u32) {
        self.inner.add_atom(Idx::from(id));
    }

    /// Add every atom in `ids`.
    #[wasm_bindgen(js_name = addAtoms)]
    pub fn add_atoms(&mut self, ids: &[u32]) {
        for &id in ids {
            self.inner.add_atom(Idx::from(id));
        }
    }

    /// Add bond `id` between atoms `a` and `b`, creating them when absent;
    /// a bond already holding `id` is replaced.
    #[wasm_bindgen(js_name = addBond)]
    pub fn add_bond(&mut self, id: u32, a: u32, b: u32) {
        self.inner
            .add_bond(Idx::from(id), Idx::from(a), Idx::from(b));
    }

    /// Add bond `ids[k]` between `a[k]` and `b[k]` for every `k`.
    ///
    /// @throws when the three arrays differ in length.
    #[wasm_bindgen(js_name = addBonds)]
    pub fn add_bonds(&mut self, ids: &[u32], a: &[u32], b: &[u32]) -> Result<(), JsValue> {
        if a.len() != ids.len() || b.len() != ids.len() {
            return Err(err(format!(
                "{} bond ids for {} and {} endpoints",
                ids.len(),
                a.len(),
                b.len()
            )));
        }
        for ((&id, &i), &j) in ids.iter().zip(a).zip(b) {
            self.inner
                .add_bond(Idx::from(id), Idx::from(i), Idx::from(j));
        }
        Ok(())
    }

    /// Remove atom `id` and its bonds; returns the bonds removed.
    #[wasm_bindgen(js_name = removeAtom)]
    pub fn remove_atom(&mut self, id: u32) -> Vec<u32> {
        narrow(&self.inner.remove_atom(Idx::from(id)))
    }

    /// Remove bond `id` (no-op when absent).
    #[wasm_bindgen(js_name = removeBond)]
    pub fn remove_bond(&mut self, id: u32) {
        self.inner.remove_bond(Idx::from(id));
    }

    /// Whether atom `id` is in the graph.
    #[wasm_bindgen(js_name = hasAtom)]
    pub fn has_atom(&self, id: u32) -> bool {
        self.inner.contains_atom(Idx::from(id))
    }

    /// The atoms bonded to atom `id`, one per bond.
    pub fn neighbors(&self, id: u32) -> Vec<u32> {
        narrow(&self.inner.neighbors(Idx::from(id)))
    }

    /// The bonds of atom `id`, in the order they were added.
    pub fn incident(&self, id: u32) -> Vec<u32> {
        narrow(self.inner.incident(Idx::from(id)))
    }

    /// The two atoms of bond `id`, or `undefined` when absent.
    pub fn endpoints(&self, id: u32) -> Option<Vec<u32>> {
        self.inner.endpoints(Idx::from(id)).map(|e| narrow(&e))
    }

    /// Number of bonds of atom `id`.
    pub fn degree(&self, id: u32) -> usize {
        self.inner.degree(Idx::from(id))
    }

    /// Number of atoms.
    #[wasm_bindgen(getter, js_name = nAtoms)]
    pub fn n_atoms(&self) -> usize {
        self.inner.n_atoms()
    }

    /// Number of bonds.
    #[wasm_bindgen(getter, js_name = nBonds)]
    pub fn n_bonds(&self) -> usize {
        self.inner.n_bonds()
    }

    /// Remove every atom and bond.
    pub fn clear(&mut self) {
        self.inner.clear();
    }
}

/// Which row of a moving block lands on each row of a reference block, by
/// `id` (see `molrs::core::Alignment`).
#[wasm_bindgen]
#[derive(Debug, Clone)]
pub struct Alignment {
    inner: molrs::core::Alignment,
}

#[wasm_bindgen]
impl Alignment {
    /// The alignment of `moving`'s rows onto `reference`'s.
    ///
    /// @throws when the blocks differ in row count, an id repeats, a moving
    /// id is missing from the reference, or the mapping is not a permutation.
    pub fn between(reference: &Block, moving: &Block) -> Result<Alignment, JsValue> {
        let reference = reference.with_rs(RsBlock::clone)?;
        let inner = moving
            .with_rs(|m| molrs::core::Alignment::between(&reference, m))?
            .map_err(err)?;
        Ok(Alignment { inner })
    }

    /// Whether every row stays where it is.
    #[wasm_bindgen(getter, js_name = isIdentity)]
    pub fn is_identity(&self) -> bool {
        self.inner.is_identity()
    }

    /// The moving row for each reference row, or `undefined` for the
    /// identity.
    #[wasm_bindgen(js_name = sourceRows)]
    pub fn source_rows(&self) -> Option<Vec<u32>> {
        self.inner
            .source_rows()
            .map(|rows| rows.iter().map(|&r| r as u32).collect())
    }

    /// A new block: `moving` with its rows in the reference's order.
    ///
    /// @throws when `moving` has fewer rows than the alignment covers.
    pub fn apply(&self, moving: &Block) -> Result<Block, JsValue> {
        let aligned = moving.with_rs(|m| self.inner.apply(m))?.map_err(err)?;
        Block::from_rs(aligned)
    }
}

#[wasm_bindgen]
impl Block {
    /// A new block: the `topology` atoms with one `trajectory` frame's
    /// per-frame columns on them (see `molrs::core::with_trajectory`).
    ///
    /// The trajectory's rows are put in the topology's order by `id`, as
    /// `Alignment.between(topology, trajectory)` does. The per-frame columns
    /// — `x y z`, `xu yu zu`, `vx vy vz`, `fx fy fz` and the image flags
    /// `ix iy iz` (`molrs::core::PER_FRAME_KEYS`) — come from the aligned
    /// trajectory, every other column from the topology, and a column only
    /// one side has from that side. Neither block changes.
    ///
    /// @throws when the blocks differ in row count, an id repeats in the
    /// topology, a trajectory id is missing from it, or the ids do not map
    /// one-to-one.
    #[wasm_bindgen(js_name = withTrajectory)]
    pub fn with_trajectory(topology: &Block, trajectory: &Block) -> Result<Block, JsValue> {
        let topology = topology.with_rs(RsBlock::clone)?;
        let out = trajectory
            .with_rs(|t| molrs::core::with_trajectory(&topology, t))?
            .map_err(err)?;
        Block::from_rs(out)
    }
}

/// Reversible edits naming rows by `id`, applied in order (see
/// `molrs::core::Changeset`).
#[wasm_bindgen]
#[derive(Debug, Clone, Default)]
pub struct Changeset {
    edits: Vec<Edit>,
}

#[wasm_bindgen]
impl Changeset {
    /// An empty changeset.
    #[wasm_bindgen(constructor)]
    pub fn new() -> Changeset {
        Changeset::default()
    }

    /// Number of edits.
    #[wasm_bindgen(getter)]
    pub fn length(&self) -> usize {
        self.edits.len()
    }

    /// Put `rows` into block `block`: at the final row positions `at`
    /// (ascending), or appended without them.
    pub fn insert(
        &mut self,
        block: &str,
        rows: &Block,
        at: Option<Vec<u32>>,
    ) -> Result<(), JsValue> {
        self.edits.push(Edit::Insert {
            block: block.to_string(),
            rows: Box::new(rows.with_rs(RsBlock::clone)?),
            at: at.map(|a| a.into_iter().map(|p| p as usize).collect()),
        });
        Ok(())
    }

    /// Take the rows with these ids out of block `block` (removing atoms
    /// removes their bonds).
    pub fn remove(&mut self, block: &str, ids: &[u32]) {
        self.edits.push(Edit::Remove {
            block: block.to_string(),
            ids: self::ids(ids),
        });
    }

    /// Take rows out of block `block` by position (ascending), for blocks
    /// without ids.
    #[wasm_bindgen(js_name = removeRows)]
    pub fn remove_rows(&mut self, block: &str, rows: &[u32]) {
        self.edits.push(Edit::RemoveRows {
            block: block.to_string(),
            rows: rows.iter().map(|&r| r as usize).collect(),
        });
    }

    /// Overwrite `column` of the rows with these ids with the `column`
    /// column of `values` (one row per id).
    ///
    /// @throws when `values` has no such column.
    pub fn set(
        &mut self,
        block: &str,
        ids: &[u32],
        column: &str,
        values: &Block,
    ) -> Result<(), JsValue> {
        let values = values
            .with_rs(|b| b.get(column).cloned())?
            .ok_or_else(|| err(format!("values have no column '{column}'")))?;
        self.edits.push(Edit::Set {
            block: block.to_string(),
            ids: self::ids(ids),
            column: column.to_string(),
            values,
        });
        Ok(())
    }

    /// Apply the edits to a copy of `frame`; `frame` is unchanged.
    ///
    /// @throws when an edit names a missing block, column or id, an id
    /// already present, or values of the wrong count or type. Nothing is
    /// applied then.
    pub fn apply(&self, frame: &Frame) -> Result<AppliedChangeset, JsValue> {
        let changeset = molrs::core::Changeset::new(self.edits.clone());
        let (frame, undo) = frame.with_frame(|f| changeset.apply(f).map_err(err))?;
        Ok(AppliedChangeset {
            frame,
            undo: Changeset {
                edits: undo.edits().to_vec(),
            },
        })
    }
}

/// The result of [`Changeset::apply`]: the edited frame and the changeset
/// that restores the original.
#[wasm_bindgen]
pub struct AppliedChangeset {
    frame: RsFrame,
    undo: Changeset,
}

#[wasm_bindgen]
impl AppliedChangeset {
    /// The edited frame (a new frame on every call).
    pub fn frame(&self) -> Result<Frame, JsValue> {
        Frame::from_rs(self.frame.clone())
    }

    /// The changeset that turns the edited frame back into the original.
    pub fn undo(&self) -> Changeset {
        self.undo.clone()
    }
}

/// What the step from one frame to the next invalidates.
#[wasm_bindgen]
#[derive(Debug, Clone)]
pub struct FrameChange {
    inner: molrs::core::FrameChange,
}

#[wasm_bindgen]
impl FrameChange {
    /// `"positions"`, `"bonds"` or `"full"`.
    #[wasm_bindgen(getter)]
    pub fn kind(&self) -> String {
        match self.inner.kind {
            ChangeKind::Positions => "positions",
            ChangeKind::Bonds => "bonds",
            ChangeKind::Full => "full",
        }
        .to_string()
    }

    /// The comparison that decided: `"cell"`, `"atoms"`, `"species"`,
    /// `"bonds"`, `"revisions"` or `"unchanged"`.
    #[wasm_bindgen(getter)]
    pub fn stage(&self) -> String {
        match self.inner.stage {
            ChangeStage::Cell => "cell",
            ChangeStage::Atoms => "atoms",
            ChangeStage::Species => "species",
            ChangeStage::Bonds => "bonds",
            ChangeStage::Revisions => "revisions",
            ChangeStage::Unchanged => "unchanged",
        }
        .to_string()
    }

    /// A sentence saying why.
    #[wasm_bindgen(getter)]
    pub fn reason(&self) -> String {
        self.inner.reason.clone()
    }
}

/// Which atoms a packer has not placed yet: 1 for each row of `atoms` that
/// sits exactly at the origin when more than one atom does (molpack parks
/// molecules it has not placed there with the row count fixed), 0 for every
/// other row. A single atom at the origin is a real atom.
///
/// @throws when `atoms` lacks a float `x`, `y` or `z` column
#[wasm_bindgen(js_name = unplacedAtoms)]
pub fn unplaced_atoms(atoms: &Block) -> Result<Vec<u8>, JsValue> {
    atoms.with_rs(|block| {
        let [x, y, z] = keys::COORDS.map(|key| block.get(key).and_then(|c| c.get::<f64>()));
        let (Some(x), Some(y), Some(z)) = (x, y, z) else {
            return Err(err("unplacedAtoms: atoms need float x, y and z columns"));
        };
        let axes = [x, y, z].map(|axis| axis.iter().copied().collect::<Vec<f64>>());
        let positions = ndarray::Array2::from_shape_fn((axes[0].len(), 3), |(i, k)| axes[k][i]);
        Ok(molrs::core::unplaced_atoms(positions.view())
            .into_iter()
            .map(u8::from)
            .collect())
    })?
}

/// Compare `previous` with `next`: the box, the atom count, the species,
/// then the bonds; the first difference decides. Coordinates are never
/// compared, except that with `occupancy` a step that changes how many
/// atoms are placed (see [`unplaced_atoms`]) is a full rebuild
/// unless it already was one.
#[wasm_bindgen(js_name = frameChange)]
pub fn frame_change(
    previous: &Frame,
    next: &Frame,
    occupancy: Option<bool>,
) -> Result<FrameChange, JsValue> {
    let previous = previous.with_frame(|f| Ok(f.clone()))?;
    let inner = next.with_frame(|f| {
        let change = molrs::core::FrameChange::between(&previous, f);
        Ok(occupied(change, occupancy, &previous, f))
    })?;
    Ok(FrameChange { inner })
}

/// Compare `previous` with `next` when a store vouches for their blocks:
/// `prevNames[k]` was last written at store revision `prevRevisions[k]`
/// (whole numbers), and the same for `next`. The box, the atoms block and
/// its count come first; then a block set that changed, or a block other
/// than `atoms` at another revision, is a full rebuild (stage
/// `"revisions"`); otherwise only positions change. `occupancy` as in
/// `frameChange`.
///
/// # Errors
///
/// When the names and revisions of one frame differ in length, or a
/// revision is not a whole number ≥ 0.
#[wasm_bindgen(js_name = frameChangeByRevision)]
pub fn frame_change_by_revision(
    previous: &Frame,
    next: &Frame,
    prev_names: Vec<String>,
    prev_revisions: &[f64],
    next_names: Vec<String>,
    next_revisions: &[f64],
    occupancy: Option<bool>,
) -> Result<FrameChange, JsValue> {
    let prev_set = revisions(prev_names, prev_revisions)?;
    let next_set = revisions(next_names, next_revisions)?;
    let previous = previous.with_frame(|f| Ok(f.clone()))?;
    let inner = next.with_frame(|f| {
        let change =
            molrs::core::FrameChange::between_revisions(&previous, f, &prev_set, &next_set);
        Ok(occupied(change, occupancy, &previous, f))
    })?;
    Ok(FrameChange { inner })
}

/// `change`, also judging the occupancy when `occupancy` is `true`.
fn occupied(
    change: molrs::core::FrameChange,
    occupancy: Option<bool>,
    previous: &RsFrame,
    next: &RsFrame,
) -> molrs::core::FrameChange {
    if occupancy.unwrap_or(false) {
        change.with_occupancy(previous, next)
    } else {
        change
    }
}

/// Block names paired with their store revisions.
fn revisions(names: Vec<String>, revisions: &[f64]) -> Result<Vec<(String, u64)>, JsValue> {
    if names.len() != revisions.len() {
        return Err(err(format!(
            "frameChangeByRevision: {} block names but {} revisions",
            names.len(),
            revisions.len()
        )));
    }
    names
        .into_iter()
        .zip(revisions)
        .map(|(name, &revision)| {
            if revision >= 0.0 && revision.fract() == 0.0 {
                Ok((name, revision as u64))
            } else {
                Err(err(format!(
                    "frameChangeByRevision: revision {revision} of {name} is not a whole number >= 0"
                )))
            }
        })
        .collect()
}

/// The verdict of the boxes alone: a full rebuild when the box appeared,
/// vanished, or changed periodicity, matrix or origin; `undefined` when it
/// is the same.
#[wasm_bindgen(js_name = cellChange)]
pub fn cell_change(previous: &Frame, next: &Frame) -> Result<Option<FrameChange>, JsValue> {
    let previous = previous.with_frame(|f| Ok(f.clone()))?;
    next.with_frame(|f| {
        Ok(
            molrs::core::FrameChange::between_cells(&previous, f)
                .map(|inner| FrameChange { inner }),
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use wasm_bindgen_test::*;

    fn atoms(ids: &[u64], x: &[f64]) -> Frame {
        let mut block = RsBlock::new();
        block
            .insert(
                "id",
                ndarray::Array1::from_vec(ids.to_vec()).into_dyn(),
                None,
            )
            .unwrap();
        block
            .insert("x", ndarray::Array1::from_vec(x.to_vec()).into_dyn(), None)
            .unwrap();
        let mut frame = RsFrame::new();
        frame.insert("atoms", block);
        Frame::from_rs(frame).unwrap()
    }

    fn xs(block: &Block) -> Vec<f64> {
        block
            .with_rs(|b| {
                b.get("x")
                    .unwrap()
                    .get::<f64>()
                    .unwrap()
                    .iter()
                    .copied()
                    .collect()
            })
            .unwrap()
    }

    #[wasm_bindgen_test]
    fn id_graph_crosses_with_ids_intact() {
        let mut graph = IdGraph::new();
        graph.add_bonds(&[100, 101], &[1, 2], &[2, 3]).unwrap();
        graph.add_atom(9);
        assert_eq!((graph.n_atoms(), graph.n_bonds()), (4, 2));
        assert_eq!(graph.incident(2), vec![100, 101]);
        assert_eq!(graph.remove_atom(2), vec![100, 101]);
        assert_eq!(graph.endpoints(100), None);
        assert!(graph.add_bonds(&[1], &[1, 2], &[2]).is_err());
    }

    #[wasm_bindgen_test]
    fn alignment_and_changeset_cross_the_seam() {
        let reference = atoms(&[3, 1, 2], &[0.0, 0.0, 0.0]);
        let moving = atoms(&[1, 2, 3], &[10.0, 20.0, 30.0]);
        let align = Alignment::between(
            &reference.get("atoms").unwrap(),
            &moving.get("atoms").unwrap(),
        )
        .unwrap();
        assert_eq!(align.source_rows(), Some(vec![2, 0, 1]));
        let aligned = align.apply(&moving.get("atoms").unwrap()).unwrap();
        assert_eq!(xs(&aligned), vec![30.0, 10.0, 20.0]);

        let mut edit = Changeset::new();
        edit.remove("atoms", &[1]);
        let applied = edit.apply(&reference).unwrap();
        let edited = applied.frame().unwrap();
        assert_eq!(edited.get("atoms").unwrap().n_rows().unwrap(), 2);
        let restored = applied.undo().apply(&edited).unwrap().frame().unwrap();
        assert_eq!(restored.get("atoms").unwrap().n_rows().unwrap(), 3);
        assert!(Changeset { edits: vec![] }.apply(&reference).is_ok());
        let mut bad = Changeset::new();
        bad.remove("atoms", &[99]);
        assert!(bad.apply(&reference).is_err());
    }

    #[wasm_bindgen_test]
    fn with_trajectory_lays_coordinates_on_the_topology_rows_by_id() {
        let topology = atoms(&[3, 1, 2], &[0.0, 0.0, 0.0]);
        let frame = atoms(&[1, 2, 3], &[10.0, 20.0, 30.0]);
        let topology = topology.get("atoms").unwrap();
        let out = Block::with_trajectory(&topology, &frame.get("atoms").unwrap()).unwrap();
        assert_eq!(xs(&out), vec![30.0, 10.0, 20.0]);
        // The topology keeps its own rows.
        assert_eq!(xs(&topology), vec![0.0, 0.0, 0.0]);

        let stranger = atoms(&[1, 2, 9], &[0.0, 0.0, 0.0]);
        let err = Block::with_trajectory(&topology, &stranger.get("atoms").unwrap())
            .err()
            .expect("unknown id");
        assert!(
            err.as_string()
                .unwrap()
                .contains("missing from the reference"),
            "{err:?}"
        );
    }

    #[wasm_bindgen_test]
    fn frame_change_names_its_verdict() {
        let a = atoms(&[1, 2], &[0.0, 1.0]);
        let b = atoms(&[1, 2], &[5.0, 6.0]);
        let change = frame_change(&a, &b, None).unwrap();
        assert_eq!(
            (change.kind().as_str(), change.stage().as_str()),
            ("positions", "unchanged")
        );
        assert!(cell_change(&a, &b).unwrap().is_none());
        let c = atoms(&[1], &[0.0]);
        let change = frame_change(&a, &c, None).unwrap();
        assert_eq!(
            (change.kind().as_str(), change.reason().as_str()),
            ("full", "atom count changed: 2 -> 1")
        );
    }

    /// Atoms on the x axis (y = z = 0).
    fn on_axis(x: &[f64]) -> Frame {
        let mut frame = RsFrame::new();
        frame.insert("atoms", axis_block(x));
        Frame::from_rs(frame).unwrap()
    }

    /// Atoms along the x axis (`y = z = 0`).
    fn axis_block(x: &[f64]) -> RsBlock {
        let mut block = RsBlock::new();
        let zeros = vec![0.0; x.len()];
        for (key, values) in [("x", x), ("y", &zeros[..]), ("z", &zeros[..])] {
            block
                .insert(
                    key,
                    ndarray::Array1::from_vec(values.to_vec()).into_dyn(),
                    None,
                )
                .unwrap();
        }
        block
    }

    #[wasm_bindgen_test]
    fn unplaced_atoms_marks_the_atoms_parked_at_the_origin() {
        let parked = Block::from_rs(axis_block(&[0.0, 1.4, 0.0])).unwrap();
        assert_eq!(unplaced_atoms(&parked).unwrap(), [1, 0, 1]);
        // A single atom at the origin is a real atom.
        let single = Block::from_rs(axis_block(&[0.0, 1.4])).unwrap();
        assert_eq!(unplaced_atoms(&single).unwrap(), [0, 0]);
        let bare = Block::from_rs(RsBlock::new()).unwrap();
        assert!(unplaced_atoms(&bare).is_err());
    }

    #[wasm_bindgen_test]
    fn frame_change_judges_occupancy_when_asked() {
        let before = on_axis(&[1.4, 0.0, 0.0]);
        let after = on_axis(&[1.4, 2.8, 0.0]);
        let plain = frame_change(&before, &after, None).unwrap();
        assert_eq!(plain.kind(), "positions");
        let off = frame_change(&before, &after, Some(false)).unwrap();
        assert_eq!(off.kind(), "positions");
        let on = frame_change(&before, &after, Some(true)).unwrap();
        assert_eq!(
            (
                on.kind().as_str(),
                on.stage().as_str(),
                on.reason().as_str()
            ),
            ("full", "atoms", "occupancy changed: 1 -> 3")
        );
    }

    #[wasm_bindgen_test]
    fn frame_change_by_revision_reads_named_revisions() {
        let a = on_axis(&[0.0, 1.0, 2.0]);
        let b = on_axis(&[0.5, 1.5, 2.5]);
        let names = |n: &[&str]| n.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let quiet = frame_change_by_revision(
            &a,
            &b,
            names(&["atoms", "bonds"]),
            &[4.0, 1.0],
            names(&["bonds", "atoms"]),
            &[1.0, 5.0],
            None,
        )
        .unwrap();
        assert_eq!(
            (quiet.kind().as_str(), quiet.stage().as_str()),
            ("positions", "unchanged")
        );
        let bumped = frame_change_by_revision(
            &a,
            &b,
            names(&["atoms", "bonds"]),
            &[4.0, 1.0],
            names(&["atoms", "bonds"]),
            &[5.0, 2.0],
            None,
        )
        .unwrap();
        assert_eq!(
            (
                bumped.kind().as_str(),
                bumped.stage().as_str(),
                bumped.reason().as_str()
            ),
            (
                "full",
                "revisions",
                "store index: bonds block updated (1 -> 2)"
            )
        );
        let grown = on_axis(&[0.0, 0.0, 2.0]);
        let parked = on_axis(&[0.0, 1.0, 2.0]);
        let one = names(&["atoms"]);
        let occupancy = frame_change_by_revision(
            &grown,
            &parked,
            one.clone(),
            &[0.0],
            one.clone(),
            &[1.0],
            Some(true),
        )
        .unwrap();
        assert_eq!(occupancy.reason(), "occupancy changed: 1 -> 3");
        // A name without a revision, or a revision that is no whole number,
        // is refused.
        assert!(
            frame_change_by_revision(&a, &b, one.clone(), &[], one.clone(), &[0.0], None).is_err()
        );
        assert!(
            frame_change_by_revision(&a, &b, one.clone(), &[0.5], one.clone(), &[0.0], None)
                .is_err()
        );
        assert!(frame_change_by_revision(&a, &b, one.clone(), &[-1.0], one, &[0.0], None).is_err());
    }
}
