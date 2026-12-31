//! Convert [`SmilesIr`] and [`FragmentIr`] into [`Atomistic`] molecular
//! graphs.

use std::collections::{HashMap, HashSet};

use crate::core::NeighborKinds;
use crate::core::stereo::{
    alkene_sites, other_double, priority_substituent, tetrahedral_reference,
};
use crate::io::smiles::bond_stereo;
use crate::io::smiles::chirality::{chirality_in, implicit_hydrogens, opensmiles_order};
use crate::io::smiles::{Notation, SmilesError, SmilesErrorKind};
use crate::line_notation::ast::*;
use crate::line_notation::atom_keys::{H_COUNT, IS_AROMATIC, ISOTOPE, STEREO, WILDCARD_Z};
use crate::line_notation::canonical_element_symbol;
use molrs::core::Atomistic;
use molrs::core::BondOrder;
use molrs::core::Element;
use molrs::core::MolRsError;
use molrs::core::NodeId;
use molrs::core::Props;
use molrs::core::keys;
use molrs::op::I;

impl SmilesIr {
    /// Convert a parsed SMILES IR into an [`Atomistic`] molecular graph.
    ///
    /// This resolves ring closures into bonds, sets atom properties (charge,
    /// isotope, chirality), and records bond orders. Every atom carries its
    /// species as `atomic_number` (`0` for the wildcard `*`); no `element`
    /// symbol is written. Implicit hydrogens are **not** added — call
    /// [`add_hydrogens`](crate::perceive::add_hydrogens) separately if needed.
    ///
    /// # Aromaticity
    ///
    /// Lowercase symbols are *notation*, not element symbols: `c` is carbon,
    /// `atomic_number = 6`, and the declared aromaticity is carried by the
    /// project-wide markers instead —
    /// `is_aromatic = true` on the atom, and `bond_type = Aromatic` on every bond the
    /// notation declares aromatic. Its localized `bond_number` is left `Unknown`:
    /// the notation declares delocalization, not a Kekulé phase, and kekulization
    /// is what picks one. A bond written *without* a
    /// symbol between two aromatic atoms is aromatic (the Daylight rule); an
    /// explicit `-` between two aromatic atoms (biphenyl) is not, and a `/` or
    /// `\` between two aromatic atoms is aromatic and keeps its direction.
    ///
    /// # Hydrogen counts
    ///
    /// A bracket atom states its hydrogen count exactly, so every bracket atom
    /// gets an `h_count` component — `0` when the notation omits it. Organic-subset
    /// atoms get none and are left to valence-based
    /// [`add_hydrogens`](crate::perceive::add_hydrogens).
    ///
    /// # Tetrahedral chirality
    ///
    /// A bracket `@` / `@@` is stored as `stereo` `"CCW"` / `"CW"` when the
    /// written substituents are a permutation of the reference order: the bond
    /// neighbors in bond order, with one implicit hydrogen (`h_count` 1 and
    /// three neighbors) placed first. The written glyph is that configuration
    /// in the string's own neighbor order, so an odd permutation flips `@`
    /// and `@@` on the way in. A centre that does not name exactly those four
    /// substituents stores no marker.
    ///
    /// # Directional bonds
    ///
    /// A `/` or `\` outside a fully specified simple alkene is stored
    /// as `"up"` or `"down"`: the symbol in the direction from
    /// the bond's first endpoint toward its second. The two digits of a ring
    /// bond are one direction. Opposite characters agree (`C/1…\1` is `/` from
    /// the opener toward the closer), and the same character on both digits
    /// conflicts. Two directional substituents of one double-bond atom that
    /// lie on the same side also conflict, when that double bond can carry a
    /// geometry. Marks shared with two flanking alkenes can coexist at a
    /// centre with equivalent arms if both flanking geometries consume
    /// those marks. Each end of a simple alkene has one double bond,
    /// at most two substituents and at least one marked substituent.
    /// It stores `"E"` or `"Z"` on the double bond and drops the slashes.
    /// Other ends keep `"up"` / `"down"` unless a neighbouring alkene uses them.
    ///
    /// # Errors
    ///
    /// Returns [`SmilesErrorKind::UnmatchedRingClosure`] for a ring digit that is
    /// never closed, [`SmilesErrorKind::InvalidQueryPrimitive`] for SMARTS query
    /// atoms and bond queries (which have no single atomistic interpretation), and
    /// [`SmilesErrorKind::DescriptorsUnconvertible`] for a node carrying a bonding
    /// descriptor — this is the plain conversion, and dropping the descriptor
    /// silently is the one outcome it will not produce; a fragment body is
    /// [`FragmentIr::to_atomistic`]'s.
    ///
    /// # Examples
    ///
    /// ```
    /// use molrs::io::smiles::SmilesIr;
    ///
    /// let ir = SmilesIr::parse("C(=O)O").unwrap();
    /// let mol = ir.to_atomistic().unwrap();
    /// assert_eq!(mol.n_atoms(), 3);
    /// assert_eq!(mol.n_bonds(), 2);
    /// ```
    pub fn to_atomistic(&self) -> Result<Atomistic, SmilesError> {
        let mut builder = Builder::new(self, /*collect_descriptors*/ false);

        for component in &self.components {
            builder.build_chain(component, None)?;
        }

        builder.close_rings()?;
        builder.commit_chirality()?;
        builder.settle_bond_stereo()?;

        Ok(builder.mol)
    }
}

/// A parsed SMILES **fragment** body: SMILES plus `CGsmiles` / `BigSMILES`
/// bonding descriptors (`[<]OCC[>]`, `[$]COC[$]`), as
/// [`SmilesIr::from_fragment`] parses it.
///
/// Its own type, because its conversion is not [`SmilesIr::to_atomistic`]:
/// the descriptors are data the graph does not hold, so
/// [`to_atomistic`](Self::to_atomistic) returns them beside it.
#[derive(Debug, Clone, PartialEq)]
pub struct FragmentIr {
    ir: SmilesIr,
}

/// The fragment body as text — what [`SmilesIr::from_fragment`] parses back
/// to the same IR. Descriptors are written in the canonical trailing form
/// (`C=[$]CC`); see the fragment writer for the conventions. Formatting fails
/// for an IR no fragment parser produces (an empty one, a SMARTS query atom,
/// a descriptor order outside single … quadruple), or for a descriptor-bearing
/// chiral anchor: canonical trailing descriptors cannot preserve its written
/// substituent order. Reading and assembly support that stereochemistry.
///
/// ```
/// use molrs::io::smiles::SmilesIr;
///
/// let body = SmilesIr::from_fragment("[<]OCC[>]")?;
/// let again = SmilesIr::from_fragment(&body.to_string())?;
/// assert_eq!(again.to_string(), body.to_string());
/// assert_eq!(again.to_template()?.n_ports(), 2);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
impl std::fmt::Display for FragmentIr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = crate::line_notation::writer::fragment_smiles_text(&self.ir)
            .map_err(|_| std::fmt::Error)?;
        f.write_str(&text)
    }
}

impl FragmentIr {
    /// Wrap a fragment-dialect IR (what the fragment parser produced).
    pub(crate) fn new(ir: SmilesIr) -> Self {
        Self { ir }
    }

    /// The syntax tree.
    pub fn ir(&self) -> &SmilesIr {
        &self.ir
    }

    /// Convert the fragment into an [`Atomistic`] graph plus the descriptor
    /// map.
    ///
    /// The graph is built by the same walk as [`SmilesIr::to_atomistic`], so
    /// descriptor-free input gives the same atoms, bonds and properties either
    /// way.
    ///
    /// The second return value pairs each descriptor with the [`NodeId`] of the
    /// atom it binds to. Its order is a contract, not an accident: the later
    /// stages that turn descriptors into *ports* — the named joining sites a
    /// fragment offers — index this vector, so the order is fixed as atom-visit
    /// order first, then each atom's own descriptor-list order. That is not text
    /// order: in `C(N[<])[>]` the `>` the parser folded onto the head carbon
    /// precedes the `<` on the branch nitrogen, because the walk reaches the head
    /// carbon before it descends into the branch. Inputs with several
    /// `.`-separated components are walked component by component, in written
    /// order.
    ///
    /// Descriptors are data, not atoms: no hydrogens are added, and an unpaired
    /// descriptor creates neither an atom nor a bond here. Filling open sites — by
    /// pairing them with another fragment's, or by capping them with hydrogen — is
    /// a later step that reads this map.
    /// A declared stereocentre at a descriptor anchor retains its clock sense
    /// against the real bond neighbors followed by the descriptor-map slots;
    /// one declared implicit H precedes that reference. Capping appends those
    /// slots in order before the graph is used as a complete molecule.
    ///
    /// Descriptors are passed through, not re-checked: the parser validated every
    /// descriptor at its single construction site, so a hand-built IR carrying a
    /// label or order no parser would have produced is returned as given.
    ///
    /// # Errors
    ///
    /// Returns [`SmilesErrorKind::UnmatchedRingClosure`] for a ring digit that is
    /// never closed and [`SmilesErrorKind::InvalidQueryPrimitive`] for SMARTS
    /// query atoms and bond queries (which have no single atomistic
    /// interpretation).
    pub fn to_atomistic(
        &self,
    ) -> Result<(Atomistic, Vec<(NodeId, BondingDescriptor)>), SmilesError> {
        fragment_to_atomistic(&self.ir)
    }
}

/// The fragment walk: the graph plus each descriptor against its atom.
fn fragment_to_atomistic(
    ir: &SmilesIr,
) -> Result<(Atomistic, Vec<(NodeId, BondingDescriptor)>), SmilesError> {
    let mut builder = Builder::new(ir, /*collect_descriptors*/ true);

    for component in &ir.components {
        builder.build_chain(component, None)?;
    }

    builder.close_rings()?;
    builder.commit_chirality()?;
    builder.settle_bond_stereo()?;

    let Builder {
        mol, descriptors, ..
    } = builder;
    Ok((mol, descriptors))
}

// ---------------------------------------------------------------------------
// Builder
// ---------------------------------------------------------------------------

/// Pending ring closure: the atom that opened it and the optional bond kind.
struct PendingRing {
    atom: NodeId,
    bond: Option<BondKind>,
    span: Span,
}

/// One heavy neighbor of a chiral centre, in the order the string writes it.
///
/// A ring digit is [`HeavySlot::Ring`] until the closure bonds the partner;
/// the partner then replaces that slot in place, so a reused ring number is
/// a new slot.
#[derive(Clone, Copy, PartialEq, Eq)]
enum HeavySlot {
    Atom(NodeId),
    Ring(u16),
    Descriptor(usize),
    Hydrogen,
}

/// A bracket `@` / `@@` whose OpenSMILES neighbor order is still being walked.
struct ChiralSite {
    written: Chirality,
    slots: Vec<(HeavySlot, usize)>,
    has_from: bool,
    span: Span,
}

/// The bond symbol in the opener → closer direction, or a conflict.
///
/// Non-directional kinds agree only when both digits name the same kind.
/// Directional `/` and `\` agree when the characters are opposite: `/` from
/// the opener toward the closer is `\` written back on the closer. A symbol
/// only on the closer is already in the closer → opener direction, so it is
/// flipped.
fn agreed_ring_bond(
    opener: Option<BondKind>,
    closer: Option<BondKind>,
) -> Result<Option<BondKind>, ()> {
    match (opener, closer) {
        (Some(open), Some(close))
            if bond_stereo::is_directional(open) && bond_stereo::is_directional(close) =>
        {
            if bond_stereo::flip(close) == open {
                Ok(Some(open))
            } else {
                Err(())
            }
        }
        (Some(open), Some(close)) if open != close => Err(()),
        (Some(open), _) => Ok(Some(open)),
        (None, Some(close)) if bond_stereo::is_directional(close) => {
            Ok(Some(bond_stereo::flip(close)))
        }
        (None, Some(close)) => Ok(Some(close)),
        (None, None) => Ok(None),
    }
}

/// `"up"` from `carbon` toward `substituent`, along the bond's endpoint order.
fn up_from_carbon(mol: &Atomistic, carbon: NodeId, substituent: NodeId) -> Option<bool> {
    let bid = mol
        .neighbors(carbon, NeighborKinds::BONDS)
        .find(|(neighbor, _)| *neighbor == substituent)
        .map(|(_, bid)| bid)?;
    let bond = mol.get_bond(bid).ok()?;
    let forward_up = match bond.props.get_str(STEREO) {
        Some("up") => true,
        Some("down") => false,
        _ => return None,
    };
    if bond.nodes[0] == carbon && bond.nodes[1] == substituent {
        Some(forward_up)
    } else if bond.nodes[1] == carbon && bond.nodes[0] == substituent {
        Some(!forward_up)
    } else {
        None
    }
}

/// Restate either slash at this end against the stored priority site.
fn reference_up(mol: &Atomistic, end: NodeId, sites: &[NodeId]) -> Option<bool> {
    let priority = priority_substituent(mol, sites)?;
    sites
        .iter()
        .find_map(|&site| up_from_carbon(mol, end, site).map(|up| up ^ (site != priority)))
}

/// Reduce a SMARTS-style [`BondQuery`] back to a single [`BondKind`]. The
/// SMILES → atomistic pipeline cannot represent SMARTS logical bond
/// operators (there's no single concrete order for `!=` or `-,=`), so a
/// query that isn't a plain `Kind(_)` is rejected with a clean error.
fn bond_query_to_kind(q: Option<&BondQuery>) -> Result<Option<BondKind>, SmilesError> {
    match q {
        None => Ok(None),
        Some(BondQuery::Kind(k)) => Ok(Some(*k)),
        Some(_) => Err(SmilesError::new(
            SmilesErrorKind::InvalidQueryPrimitive(
                "SMARTS bond query cannot be atomized".to_owned(),
            ),
            Span::new(0, 0),
            "",
            Notation::Smarts,
        )),
    }
}

struct Builder<'a> {
    mol: Atomistic,
    /// Maps ring numbers to pending (unmatched) ring-closure openers.
    open_rings: HashMap<u16, PendingRing>,
    /// Atoms the notation declared aromatic (lowercase symbol). Needed while
    /// building because a symbol-less bond between two of them is aromatic.
    aromatic_atoms: HashSet<NodeId>,
    /// Reference to the original IR for error messages.
    ir: &'a SmilesIr,
    /// Which entry point this walk serves: `true` on the fragment path, which
    /// records every descriptor against its atom; `false` on the plain path,
    /// where a node carrying one is an error rather than a silent loss.
    collect_descriptors: bool,
    /// Each descriptor against the atom it binds to, in visit order. Empty on
    /// the plain path, which never gets past the guard in
    /// [`Builder::add_atom_node`]. Owned, not borrowed: the map is returned by
    /// value.
    descriptors: Vec<(NodeId, BondingDescriptor)>,
    /// Bracket centres whose `@` / `@@` is committed once every ring digit
    /// has a partner. Bond order alone is not the OpenSMILES order: a ring
    /// bond is added when the ring closes, not where its digit was written.
    chiral: HashMap<NodeId, ChiralSite>,
}

impl<'a> Builder<'a> {
    fn new(ir: &'a SmilesIr, collect_descriptors: bool) -> Self {
        Self {
            mol: Atomistic::new(),
            open_rings: HashMap::new(),
            aromatic_atoms: HashSet::new(),
            ir,
            collect_descriptors,
            descriptors: Vec::new(),
            chiral: HashMap::new(),
        }
    }

    /// Build a chain, returning the [`NodeId`] of the head atom.
    ///
    /// `prev` is the atom to bond the head to (if any — `None` for top-level).
    fn build_chain(
        &mut self,
        chain: &Chain,
        prev: Option<(NodeId, Option<BondKind>)>,
    ) -> Result<NodeId, SmilesError> {
        let head_id = self.add_atom_node(&chain.head)?;

        // Bond head to the previous atom (if coming from a branch or sequence).
        // That atom is the OpenSMILES from-atom: the viewpoint of a `@` on head.
        if let Some((prev_id, bond)) = prev {
            self.add_bond(prev_id, head_id, bond)?;
            self.note_from(head_id, prev_id);
        }

        let mut current = head_id;

        for elem in &chain.tail {
            match elem {
                ChainElement::BondedAtom { bond, atom } => {
                    let atom_id = self.add_atom_node(atom)?;
                    self.add_bond(current, atom_id, bond_query_to_kind(bond.as_ref())?)?;
                    // The tail is flat: rings and branches while `current` is
                    // this atom belong to it, and the next bonded atom is its
                    // chain continuation.
                    self.note_heavy(current, HeavySlot::Atom(atom_id), atom.span.start);
                    self.note_from(atom_id, current);
                    current = atom_id;
                }
                ChainElement::Branch { bond, chain, .. } => {
                    // Branch: build sub-chain rooted at `current`.
                    let branch_head = self
                        .build_chain(chain, Some((current, bond_query_to_kind(bond.as_ref())?)))?;
                    self.note_heavy(current, HeavySlot::Atom(branch_head), chain.head.span.start);
                    // `current` does NOT change — branches don't advance the main chain.
                }
                ChainElement::RingClosure { bond, rnum, span } => {
                    // The digit's place in the written order, before the bond
                    // exists: the partner replaces this slot when the ring closes.
                    self.note_heavy(current, HeavySlot::Ring(*rnum), span.start);
                    self.handle_ring_closure(
                        current,
                        *rnum,
                        bond_query_to_kind(bond.as_ref())?,
                        *span,
                    )?;
                }
            }
        }

        Ok(head_id)
    }

    /// Create an atom from an [`AtomNode`] and return its id.
    ///
    /// Every atom of every chain, branch and component flows through here, so
    /// this is also where bonding descriptors are either refused (plain path)
    /// or recorded against their atom (fragment path). The atom is written as
    /// one property bag — species, mass, aromatic marker and the bracket
    /// facts together — so a refused write leaves no half-built atom behind.
    ///
    /// # Species
    ///
    /// Every atom carries [`keys::ATOMIC_NUMBER`]: the element's Z, or `0` for
    /// the wildcard (`*`, and the bracket `[*]`, `[A]`, `[a]`). No `element`
    /// symbol is written; a caller that wants one converts explicitly with
    /// [`Element::fill_symbols`].
    ///
    /// # Mass
    ///
    /// Every atom that names an element carries `mass` (amu, `f64`): the
    /// standard atomic weight [`Element::atomic_mass`] states, the same table
    /// hydrogen repletion reads. An atom written with an explicit isotope
    /// (`[13C]`) carries its **mass number** A instead — an approximation,
    /// since molrs has no isotope-mass table; the error is below 0.02 amu for
    /// the light elements. The wildcard names no element and carries no mass,
    /// isotope or not: an isotope on a wildcard is an attachment label, not a
    /// nucleus.
    ///
    /// # Bracket facts
    ///
    /// Integer facts are stored as integers: `isotope`, `h_count`,
    /// [`keys::FORMAL_CHARGE`] and the atom class as [`keys::ATOM_MAP`]. A
    /// written aromatic atom carries `is_aromatic = true`. A bracket `@` /
    /// `@@` is not stored here: its neighbor order is still being walked, and
    /// [`Builder::commit_chirality`] writes `stereo` once that order is known.
    fn add_atom_node(&mut self, node: &AtomNode) -> Result<NodeId, SmilesError> {
        if !self.collect_descriptors && !node.descriptors.is_empty() {
            return Err(SmilesError::new(
                SmilesErrorKind::DescriptorsUnconvertible,
                node.span,
                "", // input not available here; span is enough
                Notation::Smiles,
            ));
        }

        let aromatic = node.spec.written_aromatic();
        let mut written_chirality = None;
        let props = match &node.spec {
            AtomSpec::Organic { symbol, .. } => {
                let element = self.element(symbol, node.span)?;
                species_props(Some(element), None, aromatic)
            }
            AtomSpec::Bracket {
                isotope,
                symbol,
                chirality,
                hcount,
                charge,
                atom_class,
            } => {
                let element = match symbol {
                    BracketSymbol::Element { symbol, .. } => Some(self.element(symbol, node.span)?),
                    BracketSymbol::Any | BracketSymbol::Aliphatic | BracketSymbol::Aromatic => None,
                };
                let mut props = species_props(element, *isotope, aromatic);
                if let Some(iso) = isotope {
                    props.set(ISOTOPE, I::from(*iso));
                }
                written_chirality = *chirality;
                // A bracket atom states its hydrogen count exactly; an omitted
                // count means zero, not "fill the valence".
                props.set(H_COUNT, I::from(hcount.unwrap_or(0)));
                if let Some(c) = charge {
                    props.set(keys::FORMAL_CHARGE, I::from(*c));
                }
                if let Some(cls) = atom_class {
                    props.set(keys::ATOM_MAP, I::from(*cls));
                }
                props
            }
            AtomSpec::Wildcard => species_props(None, None, false),
            AtomSpec::Query(_) => {
                return Err(SmilesError::new(
                    SmilesErrorKind::InvalidQueryPrimitive(
                        "SMARTS query atoms cannot be converted to Atomistic".into(),
                    ),
                    node.span,
                    "", // input not available here; span is enough
                    Notation::Smarts,
                ));
            }
        };

        let id = self
            .mol
            .add_atom(props)
            .map_err(|e| self.build_error(&e, node.span))?;
        if aromatic {
            self.aromatic_atoms.insert(id);
        }
        if let Some(written) = written_chirality {
            self.chiral.insert(
                id,
                ChiralSite {
                    written,
                    slots: Vec::new(),
                    has_from: false,
                    span: node.span,
                },
            );
        }

        if self.collect_descriptors {
            for (index, descriptor) in node.descriptors.iter().enumerate() {
                self.note_heavy(
                    id,
                    HeavySlot::Descriptor(self.descriptors.len() + index),
                    descriptor.span.start,
                );
                if descriptor.span.start < node.span.start
                    && let Some(site) = self.chiral.get_mut(&id)
                {
                    site.has_from = true;
                }
            }
            self.descriptors
                .extend(node.descriptors.iter().map(|desc| (id, desc.clone())));
        }

        Ok(id)
    }

    /// The element a SMILES atom symbol names — the aromatic lowercase form
    /// (`c`, `se`) included.
    ///
    /// # Errors
    ///
    /// [`SmilesErrorKind::Build`] at `span` when `symbol` names no element: the
    /// parser refuses such a symbol, so only a hand-built IR reaches this.
    fn element(&self, symbol: &str, span: Span) -> Result<Element, SmilesError> {
        Element::by_symbol(&canonical_element_symbol(symbol)).ok_or_else(|| {
            self.build_error(
                &MolRsError::validation(format!("'{symbol}' is not an element symbol")),
                span,
            )
        })
    }

    /// Bond `a`–`b` as the notation wrote it, in one `add_bond` whose props
    /// carry the class, the localized number and any directional `stereo`.
    ///
    /// A bond with no symbol between two aromatic atoms is aromatic (the
    /// Daylight rule); an unwritten bond otherwise states no class, and
    /// [`Atomistic::add_bond`] stamps it single.
    fn add_bond(
        &mut self,
        a: NodeId,
        b: NodeId,
        bond: Option<BondKind>,
    ) -> Result<(), SmilesError> {
        // A bond with no symbol between two aromatic atoms is aromatic — that
        // is what makes `c1ccccc1` a ring of aromatic bonds rather than six
        // single bonds. An explicit symbol always wins (biphenyl's `-`), except
        // `/` and `\`: between two aromatic atoms they only orient the ring bond
        // next to an exocyclic double bond (`s/c1=N\C`), and the bond is still
        // aromatic, as RDKit and Daylight read it.
        let aromatic_pair = self.aromatic_atoms.contains(&a) && self.aromatic_atoms.contains(&b);
        let kind = bond.or_else(|| aromatic_pair.then_some(BondKind::Aromatic));

        let mut props = Props::new();
        if let Some(kind) = kind {
            let class = if aromatic_pair && bond_stereo::is_directional(kind) {
                BondKind::Aromatic
            } else {
                kind
            };
            props.set(keys::BOND_TYPE, class.bond_type());
            props.set(keys::BOND_NUMBER, class.bond_number());
            // `kind` is the character in the direction `a` → `b`, which is the
            // direction `add_bond` stores as endpoint order.
            if let Some(label) = bond_stereo::label_along(kind, a, b, [a, b]) {
                props.set(STEREO, label);
            }
        }

        self.mol
            .add_bond(a, b, props)
            .map_err(|e| self.build_error(&e, self.ir.span))?;
        Ok(())
    }

    /// Wrap a graph-write failure as [`SmilesErrorKind::Build`] at `span`.
    ///
    /// Every write this builder makes is to a node or relation it has just
    /// created, with a key and a value the grammar fixes, so a failure is an
    /// internal invariant of the builder rather than anything the input said.
    /// Reporting it by value is what keeps the walk free of discarded
    /// `Result`s: a silently dropped write would leave an `Atomistic` missing
    /// a component the conversion promised to set, and no caller would learn.
    /// The input text is not available at this stage, so the error carries the
    /// span alone.
    fn build_error(&self, e: &MolRsError, span: Span) -> SmilesError {
        SmilesError::new(
            SmilesErrorKind::Build(e.to_string()),
            span,
            "",
            Notation::Smiles,
        )
    }

    fn handle_ring_closure(
        &mut self,
        current: NodeId,
        rnum: u16,
        bond: Option<BondKind>,
        span: Span,
    ) -> Result<(), SmilesError> {
        if let Some(pending) = self.open_rings.remove(&rnum) {
            // Close the ring: bond `pending.atom` ↔ `current`.
            // Use the bond type from whichever side specified one
            // (the opener or the closer). If both specified, they must agree.
            let effective_bond = match agreed_ring_bond(pending.bond, bond) {
                Ok(kind) => kind,
                Err(()) => {
                    return Err(SmilesError::new(
                        SmilesErrorKind::RingBondConflict { rnum },
                        span,
                        "",
                        Notation::Smiles,
                    ));
                }
            };
            self.add_bond(pending.atom, current, effective_bond)?;
            self.resolve_ring(pending.atom, rnum, current);
            self.resolve_ring(current, rnum, pending.atom);
        } else {
            // Open a new ring closure.
            self.open_rings.insert(
                rnum,
                PendingRing {
                    atom: current,
                    bond,
                    span,
                },
            );
        }
        Ok(())
    }

    /// The from-atom leads the OpenSMILES order. `insert` keeps it first if a
    /// slot was already noted; a second call would duplicate it.
    fn note_from(&mut self, id: NodeId, from: NodeId) {
        let Some(site) = self.chiral.get_mut(&id) else {
            return;
        };
        if site.has_from {
            return;
        }
        site.has_from = true;
        site.slots.insert(0, (HeavySlot::Atom(from), 0));
    }

    /// Append one written heavy neighbor. No-op when `id` carries no `@`.
    fn note_heavy(&mut self, id: NodeId, slot: HeavySlot, position: usize) {
        let Some(site) = self.chiral.get_mut(&id) else {
            return;
        };
        site.slots.push((slot, position));
    }

    /// Replace the first still-open digit `rnum` on `id` with `partner`.
    fn resolve_ring(&mut self, id: NodeId, rnum: u16, partner: NodeId) {
        let Some(site) = self.chiral.get_mut(&id) else {
            return;
        };
        for (slot, _) in &mut site.slots {
            if let HeavySlot::Ring(open) = slot
                && *open == rnum
            {
                *slot = HeavySlot::Atom(partner);
                return;
            }
        }
    }

    /// Store each centre's `@` / `@@` as `"CW"` / `"CCW"` against the
    /// reference order. A digit that never closed, or a substituent count
    /// that is not the reference four, stores nothing: there is no permutation
    /// to apply, and the written clock would not name these substituents.
    fn commit_chirality(&mut self) -> Result<(), SmilesError> {
        let sites = std::mem::take(&mut self.chiral);
        for (id, site) in sites {
            let Some(stored) = self.reference_chirality(id, &site) else {
                if site
                    .slots
                    .iter()
                    .any(|(slot, _)| matches!(slot, HeavySlot::Descriptor(_)))
                {
                    return Err(SmilesError::new(
                        SmilesErrorKind::Build(
                            "declared descriptor-anchor chirality needs four substituents"
                                .to_owned(),
                        ),
                        site.span,
                        "",
                        Notation::Smiles,
                    ));
                }
                continue;
            };
            let label = match stored {
                Chirality::Clockwise => "CW",
                Chirality::CounterClockwise => "CCW",
            };
            self.mol
                .set_atom(id, STEREO, label)
                .map_err(|e| self.build_error(&e, site.span))?;
        }
        Ok(())
    }

    fn reference_chirality(&self, id: NodeId, site: &ChiralSite) -> Option<Chirality> {
        if site
            .slots
            .iter()
            .any(|(slot, _)| matches!(slot, HeavySlot::Descriptor(_)))
        {
            let mut written = site.slots.clone();
            written.sort_by_key(|(_, position)| *position);
            let mut written: Vec<_> = written.into_iter().map(|(slot, _)| slot).collect();
            let mut reference: Vec<_> = self
                .mol
                .neighbors(id, NeighborKinds::BONDS)
                .map(|(neighbor, _)| HeavySlot::Atom(neighbor))
                .collect();
            reference.extend(
                self.descriptors
                    .iter()
                    .enumerate()
                    .filter(|(_, (anchor, _))| *anchor == id)
                    .map(|(index, _)| HeavySlot::Descriptor(index)),
            );
            let h = implicit_hydrogens(&self.mol, id);
            if h == 1 {
                written.insert(usize::from(site.has_from), HeavySlot::Hydrogen);
                reference.insert(0, HeavySlot::Hydrogen);
            }
            let (Ok(written), Ok(reference)) = (
                <[HeavySlot; 4]>::try_from(written),
                <[HeavySlot; 4]>::try_from(reference),
            ) else {
                return None;
            };
            return chirality_in(site.written, &written, &reference);
        }
        let mut heavy = Vec::with_capacity(site.slots.len());
        for (slot, _) in &site.slots {
            match slot {
                HeavySlot::Atom(atom) => heavy.push(*atom),
                HeavySlot::Ring(_) | HeavySlot::Descriptor(_) | HeavySlot::Hydrogen => return None,
            }
        }
        let reference = tetrahedral_reference(&self.mol, id)?;
        let written_order = opensmiles_order(site.has_from, &heavy, reference[0])?;
        chirality_in(site.written, &written_order, &reference)
    }

    /// One bond-stereo fact. Contradictory wedges are refused before any
    /// label is rewritten. A simple alkene then stores `E` / `Z` on the double
    /// bond and clears the slashes those ends carried.
    fn settle_bond_stereo(&mut self) -> Result<(), SmilesError> {
        // A mark may belong to an alkene on either side. Delay a same-side
        // conflict until those neighbouring geometries have been resolved.
        let mut writes = Vec::new();
        let mut clears = Vec::new();
        let mut shared = Vec::new();
        let span = self.ir.span;
        let conflict = || {
            SmilesError::new(
                SmilesErrorKind::BondStereoConflict,
                span,
                "",
                Notation::Smiles,
            )
        };
        for (bid, bond) in self.mol.bonds() {
            if self.mol.bond_type(bid).expect("a live bond") != BondOrder::Double {
                continue;
            }
            let [a, b] = [bond.nodes[0], bond.nodes[1]];
            let Some(left) = alkene_sites(&self.mol, a, b) else {
                continue;
            };
            let Some(right) = alkene_sites(&self.mol, b, a) else {
                continue;
            };
            let Some(up_a) = reference_up(&self.mol, a, &left) else {
                continue;
            };
            let Some(up_b) = reference_up(&self.mol, b, &right) else {
                continue;
            };
            let mut disputed = false;
            for (end, sites) in [(a, left), (b, right)] {
                let mut seen = [None; 2];
                for x in sites {
                    let Some(up) = up_from_carbon(&self.mol, end, x) else {
                        continue;
                    };
                    if let Some(y) = seen[usize::from(up)].replace(x) {
                        if !other_double(&self.mol, x, end) || !other_double(&self.mol, y, end) {
                            return Err(conflict());
                        }
                        disputed = true;
                        shared.push((end, x, y));
                    }
                }
            }
            if disputed {
                continue;
            }
            writes.push((bid, if up_a == up_b { "Z" } else { "E" }));
            for end in [a, b] {
                let partner = if end == a { b } else { a };
                for (neighbor, sid) in self.mol.neighbors(end, NeighborKinds::BONDS) {
                    if neighbor == partner {
                        continue;
                    }
                    if up_from_carbon(&self.mol, end, neighbor).is_some() {
                        clears.push(sid);
                    }
                }
            }
        }
        for bid in clears {
            self.mol
                .clear_bond(bid, STEREO)
                .map_err(|e| self.build_error(&e, self.ir.span))?;
        }
        for (bid, label) in writes {
            self.mol
                .set_bond(bid, STEREO, label)
                .map_err(|e| self.build_error(&e, self.ir.span))?;
        }
        for (end, x, y) in shared {
            if up_from_carbon(&self.mol, end, x).is_some()
                || up_from_carbon(&self.mol, end, y).is_some()
                || !crate::perceive::interchangeable(&self.mol, end, x, y)
            {
                return Err(conflict());
            }
        }
        Ok(())
    }

    fn close_rings(&self) -> Result<(), SmilesError> {
        if let Some((&rnum, pending)) = self.open_rings.iter().next() {
            return Err(SmilesError::new(
                SmilesErrorKind::UnmatchedRingClosure(rnum),
                pending.span,
                "",
                Notation::Smiles,
            ));
        }
        Ok(())
    }
}

/// The species half of an atom's bag: the atomic number (`0` for the wildcard,
/// `element == None`), the mass [`Builder::add_atom_node`] states for it, and
/// the aromatic marker when the notation wrote the atom aromatic.
fn species_props(element: Option<Element>, isotope: Option<u16>, aromatic: bool) -> Props {
    let mut props = match element {
        Some(element) => Props::new().with(keys::ATOMIC_NUMBER, element).with(
            keys::MASS,
            isotope.map_or(f64::from(element.atomic_mass()), f64::from),
        ),
        None => Props::new().with(keys::ATOMIC_NUMBER, WILDCARD_Z),
    };
    if aromatic {
        props.set(IS_AROMATIC, true);
    }
    props
}

// ==========================================================================
// Tests
// ==========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::smiles::SmilesIr;
    use molrs::core::PropValue;

    fn smiles_to_mol(input: &str) -> Atomistic {
        let ir = SmilesIr::parse(input).unwrap();
        ir.to_atomistic()
            .unwrap_or_else(|e| panic!("to_atomistic({input:?}) failed: {e}"))
    }

    // -- basic molecules ----------------------------------------------------

    #[test]
    fn test_single_atom() {
        let mol = smiles_to_mol("C");
        assert_eq!(mol.n_atoms(), 1);
        assert_eq!(mol.n_bonds(), 0);
        let (_, atom) = mol.atoms().next().unwrap();
        assert_eq!(atom.atomic_number(), Some(6));
        assert!(
            !atom.contains_key(keys::ELEMENT),
            "the builder writes the species as Z, never as a symbol"
        );
    }

    #[test]
    fn test_ethane() {
        let mol = smiles_to_mol("CC");
        assert_eq!(mol.n_atoms(), 2);
        assert_eq!(mol.n_bonds(), 1);
    }

    #[test]
    fn test_ethanol() {
        let mol = smiles_to_mol("CCO");
        assert_eq!(mol.n_atoms(), 3);
        assert_eq!(mol.n_bonds(), 2);
    }

    // -- bond orders --------------------------------------------------------

    #[test]
    fn test_double_bond() {
        let mol = smiles_to_mol("C=O");
        assert_eq!(mol.n_atoms(), 2);
        assert_eq!(mol.n_bonds(), 1);
        let (_, bond) = mol.bonds().next().unwrap();
        assert_eq!(bond.props.get(keys::BOND_TYPE), Some(&PropValue::Int(2)));
        assert_eq!(bond.props.get(keys::BOND_NUMBER), Some(&PropValue::Int(2)));
    }

    #[test]
    fn test_triple_bond() {
        let mol = smiles_to_mol("C#N");
        let (_, bond) = mol.bonds().next().unwrap();
        assert_eq!(bond.props.get(keys::BOND_TYPE), Some(&PropValue::Int(3)));
        assert_eq!(bond.props.get(keys::BOND_NUMBER), Some(&PropValue::Int(3)));
    }

    // -- branches -----------------------------------------------------------

    #[test]
    fn test_branch_isobutane() {
        // isobutane: CC(C)C
        let mol = smiles_to_mol("CC(C)C");
        assert_eq!(mol.n_atoms(), 4);
        assert_eq!(mol.n_bonds(), 3);
    }

    #[test]
    fn test_acetic_acid() {
        // CC(=O)O
        let mol = smiles_to_mol("CC(=O)O");
        assert_eq!(mol.n_atoms(), 4);
        assert_eq!(mol.n_bonds(), 3);
    }

    // -- ring closures ------------------------------------------------------

    #[test]
    fn test_cyclohexane() {
        let mol = smiles_to_mol("C1CCCCC1");
        assert_eq!(mol.n_atoms(), 6);
        assert_eq!(mol.n_bonds(), 6); // 5 chain + 1 ring closure
    }

    #[test]
    fn test_benzene() {
        let mol = smiles_to_mol("c1ccccc1");
        assert_eq!(mol.n_atoms(), 6);
        assert_eq!(mol.n_bonds(), 6);
        // Check aromatic flag
        let (_, atom) = mol.atoms().next().unwrap();
        assert_eq!(atom.get(IS_AROMATIC), Some(&PropValue::Bool(true)));
    }

    #[test]
    fn test_aromatic_element_symbol_is_canonical() {
        // The lowercase `c` of the organic aromatic subset is *notation*, not an
        // element symbol: it is carbon, Z = 6.
        let mol = smiles_to_mol("c1ccccc1");
        for (_, atom) in mol.atoms() {
            assert_eq!(atom.atomic_number(), Some(6));
        }
    }

    #[test]
    fn test_aromatic_bracket_element_symbol_is_canonical() {
        // Pyrrole — the bracket `[nH]` must land as nitrogen, flagged aromatic.
        let mol = smiles_to_mol("c1cc[nH]c1");
        let species: Vec<Option<u8>> = mol.atoms().map(|(_, a)| a.atomic_number()).collect();
        assert_eq!(species, [Some(6), Some(6), Some(6), Some(7), Some(6)]);
        for (_, atom) in mol.atoms() {
            assert_eq!(atom.get(IS_AROMATIC), Some(&PropValue::Bool(true)));
        }
    }

    #[test]
    fn test_implicit_aromatic_bond_gets_the_aromatic_class() {
        // A bond written without a symbol between two aromatic atoms *is* an
        // aromatic bond (Daylight rule) — order 1.5, not the single-bond default.
        let mol = smiles_to_mol("c1ccccc1");
        for (_, bond) in mol.bonds() {
            // The notation declares the class; it declares no Kekulé phase, so
            // the localized number stays unknown until standardization.
            assert_eq!(bond.props.get(keys::BOND_TYPE), Some(&PropValue::Int(4)));
            assert_eq!(bond.props.get(keys::BOND_NUMBER), Some(&PropValue::Int(0)));
        }
    }

    #[test]
    fn test_a_directional_bond_between_aromatic_atoms_stays_aromatic() {
        // The `/` orients the ring bond s-c next to the exocyclic C=N; it does not
        // make that ring bond single.
        let mol = smiles_to_mol("Cn1ccs/c1=N\\C");
        let aromatic = mol
            .bonds()
            .filter(|(_, bond)| bond.props.get(keys::BOND_TYPE) == Some(&PropValue::Int(4)))
            .count();
        assert_eq!(aromatic, 5);
    }

    #[test]
    fn test_aromatic_smarts_discriminates_ring_from_chain() {
        // The markers exist so SMARTS can tell an aromatic ring from a
        // saturated one: `c` must match benzene and `C` must not, and the
        // reverse for cyclohexane.
        use crate::perceive::smarts::{MatchOptions, SmartsPattern};

        let n_matches = |pattern: &str, smiles: &str| {
            SmartsPattern::parse(pattern)
                .expect("parse SMARTS")
                .find(&smiles_to_mol(smiles), MatchOptions::default())
                .len()
        };

        assert_eq!(n_matches("[c]", "c1ccccc1"), 6, "benzene is aromatic");
        assert_eq!(n_matches("[C]", "c1ccccc1"), 0, "benzene is not aliphatic");
        assert_eq!(n_matches("[C]", "C1CCCCC1"), 6, "cyclohexane is aliphatic");
        assert_eq!(
            n_matches("[c]", "C1CCCCC1"),
            0,
            "cyclohexane is not aromatic"
        );
    }

    #[test]
    fn test_bond_from_aromatic_to_aliphatic_is_not_aromatic() {
        // Toluene: the ring→methyl bond has one aliphatic end, so it stays single.
        let mol = smiles_to_mol("Cc1ccccc1");
        let n_aromatic = mol
            .bonds()
            .filter(|(_, b)| b.props.get(keys::BOND_TYPE) == Some(&PropValue::Int(4)))
            .count();
        assert_eq!(n_aromatic, 6, "only the 6 ring bonds are aromatic");
    }

    #[test]
    fn test_aliphatic_bond_does_not_get_the_aromatic_class() {
        let mol = smiles_to_mol("CC");
        let (_, bond) = mol.bonds().next().unwrap();
        assert_ne!(bond.props.get(keys::BOND_TYPE), Some(&PropValue::Int(4)));
    }

    #[test]
    fn test_bracket_atom_records_exact_hydrogen_count() {
        // In a bracket atom the H count is *exact* — an omitted count means zero,
        // it does not mean "fill the valence".
        let mol = smiles_to_mol("[C]");
        let (_, atom) = mol.atoms().next().unwrap();
        assert_eq!(atom.get(H_COUNT), Some(&PropValue::Int(0)));
    }

    #[test]
    fn test_two_digit_ring() {
        let mol = smiles_to_mol("C%12CCCCC%12");
        assert_eq!(mol.n_atoms(), 6);
        assert_eq!(mol.n_bonds(), 6);
    }

    // -- bracket atoms with properties --------------------------------------

    #[test]
    fn test_isotope() {
        let mol = smiles_to_mol("[13CH4]");
        assert_eq!(mol.n_atoms(), 1);
        let (_, atom) = mol.atoms().next().unwrap();
        assert_eq!(atom.get(ISOTOPE), Some(&PropValue::Int(13)));
        assert_eq!(atom.get(H_COUNT), Some(&PropValue::Int(4)));
    }

    #[test]
    fn test_charge() {
        let mol = smiles_to_mol("[Fe+2]");
        let (_, atom) = mol.atoms().next().unwrap();
        assert_eq!(atom.atomic_number(), Some(26));
        assert_eq!(atom.get(keys::FORMAL_CHARGE), Some(&PropValue::Int(2)));
    }

    #[test]
    fn test_negative_charge() {
        let mol = smiles_to_mol("[O-]");
        let (_, atom) = mol.atoms().next().unwrap();
        assert_eq!(atom.get(keys::FORMAL_CHARGE), Some(&PropValue::Int(-1)));
    }

    #[test]
    fn test_chirality() {
        let mol = smiles_to_mol("[C@@H](F)(Cl)Br");
        assert_eq!(mol.n_atoms(), 4); // C, F, Cl, Br (H is in h_count)
        let atoms: Vec<_> = mol.atoms().collect();
        let c_atom = &atoms
            .iter()
            .find(|(_, a)| a.atomic_number() == Some(6))
            .unwrap()
            .1;
        assert_eq!(c_atom.get_str(STEREO), Some("CW"));
    }

    #[test]
    fn test_atom_class() {
        let mol = smiles_to_mol("[CH3:1]");
        let (_, atom) = mol.atoms().next().unwrap();
        // The atom class is the schema's atom map, an unsigned integer.
        assert_eq!(atom.get(keys::ATOM_MAP), Some(&PropValue::Int(1)));
    }

    // -- mass ---------------------------------------------------------------
    //
    // The expected mass of an element atom is read from molrs's own `Element`
    // table (the source of truth, `.claude/specs/assembly-03-template.md`
    // § Domain basis); an explicit isotope writes its mass number A. No
    // external program produced any value here.

    /// The standard atomic weight of `symbol` from the `Element` table, as
    /// the `f64` a mass prop stores.
    fn table_mass(symbol: &str) -> f64 {
        f64::from(
            molrs::core::Element::by_symbol(symbol)
                .unwrap_or_else(|| panic!("{symbol:?} is not in the Element table"))
                .atomic_mass(),
        )
    }

    #[test]
    fn test_element_atoms_carry_their_table_mass() {
        let mol = smiles_to_mol("CCO");
        let masses: Vec<(Option<u8>, Option<f64>)> = mol
            .atoms()
            .map(|(_, a)| (a.atomic_number(), a.get_f64(molrs::core::keys::MASS)))
            .collect();
        let expected = [("C", 6), ("C", 6), ("O", 8)];
        assert_eq!(masses.len(), expected.len());
        for ((z, mass), (element, want_z)) in masses.iter().zip(expected) {
            assert_eq!(*z, Some(want_z), "{element}");
            let mass = mass.unwrap_or_else(|| panic!("{element} atom carries no mass"));
            assert!(
                (mass - table_mass(element)).abs() < 1e-12,
                "{element}: mass {mass} != table {}",
                table_mass(element)
            );
        }
    }

    #[test]
    fn test_isotope_atom_carries_its_mass_number() {
        let mol = smiles_to_mol("[13CH4]");
        let (_, atom) = mol.atoms().next().unwrap();
        let mass = atom
            .get_f64(molrs::core::keys::MASS)
            .expect("an isotope atom carries a mass");
        assert!((mass - 13.0).abs() < 1e-12, "mass {mass} != 13.0");
    }

    #[test]
    fn test_wildcard_atom_carries_no_mass() {
        let mol = smiles_to_mol("*C");
        let atoms: Vec<_> = mol.atoms().map(|(_, a)| a).collect();
        assert_eq!(atoms.len(), 2);
        assert_eq!(atoms[0].atomic_number(), Some(WILDCARD_Z));
        assert!(
            !atoms[0].contains_key(molrs::core::keys::MASS),
            "the wildcard has no element, hence no mass"
        );
        assert_eq!(atoms[1].atomic_number(), Some(6));
        let mass = atoms[1]
            .get_f64(molrs::core::keys::MASS)
            .expect("the carbon carries a mass");
        assert!((mass - table_mass("C")).abs() < 1e-12);
    }

    // -- disconnected components --------------------------------------------

    #[test]
    fn test_salt() {
        let mol = smiles_to_mol("[Na+].[Cl-]");
        assert_eq!(mol.n_atoms(), 2);
        assert_eq!(mol.n_bonds(), 0); // disconnected
    }

    // -- directional bonds --------------------------------------------------

    #[test]
    fn test_cis_trans() {
        let mol = smiles_to_mol("F/C=C/F");
        assert_eq!(mol.n_atoms(), 4);
        assert_eq!(mol.n_bonds(), 3);
    }

    /// `"up"` / `"down"` on the bond between the atoms created at these two
    /// positions in the string.
    fn directional_label(mol: &Atomistic, left: usize, right: usize) -> &'static str {
        let ids: Vec<NodeId> = mol.atoms().map(|(id, _)| id).collect();
        let (a, b) = (ids[left], ids[right]);
        for (_, rel) in mol.bonds() {
            let joins = rel.nodes.len() == 2
                && ((rel.nodes[0] == a && rel.nodes[1] == b)
                    || (rel.nodes[0] == b && rel.nodes[1] == a));
            if !joins {
                continue;
            }
            return match rel.props.get_str(STEREO) {
                Some("up") => "up",
                Some("down") => "down",
                other => panic!("bond stereo {other:?}"),
            };
        }
        panic!("no bond between atoms {left} and {right}");
    }

    fn double_bond_geometry(mol: &Atomistic) -> &'static str {
        let mut found = None;
        for (_, rel) in mol.bonds() {
            let label = match rel.props.get_str(STEREO) {
                Some("E") => "E",
                Some("Z") => "Z",
                Some("up" | "down") => panic!("a slash survived next to E/Z"),
                _ => continue,
            };
            assert!(found.is_none(), "two double-bond geometries");
            found = Some(label);
        }
        found.expect("no E/Z on the double bond")
    }

    #[test]
    fn a_simple_alkene_is_stored_as_geometry() {
        assert_eq!(double_bond_geometry(&smiles_to_mol("F/C=C/F")), "E");
        assert_eq!(double_bond_geometry(&smiles_to_mol("C(\\F)=C/F")), "E");
        assert_eq!(double_bond_geometry(&smiles_to_mol("C(/F)=C/F")), "Z");
        assert_eq!(double_bond_geometry(&smiles_to_mol("F/C=C\\F")), "Z");
    }

    #[test]
    fn flanking_directions_do_not_label_a_four_coordinate_end() {
        // The N=N and C=C consume the slashes. P has three other
        // neighbours, so those marks cannot also specify N=P geometry.
        for (s, expected) in [
            (r"C/N=N\N=P(/C=C\Cl)(N)N", ["Z", "Z"]),
            ("F/C=C/P(=N/N=C/F)(N)O", ["E", "E"]),
        ] {
            let mol = smiles_to_mol(s);
            let labels = mol
                .bonds()
                .filter_map(|(_, b)| b.props.get_str(STEREO).map(str::to_owned))
                .collect::<Vec<_>>();
            assert_eq!(labels, expected, "{s}");
            let expanded = crate::perceive::add_hydrogens(&mol).unwrap();
            let labels = expanded
                .bonds()
                .filter_map(|(_, b)| b.props.get_str(STEREO).map(str::to_owned))
                .collect::<Vec<_>>();
            assert_eq!(labels, expected, "{s}");
        }
    }

    #[test]
    fn directions_beside_a_nonplanar_end_stay_available() {
        for s in ["C/N=P(/C)(N)O", "C/N=[PH](/C)O", "C/N=[SH]/C"] {
            let mol = smiles_to_mol(s);
            assert_eq!(directional_label(&mol, 0, 1), "up");
            assert_eq!(directional_label(&mol, 2, 3), "up");
        }
        // The two alkenyl arms need not be interchangeable at P.
        let mol = smiles_to_mol(r"C/N=N\N=P(/C=C\Cl)(/C=C\Br)F");
        let labels = mol
            .bonds()
            .filter_map(|(_, b)| b.props.get_str(STEREO).map(str::to_owned))
            .collect::<Vec<_>>();
        assert_eq!(labels, ["Z", "Z", "Z"]);
    }

    #[test]
    fn directional_marks_shared_by_equivalent_alkenyl_arms() {
        // Both alkenes are Z. Their shared imine carbon bears equivalent
        // branches, so the central C=N has no geometry of its own.
        let s = r"C/C=C\C(/C=C\C)=N/N=C/F";
        let mol = smiles_to_mol(s);
        let labels = mol
            .bonds()
            .filter_map(|(_, b)| b.props.get_str(STEREO).map(str::to_owned))
            .collect::<Vec<_>>();
        assert_eq!(labels, ["Z", "Z", "E"]);
        // A different configuration, isotope or constitution prevents the swap.
        for arm in [r"/C=C/C", r"/C=C\[13CH3]", r"/C=C\F"] {
            let s = format!(r"C/C=C\C({arm})=N/N=C/F");
            let err = SmilesIr::parse(&s).unwrap().to_atomistic().unwrap_err();
            assert!(matches!(err.kind, SmilesErrorKind::BondStereoConflict));
        }
    }

    #[test]
    fn two_substituents_on_the_same_side_conflict() {
        let err = SmilesIr::parse("C(/F)(/Cl)=C/F")
            .unwrap()
            .to_atomistic()
            .unwrap_err();
        assert!(matches!(err.kind, SmilesErrorKind::BondStereoConflict));
    }

    #[test]
    fn marks_beside_a_carbonyl_belong_to_the_alkenes_around_it() {
        // RDKit's own output (THEMol hessian@1): C4 is the carbonyl carbon of an
        // enone; its `\` and `/` set the C2=C3 and N6=c7 geometries, not C4=O5.
        let smiles = "[C:1](/[C:2](=[C:3](\\[C:4](=[O:5])/[N:6]=[c:7]1/[c:8]([H:19])[c:9]([C:10]([H:20])\
                      ([H:21])[H:22])[c:11]([H:23])[c:12]([H:24])[n:13]1[H:25])[H:18])[H:17])([H:14])\
                      ([H:15])[H:16]";
        let compact: String = smiles.split_whitespace().collect();
        assert!(SmilesIr::parse(&compact).unwrap().to_atomistic().is_ok());
    }

    #[test]
    fn marks_beside_an_unspecified_terminal_alkene_belong_to_its_neighbours() {
        // THEMol mbis@1: C1=C2 is a terminal =CH2 with no mark on either H; the
        // two `/` on C2 set the C3=C4 and C6=C8 geometries.
        let smiles = "[C:1](=[C:2](/[C:3](=[C:4](/[C:5]([H:17])([H:18])[H:19])[H:16])[H:15])\
                      /[C:6]([C:7]([H:20])([H:21])[H:22])=[C:8]([C:9](/[C:10]([H:24])([H:25])[H:26])\
                      =[C:11](/[C:12]([H:28])([H:29])[H:30])[H:27])\\[H:23])([H:13])[H:14]";
        assert!(SmilesIr::parse(smiles).unwrap().to_atomistic().is_ok());
    }

    #[test]
    fn opposite_ring_characters_are_one_direction() {
        // `/` on the opener and `\` on the closer are the same direction.
        // A character only on the closer is closer → opener, so it flips.
        let both = smiles_to_mol("C/1CCCC\\1");
        assert_eq!(both.n_bonds(), 5);
        assert_eq!(directional_label(&both, 0, 4), "up");
        let closer_only = smiles_to_mol("C1CCCC/1");
        assert_eq!(directional_label(&closer_only, 0, 4), "down");
        let opener_only = smiles_to_mol("C/1CCCC1");
        assert_eq!(directional_label(&opener_only, 0, 4), "up");

        // Each carbon has one double bond, so the slashes become E/Z and the
        // ring single does not keep a direction of its own.
        let spec = smiles_to_mol("C/1=C/C=C\\C=C/C=C\\1");
        assert_eq!(spec.n_atoms(), 8);
        let mut geometry = 0;
        let mut slash = 0;
        for (_, rel) in spec.bonds() {
            match rel.props.get_str(STEREO) {
                Some("E" | "Z") => geometry += 1,
                Some("up" | "down") => slash += 1,
                _ => {}
            }
        }
        assert_eq!(geometry, 4);
        assert_eq!(slash, 0);
    }

    #[test]
    fn the_same_directional_character_on_both_ring_digits_conflicts() {
        let err = SmilesIr::parse("C/1CCCC/1")
            .unwrap()
            .to_atomistic()
            .unwrap_err();
        assert!(matches!(
            err.kind,
            SmilesErrorKind::RingBondConflict { rnum: 1 }
        ));
    }

    #[test]
    fn non_directional_ring_bonds_still_have_to_agree() {
        let mol = smiles_to_mol("C=1CCCC=1");
        assert_eq!(mol.n_bonds(), 5);
        let err = SmilesIr::parse("C=1CCCC#1")
            .unwrap()
            .to_atomistic()
            .unwrap_err();
        assert!(matches!(
            err.kind,
            SmilesErrorKind::RingBondConflict { rnum: 1 }
        ));
    }

    // -- real molecules -----------------------------------------------------

    #[test]
    fn test_caffeine() {
        let mol = smiles_to_mol("Cn1cnc2c1c(=O)n(c(=O)n2C)C");
        assert!(mol.n_atoms() >= 14);
    }

    #[test]
    fn test_aspirin() {
        let mol = smiles_to_mol("CC(=O)Oc1ccccc1C(=O)O");
        assert!(mol.n_atoms() >= 13);
    }

    // -- error cases --------------------------------------------------------

    /// Hand-built IR for `CCCC1` — a chain of four carbons whose last element
    /// is a ring digit that never closes.
    ///
    /// The parser refuses an unmatched ring closure itself, so this unit can
    /// only be reached with an IR built directly.
    fn unmatched_ring_ir() -> SmilesIr {
        fn carbon(start: usize) -> AtomNode {
            AtomNode {
                spec: AtomSpec::Organic {
                    symbol: "C".to_owned(),
                    aromatic: false,
                },
                span: Span::new(start, start + 1),
                descriptors: Vec::new(),
            }
        }

        SmilesIr {
            components: vec![Chain {
                head: carbon(0),
                tail: vec![
                    ChainElement::BondedAtom {
                        bond: None,
                        atom: carbon(1),
                    },
                    ChainElement::BondedAtom {
                        bond: None,
                        atom: carbon(2),
                    },
                    ChainElement::BondedAtom {
                        bond: None,
                        atom: carbon(3),
                    },
                    ChainElement::RingClosure {
                        bond: None,
                        rnum: 1,
                        span: Span::new(4, 5),
                    },
                ],
            }],
            span: Span::new(0, 5),
        }
    }

    #[test]
    fn test_unmatched_ring() {
        let ir = unmatched_ring_ir();
        let err = ir.to_atomistic().unwrap_err();
        assert!(matches!(err.kind, SmilesErrorKind::UnmatchedRingClosure(1)));
    }

    #[test]
    fn test_smarts_query_rejected() {
        let ir = crate::line_notation::parser::parse_smarts("[!C]").unwrap();
        let err = ir.to_atomistic();
        assert!(err.is_err());
    }

    // -- fragment dialect: bonding descriptors ------------------------------

    fn fragment_to_mol(input: &str) -> (Atomistic, Vec<(NodeId, BondingDescriptor)>) {
        let ir =
            FragmentIr::new(crate::line_notation::parser::parse_fragment_smiles(input).unwrap());
        ir.to_atomistic()
            .unwrap_or_else(|e| panic!("FragmentIr::to_atomistic({input:?}) failed: {e}"))
    }

    /// Atom ids in the order the walker created them.
    fn atom_ids(mol: &Atomistic) -> Vec<NodeId> {
        mol.atoms().map(|(id, _)| id).collect()
    }

    /// Atomic numbers in creation order.
    fn atomic_numbers(mol: &Atomistic) -> Vec<Option<u8>> {
        mol.atoms().map(|(_, a)| a.atomic_number()).collect()
    }

    /// Declared bond class (`bond_type`, `bond_number`) in creation order.
    fn bond_classes(mol: &Atomistic) -> Vec<(Option<PropValue>, Option<PropValue>)> {
        mol.bonds()
            .map(|(_, b)| {
                (
                    b.props.get(keys::BOND_TYPE).cloned(),
                    b.props.get(keys::BOND_NUMBER).cloned(),
                )
            })
            .collect()
    }

    #[test]
    fn test_to_atomistic_rejects_a_descriptor_bearing_ir() {
        // The plain entry point routes the caller instead of silently dropping
        // the descriptors the fragment dialect parsed.
        let fragment = SmilesIr::from_fragment("[$]COC[$]").unwrap();
        let err = fragment.ir().to_atomistic().unwrap_err();
        assert!(matches!(
            err.kind,
            SmilesErrorKind::DescriptorsUnconvertible
        ));
    }

    #[test]
    fn test_fragment_to_atomistic_builds_the_heavy_atom_graph() {
        // `[$]COC[$]` is three heavy atoms and two bonds; descriptors are not
        // atoms and add neither.
        let (mol, _) = fragment_to_mol("[$]COC[$]");
        assert_eq!(mol.n_atoms(), 3);
        assert_eq!(mol.n_bonds(), 2);
    }

    #[test]
    fn test_fragment_to_atomistic_maps_each_descriptor_to_its_atom() {
        // R4.2: the leading `$` binds to the first carbon, the trailing one to
        // the last, and the map lists them in that (visit) order.
        let (mol, ports) = fragment_to_mol("[$]COC[$]");
        let ids = atom_ids(&mol);
        assert_eq!(ports.len(), 2);
        assert_eq!(
            (ports[0].0, ports[0].1.kind),
            (ids[0], DescriptorKind::Symmetric)
        );
        assert_eq!(
            (ports[1].0, ports[1].1.kind),
            (ids[2], DescriptorKind::Symmetric)
        );
    }

    #[test]
    fn test_fragment_to_atomistic_keeps_per_atom_descriptor_order() {
        // R4.3: atom 0 carries `[>]` then `[$1]` in written order, so the map
        // emits both before moving on to the next atom's descriptors.
        let (mol, ports) = fragment_to_mol("[>][$1]COC[<]");
        let ids = atom_ids(&mol);
        assert_eq!(ports.len(), 3);
        assert_eq!(
            (ports[0].0, ports[0].1.kind, ports[0].1.label.as_str()),
            (ids[0], DescriptorKind::Right, "")
        );
        assert_eq!(
            (ports[1].0, ports[1].1.kind, ports[1].1.label.as_str()),
            (ids[0], DescriptorKind::Symmetric, "1")
        );
        assert_eq!(
            (ports[2].0, ports[2].1.kind, ports[2].1.label.as_str()),
            (ids[2], DescriptorKind::Left, "")
        );
    }

    #[test]
    fn test_fragment_to_atomistic_map_follows_the_atom_descriptor_list() {
        // `C([$]O)[>]`: `(` is not a node, so the branch's leading `$` and the
        // trailing `>` both anchor on the first carbon; the map keeps that
        // atom's list order, `$` before `>`.
        let (mol, ports) = fragment_to_mol("C([$]O)[>]");
        let ids = atom_ids(&mol);
        assert_eq!(ports.len(), 2);
        assert_eq!(
            (ports[0].0, ports[0].1.kind),
            (ids[0], DescriptorKind::Symmetric)
        );
        assert_eq!(
            (ports[1].0, ports[1].1.kind),
            (ids[0], DescriptorKind::Right)
        );
    }

    #[test]
    fn test_fragment_to_atomistic_map_is_visit_order_not_text_position() {
        // `C(N[<])[>]`: `<` anchors on the branch nitrogen (atom 1), `>` on the
        // head carbon (atom 0), which the parser folds on after the branch. The
        // walker visits the head before the branch, so the `>` entry comes
        // first — the reverse of the text, where `[<]` precedes `[>]`.
        let (mol, ports) = fragment_to_mol("C(N[<])[>]");
        let ids = atom_ids(&mol);
        assert_eq!(ports.len(), 2);
        assert_eq!(
            (ports[0].0, ports[0].1.kind),
            (ids[0], DescriptorKind::Right)
        );
        assert_eq!(
            (ports[1].0, ports[1].1.kind),
            (ids[1], DescriptorKind::Left)
        );
    }

    #[test]
    fn test_fragment_to_atomistic_matches_to_atomistic_without_descriptors() {
        // One walker behind two entry points: descriptor-free input must give
        // the same graph through either, and an empty map.
        let plain = (SmilesIr::parse("CC(=O)O").unwrap())
            .to_atomistic()
            .unwrap();
        let (fragment, ports) = fragment_to_mol("CC(=O)O");
        assert!(ports.is_empty());
        assert_eq!(fragment.n_atoms(), plain.n_atoms());
        assert_eq!(fragment.n_bonds(), plain.n_bonds());
        assert_eq!(atomic_numbers(&fragment), atomic_numbers(&plain));
        assert_eq!(bond_classes(&fragment), bond_classes(&plain));
    }
}
