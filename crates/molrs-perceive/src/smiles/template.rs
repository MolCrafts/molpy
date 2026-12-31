//! A fragment body as a ported [`Atomistic`]: every bonding descriptor becomes a capping
//! hydrogen and a port. The `CGsmiles` tables of `io::cgsmiles` build theirs here too.

use super::{BondingDescriptor, DescriptorKind, FragmentIr, Span};
use super::{Notation, SmilesError, SmilesErrorKind};
use crate::core::{Atomistic, BondNumber, Element, MolRsError, NodeId, PortKind, keys};

impl FragmentIr {
    /// Build the ported [`Atomistic`] template of one fragment body.
    ///
    /// The single-unit form of [`CgSmilesIr::templates`]: `self` is a body as
    /// [`SmilesIr::from_fragment`](crate::io::smiles::SmilesIr::from_fragment)
    /// reads it (`[<]OCC[>]`), and the result is exactly the template a table
    /// entry with that body builds — heavy atoms, one capping-hydrogen handle
    /// and one port per bonding descriptor, no `frag_id`, no coordinates, no
    /// valence-bearing property written. See [`CgSmilesIr::templates`] for
    /// what a handle is and why nothing else is written.
    ///
    /// A body without descriptors (`CCO`) builds a template with no ports.
    ///
    /// # Errors
    ///
    /// Whatever converting the body raises, unchanged;
    /// [`SmilesErrorKind::InvalidDescriptorOrder`] for a hand-built descriptor
    /// whose bond symbol states no multiplicity; [`SmilesErrorKind::CgBuild`],
    /// spanned at the whole body, when a handle, its bond or a port cannot be
    /// written.
    ///
    /// # Examples
    ///
    /// ```
    /// use molrs::io::smiles::SmilesIr;
    ///
    /// let eo = SmilesIr::from_fragment("[<]OCC[>]")?.to_template()?;
    /// // Three heavy atoms plus one handle per descriptor.
    /// assert_eq!(eo.n_atoms(), 5);
    /// assert_eq!(eo.n_ports(), 2);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn to_template(&self) -> Result<Atomistic, SmilesError> {
        build_template(self, "fragment", self.ir().span)
    }
}

/// The one template conversion: walk the body once, then cap every
/// descriptor it wrote. `context` and `span` locate a build failure.
pub fn build_template(
    ir: &FragmentIr,
    context: &str,
    span: Span,
) -> Result<Atomistic, SmilesError> {
    let (atomistic, descriptors) = ir.to_atomistic()?;
    let sites: Vec<OpenSite<'_>> = descriptors
        .iter()
        .map(|(anchor, descriptor)| OpenSite {
            anchor: *anchor,
            descriptor,
        })
        .collect();
    cap_open_sites(atomistic, &sites, context, span)
}

/// One open valence to cap: the anchor atom and the descriptor written on it.
struct OpenSite<'a> {
    /// The atom the descriptor was written on.
    anchor: NodeId,
    /// The descriptor itself: kind, label and written bond order.
    descriptor: &'a BondingDescriptor,
}

/// Cap every open site of `atomistic` with a hydrogen **handle** and record
/// one port per site, in `sites` order.
///
/// Each handle is a real hydrogen carrying its atomic number and the
/// [`Element`] table's H mass, bonded to the anchor by a single bond; handles are
/// appended in `sites` order, so they follow every atom already present. Each
/// port records the descriptor's kind (R4.3), label (R4.4) and order (R4.5).
/// Handles and their bonds are written first: `Atomistic::add_bond` stamps
/// both bond facts in one call, and `add_port` re-checks that the handle is
/// bonded to its anchor (it accepts a handle of any element), so the bond
/// must exist by then. The graph is edited in place, never copied atom by
/// atom — a copy would drop `h_count`, `formal_charge`, `isotope`,
/// `is_aromatic` and the stereo the SMILES builder declared.
///
/// # Errors
///
/// [`SmilesErrorKind::InvalidDescriptorOrder`] (see [`port_order`]) before
/// anything is written; otherwise [`SmilesErrorKind::CgBuild`], spanned at
/// `span` and prefixed by `context`, when a handle, its bond or a port cannot
/// be written.
fn cap_open_sites(
    mut atomistic: Atomistic,
    sites: &[OpenSite<'_>],
    context: &str,
    span: Span,
) -> Result<Atomistic, SmilesError> {
    let orders = sites
        .iter()
        .map(|site| port_order(site.descriptor, span))
        .collect::<Result<Vec<BondNumber>, SmilesError>>()?;
    let build = |e: MolRsError| cg_build(span, format!("{context}: {e}"));
    let h_mass = f64::from(Element::H.atomic_mass());
    let mut handles = Vec::with_capacity(sites.len());
    for site in sites {
        let handle = atomistic
            .add_atom(crate::props! {
                keys::ATOMIC_NUMBER => Element::H,
                keys::MASS => h_mass,
            })
            .map_err(build)?;
        atomistic
            .add_bond(site.anchor, handle, crate::props! {})
            .map_err(build)?;
        handles.push(handle);
    }
    for ((site, handle), order) in sites.iter().zip(handles).zip(orders) {
        let desc = site.descriptor;
        atomistic
            .add_port(
                site.anchor,
                handle,
                port_kind(desc.kind),
                &desc.label,
                order,
            )
            .map_err(build)?;
    }
    Ok(atomistic)
}

/// The stored port role a written descriptor operator denotes.
///
/// R4.3: the vocabulary is closed and the mapping is 1:1, so the match is
/// exhaustive without a catch-all arm — a fifth operator would have to be
/// handled here rather than silently falling through.
/// [`DescriptorKind::Shared`] (`!`) cannot arrive through
/// `CgSmilesIr::parse`, which refuses the
/// squash operator while reading; its arm is totality, not support.
pub fn port_kind(kind: DescriptorKind) -> PortKind {
    match kind {
        DescriptorKind::Symmetric => PortKind::Symmetric,
        DescriptorKind::Left => PortKind::Left,
        DescriptorKind::Right => PortKind::Right,
        DescriptorKind::Shared => PortKind::Shared,
    }
}

/// The multiplicity a descriptor states for the bond its pairing will form.
///
/// R4.5: a descriptor with no bond symbol beside it means a single bond, and a
/// written symbol means what it says.
///
/// # Errors
///
/// Returns [`SmilesErrorKind::InvalidDescriptorOrder`], spanned at `span` and
/// naming the written kind, for a symbol whose [`BondNumber`] is `Unknown` —
/// today only the aromatic `:`; the directional `/` and `\` and the query
/// kinds map to `Single`, as Daylight reads them. `Ok(BondNumber::Unknown)`
/// is not reachable:
/// an indefinite order must never reach a port, where it would later read as a
/// valence of zero. The parser validates every descriptor it builds, but
/// [`BondingDescriptor`] has public fields and the body converter does not
/// re-validate, so a hand-built value reaches this guard.
pub fn port_order(desc: &BondingDescriptor, span: Span) -> Result<BondNumber, SmilesError> {
    let Some(written) = desc.order else {
        return Ok(BondNumber::Single);
    };
    let order = written.bond_number();
    if order == BondNumber::Unknown {
        return Err(SmilesError::new(
            SmilesErrorKind::InvalidDescriptorOrder(written),
            span,
            "",
            Notation::CgSmiles,
        ));
    }
    Ok(order)
}

/// A reader invariant violated while building from an IR — expanding the
/// lowest level, or building a template — spanned at `span`: the whole string
/// for the expansion, the definition for a template. The one constructor of a
/// [`SmilesErrorKind::CgBuild`] on those paths.
///
/// The input text is not carried: 01b froze the IR without its source string,
/// so by the time it is built from, the string is the caller's. The notation
/// is stamped [`Notation::CgSmiles`] so the refusal can never render as a
/// SMILES one.
pub fn cg_build(span: Span, reason: String) -> SmilesError {
    SmilesError::new(
        SmilesErrorKind::CgBuild(reason),
        span,
        "",
        Notation::CgSmiles,
    )
}
