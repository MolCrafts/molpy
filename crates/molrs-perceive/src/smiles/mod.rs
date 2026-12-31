//! SMILES text and molecules: the parsed form [`SmilesIr`] and its conversions. The public
//! module is `io::smiles`, which adds the reader of `.smi` files.

mod bond_stereo;
mod chirality;
mod element_check;
mod emit_options;
mod ir_from_atomistic;
mod ir_to_atomistic;
#[doc(hidden)]
pub mod template;

pub use crate::line_notation::ast::{
    AtomNode, AtomPrimitive, AtomQuery, AtomSpec, BondKind, BondQuery, BondingDescriptor,
    BracketSymbol, Chain, ChainElement, Chirality, DescriptorKind, SmilesIr, Span,
};
pub use crate::line_notation::error::{Notation, SmilesError, SmilesErrorKind};
pub use emit_options::{AromaticEmit, HydrogenEmit, MultiComponentEmit, SmilesEmitOptions};
pub use ir_to_atomistic::FragmentIr;

/// The IR written as text: SMILES, or SMARTS where it holds query atoms or
/// bond operators (a SMILES IR writes the same either way).
///
/// [`SmilesIr::from_atomistic`] then `to_string()` is how a molecule is
/// written as SMILES.
///
/// # Errors
///
/// A formatting error — `to_string` panics — for an IR no parser or
/// [`SmilesIr::from_atomistic`] produces: one with no components, or one
/// carrying bonding descriptors (a fragment body, [`FragmentIr`]'s).
///
/// ```
/// use molrs::io::smiles::{SmilesEmitOptions, SmilesIr};
///
/// let mol = SmilesIr::parse("OCC")?.to_atomistic()?;
/// let text = SmilesIr::from_atomistic(&mol, &SmilesEmitOptions::default())?.to_string();
/// assert_eq!(SmilesIr::parse(&text)?.to_atomistic()?.n_atoms(), 3);
/// # Ok::<(), molrs::io::smiles::SmilesError>(())
/// ```
impl std::fmt::Display for SmilesIr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = crate::line_notation::writer::smarts_text(self).map_err(|_| std::fmt::Error)?;
        f.write_str(&text)
    }
}

impl SmilesIr {
    /// Parse SMILES text into its IR.
    ///
    /// # Errors
    ///
    /// A [`SmilesError`] for text that is not SMILES: a syntax error, an
    /// unknown element, a bonding descriptor (a fragment body goes through
    /// [`from_fragment`](Self::from_fragment)).
    pub fn parse(smiles: &str) -> Result<SmilesIr, SmilesError> {
        crate::line_notation::parser::parse_smiles(smiles)
    }

    /// Parse a SMILES fragment body — SMILES plus `CGsmiles` / `BigSMILES`
    /// bonding descriptors (`[<]OCC[>]`, `[$]COC[$]`) — into its IR.
    ///
    /// # Errors
    ///
    /// A [`SmilesError`] for text that is not fragment notation.
    pub fn from_fragment(body: &str) -> Result<FragmentIr, SmilesError> {
        crate::line_notation::parser::parse_fragment_smiles(body).map(FragmentIr::new)
    }

    /// Parse a PSMILES repeat unit (`[*]CC[*]`) into a fragment IR.
    ///
    /// Each `*` is a joining site with no head or tail, read as the
    /// unlabelled `$` descriptor on the atom it is bonded to: the result is
    /// the [`FragmentIr`] that [`from_fragment`](Self::from_fragment) gives
    /// for `[$]CC[$]`.
    ///
    /// # Errors
    ///
    /// A [`SmilesError`] stamped [`Notation::Psmiles`] for text that is not a
    /// PSMILES repeat unit: everything `from_fragment` refuses,
    /// [`SmilesErrorKind::PsmilesStarNotTerminal`] for a `*` bonded to
    /// anything but one atom, and [`SmilesErrorKind::PsmilesStarCount`] for a
    /// unit without exactly two `*`.
    ///
    /// ```
    /// use molrs::io::smiles::SmilesIr;
    ///
    /// let (mol, sites) = SmilesIr::from_psmiles("[*]CC[*]")?.to_atomistic()?;
    /// assert_eq!(mol.n_atoms(), 2);
    /// assert_eq!(sites.len(), 2);
    /// # Ok::<(), molrs::io::smiles::SmilesError>(())
    /// ```
    pub fn from_psmiles(unit: &str) -> Result<FragmentIr, SmilesError> {
        crate::line_notation::psmiles::parse_psmiles(unit).map(FragmentIr::new)
    }
}
