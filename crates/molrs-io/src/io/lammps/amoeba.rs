//! `polarization thole` for LAMMPS: the Tinker files and the data section
//! `pair amoeba` reads.
//!
//! LAMMPS has no pair style of Thole-damped induced point dipoles on plain
//! point charges, but its AMOEBA package holds one as a special case: an
//! AMOEBA force field whose multipoles stop at the charge, overlaid
//! (`hybrid/overlay`) on the force field's Lennard-Jones style with AMOEBA's
//! own van der Waals term left out (`pair_style … amoeba include mpole
//! polar`). [`AmoebaDeck`] renders the three texts that are AMOEBA's — the
//! PRM file, the key file and the data file's `Tinker Types` section — from
//! the `atoms` columns `charge` (e), `polarizability` (isotropic, Å³),
//! `thole` (dimensionless) and `mol_id`;
//! [`write_lammps_inputs`](crate::io::lammps::write_lammps_inputs) writes
//! them beside the rest of the deck.
//!
//! # The energy this deck is
//!
//! With `C` the force field's Coulomb constant over its dielectric, `qᵢ` the
//! charges, `αᵢ` the polarizabilities and `aᵢ` the Thole widths:
//!
//! - **Charges.** `E_coul = C Σ_{i<j} w_ij qᵢqⱼ / r_ij`, with `w_ij` the force
//!   field's Coulomb `special_bonds` weight of a 1-2, 1-3 or 1-4 pair and 1
//!   beyond (`mpole-12-scale` … `mpole-15-scale`): what `coul/cut` or
//!   `coul/long/pme` prices. It is never damped.
//! - **Damping.** A pair's Thole factor is `λ₃ = 1 − exp(−a u³)`, `λ₅ = 1 −
//!   (1 + a u³) exp(−a u³)`, with `u = r/(αᵢαⱼ)^⅙` and `a = min(aᵢ, aⱼ)`.
//!   Every polarizability is positive: `pair amoeba` takes the energy as
//!   `μᵢ · (αᵢ Eᵢ) / αᵢ` (`amoeba_polar.cpp`), which is NaN at `αᵢ = 0`, so
//!   a zero is refused here.
//! - **Groups.** Every atom's polarization group is its whole molecule (the
//!   connected component of the bond graph, which `mol_id` must name). The
//!   field that induces — of the charges, `Eᵢ = Σ_j λ₃ qⱼ r_ij / r_ij³`, and
//!   in the `mutual` scheme of the other dipoles, through the tensor damped
//!   by `λ₃`, `λ₅` — is summed over the atoms of *other* molecules only
//!   (`direct-11-scale 0`, `mutual-11-scale 0`). So `μᵢ = αᵢ Eᵢ^inter`
//!   (`direct`), or `μᵢ = αᵢ (Eᵢ^inter + Σ_{j ∉ mol(i)} T_ij μⱼ)` solved to
//!   self-consistency (`mutual`).
//! - **Energy.** `E_pol = −½ C Σᵢ μᵢ · (Eᵢ^inter + Eᵢ^{intra, > 4 bonds})`.
//!   The field the energy is taken in follows AMOEBA's connectivity scales
//!   instead of its groups: this deck zeroes them for 1-2 … 1-5 pairs
//!   (`polar-12-scale` … `polar-15-scale`, and the `-intra` ones), and LAMMPS
//!   fixes them at 1 for two atoms of one molecule more than four bonds
//!   apart. For a molecule with no two atoms that far apart, `E_pol` is
//!   induction between molecules only, `−½ C Σᵢ μᵢ · Eᵢ^inter`; for a longer
//!   one the second term is there, and intended.
//!
//! Without a periodic box every sum is truncated at the Coulomb `cutoff`;
//! in a periodic box with `coul/long/pme` they are AMOEBA's own particle-mesh
//! Ewald sums (`ewald`), so the deck has no `kspace_style`.
//!
//! # What LAMMPS reads
//!
//! `src/AMOEBA/amoeba_file.cpp` (LAMMPS 22Jul2025): a PRM section starts at
//! the title line of a `##`-boxed heading and the two lines after it are
//! skipped; `dielectric` has no default (the Coulomb prefactor is
//! `332.063713 / dielectric`, a constant of the pair style and not LAMMPS's
//! `qqr2e`); an `atom` line is read by its last three words; a `polarize`
//! line lists the Tinker types of the bonded atoms in the same group, at
//! most six. One Tinker type and class per atom, numbered as the data file
//! numbers its atoms, so the group of an atom is exactly its bonded
//! neighbours'.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::io;

use crate::core::{Element, Frame, Topology};
use crate::ff::forcefield::{ForceField, Style};
use crate::io::invalid_data;
use crate::io::lammps::data::resolve_atom_ids;
use crate::op::{F, Idx};

/// `pair amoeba`'s Coulomb constant, kcal·Å·mol⁻¹·e⁻² (`electric` in
/// `pair_amoeba.cpp`), which it uses in place of LAMMPS's `qqr2e`.
const AMOEBA_ELECTRIC: F = 332.063_713;

/// The bonded neighbours a `polarize` line holds (`MAX_TYPE_PER_GROUP`).
const MAX_GROUP_NEIGHBORS: usize = 6;

/// The force field's `polarization` style, when it declares one: `thole`,
/// the only one a LAMMPS deck is written for.
pub(super) fn thole_style(ff: &ForceField) -> io::Result<Option<&Style>> {
    match ff.get_styles("polarization").as_slice() {
        [] => Ok(None),
        [style] if style.name() == "thole" => Ok(Some(style)),
        styles => {
            let names: Vec<&str> = styles.iter().map(|s| s.name()).collect();
            Err(invalid_data(format!(
                "polarization styles {names:?}: a LAMMPS deck is written for `polarization \
                 thole` alone"
            )))
        }
    }
}

/// The texts of a `polarization thole` deck that `pair amoeba` reads.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct AmoebaDeck {
    /// The Tinker parameter file.
    pub prm: String,
    /// The Tinker key file.
    pub key: String,
    /// The data file's `Tinker Types` section, heading and blank lines
    /// included.
    pub tinker_types: String,
}

impl AmoebaDeck {
    /// The deck of `frame` (its `mass` and `mol_id` filled) under `ff`, whose
    /// `polarization thole` style is `style`. `coulomb` is the force field's
    /// Coulomb constant over its dielectric, kcal·Å·mol⁻¹·e⁻²; `ewald` asks
    /// for AMOEBA's particle-mesh Ewald.
    pub(super) fn new(
        frame: &Frame,
        ff: &ForceField,
        style: &Style,
        coulomb: F,
        ewald: bool,
    ) -> io::Result<Self> {
        let scheme = text_param(style, "scheme", "mutual", &["direct", "mutual"])?;
        text_param(style, "group", "molecule", &["molecule"])?;
        let atoms = frame
            .get("atoms")
            .ok_or_else(|| invalid_data("frame has no atoms block"))?;
        let n = atoms.n_rows().unwrap_or(0);
        let float = |key: &str, what: &str| -> io::Result<Vec<F>> {
            let column = atoms.get(key).ok_or_else(|| {
                invalid_data(format!(
                    "polarization thole needs the atoms column '{key}' ({what})"
                ))
            })?;
            let values = column.get::<F>().ok_or_else(|| {
                invalid_data(format!("polarization thole: atoms.{key} must be float"))
            })?;
            if let Some(row) = values.iter().position(|v| !v.is_finite()) {
                return Err(invalid_data(format!(
                    "polarization thole: atoms.{key} is not finite at row {row}"
                )));
            }
            Ok(values.iter().copied().collect())
        };
        let charge = float("charge", "the point charge, e")?;
        let alpha = float("polarizability", "isotropic, Å^3")?;
        let thole = float("thole", "the dimensionless Thole width; AMOEBA's is 0.39")?;
        let mass = float("mass", "amu")?;
        if let Some(row) = alpha.iter().position(|&v| v <= 0.0) {
            return Err(invalid_data(format!(
                "polarization thole: atoms.polarizability is {} at row {row}; LAMMPS pair \
                 amoeba divides the polarization energy by it, so it must be positive",
                alpha[row]
            )));
        }
        if let Some(row) = thole.iter().position(|&v| v < 0.0) {
            return Err(invalid_data(format!(
                "polarization thole: atoms.thole is negative at row {row} ({})",
                thole[row]
            )));
        }
        let mol_id: Vec<Idx> = atoms
            .get("mol_id")
            .and_then(|c| c.get::<Idx>())
            .ok_or_else(|| {
                invalid_data(
                    "polarization thole needs the atoms column 'mol_id' (the polarization \
                     group is the molecule)",
                )
            })?
            .iter()
            .copied()
            .collect();

        let bonded = frame
            .get("bonds")
            .is_some_and(|b| b.n_rows().unwrap_or(0) > 0);
        let topology = if bonded {
            Topology::from_frame(frame).map_err(invalid_data)?
        } else {
            Topology::with_atoms(n)
        };
        // LAMMPS builds a group by walking the bonds, so a molecule is a
        // group exactly when it is one connected component.
        let components = topology.connected_components();
        let (mut of_component, mut of_molecule) = (HashMap::new(), HashMap::new());
        for row in 0..n {
            let molecule = *of_component.entry(components[row]).or_insert(mol_id[row]);
            let component = *of_molecule.entry(mol_id[row]).or_insert(components[row]);
            if molecule != mol_id[row] || component != components[row] {
                return Err(invalid_data(format!(
                    "polarization thole: the polarization group is the bonded molecule, but \
                     atoms.mol_id {} (row {row}) is not one connected component of the bonds",
                    mol_id[row]
                )));
            }
        }

        let symbols = atoms.get("element").and_then(|c| c.get::<String>());
        let numbers = atoms.get("atomic_number").and_then(|c| c.get::<Idx>());
        let element = |row: usize| -> Option<Element> {
            match (symbols, numbers) {
                (Some(symbols), _) => Element::by_symbol(&symbols[[row]]),
                (None, Some(numbers)) => Element::by_number(u8::try_from(numbers[[row]]).ok()?),
                (None, None) => None,
            }
        };
        let ids = resolve_atom_ids(frame, n);

        let weights = ff.required_special_bonds().map_err(invalid_data)?.coul;
        let name: String = ff
            .name
            .chars()
            .map(|c| {
                if c.is_whitespace() || c == '#' {
                    '-'
                } else {
                    c
                }
            })
            .collect();
        let mut prm = section("Force Field Definition");
        writeln!(
            prm,
            "forcefield {}\ndielectric {}\npolarization {}",
            if name.is_empty() { "molpy" } else { &name },
            AMOEBA_ELECTRIC / coulomb,
            scheme.to_uppercase(),
        )
        .unwrap();
        writeln!(
            prm,
            "mpole-12-scale {}\nmpole-13-scale {}\nmpole-14-scale {}\nmpole-15-scale 1.0",
            weights[0], weights[1], weights[2]
        )
        .unwrap();
        for hops in 2..=5 {
            writeln!(prm, "polar-1{hops}-scale 0.0\npolar-1{hops}-intra 0.0").unwrap();
        }
        for field in ["direct", "mutual"] {
            writeln!(prm, "{field}-11-scale 0.0").unwrap();
            for hops in 2..=4 {
                writeln!(prm, "{field}-1{hops}-scale 1.0").unwrap();
            }
        }

        let neighbors: Vec<Vec<usize>> = (0..n)
            .map(|row| {
                let mut bonded = topology.neighbors(row);
                bonded.sort_unstable();
                bonded.dedup();
                if bonded.len() > MAX_GROUP_NEIGHBORS {
                    return Err(invalid_data(format!(
                        "polarization thole: atom row {row} has {} bonded neighbours; a \
                         LAMMPS AMOEBA `polarize` line holds {MAX_GROUP_NEIGHBORS}",
                        bonded.len()
                    )));
                }
                Ok(bonded)
            })
            .collect::<io::Result<_>>()?;

        prm.push_str(&section("Atom Type Definitions"));
        for row in 0..n {
            let id = ids[row];
            let found = element(row);
            writeln!(
                prm,
                "atom {id} {id} {} \"a{id}\" {} {} {}",
                found.map_or("X", |e| e.symbol()),
                found.map_or(0, |e| e.z()),
                mass[row],
                neighbors[row].len(),
            )
            .unwrap();
        }
        // `pair amoeba` reads a van der Waals row for every class, and prices
        // none: its `hal` term is not included.
        prm.push_str(&section("Van der Waals Parameters"));
        for id in &ids {
            writeln!(prm, "vdw {id} 3.0 0.0").unwrap();
        }
        // A charge and no higher moment, so no local frame either.
        prm.push_str(&section("Atomic Multipole Parameters"));
        for row in 0..n {
            writeln!(
                prm,
                "multipole {} {}\n 0.0 0.0 0.0\n 0.0\n 0.0 0.0\n 0.0 0.0 0.0",
                ids[row], charge[row]
            )
            .unwrap();
        }
        prm.push_str(&section("Dipole Polarizability Parameters"));
        for row in 0..n {
            write!(prm, "polarize {} {} {}", ids[row], alpha[row], thole[row]).unwrap();
            for &other in &neighbors[row] {
                write!(prm, " {}", ids[other]).unwrap();
            }
            prm.push('\n');
        }

        let cutoff = ff
            .nonbonded(None)
            .map_err(invalid_data)?
            .coulomb_cutoff
            .filter(|c| c.is_finite() && *c > 0.0)
            .ok_or_else(|| {
                invalid_data(
                    "polarization thole: the Coulomb style needs a finite cutoff, which is \
                     the induction's too",
                )
            })?;
        let mut key = format!("cutoff {cutoff}\n");
        if ewald {
            writeln!(key, "ewald\newald-cutoff {cutoff}").unwrap();
        }
        key.push_str("polar-eps 1e-8\npolar-iter 200\n");

        let mut tinker_types = "\nTinker Types\n\n".to_owned();
        for id in &ids {
            writeln!(tinker_types, "{id} {id}").unwrap();
        }
        Ok(Self {
            prm,
            key,
            tinker_types,
        })
    }
}

/// The style's text parameter `key`, `default` when unstated, one of
/// `choices`.
fn text_param<'s>(
    style: &'s Style,
    key: &str,
    default: &'s str,
    choices: &[&str],
) -> io::Result<&'s str> {
    let value = match style.params().get(key) {
        None => default,
        Some(value) => value
            .as_text()
            .ok_or_else(|| invalid_data(format!("polarization thole: {key} must be text")))?,
    };
    if !choices.contains(&value) {
        return Err(invalid_data(format!(
            "polarization thole: {key} '{value}' is not one of {choices:?}"
        )));
    }
    Ok(value)
}

/// A PRM section heading: the boxed title LAMMPS finds a section by, and
/// the blank line after the box (LAMMPS skips the two lines under the title).
fn section(title: &str) -> String {
    let width = title.len() + 8;
    let (bar, pad) = ("#".repeat(width), " ".repeat(width - 4));
    format!(
        "\n      {bar}\n      ##{pad}##\n      ##  {title}  ##\n      ##{pad}##\n      {bar}\n\n"
    )
}

/// A water and a sodium ion under a `polarization thole` force field: what
/// the deck's tests are written against.
#[cfg(test)]
pub(super) mod fixtures {
    use ndarray::Array1;

    use crate::core::{Block, Frame};
    use crate::ff::forcefield::ForceField;
    use crate::ff::ir::{Params, SpecialBonds};
    use crate::op::{F, Idx};

    pub fn floats(block: &mut Block, key: &str, values: &[F]) {
        block
            .insert(key, Array1::from_vec(values.to_vec()).into_dyn(), None)
            .unwrap();
    }

    pub fn indices(block: &mut Block, key: &str, values: &[Idx]) {
        block
            .insert(key, Array1::from_vec(values.to_vec()).into_dyn(), None)
            .unwrap();
    }

    pub fn texts(block: &mut Block, key: &str, values: &[&str]) {
        let values: Vec<String> = values.iter().map(|v| (*v).to_owned()).collect();
        block
            .insert(key, Array1::from_vec(values).into_dyn(), None)
            .unwrap();
    }

    /// O, H, H and Na, the water bonded; no `mass` and no `mol_id`, which
    /// `write_lammps_inputs` fills.
    pub fn water_ion() -> Frame {
        let mut atoms = Block::new();
        texts(&mut atoms, "type", &["OW", "HW", "HW", "NA"]);
        texts(&mut atoms, "element", &["O", "H", "H", "Na"]);
        floats(&mut atoms, "charge", &[-0.8, 0.4, 0.4, 1.0]);
        floats(&mut atoms, "polarizability", &[0.84, 0.5, 0.5, 0.25]);
        floats(&mut atoms, "thole", &[0.39; 4]);
        floats(&mut atoms, "x", &[0.0, 0.9572, -0.24, -1.8]);
        floats(&mut atoms, "y", &[0.0, 0.0, 0.9266, -1.9]);
        floats(&mut atoms, "z", &[0.0, 0.0, 0.0, 0.5]);
        let mut bonds = Block::new();
        indices(&mut bonds, "atomi", &[0, 0]);
        indices(&mut bonds, "atomj", &[1, 2]);
        texts(&mut bonds, "type", &["OW-HW", "OW-HW"]);
        let mut frame = Frame::new();
        frame.insert("atoms", atoms);
        frame.insert("bonds", bonds);
        frame
    }

    /// [`water_ion`] with the `mass` and `mol_id` a deck is rendered from.
    pub fn prepared_water_ion() -> Frame {
        let mut frame = water_ion();
        let atoms = frame.get_mut("atoms").unwrap();
        floats(atoms, "mass", &[15.999, 1.008, 1.008, 22.99]);
        indices(atoms, "mol_id", &[1, 1, 1, 2]);
        frame
    }

    /// `lj/cut` (cutoff 9, arithmetic), the Coulomb style `coulomb` names
    /// with its constant (cutoff 10) when there is one, Coulomb 1-4 weight
    /// 0.8 and LJ 1-4 weight 0.5, a harmonic O-H bond, and `polarization
    /// thole` of `scheme` when there is one.
    pub fn field(scheme: Option<&str>, coulomb: Option<(&str, F)>) -> ForceField {
        let mut ff = ForceField::new("water ion");
        ff.set_units("real");
        ff.set_special_bonds(SpecialBonds {
            lj: [0.0, 0.0, 0.5],
            coul: [0.0, 0.0, 0.8],
        });
        let atom = ff.def_style("atom", "full", Params::new()).unwrap();
        for (name, mass) in [("OW", 15.999), ("HW", 1.008), ("NA", 22.99)] {
            atom.def_type(name, &[], Params::from_iter([("mass", mass)]))
                .unwrap();
        }
        let mut lj = Params::from_iter([("cutoff", 9.0)]);
        lj.set("mixing", "arithmetic");
        let lj = ff.def_style("pair", "lj/cut", lj).unwrap();
        for (name, epsilon, sigma) in [("OW", 0.16, 3.0), ("HW", 0.04, 1.0), ("NA", 0.09, 2.5)] {
            lj.def_type(
                name,
                &[name],
                Params::from_iter([("epsilon", epsilon), ("sigma", sigma)]),
            )
            .unwrap();
        }
        // A cross row the force field states is written as stated.
        lj.def_type(
            "OW-NA",
            &["OW", "NA"],
            Params::from_iter([("epsilon", 0.2), ("sigma", 2.25)]),
        )
        .unwrap();
        if let Some((style, constant)) = coulomb {
            ff.def_style(
                "pair",
                style,
                Params::from_iter([("coulomb", constant), ("dielectric", 1.0), ("cutoff", 10.0)]),
            )
            .unwrap();
        }
        ff.def_style("bond", "harmonic", Params::new())
            .unwrap()
            .def_type(
                "OW-HW",
                &["OW", "HW"],
                Params::from_iter([("k", 450.0), ("r0", 0.9572)]),
            )
            .unwrap();
        if let Some(scheme) = scheme {
            let mut params = Params::new();
            params.set("scheme", scheme);
            ff.def_style("polarization", "thole", params).unwrap();
        }
        ff
    }
}

#[cfg(test)]
mod tests {
    use super::fixtures::{field, floats, indices, prepared_water_ion};
    use super::*;
    use crate::ff::ir::Params;

    const CUT: Option<(&str, F)> = Some(("coul/cut", 1.0));

    fn deck(frame: &Frame, ff: &ForceField, ewald: bool) -> io::Result<AmoebaDeck> {
        let style = thole_style(ff)?.expect("a polarization style");
        AmoebaDeck::new(frame, ff, style, AMOEBA_ELECTRIC / 2.0, ewald)
    }

    fn refusal(frame: &Frame, ff: &ForceField) -> String {
        deck(frame, ff, false).unwrap_err().to_string()
    }

    /// The PRM file LAMMPS's `amoeba_file.cpp` reads: boxed section titles,
    /// the dielectric that turns AMOEBA's constant into the force field's,
    /// the Coulomb weights as `mpole` scales, whole-molecule groups (each
    /// `polarize` line lists the bonded atoms) and charge-only multipoles.
    #[test]
    fn the_prm_file_states_charges_groups_and_scales() {
        let prm = deck(&prepared_water_ion(), &field(Some("mutual"), CUT), false)
            .unwrap()
            .prm;
        let expected = r#"
      ##############################
      ##                          ##
      ##  Force Field Definition  ##
      ##                          ##
      ##############################

forcefield water-ion
dielectric 2
polarization MUTUAL
mpole-12-scale 0
mpole-13-scale 0
mpole-14-scale 0.8
mpole-15-scale 1.0
polar-12-scale 0.0
polar-12-intra 0.0
polar-13-scale 0.0
polar-13-intra 0.0
polar-14-scale 0.0
polar-14-intra 0.0
polar-15-scale 0.0
polar-15-intra 0.0
direct-11-scale 0.0
direct-12-scale 1.0
direct-13-scale 1.0
direct-14-scale 1.0
mutual-11-scale 0.0
mutual-12-scale 1.0
mutual-13-scale 1.0
mutual-14-scale 1.0

      #############################
      ##                         ##
      ##  Atom Type Definitions  ##
      ##                         ##
      #############################

atom 1 1 O "a1" 8 15.999 2
atom 2 2 H "a2" 1 1.008 1
atom 3 3 H "a3" 1 1.008 1
atom 4 4 Na "a4" 11 22.99 0

      ################################
      ##                            ##
      ##  Van der Waals Parameters  ##
      ##                            ##
      ################################

vdw 1 3.0 0.0
vdw 2 3.0 0.0
vdw 3 3.0 0.0
vdw 4 3.0 0.0

      ###################################
      ##                               ##
      ##  Atomic Multipole Parameters  ##
      ##                               ##
      ###################################

multipole 1 -0.8
 0.0 0.0 0.0
 0.0
 0.0 0.0
 0.0 0.0 0.0
multipole 2 0.4
 0.0 0.0 0.0
 0.0
 0.0 0.0
 0.0 0.0 0.0
multipole 3 0.4
 0.0 0.0 0.0
 0.0
 0.0 0.0
 0.0 0.0 0.0
multipole 4 1
 0.0 0.0 0.0
 0.0
 0.0 0.0
 0.0 0.0 0.0

      ########################################
      ##                                    ##
      ##  Dipole Polarizability Parameters  ##
      ##                                    ##
      ########################################

polarize 1 0.84 0.39 2 3
polarize 2 0.5 0.39 1
polarize 3 0.5 0.39 1
polarize 4 0.25 0.39
"#;
        assert_eq!(prm, expected);
    }

    #[test]
    fn the_key_file_states_the_cutoff_the_solver_and_ewald() {
        let frame = prepared_water_ion();
        let cut = deck(&frame, &field(Some("direct"), CUT), false).unwrap();
        assert_eq!(cut.key, "cutoff 10\npolar-eps 1e-8\npolar-iter 200\n");
        assert!(cut.prm.contains("\npolarization DIRECT\n"), "{}", cut.prm);
        let ewald = deck(&frame, &field(Some("mutual"), CUT), true).unwrap();
        assert_eq!(
            ewald.key,
            "cutoff 10\newald\newald-cutoff 10\npolar-eps 1e-8\npolar-iter 200\n"
        );
    }

    /// A Tinker type is the atom's id in the data file, which is the frame's
    /// `id` column when it has one.
    #[test]
    fn tinker_types_are_the_data_files_atom_ids() {
        let mut frame = prepared_water_ion();
        let ff = field(Some("mutual"), CUT);
        assert_eq!(
            deck(&frame, &ff, false).unwrap().tinker_types,
            "\nTinker Types\n\n1 1\n2 2\n3 3\n4 4\n"
        );
        indices(frame.get_mut("atoms").unwrap(), "id", &[11, 12, 13, 14]);
        let renumbered = deck(&frame, &ff, false).unwrap();
        assert_eq!(
            renumbered.tinker_types,
            "\nTinker Types\n\n11 11\n12 12\n13 13\n14 14\n"
        );
        assert!(
            renumbered.prm.contains("polarize 11 0.84 0.39 12 13\n"),
            "{}",
            renumbered.prm
        );
    }

    #[test]
    fn missing_and_unphysical_columns_are_refused_by_name() {
        let ff = field(Some("mutual"), CUT);
        for key in ["charge", "polarizability", "thole", "mol_id"] {
            let mut frame = prepared_water_ion();
            frame.get_mut("atoms").unwrap().remove(key);
            let err = refusal(&frame, &ff);
            assert!(
                err.contains(&format!("needs the atoms column '{key}'")),
                "{err}"
            );
        }
        for (key, value, reason) in [
            ("polarizability", -0.5, "is -0.5 at row 1"),
            // LAMMPS's energy is NaN at a zero polarizability.
            ("polarizability", 0.0, "is 0 at row 1"),
            ("thole", -0.5, "is negative at row 1"),
        ] {
            let mut frame = prepared_water_ion();
            floats(
                frame.get_mut("atoms").unwrap(),
                key,
                &[0.84, value, 0.5, 0.25],
            );
            let err = refusal(&frame, &ff);
            assert!(err.contains(&format!("atoms.{key} {reason}")), "{err}");
        }
    }

    /// LAMMPS builds a polarization group along the bonds, so a `mol_id`
    /// that joins two bonded molecules, or splits one, is not a group.
    #[test]
    fn a_molecule_that_is_not_one_bonded_component_is_refused() {
        let ff = field(Some("mutual"), CUT);
        for mol_id in [[1, 1, 1, 1], [1, 1, 2, 3]] {
            let mut frame = prepared_water_ion();
            indices(frame.get_mut("atoms").unwrap(), "mol_id", &mol_id);
            let err = refusal(&frame, &ff);
            assert!(
                err.contains("is not one connected component of the bonds"),
                "{err}"
            );
        }
    }

    #[test]
    fn more_bonded_neighbours_than_a_polarize_line_holds_are_refused() {
        let mut atoms = crate::core::Block::new();
        floats(&mut atoms, "charge", &[0.0; 8]);
        floats(&mut atoms, "polarizability", &[1.0; 8]);
        floats(&mut atoms, "thole", &[0.39; 8]);
        floats(&mut atoms, "mass", &[1.0; 8]);
        indices(&mut atoms, "mol_id", &[1; 8]);
        let mut bonds = crate::core::Block::new();
        indices(&mut bonds, "atomi", &[0; 7]);
        indices(&mut bonds, "atomj", &[1, 2, 3, 4, 5, 6, 7]);
        let mut frame = Frame::new();
        frame.insert("atoms", atoms);
        frame.insert("bonds", bonds);
        let err = refusal(&frame, &field(Some("mutual"), CUT));
        assert!(err.contains("atom row 0 has 7 bonded neighbours"), "{err}");
    }

    #[test]
    fn an_unknown_scheme_or_polarization_style_is_refused() {
        let frame = prepared_water_ion();
        let err = refusal(&frame, &field(Some("opt"), CUT));
        assert!(
            err.contains("scheme 'opt' is not one of [\"direct\", \"mutual\"]"),
            "{err}"
        );
        let mut ff = field(None, CUT);
        ff.def_style("polarization", "drude", Params::new())
            .unwrap();
        let err = thole_style(&ff).unwrap_err().to_string();
        assert!(err.contains("[\"drude\"]"), "{err}");
    }
}
