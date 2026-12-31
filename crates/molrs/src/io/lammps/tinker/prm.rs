use std::collections::HashSet;
use std::io::Result;

use super::{TinkerMultipole, number};
use crate::core::Element;
use crate::io::{Sink, invalid_data};
use crate::op::F;

/// An electrostatic site with its own Tinker class and type.
/// The type is the central type of `multipole`.
#[derive(Debug, Clone)]
pub struct TinkerSite {
    /// Tinker atom definition (symbol and atomic number).
    pub element: Element,
    /// The quoted atom description.
    pub description: String,
    /// Atomic mass in daltons.
    pub mass: F,
    /// Number of bonded neighbours, before merging equivalent types.
    pub valence: u8,
    /// Charge, local dipole, quadrupole and signed frame references.
    pub multipole: TinkerMultipole,
    /// Isotropic polarizability in Å³. Zero disables induction at this site.
    pub polarizability: F,
    /// Dimensionless damping, absent in a HIPPO `polarize` record.
    pub thole: Option<F>,
    /// Neighbour types defining this site's polarization group.
    pub group: Vec<i32>,
    /// Radius in Å and well depth in kcal/mol, when required.
    pub vdw: Option<(F, F)>,
    /// Core charge in e and penetration exponent in Å⁻¹ for `chgpen`.
    pub penetration: Option<(F, F)>,
}

impl TinkerSite {
    fn check(&self) -> Result<()> {
        if self.description.is_empty()
            || self
                .description
                .chars()
                .any(|c| c.is_control() || c == '"' || c == '#')
            || !self.mass.is_finite()
            || self.mass <= 0.
        {
            return Err(invalid_data("invalid Tinker atom mass or description"));
        }
        if !self.polarizability.is_finite()
            || self.polarizability < 0.
            || self.thole.is_some_and(|v| !v.is_finite() || v < 0.)
            || self.group.len() > 6
            || self.group.len() > usize::from(self.valence)
            || self.group.iter().any(|&v| v <= 0)
            || self.group.iter().collect::<HashSet<_>>().len() != self.group.len()
        {
            return Err(invalid_data(
                "invalid polarizability, damping or group types",
            ));
        }
        if self
            .vdw
            .is_some_and(|(r, e)| !r.is_finite() || r <= 0. || !e.is_finite() || e < 0.)
            || self
                .penetration
                .is_some_and(|(q, b)| !q.is_finite() || !b.is_finite() || b <= 0.)
        {
            return Err(invalid_data("invalid vdw or chgpen parameters"));
        }
        Ok(())
    }
}

/// Tinker PRM for the electrostatic terms of LAMMPS `amoeba` or `hippo`.
/// One atom type per class. Each optional section must cover every type.
/// Does not add bonded forces, set the key file or enable an energy term.
#[derive(Debug)]
pub struct TinkerPrm {
    name: String,
    settings: Vec<(String, String)>,
    sites: Vec<TinkerSite>,
    defined: HashSet<i32>,
}

impl TinkerPrm {
    /// An ordered sequence of single-value force-field options.
    ///
    /// # Errors
    ///
    /// Rejects empty, malformed, duplicate or reserved entries.
    pub fn new(name: String, settings: Vec<(String, String)>) -> Result<Self> {
        let token = |s: &str| {
            !s.is_empty()
                && s.bytes()
                    .all(|b| b.is_ascii_graphic() && b != b'#' && b != b'"')
        };
        if !token(&name) {
            return Err(invalid_data("expected a one-word force-field name"));
        }
        let mut seen = HashSet::new();
        for (k, v) in &settings {
            let key = k.to_ascii_lowercase();
            if !token(k)
                || !token(v)
                || !k.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
                || matches!(
                    key.as_str(),
                    "forcefield" | "atom" | "vdw" | "polarize" | "chgpen"
                )
                || key == "multipole"
                || key.starts_with("multipole-")
                || !seen.insert(key)
            {
                return Err(invalid_data(
                    "invalid or repeated Tinker force field option",
                ));
            }
        }
        Ok(Self {
            name,
            settings,
            sites: Vec::new(),
            defined: HashSet::new(),
        })
    }

    /// Register one site. Axis and group types may refer to later sites.
    ///
    /// # Errors
    ///
    /// Refuses a duplicate type, partial section or invalid site parameters.
    pub fn add_site(&mut self, site: TinkerSite) -> Result<()> {
        site.check()?;
        if self.sites.first().is_some_and(|other| {
            site.vdw.is_some() != other.vdw.is_some()
                || site.penetration.is_some() != other.penetration.is_some()
                || site.thole.is_some() != other.thole.is_some()
        }) {
            return Err(invalid_data("incomplete Tinker parameter sections"));
        }
        if !self.defined.insert(site.multipole.type_id) {
            return Err(invalid_data("duplicate Tinker atom type"));
        }
        self.sites.push(site);
        Ok(())
    }

    /// Validate all references and write the sectioned parameter file.
    ///
    /// # Errors
    ///
    /// Refuses an empty file, undefined group or axis types, or a failed write.
    pub fn write<'a>(&self, sink: impl Into<Sink<'a>>) -> Result<()> {
        if self.sites.is_empty() {
            return Err(invalid_data("empty Tinker parameter file"));
        }
        let mut force = vec![format!("forcefield {}", self.name)];
        force.extend(self.settings.iter().map(|(k, v)| format!("{k} {v}")));
        let (mut atoms, mut vdw, mut multipoles, mut shells, mut groups) =
            (vec![], vec![], vec![], vec![], vec![]);
        for site in &self.sites {
            let m = &site.multipole;
            let id = m.type_id;
            for other in m.axes.iter().chain(&site.group) {
                if !self.defined.contains(&other.abs()) {
                    return Err(invalid_data(format!(
                        "Tinker type {id} references undefined type {other}"
                    )));
                }
            }
            atoms.push(format!(
                "atom {id} {id} {} \"{}\" {} {:?} {}",
                site.element.symbol(),
                site.description,
                site.element.z(),
                site.mass,
                site.valence
            ));
            if let Some((r, e)) = site.vdw {
                vdw.push(format!("vdw {id} {r:?} {e:?}"));
            }
            multipoles.push(m.record());
            if let Some((q, b)) = site.penetration {
                shells.push(format!("chgpen {id} {} {}", number(q)?, number(b)?));
            }
            let mut group = format!("polarize {id} {}", number(site.polarizability)?);
            if let Some(a) = site.thole {
                group.push_str(&format!(" {}", number(a)?));
            }
            for other in &site.group {
                group.push_str(&format!(" {other}"));
            }
            groups.push(group);
        }
        let mut text = String::new();
        for (title, rows) in [
            ("Force Field", force),
            ("Atom Type", atoms),
            ("Van der Waals Parameters", vdw),
            ("Atomic Multipole Parameters", multipoles),
            ("Charge Penetration Parameters", shells),
            ("Dipole Polarizability Parameters", groups),
        ] {
            if rows.is_empty() {
                continue;
            }
            text.push_str(&format!(
                "########\n##          ##\n##  {title}  ##\n##          ##\n########\n\n"
            ));
            for row in rows {
                text.push_str(&row);
                text.push('\n');
            }
            text.push('\n');
        }
        sink.into().put(text.as_bytes())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn site(id: i32, group: Vec<i32>) -> TinkerSite {
        TinkerSite {
            element: Element::by_number(1).unwrap(),
            description: "Hydrogen".to_owned(),
            mass: 1.008,
            valence: 1,
            multipole: TinkerMultipole::new(
                id,
                vec![],
                0.,
                [0.; 3],
                [[0.; 3]; 3],
                "multipole".into(),
            )
            .unwrap(),
            polarizability: 0.,
            thole: None,
            group,
            vdw: None,
            penetration: Some((1., 2.)),
        }
    }

    #[test]
    fn resolves_forward_groups_and_covers_every_type() {
        let mut prm =
            TinkerPrm::new("H2".into(), vec![("dielectric".into(), "1.0".into())]).unwrap();
        prm.add_site(site(1, vec![2])).unwrap();
        let mut buf = vec![];
        assert!(prm.write(&mut buf).is_err());
        assert!(buf.is_empty());
        assert!(prm.add_site(site(1, vec![])).is_err());
        let mut incomplete = site(2, vec![1]);
        incomplete.penetration = None;
        assert!(prm.add_site(incomplete).is_err());
        prm.add_site(site(2, vec![1])).unwrap();
        prm.write(&mut buf).unwrap();
        let text = String::from_utf8(buf).unwrap();
        assert!(text.contains("atom 2 2 H \"Hydrogen\" 1 1.008 1\n"));
        assert!(text.contains("chgpen 1 1 2\nchgpen 2 1 2\n"));
        assert!(!text.contains("Van der Waals"));
        assert!(text.contains("polarize 1 0 2\npolarize 2 0 1\n"));
    }

    #[test]
    fn rejects_injected_fields_or_missing_parameters() {
        assert!(TinkerPrm::new("A\natom".into(), vec![]).is_err());
        assert!(TinkerPrm::new("A".into(), vec![("atom".into(), "X".into())]).is_err());
        let mut prm = TinkerPrm::new("A".into(), vec![]).unwrap();
        let mut x = site(8, vec![]);
        x.mass = 0.;
        assert!(prm.add_site(x).is_err());
        assert!(prm.add_site(site(8, vec![1, 2])).is_err());
        assert!(prm.write(&mut vec![]).is_err());
    }
}
