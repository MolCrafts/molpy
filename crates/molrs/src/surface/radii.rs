//! Per-element van der Waals radii for surface construction.
//!
//! Two published sets size the atoms of a solvent surface:
//!
//! - [`RadiusSet::Tkatchenko`], the neutral-atom surface radii of Charry &
//!   Tkatchenko (JCTC 2024, DOI 10.1021/acs.jctc.4c00784), the radii a
//!   space-filling view draws with;
//! - [`RadiusSet::Bondi`], Bondi (J. Phys. Chem. 1964, 68, 441), the set
//!   free-volume and pore-size codes (Zeo++, PoreBlazer, the Bondi FFV)
//!   use — a pore surface drawn beside those numbers has to use the same
//!   radii or it shows a different void.
//!
//! The probe radius is **not** applied here: SAS and SES add it on top.
//! An atom of unknown species — or every atom of a system with no species
//! at all — takes [`FALLBACK_RADIUS`].

use crate::core::Element;
use crate::op::F;

/// Radius an atom of unknown species takes (Å), and every atom when the
/// system carries no species.
pub const FALLBACK_RADIUS: F = 1.7;

/// Charry & Tkatchenko 2024 radii (Å), indexed by atomic number − 1.
///
/// The publication gives no radius for Lv; its entry is the space-filling
/// fallback `max(r_cov + 0.8, 1.5)` with Lv's 1.08 Å covalent radius, the
/// value a viewer sizes it with.
const TKATCHENKO: [F; 118] = [
    // H He Li Be B C N O F Ne
    1.675, 1.414, 2.799, 2.269, 2.08, 1.91, 1.798, 1.715, 1.631, 1.554,
    // Na Mg Al Si P S Cl Ar K Ca
    2.797, 2.485, 2.412, 2.265, 2.139, 2.063, 1.981, 1.905, 3.037, 2.792,
    // Sc Ti V Cr Mn Fe Co Ni Cu Zn
    2.597, 2.608, 2.557, 2.54, 2.468, 2.436, 2.395, 2.355, 2.342, 2.277,
    // Ga Ge As Se Br Kr Rb Sr Y Zr
    2.362, 2.288, 2.196, 2.186, 2.087, 2.021, 3.08, 2.873, 2.794, 2.651,
    // Nb Mo Tc Ru Rh Pd Ag Cd In Sn
    2.6, 2.557, 2.522, 2.489, 2.455, 2.153, 2.395, 2.334, 2.453, 2.382,
    // Sb Te I Xe Cs Ba La Ce Pr Nd
    2.312, 2.271, 2.225, 2.167, 3.181, 3.009, 2.909, 2.89, 2.912, 2.896,
    // Pm Sm Eu Gd Tb Dy Ho Er Tm Yb
    2.88, 2.863, 2.845, 2.785, 2.814, 2.801, 2.779, 2.764, 2.747, 2.734,
    // Lu Hf Ta W Re Os Ir Pt Au Hg
    2.728, 2.619, 2.498, 2.466, 2.436, 2.407, 2.388, 2.348, 2.254, 2.235,
    // Tl Pb Bi Po At Rn Fr Ra Ac Th
    2.362, 2.342, 2.348, 2.319, 2.304, 2.245, 3.077, 2.966, 2.886, 2.916,
    // Pa U Np Pu Am Cm Bk Cf Es Fm
    2.774, 2.705, 2.767, 2.715, 2.709, 2.746, 2.694, 2.683, 2.672, 2.656,
    // Md No Lr Rf Db Sg Bh Hs Mt Ds
    2.641, 2.644, 3.08, 2.651, 2.304, 2.288, 2.271, 2.254, 2.236, 2.216,
    // Rg Cn Nh Fl Mc Lv Ts Og
    2.217, 2.174, 2.186, 2.206, 2.482, 1.88, 2.508, 2.413,
];

/// Which radius table sizes the atoms.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum RadiusSet {
    /// Charry & Tkatchenko 2024; covers every element.
    #[default]
    Tkatchenko,
    /// Bondi 1964; covers 38 elements, the rest fall back to
    /// [`Tkatchenko`](Self::Tkatchenko).
    Bondi,
}

impl RadiusSet {
    /// The table's own radius for `element` (Å), or `None` when the table
    /// has no entry for it.
    pub fn tabulated(self, element: Element) -> Option<F> {
        match self {
            Self::Tkatchenko => Some(TKATCHENKO[element.z() as usize - 1]),
            Self::Bondi => bondi(element),
        }
    }

    /// The radius of `element` (Å): the table's own, or the Tkatchenko
    /// radius when the table has none.
    pub fn radius(self, element: Element) -> F {
        self.tabulated(element)
            .unwrap_or(TKATCHENKO[element.z() as usize - 1])
    }
}

/// Bondi 1964 radii (Å).
fn bondi(element: Element) -> Option<F> {
    use Element::*;
    Some(match element {
        H => 1.2,
        He => 1.4,
        Li => 1.82,
        C => 1.7,
        N => 1.55,
        O => 1.52,
        F => 1.47,
        Ne => 1.54,
        Na => 2.27,
        Mg => 1.73,
        Si => 2.1,
        P => 1.8,
        S => 1.8,
        Cl => 1.75,
        Ar => 1.88,
        K => 2.75,
        Ni => 1.63,
        Cu => 1.4,
        Zn => 1.39,
        Ga => 1.87,
        As => 1.85,
        Se => 1.9,
        Br => 1.85,
        Kr => 2.02,
        Pd => 1.63,
        Ag => 1.72,
        Cd => 1.58,
        In => 1.93,
        Sn => 2.17,
        Te => 2.06,
        I => 1.98,
        Xe => 2.16,
        Pt => 1.72,
        Au => 1.66,
        Hg => 1.55,
        Tl => 1.96,
        Pb => 2.02,
        U => 1.86,
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tkatchenko_matches_the_published_radii() {
        // Charry & Tkatchenko 2024, Table: H 1.675, C 1.91, O 1.715,
        // Fe 2.436, Og 2.413 Å.
        let set = RadiusSet::Tkatchenko;
        assert_eq!(set.radius(Element::H), 1.675);
        assert_eq!(set.radius(Element::C), 1.91);
        assert_eq!(set.radius(Element::O), 1.715);
        assert_eq!(set.radius(Element::Fe), 2.436);
        assert_eq!(set.radius(Element::Og), 2.413);
        // Lv: max(1.08 + 0.8, 1.5).
        assert_eq!(set.radius(Element::Lv), 1.88);
        assert_eq!(RadiusSet::default(), RadiusSet::Tkatchenko);
    }

    #[test]
    fn bondi_matches_the_published_radii() {
        // Bondi 1964: H 1.20, C 1.70, N 1.55, O 1.52, Pt 1.72, U 1.86 Å.
        let set = RadiusSet::Bondi;
        assert_eq!(set.radius(Element::H), 1.2);
        assert_eq!(set.radius(Element::C), 1.7);
        assert_eq!(set.radius(Element::N), 1.55);
        assert_eq!(set.radius(Element::O), 1.52);
        assert_eq!(set.radius(Element::Pt), 1.72);
        assert_eq!(set.radius(Element::U), 1.86);
    }

    #[test]
    fn an_element_bondi_lacks_takes_the_tkatchenko_radius() {
        // Bondi tabulates no Fe or B; their Tkatchenko radii are 2.436 and
        // 2.08 Å.
        assert_eq!(RadiusSet::Bondi.tabulated(Element::Fe), None);
        assert_eq!(RadiusSet::Bondi.radius(Element::Fe), 2.436);
        assert_eq!(RadiusSet::Bondi.radius(Element::B), 2.08);
        assert_eq!(RadiusSet::Tkatchenko.tabulated(Element::Fe), Some(2.436));
    }
}
