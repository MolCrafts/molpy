//! PCFF class-II coefficient groups in LAMMPS CLASS2 field order and dimensions.
use super::{ParamSpec, Params};
use std::sync::LazyLock;

pub(crate) static LJ_CUTOFF: LazyLock<ParamSpec> =
    LazyLock::new(|| ParamSpec::new("lj_cutoff", super::ParamDimension::LENGTH));

pub struct CrossGroup {
    pub category: &'static str,
    pub keyword: &'static str,
    pub section: &'static str,
    pub fields: Vec<ParamSpec>,
}

#[doc(hidden)]
pub static CROSS_GROUPS: LazyLock<Vec<CrossGroup>> = LazyLock::new(|| {
    let field =
        |key: &'static str, dim: &str| ParamSpec::new(key, dim.parse().expect("PCFF dimension"));
    vec![
        CrossGroup {
            category: "angle",
            keyword: "bb",
            section: "BondBond Coeffs",
            fields: vec![
                field("bb_m", "E/L^2"),
                field("bb_r1", "L"),
                field("bb_r2", "L"),
            ],
        },
        CrossGroup {
            category: "angle",
            keyword: "ba",
            section: "BondAngle Coeffs",
            fields: vec![
                field("ba_n1", "E/L/A"),
                field("ba_n2", "E/L/A"),
                field("ba_r1", "L"),
                field("ba_r2", "L"),
            ],
        },
        CrossGroup {
            category: "dihedral",
            keyword: "mbt",
            section: "MiddleBondTorsion Coeffs",
            fields: vec![
                field("mbt_a1", "E/L"),
                field("mbt_a2", "E/L"),
                field("mbt_a3", "E/L"),
                field("mbt_r2", "L"),
            ],
        },
        CrossGroup {
            category: "dihedral",
            keyword: "ebt",
            section: "EndBondTorsion Coeffs",
            fields: vec![
                field("ebt_b1", "E/L"),
                field("ebt_b2", "E/L"),
                field("ebt_b3", "E/L"),
                field("ebt_c1", "E/L"),
                field("ebt_c2", "E/L"),
                field("ebt_c3", "E/L"),
                field("ebt_r1", "L"),
                field("ebt_r3", "L"),
            ],
        },
        CrossGroup {
            category: "dihedral",
            keyword: "at",
            section: "AngleTorsion Coeffs",
            fields: vec![
                field("at_d1", "E/A"),
                field("at_d2", "E/A"),
                field("at_d3", "E/A"),
                field("at_e1", "E/A"),
                field("at_e2", "E/A"),
                field("at_e3", "E/A"),
                field("at_theta1", "A"),
                field("at_theta2", "A"),
            ],
        },
        CrossGroup {
            category: "dihedral",
            keyword: "aat",
            section: "AngleAngleTorsion Coeffs",
            fields: vec![
                field("aat_m", "E/A^2"),
                field("aat_theta1", "A"),
                field("aat_theta2", "A"),
            ],
        },
        CrossGroup {
            category: "dihedral",
            keyword: "bb13",
            section: "BondBond13 Coeffs",
            fields: vec![
                field("bb13_n", "E/L^2"),
                field("bb13_r1", "L"),
                field("bb13_r3", "L"),
            ],
        },
        CrossGroup {
            category: "improper",
            keyword: "aa",
            section: "AngleAngle Coeffs",
            fields: vec![
                field("aa_k1", "E/A^2"),
                field("aa_k2", "E/A^2"),
                field("aa_k3", "E/A^2"),
                field("aa_theta1", "A"),
                field("aa_theta2", "A"),
                field("aa_theta3", "A"),
            ],
        },
    ]
});

#[doc(hidden)]
pub fn groups(category: &str) -> impl Iterator<Item = &'static CrossGroup> {
    CROSS_GROUPS.iter().filter(move |g| g.category == category)
}

impl CrossGroup {
    pub fn active(&self, params: &Params) -> bool {
        self.fields
            .iter()
            .filter(|p| p.dim.energy != 0)
            .any(|p| params.get(&p.name).is_some_and(|v| v.as_num() != Some(0.0)))
    }
}
