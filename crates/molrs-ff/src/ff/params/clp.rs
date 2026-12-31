//! CL&P parameters and typing rules: the ions, as an overlay on OPLS-AA.
//!
//! The force field of Canongia Lopes and Pádua for ionic liquids, from
//! paduagroup/clandp `il.ff`, version 2026/12/02 (MIT). CL&P extends OPLS-AA
//! and states only what an ion changes, so the tables here hold only that:
//! everything else of a molecule is typed from [`OPLSAA_ATOMS`] and its
//! sibling tables ([`OplsAaTypifier::clp`]).
//!
//! # Units
//!
//! kcal/mol, Å, degrees, and LAMMPS's `K = k/2`, as the OPLS-AA tables. The
//! trailing comment of a row is `il.ff`'s own number: ε in kJ/mol, the force
//! constant of `k/2 x²` in kJ/mol, the torsion's `V1 V2 V3 V4` in kJ/mol.
//!
//! # Names
//!
//! Atom types keep their `il.ff` names (`NBT`, `C1`), which CL&Pol's
//! polarizabilities ([`CLPOL_POLARIZABILITY`]) look up; `FBF` is the `FB` of
//! tetrafluoroborate. `il.ff` and OPLS-AA use one class name for different
//! chemistry (`NB`, `OS`, `NT`, `CZ`), so a class of `il.ff` carries the suffix
//! `_clp` here. Only `CT` and `HC` are the same class in both, with the same
//! rows, and are shared: an ion's alkyl chain beyond the second carbon is
//! plain OPLS-AA.
//!
//! # References
//!
//! J. N. Canongia Lopes, J. Deschamps, A. A. H. Pádua, J. Phys. Chem. B 108,
//! 2038 (2004), imidazolium; J. N. Canongia Lopes, A. A. H. Pádua, J. Phys.
//! Chem. B 108, 16893 (2004), ammonium, sulfonylimides, triflate; 110, 19586
//! (2006), dicyanamide; J. N. Canongia Lopes, A. A. H. Pádua, K. Shimizu,
//! J. Phys. Chem. B 112, 5039 (2008), alkylsulfates and alkylsulfonates;
//! K. Shimizu et al., Phys. Chem. Chem. Phys. 19, 29617 (2017), triflate and
//! bis(fluorosulfonyl)imide.
//!
//! # Not in the tables
//!
//! - Hexafluorophosphate: `il.ff` gives one `F-P-F` angle, 90°, and expects
//!   the topology to leave the three 180° angles out. Every angle is typed
//!   here, so the anion would be pulled out of its octahedron.
//! - Cholinium: `il.ff` gives its `N-C-C-O` torsion twice, with different
//!   coefficients.
//! - Perfluoroalkyl chains longer than perfluoroethyl on a sulfonylimide:
//!   `il.ff` has no `FB-CF-CF-CF` torsion.
//!
//! [`OPLSAA_ATOMS`]: super::OPLSAA_ATOMS
//! [`CLPOL_POLARIZABILITY`]: super::CLPOL_POLARIZABILITY
//! [`OplsAaTypifier::clp`]: crate::ff::typifier::OplsAaTypifier::clp

use crate::ff::params::{
    ClpAnalogRow, OplsAngleRow, OplsAtomRow, OplsBondRow, OplsDihedralRow, OplsImproperRow,
    OplsRuleRow,
};

/// Refuses a cationic nitrogen with an alkyl arm whose charges CL&P does not
/// state: a hetero atom or an sp2 carbon on the first or second carbon (an
/// ester O on the second is stated, `C2E`), a branched second carbon, or a
/// second carbon shared by two cationic nitrogens. The atom stays untyped, and
/// the typifier names it; typed by the generic alkyl rows the cation's
/// charge would be off by a fraction of an electron, silently.
macro_rules! stated_n_arms {
    () => {
        "!r4;\
         !$([#7]-[C;X4]-[!#1;!#6]);\
         !$([#7]-[C;X4]-[#6;!X4]);\
         !$([#7]-[C;X4]-[C;X4;!H2;!H3]);\
         !$([#7]-[C;X4]-[C;X4]-[!#1;!#6;!$([O;X2]-[C;X3]=[O;X1])]);\
         !$([#7]-[C;X4]-[C;X4]-[#6;!X4]);\
         !$([#7]-[C;X4]-[C;X4]-[C;X4]-[#7;X4,$([#7;X3;r5]~[#6;X3;r5]~[#7;X3;r5])])"
    };
}

/// The same for the sulfur of an anion: no hetero atom and no sp2 carbon on
/// the carbon it holds (fluorine is a fluorocarbon's, and has its own rules).
macro_rules! stated_s_arms {
    () => {
        "!$(S-[C;X4]-[!#1;!#6;!F]);\
         !$(S-[C;X4]-[#6;!X4]);\
         !$(S-[O;X2]-[C;X4]-[!#1;!#6]);\
         !$(S-[O;X2]-[C;X4]-[#6;!X4])"
    };
}

/// The `ATOMS` rows of `il.ff`, then four types that are not in it.
///
/// CL&P builds a cation's side chain by one rule: the second carbon from the
/// nitrogen carries 0.13 e more than the same OPLS-AA carbon (`C2` is
/// −0.12 + 0.13, `CE` −0.18 + 0.13, and `il.ff`'s hydroxyethyl `C2O`
/// 0.145 + 0.13). `C2E` applies it to the ester's OCH2, `opls_490`, whose
/// hydrogen `opls_469` is `HOE`. `CSB` with `HSB` gives an alkyl group on a
/// sulfonylimide the −0.13 e of the CF3 it replaces, all of it on the carbon
/// as in `il.ff`'s sulfonates (`CS3`, `HS3`).
#[rustfmt::skip]
pub const CLP_ATOMS: &[OplsAtomRow] = &[
    OplsAtomRow { name: "CR", class: "CR_clp", mass: 12.011, charge: -0.11, sigma: 3.55, epsilon: 0.06999999999999999 }, // 0.29288
    OplsAtomRow { name: "CW", class: "CW_clp", mass: 12.011, charge: -0.13, sigma: 3.55, epsilon: 0.06999999999999999 }, // 0.29288
    OplsAtomRow { name: "HCR", class: "HA_clp", mass: 1.008, charge: 0.21, sigma: 2.42, epsilon: 0.029999999999999995 }, // 0.12552
    OplsAtomRow { name: "HCW", class: "HA_clp", mass: 1.008, charge: 0.21, sigma: 2.42, epsilon: 0.029999999999999995 }, // 0.12552
    OplsAtomRow { name: "NA", class: "NA_clp", mass: 14.007, charge: 0.15, sigma: 3.25, epsilon: 0.17 }, // 0.71128
    OplsAtomRow { name: "N4", class: "NT_clp", mass: 14.007, charge: 0.12, sigma: 3.25, epsilon: 0.17 }, // 0.71128
    OplsAtomRow { name: "N3", class: "NT_clp", mass: 14.007, charge: 0.03, sigma: 3.25, epsilon: 0.17 }, // 0.71128
    OplsAtomRow { name: "H3", class: "HN_clp", mass: 1.008, charge: 0.31, sigma: 1.0, epsilon: 0.0 }, // 0
    OplsAtomRow { name: "N1", class: "NT_clp", mass: 14.007, charge: -0.48, sigma: 3.25, epsilon: 0.17 }, // 0.71128
    OplsAtomRow { name: "HN", class: "HN_clp", mass: 1.008, charge: 0.35, sigma: 0.0, epsilon: 0.0 }, // 0
    OplsAtomRow { name: "C1N", class: "CT", mass: 12.011, charge: 0.2, sigma: 3.5, epsilon: 0.06599904397705544 }, // 0.27614
    OplsAtomRow { name: "CEN", class: "CT", mass: 12.011, charge: -0.32, sigma: 3.5, epsilon: 0.06599904397705544 }, // 0.27614
    OplsAtomRow { name: "H1N", class: "HC", mass: 1.008, charge: 0.08, sigma: 2.5, epsilon: 0.029999999999999995 }, // 0.12552
    OplsAtomRow { name: "HCN", class: "HC", mass: 1.008, charge: 0.13, sigma: 2.5, epsilon: 0.029999999999999995 }, // 0.12552
    OplsAtomRow { name: "C1", class: "CT", mass: 12.011, charge: -0.17, sigma: 3.5, epsilon: 0.06599904397705544 }, // 0.27614
    OplsAtomRow { name: "H1", class: "HC", mass: 1.008, charge: 0.13, sigma: 2.5, epsilon: 0.029999999999999995 }, // 0.12552
    OplsAtomRow { name: "C2", class: "CT", mass: 12.011, charge: 0.01, sigma: 3.5, epsilon: 0.06599904397705544 }, // 0.27614
    OplsAtomRow { name: "CE", class: "CT", mass: 12.011, charge: -0.05, sigma: 3.5, epsilon: 0.06599904397705544 }, // 0.27614
    OplsAtomRow { name: "NBT", class: "NB_clp", mass: 14.0, charge: -0.66, sigma: 3.25, epsilon: 0.17 }, // 0.71128
    OplsAtomRow { name: "SBT", class: "SB_clp", mass: 32.066, charge: 1.02, sigma: 3.55, epsilon: 0.25 }, // 1.046
    OplsAtomRow { name: "OBT", class: "OB_clp", mass: 15.999, charge: -0.53, sigma: 3.15, epsilon: 0.2001338432122371 }, // 0.83736
    OplsAtomRow { name: "CBT", class: "CF_clp", mass: 12.011, charge: 0.35, sigma: 3.5, epsilon: 0.06599904397705544 }, // 0.27614
    OplsAtomRow { name: "F1", class: "FB_clp", mass: 18.998, charge: -0.16, sigma: 3.118, epsilon: 0.061042065009560234 }, // 0.2554
    OplsAtomRow { name: "FSI", class: "FB_clp", mass: 18.998, charge: -0.13, sigma: 3.118, epsilon: 0.061042065009560234 }, // 0.2554
    OplsAtomRow { name: "C1F", class: "CF_clp", mass: 12.011, charge: 0.19, sigma: 3.5, epsilon: 0.06599904397705544 }, // 0.27614
    OplsAtomRow { name: "CEF", class: "CF_clp", mass: 12.011, charge: 0.36, sigma: 3.5, epsilon: 0.06599904397705544 }, // 0.27614
    OplsAtomRow { name: "F", class: "F_clp", mass: 18.998, charge: -0.12, sigma: 2.95, epsilon: 0.052999521988527726 }, // 0.22175
    OplsAtomRow { name: "OTF", class: "OB_clp", mass: 15.999, charge: -0.63, sigma: 3.15, epsilon: 0.2001338432122371 }, // 0.83736
    OplsAtomRow { name: "SO", class: "SO_clp", mass: 32.066, charge: 1.18, sigma: 3.55, epsilon: 0.25 }, // 1.046
    OplsAtomRow { name: "OS3", class: "OS_clp", mass: 15.999, charge: -0.68, sigma: 3.15, epsilon: 0.2000478011472275 }, // 0.837
    OplsAtomRow { name: "CS3", class: "CT", mass: 12.011, charge: -0.14, sigma: 3.5, epsilon: 0.06596558317399617 }, // 0.276
    OplsAtomRow { name: "HS3", class: "HC", mass: 1.008, charge: 0.0, sigma: 2.5, epsilon: 0.03011472275334608 }, // 0.126
    OplsAtomRow { name: "OS4", class: "OS_clp", mass: 15.999, charge: -0.65, sigma: 3.15, epsilon: 0.2000478011472275 }, // 0.837
    OplsAtomRow { name: "OC4", class: "OC_clp", mass: 15.999, charge: -0.45, sigma: 2.9, epsilon: 0.14005736137667302 }, // 0.586
    OplsAtomRow { name: "CS4", class: "CT", mass: 12.011, charge: 0.22, sigma: 3.5, epsilon: 0.06596558317399617 }, // 0.276
    OplsAtomRow { name: "HS4", class: "HC", mass: 1.008, charge: 0.0, sigma: 2.5, epsilon: 0.03011472275334608 }, // 0.126
    OplsAtomRow { name: "B", class: "B_clp", mass: 10.811, charge: 0.96, sigma: 3.58, epsilon: 0.09500478011472276 }, // 0.3975
    OplsAtomRow { name: "FBF", class: "F_clp", mass: 18.998, charge: -0.49, sigma: 3.12, epsilon: 0.06099426386233269 }, // 0.2552
    OplsAtomRow { name: "N3A", class: "N3_clp", mass: 14.0, charge: -0.76, sigma: 3.25, epsilon: 0.17 }, // 0.71128
    OplsAtomRow { name: "CZA", class: "CZ_clp", mass: 12.011, charge: 0.64, sigma: 3.3, epsilon: 0.06599904397705544 }, // 0.27614
    OplsAtomRow { name: "NZA", class: "NZ_clp", mass: 14.001, charge: -0.76, sigma: 3.2, epsilon: 0.17 }, // 0.71128
    OplsAtomRow { name: "C2E", class: "CT", mass: 12.011, charge: 0.32, sigma: 3.5, epsilon: 0.06599904397705544 }, // 0.27614
    OplsAtomRow { name: "HOE", class: "HC", mass: 1.008, charge: 0.03, sigma: 2.42, epsilon: 0.014999999999999998 }, // 0.06276
    OplsAtomRow { name: "CSB", class: "CT", mass: 12.011, charge: -0.13, sigma: 3.5, epsilon: 0.06596558317399617 }, // 0.276
    OplsAtomRow { name: "HSB", class: "HC", mass: 1.008, charge: 0.0, sigma: 2.5, epsilon: 0.03011472275334608 }, // 0.126
];

/// The typing rules of [`CLP_ATOMS`], one per type.
///
/// Written to the conventions of [`OPLSAA_TYPING`](super::OPLSAA_TYPING); a
/// `%` label names a type of either table. They read the bond graph only: a
/// charged atom is known by its bonds, so no formal charge is needed. Every
/// rule is on an overlay layer and wins over an OPLS-AA rule on the same
/// atom, so none may match an atom that belongs to no ion; a type that names a
/// neighbour's (`%N4`) reaches no further than the ion's second carbon.
#[rustfmt::skip]
pub const CLP_TYPING: &[OplsRuleRow] = &[
    OplsRuleRow { name: "CR", def: "[#6;X3;r5;H1](~[#7;%NA])~[#7;%NA]", overrides: &[] }, // imidazolium C between the two N
    OplsRuleRow { name: "CW", def: "[#6;X3;r5;H1](~[#7;%NA])~[#6;X3;r5;H1]", overrides: &[] }, // imidazolium C4 / C5
    OplsRuleRow { name: "HCR", def: "[#1]-[#6;%CR]", overrides: &[] },
    OplsRuleRow { name: "HCW", def: "[#1]-[#6;%CW]", overrides: &[] },
    OplsRuleRow { name: "NA", def: concat!("[#7;X3;r5;", stated_n_arms!(), "]1(-[C;X4])~[#6;X3;r5;H1]~[#7;X3;r5](-[C;X4])~[#6;X3;r5;H1]~[#6;X3;r5;H1]~1"), overrides: &[] }, // 1,3-dialkylimidazolium N; `~`: either resonance form, or aromatic
    OplsRuleRow { name: "N4", def: concat!("[N;X4;", stated_n_arms!(), "](-[C;X4])(-[C;X4])(-[C;X4])-[C;X4]"), overrides: &[] }, // tetraalkylammonium, pyrrolidinium N
    OplsRuleRow { name: "N3", def: concat!("[N;X4;", stated_n_arms!(), "](-[#1])(-[C;X4])(-[C;X4])-[C;X4]"), overrides: &[] }, // trialkylammonium N
    OplsRuleRow { name: "H3", def: "[#1]-[N;%N3]", overrides: &[] },
    OplsRuleRow { name: "N1", def: "[N;X4](-[#1])(-[#1])(-[#1])-[C;X4;H2]-[C;X4;H3]", overrides: &[] }, // ethylammonium N (this cation only)
    OplsRuleRow { name: "HN", def: "[#1]-[N;%N1]", overrides: &[] },
    OplsRuleRow { name: "C1N", def: "[C;X4]-[N;%N1]", overrides: &[] },
    OplsRuleRow { name: "CEN", def: "[C;X4]-[C;%C1N]", overrides: &[] },
    OplsRuleRow { name: "H1N", def: "[#1]-[C;%C1N]", overrides: &[] },
    OplsRuleRow { name: "HCN", def: "[#1]-[C;%CEN]", overrides: &[] },
    OplsRuleRow { name: "C1", def: "[C;X4]-[#7;%N4,%N3,%NA]", overrides: &[] }, // alkyl C on the cation's N
    OplsRuleRow { name: "H1", def: "[#1]-[C;%C1]", overrides: &[] },
    OplsRuleRow { name: "C2", def: "[C;X4;H2](-[C;%C1])-[C;X4]", overrides: &[] }, // second alkyl CH2
    OplsRuleRow { name: "CE", def: "[C;X4;H3]-[C;%C1]", overrides: &[] }, // second alkyl C as CH3 (N-ethyl)
    OplsRuleRow { name: "C2E", def: "[C;X4;H2](-[C;%C1])-[O;%opls_467]", overrides: &[] }, // second C as an ester's OCH2
    OplsRuleRow { name: "HOE", def: "[#1]-[C;%C2E]", overrides: &[] },
    OplsRuleRow { name: "NBT", def: "[N;X2](~[S;X4](~[O;X1])~[O;X1])~[S;X4](~[O;X1])~[O;X1]", overrides: &[] }, // sulfonylimide N
    OplsRuleRow { name: "SBT", def: concat!("[S;X4;$(S~[N;X2]~[S;X4]),$(S(~[O;X1])(~[O;X1])(~[O;X1])-[C;X4](-F)(-F)-F);", stated_s_arms!(), "](~[O;X1])~[O;X1]"), overrides: &[] }, // sulfonylimide S, triflate S
    OplsRuleRow { name: "OBT", def: "[O;X1]~[S;%SBT]", overrides: &[] }, // sulfonylimide O — `~`: S=O or [S+]-[O-], here and below
    OplsRuleRow { name: "CBT", def: "[C;X4](-F)(-F)(-F)-[S;%SBT]", overrides: &[] }, // CF3 on S
    OplsRuleRow { name: "F1", def: "F-[C;%CBT,%C1F]", overrides: &[] }, // F of the fluorocarbon on S
    OplsRuleRow { name: "FSI", def: "F-[S;%SBT]", overrides: &[] }, // F on S
    OplsRuleRow { name: "C1F", def: "[C;X4](-F)(-F)(-[C;X4](-F)(-F)-F)-[S;%SBT]", overrides: &[] }, // CF2 on S, perfluoroethyl only
    OplsRuleRow { name: "CEF", def: "[C;X4](-F)(-F)(-F)-[C;%C1F]", overrides: &[] },
    OplsRuleRow { name: "F", def: "F-[C;%CEF]", overrides: &[] },
    OplsRuleRow { name: "CSB", def: "[C;X4;!H0]-[S;%SBT]", overrides: &[] }, // alkyl C on a sulfonylimide S
    OplsRuleRow { name: "HSB", def: "[#1]-[C;%CSB]", overrides: &[] },
    OplsRuleRow { name: "OTF", def: "[O;X1]~[S;X4](~[O;X1])(~[O;X1])-[C;X4](-F)(-F)-F", overrides: &["OBT"] }, // triflate O
    OplsRuleRow { name: "SO", def: concat!("[S;X4;$(S-[C;X4;!H0]),$(S-[O;X2]-[C;X4]);", stated_s_arms!(), "](~[O;X1])(~[O;X1])~[O;X1]"), overrides: &[] }, // alkylsulfonate, alkylsulfate S
    OplsRuleRow { name: "OS3", def: "[O;X1]~[S;%SO]-[C;X4]", overrides: &[] }, // alkylsulfonate O
    OplsRuleRow { name: "CS3", def: "[C;X4]-[S;%SO]", overrides: &[] },
    OplsRuleRow { name: "HS3", def: "[#1]-[C;%CS3]", overrides: &[] },
    OplsRuleRow { name: "OS4", def: "[O;X1]~[S;%SO]-[O;X2]", overrides: &[] }, // alkylsulfate terminal O
    OplsRuleRow { name: "OC4", def: "[O;X2](-[C;X4])-[S;%SO]", overrides: &[] }, // alkylsulfate ester O
    OplsRuleRow { name: "CS4", def: "[C;X4]-[O;%OC4]", overrides: &[] },
    OplsRuleRow { name: "HS4", def: "[#1]-[C;%CS4]", overrides: &[] },
    OplsRuleRow { name: "B", def: "[B;X4](-F)(-F)(-F)-F", overrides: &[] }, // tetrafluoroborate
    OplsRuleRow { name: "FBF", def: "F-[B;%B]", overrides: &[] },
    OplsRuleRow { name: "N3A", def: "[N;X2](~[C;X2]~[N;X1])~[C;X2]~[N;X1]", overrides: &[] }, // dicyanamide central N
    OplsRuleRow { name: "CZA", def: "[C;X2]~[N;%N3A]", overrides: &[] },
    OplsRuleRow { name: "NZA", def: "[N;X1]~[C;%CZA]", overrides: &[] },
];

/// The `BONDS` rows of `il.ff` between classes of [`CLP_ATOMS`].
#[rustfmt::skip]
pub const CLP_BONDS: &[OplsBondRow] = &[
    OplsBondRow { i: "CR_clp", j: "HA_clp", force_constant: 339.98565965583174, r0: 1.08 }, // 2845
    OplsBondRow { i: "CW_clp", j: "HA_clp", force_constant: 339.98565965583174, r0: 1.08 }, // 2845
    OplsBondRow { i: "CR_clp", j: "NA_clp", force_constant: 477.0554493307839, r0: 1.315 }, // 3992
    OplsBondRow { i: "CW_clp", j: "NA_clp", force_constant: 427.10325047801143, r0: 1.378 }, // 3574
    OplsBondRow { i: "CW_clp", j: "CW_clp", force_constant: 520.076481835564, r0: 1.341 }, // 4352
    OplsBondRow { i: "NA_clp", j: "CT", force_constant: 336.9980879541109, r0: 1.466 }, // 2820
    OplsBondRow { i: "F_clp", j: "CF_clp", force_constant: 367.00525812619503, r0: 1.332 }, // 3071.1
    OplsBondRow { i: "CF_clp", j: "CF_clp", force_constant: 267.99713193116634, r0: 1.529 }, // 2242.6
    OplsBondRow { i: "NT_clp", j: "CT", force_constant: 382.0028680688336, r0: 1.448 }, // 3196.6
    OplsBondRow { i: "HN_clp", j: "NT_clp", force_constant: 434.0344168260038, r0: 1.01 }, // 3632
    OplsBondRow { i: "B_clp", j: "F_clp", force_constant: 386.59177820267684, r0: 1.394 }, // 3235
    OplsBondRow { i: "FB_clp", j: "CF_clp", force_constant: 441.92160611854683, r0: 1.323 }, // 3698
    OplsBondRow { i: "CF_clp", j: "SB_clp", force_constant: 233.03059273422562, r0: 1.818 }, // 1950
    OplsBondRow { i: "SB_clp", j: "OB_clp", force_constant: 637.0697896749522, r0: 1.437 }, // 5331
    OplsBondRow { i: "NB_clp", j: "SB_clp", force_constant: 374.8804971319312, r0: 1.57 }, // 3137
    OplsBondRow { i: "FB_clp", j: "SB_clp", force_constant: 224.54588910133842, r0: 1.575 }, // 1879
    OplsBondRow { i: "N3_clp", j: "CZ_clp", force_constant: 502.62906309751435, r0: 1.31 }, // 4206
    OplsBondRow { i: "CZ_clp", j: "NZ_clp", force_constant: 650.0, r0: 1.157 }, // 5439.2
    OplsBondRow { i: "CT", j: "OC_clp", force_constant: 89.12523900573613, r0: 1.402 }, // 745.8
    OplsBondRow { i: "OS_clp", j: "SO_clp", force_constant: 637.0697896749522, r0: 1.455 }, // 5331
    OplsBondRow { i: "OC_clp", j: "SO_clp", force_constant: 213.8623326959847, r0: 1.633 }, // 1789.6
    OplsBondRow { i: "CT", j: "SO_clp", force_constant: 235.4206500956023, r0: 1.792 }, // 1970
];

/// The `ANGLES` rows of `il.ff` between classes of [`CLP_ATOMS`].
#[rustfmt::skip]
pub const CLP_ANGLES: &[OplsAngleRow] = &[
    OplsAngleRow { i: "CW_clp", j: "NA_clp", k: "CR_clp", force_constant: 70.00478011472275, theta0: 108.0 }, // 585.8
    OplsAngleRow { i: "CW_clp", j: "NA_clp", k: "CT", force_constant: 70.00478011472275, theta0: 125.6 }, // 585.8
    OplsAngleRow { i: "CR_clp", j: "NA_clp", k: "CT", force_constant: 70.00478011472275, theta0: 126.4 }, // 585.8
    OplsAngleRow { i: "NA_clp", j: "CR_clp", k: "HA_clp", force_constant: 35.002390057361374, theta0: 125.1 }, // 292.9
    OplsAngleRow { i: "NA_clp", j: "CR_clp", k: "NA_clp", force_constant: 70.00478011472275, theta0: 109.8 }, // 585.8
    OplsAngleRow { i: "NA_clp", j: "CW_clp", k: "CW_clp", force_constant: 70.00478011472275, theta0: 107.1 }, // 585.8
    OplsAngleRow { i: "NA_clp", j: "CW_clp", k: "HA_clp", force_constant: 35.002390057361374, theta0: 122.0 }, // 292.9
    OplsAngleRow { i: "CW_clp", j: "CW_clp", k: "HA_clp", force_constant: 35.002390057361374, theta0: 130.9 }, // 292.9
    OplsAngleRow { i: "NA_clp", j: "CT", k: "HC", force_constant: 37.5, theta0: 110.7 }, // 313.8
    OplsAngleRow { i: "NA_clp", j: "CT", k: "CT", force_constant: 58.35325047801147, theta0: 112.7 }, // 488.3
    OplsAngleRow { i: "F_clp", j: "CF_clp", k: "F_clp", force_constant: 76.99569789674952, theta0: 109.1 }, // 644.3
    OplsAngleRow { i: "F_clp", j: "CF_clp", k: "CF_clp", force_constant: 49.99999999999999, theta0: 109.5 }, // 418.4
    OplsAngleRow { i: "CF_clp", j: "CF_clp", k: "CF_clp", force_constant: 58.35325047801147, theta0: 112.7 }, // 488.3
    OplsAngleRow { i: "NT_clp", j: "CT", k: "CT", force_constant: 56.20219885277247, theta0: 109.5 }, // 470.3
    OplsAngleRow { i: "CT", j: "NT_clp", k: "CT", force_constant: 51.80449330783939, theta0: 107.2 }, // 433.5
    OplsAngleRow { i: "HC", j: "CT", k: "NT_clp", force_constant: 35.002390057361374, theta0: 109.5 }, // 292.9
    OplsAngleRow { i: "HN_clp", j: "NT_clp", k: "CT", force_constant: 35.002390057361374, theta0: 109.5 }, // 292.9
    OplsAngleRow { i: "HN_clp", j: "NT_clp", k: "HN_clp", force_constant: 35.002390057361374, theta0: 109.5 }, // 292.9
    OplsAngleRow { i: "F_clp", j: "B_clp", k: "F_clp", force_constant: 80.00717017208413, theta0: 109.5 }, // 669.5
    OplsAngleRow { i: "FB_clp", j: "CF_clp", k: "FB_clp", force_constant: 93.33173996175908, theta0: 107.1 }, // 781
    OplsAngleRow { i: "FB_clp", j: "CF_clp", k: "SB_clp", force_constant: 82.93499043977054, theta0: 111.7 }, // 694
    OplsAngleRow { i: "OB_clp", j: "SB_clp", k: "OB_clp", force_constant: 115.7982791586998, theta0: 118.5 }, // 969
    OplsAngleRow { i: "CF_clp", j: "SB_clp", k: "OB_clp", force_constant: 103.96749521988528, theta0: 102.6 }, // 870
    OplsAngleRow { i: "NB_clp", j: "SB_clp", k: "OB_clp", force_constant: 94.28776290630975, theta0: 113.6 }, // 789
    OplsAngleRow { i: "NB_clp", j: "SB_clp", k: "CF_clp", force_constant: 91.30019120458891, theta0: 103.5 }, // 764
    OplsAngleRow { i: "SB_clp", j: "NB_clp", k: "SB_clp", force_constant: 80.18642447418738, theta0: 125.6 }, // 671
    OplsAngleRow { i: "SB_clp", j: "CF_clp", k: "CF_clp", force_constant: 49.99999999999999, theta0: 115.9 }, // 418.4
    OplsAngleRow { i: "FB_clp", j: "CF_clp", k: "CF_clp", force_constant: 49.99999999999999, theta0: 109.5 }, // 418.4
    OplsAngleRow { i: "FB_clp", j: "SB_clp", k: "OB_clp", force_constant: 128.70458891013385, theta0: 104.1 }, // 1077
    OplsAngleRow { i: "FB_clp", j: "SB_clp", k: "NB_clp", force_constant: 107.79158699808795, theta0: 103.0 }, // 902
    OplsAngleRow { i: "CZ_clp", j: "N3_clp", k: "CZ_clp", force_constant: 43.26003824091778, theta0: 118.5 }, // 362
    OplsAngleRow { i: "N3_clp", j: "CZ_clp", k: "NZ_clp", force_constant: 50.7887189292543, theta0: 175.2 }, // 425
    OplsAngleRow { i: "OS_clp", j: "SO_clp", k: "OS_clp", force_constant: 115.7982791586998, theta0: 114.0 }, // 969
    OplsAngleRow { i: "OC_clp", j: "SO_clp", k: "OS_clp", force_constant: 148.13575525812618, theta0: 103.5 }, // 1239.6
    OplsAngleRow { i: "CT", j: "OC_clp", k: "SO_clp", force_constant: 35.91061185468451, theta0: 116.6 }, // 300.5
    OplsAngleRow { i: "HC", j: "CT", k: "OC_clp", force_constant: 58.401051625239, theta0: 109.7 }, // 488.7
    OplsAngleRow { i: "CT", j: "CT", k: "OC_clp", force_constant: 91.49139579349904, theta0: 107.8 }, // 765.6
    OplsAngleRow { i: "CT", j: "SO_clp", k: "OS_clp", force_constant: 103.96749521988528, theta0: 104.5 }, // 870
    OplsAngleRow { i: "HC", j: "CT", k: "SO_clp", force_constant: 46.641969407265776, theta0: 107.3 }, // 390.3
    OplsAngleRow { i: "CT", j: "CT", k: "SO_clp", force_constant: 69.67017208413002, theta0: 113.3 }, // 583
];

/// The `DIHEDRALS` rows of `il.ff` between classes of [`CLP_ATOMS`].
#[rustfmt::skip]
pub const CLP_DIHEDRALS: &[OplsDihedralRow] = &[
    OplsDihedralRow { i: "CW_clp", j: "NA_clp", k: "CR_clp", l: "NA_clp", f1: 0.0, f2: 4.651051625239006, f3: 0.0, f4: 0.0 }, // 0 19.46 0 0
    OplsDihedralRow { i: "CW_clp", j: "NA_clp", k: "CR_clp", l: "HA_clp", f1: 0.0, f2: 4.651051625239006, f3: 0.0, f4: 0.0 }, // 0 19.46 0 0
    OplsDihedralRow { i: "CT", j: "NA_clp", k: "CR_clp", l: "NA_clp", f1: 0.0, f2: 4.651051625239006, f3: 0.0, f4: 0.0 }, // 0 19.46 0 0
    OplsDihedralRow { i: "CT", j: "NA_clp", k: "CR_clp", l: "HA_clp", f1: 0.0, f2: 4.651051625239006, f3: 0.0, f4: 0.0 }, // 0 19.46 0 0
    OplsDihedralRow { i: "CR_clp", j: "NA_clp", k: "CW_clp", l: "CW_clp", f1: 0.0, f2: 3.0, f3: 0.0, f4: 0.0 }, // 0 12.552 0 0
    OplsDihedralRow { i: "CR_clp", j: "NA_clp", k: "CW_clp", l: "HA_clp", f1: 0.0, f2: 3.0, f3: 0.0, f4: 0.0 }, // 0 12.552 0 0
    OplsDihedralRow { i: "CT", j: "NA_clp", k: "CW_clp", l: "CW_clp", f1: 0.0, f2: 3.0, f3: 0.0, f4: 0.0 }, // 0 12.552 0 0
    OplsDihedralRow { i: "CT", j: "NA_clp", k: "CW_clp", l: "HA_clp", f1: 0.0, f2: 3.0, f3: 0.0, f4: 0.0 }, // 0 12.552 0 0
    OplsDihedralRow { i: "NA_clp", j: "CW_clp", k: "CW_clp", l: "NA_clp", f1: 0.0, f2: 10.750478011472275, f3: 0.0, f4: 0.0 }, // 0 44.98 0 0
    OplsDihedralRow { i: "NA_clp", j: "CW_clp", k: "CW_clp", l: "HA_clp", f1: 0.0, f2: 10.750478011472275, f3: 0.0, f4: 0.0 }, // 0 44.98 0 0
    OplsDihedralRow { i: "HA_clp", j: "CW_clp", k: "CW_clp", l: "HA_clp", f1: 0.0, f2: 10.750478011472275, f3: 0.0, f4: 0.0 }, // 0 44.98 0 0
    OplsDihedralRow { i: "CW_clp", j: "NA_clp", k: "CT", l: "HC", f1: 0.0, f2: 0.0, f3: 0.12404397705544933, f4: 0.0 }, // 0 0 0.519 0
    OplsDihedralRow { i: "CR_clp", j: "NA_clp", k: "CT", l: "HC", f1: 0.0, f2: 0.0, f3: 0.0, f4: 0.0 }, // 0 0 0 0
    OplsDihedralRow { i: "CW_clp", j: "NA_clp", k: "CT", l: "CT", f1: -1.709727533460803, f2: 1.4594646271510516, f3: 0.18974665391969409, f4: 0.0 }, // -7.1535 6.1064 0.7939 0
    OplsDihedralRow { i: "CR_clp", j: "NA_clp", k: "CT", l: "CT", f1: -1.2593451242829827, f2: 0.0, f3: 0.0, f4: 0.0 }, // -5.2691 0 0 0
    OplsDihedralRow { i: "NA_clp", j: "CT", k: "CT", l: "CT", f1: -1.7876912045889102, f2: 0.7562619502868069, f3: -0.28742829827915867, f4: 0.0 }, // -7.4797 3.1642 -1.2026 0
    OplsDihedralRow { i: "NA_clp", j: "CT", k: "CT", l: "HC", f1: 0.0, f2: 0.0, f3: 0.0877151051625239, f4: 0.0 }, // 0 0 0.367 0
    OplsDihedralRow { i: "F_clp", j: "CF_clp", k: "CF_clp", l: "F_clp", f1: -2.5, f2: 0.0, f3: 0.25, f4: 0.0 }, // -10.46 0 1.046 0
    OplsDihedralRow { i: "F_clp", j: "CF_clp", k: "CF_clp", l: "CF_clp", f1: 0.3, f2: 0.0, f3: 0.39999999999999997, f4: 0.0 }, // 1.2552 0 1.6736 0
    OplsDihedralRow { i: "CF_clp", j: "CF_clp", k: "CF_clp", l: "CF_clp", f1: 6.621988527724665, f2: 0.9479923518164436, f3: -1.388001912045889, f4: -2.1179971319311663 }, // 27.7064 3.9664 -5.8074 -8.8617
    OplsDihedralRow { i: "HC", j: "CT", k: "CT", l: "NT_clp", f1: -1.013001912045889, f2: -0.70901051625239, f3: 0.4729923518164436, f4: 0.0 }, // -4.2384 -2.9665 1.979 0
    OplsDihedralRow { i: "CT", j: "CT", k: "CT", l: "NT_clp", f1: 2.391993307839388, f2: -0.6739961759082217, f3: 0.55, f4: 0.0 }, // 10.0081 -2.82 2.3012 0
    OplsDihedralRow { i: "CT", j: "NT_clp", k: "CT", l: "CT", f1: 0.4159894837476099, f2: -0.1280114722753346, f3: 0.6950047801147228, f4: 0.0 }, // 1.7405 -0.5356 2.9079 0
    OplsDihedralRow { i: "HC", j: "CT", k: "NT_clp", l: "CT", f1: 0.0, f2: 0.0, f3: 0.5599904397705545, f4: 0.0 }, // 0 0 2.343 0
    OplsDihedralRow { i: "HN_clp", j: "NT_clp", k: "CT", l: "HC", f1: 0.0, f2: 0.0, f3: 0.39999999999999997, f4: 0.0 }, // 0 0 1.6736 0
    OplsDihedralRow { i: "HN_clp", j: "NT_clp", k: "CT", l: "CT", f1: -0.1900095602294455, f2: -0.4169933078393881, f3: 0.41799713193116633, f4: 0.0 }, // -0.795 -1.7447 1.7489 0
    OplsDihedralRow { i: "OB_clp", j: "SB_clp", k: "CF_clp", l: "FB_clp", f1: 0.0, f2: 0.0, f3: 0.3467973231357553, f4: 0.0 }, // 0 0 1.451 0
    OplsDihedralRow { i: "NB_clp", j: "SB_clp", k: "CF_clp", l: "FB_clp", f1: 0.0, f2: 0.0, f3: 0.3159655831739962, f4: 0.0 }, // 0 0 1.322 0
    OplsDihedralRow { i: "OB_clp", j: "SB_clp", k: "NB_clp", l: "SB_clp", f1: 0.0, f2: 0.0, f3: -0.0035850860420650094, f4: 0.0 }, // 0 0 -0.015 0
    OplsDihedralRow { i: "SB_clp", j: "NB_clp", k: "SB_clp", l: "CF_clp", f1: 7.832934990439771, f2: -2.4904397705544934, f3: -0.7636233269598469, f4: 0.0 }, // 32.773 -10.42 -3.195 0
    OplsDihedralRow { i: "F_clp", j: "CF_clp", k: "CF_clp", l: "FB_clp", f1: -2.5, f2: 0.0, f3: 0.25, f4: 0.0 }, // -10.46 0 1.046 0
    OplsDihedralRow { i: "SB_clp", j: "CF_clp", k: "CF_clp", l: "FB_clp", f1: 0.0, f2: 0.0, f3: 0.3472753346080306, f4: 0.0 }, // 0 0 1.453 0
    OplsDihedralRow { i: "SB_clp", j: "CF_clp", k: "CF_clp", l: "F_clp", f1: 0.0, f2: 0.0, f3: 0.3472753346080306, f4: 0.0 }, // 0 0 1.453 0
    OplsDihedralRow { i: "OB_clp", j: "SB_clp", k: "CF_clp", l: "CF_clp", f1: 0.0, f2: 0.0, f3: -0.1768642447418738, f4: 0.0 }, // 0 0 -0.74 0
    OplsDihedralRow { i: "NB_clp", j: "SB_clp", k: "CF_clp", l: "CF_clp", f1: -0.7394837476099426, f2: 0.0, f3: 0.0, f4: 0.0 }, // -3.094 0 0 0
    OplsDihedralRow { i: "SB_clp", j: "CF_clp", k: "CF_clp", l: "CF_clp", f1: 11.971797323135755, f2: 0.0, f3: -1.105640535372849, f4: -0.9579349904397705 }, // 50.09 0 -4.626 -4.008
    OplsDihedralRow { i: "FB_clp", j: "SB_clp", k: "NB_clp", l: "SB_clp", f1: 2.735420650095602, f2: -3.6295411089866154, f3: -0.7676864244741874, f4: 0.0 }, // 11.445 -15.186 -3.212 0
    OplsDihedralRow { i: "OS_clp", j: "SO_clp", k: "OC_clp", l: "CT", f1: 0.0, f2: 0.0, f3: 0.5930927342256214, f4: 0.0 }, // 0 0 2.4815 0
    OplsDihedralRow { i: "SO_clp", j: "OC_clp", k: "CT", l: "HC", f1: 0.0, f2: 0.0, f3: 0.4029158699808795, f4: 0.0 }, // 0 0 1.6858 0
    OplsDihedralRow { i: "SO_clp", j: "OC_clp", k: "CT", l: "CT", f1: -1.4374282982791586, f2: -0.7440965583173996, f3: 0.3570984703632887, f4: 0.0 }, // -6.0142 -3.1133 1.4941 0
    OplsDihedralRow { i: "OC_clp", j: "CT", k: "CT", l: "HC", f1: 0.0, f2: 0.0, f3: 0.49469407265774373, f4: 0.0 }, // 0 0 2.0698 0
    OplsDihedralRow { i: "OC_clp", j: "CT", k: "CT", l: "CT", f1: 1.0490678776290632, f2: -0.4367351816443594, f3: 0.7099665391969406, f4: 0.0 }, // 4.3893 -1.8273 2.9705 0
    OplsDihedralRow { i: "OS_clp", j: "SO_clp", k: "CT", l: "HC", f1: 0.0, f2: 0.0, f3: 0.38838432122370936, f4: 0.0 }, // 0 0 1.625 0
    OplsDihedralRow { i: "OS_clp", j: "SO_clp", k: "CT", l: "CT", f1: 0.0, f2: 0.0, f3: 0.3331261950286807, f4: 0.0 }, // 0 0 1.3938 0
    OplsDihedralRow { i: "SO_clp", j: "CT", k: "CT", l: "HC", f1: 0.0, f2: 0.0, f3: 0.3297562141491395, f4: 0.0 }, // 0 0 1.3797 0
    OplsDihedralRow { i: "SO_clp", j: "CT", k: "CT", l: "CT", f1: -3.8479923518164436, f2: -0.47911089866156786, f3: 0.18341300191204588, f4: 0.0 }, // -16.1 -2.0046 0.7674 0
    OplsDihedralRow { i: "NZ_clp", j: "CZ_clp", k: "N3_clp", l: "CZ_clp", f1: 0.0, f2: 0.0, f3: 0.0, f4: 0.0 }, // 0 0 0 0
];

/// The `IMPROPER` rows of `il.ff` between classes of [`CLP_ATOMS`], the
/// imidazolium ring's, in its order: "the central atom is the third in the
/// list". Its `V2/2·(1 − cos 2φ)` is `V2/2·(1 + cos(2φ − 180°))` here.
#[rustfmt::skip]
pub const CLP_IMPROPERS: &[OplsImproperRow] = &[
    OplsImproperRow { i: "CR_clp", j: "CW_clp", k: "NA_clp", l: "CT", barrier: 1.0, periodicity: 2.0, phase: 180.0 }, // 0 8.3680 0 0
    OplsImproperRow { i: "CR_clp", j: "CW_clp", k: "NA_clp", l: "HA_clp", barrier: 1.0, periodicity: 2.0, phase: 180.0 }, // 0 8.3680 0 0
    OplsImproperRow { i: "NA_clp", j: "NA_clp", k: "CR_clp", l: "HA_clp", barrier: 1.1, periodicity: 2.0, phase: 180.0 }, // 0 9.2048 0 0
    OplsImproperRow { i: "NA_clp", j: "NA_clp", k: "CR_clp", l: "CT", barrier: 1.1, periodicity: 2.0, phase: 180.0 }, // 0 9.2048 0 0
    OplsImproperRow { i: "NA_clp", j: "CW_clp", k: "CW_clp", l: "HA_clp", barrier: 1.1, periodicity: 2.0, phase: 180.0 }, // 0 9.2048 0 0
];

/// Terms neither `il.ff` nor OPLS-AA has, and the row each borrows.
///
/// An alkyl group on a sulfonylimide sulfur borrows from the alkylsulfonate
/// (its S and O) and from the perfluoroalkyl sulfonylimide (its N).
#[rustfmt::skip]
pub const CLP_ANALOGS: &[ClpAnalogRow] = &[
    ClpAnalogRow { ends: &["CT", "SB_clp"], analog: &["CT", "SO_clp"] },
    ClpAnalogRow { ends: &["CT", "CT", "SB_clp"], analog: &["CT", "CT", "SO_clp"] },
    ClpAnalogRow { ends: &["HC", "CT", "SB_clp"], analog: &["HC", "CT", "SO_clp"] },
    ClpAnalogRow { ends: &["CT", "SB_clp", "OB_clp"], analog: &["CT", "SO_clp", "OS_clp"] },
    ClpAnalogRow { ends: &["NB_clp", "SB_clp", "CT"], analog: &["NB_clp", "SB_clp", "CF_clp"] },
    ClpAnalogRow { ends: &["OB_clp", "SB_clp", "CT", "HC"], analog: &["OS_clp", "SO_clp", "CT", "HC"] },
    ClpAnalogRow { ends: &["OB_clp", "SB_clp", "CT", "CT"], analog: &["OS_clp", "SO_clp", "CT", "CT"] },
    ClpAnalogRow { ends: &["SB_clp", "CT", "CT", "HC"], analog: &["SO_clp", "CT", "CT", "HC"] },
    ClpAnalogRow { ends: &["SB_clp", "CT", "CT", "CT"], analog: &["SO_clp", "CT", "CT", "CT"] },
    ClpAnalogRow { ends: &["NB_clp", "SB_clp", "CT", "HC"], analog: &["NB_clp", "SB_clp", "CF_clp", "FB_clp"] },
    ClpAnalogRow { ends: &["NB_clp", "SB_clp", "CT", "CT"], analog: &["NB_clp", "SB_clp", "CF_clp", "CF_clp"] },
    ClpAnalogRow { ends: &["SB_clp", "NB_clp", "SB_clp", "CT"], analog: &["SB_clp", "NB_clp", "SB_clp", "CF_clp"] },
    // An ester O three bonds from an amine or ammonium N: the ammonium row of OPLS-AA,
    // which is also il.ff's NT-CT-CT-OY (ether chain on ammonium).
    ClpAnalogRow { ends: &["NT_clp", "CT", "C2E", "OS"], analog: &["N3", "CT", "CT", "OS"] },
    ClpAnalogRow { ends: &["NT", "CT", "CT", "OS"], analog: &["N3", "CT", "CT", "OS"] },
];
