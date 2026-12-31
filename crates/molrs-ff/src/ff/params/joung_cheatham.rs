//! Joung and Cheatham monovalent ion parameters for Ewald electrostatics.
//!
//! J. Phys. Chem. B 112 (2008), 9020–9041, DOI 10.1021/jp8001614.
//! AMBER frcmod.ionsjc_{tip3p,spce,tip4pew} conventions. Radii are half
//! the separation at the Lennard-Jones minimum in Å, well depths in kcal/mol.

use super::{ParmMassRow, ParmNonbondedRow, ParmTable, ParmType};

const fn mass(atom_type: &'static str, mass: f64, polarizability: f64) -> ParmMassRow {
    ParmMassRow {
        atom_type,
        mass,
        polarizability,
    }
}

const MASSES: &[ParmMassRow] = &[
    mass("Li+", 6.94, 0.029),
    mass("Na+", 22.99, 0.250),
    mass("K+", 39.10, 1.060),
    mass("Rb+", 85.47, 0.0),
    mass("Cs+", 132.91, 0.0),
    mass("F-", 19.00, 0.320),
    mass("Cl-", 35.45, 0.0),
    mass("Br-", 79.90, 0.0),
    mass("I-", 126.9, 0.0),
];

const fn pairs(rows: [(f64, f64); 9]) -> [ParmNonbondedRow; 9] {
    let mut pairs = [ParmNonbondedRow {
        atom_type: ParmType(0),
        r_min_half: 0.0,
        epsilon: 0.0,
    }; 9];
    let mut i = 0;
    while i < rows.len() {
        let (r_min_half, epsilon) = rows[i];
        pairs[i] = ParmNonbondedRow {
            atom_type: ParmType(i as u8),
            r_min_half,
            epsilon,
        };
        i += 1;
    }
    pairs
}

/// Ions for TIP3P water.
pub const TIP3P: ParmTable = ParmTable {
    name: "frcmod.ionsjc_tip3p",
    masses: MASSES,
    bonds: &[],
    angles: &[],
    dihedrals: &[],
    impropers: &[],
    nonbonded: &pairs([
        (1.025, 0.0279896),
        (1.369, 0.0874393),
        (1.705, 0.1936829),
        (1.813, 0.3278219),
        (1.976, 0.4065394),
        (2.303, 0.0033640),
        (2.513, 0.0355910),
        (2.608, 0.0586554),
        (2.860, 0.0536816),
    ]),
};

/// Ions for SPC/E water.
pub const SPCE: ParmTable = ParmTable {
    name: "frcmod.ionsjc_spce",
    nonbonded: &pairs([
        (0.791, 0.3367344),
        (1.212, 0.3526418),
        (1.593, 0.4297054),
        (1.737, 0.4451036),
        (2.021, 0.0898565),
        (2.257, 0.0074005),
        (2.711, 0.0127850),
        (2.751, 0.0269586),
        (2.919, 0.0427845),
    ]),
    ..TIP3P
};

/// Ions for TIP4P-Ew water.
pub const TIP4PEW: ParmTable = ParmTable {
    name: "frcmod.ionsjc_tip4pew",
    nonbonded: &pairs([
        (0.808, 0.1039884),
        (1.226, 0.1684375),
        (1.590, 0.2794651),
        (1.709, 0.4331494),
        (1.888, 0.3944318),
        (2.538, 0.0015752),
        (2.760, 0.0116615),
        (2.768, 0.0303773),
        (2.952, 0.0417082),
    ]),
    ..TIP3P
};
