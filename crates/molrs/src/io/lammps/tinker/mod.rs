//! LAMMPS AMOEBA/HIPPO parameter files with one multipole per type.

mod edit;
mod prm;

use std::io::Result;

use super::fields::number;
use crate::io::invalid_data;
use crate::op::{F, Mat3, Vec3};
pub use edit::TinkerMultipoles;
pub use prm::{TinkerPrm, TinkerSite};

// AMOEBA's conversion in LAMMPS. Use its value both ways, including for
// extended local frames. Buckingham quadrupoles have no extra factor here.
const ANGSTROM_PER_BOHR: F = 0.529_177_210_67;

/// One local Tinker multipole. The public moments are in e·Å and e·Å².
/// The file holds e·bohr and e·bohr². Keep those exact values on input.
#[derive(Clone, Debug, PartialEq)]
pub struct TinkerMultipole {
    type_id: i32,
    axes: Vec<i32>,
    keyword: String,
    charge: F,
    dipole_au: Vec3,
    quadrupole_au: Mat3,
}

impl TinkerMultipole {
    /// Construct a signed-axis record. Negative axes designate, for example,
    /// a bisector. Type IDs need not be distinct when atoms share a type.
    ///
    /// # Errors
    ///
    /// Rejects a nonpositive type, an invalid axis, non-finite values, a
    /// nonsymmetric quadrupole, or a keyword other than `multipole` or its
    /// hyphenated extensions. Extension semantics belong to the pair style.
    pub fn new(
        type_id: i32,
        axes: Vec<i32>,
        charge: F,
        dipole: Vec3,
        quadrupole: Mat3,
        keyword: String,
    ) -> Result<Self> {
        let dipole_au = dipole.map(|v| v / ANGSTROM_PER_BOHR);
        let quadrupole_au = quadrupole.map(|row| row.map(|v| v / ANGSTROM_PER_BOHR.powi(2)));
        Self {
            type_id,
            axes,
            keyword,
            charge,
            dipole_au,
            quadrupole_au,
        }
        .checked()
    }

    fn checked(self) -> Result<Self> {
        let tagged = self.keyword.strip_prefix("multipole-").is_some_and(|tag| {
            tag.split('-').all(|word| {
                !word.is_empty() && word.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
            })
        });
        if self.type_id <= 0
            || self.axes.len() > 3
            || self.axes.iter().any(|&v| v == 0 || v == i32::MIN)
            || !(self.keyword == "multipole" || tagged)
        {
            return Err(invalid_data(
                "invalid multipole keyword, Tinker type or signed axes",
            ));
        }
        let q = self.quadrupole_au;
        if !self.charge.is_finite()
            || !self
                .dipole_au
                .iter()
                .chain(q.iter().flatten())
                .all(|v| v.is_finite())
        {
            return Err(invalid_data("non-finite Tinker multipole"));
        }
        // Only the lower triangle is stored. Ignore roundoff from a tensor
        // rotation and mirror the stored values when comparing records.
        let mut result = self;
        for (i, row) in q.iter().enumerate().skip(1) {
            for (j, &lower) in row[..i].iter().enumerate() {
                let upper = q[j][i];
                let tolerance = 64. * F::EPSILON * lower.abs().max(upper.abs()).max(1.);
                if (lower - upper).abs() > tolerance {
                    return Err(invalid_data("expected a symmetric quadrupole"));
                }
                result.quadrupole_au[j][i] = lower;
            }
        }
        Ok(result)
    }

    /// The central Tinker type.
    pub fn type_id(&self) -> i32 {
        self.type_id
    }
    /// Signed references in the declared axis order.
    pub fn axes(&self) -> &[i32] {
        &self.axes
    }
    /// The record keyword, including a pair-style extension if present.
    pub fn keyword(&self) -> &str {
        &self.keyword
    }
    /// Monopole in elementary charges.
    pub fn charge(&self) -> F {
        self.charge
    }
    /// Local dipole in e·Å.
    pub fn dipole(&self) -> Vec3 {
        self.dipole_au.map(|v| v * ANGSTROM_PER_BOHR)
    }
    /// Symmetric local quadrupole in e·Å².
    pub fn quadrupole(&self) -> Mat3 {
        self.quadrupole_au
            .map(|row| row.map(|v| v * ANGSTROM_PER_BOHR.powi(2)))
    }

    /// The five PRM lines, without a final newline.
    pub fn record(&self) -> String {
        let mut text = format!("{} {}", self.keyword, self.type_id);
        for id in &self.axes {
            text.push_str(&format!(" {id}"));
        }
        text.push(' ');
        text.push_str(&number(self.charge).expect("validated charge"));
        let q = &self.quadrupole_au;
        for row in [&self.dipole_au[..], &q[0][..1], &q[1][..2], &q[2][..]] {
            text.push('\n');
            for &v in row {
                text.push(' ');
                text.push_str(&number(v).expect("validated moment"));
            }
        }
        text
    }
}
