//! A literal single-atom assignment for a LAMMPS input script.

use std::io::Result;

use super::fields::number;
use crate::io::invalid_data;
use crate::op::{F, Idx, Vec3};

/// Address one existing LAMMPS atom by positive numeric ID.
///
/// Each method emits one complete `set atom` command, without a newline.
/// Numbers use 17 significant digits to round-trip through a double.
/// Supply values in the engine's current unit style.
///
/// ```
/// use molrs::io::lammps::LammpsAtomSet;
/// let site = LammpsAtomSet::new(42)?;
/// assert_eq!(site.charge(-0.5)?, "set atom 42 charge -0.5");
/// assert_eq!(site.position([1.,2.,3.])?, "set atom 42 x 1 y 2 z 3");
/// # Ok::<(), std::io::Error>(())
/// ```
#[derive(Debug, Clone, Copy)]
pub struct LammpsAtomSet(Idx);

impl LammpsAtomSet {
    /// Select an explicit numeric atom ID.
    ///
    /// # Errors
    ///
    /// Refuses zero or an ID outside the signed 64-bit engine range.
    pub fn new(atom_id: Idx) -> Result<Self> {
        if atom_id == 0 || atom_id > i64::MAX as Idx {
            return Err(invalid_data("expected a positive signed 64-bit atom ID"));
        }
        Ok(Self(atom_id))
    }

    /// Assign the site's charge.
    ///
    /// # Errors
    ///
    /// Refuses non-finite values.
    pub fn charge(&self, charge: F) -> Result<String> {
        Ok(format!("set atom {} charge {}", self.0, number(charge)?))
    }

    /// Assign all three Cartesian coordinates in one command.
    ///
    /// # Errors
    ///
    /// Refuses any non-finite component.
    pub fn position(&self, [x, y, z]: Vec3) -> Result<String> {
        Ok(format!(
            "set atom {} x {} y {} z {}",
            self.0,
            number(x)?,
            number(y)?,
            number(z)?
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numeric_commands_keep_atom_id_order_and_small_values() {
        let target = LammpsAtomSet::new(43).unwrap();
        assert_eq!(target.charge(-0.25).unwrap(), "set atom 43 charge -0.25");
        assert_eq!(
            target.position([0., 1.25, -0.00003125]).unwrap(),
            "set atom 43 x 0 y 1.25 z -3.1250000000000001e-05"
        );
        for q in [
            0.1,
            -0.,
            1e-4,
            1e17,
            9999999999999998.,
            F::MIN_POSITIVE,
            F::MAX,
            F::from_bits(1),
        ] {
            let cmd = target.charge(q).unwrap();
            let token = cmd.strip_prefix("set atom 43 charge ").unwrap();
            assert_eq!(token.parse::<F>().unwrap().to_bits(), q.to_bits());
        }
    }

    #[test]
    fn refuses_invalid_ids_and_nonfinite_values() {
        for id in [0, Idx::MAX] {
            assert!(LammpsAtomSet::new(id).is_err());
        }
        let target = LammpsAtomSet::new(1).unwrap();
        for v in [F::NAN, F::INFINITY, F::NEG_INFINITY] {
            assert!(target.charge(v).is_err());
            for axis in 0..3 {
                let mut p = [0.; 3];
                p[axis] = v;
                assert!(target.position(p).is_err());
            }
        }
    }
}
