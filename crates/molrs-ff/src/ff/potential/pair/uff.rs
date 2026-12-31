//! UFF van der Waals (RDKit `vdWContrib`).

use crate::ff::potential::form_kernel::{
    Coefficients, ParamColumns, Prepare, ScalarForm, StyleRefusal, eval_by_term,
};
use molrs::op::F;

/// UFF van der Waals energy `D_ij [(x_ij/r)^12 − 2 (x_ij/r)^6]`.
/// The default cutoff is twice the equilibrium separation. Set the style's
/// `cutoff_factor` to zero to evaluate the full potential during minimization.
///
/// `x1` and `D1` are per-instance columns the UFF typifier bakes onto each
/// atom; the pair's `x_ij = √(x1ᵢ x1ⱼ)`, `D_ij = √(D1ᵢ D1ⱼ)` combine them
/// as RDKit does, so the form reads each atom's own (`x11`, `x12`, `D11`,
/// `D12`).
#[derive(Clone, Copy, Debug, Default)]
pub struct UffLj;

impl ScalarForm for UffLj {
    fn eval(&self, r: &[F], p: &ParamColumns<'_>, e: &mut [F], de: &mut [F]) {
        eval_by_term(self, r, p, e, de);
    }

    /// The pair's `x_ij = √(xᵢxⱼ)`, `D_ij = √(DᵢDⱼ)`, `12·D_ij/x_ij` and its
    /// cutoff, `cutoff_factor · x_ij` (unbounded when the factor is zero).
    fn coefficients(&self, p: &ParamColumns<'_>) -> Option<Coefficients<impl Prepare + '_>> {
        let factor = p.style_input("cutoff_factor");
        Some(Coefficients::new(4, move |x: &[F], out: &mut [F]| {
            let xij = (x[0] * x[1]).sqrt();
            let dij = (x[2] * x[3]).sqrt();
            let reach = if factor > 0.0 {
                factor * xij
            } else {
                F::INFINITY
            };
            (out[0], out[1]) = (xij, dij);
            (out[2], out[3]) = (12.0 * dij / xij, reach);
        }))
    }

    fn pointwise(&self, p: &ParamColumns<'_>) -> Option<impl Fn(F, &[F]) -> (F, F) + '_> {
        let _ = p;
        Some(|r: F, c: &[F]| {
            let (xij, dij, force_scale, reach) = (c[0], c[1], c[2], c[3]);
            if r > reach {
                return (0.0, 0.0);
            }
            let inv_r = 1.0 / r;
            let rr = xij * inv_r;
            let r2u = rr * rr;
            let r6 = r2u * r2u * r2u;
            let r12 = r6 * r6;
            // RDKit: preFactor = 12·D/x · ((x/r)⁷ − (x/r)¹³) = dE/dr.
            let r7 = r6 * rr;
            let r13 = r12 * rr;
            (dij * (r12 - 2.0 * r6), force_scale * (r7 - r13))
        })
    }

    fn inputs(&self) -> Vec<String> {
        ["x11", "x12", "D11", "D12", "cutoff_factor"]
            .map(String::from)
            .to_vec()
    }

    fn check_style(&self, p: &ParamColumns<'_>) -> Result<(), StyleRefusal> {
        let factor = p.style_input("cutoff_factor");
        if !factor.is_finite() || factor < 0.0 {
            return Err(StyleRefusal::new(
                "cutoff_factor",
                "expected a finite nonnegative multiple of the equilibrium distance",
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::ff::compile::PotentialCompiler;
    use crate::ff::forcefield::ForceField;
    use crate::ff::ir::{Params, SpecialBonds};
    use crate::ff::potential::fixtures::{OneShot, assert_forces_are_negative_gradient};
    use molrs::core::{Block, Frame};
    use molrs::op::F;
    use ndarray::Array1;

    /// Two atoms with their own `x1`, `D1` columns, one `pairs` row.
    fn pair(x1: [F; 2], d1: [F; 2]) -> Frame {
        let mut atoms = Block::new();
        atoms
            .insert("x1", Array1::from_vec(x1.to_vec()).into_dyn(), None)
            .unwrap();
        atoms
            .insert("D1", Array1::from_vec(d1.to_vec()).into_dyn(), None)
            .unwrap();
        let mut frame = Frame::new();
        frame.insert("atoms", atoms);
        frame
    }

    #[test]
    fn cutoff_factor_is_relative_to_the_minimum_and_zero_disables_truncation() {
        let mut ff = ForceField::new("uff");
        ff.set_special_bonds(SpecialBonds::EXCLUDE_12_13);
        let frame = pair([3.0; 2], [0.08; 2]);
        for (factor, r, active) in [
            (0., 6., true),
            (0., 8., true),
            (2.5, 7., true),
            (2.5, 8., false),
        ] {
            let mut field = ff.clone();
            field
                .def_style(
                    "pair",
                    "uff_lj",
                    Params::from_iter([("cutoff_factor", factor)]),
                )
                .unwrap();
            let pots = PotentialCompiler::new(&field).compile(&frame).unwrap();
            let coords = [0., 0., 0., r, 0., 0.];
            let t = (3.0_f64 / r).powi(6);
            let expected = if active { 0.08 * t * (t - 2.) } else { 0. };
            assert!((pots.energy_at(&coords) - expected).abs() < 1e-13);
            assert_forces_are_negative_gradient(&pots, &coords, 1e-7);
        }
        ff.def_style(
            "pair",
            "uff_lj",
            Params::from_iter([("cutoff_factor", -1.)]),
        )
        .unwrap();
        assert!(PotentialCompiler::new(&ff).compile(&frame).is_err());
    }

    /// `D_ij [(x_ij/r)¹² − 2 (x_ij/r)⁶]` with the geometric `x_ij`, `D_ij`
    /// of the atoms' columns, and nothing beyond `2 x_ij`; the type rows a
    /// per-instance style is handed price nothing.
    #[test]
    fn energy_combines_the_atoms_columns_geometrically() {
        let mut ff = ForceField::new("uff");
        ff.set_special_bonds(SpecialBonds::EXCLUDE_12_13);
        ff.def_style("pair", "uff_lj", Params::new()).unwrap();
        let (x1, d1) = ([3.5, 3.1], [0.06, 0.09]);
        let pots = PotentialCompiler::new(&ff).compile(&pair(x1, d1)).unwrap();
        let (xij, dij) = ((x1[0] * x1[1]).sqrt(), (d1[0] * d1[1]).sqrt());
        for r in [2.9, 3.4, 4.8] {
            let s6 = (xij / r).powi(6);
            let want = dij * (s6 * s6 - 2.0 * s6);
            let got = pots.energy_at(&[0.0, 0.0, 0.0, r, 0.0, 0.0]);
            assert!((got - want).abs() < 1e-12, "r = {r}: {got} vs {want}");
        }
        assert_eq!(
            pots.energy_at(&[0.0, 0.0, 0.0, 2.0 * xij + 0.1, 0.0, 0.0]),
            0.0
        );
        let coords = [0.1, -0.2, 0.3, 2.9, 0.5, -0.6];
        assert_forces_are_negative_gradient(&pots, &coords, 1e-6);
    }
}
