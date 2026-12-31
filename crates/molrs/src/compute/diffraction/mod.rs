//! Diffraction / structure-factor analyzers ported from
//! `freud.diffraction`.
//!
//! | Method | Measures |
//! |--------|----------|
//! | [`StaticStructureFactorDebye`] | closed-form Debye `S(k) = N⁻¹ Σ_{i,j} sin(k·r_ij)/(k·r_ij)` on a user k grid (Å⁻¹) |
//! | [`StaticStructureFactorDirect`] | direct k-grid evaluation of `S(k)` from `⟨\|ρ(k)\|²⟩` |
//! | [`DiffractionPattern`] | 2-D FFT diffraction image of a projected snapshot |

mod debye;
mod diffraction_pattern;
mod direct;

pub use debye::{
    StaticStructureFactorDebye, StaticStructureFactorDebyeInput, StaticStructureFactorDebyeResult,
};
pub use diffraction_pattern::{
    DiffractionPattern, DiffractionPatternInput, DiffractionPatternResult,
};
pub use direct::{
    StaticStructureFactorDirect, StaticStructureFactorDirectInput,
    StaticStructureFactorDirectResult,
};

/// Both structure factors normalize by the number of scatterers.
fn validate_scatterers(
    positions: ndarray::ArrayView2<'_, crate::op::F>,
) -> Result<(), super::ComputeError> {
    if positions.ncols() != 3 {
        return Err(super::ComputeError::BadShape {
            expected: "positions N × 3".into(),
            got: format!("N × {}", positions.ncols()),
        });
    }
    if positions.nrows() == 0 {
        return Err(super::ComputeError::EmptyInput);
    }
    Ok(())
}
