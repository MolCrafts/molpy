//! Preserve the stated point-charge prefactor when OpenMM constructs its native force.
//! XML atom and residue attributes continue to carry the physical elementary charges.

use crate::core::constants::openmm_coulomb_real;

const PREFIX: &str = "_molpy_coulomb_real = ";
const APPLY: &str = r#"def _apply_molpy_coulomb(system, scale, source_k):
    import openmm
    forces = [f for f in system.getForces() if isinstance(f, openmm.NonbondedForce)]
    if len(forces) != 1:
        raise ValueError("Cannot identify the native Coulomb force")
    f = forces[0]
    marker = "molpyCoulombPrefactorKcalAngstrom"
    globals_ = {f.getGlobalParameterName(i): f.getGlobalParameterDefaultValue(i) for i in range(f.getNumGlobalParameters())}
    if marker in globals_:
        if globals_[marker] != source_k:
            raise ValueError("Conflicting Coulomb prefactors in the same OpenMM force")
        return
    f.addGlobalParameter(marker, source_k)
    for i in range(f.getNumParticles()):
        q, sigma, epsilon = f.getParticleParameters(i)
        f.setParticleParameters(i, q*scale, sigma, epsilon)
    for i in range(f.getNumExceptions()):
        a, b, qq, sigma, epsilon = f.getExceptionParameters(i)
        f.setExceptionParameters(i, a, b, qq*scale*scale, sigma, epsilon)
    for i in range(f.getNumParticleParameterOffsets()):
        name, atom, q, sigma, epsilon = f.getParticleParameterOffset(i)
        f.setParticleParameterOffset(i, name, atom, q*scale, sigma, epsilon)
    for i in range(f.getNumExceptionParameterOffsets()):
        name, pair, qq, sigma, epsilon = f.getExceptionParameterOffset(i)
        f.setExceptionParameterOffset(i, name, pair, qq*scale*scale, sigma, epsilon)
"#;

pub(super) fn script(value: f64) -> String {
    format!(
        "{PREFIX}{value:?}\n{APPLY}_apply_molpy_coulomb(sys, (_molpy_coulomb_real/{:?})**0.5, _molpy_coulomb_real)\n",
        openmm_coulomb_real()
    )
}

/// Treat only our exact script as data. Never evaluate Python when reading a force field.
pub(super) fn read_script(text: &str) -> Option<f64> {
    let text = text.trim();
    let (value, _) = text.strip_prefix(PREFIX)?.split_once('\n')?;
    let value: f64 = value.parse().ok()?;
    (value.is_finite() && value >= 0.0 && script(value).trim() == text).then_some(value)
}
