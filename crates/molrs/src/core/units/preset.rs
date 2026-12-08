//! Engine-neutral unit-system presets: [`UnitPreset`].

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use super::{UnitRegistry, UnitStyle, UnitsError};
use crate::op::F;

use crate::core::constants::{COULOMB_REAL, GAS_CONSTANT};
use crate::core::unit_factors::{J_TO_KJ, KCAL_ANGSTROM_TO_KJ_NM};

/// One of the ten named dimensions every [`UnitPreset`] reports.
///
/// A *dimension* is the kind of quantity (length, energy, …), independent of
/// the unit it is written in; a preset fixes one unit per dimension. Each
/// variant's doc gives its unit in the `real` preset, the preset the schema
/// document displays units in.
///
/// [`name`](Self::name) is the preset table key, so
/// `preset.unit(dim.name())` is the preset's unit for that dimension.
/// [`ALL`](Self::ALL) is the single list of those keys, in the order of the
/// LAMMPS `units` documentation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PresetDim {
    /// Mass (`real`: g/mol).
    Mass,
    /// Length (`real`: Å).
    Length,
    /// Time (`real`: fs).
    Time,
    /// Energy (`real`: kcal/mol).
    Energy,
    /// Temperature (`real`: K).
    Temperature,
    /// Charge (`real`: e, the elementary charge).
    Charge,
    /// Pressure (`real`: atm).
    Pressure,
    /// Velocity (`real`: Å/fs).
    Velocity,
    /// Force (`real`: kcal/(mol·Å)).
    Force,
    /// Mass density (`real`: g/cm³).
    Density,
}

impl PresetDim {
    /// Every dimension, in preset table order.
    pub const ALL: [PresetDim; 10] = [
        PresetDim::Mass,
        PresetDim::Length,
        PresetDim::Time,
        PresetDim::Energy,
        PresetDim::Temperature,
        PresetDim::Charge,
        PresetDim::Pressure,
        PresetDim::Velocity,
        PresetDim::Force,
        PresetDim::Density,
    ];

    /// The preset table key (`"mass"`, `"length"`, …).
    pub fn name(self) -> &'static str {
        match self {
            PresetDim::Mass => "mass",
            PresetDim::Length => "length",
            PresetDim::Time => "time",
            PresetDim::Energy => "energy",
            PresetDim::Temperature => "temperature",
            PresetDim::Charge => "charge",
            PresetDim::Pressure => "pressure",
            PresetDim::Velocity => "velocity",
            PresetDim::Force => "force",
            PresetDim::Density => "density",
        }
    }
}

/// One unit-system view: ten unit names plus the Boltzmann and Coulomb
/// constants expressed in that system.
///
/// The presets named after a LAMMPS `units` style (`"real"`, `"metal"`,
/// `"lj"`, …) carry that [`UnitStyle`]: their constants — `k_B`, the Coulomb
/// constant, [`ftm2v`](Self::ftm2v), [`mvv2e`](Self::mvv2e),
/// [`nktv2p`](Self::nktv2p) — are LAMMPS's own literals
/// ([`UnitStyle::constants`]), not values derived from CODATA. Any other
/// preset (`openmm`, one built with [`new`](Self::new)) derives the step
/// factors from its unit names through the [`UnitRegistry`]. Callers compose
/// conversions themselves — there is no `convert(value, from, to)` façade.
///
/// Reference: LAMMPS `units` command,
/// <https://docs.lammps.org/units.html>; Thompson et al.,
/// *Comput. Phys. Commun.* **271** (2022) 108171.
#[derive(Clone, Debug)]
pub struct UnitPreset {
    name: String,
    /// The LAMMPS style whose constants this preset carries; `None` for a
    /// preset that is no LAMMPS style.
    style: Option<UnitStyle>,
    units: HashMap<&'static str, String>,
    boltzmann: F,
    coulomb: F,
}

impl UnitPreset {
    /// A preset of the caller's own: `units` gives the unit expression of
    /// each of the ten [`PresetDim`]s (keyed by [`PresetDim::name`]),
    /// `boltzmann` and `coulomb` the two constants in those units.
    ///
    /// # Errors
    ///
    /// `Err` naming the key for a missing dimension, a key that is not a
    /// dimension, or an empty unit expression. (Whether the expressions
    /// parse is the [`UnitRegistry`](super::UnitRegistry)'s question, asked
    /// when a unit is used.)
    pub fn new<K: AsRef<str>, V: Into<String>>(
        name: impl Into<String>,
        units: impl IntoIterator<Item = (K, V)>,
        boltzmann: F,
        coulomb: F,
    ) -> Result<Self, String> {
        let name = name.into();
        let mut table: HashMap<&'static str, String> = HashMap::new();
        for (key, unit) in units {
            let key = key.as_ref();
            let dim = PresetDim::ALL
                .into_iter()
                .find(|d| d.name() == key)
                .ok_or_else(|| {
                    format!("unit preset `{name}`: `{key}` is not a preset dimension")
                })?;
            let unit: String = unit.into();
            if unit.trim().is_empty() {
                return Err(format!("unit preset `{name}`: `{key}` has an empty unit"));
            }
            table.insert(dim.name(), unit);
        }
        if let Some(missing) = PresetDim::ALL
            .iter()
            .find(|d| !table.contains_key(d.name()))
        {
            return Err(format!(
                "unit preset `{name}` does not give a unit for `{}`",
                missing.name()
            ));
        }
        Ok(Self {
            name,
            style: None,
            units: table,
            boltzmann,
            coulomb,
        })
    }

    /// The preset of LAMMPS style `style`: its unit names, and its `boltz`
    /// and `qqr2e` as the Boltzmann and Coulomb constants.
    fn of_style(style: UnitStyle, units: [(&'static str, &'static str); 10]) -> Self {
        let constants = style.constants();
        Self {
            name: style.name().to_owned(),
            style: Some(style),
            units: units.into_iter().map(|(k, v)| (k, v.to_owned())).collect(),
            boltzmann: constants.boltz,
            coulomb: constants.qqr2e,
        }
    }

    /// LAMMPS `real`: Å, kcal/mol, fs, e.
    pub fn real() -> Self {
        Self::of_style(
            UnitStyle::Real,
            [
                ("mass", "gram_per_mole"),
                ("length", "angstrom"),
                ("time", "femtosecond"),
                ("energy", "kilocalorie_per_mole"),
                ("temperature", "kelvin"),
                ("charge", "elementary_charge"),
                ("pressure", "atmosphere"),
                ("velocity", "angstrom / femtosecond"),
                ("force", "kilocalorie_per_mole / angstrom"),
                ("density", "gram / centimeter ** 3"),
            ],
        )
    }

    /// LAMMPS `metal`: Å, eV, ps, e.
    pub fn metal() -> Self {
        Self::of_style(
            UnitStyle::Metal,
            [
                ("mass", "gram_per_mole"),
                ("length", "angstrom"),
                ("time", "picosecond"),
                ("energy", "electron_volt"),
                ("temperature", "kelvin"),
                ("charge", "elementary_charge"),
                ("pressure", "bar"),
                ("velocity", "angstrom / picosecond"),
                ("force", "electron_volt / angstrom"),
                ("density", "gram / centimeter ** 3"),
            ],
        )
    }

    /// SI: kg, m, s, J.
    pub fn si() -> Self {
        Self::of_style(
            UnitStyle::Si,
            [
                ("mass", "kilogram"),
                ("length", "meter"),
                ("time", "second"),
                ("energy", "joule"),
                ("temperature", "kelvin"),
                ("charge", "coulomb"),
                ("pressure", "pascal"),
                ("velocity", "meter / second"),
                ("force", "newton"),
                ("density", "kilogram / meter ** 3"),
            ],
        )
    }

    /// CGS.
    pub fn cgs() -> Self {
        Self::of_style(
            UnitStyle::Cgs,
            [
                ("mass", "gram"),
                ("length", "centimeter"),
                ("time", "second"),
                ("energy", "erg"),
                ("temperature", "kelvin"),
                ("charge", "statcoulomb"),
                ("pressure", "dyne / centimeter ** 2"),
                ("velocity", "centimeter / second"),
                ("force", "dyne"),
                ("density", "gram / centimeter ** 3"),
            ],
        )
    }

    /// Atomic / `electron` units.
    pub fn electron() -> Self {
        Self::of_style(
            UnitStyle::Electron,
            [
                ("mass", "amu"),
                ("length", "bohr"),
                ("time", "femtosecond"),
                ("energy", "hartree"),
                ("temperature", "kelvin"),
                ("charge", "elementary_charge"),
                ("pressure", "pascal"),
                ("velocity", "bohr / femtosecond"),
                ("force", "hartree / bohr"),
                ("density", "amu / bohr ** 3"),
            ],
        )
    }

    /// Reduced LJ units. Numeric constants are 1; names follow the registry's
    /// `lj_*` definitions (`UnitRegistry::define_lj_units`, or
    /// `define_lj_sigma` for the length scale alone).
    pub fn lj() -> Self {
        Self::of_style(
            UnitStyle::Lj,
            [
                ("mass", "lj_mass"),
                ("length", "lj_sigma"),
                ("time", "lj_tau"),
                ("energy", "lj_epsilon"),
                ("temperature", "lj_epsilon_over_kB"),
                ("charge", "lj_charge"),
                ("pressure", "lj_epsilon / lj_sigma ** 3"),
                ("velocity", "lj_sigma / lj_tau"),
                ("force", "lj_epsilon / lj_sigma"),
                ("density", "lj_mass / lj_sigma ** 3"),
            ],
        )
    }

    /// Microscopic (`micro`) style.
    pub fn micro() -> Self {
        Self::of_style(
            UnitStyle::Micro,
            [
                ("mass", "picogram"),
                ("length", "micrometer"),
                ("time", "microsecond"),
                ("energy", "picogram * micrometer ** 2 / microsecond ** 2"),
                ("temperature", "kelvin"),
                ("charge", "picocoulomb"),
                ("pressure", "picogram / (micrometer * microsecond ** 2)"),
                ("velocity", "micrometer / microsecond"),
                ("force", "picogram * micrometer / microsecond ** 2"),
                ("density", "picogram / micrometer ** 3"),
            ],
        )
    }

    /// Nanoscopic (`nano`) style.
    pub fn nano() -> Self {
        Self::of_style(
            UnitStyle::Nano,
            [
                ("mass", "attogram"),
                ("length", "nanometer"),
                ("time", "nanosecond"),
                ("energy", "attogram * nanometer ** 2 / nanosecond ** 2"),
                ("temperature", "kelvin"),
                ("charge", "elementary_charge"),
                ("pressure", "attogram / (nanometer * nanosecond ** 2)"),
                ("velocity", "nanometer / nanosecond"),
                ("force", "attogram * nanometer / nanosecond ** 2"),
                ("density", "attogram / nanometer ** 3"),
            ],
        )
    }

    /// OpenMM's (and GROMACS's) unit system: nm, kJ/mol, ps, e.
    ///
    /// Not a LAMMPS style. `k_B` is the exact molar gas constant in
    /// kJ·mol⁻¹·K⁻¹ (`R / 1000`), and the Coulomb constant is
    /// [`COULOMB_REAL`] in kJ·nm·mol⁻¹·e⁻² (through the unit registry), so
    /// it prices charges exactly as the `real` preset does.
    pub fn openmm() -> Self {
        let units = [
            ("mass", "gram_per_mole"),
            ("length", "nanometer"),
            ("time", "picosecond"),
            ("energy", "kilojoule_per_mole"),
            ("temperature", "kelvin"),
            ("charge", "elementary_charge"),
            ("pressure", "bar"),
            ("velocity", "nanometer / picosecond"),
            ("force", "kilojoule_per_mole / nanometer"),
            ("density", "gram / centimeter ** 3"),
        ];
        Self {
            name: "openmm".to_owned(),
            style: None,
            units: units.into_iter().map(|(k, v)| (k, v.to_owned())).collect(),
            boltzmann: GAS_CONSTANT * J_TO_KJ.get(),
            coulomb: COULOMB_REAL * KCAL_ANGSTROM_TO_KJ_NM.get(),
        }
    }

    /// The names [`builtin`](Self::builtin) knows, in its order: the LAMMPS
    /// `units` styles and `openmm`.
    pub const BUILTIN: [&'static str; 9] = [
        "real", "metal", "si", "cgs", "electron", "lj", "micro", "nano", "openmm",
    ];

    /// The built-in preset `name` — a LAMMPS `units` style, or `openmm` —
    /// as its constructor builds it; `None` for any other name. Unlike
    /// [`lookup_unit_preset`], never a preset registered or replaced at run time.
    pub fn builtin(name: &str) -> Option<Self> {
        Some(match name {
            "real" => Self::real(),
            "metal" => Self::metal(),
            "si" => Self::si(),
            "cgs" => Self::cgs(),
            "electron" => Self::electron(),
            "lj" => Self::lj(),
            "micro" => Self::micro(),
            "nano" => Self::nano(),
            "openmm" => Self::openmm(),
            _ => return None,
        })
    }

    /// Preset name (`"real"`, `"metal"`, …).
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The LAMMPS style whose constants this preset carries: `Some` for the
    /// built-in presets named after a style, `None` for `openmm` and for a
    /// preset of the caller's own.
    pub fn style(&self) -> Option<UnitStyle> {
        self.style
    }

    /// Boltzmann constant in this system's energy / temperature units.
    pub fn boltzmann(&self) -> F {
        self.boltzmann
    }

    /// Coulomb constant in this system's energy · length / charge² units.
    pub fn coulomb(&self) -> F {
        self.coulomb
    }

    /// Unit name for `dimension`, or `None` if the preset does not define it.
    pub fn unit(&self, dimension: &str) -> Option<&str> {
        self.units.get(dimension).map(String::as_str)
    }

    /// The factor that takes a quantity of dimension `dim` from this
    /// preset's unit to `to`'s: `value_in_to = value * factor`. The same
    /// preset (by name) is exactly `1.0`.
    ///
    /// # Errors
    ///
    /// One side is the reduced `lj` system and the other is not (reduced
    /// units convert to nothing without the reference scales), a preset has
    /// no unit for `dim`, or the unit registry cannot convert between the
    /// two unit names.
    pub fn factor_to(&self, to: &UnitPreset, dim: PresetDim) -> Result<F, String> {
        const LJ: &str = "lj";
        if self.name == to.name {
            return Ok(1.0);
        }
        if (self.name == LJ) != (to.name == LJ) {
            return Err(format!(
                "a quantity in `{}` units cannot be stated in `{}` units: reduced lj units \
                 convert to no other system",
                self.name, to.name
            ));
        }
        let unit_of = |preset: &UnitPreset| {
            preset
                .unit(dim.name())
                .map(str::to_owned)
                .ok_or_else(|| format!("unit preset `{}` has no {} unit", preset.name, dim.name()))
        };
        let (source, target) = (unit_of(self)?, unit_of(to)?);
        UnitRegistry::global()
            .factor(&source, &target)
            .map_err(|e| format!("{} from {source} to {target}: {e}", dim.name()))
    }

    /// LAMMPS `force->ftm2v`: this system's force·time/mass → velocity.
    ///
    /// A LAMMPS style's is its literal ([`UnitConstants::ftm2v`](super::UnitConstants),
    /// `1/48.88821291²` in `real`, 1 in `lj`); any other preset's is derived
    /// from its unit names through the registry.
    ///
    /// # Errors
    ///
    /// [`UnitsError`] when the registry does not know a unit of a preset
    /// that is no LAMMPS style.
    pub fn ftm2v(&self) -> Result<F, UnitsError> {
        if let Some(style) = self.style {
            return Ok(style.constants().ftm2v);
        }
        let from = format!("({})*({})/({})", self.force(), self.time(), self.mass());
        UnitRegistry::global().factor(&from, self.velocity())
    }

    /// LAMMPS `force->mvv2e`: this system's mass·velocity² → energy.
    ///
    /// A LAMMPS style's is its literal (`48.88821291²` in `real`); any other
    /// preset's is derived from its unit names.
    ///
    /// # Errors
    ///
    /// As [`ftm2v`](Self::ftm2v).
    pub fn mvv2e(&self) -> Result<F, UnitsError> {
        if let Some(style) = self.style {
            return Ok(style.constants().mvv2e);
        }
        let from = format!("({})*({})**2", self.mass(), self.velocity());
        UnitRegistry::global().factor(&from, self.energy())
    }

    /// LAMMPS `force->nktv2p`: this system's energy/length³ → pressure.
    ///
    /// A LAMMPS style's is its literal (68568.415 in `real`, 1.6021765e6 in
    /// `metal`); any other preset's is derived from its unit names.
    ///
    /// # Errors
    ///
    /// As [`ftm2v`](Self::ftm2v).
    pub fn nktv2p(&self) -> Result<F, UnitsError> {
        if let Some(style) = self.style {
            return Ok(style.constants().nktv2p);
        }
        let from = format!("({})/({})**3", self.energy(), self.length());
        UnitRegistry::global().factor(&from, self.pressure())
    }

    pub fn mass(&self) -> &str {
        self.unit("mass").expect("preset defines mass")
    }
    pub fn length(&self) -> &str {
        self.unit("length").expect("preset defines length")
    }
    pub fn time(&self) -> &str {
        self.unit("time").expect("preset defines time")
    }
    pub fn energy(&self) -> &str {
        self.unit("energy").expect("preset defines energy")
    }
    pub fn temperature(&self) -> &str {
        self.unit("temperature")
            .expect("preset defines temperature")
    }
    pub fn charge(&self) -> &str {
        self.unit("charge").expect("preset defines charge")
    }
    pub fn pressure(&self) -> &str {
        self.unit("pressure").expect("preset defines pressure")
    }
    pub fn velocity(&self) -> &str {
        self.unit("velocity").expect("preset defines velocity")
    }
    pub fn force(&self) -> &str {
        self.unit("force").expect("preset defines force")
    }
    pub fn density(&self) -> &str {
        self.unit("density").expect("preset defines density")
    }
}

/// Named registry of [`UnitPreset`]s. Built-ins are pre-registered; callers
/// extend it with [`register`](Self::register).
pub struct UnitPresetRegistry {
    inner: HashMap<String, UnitPreset>,
}

impl UnitPresetRegistry {
    /// Empty registry (no built-ins).
    pub fn empty() -> Self {
        Self {
            inner: HashMap::new(),
        }
    }

    /// Built-in presets: the LAMMPS styles real, metal, si, cgs, electron,
    /// lj, micro and nano, plus openmm.
    pub fn new() -> Self {
        let mut reg = Self::empty();
        for name in [
            "real", "metal", "si", "cgs", "electron", "lj", "micro", "nano", "openmm",
        ] {
            let p = UnitPreset::builtin(name).expect("a built-in preset");
            reg.inner.insert(name.to_owned(), p);
        }
        reg
    }

    /// Insert `data` under `name`. Errors if the name is already taken.
    pub fn register(&mut self, name: impl Into<String>, data: UnitPreset) -> Result<(), String> {
        let name = name.into();
        if self.inner.contains_key(&name) {
            return Err(format!("unit preset `{name}` is already registered"));
        }
        self.inner.insert(name, data);
        Ok(())
    }

    /// Insert `data` under `name`, replacing (and returning) any preset
    /// already there.
    pub fn replace(&mut self, name: impl Into<String>, data: UnitPreset) -> Option<UnitPreset> {
        self.inner.insert(name.into(), data)
    }

    /// Look up a preset by name.
    pub fn get(&self, name: &str) -> Option<&UnitPreset> {
        self.inner.get(name)
    }

    /// Iterate registered `(name, preset)` pairs. Order is the map's.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &UnitPreset)> {
        self.inner.iter().map(|(k, v)| (k.as_str(), v))
    }

    /// Number of registered presets.
    pub fn len(&self) -> usize {
        self.inner.len()
    }

    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }
}

impl Default for UnitPresetRegistry {
    fn default() -> Self {
        Self::new()
    }
}

fn global() -> &'static Mutex<UnitPresetRegistry> {
    static REGISTRY: OnceLock<Mutex<UnitPresetRegistry>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(UnitPresetRegistry::new()))
}

/// Process-wide preset lookup (built-ins plus anything [`register_unit_preset`] added).
pub fn lookup_unit_preset(name: &str) -> Option<UnitPreset> {
    global().lock().ok()?.get(name).cloned()
}

/// Register an extra preset on the process-wide registry.
pub fn register_unit_preset(name: impl Into<String>, data: UnitPreset) -> Result<(), String> {
    global()
        .lock()
        .map_err(|e| e.to_string())?
        .register(name, data)
}

/// Put `data` under `name` on the process-wide registry, replacing any
/// preset there (a built-in included); returns the replaced one.
pub fn replace_unit_preset(
    name: impl Into<String>,
    data: UnitPreset,
) -> Result<Option<UnitPreset>, String> {
    Ok(global()
        .lock()
        .map_err(|e| e.to_string())?
        .replace(name, data))
}

/// Every preset name on the process-wide registry, sorted.
pub fn unit_preset_names() -> Vec<String> {
    let mut names: Vec<String> = global()
        .lock()
        .map(|reg| reg.iter().map(|(name, _)| name.to_owned()).collect())
        .unwrap_or_default();
    names.sort();
    names
}

#[cfg(test)]
mod tests;
