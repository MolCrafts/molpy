//! Tests of the unit presets and their registry.

use super::*;

/// SI is coherent: both factors are one.
#[test]
fn si_is_coherent() {
    let si = UnitPreset::si();
    assert_eq!(si.ftm2v().unwrap(), 1.0);
    assert_eq!(si.mvv2e().unwrap(), 1.0);
}

/// Reduced LJ units need no σ, ε or m for the step constants: LAMMPS
/// sets every one of them to 1.
#[test]
fn reduced_units_have_unit_step_constants() {
    let lj = UnitPreset::lj();
    assert_eq!(lj.ftm2v().unwrap(), 1.0);
    assert_eq!(lj.mvv2e().unwrap(), 1.0);
    assert_eq!(lj.nktv2p().unwrap(), 1.0);
}

/// A preset that is no LAMMPS style derives its factors from its unit
/// names: openmm's kJ/mol/nm · ps / (g/mol) is 1 nm/ps, and its
/// kJ/mol/nm³ is 16.6054 bar.
#[test]
fn a_preset_that_is_no_style_derives_its_factors() {
    let openmm = UnitPreset::openmm();
    assert_eq!(openmm.style(), None);
    assert!((openmm.ftm2v().unwrap() - 1.0).abs() < 1e-12);
    assert!((openmm.mvv2e().unwrap() - 1.0).abs() < 1e-12);
    let p = openmm.nktv2p().unwrap();
    assert!((p - 16.605_390_4).abs() < 1e-6, "{p}");
}

/// The listed names are exactly the ones `builtin` builds.
#[test]
fn every_listed_builtin_builds() {
    for name in UnitPreset::BUILTIN {
        assert!(UnitPreset::builtin(name).is_some(), "{name}");
    }
    assert!(UnitPreset::builtin("furlong").is_none());
}

/// `real`'s `k_B` is LAMMPS's `boltz` literal, not `R / 4184 J`.
#[test]
fn real_boltzmann_is_the_lammps_boltz() {
    assert_eq!(UnitPreset::real().boltzmann(), 0.001_987_206_7);
}

#[test]
fn real_energy_is_kcal_and_time_is_fs() {
    assert_eq!(UnitPreset::real().energy(), "kilocalorie_per_mole");
    assert_eq!(UnitPreset::real().time(), "femtosecond");
}

#[test]
fn every_builtin_preset_reports_ten_dimensions() {
    let reg = UnitPresetRegistry::new();
    assert!(reg.len() >= 7);
    for (_name, preset) in reg.iter() {
        for dim in PresetDim::ALL {
            assert!(
                preset.unit(dim.name()).is_some(),
                "preset `{}` missing dimension `{}`",
                preset.name(),
                dim.name()
            );
        }
    }
}

#[test]
fn preset_dim_all_names_are_exactly_the_preset_table_keys() {
    // `PresetDim` is the single list of dimension names; this pins it to
    // the real preset table: every name is a key, and there is no key it
    // misses (distinct names, same count).
    let real = UnitPreset::real();
    for dim in PresetDim::ALL {
        assert!(
            real.unit(dim.name()).is_some(),
            "`{}` is not a preset table key",
            dim.name()
        );
    }
    let names: std::collections::HashSet<&str> = PresetDim::ALL.iter().map(|d| d.name()).collect();
    assert_eq!(
        names.len(),
        PresetDim::ALL.len(),
        "duplicate PresetDim name"
    );
    assert_eq!(names.len(), real.units.len());
}

#[test]
fn openmm_constants_are_exact_r_and_reals_coulomb_in_kilojoules_and_nanometres() {
    let p = UnitPreset::openmm();
    assert_eq!(p.length(), "nanometer");
    // k_B: the exact molar gas constant N_A k_B (SI-2019), in kJ.
    assert!((p.boltzmann() - 8.314_462_618_153_24e-3).abs() < 1e-15);
    assert!((p.coulomb() - 138.935_456).abs() < 1e-4, "{}", p.coulomb());
    assert!(lookup_unit_preset("openmm").is_some());
    assert!(unit_preset_names().contains(&"openmm".to_string()));
}

#[test]
fn a_custom_preset_needs_every_dimension() {
    let real = UnitPreset::real();
    let full: Vec<(&str, &str)> = PresetDim::ALL
        .iter()
        .map(|d| (d.name(), real.unit(d.name()).unwrap()))
        .collect();
    let p = UnitPreset::new("mine", full.clone(), 1.0, 2.0).unwrap();
    assert_eq!(p.name(), "mine");
    assert_eq!(p.energy(), "kilocalorie_per_mole");
    assert!(UnitPreset::new("short", full[..9].to_vec(), 1.0, 1.0).is_err());
    let mut extra = full.clone();
    extra.push(("colour", "red"));
    assert!(UnitPreset::new("extra", extra, 1.0, 1.0).is_err());
}

#[test]
fn replace_overwrites_and_returns_the_old_preset() {
    let mut reg = UnitPresetRegistry::new();
    let old = reg.replace("real", UnitPreset::metal()).unwrap();
    assert_eq!(old.name(), "real");
    assert_eq!(reg.get("real").unwrap().energy(), "electron_volt");
}

#[test]
fn lj_temperature_is_epsilon_over_boltzmann() {
    assert_eq!(UnitPreset::lj().temperature(), "lj_epsilon_over_kB");
}

#[test]
fn every_dimension_of_every_builtin_preset_parses_after_define_lj_units() {
    use crate::core::UnitRegistry;
    let mut units = UnitRegistry::new();
    let mass = units.quantity(100.0, "gram_per_mole").unwrap();
    let sigma = units.quantity(4.2, "angstrom").unwrap();
    let epsilon = units.quantity(1.0, "kilocalorie_per_mole").unwrap();
    units.define_lj_units(&mass, &sigma, &epsilon).unwrap();

    let presets = UnitPresetRegistry::new();
    for (name, preset) in presets.iter() {
        for dim in PresetDim::ALL {
            let expr = preset
                .unit(dim.name())
                .unwrap_or_else(|| panic!("preset `{name}` lacks `{}`", dim.name()));
            assert!(
                units.parse(expr).is_ok(),
                "preset `{name}` dimension `{}`: `{expr}` does not parse: {:?}",
                dim.name(),
                units.parse(expr).err()
            );
        }
    }
}

#[test]
fn register_rejects_a_duplicate_name() {
    let mut reg = UnitPresetRegistry::empty();
    reg.register("real", UnitPreset::real()).unwrap();
    let err = reg.register("real", UnitPreset::metal()).unwrap_err();
    assert!(err.contains("real"));
}

#[test]
fn lookup_by_name_returns_the_real_preset() {
    assert_eq!(
        lookup_unit_preset("real").unwrap().boltzmann(),
        UnitPreset::real().boltzmann()
    );
}
