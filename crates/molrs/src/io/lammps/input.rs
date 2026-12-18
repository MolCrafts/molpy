//! A runnable LAMMPS input deck, composed from the structure and coefficient writers.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use ndarray::Array1;

use crate::core::constants::{COULOMB_METAL, COULOMB_REAL};
use crate::core::{Frame, Topology, TypeLabels};
use crate::ff::forcefield::ForceField;
use crate::ff::ir::{CoulombRange, ParamDimension};
use crate::io::invalid_data;
use crate::io::lammps::amoeba::{AmoebaDeck, thole_style};
use crate::io::lammps::{
    LammpsDataWriteOptions, LammpsDataWriter, LammpsForcefieldWriter, LammpsUnitConverter,
    infer_lammps_atom_style, lammps_type_labels, parse_lammps_units_style,
};
use crate::io::writer::{ForceFieldWriter, FrameWriter};
use crate::op::Idx;

/// LAMMPS commands and file names for a complete input deck.
#[derive(Debug, Clone, Copy)]
pub struct LammpsInputOptions<'a> {
    /// Stem of the four files in the output directory (letters, digits, underscore, hyphen, dot).
    pub prefix: &'a str,
    /// Explicit data-file atom style, or infer it from the prepared frame.
    pub atom_style: Option<&'a str>,
    /// Output LAMMPS units: real, metal or lj.
    pub units: &'a str,
    /// Replacement pair style (arguments included, command omitted).
    pub pair_style: Option<&'a str>,
    /// Commands following the force-field setup, or the starter minimise/NVT
    /// run, its timestep 1 fs in `units`.
    pub body: Option<&'a str>,
    /// The long-range solver (arguments included, command omitted) written
    /// for a long-range Coulomb style, or PPPM to a relative force accuracy
    /// of 1e-4.
    pub kspace_style: Option<&'a str>,
}

impl Default for LammpsInputOptions<'_> {
    fn default() -> Self {
        Self {
            prefix: "system",
            atom_style: None,
            units: "real",
            pair_style: None,
            body: None,
            kspace_style: None,
        }
    }
}

/// Generated paths for the input script and the files it reads.
#[derive(Debug, Clone)]
pub struct LammpsInputPaths {
    /// Structure, topology and masses read by `read_data`.
    pub data: PathBuf,
    /// Force-field coefficients and pair settings.
    pub settings: PathBuf,
    /// Unit system, atom style, boundary and neighbour-search commands.
    pub init: PathBuf,
    /// Main script supplied to LAMMPS with `-in`.
    pub input: PathBuf,
    /// Tinker parameter file of `pair amoeba`: a `polarization thole` force
    /// field only.
    pub prm: Option<PathBuf>,
    /// Tinker key file of `pair amoeba`: a `polarization thole` force field
    /// only.
    pub key: Option<PathBuf>,
}

/// How a script incorporates its generated includes and treats nonperiodic axes.
#[derive(Debug, Clone, Copy, Default)]
pub struct LammpsInputLayout {
    /// Emit the initialization and coefficients directly in the main script.
    /// This does not affect user commands or external Tinker files.
    pub inline: bool,
    /// Use fixed faces (`f`) on nonperiodic axes. Requires a box containing
    /// every atom along those axes. Periodic axes always use `p`.
    pub fixed_boundary: bool,
}

/// Validated in-memory LAMMPS input files, each paired with its file name.
#[derive(Debug)]
pub struct LammpsInputDeck {
    files: BTreeMap<&'static str, (String, Vec<u8>)>,
}

impl LammpsInputDeck {
    /// Iterate over (role, file name, file contents) in role order.
    pub fn files(&self) -> impl Iterator<Item = (&'static str, &str, &[u8])> {
        self.files
            .iter()
            .map(|(&role, (name, bytes))| (role, name.as_str(), bytes.as_slice()))
    }

    /// Write every file to `dir` and return its path keyed by role.
    pub fn write_to(&self, dir: &Path) -> io::Result<BTreeMap<&'static str, PathBuf>> {
        fs::create_dir_all(dir)?;
        self.files()
            .map(|(role, name, bytes)| {
                let path = dir.join(name);
                fs::write(&path, bytes)?;
                Ok((role, path))
            })
            .collect()
    }
}

/// The long-range solver of a deck that names none: PPPM to a relative force
/// accuracy of 1e-4, LAMMPS's usual choice.
const KSPACE_STYLE: &str = "pppm 1.0e-4";

/// The default body: minimise, then a short NVT run to edit. It steps 1 fs in
/// the deck's own `units` (1.0 in `real`, 0.001 ps in `metal`; LAMMPS's own
/// 0.005 τ in `lj`), with the thermostat damping at 100 steps.
fn starter_body(units: &str) -> String {
    let timestep = match units {
        "metal" => 0.001,
        "lj" => 0.005,
        _ => 1.0,
    };
    format!(
        "minimize        1.0e-4 1.0e-6 1000 10000

velocity        all create 300.0 12345 loop geom
fix             1 all nvt temp 300.0 300.0 {}
timestep        {timestep}
thermo          100
thermo_style    custom step temp pe ke etotal press
run             1000
unfix           1",
        100.0 * timestep
    )
}

/// The solver a deck's `kspace_style` line names, if it writes one. A stated
/// solver that is not one line, or that the deck would not write, is refused.
fn kspace_style<'a>(
    options: &LammpsInputOptions<'a>,
    long_range: bool,
    amoeba: bool,
) -> io::Result<Option<&'a str>> {
    let Some(stated) = options.kspace_style else {
        return Ok((long_range && !amoeba).then_some(KSPACE_STYLE));
    };
    let solver = stated.trim();
    if solver.is_empty() || stated.contains(['\n', '\r']) {
        return Err(invalid_data(format!(
            "kspace_style must be one non-empty line, got {stated:?}"
        )));
    }
    let why = if let Some(pair) = options.pair_style {
        format!(
            "pair_style '{pair}' replaces the force field's pair style; state its kspace_style in body"
        )
    } else if !long_range {
        "the force field's Coulomb style is not long-range".to_string()
    } else if amoeba {
        "pair amoeba holds its own Ewald sum (the key file's `ewald`)".to_string()
    } else {
        return Ok(Some(solver));
    };
    Err(invalid_data(format!(
        "kspace_style '{stated}' would not be written: {why}"
    )))
}

/// Fill missing LAMMPS per-atom masses from their typed rows and, for a
/// bonded system without molecule IDs, number its connected components.
fn prepared_frame<'a>(
    frame: &'a Frame,
    ff: &ForceField,
    labels: &TypeLabels,
) -> io::Result<Cow<'a, Frame>> {
    let atoms = frame
        .get("atoms")
        .ok_or_else(|| invalid_data("frame has no atoms block"))?;
    let mut output = Cow::Borrowed(frame);
    if !atoms.contains_key("mass") {
        let inventory = labels
            .block("atoms")
            .ok_or_else(|| invalid_data("atoms have no type or type_id"))?;
        let masses: HashMap<_, _> = ff
            .get_types("atom")
            .into_iter()
            .filter_map(|t| Some((t.name.as_str(), t.params.get("mass")?.as_num()?)))
            .collect();
        let values = inventory
            .type_ids()
            .iter()
            .map(|&id| {
                let name: Cow<'_, str> = match inventory.labels() {
                    Some(names) => Cow::Borrowed(&names[id as usize - 1]),
                    None => Cow::Owned(id.to_string()),
                };
                masses
                    .get(name.as_ref())
                    .copied()
                    .ok_or_else(|| invalid_data(format!("atom type '{name}' supplies no mass")))
            })
            .collect::<io::Result<Vec<_>>>()?;
        output
            .to_mut()
            .get_mut("atoms")
            .unwrap()
            .insert("mass", Array1::from(values).into_dyn(), None)
            .map_err(invalid_data)?;
    }
    if !atoms.contains_key("mol_id")
        && frame
            .get("bonds")
            .is_some_and(|b| b.n_rows().unwrap_or(0) > 0)
    {
        let topology = Topology::from_frame(frame).map_err(invalid_data)?;
        let ids = topology
            .connected_components()
            .into_iter()
            .map(|id| id as Idx + 1);
        output
            .to_mut()
            .get_mut("atoms")
            .unwrap()
            .insert("mol_id", Array1::from_iter(ids).into_dyn(), None)
            .map_err(invalid_data)?;
    }
    Ok(output)
}

/// The explicit `dielectric` command preserves C/dielectric when LAMMPS's
/// built-in Coulomb constant differs from the force field's, e.g. a prmtop.
fn coulomb_settings<'a>(
    ff: &'a ForceField,
    units: &str,
    pair_style_replaced: bool,
) -> io::Result<(Cow<'a, ForceField>, Option<f64>)> {
    let native = match units {
        "real" => COULOMB_REAL,
        "metal" => COULOMB_METAL,
        _ => 1.0,
    };
    let mut output = Cow::Borrowed(ff);
    let mut dielectric = None;
    for s in ff.get_styles("pair") {
        if !matches!(s.name(), "coul/cut" | "coul/charmm" | "coul/long/pme") {
            continue;
        }
        let number = |key: &str| {
            s.params()
                .get(key)
                .map(|p| {
                    p.as_num().ok_or_else(|| {
                        invalid_data(format!("pair/{}: {key} must be numeric", s.name()))
                    })
                })
                .transpose()
        };
        let stated = number("dielectric")?.unwrap_or(1.0);
        if stated != 1.0 {
            output
                .to_mut()
                .get_style_mut("pair", s.name())
                .unwrap()
                .set_param("dielectric", 1.0);
        }
        // With an explicit pair_style, the caller also supplies its electrostatic
        // settings. The standalone coefficient writer still expects unit screening.
        if pair_style_replaced {
            continue;
        }
        let constant = if let Some(k) = number("coulomb")? {
            let from = ff.required_units().map_err(invalid_data)?;
            LammpsUnitConverter::canonical()
                .map_err(invalid_data)?
                .scale(from, units)
                .map_err(invalid_data)?
                .apply(k, ParamDimension::new(1, 1, 0, -2, 0))
        } else {
            native
        };
        let value = native / constant * stated;
        if !(constant.is_finite() && constant > 0.0 && value.is_finite() && value > 0.0) {
            return Err(invalid_data(format!(
                "pair/{} requires positive finite coulomb and dielectric",
                s.name()
            )));
        }
        if dielectric.is_some_and(|prev| prev != value) {
            return Err(invalid_data(
                "LAMMPS requires one dielectric for all Coulomb styles",
            ));
        }
        dielectric = Some(value);
    }
    Ok((output, dielectric))
}

/// A prefix is reused verbatim as a file-name stem and as a LAMMPS argument.
fn check_prefix(prefix: &str) -> io::Result<()> {
    if prefix.is_empty()
        || matches!(prefix, "." | "..")
        || !prefix
            .chars()
            .all(|c| c.is_alphanumeric() || matches!(c, '_' | '-' | '.'))
    {
        return Err(invalid_data(
            "prefix must be a single file-name stem containing only letters, digits, underscores, hyphens and dots",
        ));
    }
    Ok(())
}

/// Write a typed structure, its force-field settings, the initialisation
/// commands and the input script into `dir`. Data and coefficients are
/// rendered before any file is opened, including checks on special pairs.
/// Numbers in the force-field include retain 17 decimal places.
///
/// # Induced dipoles
///
/// A force field with `polarization thole` beside `pair lj/cut` and
/// `coul/cut` or `coul/long/pme` is written for the AMOEBA package:
/// `atom_style amoeba` with its three `fix property/atom`, `pair_style
/// hybrid/overlay lj/cut … amoeba include mpole polar`, and two more files,
/// `<prefix>.prm` and `<prefix>.key`, with a `Tinker Types` section in the
/// data file. The charges, the Coulomb constant and the Coulomb
/// `special_bonds` weights are then AMOEBA's (the PRM file's), so the script
/// has no `dielectric` and no `kspace_style` (one stated is refused). The per-atom `polarizability`
/// (Å³), `thole` and `mol_id` columns of `atoms` are required, and the
/// energy is stated where the files are rendered (`io/lammps/amoeba.rs`):
/// induction by the field of other molecules only, with `E_pol = −½ C Σᵢ μᵢ ·
/// (Eᵢ^inter + Eᵢ^{intra, > 4 bonds})`.
///
/// # Errors
///
/// For such a force field, by name: units other than `real`, a box periodic
/// in some dimensions only or triclinic, an explicit `pair_style` or an
/// `atom_style` other than `amoeba`, a missing column, a polarizability that
/// is not positive (LAMMPS divides the energy by it) or a negative `thole`,
/// a `mol_id` that is not one bonded molecule, and pair styles other than
/// the three above.
pub fn write_lammps_inputs(
    dir: &Path,
    frame: &Frame,
    ff: &ForceField,
    options: LammpsInputOptions<'_>,
) -> io::Result<LammpsInputPaths> {
    let deck = render_lammps_inputs(frame, ff, options, LammpsInputLayout::default())?;
    let mut paths = deck.write_to(dir)?;
    Ok(LammpsInputPaths {
        data: paths.remove("data").expect("every deck has data"),
        settings: paths.remove("settings").expect("separate settings"),
        init: paths.remove("init").expect("separate initialization"),
        input: paths.remove("input").expect("every deck has a script"),
        prm: paths.remove("prm"),
        key: paths.remove("key"),
    })
}

/// Render the same complete deck as [`write_lammps_inputs`] without file I/O.
///
/// The default layout keeps separate initialization and coefficient files.
/// With [`LammpsInputLayout::inline`] a static force field needs only the
/// data and input files. The script still references the named data file.
pub fn render_lammps_inputs(
    frame: &Frame,
    ff: &ForceField,
    options: LammpsInputOptions<'_>,
    layout: LammpsInputLayout,
) -> io::Result<LammpsInputDeck> {
    check_prefix(options.prefix)?;
    if layout.fixed_boundary {
        let cell = frame
            .simbox
            .as_ref()
            .ok_or_else(|| invalid_data("fixed boundaries require an explicit simulation box"))?;
        let coordinates = frame.coords().map_err(invalid_data)?;
        for ((row, axis), &v) in cell.to_frac(coordinates.view()).indexed_iter() {
            if !cell.pbc()[axis] && !(0.0..1.0).contains(&v) {
                return Err(invalid_data(format!(
                    "atom row {row} outside the fixed box along axis {axis}"
                )));
            }
        }
    }
    let units = parse_lammps_units_style(options.units).map_err(|_| {
        invalid_data(format!(
            "units must be one of real, metal or lj, got '{}'",
            options.units
        ))
    })?;
    let pbc = frame.simbox.as_ref().map(|b| b.pbc()).unwrap_or([false; 3]);
    let fully_periodic = pbc.iter().all(|&p| p);
    let long_range = options.pair_style.is_none()
        && ff.nonbonded(None).map_err(invalid_data)?.coulomb == Some(CoulombRange::Long);
    if long_range && !fully_periodic {
        return Err(invalid_data(
            "LAMMPS: a long-range Coulomb style (PPPM) needs a periodic box in all three dimensions",
        ));
    }
    let polarization = thole_style(ff)?;
    let kspace = kspace_style(&options, long_range, polarization.is_some())?;
    if polarization.is_some() {
        refuse_outside_amoeba(frame, &options, units, pbc)?;
    }
    let labels = lammps_type_labels(frame).map_err(invalid_data)?;
    let frame = prepared_frame(frame, ff, &labels)?;
    let (field, dielectric) = coulomb_settings(ff, units, options.pair_style.is_some())?;
    let style = match polarization {
        Some(_) => "amoeba",
        None => options
            .atom_style
            .unwrap_or_else(|| infer_lammps_atom_style(frame.as_ref())),
    };
    let prefix = options.prefix;
    let mut settings = Vec::new();
    let mut writer = LammpsForcefieldWriter::new(&labels)
        .with_frame(&frame)
        .with_precision(17)
        .with_skip_units(true)
        .with_skip_pair_style(options.pair_style.is_some())
        .with_units(units);
    if polarization.is_some() {
        writer = writer.with_amoeba_files(format!("{prefix}.prm"), format!("{prefix}.key"));
    }
    writer.write(&mut settings, &field)?;
    let amoeba = polarization
        .map(|style| {
            // What the script's `dielectric` would make of `real` units'
            // constant, AMOEBA takes as its own PRM `dielectric`.
            let coulomb = COULOMB_REAL / dielectric.unwrap_or(1.0);
            AmoebaDeck::new(&frame, ff, style, coulomb, long_range)
        })
        .transpose()?;
    let mut data = Vec::new();
    LammpsDataWriter::new(&mut data)
        .with_options(LammpsDataWriteOptions {
            atom_style: Some(style.to_string()),
            units: Some(units.to_string()),
        })
        .write(&frame)?;
    let supplied = frame
        .get("atoms")
        .is_some_and(|atoms| atoms.contains_key(crate::core::keys::TINKER_TYPE));
    match (&amoeba, supplied) {
        (Some(deck), false) => data.extend_from_slice(deck.tinker_types.as_bytes()),
        (Some(deck), true) if !data.ends_with(deck.tinker_types.as_bytes()) => {
            return Err(invalid_data(
                "Tinker Types conflicts with the AMOEBA parameter file",
            ));
        }
        (None, true) => return Err(invalid_data("Tinker Types requires an AMOEBA input deck")),
        _ => {}
    }
    let mut init =
        format!("# molpy-generated LAMMPS init for {prefix}\nunits {units}\natom_style {style}\n");
    let nonperiodic = if layout.fixed_boundary { "f" } else { "s" };
    let boundary = pbc.map(|p| if p { "p" } else { nonperiodic }).join(" ");
    writeln!(
        init,
        "boundary {boundary}\nneighbor 2.0 {}",
        if fully_periodic { "bin" } else { "nsq" }
    )
    .unwrap();
    if let Some(pair) = options.pair_style {
        writeln!(init, "pair_style {pair}").unwrap();
    }
    if amoeba.is_some() {
        // The per-atom storage `pair amoeba` needs, declared before the box.
        init.push_str(
            "fix amtype all property/atom i_amtype ghost yes\n\
             fix extra all property/atom i_amgroup i_polaxe d_redID d_pval ghost yes\n\
             fix axes all property/atom d2_xyzaxis 3\n",
        );
    }
    let mut files = BTreeMap::new();
    let mut input = format!("# molpy-generated LAMMPS input for {prefix}\n");
    if layout.inline {
        input.push_str(&init);
    } else {
        writeln!(input, "include {prefix}.in.init").unwrap();
        files.insert("init", (format!("{prefix}.in.init"), init.into_bytes()));
    }
    write!(input, "read_data {prefix}.data").unwrap();
    if amoeba.is_some() {
        input.push_str(" fix amtype NULL \"Tinker Types\"");
    }
    input.push('\n');
    if layout.inline {
        input.push_str(std::str::from_utf8(&settings).map_err(invalid_data)?);
        if !input.ends_with('\n') {
            input.push('\n');
        }
    } else {
        writeln!(input, "include {prefix}.in.settings").unwrap();
        files.insert("settings", (format!("{prefix}.in.settings"), settings));
    }
    // AMOEBA holds the Coulomb constant (the PRM's `dielectric`) and its own
    // Ewald sum (the key file's `ewald`).
    if amoeba.is_none() {
        if let Some(d) = dielectric.filter(|&d| d != 1.0) {
            writeln!(input, "dielectric {d}").unwrap();
        }
        if let Some(solver) = kspace {
            writeln!(input, "kspace_style {solver}").unwrap();
        }
    }
    writeln!(
        input,
        "neigh_modify every 1 delay 0 check yes\n\n{}",
        options
            .body
            .map_or_else(|| Cow::Owned(starter_body(units)), Cow::Borrowed)
            .trim_end_matches('\n')
    )
    .unwrap();
    files.insert("data", (format!("{prefix}.data"), data));
    files.insert("input", (format!("{prefix}.in"), input.into_bytes()));
    if let Some(deck) = amoeba {
        files.insert("prm", (format!("{prefix}.prm"), deck.prm.into_bytes()));
        files.insert("key", (format!("{prefix}.key"), deck.key.into_bytes()));
    }
    Ok(LammpsInputDeck { files })
}

/// Refuse what `pair amoeba` cannot run under, for a `polarization thole`
/// force field: it requires `real` units and an orthogonal box that is
/// periodic in every dimension or in none, and its pair and atom styles are
/// the deck's own.
fn refuse_outside_amoeba(
    frame: &Frame,
    options: &LammpsInputOptions<'_>,
    units: &str,
    pbc: [bool; 3],
) -> io::Result<()> {
    let refuse = |reason: String| Err(invalid_data(format!("polarization thole: {reason}")));
    if units != "real" {
        return refuse(format!(
            "LAMMPS pair amoeba requires real units, not '{units}'"
        ));
    }
    if let Some(pair) = options.pair_style {
        return refuse(format!(
            "the deck's pair style is `hybrid/overlay lj/cut amoeba`, which pair_style \
             '{pair}' cannot replace"
        ));
    }
    if let Some(style) = options.atom_style.filter(|&s| s != "amoeba") {
        return refuse(format!(
            "LAMMPS pair amoeba requires atom_style amoeba, not '{style}'"
        ));
    }
    if pbc.iter().any(|&p| p) && !pbc.iter().all(|&p| p) {
        return refuse(format!(
            "LAMMPS pair amoeba requires a box periodic in every dimension or in none, \
             not {pbc:?}"
        ));
    }
    if frame
        .simbox
        .as_ref()
        .is_some_and(|b| b.is_cell_defined() && b.tilts().iter().any(|&t| t != 0.0))
    {
        return refuse("LAMMPS pair amoeba has no triclinic box".to_owned());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ff::ir::Params;

    #[test]
    fn dielectric_preserves_the_source_energy_in_the_requested_units() {
        let mut ff = ForceField::new("screened");
        ff.set_units("metal");
        ff.def_style(
            "pair",
            "coul/cut",
            Params::from_iter([("coulomb", 7.2), ("dielectric", 2.0)]),
        )
        .unwrap();
        let (out, d) = coulomb_settings(&ff, "real", false).unwrap();
        let converted = COULOMB_REAL / d.unwrap();
        assert!((converted - 7.2 * 23.060_547_830_619 / 2.0).abs() < 1e-6);
        let screening = |f: &ForceField| {
            f.get_style("pair", "coul/cut")
                .unwrap()
                .params()
                .get("dielectric")
                .unwrap()
                .as_num()
                .unwrap()
        };
        assert_eq!(screening(&out), 1.0);
        assert_eq!(screening(&ff), 2.0);
    }

    #[test]
    fn prefix_is_one_file_name_and_one_script_argument() {
        for prefix in [
            "",
            ".",
            "..",
            "../other",
            "/tmp/other",
            r"dir\other",
            "a b",
            "a#b",
            "a'b",
            "a\"b",
            "$other",
            "a\nb",
        ] {
            assert!(check_prefix(prefix).is_err(), "{prefix:?}");
        }
        assert!(check_prefix("box_1.v2-prod").is_ok());
    }

    use crate::core::{Cell, SimBox};
    use crate::io::lammps::amoeba::fixtures::{field, water_ion};

    const CUT: Option<(&str, f64)> = Some(("coul/cut", COULOMB_REAL));
    const RUN: LammpsInputOptions<'static> = LammpsInputOptions {
        prefix: "system",
        atom_style: None,
        units: "real",
        pair_style: None,
        body: Some("run 0"),
        kspace_style: None,
    };

    /// The deck's four texts, and the paths written into the directory
    /// returned with them.
    fn deck(frame: &Frame, ff: &ForceField) -> ([String; 4], LammpsInputPaths, tempfile::TempDir) {
        let dir = tempfile::tempdir().unwrap();
        let paths = write_lammps_inputs(dir.path(), frame, ff, RUN).unwrap();
        let read = |path: &Path| fs::read_to_string(path).unwrap();
        let texts = [
            read(&paths.init),
            read(&paths.input),
            read(&paths.settings),
            read(&paths.data),
        ];
        (texts, paths, dir)
    }

    fn refusal(frame: &Frame, ff: &ForceField, options: LammpsInputOptions<'_>) -> String {
        let dir = tempfile::tempdir().unwrap();
        let err = write_lammps_inputs(dir.path(), frame, ff, options).unwrap_err();
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 0, "{err}");
        err.to_string()
    }

    /// The deck LAMMPS's AMOEBA package runs: its atom style and per-atom
    /// fixes before the box, the `Tinker Types` section read into `amtype`,
    /// `lj/cut` under `pair amoeba` with the force field's own LJ weights on
    /// the sub-style, and neither `dielectric` nor `kspace_style`.
    #[test]
    fn a_thole_field_is_written_as_an_amoeba_overlay_deck() {
        let (frame, ff) = (water_ion(), field(Some("mutual"), CUT));
        let ([init, input, settings, data], paths, _dir) = deck(&frame, &ff);
        assert_eq!(
            init,
            "# molpy-generated LAMMPS init for system\n\
             units real\n\
             atom_style amoeba\n\
             boundary s s s\n\
             neighbor 2.0 nsq\n\
             fix amtype all property/atom i_amtype ghost yes\n\
             fix extra all property/atom i_amgroup i_polaxe d_redID d_pval ghost yes\n\
             fix axes all property/atom d2_xyzaxis 3\n"
        );
        assert_eq!(
            input,
            "# molpy-generated LAMMPS input for system\n\
             include system.in.init\n\
             read_data system.data fix amtype NULL \"Tinker Types\"\n\
             include system.in.settings\n\
             neigh_modify every 1 delay 0 check yes\n\n\
             run 0\n"
        );
        assert!(
            data.ends_with("\nTinker Types\n\n1 1\n2 2\n3 3\n4 4\n"),
            "{data}"
        );
        assert!(data.contains("Atoms # amoeba"), "{data}");

        let lines: Vec<&str> = settings.lines().filter(|l| !l.is_empty()).collect();
        let pair: Vec<&str> = lines
            .iter()
            .copied()
            .filter(|l| l.starts_with("pair_") || l.starts_with("special_bonds"))
            .collect();
        assert_eq!(pair.len(), 11, "{settings}");
        assert_eq!(pair[0], "special_bonds lj/coul 0.5 0.5 0.5 one/five yes");
        assert_eq!(
            pair[1],
            "pair_style hybrid/overlay lj/cut 9.00000000000000000 amoeba include mpole polar"
        );
        // Every pair of types has its row: LAMMPS mixes no overlay sub-style.
        let mut rows = HashMap::new();
        for line in &pair[2..8] {
            let words: Vec<&str> = line.split(' ').collect();
            assert_eq!(
                (words[0], words[3], words.len()),
                ("pair_coeff", "lj/cut", 6)
            );
            let mut types = [words[1], words[2]];
            types.sort_unstable();
            let numbers: [f64; 2] = [words[4].parse().unwrap(), words[5].parse().unwrap()];
            assert!(rows.insert(types, numbers).is_none(), "{line}");
        }
        for (types, (epsilon, sigma)) in [
            (["OW", "OW"], (0.16, 3.0)),
            (["HW", "HW"], (0.04, 1.0)),
            (["NA", "NA"], (0.09, 2.5)),
            // arithmetic: sqrt(eps eps), (sigma + sigma)/2
            (["HW", "OW"], (0.08, 2.0)),
            (["HW", "NA"], (0.06, 1.75)),
            // the force field's own cross row
            (["NA", "OW"], (0.2, 2.25)),
        ] {
            let got = rows[&types];
            assert!(
                (got[0] - epsilon).abs() < 1e-15 && (got[1] - sigma).abs() < 1e-15,
                "{types:?}: {got:?}"
            );
        }
        assert_eq!(pair[8], "pair_coeff * * amoeba system.prm system.key");
        assert_eq!(
            pair[9],
            "pair_modify pair lj/cut special lj 0.00000000000000000 0.00000000000000000 0.50000000000000000"
        );
        assert_eq!(pair[10], "pair_modify pair lj/cut mix arithmetic");
        assert!(settings.contains("\nbond_style harmonic\n"), "{settings}");

        let read = |path: &Option<PathBuf>| fs::read_to_string(path.as_ref().unwrap()).unwrap();
        assert_eq!(
            paths.prm.as_ref().unwrap().file_name().unwrap(),
            "system.prm"
        );
        assert_eq!(
            paths.key.as_ref().unwrap().file_name().unwrap(),
            "system.key"
        );
        assert_eq!(
            read(&paths.key),
            "cutoff 10\npolar-eps 1e-8\npolar-iter 200\n"
        );
        // pair amoeba's constant is 332.063713, LAMMPS real units' 332.06371.
        let prm = read(&paths.prm);
        let dielectric: f64 = prm
            .lines()
            .find_map(|l| l.strip_prefix("dielectric "))
            .unwrap()
            .parse()
            .unwrap();
        assert!(
            (332.063_713 / dielectric - COULOMB_REAL).abs() < 1e-12,
            "{dielectric}"
        );
        assert!(prm.contains("\nmpole-14-scale 0.8\n"), "{prm}");
        assert!(prm.contains("\npolarize 1 0.84 0.39 2 3\n"), "{prm}");
    }

    /// The same force field without its `polarization` style is the deck it
    /// always was: no AMOEBA line, no third or fourth file.
    #[test]
    fn a_field_without_polarization_is_written_as_before() {
        let (frame, ff) = (water_ion(), field(None, CUT));
        let dir = tempfile::tempdir().unwrap();
        let paths = write_lammps_inputs(dir.path(), &frame, &ff, RUN).unwrap();
        assert!(paths.prm.is_none() && paths.key.is_none());
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 4);
        assert_eq!(
            fs::read_to_string(&paths.init).unwrap(),
            "# molpy-generated LAMMPS init for system\n\
             units real\n\
             atom_style full\n\
             boundary s s s\n\
             neighbor 2.0 nsq\n"
        );
        assert_eq!(
            fs::read_to_string(&paths.input).unwrap(),
            "# molpy-generated LAMMPS input for system\n\
             include system.in.init\n\
             read_data system.data\n\
             include system.in.settings\n\
             neigh_modify every 1 delay 0 check yes\n\n\
             run 0\n"
        );
        let settings = fs::read_to_string(&paths.settings).unwrap();
        assert!(
            settings.contains(
                "special_bonds lj 0.00000000000000000 0.00000000000000000 0.50000000000000000 \
                 coul 0.00000000000000000 0.00000000000000000 0.80000000000000004\n"
            ),
            "{settings}"
        );
        assert!(
            settings
                .contains("pair_style lj/cut/coul/cut 9.00000000000000000 10.00000000000000000\n"),
            "{settings}"
        );
        assert!(!settings.contains("amoeba"), "{settings}");
        let data = fs::read_to_string(&paths.data).unwrap();
        assert!(!data.contains("Tinker"), "{data}");
    }

    /// A periodic box with `coul/long/pme` runs AMOEBA's own Ewald sum: the
    /// key file asks for it and the script has no `kspace_style`.
    #[test]
    fn a_periodic_thole_deck_takes_its_ewald_sum_from_the_key_file() {
        let mut frame = water_ion();
        frame.simbox = Some(SimBox::new(Cell::Lengths([30.0; 3]), [-15.0; 3], [true; 3]).unwrap());
        let ff = field(Some("direct"), Some(("coul/long/pme", COULOMB_REAL)));
        let ([init, input, _, _], paths, _dir) = deck(&frame, &ff);
        assert!(init.contains("boundary p p p\n"), "{init}");
        assert!(!input.contains("kspace_style"), "{input}");
        assert_eq!(
            fs::read_to_string(paths.key.unwrap()).unwrap(),
            "cutoff 10\newald\newald-cutoff 10\npolar-eps 1e-8\npolar-iter 200\n"
        );
    }

    #[test]
    fn an_inline_script_uses_the_same_coefficients_and_keeps_the_body_verbatim() {
        let mut frame = water_ion();
        let ff = field(None, CUT);
        let layout = LammpsInputLayout {
            inline: true,
            fixed_boundary: true,
        };
        frame.simbox = None;
        assert!(
            render_lammps_inputs(&frame, &ff, RUN, layout)
                .unwrap_err()
                .to_string()
                .contains("box")
        );
        frame.simbox =
            Some(SimBox::new(Cell::Lengths([30.0; 3]), [-15.0; 3], [false, true, false]).unwrap());
        let options = LammpsInputOptions {
            body: Some("include system.in.settings\nrun 0"),
            ..RUN
        };
        let separate = render_lammps_inputs(
            &frame,
            &ff,
            options,
            LammpsInputLayout {
                inline: false,
                ..layout
            },
        )
        .unwrap();
        let inline = render_lammps_inputs(&frame, &ff, options, layout).unwrap();
        assert_eq!(inline.files.len(), 2);
        assert_eq!(inline.files["data"], separate.files["data"]);
        let text = |deck: &LammpsInputDeck, role: &str| {
            String::from_utf8(deck.files[role].1.clone()).unwrap()
        };
        let expected = text(&separate, "input")
            .replacen("include system.in.init\n", &text(&separate, "init"), 1)
            .replacen(
                "include system.in.settings\n",
                &text(&separate, "settings"),
                1,
            );
        assert_eq!(text(&inline, "input"), expected);
        assert!(expected.contains("boundary f p f\n"));
        assert!(expected.ends_with("include system.in.settings\nrun 0\n"));
    }

    fn periodic() -> Frame {
        let mut frame = water_ion();
        frame.simbox = Some(SimBox::new(Cell::Lengths([30.0; 3]), [-15.0; 3], [true; 3]).unwrap());
        frame
    }

    /// A long-range Coulomb style gets one `kspace_style` line: PPPM to 1e-4,
    /// or the solver the caller states.
    #[test]
    fn the_long_range_solver_is_pppm_or_the_one_stated() {
        let ff = field(None, Some(("coul/long/pme", COULOMB_REAL)));
        for (stated, line) in [
            (None, "kspace_style pppm 1.0e-4"),
            (Some(" ewald 1.0e-5 "), "kspace_style ewald 1.0e-5"),
        ] {
            let dir = tempfile::tempdir().unwrap();
            let options = LammpsInputOptions {
                kspace_style: stated,
                ..RUN
            };
            let paths = write_lammps_inputs(dir.path(), &periodic(), &ff, options).unwrap();
            let input = fs::read_to_string(&paths.input).unwrap();
            let solvers: Vec<_> = input
                .lines()
                .filter(|l| l.starts_with("kspace_style"))
                .collect();
            assert_eq!(solvers, [line], "{input}");
        }
    }

    /// A stated solver that is not one line, or that the deck would not
    /// write, is refused before any file is written.
    #[test]
    fn a_solver_the_deck_would_not_write_is_refused() {
        let long = Some(("coul/long/pme", COULOMB_REAL));
        for (ff, options, reason) in [
            (
                field(None, CUT),
                LammpsInputOptions {
                    kspace_style: Some("ewald 1.0e-5"),
                    ..RUN
                },
                "kspace_style 'ewald 1.0e-5' would not be written: the force field's Coulomb style is not long-range",
            ),
            (
                field(None, long),
                LammpsInputOptions {
                    kspace_style: Some("ewald 1.0e-5"),
                    pair_style: Some("lj/cut/coul/long 10.0"),
                    ..RUN
                },
                "state its kspace_style in body",
            ),
            (
                field(None, long),
                LammpsInputOptions {
                    kspace_style: Some("ewald 1e-5\nrun 0"),
                    ..RUN
                },
                "kspace_style must be one non-empty line",
            ),
            (
                field(None, long),
                LammpsInputOptions {
                    kspace_style: Some("  "),
                    ..RUN
                },
                "kspace_style must be one non-empty line",
            ),
            (
                field(Some("direct"), long),
                LammpsInputOptions {
                    kspace_style: Some("ewald 1.0e-5"),
                    ..RUN
                },
                "pair amoeba holds its own Ewald sum",
            ),
        ] {
            let dir = tempfile::tempdir().unwrap();
            let error = write_lammps_inputs(dir.path(), &periodic(), &ff, options)
                .unwrap_err()
                .to_string();
            assert!(error.contains(reason), "{error}");
            assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 0);
        }
    }

    /// `timestep 1.0` is 1 fs in `real` but 1 ps in `metal`: the starter run
    /// steps 1 fs, and damps over 100 steps, in the deck's own units.
    #[test]
    fn the_starter_run_steps_one_femtosecond_in_the_decks_units() {
        for (units, timestep, damping) in [("real", "1", "100"), ("metal", "0.001", "0.1")] {
            let dir = tempfile::tempdir().unwrap();
            let options = LammpsInputOptions {
                units,
                body: None,
                ..RUN
            };
            let paths =
                write_lammps_inputs(dir.path(), &water_ion(), &field(None, CUT), options).unwrap();
            let input = fs::read_to_string(&paths.input).unwrap();
            let lines: Vec<_> = input.lines().collect();
            assert!(
                lines.contains(&format!("timestep        {timestep}").as_str()),
                "{input}"
            );
            assert!(
                lines.contains(
                    &format!("fix             1 all nvt temp 300.0 300.0 {damping}").as_str()
                ),
                "{input}"
            );
        }
    }

    #[test]
    fn what_pair_amoeba_cannot_run_is_refused_by_name() {
        let (frame, ff) = (water_ion(), field(Some("mutual"), CUT));
        let with = |change: fn(&mut LammpsInputOptions<'static>)| {
            let mut options = RUN;
            change(&mut options);
            options
        };
        for (options, reason) in [
            (
                with(|o| o.units = "metal"),
                "polarization thole: LAMMPS pair amoeba requires real units, not 'metal'",
            ),
            (
                with(|o| o.pair_style = Some("lj/cut/coul/cut 12.0")),
                "pair_style 'lj/cut/coul/cut 12.0' cannot replace",
            ),
            (
                with(|o| o.atom_style = Some("full")),
                "requires atom_style amoeba, not 'full'",
            ),
        ] {
            let err = refusal(&frame, &ff, options);
            assert!(err.contains(reason), "{err}");
        }

        let boxed = |cell: Cell, pbc: [bool; 3]| {
            let mut frame = water_ion();
            frame.simbox = Some(SimBox::new(cell, [-15.0; 3], pbc).unwrap());
            frame
        };
        let slab = boxed(Cell::Lengths([30.0; 3]), [true, true, false]);
        let err = refusal(&slab, &ff, RUN);
        assert!(
            err.contains("periodic in every dimension or in none, not [true, true, false]"),
            "{err}"
        );
        let tilted = boxed(
            Cell::LengthsTilts {
                lengths: [30.0; 3],
                tilts: [3.0, 0.0, 0.0],
            },
            [true; 3],
        );
        let err = refusal(&tilted, &ff, RUN);
        assert!(err.contains("has no triclinic box"), "{err}");

        // An ion alone has no bonds to number its molecules from.
        let mut ions = water_ion();
        ions.remove("bonds");
        let err = refusal(&ions, &ff, RUN);
        assert!(err.contains("mol_id"), "{err}");
    }

    /// `pair amoeba` overlays `lj/cut` and prices the charges itself: any
    /// other typed pair style, or no Coulomb style, has no such deck.
    #[test]
    fn pair_styles_beside_polarization_other_than_lj_cut_and_coulomb_are_refused() {
        let frame = water_ion();
        let mut buck = field(Some("mutual"), CUT);
        buck.def_style("pair", "buck", Params::from_iter([("cutoff", 9.0)]))
            .unwrap();
        let err = refusal(&frame, &buck, RUN);
        assert!(
            err.contains("LAMMPS has no form for polarization `thole`")
                && err.contains("not [\"buck\", \"coul/cut\", \"lj/cut\"]"),
            "{err}"
        );
        let err = refusal(&frame, &field(Some("mutual"), None), RUN);
        assert!(err.contains("not [\"lj/cut\"]"), "{err}");
    }

    #[test]
    fn explicit_pair_style_leaves_the_dielectric_to_the_caller() {
        let mut ff = ForceField::new("screened");
        ff.set_units("lj");
        ff.def_style(
            "pair",
            "coul/cut",
            Params::from_iter([("coulomb", 0.5), ("dielectric", 2.0)]),
        )
        .unwrap();
        assert_eq!(coulomb_settings(&ff, "lj", false).unwrap().1, Some(4.0));
        assert_eq!(coulomb_settings(&ff, "lj", true).unwrap().1, None);
    }
}
